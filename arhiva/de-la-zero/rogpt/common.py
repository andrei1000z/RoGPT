"""Lucruri comune antrenării: mai multe plăci video, date, checkpoint-uri."""
import datetime
import glob
import os
import queue
import threading
import time

import numpy as np
import torch
import torch.distributed as dist


class Ctx:
    def __init__(self):
        self.world = int(os.environ.get("WORLD_SIZE", 1))
        self.rank = int(os.environ.get("RANK", 0))
        self.local = int(os.environ.get("LOCAL_RANK", 0))
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.set_device(self.local)
        self.device = torch.device(f"cuda:{self.local}" if cuda else "cpu")
        if self.world > 1:
            dist.init_process_group("nccl" if cuda else "gloo", timeout=datetime.timedelta(minutes=40))

    @property
    def main(self):
        return self.rank == 0

    def log(self, *a):
        if self.main:
            print(time.strftime("[%H:%M:%S]"), *a, flush=True)

    def sync_grads(self, params):
        if self.world == 1:
            return
        grads = [p.grad for p in params]
        flat = torch.cat([g.reshape(-1) for g in grads])
        dist.all_reduce(flat)
        flat /= self.world
        offset = 0
        for g in grads:
            g.copy_(flat[offset:offset + g.numel()].view_as(g))
            offset += g.numel()

    def broadcast(self, values):
        """Toate plăcile folosesc exact valorile calculate de prima (timp, oprire)."""
        t = torch.tensor(values, dtype=torch.float64, device=self.device)
        if self.world > 1:
            dist.broadcast(t, 0)
        return t.tolist()

    def close(self):
        if self.world > 1:
            dist.destroy_process_group()


def find_files(name, dirs):
    found = []
    for d in dirs:
        if d and os.path.isdir(d):
            found += glob.glob(os.path.join(d, "**", name), recursive=True)
    return found


class TokenStream:
    """Ferestre aleatorii din fișierul de tokeni, pregătite în avans pe un fir separat."""

    def __init__(self, path, batch, seq, ctx, seed):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.batch, self.seq, self.ctx = batch, seq, ctx
        self.rng = np.random.default_rng([seed, ctx.rank])
        self.q = queue.Queue(maxsize=8)
        threading.Thread(target=self._fill, daemon=True).start()

    def _make(self):
        starts = self.rng.integers(0, len(self.data) - self.seq - 1, size=self.batch)
        return torch.from_numpy(np.stack([np.asarray(self.data[s:s + self.seq + 1], dtype=np.int64) for s in starts]))

    def _fill(self):
        while True:
            self.q.put(self._make())

    def __next__(self):
        x = self.q.get()
        if self.ctx.device.type == "cuda":
            x = x.pin_memory().to(self.ctx.device, non_blocking=True)
        return x[:, :-1], x[:, 1:]


def save_atomic(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)
