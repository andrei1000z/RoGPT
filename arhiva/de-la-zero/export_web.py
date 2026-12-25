"""Pasul 4: pune modelul în format ONNX (cu memorie de atenție), pe 8 și pe 4 biți, pentru transformers.js."""
import argparse
import json
import math
import os
import shutil
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

from rogpt.common import find_files
from rogpt.model import Config, RoGPT, apply_rope, rope_cache

CHUNK_BYTES = int(os.environ.get("CHUNK_BYTES", 90 * 1024 * 1024))  # GitHub refuză fișiere peste 100 MB


class Exportable(nn.Module):
    """Aceleași greutăți ca RoGPT, dar cu past_key_values explicit, cum cere transformers.js."""

    def __init__(self, model):
        super().__init__()
        self.c = model.config
        self.blocks = model.blocks
        self.norm = model.norm
        # matricele sunt păstrate deja transpuse, ca fiecare strat să fie un MatMul pe care îl putem comprima
        for i, b in enumerate(model.blocks):
            for name, layer in (("q", b.attn.q), ("k", b.attn.k), ("v", b.attn.v), ("o", b.attn.o),
                                ("gate", b.mlp.gate), ("up", b.mlp.up), ("down", b.mlp.down)):
                self.register_buffer(f"w_{name}_{i}", layer.weight.detach().t().contiguous())
        w = model.emb.weight.detach()
        scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
        # un singur tabel pe 8 biți, folosit și la intrare, și la ieșire
        self.register_buffer("table", torch.round(w / scale[:, None]).to(torch.int8))
        self.register_buffer("scale", scale)

    def forward(self, input_ids, attention_mask, position_ids, *past):
        c = self.c
        head_dim = c.dim // c.n_heads
        x = self.table[input_ids].float() * self.scale[input_ids].unsqueeze(-1)
        q_len = input_ids.shape[1]
        past_len = past[0].shape[2]
        cos, sin = rope_cache(position_ids, head_dim, c.rope_theta)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        key_index = torch.arange(past_len + q_len, device=input_ids.device)
        query_index = torch.arange(q_len, device=input_ids.device) + past_len
        causal = torch.zeros((q_len, past_len + q_len)).masked_fill(key_index.unsqueeze(0) > query_index.unsqueeze(1), -1e9)
        present = []
        for i, b in enumerate(self.blocks):
            def mm(t, name):
                return torch.matmul(t, getattr(self, f"w_{name}_{i}"))

            h = b.norm1(x)
            B = h.shape[0]
            q = mm(h, "q").view(B, q_len, c.n_heads, head_dim).transpose(1, 2)
            k = mm(h, "k").view(B, q_len, c.n_heads, head_dim).transpose(1, 2)
            v = mm(h, "v").view(B, q_len, c.n_heads, head_dim).transpose(1, 2)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            k = torch.cat((past[2 * i], k), dim=2)
            v = torch.cat((past[2 * i + 1], v), dim=2)
            present += [k, v]
            att = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(head_dim) + causal
            y = torch.matmul(F.softmax(att, dim=-1), v)
            x = x + mm(y.transpose(1, 2).reshape(B, q_len, c.dim), "o")
            h = b.norm2(x)
            x = x + mm(F.silu(mm(h, "gate")) * mm(h, "up"), "down")
        # tabelul rămâne o singură dată în fișier; onnxruntime îl transformă în float la încărcare
        logits = torch.matmul(self.norm(x), self.table.float().t()) * self.scale
        return (logits, *present)


def export_fp32(model, path):
    c = model.config
    head_dim = c.dim // c.n_heads
    wrapper = Exportable(model).eval()
    ids = torch.tensor([[5, 6, 7]])
    past = [torch.zeros(1, c.n_heads, 2, head_dim) for _ in range(2 * c.n_layers)]
    pos = torch.tensor([[2, 3, 4]])
    mask = torch.ones(1, 5, dtype=torch.long)
    in_names = ["input_ids", "attention_mask", "position_ids"]
    out_names = ["logits"]
    dynamic = {"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "total"},
               "position_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}}
    for i in range(c.n_layers):
        for kind in ("key", "value"):
            in_names.append(f"past_key_values.{i}.{kind}")
            out_names.append(f"present.{i}.{kind}")
            dynamic[in_names[-1]] = {0: "batch", 2: "past"}
            dynamic[out_names[-1]] = {0: "batch", 2: "total"}
    torch.onnx.export(wrapper, (ids, mask, pos, *past), path, input_names=in_names, output_names=out_names,
                      dynamic_axes=dynamic, opset_version=17, dynamo=False, do_constant_folding=False)
    # attention_mask nu influențează calculul (o singură conversație, fără umplutură), dar trebuie să existe ca intrare
    m = onnx.load(path)
    if "attention_mask" not in [i.name for i in m.graph.input]:
        info = onnx.helper.make_tensor_value_info("attention_mask", onnx.TensorProto.INT64, ["batch", "total"])
        m.graph.input.insert(1, info)
        onnx.save(m, path)


def quantize(src, dst, bits):
    q = MatMulNBitsQuantizer(onnx.load(src), bits=bits, block_size=32, is_symmetric=True, accuracy_level=4)
    q.process()
    q.model.save_model_to_file(dst, use_external_data_format=False)


def shard(path):
    """Mută greutățile în fișiere .onnx_data de sub 90 MB. Întoarce câte sunt."""
    if os.path.getsize(path) < CHUNK_BYTES:
        return 0
    m = onnx.load(path)
    name = os.path.basename(path) + "_data"
    chunk, used = 0, 0
    files = {}
    for t in m.graph.initializer:
        size = len(t.raw_data)
        if size < 1024:
            continue
        if used and used + size > CHUNK_BYTES:
            chunk, used = chunk + 1, 0
        fname = name if chunk == 0 else f"{name}_{chunk}"
        f = files.get(fname)
        if f is None:
            f = files[fname] = open(os.path.join(os.path.dirname(path), fname), "wb")
        onnx.external_data_helper.set_external_data(t, location=fname, offset=f.tell(), length=size)
        f.write(t.raw_data)
        t.ClearField("raw_data")
        used += size
    for f in files.values():
        f.close()
    with open(path, "wb") as f:
        f.write(m.SerializeToString())
    return len(files)


def run_onnx(path, ids, config):
    """Procesează întâi tot în afară de ultimii 3 tokeni, apoi unul câte unul, ca în browser."""
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    head_dim = config.dim // config.n_heads
    past = [np.zeros((1, config.n_heads, 0, head_dim), np.float32) for _ in range(2 * config.n_layers)]
    pieces = [ids[:-3]] + [[t] for t in ids[-3:]]
    logits, total = [], 0
    for piece in pieces:
        feed = {"input_ids": np.array([piece], np.int64), "attention_mask": np.ones((1, total + len(piece)), np.int64),
                "position_ids": np.arange(total, total + len(piece), dtype=np.int64)[None]}
        for i in range(config.n_layers):
            feed[f"past_key_values.{i}.key"] = past[2 * i]
            feed[f"past_key_values.{i}.value"] = past[2 * i + 1]
        out = sess.run(None, feed)
        logits.append(out[0][0])
        past = out[1:]
        total += len(piece)
    return np.concatenate(logits)


def perplexity(logits, ids):
    t = torch.from_numpy(logits[:-1])
    return math.exp(F.cross_entropy(t, torch.tensor(ids[1:])).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="")
    ap.add_argument("--model", default="/kaggle/working/model.pt")
    ap.add_argument("--out", default="/kaggle/working/web")
    args = ap.parse_args()
    data_dirs = [args.data] if args.data else ["/kaggle/input"]
    data_dir = os.path.dirname(sorted(find_files("val.bin", data_dirs))[0])
    ck = torch.load(args.model, map_location="cpu", weights_only=False)
    config = Config(**ck["config"])
    model = RoGPT(config).eval()
    model.load_state_dict(ck["model"])

    onnx_dir = os.path.join(args.out, "onnx")
    tmp = "/tmp/rogpt_fp32"
    shutil.rmtree(args.out, ignore_errors=True)
    os.makedirs(onnx_dir)
    os.makedirs(tmp, exist_ok=True)
    fp32 = os.path.join(tmp, "model.onnx")
    export_fp32(model, fp32)

    val = np.memmap(os.path.join(data_dir, "val.bin"), dtype=np.uint16, mode="r")
    ids = [int(t) for t in val[5000:5000 + min(384, config.max_len)]]
    with torch.no_grad():
        reference = model(torch.tensor([ids]))[0].numpy()
    report = {"pytorch": perplexity(reference, ids), "onnx_fp32": perplexity(run_onnx(fp32, ids, config), ids)}
    chunks = {}
    for bits, name in ((8, "model_quantized.onnx"), (4, "model_q4.onnx")):
        path = os.path.join(onnx_dir, name)
        quantize(fp32, path, bits)
        report[f"biti_{bits}"] = perplexity(run_onnx(path, ids, config), ids)
        report[f"MB_{bits}"] = round(os.path.getsize(path) / 1e6, 1)
        chunks[name] = shard(path)
        if chunks[name]:
            run_onnx(path, ids, config)  # verifică fișierele împărțite
    print("perplexitate (mai mic = mai bine) și mărimi:", json.dumps(report, indent=2))

    shutil.copy(os.path.join(data_dir, "tokenizer.json"), args.out)
    files = {
        "config.json": {
            "model_type": "llama", "architectures": ["LlamaForCausalLM"], "vocab_size": config.vocab_size,
            "hidden_size": config.dim, "intermediate_size": config.hidden, "num_hidden_layers": config.n_layers,
            "num_attention_heads": config.n_heads, "num_key_value_heads": config.n_heads,
            "max_position_embeddings": config.max_len, "rope_theta": config.rope_theta, "bos_token_id": 0, "eos_token_id": [0, 1],
        },
        "generation_config.json": {"bos_token_id": 0, "eos_token_id": [0, 1], "pad_token_id": 0},
        "tokenizer_config.json": {"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<|endoftext|>",
                                  "eos_token": "<|endoftext|>", "pad_token": "<|endoftext|>", "model_max_length": config.max_len},
    }
    # pe 4 biți dacă pierde sub 3% din calitate, altfel pe 8
    dtype = "q4" if report["biti_4"] <= report["onnx_fp32"] * 1.03 else "q8"
    model_name = "model_q4.onnx" if dtype == "q4" else "model_quantized.onnx"
    wanted = [model_name] + [f"{model_name}_data" + (f"_{i}" if i else "") for i in range(chunks[model_name])]
    files["config.json"]["transformers.js_config"] = {"use_external_data_format": {k: n for k, n in chunks.items() if n}}
    for name, content in files.items():
        with open(os.path.join(args.out, name), "w") as f:
            json.dump(content, f, indent=2)
    listed = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"] + ["onnx/" + n for n in wanted]
    info = {"version": time.strftime("%Y%m%d-%H%M"), "dtype": dtype, "params": model.num_params(),
            "base_tokens": ck.get("base_tokens", 0), "report": report,
            "files": [{"path": p, "bytes": os.path.getsize(os.path.join(args.out, p))} for p in listed]}
    with open(os.path.join(args.out, "rogpt.json"), "w") as f:
        json.dump(info, f, indent=2)
    print("varianta aleasă:", dtype, "| de descărcat:", round(sum(x["bytes"] for x in info["files"]) / 1e6, 1), "MB")
    shutil.make_archive(os.path.join(os.path.dirname(args.out), "rogpt-web"), "zip", args.out)


if __name__ == "__main__":
    main()
