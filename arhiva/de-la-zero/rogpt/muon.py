"""Optimizatorul Muon (Keller Jordan), cu scalarea folosită de Moonshot.
Învață vizibil mai repede decât AdamW la modele mici, deci scoatem mai mult din orele gratis."""
import math

import torch


@torch.no_grad()
def newton_schulz(G, steps=5):
    """G: (n, linii, coloane) cu linii <= coloane. Aproximează partea ortogonală."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    X = X / (X.flatten(1).norm(dim=1)[:, None, None] + 1e-7)
    if G.is_cuda:
        X = X.half()
    for _ in range(steps):
        A = X @ X.transpose(1, 2)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.float()


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=8e-4, momentum=0.95, weight_decay=0.05):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            by_shape = {}
            for p in group["params"]:
                if p.grad is not None:
                    by_shape.setdefault(tuple(p.shape), []).append(p)
            for shape, params in by_shape.items():
                updates = []
                for p in params:
                    g = p.grad.float()
                    state = self.state[p]
                    if "buf" not in state:
                        state["buf"] = torch.zeros_like(g)
                    buf = state["buf"]
                    buf.lerp_(g, 1 - group["momentum"])
                    updates.append(g.lerp(buf, group["momentum"]))
                U = torch.stack(updates)
                tall = shape[0] > shape[1]
                if tall:
                    U = U.transpose(1, 2)
                U = newton_schulz(U)
                if tall:
                    U = U.transpose(1, 2)
                scale = 0.2 * math.sqrt(max(shape))
                for p, u in zip(params, U):
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(u.type_as(p), alpha=-group["lr"] * scale)
