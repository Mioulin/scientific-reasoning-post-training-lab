"""Train LoRA q/v in the last decoder block. Reuse its frozen input."""

import copy
import json
import os
from pathlib import Path

import torch
from torch import nn

from features import setup
from fitting import CACHE, OUT, SEEDS, cached, digest, predict, save, suite

DEV = "mps"


class LoRA(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.down = nn.Linear(layer.in_features, 8, bias=False)
        self.up = nn.Linear(8, layer.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.layer(x) + 2 * self.up(self.down(x))


class Source:
    def __init__(self):
        self.data = cached("small")
        meta = json.loads((CACHE / "small_meta.json").read_text())
        path = CACHE / "prefix.pt"
        if digest(path) != meta["prefix_sha"]:
            raise ValueError("Wrong prefix")
        self.h = torch.load(path, map_location="cpu", weights_only=True).to(DEV)
        self.pos = self.data["positions"].to(DEV)
        _, base = setup(Path(os.environ["SMODEL"]), False)
        self.layer = base.model.layers[-1]
        self.norm = base.model.norm
        self.rope = base.model.rotary_emb
        self.p = torch.arange(self.h.size(1), device=DEV).unsqueeze(0)
        self.rot = self.rope(self.h[:1], self.p)


class Tail(nn.Module):
    def __init__(self, source, col):
        super().__init__()
        self.src = source
        self.col = col
        self.head = nn.Parameter(torch.empty(896).normal_(0, 0.002))
        # Only the attention wrappers change. All base weights stay frozen.
        self.layer = copy.copy(source.layer)
        self.layer._modules = source.layer._modules.copy()
        attn = copy.copy(source.layer.self_attn)
        attn._modules = source.layer.self_attn._modules.copy()
        self.layer.self_attn = attn
        attn.q_proj = LoRA(attn.q_proj)
        attn.v_proj = LoRA(attn.v_proj)
        self.to(DEV)
        self.eval()

    def forward(self, ix):
        ii = ix.to(DEV)
        h = self.src.h[ii]
        k = self.src.pos[ii, self.col]
        attn, _ = self.layer.self_attn(
            hidden_states=self.layer.input_layernorm(h),
            attention_mask=None,
            position_ids=self.src.p,
            position_embeddings=self.src.rot,
            use_cache=False,
        )
        # Token-wise MLP is needed only at the selected causal position.
        j = torch.arange(len(ix), device=DEV)
        u = h[j, k] + attn[j, k]
        return (
            self.src.norm(u + self.layer.mlp(self.layer.post_attention_layernorm(u)))
            @ self.head
        )

    def direct(self, index):
        # Full unpadded native decoder, including its complete MLP.
        n = int(self.src.data["positions"][index, 1]) + 1
        h = self.src.h[index : index + 1, :n]
        pos = self.src.p[:, :n]
        x = self.layer(
            h,
            position_ids=pos,
            position_embeddings=self.src.rope(h, pos),
            attention_mask=None,
            use_cache=False,
        )
        return (
            self.src.norm(x)[0, self.src.data["positions"][index, self.col]] @ self.head
        )


def verify(source, col):
    torch.manual_seed(SEEDS[0])
    m = Tail(source, col)
    ix = torch.tensor([0, 1, 13, 812, 1446, 1635, 2412, 3997])
    p = predict(m, ix)
    clean = float(
        (p - (source.data["states"][ix, col] @ m.head.detach().cpu())).abs().max()
    )
    with torch.no_grad():
        for layer in (m.layer.self_attn.q_proj, m.layer.self_attn.v_proj):
            layer.up.weight.copy_(
                torch.empty(layer.up.weight.shape).normal_(0, 0.01).to(DEV)
            )
    params = [p for p in m.parameters() if p.requires_grad]
    a = m(ix)
    grad_a = torch.cat([g.flatten() for g in torch.autograd.grad(a.sum(), params)])
    b = torch.stack([m.direct(i) for i in ix.tolist()])
    grad_b = torch.cat([g.flatten() for g in torch.autograd.grad(b.sum(), params)])
    err = float((a - b).detach().abs().max())
    rel = float((grad_b - grad_a).norm() / grad_b.norm())
    if not (clean < 0.002 and err < 0.002 and rel < 0.002):
        raise ValueError((clean, err, rel))
    return {
        "indices": ix.tolist(),
        "frozen_max_abs": clean,
        "adapter_max_abs": err,
        "gradient_relative_l2": rel,
    }


if __name__ == "__main__":
    source = Source()
    for col, label in [(1, "lora_end"), (0, "lora_digit")]:
        comparison = verify(source, col)
        print(label, comparison, flush=True)
        save(OUT / "checks" / (label + ".json"), comparison)
        suite(lambda col=col: Tail(source, col), label, False)
