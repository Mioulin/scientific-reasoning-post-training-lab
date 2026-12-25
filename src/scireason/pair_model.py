"""Local Qwen reward fitting with frozen prefix reuse and explicit causal scoring."""

import copy
import hashlib
import json
import platform
import time
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from .pair_design import CONFIG, RUN, preferences, save, settings, sha
from .pairs import ROOT

WEIGHTS = Path("checkpoints/pairs")
BASE_HASH = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"


class Delta(nn.Module):
    """Rank-r update with a zero initial contribution on a frozen linear map."""

    def __init__(self, base, cfg):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, cfg["rank"], bias=False)
        self.up = nn.Linear(cfg["rank"], base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)
        self.scale = cfg["alpha"] / cfg["rank"]

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * self.scale


def layers_forward(layers, rotary, x):
    positions = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
    rot = rotary(x, positions)
    # SDPA applies causal attention. Right padding is strictly after the gathered token.
    for layer in layers:
        x = layer(x, position_ids=positions, position_embeddings=rot, attention_mask=None, use_cache=False)
    return x


class RewardTail(nn.Module):
    def __init__(self, model, cfg, seed, device):
        super().__init__()
        torch.manual_seed(seed)
        self.layers = copy.deepcopy(model.layers[-cfg["layers"] :])
        self.rotary = model.rotary_emb
        self.norm = model.norm
        for block in self.layers:
            att = block.self_attn
            att.q_proj = Delta(att.q_proj, cfg)
            att.v_proj = Delta(att.v_proj, cfg)
        self.head = nn.Linear(model.config.hidden_size, 1, bias=False)
        nn.init.normal_(self.head.weight, std=0.02)
        self.to(device)

    def forward(self, x, last):
        h = layers_forward(self.layers, self.rotary, x)
        indices = torch.arange(x.shape[0], device=x.device)
        return self.head(self.norm(h[indices, last])).squeeze(-1)

    def adapters(self):
        return {k: v for k, v in self.named_parameters() if v.requires_grad}

    def restore(self, path):
        state = load_file(str(path))
        if set(state) != set(self.adapters()):
            raise ValueError("Incomplete reward checkpoint")
        with torch.no_grad():
            for k, v in self.adapters().items():
                v.copy_(state[k])
        return self.eval()


class Prefix:
    def __init__(self, cache, cfg, device):
        self.cfg = cfg
        self.device = device
        spec = json.loads(Path("configs/model.json").read_text())
        root = (
            Path(cache) / ("models--" + spec["model_id"].replace("/", "--")) / "snapshots" / spec["revision"]
        )
        if sha(root / "model.safetensors") != BASE_HASH:
            raise ValueError("Unexpected Qwen weights")
        self.tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
        self.model = (
            AutoModel.from_pretrained(
                root, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa"
            )
            .requires_grad_(False)
            .to(device)
            .eval()
        )
        if self.model.config.use_sliding_window or self.model.config.attention_dropout != 0:
            raise ValueError("Expected full causal attention with zero dropout")
        self.provenance = {
            "model": spec["model_id"],
            "revision": spec["revision"],
            "base_sha256": BASE_HASH,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "device": device,
            "python": platform.python_version(),
            "machine": platform.machine(),
            "config_sha256": sha(CONFIG),
            "data_sha256": cfg["items_sha256"],
            "source": {
                p: sha(Path(__file__).parent / p)
                for p in ["pair_model.py", "pair_design.py", "pairs.py", "data.py"]
            },
        }

    def tokens(self, q, a):
        conv = [
            {"role": "system", "content": self.cfg["system"]},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ]
        text = self.tokenizer.apply_chat_template(conv, tokenize=False)
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def build(self, strings, tail, bs=16):
        unique = list(dict.fromkeys(strings))
        self.index = {t: i for i, t in enumerate(unique)}
        tokens = [self.tokens(*s) for s in unique]
        width = max(map(len, tokens))
        if width > 128:
            raise ValueError("Unexpected input length")
        self.last = torch.tensor([len(t) - 1 for t in tokens], dtype=torch.long)
        ids = torch.tensor([t + [self.tokenizer.eos_token_id] * (width - len(t)) for t in tokens])
        self.features = torch.empty((len(tokens), width, self.model.config.hidden_size))
        elapsed = time.monotonic()
        for i in range(0, len(tokens), bs):
            inp = ids[i : i + bs].to(self.device)
            values = layers_forward(
                self.model.layers[: -self.cfg["layers"]], self.model.rotary_emb, self.model.embed_tokens(inp)
            )
            self.features[i : i + bs].copy_(values.cpu())
            if i % 512 == 0:
                print("prefix", i, len(tokens), round(time.monotonic() - elapsed, 1), flush=True)
        checks = []
        for i in sorted(
            {0, len(tokens) // 2, len(tokens) - 1, int(self.last.argmin()), int(self.last.argmax())}
        ):
            # Reference implementation: native model, unpadded, complete single example.
            h = self.model(
                ids[i : i + 1, : len(tokens[i])].to(self.device), use_cache=False
            ).last_hidden_state
            expected = tail.head(h[:, -1]).item()
            actual = tail(*self.batch([i])).item()
            checks.append(abs(actual - expected))
        if max(checks) > 0.003:
            raise RuntimeError(f"Prefix equivalence failed {checks}")
        return {
            "sequences": len(tokens),
            "width": width,
            "elapsed_s": time.monotonic() - elapsed,
            "max_abs_error": max(checks),
            "reference_checks": len(checks),
        }

    def batch(self, indices):
        return self.features[indices].to(self.device), self.last[indices].to(self.device)


def train_indices(pre, rows, arm):
    return torch.tensor([[pre.index[q, g], pre.index[q, b]] for q, g, b in preferences(rows, arm)])


def fingerprint(params):
    h = hashlib.sha256()
    for name, v in sorted(params.items()):
        h.update(name.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def fit(pre, rows, arm, seed, cfg):
    key = f"{arm}_{seed}"
    out = RUN / f"{key}.json"
    target = WEIGHTS / (key + ".safetensors")
    if out.exists():
        prior = json.loads(out.read_text())
        if prior["provenance"] != pre.provenance or prior["adapter_sha256"] != sha(target):
            raise RuntimeError("Stale run. Use a fresh checkout for changed code or weights.")
        print("verified saved fit", key, flush=True)
        return
    net = RewardTail(pre.model, cfg, seed, pre.device).train()
    params = net.adapters()
    first = fingerprint(params)
    opt = torch.optim.AdamW(params.values(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], foreach=False)
    ix = train_indices(pre, rows, arm)
    order = torch.Generator().manual_seed(seed)
    history = []
    start = time.monotonic()
    for epoch in range(cfg["epochs"]):
        perm = torch.randperm(len(ix), generator=order)
        for batch in perm.split(cfg["batch"]):
            opt.zero_grad(set_to_none=True)
            chosen, rejected = net(*pre.batch(ix[batch].flatten())).view(-1, 2).unbind(1)
            logistic = F.softplus(rejected - chosen).mean()
            loss = logistic + cfg["centering"] * (chosen + rejected).square().mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                list(params.values()), cfg["max_grad_norm"], error_if_nonfinite=True
            )
            opt.step()
            history.append(
                {
                    "step": len(history) + 1,
                    "epoch": epoch + 1,
                    "loss": loss.item(),
                    "grad_norm": norm.item(),
                    "pair_loss": logistic.item(),
                    "indices": batch.tolist(),
                }
            )
        print(
            key,
            epoch + 1,
            "updates",
            len(history),
            "loss",
            round(loss.item(), 5),
            "seconds",
            round(time.monotonic() - start, 2),
            flush=True,
        )
    final = fingerprint(params)
    if first == final or len(history) != 72:
        raise RuntimeError("Unexpected training state")
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in params.items()}, str(target))
    restored = RewardTail(pre.model, cfg, seed, pre.device).restore(target)
    if fingerprint(restored.adapters()) != final:
        raise RuntimeError("Checkpoint round trip failed")
    save(
        out,
        {
            "arm": arm,
            "seed": seed,
            "trainable": sum(v.numel() for v in params.values()),
            "init": first,
            "final": final,
            "adapter_sha256": sha(target),
            "provenance": pre.provenance,
            "seconds": time.monotonic() - start,
            "history": history,
            "reloaded": True,
        },
    )


def train(cache, device):
    cfg, rows = settings()
    pre = Prefix(cache, cfg, device)
    train_strings = [(q, a) for arm in cfg["arms"] for q, g, b in preferences(rows, arm) for a in (g, b)]
    info = pre.build(train_strings, RewardTail(pre.model, cfg, 0, device))
    print(info, flush=True)
    save(ROOT / "train_prefix.json", info)
    for seed in cfg["seeds"]:
        for arm in cfg["arms"]:
            fit(pre, rows, arm, seed, cfg)
