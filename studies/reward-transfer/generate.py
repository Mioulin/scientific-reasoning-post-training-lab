"""Generate one clean numerical answer pool per source question, without solutions or IDs."""

import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from design import DATA, clean, digest, inventory, save


def sample(net, tok, text, index):
    d = "mps"
    gen = torch.Generator().manual_seed(893123 + index)
    ids = tok.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    logits = net(
        input_ids=torch.tensor([ids], device=d), use_cache=True, logits_to_keep=1
    )
    pool = [""] * 16
    digit = [tok.encode(str(j), add_special_tokens=False) for j in range(10)]
    assert all(len(t) == 1 for t in digit)
    allowed = [j[0] for j in digit] + [151645, 151643]
    live = [True] * 16
    for step in range(5):
        probs = logits.logits[:, -1].float().cpu()[:, allowed] / 0.85
        if step == 0:
            probs[:, 10:] = -torch.inf
        draws = (
            torch.multinomial(
                probs.softmax(-1),
                16 if step == 0 else 1,
                replacement=True,
                generator=gen,
            )
            .flatten()
            .tolist()
        )
        for j, n in enumerate(draws):
            if live[j] and n < 10:
                pool[j] += str(n)
                if pool[j] == "0":
                    live[j] = False
            else:
                live[j] = False
        if not any(live) or step == 4:
            break
        cache = logits.past_key_values
        if step == 0:
            cache.batch_repeat_interleave(16)
        logits = net(
            input_ids=torch.tensor([[allowed[n]] for n in draws], device=d),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
    return pool


@torch.inference_mode()
def main():
    source = Path(os.environ["GEN5"])
    manifest = json.loads((DATA / "generator.json").read_text())
    for file, sha in manifest["files"].items():
        assert digest(source / file) == sha
    tok = AutoTokenizer.from_pretrained(
        source, local_files_only=True, trust_remote_code=False
    )
    net = AutoModelForCausalLM.from_pretrained(
        source,
        trust_remote_code=False,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.float32,
        device_map={"": "mps"},
        attn_implementation="sdpa",
    )
    net.requires_grad_(False).eval()
    prompts = [(r["id"], clean(r["q"])) for r in inventory() if r["domain"] == "gsm"]
    pools = {}
    for k, (key, q) in enumerate(prompts):
        pools[key] = sample(net, tok, q, int(key.split(":")[1]))
        if not (k + 1) % 8:
            print("Sampled", k + 1, flush=True)
    out = Path(os.environ["TMP5"]) / "draws.json"
    save(out, pools)
    print("Draws", digest(out))


if __name__ == "__main__":
    main()
