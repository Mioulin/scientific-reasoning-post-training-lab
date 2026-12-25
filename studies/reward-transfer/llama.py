"""Stream Llama weights while grouping real inputs by length. Outputs ignore right padding."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from design import DATA, ROOT, digest, get, save
from score import DEVICE, DTYPE, add_batches, filecheck, input_check, stream, tokenize


class BoundedQueue(list):
    """Bound the number of Metal command buffers in flight on the shared machine."""

    def __iter__(self):
        for n, batch in enumerate(super().__iter__(), 1):
            yield batch
            if n % 6 == 0:
                torch.mps.synchronize()
                if torch.mps.driver_allocated_memory() > 6_000_000_000:
                    torch.mps.empty_cache()


def groups(queue, ids, pad):
    order = sorted(range(len(ids)), key=lambda j: len(ids[j]))
    for k in range(0, len(order), 32):
        ix = order[k : k + 32]
        length = ((max(len(ids[j]) for j in ix) + 15) // 16) * 16
        padded = [ids[j] + [pad] * (length - len(ids[j])) for j in ix]
        queue.append(["study", ix, False, torch.tensor(padded, device=DEVICE)])


def gather(z, idx, tokens):
    # Causal SDPA cannot attend to pads appended AFTER the scored token.
    pos = torch.tensor([len(tokens[j]) - 1 for j in idx], device=z.device)
    assert z.size(0) == len(idx) and max(len(tokens[j]) for j in idx) <= z.size(1)
    return z[torch.arange(len(idx), device=z.device), pos]


@torch.inference_mode()
def run(name, path):
    torch.set_num_threads(1)
    filecheck(name, path)
    ids, profile, indices, tok = input_check(name, path)
    samples = []
    for domain in ["gsm", "math", "science"]:
        subset = [
            p
            for b, p in zip(get(DATA / "items.json"), indices["panels"], strict=True)
            if b["domain"] == domain
        ]
        for step, kind in enumerate(["gold", "wrong", "gold", "wrong"]):
            samples.append(subset[step * len(subset) // 4]["views"][kind])
    start = time.monotonic()
    replay = get(DATA / "replay.json")
    pilot = [None] * len(replay["pairs"])
    delta = DATA / (name + "_updates.npz")
    assert digest(delta) == get(delta.with_suffix(".json"))["sha256"]
    with np.load(delta, allow_pickle=False) as f:
        updates = torch.from_numpy(f["updates"])
    originals = torch.zeros((len(ids), updates.size(1)), dtype=DTYPE)
    native = torch.full((len(ids),), float("nan"))
    single = {}
    for step, (first, last) in enumerate(profile["chunks"]):
        queue = BoundedQueue()
        if step == 0:
            add_batches(queue, "replay", tokenize(tok, replay["pairs"]))
        groups(queue, ids[first:last], tok.pad_token_id)
        for pair in samples:
            for j in pair:
                if first <= j < last:
                    queue.append(
                        [
                            "study",
                            [j - first],
                            True,
                            torch.tensor([ids[j]], device=DEVICE),
                        ]
                    )
        print(
            "chunk",
            step + 1,
            "batches",
            len(queue),
            "processed tokens",
            sum(x.numel() for _, _, _, x in queue),
            flush=True,
        )
        net = stream(path, tok, queue, start)
        assert net.score.bias is None
        w = net.score.weight.flatten().cpu().double()
        if step == 0:
            weight = w
        else:
            assert torch.equal(weight, w)
        for tag, idx, solo, x in queue:
            if tag == "replay":
                for j, z in zip(
                    idx, net.score(x)[:, -1, 0].float().tolist(), strict=True
                ):
                    pilot[j] = z
            elif solo:
                single[first + idx[0]] = float(net.score(x)[0, -1, 0])
            else:
                ii = [first + j for j in idx]
                originals[ii] = gather(x, ii, ids).cpu()
                native[ii] = gather(net.score(x), ii, ids).flatten().float().cpu()
        if pilot != replay[name]["scores"]:
            raise ValueError("Pilot reference mismatch")
        del x, net, queue
        torch.mps.synchronize()
        torch.mps.empty_cache()
    results = originals.double() @ (weight + updates).T
    assert (
        torch.isfinite(native).all()
        and torch.isfinite(results).all()
        and (originals.float().norm(dim=1) > 0).all()
    )
    checks = []
    for i, j in samples:
        a, b = float(native[i]), float(native[j])
        c, d = single[i], single[j]
        checks.append(
            {
                "pair": [i, j],
                "batched": [a, b],
                "single": [c, d],
                "agree": bool(np.sign(a - b) == np.sign(c - d)),
            }
        )
    dest = ROOT / "results" / (name + ".npz")
    np.savez_compressed(
        dest, scores=results.T.contiguous().numpy(), native=native.numpy()
    )
    save(
        dest.with_suffix(".json"),
        {
            "name": name,
            "scores": digest(dest),
            "updates": digest(delta),
            "profile": profile,
            "samples": checks,
            "replayed": len(pilot),
            "inputs": digest(DATA / "indices.json"),
            "code": digest(__file__),
            "stream_code": digest(ROOT / "score.py"),
            "seconds": round(time.monotonic() - start, 2),
        },
    )
    print("verified", name, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["tulu", "sky_llama"])
    p.add_argument("path", type=Path)
    opt = p.parse_args()
    run(opt.name, opt.path)
