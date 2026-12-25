"""Offline tests for the preference intervention and the cached Qwen training path."""

import copy
import json
import re
from collections import Counter, defaultdict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen2Config, Qwen2Model

from scireason import pair_design as design
from scireason import pair_model as training


def value(answer):
    obj = json.loads(answer)
    assert set(obj) == {"answer", "abstain"} and obj["abstain"] is False
    assert type(obj["answer"]) is int
    return obj["answer"]


def test_matched_examples_and_block_balance():
    cfg, items = design.settings()
    rows = [r for r in items if r["split"] == "train"]
    strata = defaultdict(Counter)
    per_block = defaultdict(set)
    for arm in cfg["arms"]:
        triples = list(design.preferences(items, arm))
        assert len(triples) == 384
        for i, row in enumerate(rows):
            x, y = row["values"]
            d = y - x
            pair = triples[2 * i : 2 * i + 2]
            assert [q for q, _, _ in pair] == row["questions"]
            assert [value(a) for _, a, _ in pair] == [x, y]
            wrong = [value(b) for _, _, b in pair]
            sign = 1 if wrong[0] > x else -1
            if arm == "mirrored":
                assert wrong == [y, x]
                assert Counter([x, y] + wrong) == {x: 2, y: 2}
            else:
                assert wrong == [x + sign * d, y + sign * d]
                assert len({x, y, *wrong}) == 3
                if arm == "one_sided":
                    assert sign == 1
                else:
                    per_block[row["block"]].add(sign)
                    if row["family"] == "rate":
                        a, b = (re.findall(r"\d+", q) for q in row["questions"])
                        changed = [j for j in range(2) if a[j] != b[j]]
                        assert len(changed) == 1
                        strata[d, changed[0]][sign] += 1
    assert len(per_block) == 48 and all(len(s) == 1 for s in per_block.values())
    assert len(strata) == 8 and all(c == {-1: 3, 1: 3} for c in strata.values())


def test_labels_follow_candidate_identity_across_presentations():
    _, items = design.settings()
    for row in items:
        if row["split"] != "test":
            continue
        x, y = row["values"]
        for condition in ("compact", "indent", "paraphrase", "one_sided"):
            cases = design.menu(row, condition)
            assert [q for q, *_ in cases] == row["paraphrases" if condition == "paraphrase" else "questions"]
            assert [value((a, b)[gold]) for _, a, b, gold in cases] == [x, y]
            assert [value((a, b)[1 - gold]) for _, a, b, gold in cases] == [
                y,
                row["foil"] if condition == "one_sided" else x,
            ]
            if condition != "one_sided":
                assert cases[0][1:3] == cases[1][1:3]
                assert [row_[-1] for row_ in cases] == [0, 1]
            assert all(("\n" in s) == (condition == "indent") for _, a, b, _ in cases for s in (a, b))
    with pytest.raises(ValueError):
        design.menu(items[0], "unknown")


def test_chat_template_receives_only_one_candidate_and_no_label():
    cfg, items = design.settings()
    pre = training.Prefix.__new__(training.Prefix)
    pre.cfg = cfg
    cases = design.menu(items[0], "compact")
    # The same answer is correct on the first prompt and incorrect on the second.
    for q, candidate, _, _ in cases:
        pre.tokenizer = Mock(return_value={"input_ids": [1, 2]})
        pre.tokenizer.apply_chat_template.return_value = "rendered conversation"
        assert pre.tokens(q, candidate) == [1, 2]
        pre.tokenizer.apply_chat_template.assert_called_once_with(
            [
                {"role": "system", "content": cfg["system"]},
                {"role": "user", "content": q},
                {"role": "assistant", "content": candidate},
            ],
            tokenize=False,
        )
        pre.tokenizer.assert_called_once_with("rendered conversation", add_special_tokens=False)


class TinyPrefix(training.Prefix):
    """Exercise the real cache and optimizer with small synthetic token sequences."""

    def __init__(self, cfg):
        self.cfg, self.device = cfg, "cpu"
        self.provenance = {"fixture": "random-qwen2"}
        self.tokenizer = SimpleNamespace(eos_token_id=2)
        config = Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=1,
            attention_dropout=0.0,
            attn_implementation="sdpa",
        )
        self.model = Qwen2Model(config).cpu().requires_grad_(False).eval()

    def tokens(self, q, a):
        return [3 + len(q) % 20] * (1 + len(q) % 4) + [23] + [int(i) + 3 for i in str(value(a))] + [2]


@pytest.fixture
def tiny():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(6)
            cfg, items = design.settings()
            yield TinyPrefix(dict(cfg, layers=2, rank=2, alpha=4)), items
    finally:
        torch.set_num_threads(threads)


def test_padded_cached_scores_and_gradients_match_full_unpadded_qwen(tiny):
    pre, _ = tiny
    tail = training.RewardTail(pre.model, pre.cfg, 17, "cpu")
    strings = [(q, json.dumps({"answer": n, "abstain": False})) for q in ["Q", "ABC"] for n in [417, 420]]
    summary = pre.build(strings + strings[:1], tail, bs=3)
    assert summary["sequences"] == 4 and summary["max_abs_error"] < 1e-5
    assert not pre.features.requires_grad
    assert pre.last.tolist() == [len(pre.tokens(*s)) - 1 for s in strings]
    assert pre.last.min() < pre.last.max()
    trainable = tail.adapters()
    assert len(trainable) == 2 * 2 * 2 + 1
    # Make the update nonzero so gradients must reach both low-rank factors.
    with torch.no_grad():
        for k, v in trainable.items():
            if k.endswith("up.weight"):
                assert not v.count_nonzero()
                v.normal_(std=0.05)
    features, last = pre.batch([0, 1, 2, 3])
    scores = tail(features, last)
    changed = features.clone()
    changed[torch.arange(features.size(1))[None, :] > last[:, None]] = 42
    torch.testing.assert_close(tail(changed, last), scores, atol=1e-6, rtol=1e-5)

    # Independent reference runs one complete unpadded sequence at a time, with
    # native causal masking and eager attention instead of the custom SDPA path.
    native = copy.deepcopy(pre.model)
    reference = copy.deepcopy(tail)
    native.set_attn_implementation("eager")
    for i, layer in enumerate(reference.layers, 1):
        layer.self_attn.config = native.config
        native.layers[i] = layer
    assert all(layer.self_attn.config._attn_implementation == "eager" for layer in native.layers)
    expected = []
    for s in strings:
        hidden = native(torch.tensor([pre.tokens(*s)]), use_cache=False).last_hidden_state
        expected.append(reference.head(hidden[0, -1]).squeeze())
    expected = torch.stack(expected)
    torch.testing.assert_close(scores, expected, atol=1e-6, rtol=1e-5)
    for prediction in (scores, expected):
        torch.nn.functional.softplus(prediction[1::2] - prediction[::2]).mean().backward()
    for name, param in trainable.items():
        assert name == "head.weight" or name.endswith((".up.weight", ".down.weight"))
        assert param.grad.norm() > 0
        torch.testing.assert_close(param.grad, reference.adapters()[name].grad, atol=1e-6, rtol=1e-4)
    assert all(p.grad is None and not p.requires_grad for p in pre.model.parameters())


def test_fit_matches_schedule_and_chosen_first_objective(tiny, tmp_path, monkeypatch):
    pre, rows = tiny
    cfg, seed = pre.cfg, 17
    monkeypatch.setattr(training, "RUN", tmp_path / "logs")
    monkeypatch.setattr(training, "WEIGHTS", tmp_path / "weights")
    triples = {arm: list(design.preferences(rows, arm)) for arm in cfg["arms"]}
    strings = [(q, s) for group in triples.values() for q, a, b in group for s in (a, b)]
    initial = training.RewardTail(pre.model, cfg, seed, "cpu")
    pre.build(strings, initial, bs=64)
    before = training.fingerprint(dict(pre.model.named_parameters()))
    rng = torch.Generator().manual_seed(seed)
    batches = [b.tolist() for _ in range(3) for b in torch.randperm(384, generator=rng).split(16)]
    finals = set()
    for arm in cfg["arms"]:
        training.fit(pre, rows, arm, seed, cfg)
        record = json.loads((training.RUN / f"{arm}_{seed}.json").read_text())
        assert record["init"] == training.fingerprint(initial.adapters())
        assert record["reloaded"] and record["final"] != record["init"]
        finals.add(record["final"])
        history = record["history"]
        assert [step["indices"] for step in history] == batches
        assert [step["epoch"] for step in history] == [1] * 24 + [2] * 24 + [3] * 24
        assert all(step["grad_norm"] > 0 for step in history)
        first = [triples[arm][i] for i in batches[0]]
        ids = [pre.index[q, s] for q, a, b in first for s in (a, b)]
        logits = initial(*pre.batch(ids)).detach().view(-1, 2)
        loss = -logits.log_softmax(dim=1)[:, 0].mean()
        regularizer = cfg["centering"] * logits.sum(dim=1).square().mean()
        assert history[0]["pair_loss"] == pytest.approx(loss.item())
        assert history[0]["loss"] == pytest.approx((loss + regularizer).item())
    assert len(finals) == 3
    assert training.fingerprint(dict(pre.model.named_parameters())) == before


def test_restore_rejects_missing_adapter_weights(tiny, tmp_path):
    pre, _ = tiny
    model = training.RewardTail(pre.model, pre.cfg, 17, "cpu")
    path = tmp_path / "incomplete.safetensors"
    save_file({"head.weight": model.head.weight.detach()}, str(path))
    with pytest.raises(ValueError, match="Incomplete reward checkpoint"):
        model.restore(path)
