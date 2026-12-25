"""Optional CPU test of right padding and reading the last real hidden state."""

from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaModel

from llama import gather, groups


@torch.inference_mode()
def test():
    torch.manual_seed(89)
    torch.set_num_threads(2)
    ids = [torch.randint(1, 300, (5 + i * 11 % 88,)).tolist() for i in range(157)]
    cfg = LlamaConfig(
        vocab_size=300,
        pad_token_id=0,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_size=64,
        intermediate_size=128,
        attn_implementation="sdpa",
    )
    net = LlamaModel(cfg).eval()
    queue = []
    with patch("llama.DEVICE", "cpu"):
        groups(queue, ids, 0)
    assert sorted(j for t, ix, s, x in queue for j in ix) == list(range(len(ids)))
    mx = 0.0
    for _, ix, _, x in queue:
        assert x.size(1) % 16 == 0
        vals = gather(net(input_ids=x, use_cache=False).last_hidden_state, ix, ids)
        for i, k in enumerate(ix):
            one = net(
                input_ids=torch.tensor([ids[k]]), use_cache=False
            ).last_hidden_state[0, -1]
            mx = max(mx, (vals[i] - one).abs().max().item())
            torch.testing.assert_close(one, vals[i], atol=1e-5, rtol=1e-5)
    print(
        "Verified last real states on",
        len(ids),
        "variable-length inputs. Maximum difference",
        mx,
    )


if __name__ == "__main__":
    test()
