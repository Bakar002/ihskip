"""Qwen3.5 hybrid (Gated-DeltaNet + full attention) compatibility for the REPO LayerSkipper, under transformers>=5.
Tiny random text model, CPU. Validates: skip a DeltaNet layer and a full-attention layer; layer_idx renumbered on
whichever mixer each kept block has; config.layer_types rebuilt to the kept blocks; cached==uncached greedy."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import transformers
assert int(transformers.__version__.split(".")[0]) >= 5, f"run under transformers>=5, got {transformers.__version__}"
import torch
from transformers.models.qwen3_5 import configuration_qwen3_5 as C, modeling_qwen3_5 as M
from ihskip.core import LayerSkipper

def tiny():
    cfg = C.Qwen3_5TextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
        linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4)
    torch.manual_seed(0)
    return M.Qwen3_5ForCausalLM(cfg).eval(), cfg

m0, cfg = tiny()
assert cfg.layer_types == ['linear_attention']*3 + ['full_attention'] + ['linear_attention']*3 + ['full_attention']
sk = LayerSkipper(m0)
assert sk.n == 8 and sk.host is m0.model
ids = torch.randint(0, 128, (1, 6))
kw = dict(max_new_tokens=6, do_sample=False, pad_token_id=0)

for drop, kind in (({2}, "linear"), ({3}, "full")):
    m, _ = tiny()
    sk = LayerSkipper(m)
    kept = sk.set(drop)
    assert kept == 7
    # layer_types rebuilt to the kept blocks, in order, on both the model and the text-model config
    exp = [t for i, t in enumerate(cfg.layer_types) if i not in drop]
    assert m.model.config.layer_types == exp, (kind, m.model.config.layer_types, exp)
    assert m.model.config.num_hidden_layers == 7
    # layer_idx renumbered contiguously on whichever mixer each kept block has
    idxs = [(getattr(l, "self_attn", None) or getattr(l, "linear_attn")).layer_idx for l in m.model.layers]
    assert idxs == list(range(7)), (kind, idxs)
    with torch.no_grad():
        a = m.generate(input_ids=ids, use_cache=True, **kw)
        b = m.generate(input_ids=ids, use_cache=False, **kw)
    assert a.shape == b.shape and bool((a == b).all()), f"{kind}: cached != uncached"
    print(f"skip {kind} {drop}: kept=7, layer_types/idx OK, cached==uncached OK")
print("ALL OK")
