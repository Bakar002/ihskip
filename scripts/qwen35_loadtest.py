"""Qwen3.5-4B load / feasibility test.

Loads Qwen/Qwen3.5-4B through the repo loader (ihskip.core.load_model, which branches to transformers>=5 +
bf16 for the qwen3_5 hybrid), reports architecture, memory, params and generation speed, and checks the
LayerSkipper can be constructed. All output goes to stdout; the Kaggle cell redirects it to a file in
/kaggle/working so a committed run persists it. Run: python -u scripts/qwen35_loadtest.py
"""
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import transformers
from transformers import AutoConfig

NAME = "Qwen/Qwen3.5-4B"
print("tf", transformers.__version__, "| torch", torch.__version__,
      "| cuda", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO_CUDA", flush=True)

cfg = AutoConfig.from_pretrained(NAME)
tc = getattr(cfg, "text_config", cfg)
lt = getattr(tc, "layer_types", None)
print("model_type", cfg.model_type, "| architectures", getattr(cfg, "architectures", None), flush=True)
print("num_hidden_layers", getattr(tc, "num_hidden_layers", None), flush=True)
print("layer_types", lt[:16] if lt else None, flush=True)
print("n_full", (sum(x == "full_attention" for x in lt) if lt else None),
      "| n_linear", (sum(x == "linear_attention" for x in lt) if lt else None), flush=True)

try:
    from ihskip import core as C
    t0 = time.time()
    model, tok = C.load_model(NAME)
    print("loaded_s", round(time.time() - t0), flush=True)
    print("mem_GB", round(torch.cuda.memory_allocated() / 1e9, 2), flush=True)
    print("params_B", round(sum(p.numel() for p in model.parameters()) / 1e9, 2), flush=True)

    sk = C.LayerSkipper(model)
    print("skipper_n_layers", sk.n, flush=True)

    p = tok.apply_chat_template([{"role": "user", "content": "Reply with one word: hello."}],
                                tokenize=False, add_generation_prompt=True, **C.template_kwargs(tok))
    print("has_think", "<think>" in p, flush=True)

    enc = tok(p, return_tensors="pt").to(model.device)
    t0 = time.time()
    with torch.no_grad():
        o = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
    dt = time.time() - t0
    print("ms_per_tok", round(dt / 32 * 1000, 1), flush=True)
    print("out", repr(tok.decode(o[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))[:160], flush=True)
    print("DONE_OK", flush=True)
except Exception as e:
    print("LOAD_FAILED", type(e).__name__, str(e)[:400], flush=True)
    traceback.print_exc()
