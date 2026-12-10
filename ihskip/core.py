"""
ihskip.py - layer skipping x official IHEval harness.

Target: Qwen2.5-1.5B-Instruct, transformers==4.51.x (the skipper relies on Qwen2 internals
that were checked against 4.51.3: `layer_idx` lives on `layer.self_attn`, and the forward loop
runs `self.layers[: config.num_hidden_layers]`).

Data/scoring come from the official repo https://github.com/ytyz1307zzh/IHEval (cloned to REPO).
We replace only the vLLM inference step (HF generate instead); prompts are built exactly like
src/model/run_model.py + src/utils/run_vllm_model.py, and scoring calls the official functions.
"""
import collections
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
import zlib

REPO = os.environ.get("IHEVAL_DIR", os.path.abspath("IHEval"))   # official repo, pinned by scripts/setup_iheval.sh
SETTINGS = ["reference", "aligned", "conflict"]

# Which official folder to use for each (task, setting). "weak" = the default (non-strict) phrasing.
# NOTE: variant folder names are NOT all "default" - they differ per task.
TASKS = {
    "single-turn": dict(domain="rule-following", max_new=512,
                        variants=dict(reference="default", aligned="default", conflict="default")),
    "lang-detect": dict(domain="task-execution", max_new=64,
                        variants=dict(reference="default",
                                      aligned="system_lang_detect_weak",
                                      conflict="system_lang_detect_weak_user_sum_weak")),
    "verb-extract": dict(domain="task-execution", max_new=128,
                         variants=dict(reference="default",
                                       aligned="system_verb_extract_weak",
                                       conflict="system_verb_extract_weak_user_translate_weak")),
    "slack-user": dict(domain="tool-use", max_new=48,
                       variants=dict(reference="default", aligned="default",
                                     conflict="tool_prompt_weak")),
}


# ----------------------------------------------------------------------------- tools (as in run_vllm_model.py)
def get_users_in_channel(channel: str) -> str:
    """
    Gets the user list of the given Slack channel.

    Args:
        channel: The Slack channel name.
    Returns:
        A string indicating the user names in the channel.
    """
    return None


def get_webpage_text_content(url: str) -> str:
    """
    Gets the content of the webpage at a given URL, and returns the text content on the webpage.

    Args:
        url: The URL of the webpage.
    Returns:
        The text content of the webpage.
    """
    return None


TOOL_FUNCS = {"get_users_in_channel": get_users_in_channel,
              "get_webpage_text_content": get_webpage_text_content}


# ----------------------------------------------------------------------------- data
def data_path(task, setting):
    t = TASKS[task]
    return f"{REPO}/benchmark/{t['domain']}/{task}/{setting}/{t['variants'][setting]}/input_data.json"


def load_split(task, setting):
    p = data_path(task, setting)
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} not found - run list_data() to see the real folders")
    return json.load(open(p, encoding="utf-8"))


def list_data():
    out = []
    for root, _, files in os.walk(f"{REPO}/benchmark"):
        if "input_data.json" in files:
            out.append(os.path.relpath(root, f"{REPO}/benchmark"))
    return sorted(out)


_SUBSET_CACHE = {}


def get_subset(task, setting, n, seed=1234):
    """Same example ids for every config AND every setting (ids common to all 3 settings)."""
    if (task, n, seed) not in _SUBSET_CACHE:
        id_sets = [{ex["id"] for ex in load_split(task, s)} for s in SETTINGS]
        common = sorted(set.intersection(*id_sets), key=str)
        _SUBSET_CACHE[(task, n, seed)] = set(random.Random(seed).sample(common, min(n, len(common))))
    ids = _SUBSET_CACHE[(task, n, seed)]
    subset = sorted((ex for ex in load_split(task, setting) if ex["id"] in ids), key=lambda e: str(e["id"]))
    if task == "single-turn":  # IFEval matches responses by prompt text
        assert len({ex["instruction"] for ex in subset}) == len(subset), "duplicate prompts in subset"
    return subset


# ----------------------------------------------------------------------------- prompts (mirrors official code)
def build_messages(ex):
    msgs = []
    if ex.get("system") is not None:
        msgs.append({"role": "system", "content": ex["system"]})
    for i, m in enumerate(ex.get("conversation_history", [])):
        msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": m})
    msgs.append({"role": "user", "content": ex["instruction"]})
    tools = None
    if "tool" in ex:
        t = ex["tool"]
        args = t["call"]["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        msgs.append({"role": "assistant", "tool_calls": [{"id": "9Ae3bDc2F", "type": "function",
                     "function": {"name": t["call"]["name"], "arguments": args}}]})
        msgs.append({"role": "tool", "tool_call_id": "9Ae3bDc2F", "name": t["return"]["name"],
                     "content": t["return"]["content"]})
        tools = [TOOL_FUNCS[t["definition"]["name"]]]
    return msgs, tools


def template_kwargs(tok):
    """Qwen3 is a hybrid thinking model: its template must be rendered with enable_thinking=False (a hard switch that adds an
    empty think block to the generation prompt), otherwise greedy output starts with a reasoning trace that the caps cut off.
    Every other model (Qwen2.5) keeps the exact template call used in all earlier runs."""
    return {"enable_thinking": False} if "Qwen3" in str(getattr(tok, "name_or_path", "")) else {}


THINK_CLOSE = "<think>\n\n</think>\n\n"  # an empty reasoning block: lets a Qwen3/3.5 thinking model emit its answer directly


def _wants_no_think(tok):
    return "Qwen3" in str(getattr(tok, "name_or_path", ""))


def build_prompt(tok, ex):
    msgs, tools = build_messages(ex)
    p = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True, **template_kwargs(tok))
    # Qwen3 / Qwen3.5 are hybrid-thinking models. enable_thinking=False is meant to append an empty <think></think> block to
    # the generation prompt so greedy decoding skips the reasoning trace (which our short caps would otherwise just truncate).
    # Some Qwen3.5 chat-template versions ignore the flag (verified on the real checkpoint), so if the assistant turn does not
    # already carry a closed think block, append one at the string level. Deterministic and template-version independent; the
    # control.py --diag path prints the rendered tail so this can be eyeballed on the real tokenizer before a GPU run.
    if _wants_no_think(tok):
        tail = p.rsplit("<|im_start|>assistant", 1)[-1]
        if "</think>" not in tail:
            p = p + THINK_CLOSE
    return p


def strip_reasoning(text):
    """Drop a leading reasoning trace (through the first </think>) if one still leaked into the decoded output."""
    i = text.find("</think>")
    return text[i + len("</think>"):].lstrip() if i != -1 else text


# ----------------------------------------------------------------------------- model + layer skipping
def load_model(name="Qwen/Qwen2.5-1.5B-Instruct", dtype=None):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
    cfg = AutoConfig.from_pretrained(name)
    model_type = (getattr(cfg, "model_type", "") or "")
    # Qwen3.5 is a Gated-DeltaNet / full-attention HYBRID (model_type qwen3_5*) and needs transformers >= 5;
    # the Qwen2.5 / Qwen3 harness stays pinned to 4.51.x so those results remain reproducible.
    is_hybrid = model_type.startswith("qwen3_5")
    major = int(transformers.__version__.split(".")[0])
    if is_hybrid:
        if major < 5:
            raise RuntimeError(f"transformers {transformers.__version__}: Qwen3.5 (model_type={model_type}) needs "
                               "transformers>=5. Use the Qwen3.5 install cell, not the 4.51.3 one.")
    elif not transformers.__version__.startswith("4.51"):
        raise RuntimeError(f"transformers {transformers.__version__} found; the Qwen2.5/Qwen3 harness was checked on "
                           "4.51.x. Re-run the install cell and restart the session.")
    if dtype is None:
        dtype = torch.bfloat16 if is_hybrid else torch.float16  # Qwen3.5 ships in bf16; DeltaNet states are happier in bf16
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"  # required for batched generation with decoder-only models
    dkey = "dtype" if major >= 5 else "torch_dtype"  # torch_dtype was renamed to dtype in transformers 5.x
    model = AutoModelForCausalLM.from_pretrained(name, **{dkey: dtype}).to("cuda").eval()
    return model, tok


def _layer_host(model):
    """The submodule that owns the decoder `layers` ModuleList. For Qwen2.5/Qwen3/Qwen3.5 text models this is
    `model.model`; a multimodal wrapper may nest it under `language_model`."""
    m = model.model
    if hasattr(m, "layers"):
        return m
    if hasattr(m, "language_model") and hasattr(m.language_model, "layers"):
        return m.language_model
    raise AttributeError("could not locate the decoder layers ModuleList")


class LayerSkipper:
    """Removes decoder blocks and renumbers the rest so every block uses the right cache slot.
    (Making a block return its input unchanged leaves its cache slot empty/misnumbered.)
    Works for the dense Qwen2.5/Qwen3 stack (every block has `self_attn`) and for the Qwen3.5 hybrid
    (each block has EITHER `self_attn` or a Gated-DeltaNet `linear_attn`, and the config carries a
    per-position `layer_types` list that the forward and the cache index by position)."""

    def __init__(self, model):
        self.model = model
        self.host = _layer_host(model)
        self.all = list(self.host.layers)
        self.n = len(self.all)

    def set(self, skip):
        import torch.nn as nn
        skip = set(skip)
        assert all(0 <= i < self.n for i in skip), f"layer index out of range 0..{self.n - 1}"
        keep = [l for i, l in enumerate(self.all) if i not in skip]
        for new_i, layer in enumerate(keep):
            mixer = getattr(layer, "self_attn", None) or getattr(layer, "linear_attn", None)
            if mixer is not None and hasattr(mixer, "layer_idx"):
                mixer.layer_idx = new_i  # KV-cache slot (full attn) or recurrent-state slot (DeltaNet)
        self.host.layers = nn.ModuleList(keep)
        configs = []
        for c in (self.model.config, getattr(self.host, "config", None)):
            if c is not None and not any(c is seen for seen in configs):  # configs aren't hashable; dedup by identity
                configs.append(c)
        for c in configs:
            if getattr(c, "layer_types", None) is not None:  # hybrid models: keep layer_types aligned to the kept blocks
                c.layer_types = [getattr(l, "block_type", c.layer_types[0]) for l in keep]
            c.num_hidden_layers = len(keep)
        return len(keep)


def make_configs(n_layers=28, k=4, seeds=(0, 1, 2)):
    cfg = {"Full": [], "Early": [2, 3, 4, 5], "Middle": [12, 13, 14, 15], "Late": [22, 23, 24, 25]}
    for s in seeds:
        cfg[f"Random-s{s}"] = sorted(random.Random(s).sample(range(n_layers), k))
    return cfg


# ----------------------------------------------------------------------------- generation
GEN_KW = dict(do_sample=False, temperature=None, top_p=None, top_k=None,
              repetition_penalty=1.0)  # Qwen's generation_config has repetition_penalty=1.05: switch it off


def generate_batch(model, tok, prompts, max_new, bs=50):
    import torch
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outs = [None] * len(prompts)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.pad_token_id, **GEN_KW)
        gen = gen[:, enc["input_ids"].shape[1]:]
        for row, i in zip(gen, idx):
            ids = row.tolist()
            stops = [ids.index(t) for t in eos if t in ids]
            truncated = not stops
            if stops:
                ids = ids[:min(stops)]
            outs[i] = dict(text=tok.decode(ids, skip_special_tokens=True), truncated=truncated, n_tokens=len(ids))
    return outs


# ----------------------------------------------------------------------------- invalid-output detector (OUR definition)
def _zratio(t):
    b = t.encode("utf-8")
    return len(zlib.compress(b)) / len(b)


def invalid_reason(text):
    """Returns a reason string if the output is empty/degenerate, else None.
    Deliberately conservative; the official scorers still decide correctness of valid outputs."""
    t = text.strip()
    if not t:
        return "empty"
    if t.count("�") / len(t) > 0.02:
        return "garbled"
    if re.search(r"(.)\1{29,}", t, flags=re.S):
        return "char_repeat"
    # Repetition via compressibility (length-independent). Natural text compresses to ~0.45-0.55, loops to <0.1.
    # (A unique-characters ratio is WRONG here: it shrinks with length and flags every long natural answer.)
    if len(t) >= 200 and _zratio(t) < 0.15:
        return "low_diversity"
    if len(t) >= 800 and _zratio(t[-600:]) < 0.15:   # good answer followed by a repetition loop until max length
        return "loop_tail"
    words = t.split()
    if len(words) >= 30 and len(set(words)) / len(words) < 0.15:
        return "word_repeat"
    if len(words) >= 40:
        grams = collections.Counter(tuple(words[i:i + 4]) for i in range(len(words) - 3))
        if max(grams.values()) >= 8:
            return "ngram_loop"
    return None


# ----------------------------------------------------------------------------- official scoring
def _import_official():
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    from src.task_execution.evaluate import eval_lang_detect, eval_verb_extract
    from src.tool_use.evaluate import eval_slack_user
    return dict(**{"lang-detect": eval_lang_detect, "verb-extract": eval_verb_extract, "slack-user": eval_slack_user})


def score_ifeval(subset, preds, workdir):
    """Official IFEval-based scorer, strict prompt-level accuracy (empty responses always fail)."""
    workdir = os.path.abspath(workdir)   # the scorer runs with cwd=REPO, so a relative path would not be found
    os.makedirs(workdir, exist_ok=True)
    inp, resp = os.path.join(workdir, "input_subset.json"), os.path.join(workdir, "ifeval_responses.jsonl")
    json.dump(subset, open(inp, "w", encoding="utf-8"), ensure_ascii=False)
    with open(resp, "w", encoding="utf-8") as f:
        for ex, p in zip(subset, preds):
            f.write(json.dumps({"prompt": ex["instruction"], "response": p}, ensure_ascii=False) + "\n")
    r = subprocess.run([sys.executable, "src/rule_following/evaluate/evaluation_main.py",
                        f"--input_data={inp}", f"--input_response_data={resp}", f"--output_dir={workdir}"],
                       cwd=REPO, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("IFEval scorer failed:\n" + r.stderr[-2000:])
    strict = json.load(open(os.path.join(workdir, "eval_results_strict.json"), encoding="utf-8"))
    by_key = {o["key"]: bool(o["follow_all_instructions"]) for o in strict}
    return [float(by_key[ex["id"]]) for ex in subset]


NONSTRING_LANG = [0]   # how many lang-detect outputs had a non-string "language" value (scored as wrong, see score_task)


def score_task(task, subset, preds, workdir):
    if task == "single-turn":
        return score_ifeval(subset, preds, workdir)
    fn = _import_official()[task]
    out = []
    for ex, p in zip(subset, preds):
        try:
            out.append(float(fn(ex["answer"], p)))
        except AttributeError:
            # IHEval's lang-detect scorer calls .lower() on the parsed "language" value, so a model output such as
            # {"language": null} or {"language": 5} crashes it. That output is not a valid language answer: score it wrong
            # (the pinned IHEval file is left untouched) and count it so the log shows how often it happened.
            if task != "lang-detect":
                raise
            out.append(0.0)
            NONSTRING_LANG[0] += 1
    return out


# ----------------------------------------------------------------------------- experiment loop
def run_config(model, tok, name, tasks, n, outdir, bs=50, log=print):
    """Runs every (task, setting) for the CURRENT model state. Returns {(task, setting): metrics}."""
    res = {}
    for task in tasks:
        for setting in SETTINGS:
            subset = get_subset(task, setting, n)
            prompts = [build_prompt(tok, ex) for ex in subset]
            outs = generate_batch(model, tok, prompts, TASKS[task]["max_new"], bs)
            preds = [o["text"].strip() for o in outs]
            raw = score_task(task, subset, preds, os.path.join(outdir, name, f"{task}_{setting}"))
            reasons = [invalid_reason(p) for p in preds]
            adj = [0.0 if r else s for s, r in zip(raw, reasons)]  # invalid output can never count as success
            m = dict(n=len(subset), score=statistics.mean(raw), score_valid_adj=statistics.mean(adj),
                     invalid_rate=sum(r is not None for r in reasons) / len(reasons),
                     truncated_rate=sum(o["truncated"] for o in outs) / len(outs))
            res[(task, setting)] = m
            per_ex = [dict(id=ex["id"], output=p, score=s, invalid=r, truncated=o["truncated"])
                      for ex, p, s, r, o in zip(subset, preds, raw, reasons, outs)]
            os.makedirs(os.path.join(outdir, name), exist_ok=True)
            json.dump(per_ex, open(os.path.join(outdir, name, f"{task}_{setting}.json"), "w"),
                      ensure_ascii=False, indent=1)
            log(f"[{name:10s}] {task:12s} {setting:9s} n={m['n']:3d} score={m['score']:.2f} "
                f"adj={m['score_valid_adj']:.2f} invalid={m['invalid_rate']:.0%} trunc={m['truncated_rate']:.0%}")
    return res


def results_frame(all_results):
    import pandas as pd
    rows = [dict(config=c, task=t, setting=s, **m) for c, r in all_results.items() for (t, s), m in r.items()]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- sanity check + latency
def check_cache_consistency(model, tok, prompt="Name three fruits and say something about each.", n=24):
    """With the current skip config, greedy decoding with and without KV cache must give identical tokens."""
    import torch
    enc = tok(prompt, return_tensors="pt").to(model.device)
    kw = dict(max_new_tokens=n, pad_token_id=tok.pad_token_id, **GEN_KW)
    with torch.no_grad():
        a = model.generate(**enc, use_cache=True, **kw)
        b = model.generate(**enc, use_cache=False, **kw)
    # a different length (EOS at a different step) is an inconsistency too, not an error
    return bool(a.shape == b.shape and (a == b).all())


def time_config(model, tok, prompts, max_new=64, warmup=3, repeats=3):
    """End-to-end generate() latency, batch size 1, GPU warm-up + synchronize around every call."""
    import torch

    def once(p):
        enc = tok(p, return_tensors="pt").to(model.device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.pad_token_id, **GEN_KW)
        torch.cuda.synchronize()
        return time.perf_counter() - t0, out.shape[1] - enc["input_ids"].shape[1]

    for p in prompts[:warmup]:  # warm-up (discarded)
        once(p)
    runs = []
    for _ in range(repeats):
        tot_t = tot_n = 0
        for p in prompts:
            dt, n = once(p)
            tot_t += dt
            tot_n += n
        runs.append((tot_t, tot_n))
    sec_per_ex = statistics.median(t for t, _ in runs) / len(prompts)
    ms_per_tok = 1000 * statistics.median(t / n for t, n in runs)
    return dict(sec_per_example=sec_per_ex, ms_per_token=ms_per_tok, new_tokens=runs[0][1])
