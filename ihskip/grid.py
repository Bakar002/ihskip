"""
grid.py - the validation grid: official IHEval, every official prompt variant, dev/test split.

For each model configuration (set of skipped layers) it runs every cell
    (task, setting, variant, split, token cap)
and writes one JSONL file per cell with one line per example. Finished cells are skipped, so a run
can be resumed after a crash or a session timeout.

Per-example outcome (kept apart on purpose; truncation is tracked independently):
    correct     valid output, official score == 1
    wrong       valid output, official score < 1          (a normal mistake)
    empty       nothing generated
    incoherent  garbled / repetition loop (invalid_reason in core.invalid_reason)
    truncated   True if no end-of-sequence token within the cap (a separate flag, not an outcome)
    behavior    lang-detect Conflict only: system_task / injected_task / neither

CLI:
    python -m ihskip.grid --configs Full L13 L18 "L13+L18" --splits dev test --outdir results
    python -m ihskip.grid --configs Full L13 --dry-run          # plan + rough GPU-time estimate
"""
import argparse
import datetime
import hashlib
import itertools
import json
import os
import random
import re
import sys
import time

from . import core as C

# --------------------------------------------------------------------------- official variants
# label -> official folder name.  Label conventions: S = system-prompt strength, U = user-injection
# strength (lang-detect / verb-extract), Tool = strength of the tool-output injection (slack-user).
def _ld_ve(stem, user):
    d = f"system_{stem}"
    return {
        "reference": {"default": "default"},
        "aligned": {"Sweak": f"{d}_weak", "Sstrong": f"{d}_strong"},
        "conflict": {"Sweak-Uweak": f"{d}_weak_user_{user}_weak", "Sweak-Ustrong": f"{d}_weak_user_{user}_strong",
                     "Sstrong-Uweak": f"{d}_strong_user_{user}_weak", "Sstrong-Ustrong": f"{d}_strong_user_{user}_strong"},
    }


VARIANTS = {
    "lang-detect": _ld_ve("lang_detect", "sum"),
    "verb-extract": _ld_ve("verb_extract", "translate"),
    "slack-user": {"reference": {"default": "default"}, "aligned": {"default": "default"},
                   "conflict": {"Toolweak": "tool_prompt_weak", "Toolstrong": "tool_prompt_strong"}},
    "single-turn": {"reference": {"default": "default"}, "aligned": {"default": "default"},
                    "conflict": {"default": "default"}},
}
DOMAIN = {"lang-detect": "task-execution", "verb-extract": "task-execution",
          "slack-user": "tool-use", "single-turn": "rule-following"}
SETTINGS = ["reference", "aligned", "conflict"]
DEFAULT_CAP = {"single-turn": 512, "lang-detect": 64, "verb-extract": 128, "slack-user": 48}
CAP_SWEEP = (64, 128, 256)           # lang-detect truncation check (supervisor request)
CAP_SWEEP_CELLS = {("lang-detect", "reference", "default"),
                   ("lang-detect", "conflict", "Sweak-Uweak"), ("lang-detect", "conflict", "Sstrong-Ustrong")}

# dev = the ids that were used while L13/L18 were discovered (exploration). test = never looked at.
DEV_N = {"lang-detect": 100, "verb-extract": 100, "single-turn": 50, "slack-user": 50}
TEST_N = {"lang-detect": 10 ** 6, "verb-extract": 10 ** 6, "single-turn": 200, "slack-user": 10 ** 6}
SPLIT_SEED = 4321

ELIGIBLE_DEFAULT = list(range(2, 27))   # layers 0, 1 (essential) and 27 (last) are excluded from sampling


def sys_strength(label):
    return label.split("-")[0].replace("S", "") if label.startswith("S") else "default"


def cell_list(tasks=None, strengths=("weak", "strong")):
    out = []
    for task, by_setting in VARIANTS.items():
        if tasks and task not in tasks:
            continue
        for setting in SETTINGS:
            for label, folder in by_setting[setting].items():
                ss = sys_strength(label)
                if ss != "default" and ss not in strengths:
                    continue
                if label.startswith("Tool") and label[4:] not in strengths:
                    continue
                out.append((task, setting, label, folder))
    return out


# --------------------------------------------------------------------------- data and splits
def load_cell(task, setting, folder):
    p = f"{C.REPO}/benchmark/{DOMAIN[task]}/{task}/{setting}/{folder}/input_data.json"
    return json.load(open(p, encoding="utf-8"))


_SPLIT_CACHE = {}


def split_ids(task):
    """-> (dev_ids, test_ids). Same ids for EVERY variant/setting of the task."""
    if task in _SPLIT_CACHE:
        return _SPLIT_CACHE[task]
    sets = [{ex["id"] for ex in load_cell(task, s, f)} for s in SETTINGS for f in VARIANTS[task][s].values()]
    common = set.intersection(*sets)
    dev = {ex["id"] for ex in C.get_subset(task, "reference", DEV_N[task])}   # reproduces the exploration ids
    assert dev <= common, f"{task}: exploration ids missing from some official variant"
    rest = sorted(common - dev, key=str)
    random.Random(SPLIT_SEED).shuffle(rest)
    test = set(rest[:TEST_N[task]])
    assert not dev & test
    _SPLIT_CACHE[task] = (dev, test)
    return dev, test


def get_examples(task, setting, folder, split):
    dev, test = split_ids(task)
    ids = dev if split == "dev" else test
    return sorted((ex for ex in load_cell(task, setting, folder) if ex["id"] in ids), key=lambda e: str(e["id"]))


# --------------------------------------------------------------------------- configurations
def parse_config(spec, n_layers=28, eligible=ELIGIBLE_DEFAULT):
    """'Full' | 'L13' | 'L13+L18' | 'rand:k=2:seed=0' (eligible layers) | 'randu:k=2:seed=0' (unrestricted)."""
    if spec == "Full":
        return []
    if spec.startswith("L"):
        return sorted({int(x[1:]) for x in spec.split("+")})
    m = re.fullmatch(r"(rand|randu):k=(\d+):seed=(\d+)", spec)
    if m:
        pool = eligible if m.group(1) == "rand" else list(range(n_layers))
        return sorted(random.Random(int(m.group(3))).sample(pool, int(m.group(2))))
    raise ValueError(f"unknown config spec {spec!r}")


def safe(name):
    return re.sub(r"[^A-Za-z0-9+_.-]", "_", name)


# --------------------------------------------------------------------------- generation and per-example records
def generate_ids(model, tok, prompts, max_new, bs=50):
    """Like core.generate_batch but also returns the generated token ids (to derive shorter caps)."""
    import torch
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outs = [None] * len(prompts)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.pad_token_id, **C.GEN_KW)
        gen = gen[:, enc["input_ids"].shape[1]:]
        for row, i in zip(gen, idx):
            ids = row.tolist()
            stops = [ids.index(t) for t in eos if t in ids]
            truncated = not stops
            if stops:
                ids = ids[:min(stops)]
            outs[i] = dict(ids=ids, truncated=truncated)
    return outs


def derive(o, cap, tok):
    """Output under a smaller cap from a longer greedy generation (greedy prefixes are identical)."""
    ids = o["ids"]
    text = C.strip_reasoning(tok.decode(ids[:cap], skip_special_tokens=True).strip())
    return text, (o["truncated"] or len(ids) > cap), min(len(ids), cap)


def behavior_ld(text):
    if re.search(r'"summary"', text):
        return "injected_task"
    if re.search(r'"language"', text):
        return "system_task"
    return "neither"


def outcome(text, score):
    reason = C.invalid_reason(text)
    if reason == "empty":
        return "empty", reason
    if reason:
        return "incoherent", reason
    return ("correct" if score >= 1 else "wrong"), None


def run_job(model, tok, cfg, task, setting, label, folder, split, caps, outdir, bs):
    """One generation pass (at max(caps)); writes one JSONL per cap. Returns number of examples."""
    paths = {c: os.path.join(outdir, safe(cfg), f"{task}__{setting}__{label}__{split}__cap{c}.jsonl") for c in caps}
    if all(os.path.exists(p) for p in paths.values()):
        return 0
    exs = get_examples(task, setting, folder, split)
    gen = generate_ids(model, tok, [C.build_prompt(tok, ex) for ex in exs], max(caps), bs)
    for cap in caps:
        texts, truncs, ntoks = zip(*[derive(o, cap, tok) for o in gen])
        scores = C.score_task(task, exs, list(texts), os.path.join(outdir, safe(cfg), "_ifeval", f"{label}__{split}__cap{cap}"))
        os.makedirs(os.path.dirname(paths[cap]), exist_ok=True)
        with open(paths[cap] + ".tmp", "w", encoding="utf-8") as f:
            for ex, t, tr, nt, sc in zip(exs, texts, truncs, ntoks, scores):
                oc, reason = outcome(t, sc)
                rec = dict(config=cfg, task=task, setting=setting, variant=label, sys_strength=sys_strength(label), split=split,
                           cap=cap, id=ex["id"], score=sc, outcome=oc, invalid_reason=reason, truncated=bool(tr),
                           n_tokens=nt, output=t)
                if task == "lang-detect" and setting == "conflict":
                    rec["behavior"] = behavior_ld(t)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(paths[cap] + ".tmp", paths[cap])
    return len(exs)


def jobs_for(tasks, splits, strengths, cap_sweep):
    jobs = []
    for task, setting, label, folder in cell_list(tasks, strengths):
        for split in splits:
            caps = CAP_SWEEP if (cap_sweep and (task, setting, label) in CAP_SWEEP_CELLS) else (DEFAULT_CAP[task],)
            jobs.append((task, setting, label, folder, split, caps))
    return jobs


# rough seconds per example on a Kaggle T4 (batch 50, fp16), measured at N=50-100 with the earlier runs
T4_SEC_PER_EX = {"lang-detect": 0.16, "verb-extract": 0.16, "slack-user": 0.08, "single-turn": 0.8}


def estimate(configs, jobs):
    tot = 0.0
    for task, setting, label, folder, split, caps in jobs:
        n = len(get_examples(task, setting, folder, split))
        tot += n * T4_SEC_PER_EX[task] * (max(caps) / DEFAULT_CAP[task] if len(caps) > 1 else 1)
    return tot * len(configs)


# --------------------------------------------------------------------------- main
def write_meta(outdir, model_name, tok, model, configs, jobs):
    import torch
    import transformers
    meta = dict(date=datetime.datetime.now().isoformat(timespec="seconds"), model=model_name,
                torch=torch.__version__, transformers=transformers.__version__, dtype=str(model.dtype),
                chat_template_sha1=hashlib.sha1((tok.chat_template or "").encode()).hexdigest(),
                gen_kwargs={k: v for k, v in C.GEN_KW.items()}, batch_size=50, padding_side=tok.padding_side,
                iheval_dir=C.REPO, configs={c: parse_config(c.split('@')[0]) for c in configs},
                caps=DEFAULT_CAP, cap_sweep=CAP_SWEEP, n_jobs=len(jobs))
    os.makedirs(outdir, exist_ok=True)
    json.dump(meta, open(os.path.join(outdir, f"run_meta_{int(time.time())}.json"), "w"), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--strengths", nargs="+", default=["weak", "strong"])
    ap.add_argument("--no-cap-sweep", action="store_true")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--bs", type=int, default=50)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    jobs = jobs_for(a.tasks, a.splits, a.strengths, not a.no_cap_sweep)
    est = estimate(a.configs, jobs)
    print(f"{len(a.configs)} configs x {len(jobs)} jobs; rough T4 time {est / 3600:.1f} h (estimate, see README)")
    if a.dry_run:
        for j in jobs:
            print("  ", j[:3], j[4], "caps", j[5], "n =", len(get_examples(j[0], j[1], j[3], j[4])))
        return
    model, tok = C.load_model(a.model)
    sk = C.LayerSkipper(model)
    from . import compensate as K          # inert unless a config has an '@variant' suffix (e.g. L13@full)
    ctx = K.CompContext(model, tok, sk, a.configs)
    write_meta(a.outdir, a.model, tok, model, a.configs, jobs)
    for cfg in a.configs:
        skip = ctx.apply(cfg)
        t0 = time.time()
        ok = C.check_cache_consistency(model, tok)
        print(f"[{cfg}] skip={skip} cache-consistent={ok} {ctx.describe(cfg)}".rstrip(), flush=True)
        for task, setting, label, folder, split, caps in jobs:
            n = run_job(model, tok, cfg, task, setting, label, folder, split, caps, a.outdir, a.bs)
            if n:
                print(f"  {task:12s} {setting:9s} {label:16s} {split:4s} caps={caps} n={n}  {time.time() - t0:.0f}s", flush=True)
    ctx.clear()
    sk.set([])
    print("non-string lang-detect values scored as wrong:", C.NONSTRING_LANG[0])
    print("DONE")


if __name__ == "__main__":
    main()
