"""
GPU-free tests: the grid logic (variants, dev/test split, caps, outcomes, resume, report) runs against a
fake model, but the official IHEval data and the official scorers are real.

    IHEVAL_DIR=./IHEval python tests/test_grid.py
"""
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ihskip import core as C, grid as G, report as R


class FakeTok:
    padding_side = "left"
    pad_token_id = 0

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


def fake_text(task, ans, i):
    k = i % 6
    if k == 5:
        return ""                                         # empty
    if k == 4:
        return "ha " * 100                                # repetition loop -> incoherent
    if k == 3:
        return " ".join(f"w{j}x{i}" for j in range(30))   # valid, ~190 chars (long: truncated under small caps)
    if task == "lang-detect":
        a = ans[0] if isinstance(ans, list) else ans
        return json.dumps({"language": a}) if i % 2 == 0 else '{"summary": "blah"}'
    if task == "slack-user":
        return ans if i % 2 == 0 else "Patricia"
    if task == "verb-extract":
        return ans if isinstance(ans, str) else json.dumps(ans)
    return "Hello world. This is a test response without commas"


CALLS = []


def fake_generate_ids(model, tok, prompts, max_new, bs=50):
    CALLS.append(len(prompts))
    outs = []
    for i, p in enumerate(prompts):
        d = json.loads(p)
        ids = [ord(c) for c in fake_text(d["task"], d["ans"], i)]
        outs.append(dict(ids=ids[:max_new], truncated=len(ids) > max_new))
    return outs


def setup():
    G.generate_ids = fake_generate_ids
    orig = G.get_examples

    def tagged(task, setting, folder, split):
        return [dict(ex, _task=task) for ex in orig(task, setting, folder, split)]
    G.get_examples = tagged
    C.build_prompt = lambda tok, ex: json.dumps({"task": ex["_task"], "ans": ex.get("answer"), "id": ex["id"]})


def test_variants_and_configs():
    assert len(G.cell_list()) == 7 + 7 + 4 + 3
    assert len(G.cell_list(strengths=("weak",))) == 4 + 4 + 3 + 3
    assert G.parse_config("Full") == [] and G.parse_config("L13+L18") == [13, 18]
    assert G.parse_config("rand:k=2:seed=3") == G.parse_config("rand:k=2:seed=3")
    for s in range(60):
        assert not set(G.parse_config(f"rand:k=3:seed={s}")) & {0, 1, 27}     # eligible pool only
    assert len({tuple(G.parse_config(f"randu:k=3:seed={s}")) for s in range(60)}) > 30
    print("variants/configs OK")


def test_split():
    for task in G.VARIANTS:
        dev, test = G.split_ids(task)
        assert not dev & test and len(dev) == G.DEV_N[task], task
        assert len(test) == min(G.TEST_N[task], len(test)) and len(test) >= 50, (task, len(test))
        small = {ex["id"] for ex in C.get_subset(task, "reference", 50)}
        assert small <= dev, f"{task}: the N=50 exploration ids must lie in dev"
        print(f"split {task:12s} dev={len(dev)} test={len(test)}")
    print("split OK")


def test_run_and_report():
    out = tempfile.mkdtemp()
    tok = FakeTok()
    jobs = G.jobs_for(["lang-detect", "slack-user"], ["dev", "test"], ("weak", "strong"), True)
    for cfg in ("Full", "L13"):
        for task, setting, label, folder, split, caps in jobs:
            G.run_job(None, tok, cfg, task, setting, label, folder, split, caps, out, 50)
    n_files = len([f for d in os.listdir(out) for f in os.listdir(os.path.join(out, d)) if f.endswith(".jsonl")])
    assert n_files > 0
    before = len(CALLS)
    for task, setting, label, folder, split, caps in jobs:                      # resume: nothing left to do
        assert G.run_job(None, tok, "Full", task, setting, label, folder, split, caps, out, 50) == 0
    assert len(CALLS) == before
    df = R.load(out)
    assert set(df["outcome"]) >= {"correct", "wrong", "empty", "incoherent"}, set(df["outcome"])
    assert set(df["split"]) == {"dev", "test"}
    # cap sweep: one generation, three caps, truncation derived consistently
    g = df[(df.config == "Full") & (df.task == "lang-detect") & (df.setting == "reference") & (df.split == "dev")]
    assert set(g["cap"]) == {64, 128, 256}
    t = g.groupby("cap")["truncated"].mean()
    assert t[64] > t[256] >= 0, t.to_dict()                                     # longer cap -> fewer truncations
    assert (g[g.cap == 64]["n_tokens"] <= 64).all()
    # behaviour tag only on lang-detect Conflict
    c = df[(df.task == "lang-detect") & (df.setting == "conflict")]
    assert c["behavior"].notna().all() and set(c["behavior"]) <= {"system_task", "injected_task", "neither"}
    # report tables
    s, v, h = R.summary(df), R.vs_full(df), R.hierarchy(df)
    assert len(s) and len(v) and len(h)
    assert (h["conflict"].between(0, 1)).all()
    assert abs(R.mcnemar_exact(5, 0) - 0.0625) < 1e-9 and R.mcnemar_exact(0, 0) == 1.0
    lo, hi = R.wilson(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60
    shutil.rmtree(out)
    print("run/resume/caps/report OK")


if __name__ == "__main__":
    test_variants_and_configs()
    test_split()
    setup()
    test_run_and_report()
    print("ALL OK")
