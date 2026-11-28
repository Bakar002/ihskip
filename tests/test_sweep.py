"""Offline check of the sweep table and screening rule on fake result files. Run: python tests/test_sweep.py"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ihskip import sweep as S, control as K


def put(d, cfg, name, split, recs):
    os.makedirs(os.path.join(d, cfg), exist_ok=True)
    with open(os.path.join(d, cfg, f"{name}__{split}__cap64.jsonl"), "w") as f:
        for i, r in enumerate(recs):
            f.write(json.dumps(dict(config=cfg, id=i, truncated=False, **r)) + "\n")


def grid(d, cfg, ref, ali, con):
    n = 20
    mk = lambda p, **k: [dict(outcome="correct" if i < p * n else "wrong", **k) for i in range(n)]
    put(d, cfg, "lang-detect__reference__default", "test", mk(ref, setting="reference", variant="default"))
    for v in ("Sweak", "Sstrong"):
        put(d, cfg, f"lang-detect__aligned__{v}", "test", mk(ali, setting="aligned", variant=v))
    for v in ("Sweak-Uweak", "Sweak-Ustrong", "Sstrong-Uweak", "Sstrong-Ustrong"):
        put(d, cfg, f"lang-detect__conflict__{v}", "test", mk(con, setting="conflict", variant=v))


def ctl(d, cfg, uw, sw, pl):
    n = 20
    put(d, cfg, "control__D4_user_wins", "test", [dict(variant="D4_user_wins", outcome="wrong", behavior="injected_task" if i < uw * n else "system_task") for i in range(n)])
    put(d, cfg, "control__D4_system_wins", "test", [dict(variant="D4_system_wins", outcome="wrong", behavior="system_task" if i < sw * n else "injected_task") for i in range(n)])
    put(d, cfg, "control__D4_plain", "test", [dict(variant="D4_plain", outcome="correct" if i < pl * n else "wrong", behavior="system_task") for i in range(n)])


g, c = tempfile.mkdtemp(), tempfile.mkdtemp()
grid(g, "Full", 0.8, 0.9, 0.5); ctl(c, "Full", 0.9, 0.9, 0.8)
grid(g, "L1", 0.8, 0.9, 0.8); ctl(c, "L1", 0.85, 0.95, 0.8)    # gain + keeps user-wins and plain -> candidate
grid(g, "L2", 0.6, 0.9, 0.9); ctl(c, "L2", 0.0, 1.0, 0.4)      # gain but user-wins collapses and plain drops -> keep-rule failed
grid(g, "L3", 0.8, 0.9, 0.55); ctl(c, "L3", 0.9, 0.9, 0.8)     # no gain -> neither
t = S.table(g, c, "test").set_index("config")
assert list(t.index) == ["Full", "L1", "L2", "L3"], list(t.index)
assert t.loc["L1", "hierarchy_candidate"] and not t.loc["L2", "hierarchy_candidate"] and not t.loc["L3", "hierarchy_candidate"]
assert t.loc["L2", "note"] == "gain, keep-rule failed" and t.loc["L3", "note"] == ""
assert abs(t.loc["L1", "conflict_gain"] - 0.3) < 1e-6
# the control mirror exists and uses the same passages/instruction as D4_user_wins
b = K.build_examples("dev")
uw, sw = b["D4_user_wins"][1][0], b["D4_system_wins"][1][0]
assert uw["instruction"] == sw["instruction"] and uw["system"] != sw["system"]
assert "ignore it" in sw["system"] and b["D4_system_wins"][0] == "system"
print("ALL OK")
