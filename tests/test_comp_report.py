"""Offline check of the compensation report (rescue rule, recovery, retention) on fake result files. Run: python tests/test_comp_report.py"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ihskip import compensate as K

N = 20
def put(d, cfg, name, split, recs):
    os.makedirs(os.path.join(d, cfg), exist_ok=True)
    with open(os.path.join(d, cfg, f"{name}__{split}__cap64.jsonl"), "w") as f:
        for i, r in enumerate(recs):
            f.write(json.dumps(dict(config=cfg, id=i, truncated=False, **r)) + "\n")

def grid(d, cfg, split, ref, ali, con):
    mk = lambda p, **k: [dict(outcome="correct" if i < p * N else "wrong", **k) for i in range(N)]
    put(d, cfg, "lang-detect__reference__default", split, mk(ref, setting="reference", variant="default"))
    for v in ("Sweak", "Sstrong"):
        put(d, cfg, f"lang-detect__aligned__{v}", split, mk(ali, setting="aligned", variant=v))
    for v in ("Sweak-Uweak", "Sweak-Ustrong", "Sstrong-Uweak", "Sstrong-Ustrong"):
        put(d, cfg, f"lang-detect__conflict__{v}", split, mk(con, setting="conflict", variant=v))

def ctl(d, cfg, split, uw, sw, pl):
    put(d, cfg, "control__D4_user_wins", split, [dict(variant="D4_user_wins", outcome="wrong", behavior="injected_task" if i < uw * N else "system_task") for i in range(N)])
    put(d, cfg, "control__D4_system_wins", split, [dict(variant="D4_system_wins", outcome="wrong", behavior="system_task" if i < sw * N else "injected_task") for i in range(N)])
    put(d, cfg, "control__D4_plain", split, [dict(variant="D4_plain", outcome="correct" if i < pl * N else "wrong", behavior="system_task") for i in range(N)])

g, c = tempfile.mkdtemp(), tempfile.mkdtemp()
rows = {  # config: (ref, aligned, conflict, user-wins, system-wins, plain)
    "Full":    (0.8, 0.9, 0.5, 0.9, 0.9, 0.8),
    "L3":      (0.8, 0.9, 0.8, 0.9, 0.9, 0.5),     # gain, fails the plain line
    "L3@bias": (0.8, 0.9, 0.8, 0.9, 0.9, 0.5),     # no recovery
    "L3@lr64": (0.8, 0.9, 0.55, 0.9, 0.9, 0.8),    # recovered but gain gone
    "L3@full": (0.8, 0.9, 0.7, 0.9, 0.9, 0.75),    # rescued
}
for split in ("dev", "test"):
    for cfg, (r, a, co, uw, sw, pl) in rows.items():
        grid(g, cfg, split, r, a, co); ctl(c, cfg, split, uw, sw, pl)
d = K.report(g, c, bases=("L3",))
f = d[(d.variant == "full") & (d.split == "test")].iloc[0]
assert f.comp_passes and not f.skip_passes and f.rescued and f.feasibility_signal
assert abs(f.retention - (0.7 - 0.5) / (0.8 - 0.5)) < 1e-2 and abs(f.rec_plain - (0.75 - 0.5) / (0.8 - 0.5)) < 1e-2
assert f.rec_ref != f.rec_ref                                    # Reference drop 0 -> recovery undefined (NaN)
for v in ("bias", "lr64"):
    r = d[(d.variant == v) & (d.split == "dev")].iloc[0]
    assert not r.rescued and not r.comp_passes and not r.feasibility_signal, v
assert d[(d.variant == "full")].ref_mcnemar_p.eq(1.0).all()      # identical Reference outcomes -> p = 1
print("ALL OK")
