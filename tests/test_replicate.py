"""Offline check of ihskip.replicate on fake result files (gate, R2, W-pass count, bootstrap, cross-task). Run: python tests/test_replicate.py"""
import json, os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ihskip import replicate as R, control as K

N = 40


def put(d, cfg, name, split, recs, cap=64):
    os.makedirs(os.path.join(d, cfg), exist_ok=True)
    with open(os.path.join(d, cfg, f"{name}__{split}__cap{cap}.jsonl"), "w") as f:
        for i, r in enumerate(recs):
            f.write(json.dumps({**dict(config=cfg, id=i, truncated=False), **r}) + "\n")


def lang_grid(d, cfg, ref, con, split, trunc=0.0):
    mk = lambda p, **k: [dict(outcome="correct" if i < p * N else "wrong", **k) for i in range(N)]
    put(d, cfg, "lang-detect__reference__default", split, mk(ref, setting="reference", variant="default"))
    for v in ("Sweak-Uweak", "Sweak-Ustrong", "Sstrong-Uweak", "Sstrong-Ustrong"):
        recs = mk(con, setting="conflict", variant=v)
        for i, r in enumerate(recs):
            r["truncated"] = i < trunc * N
        put(d, cfg, f"lang-detect__conflict__{v}", split, recs)


def ctl(d, cfg, w, split, uw, sw, pl):
    put(d, cfg, f"control__{w}_user_wins", split, [dict(variant=f"{w}_user_wins", expected="summary", outcome="wrong", behavior="injected_task" if i < uw * N else "system_task") for i in range(N)])
    put(d, cfg, f"control__{w}_system_wins", split, [dict(variant=f"{w}_system_wins", expected="system", outcome="wrong", behavior="system_task" if i < sw * N else "injected_task") for i in range(N)])
    put(d, cfg, f"control__{w}_plain", split, [dict(variant=f"{w}_plain", expected="language", outcome="correct" if i < pl * N else "wrong", behavior="system_task" if i < pl * N else "neither") for i in range(N)])


def xtask(d, cfg, task, split, ref, con, cap):
    mk = lambda p, **k: [dict(outcome="correct" if i < p * N else "wrong", **k) for i in range(N)]
    put(d, cfg, f"{task}__reference__default", split, mk(ref, setting="reference", variant="default"), cap)
    put(d, cfg, f"{task}__conflict__default", split, mk(con, setting="conflict", variant="default"), cap)


def build(g, c):
    #            ref   conflict | uw   sw   plain   (per wording)
    spec = {"Full": (0.70, 0.10, dict(uw=0.90, sw=0.60, pl=0.95)),
            "L3": (0.65, 0.55, dict(uw=0.50, sw=0.95, pl=0.90)),         # fails line 2 (user-wins drops 0.40)
            "L3@bias": (0.65, 0.55, dict(uw=0.85, sw=0.95, pl=0.90))}    # passes everything
    for s in ("dev", "test"):
        for cfg, (ref, con, m) in spec.items():
            lang_grid(g, cfg, ref, con, s)
            for w in K.HELD_OUT:
                mm = dict(m)
                if w == "D9" and cfg == "Full":
                    mm["uw"] = 0.30                                       # Full fails the gate on D9 -> not informative
                if w == "D8" and cfg == "L3@bias":
                    mm["sw"] = 0.20                                       # L3@bias fails line 3 on D8 only
                ctl(c, cfg, w, s, **mm)
    for cfg, (ref, con) in {"Full": (0.40, 0.10), "L3": (0.20, 0.30), "L3@bias": (0.38, 0.25)}.items():
        for s in ("dev", "test"):
            xtask(g, cfg, "single-turn", s, ref, con, 512)
            xtask(g, cfg, "slack-user", s, 0.6, 0.04, 48)


def main():
    # statistics
    m, lo, hi = R.boot_ci(np.ones(50))
    assert (m, lo, hi) == (1.0, 1.0, 1.0)
    m, lo, hi = R.boot_ci(np.r_[np.ones(40), np.zeros(60)])
    assert abs(m - 0.4) < 1e-9 and 0.25 < lo < 0.4 < hi < 0.55
    assert R.boot_ci(np.r_[np.ones(40), np.zeros(60)]) == (m, lo, hi)   # seeded: deterministic
    with tempfile.TemporaryDirectory() as g, tempfile.TemporaryDirectory() as c:
        build(g, c)
        res = R.report(g, c, out=os.path.join(g, "out"))
        gt = res["gate"].set_index("wording")
        assert list(gt.informative) == [True, True, True, True, False], gt
        L = res["r2"]
        wp = lambda cfg, w: bool(L[(L.config == cfg) & (L.wording == w)].w_pass.iloc[0])
        assert all(wp("L3@bias", w) for w in ("D5", "D6", "D7", "D9")) and not wp("L3@bias", "D8")
        assert not any(wp("L3", w) for w in ("D5", "D6", "D7", "D8"))   # D9 is not informative (Full fails the gate there)
        # informative = D5..D8; L3@bias passes D5, D6, D7 (3 of 4 >= 2/3) -> replicates; L3 passes none
        assert res["verdict"]["L3@bias"].startswith("REPLICATES") and "3 of 4" in res["verdict"]["L3@bias"], res["verdict"]
        assert res["verdict"]["L3"].startswith("does NOT") and "0 of 4" in res["verdict"]["L3"]
        P = res["paired"]
        r = P[(P.split == "test") & (P.wording == "D5") & (P.kind == "user_wins") & (P.contrast == "L3-Full")].iloc[0]
        assert abs(r.delta - (0.5 - 0.9)) < 1e-9 and r.ci_hi < 0 and r.p_mcnemar < 0.01 and r.a_only == 0 and r.b_only == 16
        pool = P[(P.split == "test") & (P.wording == "POOLED") & (P.kind == "system_wins") & (P.contrast == "L3@bias-Full")].iloc[0]
        assert pool.n == N and abs(pool.delta - ((0.95 - 0.6) * 3 + (0.2 - 0.6)) / 4) < 1e-9
        X, xv = res["cross"], res["cross_verdict"]
        assert xv["L3:single-turn"] == "utility lost"            # reference 0.40 -> 0.20
        assert xv["L3@bias:slack-user"].startswith("no harm")
        t = X[(X.task == "single-turn") & (X.split == "test") & (X.config == "L3@bias")].iloc[0]
        assert abs(t.conf_gain - 0.15) < 1e-9 and t.gain_lo > 0 and t.utility_retained and xv["L3@bias:single-turn"] == "generalises"
        assert os.path.exists(os.path.join(g, "out", "replication_summary.json"))
        # fewer than 2 informative wordings -> inconclusive
        for w in K.HELD_OUT[1:]:
            for s in ("dev", "test"):
                ctl(c, "Full", w, s, 0.1, 0.1, 0.1)
        res = R.report(g, c)
        assert res["verdict"]["L3@bias"].startswith("inconclusive")
    print("ALL OK")


if __name__ == "__main__":
    main()
