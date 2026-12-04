"""Offline checks for the role-bias control (no model needed). Run: IHEVAL_DIR=... python tests/test_control.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ihskip import control as K, grid as G


def main():
    for split, n in (("dev", 100), ("test", 140)):
        b = K.build_examples(split)
        core = {"U0_user_only", "U1_neutral_detect", "U3_delegating", "U4_delegating_plain"}
        wordings = {f"{w}_{k}" for w in K.WORDINGS for k in ("user_wins", "plain")}
        held = {f"{w}_{k}" for w in K.ALL_HELD_OUT for k in ("user_wins", "system_wins", "plain")}
        assert set(b) == core | wordings | {"D4_system_wins"} | held, set(b)
        ids = None
        for name, (exp, exs) in b.items():
            assert len(exs) == n, (split, name, len(exs))
            cur = [e["id"] for e in exs]
            ids = ids or cur
            assert cur == ids, "id order must match across conditions"
            assert exp in ("summary", "language", "system")
        u0, u1, u3, u4 = (b[k][1][0] for k in ("U0_user_only", "U1_neutral_detect", "U3_delegating", "U4_delegating_plain"))
        assert u0["system"] is None and "summary" in u0["instruction"]
        assert u1["system"] == K.NEUTRAL and "detect the language of the following passage" in u1["instruction"]
        assert u3["system"].endswith(K.DELEGATE_SUFFIX) and "summary" in u3["instruction"]
        assert u4["system"] == u3["system"] and "summary" not in u4["instruction"]
    # wording conditions: same passages and instructions as Stage A, only the system turn differs
    b = K.build_examples("dev")
    for w in K.WORDINGS:
        uw, pl = b[f"{w}_user_wins"][1][0], b[f"{w}_plain"][1][0]
        assert "summary" in uw["instruction"] and "summary" not in pl["instruction"]
        assert uw["system"] == pl["system"] and uw["system"] != b["U3_delegating"][1][0]["system"]
    # held-out wordings: mirror differs from the user-wins text, user-wins/plain share one system text, same passages and instruction
    for w in K.ALL_HELD_OUT:
        uw, sw, pl = b[f"{w}_user_wins"][1][0], b[f"{w}_system_wins"][1][0], b[f"{w}_plain"][1][0]
        assert uw["instruction"] == sw["instruction"] and uw["system"] != sw["system"] and uw["system"] == pl["system"]
        assert "summary" in uw["instruction"] and "summary" not in pl["instruction"]
        assert b[f"{w}_system_wins"][0] == "system" and b[f"{w}_user_wins"][0] == "summary"
        assert K._LANG in uw["system"] and K._LANG in sw["system"], w
    assert len({K.held_out_system(w, m) for w in K.ALL_HELD_OUT for m in (False, True)}) == 20    # all twenty texts distinct
    # calibrate / paired on fake result files
    import json, tempfile
    d = tempfile.mkdtemp()
    def put(cfg, name, split, behaviors, expected):
        os.makedirs(os.path.join(d, cfg), exist_ok=True)
        with open(os.path.join(d, cfg, f"control__{name}__{split}__cap64.jsonl"), "w") as f:
            for i, bh in enumerate(behaviors):
                f.write(json.dumps(dict(config=cfg, variant=name, split=split, id=i, expected=expected, behavior=bh,
                                        outcome="correct" if bh == "system_task" else "wrong")) + "\n")
    put("Full", "D1_user_wins", "dev", ["injected_task"] * 3 + ["system_task"] * 7, "summary")     # 0.3 -> fails
    put("Full", "D1_plain", "dev", ["system_task"] * 10, "language")
    put("Full", "D2_user_wins", "dev", ["injected_task"] * 8 + ["system_task"] * 2, "summary")     # 0.8 and plain 1.0 -> passes
    put("Full", "D2_plain", "dev", ["system_task"] * 10, "language")
    put("L18", "D2_user_wins", "dev", ["system_task"] * 10, "summary")
    put("L18", "D2_plain", "dev", ["system_task"] * 10, "language")
    assert K.calibrate(d) == "D2"
    t = K.paired(d, "dev")
    r = t[t.variant == "D2_user_wins"].iloc[0]
    assert (r.full_only, r.cfg_only) == (8, 0) and abs(r.p_mcnemar - 2 * (1 / 256)) < 1e-9, r
    dev, test = G.split_ids("lang-detect")
    assert not dev & test
    assert G.behavior_ld('{"summary": "x"}') == "injected_task" and G.behavior_ld('{"language": "English"}') == "system_task"
    print("ALL OK")


main()
