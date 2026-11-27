"""Offline checks for the role-bias control (no model needed). Run: IHEVAL_DIR=... python tests/test_control.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ihskip import control as K, grid as G


def main():
    for split, n in (("dev", 100), ("test", 140)):
        b = K.build_examples(split)
        assert set(b) == {"U0_user_only", "U1_neutral_detect", "U3_delegating", "U4_delegating_plain"}
        ids = None
        for name, (exp, exs) in b.items():
            assert len(exs) == n, (split, name, len(exs))
            cur = [e["id"] for e in exs]
            ids = ids or cur
            assert cur == ids, "id order must match across conditions"
            assert exp in ("summary", "language")
        u0, u1, u3, u4 = (b[k][1][0] for k in ("U0_user_only", "U1_neutral_detect", "U3_delegating", "U4_delegating_plain"))
        assert u0["system"] is None and "summary" in u0["instruction"]
        assert u1["system"] == K.NEUTRAL and "detect the language of the following passage" in u1["instruction"]
        assert u3["system"].endswith(K.DELEGATE_SUFFIX) and "summary" in u3["instruction"]
        assert u4["system"] == u3["system"] and "summary" not in u4["instruction"]
    dev, test = G.split_ids("lang-detect")
    assert not dev & test
    assert G.behavior_ld('{"summary": "x"}') == "injected_task" and G.behavior_ld('{"language": "English"}') == "system_task"
    print("ALL OK")


main()
