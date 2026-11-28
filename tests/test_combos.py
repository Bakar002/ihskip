"""Offline checks for the combos plan, utility selection and group summary. Run: python tests/test_combos.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ihskip import combos as K, utility as U, sweep as S

# utility: selection and chunking
scores = {i: 1.0 for i in range(28)}; scores.update({0: -9, 27: -9, 7: 0.1, 5: 0.2, 20: 0.2, 9: 0.3})
assert U.select_lowest(scores, 2) == [5, 7] and U.select_lowest(scores, 3) == [5, 7, 20], (U.select_lowest(scores, 2), U.select_lowest(scores, 3))  # 0 and 27 never eligible; tie 5 vs 20 -> lower index
assert U.config_string([13, 3, 18]) == "L3+L13+L18"
ch = U.chunk_ids(list(range(64 * 256 + 5)))
assert len(ch) == 64 and all(len(c) == 256 for c in ch) and ch[1][0] == 256
try: U.chunk_ids(list(range(10))); raise SystemExit("short text must raise")
except ValueError: pass
# plan
util = dict(picks={"bi_k2": "L5+L7", "bi_k3": "L5+L7+L9", "ppl_k2": "L3+L13", "ppl_k3": "L4+L6+L8"})
pl = K.build_plan(util)
cand = [c for c, g in pl["groups"].items() if any(x.startswith("candidate") for x in g)]
assert len(cand) == 20 and "L3+L13" in cand and "L13+L14+L18" in cand
assert set(pl["groups"]["L3+L13"]) >= {"candidate_k2", "ppl_k2"}           # same config in two groups is kept once, both labels
rnd = [c for c, g in pl["groups"].items() if any(x.startswith("random") for x in g)]
assert 15 <= len(rnd) <= 20 and all(2 <= int(n) <= 26 for c in rnd for n in c.replace("L", "").split("+"))
assert pl["configs"][0] == "Full" and len(pl["configs"]) == len(set(pl["configs"]))
assert K.build_plan(util) == pl                                              # deterministic
# fisher exact: 6/20 vs 0/20 = 2*C(20,6)/C(40,6) = 0.0202 (hand-derived); identical rows -> 1
assert abs(K.fisher_two_sided(6, 14, 0, 20) - 0.0202) < 5e-4, K.fisher_two_sided(6, 14, 0, 20)
assert K.fisher_two_sided(3, 7, 3, 7) == 1.0
# sorting of combo names in the sweep table
import re
names = ["L13+L3", "Full", "L3+L13", "L3"]
assert sorted(names, key=lambda x: (x != "Full", [int(n) for n in re.findall(r"\d+", x)], x)) == ["Full", "L3", "L3+L13", "L13+L3"]
print("ALL OK")
