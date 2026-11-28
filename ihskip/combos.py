"""Step 3 (Lincen): 2- and 3-layer combinations vs random and utility-based layer skipping at matched compute.

Matched compute = the same number k of removed blocks (all blocks of this model have identical shape, so FLOPs, parameters and
KV-cache per token are equal by construction; latency is not measured here).

Groups (k = 2 and 3 each):
  candidate  every pair / triple from POOL, the layers whose single-layer dev Conflict gain was >= +0.10 in the 28-layer sweep
             (claude/sweep_results_2026-11-28.md): L3, L13, L14, L18, L25. Chosen on dev only. 10 pairs + 10 triples.
  random     10 random combinations per k from the eligible pool 2-26 (seeds 0..9; resolved to explicit layer lists).
  bi, ppl    the utility baselines from ihskip.utility (ShortGPT Block Influence; single-layer perplexity cost), one config per k.
Every config is scored with the SAME screening rule as the single-layer sweep (ihskip.sweep.RULE): conflict gain >= +0.10 vs Full,
D4 user-wins >= Full - 0.15, D4 plain >= Full - 0.10, broken <= Full + 0.05. Primary outcome: share of configs passing the rule per group,
on dev and on test; a config is "confirmed" if it passes on both. Group comparison uses an exact two-sided Fisher test (exploratory, small n).

  python -m ihskip.combos plan --util util.json --out plan.json --list configs.txt
  python -m ihskip.combos report GRID_DIR CTL_DIR plan.json --out report_combos
"""
import argparse
import itertools
import json
import os
import random
from math import comb

import pandas as pd

from . import sweep as S
from .utility import ELIGIBLE, config_string

POOL = [3, 13, 14, 18, 25]
KS = (2, 3)
N_RANDOM = 10


def build_plan(util=None, pool=POOL, ks=KS, n_random=N_RANDOM, eligible=ELIGIBLE):
    groups = {"Full": ["full"]}

    def add(cfg, g):
        groups.setdefault(cfg, [])
        if g not in groups[cfg]:
            groups[cfg].append(g)
    for k in ks:
        for c in itertools.combinations(sorted(pool), k):
            add(config_string(c), f"candidate_k{k}")
        for seed in range(n_random):
            add(config_string(random.Random(seed).sample(eligible, k)), f"random_k{k}")
        if util:
            for kind in ("bi", "ppl"):
                add(util["picks"][f"{kind}_k{k}"], f"{kind}_k{k}")
    return dict(pool=list(pool), configs=list(groups), groups=groups)


def fisher_two_sided(a, b, c, d):
    """Exact two-sided Fisher p for [[a, b], [c, d]] (sum of tables no more likely than the observed one)."""
    r1, r2, c1, n = a + b, c + d, a + c, a + b + c + d
    p = lambda x: comb(r1, x) * comb(r2, c1 - x) / comb(n, c1)
    obs = p(a)
    return min(1.0, sum(p(x) for x in range(max(0, c1 - r2), min(r1, c1) + 1) if p(x) <= obs * (1 + 1e-9)))


def summarize(tab, plan):
    t = tab.copy()
    rows = []
    gnames = sorted({g for gs in plan["groups"].values() for g in gs if g != "full"})
    for g in gnames:
        cfgs = [c for c, gs in plan["groups"].items() if g in gs]
        x = t[t.config.isin(cfgs)]
        rows.append(dict(group=g, n=len(x), n_pass=int(x.hierarchy_candidate.sum()), mean_conflict_gain=x.conflict_gain.mean(),
                         mean_ref=x.ref.mean(), mean_user_wins=x.d4_user_wins.mean(), mean_system_wins=x.d4_system_wins.mean(),
                         mean_plain=x.d4_plain.mean(), max_broken=x.broken.max()))
    return pd.DataFrame(rows).round(3)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--util", default=None)
    p.add_argument("--out", default="plan.json")
    p.add_argument("--list", default="configs.txt")
    r = sub.add_parser("report")
    r.add_argument("grid_dir")
    r.add_argument("control_dir")
    r.add_argument("plan")
    r.add_argument("--splits", nargs="+", default=["dev", "test"])
    r.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        util = json.load(open(a.util)) if a.util else None
        plan = build_plan(util)
        json.dump(plan, open(a.out, "w"), indent=1)
        open(a.list, "w").write(" ".join(plan["configs"]))
        print(len(plan["configs"]), "configs:", " ".join(plan["configs"]))
        return
    plan = json.load(open(a.plan))
    tabs = {s: S.table(a.grid_dir, a.control_dir, s) for s in a.splits}
    for s, tab in tabs.items():
        tab["groups"] = tab.config.map(lambda c: ",".join(plan["groups"].get(c, [])))
        print(f"=== combos, {s}: per config ===")
        print(tab.to_string(index=False))
        summ = summarize(tab, plan)
        print(f"=== combos, {s}: per group (n_pass = configs passing the screening rule) ===")
        print(summ.to_string(index=False))
        for k in KS:
            c, rd = summ[summ.group == f"candidate_k{k}"], summ[summ.group == f"random_k{k}"]
            if len(c) and len(rd):
                c, rd = c.iloc[0], rd.iloc[0]
                print(f"  k={k} candidate {c.n_pass}/{c.n} vs random {rd.n_pass}/{rd.n}: Fisher p = "
                      f"{fisher_two_sided(int(c.n_pass), int(c.n - c.n_pass), int(rd.n_pass), int(rd.n - rd.n_pass)):.3f}")
        if a.out:
            os.makedirs(a.out, exist_ok=True)
            tab.to_csv(os.path.join(a.out, f"combos_{s}.csv"), index=False)
            summ.to_csv(os.path.join(a.out, f"combos_groups_{s}.csv"), index=False)
    if len(tabs) == 2:
        both = set.intersection(*[set(t[t.hierarchy_candidate].config) for t in tabs.values()])
        print("=== passing the rule on BOTH splits (confirmed):", sorted(both) or "none")


if __name__ == "__main__":
    main()
