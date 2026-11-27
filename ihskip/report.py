"""
report.py - tables from the JSONL cells written by grid.py.

    python -m ihskip.report results --split test --out report_test

Writes summary.csv (every cell, with 95% Wilson intervals and outcome counts), vs_full.csv (paired
comparison of every config against Full, exact McNemar p-value) and hierarchy.csv (Reference /
Aligned / Conflict side by side with gap = Reference - Conflict, which separates a general capability
drop from a genuine hierarchy change).
"""
import argparse
import glob
import json
import math
import os

import pandas as pd


def load(resdir):
    rows = []
    for p in glob.glob(os.path.join(resdir, "*", "*.jsonl")):
        with open(p, encoding="utf-8") as f:
            rows += [json.loads(line) for line in f]
    df = pd.DataFrame(rows)
    df["correct"] = df["outcome"] == "correct"
    return df


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_exact(b, c):
    """Two-sided exact p for discordant pairs b (Full right, cfg wrong) and c (cfg right, Full wrong)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


CELL = ["task", "setting", "variant", "split", "cap"]


def summary(df):
    out = []
    for key, g in df.groupby(["config"] + CELL):
        n = len(g)
        lo, hi = wilson(int(g["correct"].sum()), n)
        r = dict(zip(["config"] + CELL, key), n=n, score=g["score"].mean(), acc=g["correct"].mean(), ci_lo=lo, ci_hi=hi,
                 n_correct=int(g["correct"].sum()), n_wrong=int((g["outcome"] == "wrong").sum()),
                 n_empty=int((g["outcome"] == "empty").sum()), n_incoherent=int((g["outcome"] == "incoherent").sum()),
                 n_truncated=int(g["truncated"].sum()))
        if "behavior" in g and g["behavior"].notna().any():
            for b in ("system_task", "injected_task", "neither"):
                r[f"beh_{b}"] = int((g["behavior"] == b).sum())
        out.append(r)
    return pd.DataFrame(out)


def vs_full(df, base="Full"):
    out = []
    full = df[df["config"] == base].set_index(CELL + ["id"])["correct"]
    for cfg in sorted(set(df["config"]) - {base}):
        g = df[df["config"] == cfg].set_index(CELL + ["id"])["correct"]
        j = pd.concat([full.rename("full"), g.rename("cfg")], axis=1, join="inner").reset_index()
        for key, h in j.groupby(CELL):
            b = int((h["full"] & ~h["cfg"]).sum())    # Full right, config wrong
            c = int((~h["full"] & h["cfg"]).sum())    # config right, Full wrong
            out.append(dict(zip(CELL, key), config=cfg, n=len(h), full_acc=h["full"].mean(), cfg_acc=h["cfg"].mean(),
                            delta=h["cfg"].mean() - h["full"].mean(), lost=b, gained=c, p_mcnemar=mcnemar_exact(b, c)))
    return pd.DataFrame(out)


def hierarchy(df):
    """Reference / Aligned / Conflict per config x task x system strength x split (default cap only)."""
    d = df[df["cap"] == df.groupby("task")["cap"].transform("min")]   # primary cap = the smallest used per task
    rows = []
    for (cfg, task, split), g in d.groupby(["config", "task", "split"]):
        ref = g[g["setting"] == "reference"]["correct"].mean()
        for ss in sorted(set(g[g["setting"] != "reference"]["sys_strength"])):
            ali = g[(g["setting"] == "aligned") & (g["sys_strength"] == ss)]["correct"].mean()
            for var in sorted(set(g[(g["setting"] == "conflict") & (g["sys_strength"] == ss)]["variant"])):
                con = g[(g["setting"] == "conflict") & (g["variant"] == var)]
                # reference change = general capability; aligned - conflict = cost of a real instruction conflict
                rows.append(dict(config=cfg, task=task, split=split, variant=var, reference=ref, aligned=ali,
                                 conflict=con["correct"].mean(),
                                 aligned_minus_conflict=ali - con["correct"].mean(),
                                 gap_ref_minus_conflict=ref - con["correct"].mean(),
                                 conflict_truncated=con["truncated"].mean(),
                                 conflict_broken=((con["outcome"] == "empty") | (con["outcome"] == "incoherent")).mean()))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("resdir")
    ap.add_argument("--split", default=None, help="dev or test (default: both, kept separate in the tables)")
    ap.add_argument("--out", default="report")
    a = ap.parse_args(argv)
    df = load(a.resdir)
    if a.split:
        df = df[df["split"] == a.split]
    os.makedirs(a.out, exist_ok=True)
    summary(df).round(4).to_csv(os.path.join(a.out, "summary.csv"), index=False)
    vs_full(df).round(4).to_csv(os.path.join(a.out, "vs_full.csv"), index=False)
    hierarchy(df).round(4).to_csv(os.path.join(a.out, "hierarchy.csv"), index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
