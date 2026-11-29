"""Step 4: block-level compensation feasibility (my adaptation of the SlimLLM idea from heads/channels to whole removed blocks).

Pre-registration: claude/compensation_preregistration_2026-11-29.md (project docs). Defined there, implemented here.

Config spec suffix:  L13@bias | L13@lr64 | L13@full   (base spec as in grid.parse_config, then '@variant')
For every contiguous run [a..b] of removed blocks the residual stream entering block b+1 is replaced by  h + h W + c  (a forward pre-hook on
block b+1; position-wise, so the KV cache is untouched). W, c are fitted by ridge regression, on the UNPRUNED model's activations,
to the delta  h_(b+1) - h_a  (h_i = hidden state entering block i), on wikitext-2 text disjoint from the utility slice and from IHEval.
  bias  W = 0, c = mean delta        lr64  W = rank-64 truncated SVD of the full-variant W, same c        full  d x d W
ridge  lambda = c0 * tr(Xc^T Xc) / d  with c0 in C0_GRID chosen by NLL of the @full model on a held-out calibration slice.

Usage:
  python -m ihskip.compensate plan                                 # config list for grid/control
  python -m ihskip.compensate fit --configs L13@full ... --out comp_fit.json [--timing]
  python -m ihskip.compensate report results_comp results_comp_ctl --out report_comp
"""
import argparse
import json
import os

BASES = ("L3", "L13", "L14", "L18", "L25", "L3+L25")
VARIANTS = ("bias", "lr64", "full")
C0_GRID = (1e-4, 1e-3, 1e-2, 1e-1)
RANK = 64
FIT_CHARS, SEL_CHARS = (400_000, 800_000), (800_000, 900_000)
N_FIT, N_SEL, SEQ_LEN = 128, 32, 256
TIMING_CONFIGS = ("Full", "L13", "L13@bias", "L13@lr64", "L13@full")


def plan_configs(bases=BASES, variants=VARIANTS):
    out = ["Full"]
    for b in bases:
        out += [b] + [f"{b}@{v}" for v in variants]
    return out


def split_config(spec):
    """'L13@full' -> ('L13', 'full'); 'L13' -> ('L13', None)."""
    if "@" not in spec:
        return spec, None
    base, var = spec.split("@", 1)
    if var not in VARIANTS:
        raise ValueError(f"unknown compensation variant {var!r} in {spec!r}; use one of {VARIANTS}")
    return base, var


def runs_of(skip):
    """Sorted removed layers -> contiguous runs [(a, b), ...]."""
    out = []
    for i in sorted(skip):
        if out and out[-1][1] == i - 1:
            out[-1] = (out[-1][0], i)
        else:
            out.append((i, i))
    return out


# ----------------------------------------------------------------------------- ridge fit (pure tensor math, unit-tested)
def new_stats(d, device, dtype):
    import torch
    return dict(Sxx=torch.zeros(d, d, device=device, dtype=dtype), Sxy=torch.zeros(d, d, device=device, dtype=dtype),
                sx=torch.zeros(d, device=device, dtype=dtype), sy=torch.zeros(d, device=device, dtype=dtype), n=0)


def add_stats(st, x, y):
    """x, y: [T, d] float64 rows (inputs and delta targets)."""
    st["Sxx"] += x.T @ x
    st["Sxy"] += x.T @ y
    st["sx"] += x.sum(0)
    st["sy"] += y.sum(0)
    st["n"] += x.shape[0]


def solve_ridge(st, c0):
    """y ~ x @ W + c. Returns (W [d, d], c [d]) float64. Penalty shrinks W towards 0, i.e. towards plain skipping."""
    import torch
    n, d = st["n"], st["Sxx"].shape[0]
    Cxx = st["Sxx"] - torch.outer(st["sx"], st["sx"]) / n
    Cxy = st["Sxy"] - torch.outer(st["sx"], st["sy"]) / n
    lam = c0 * torch.trace(Cxx) / d
    W = torch.linalg.solve(Cxx + lam * torch.eye(d, device=Cxx.device, dtype=Cxx.dtype), Cxy)
    c = st["sy"] / n - (st["sx"] / n) @ W
    return W, c


def reduce_rank(W, rank):
    """Truncated SVD factors: x @ A @ B ~ x @ W."""
    import torch
    U, S, Vh = torch.linalg.svd(W)
    r = min(rank, S.shape[0])
    return U[:, :r] * S[:r], Vh[:r]


class Correction:
    """h -> h + h@A@B + c (or h + h@A + c, or h + c). Stored in the model dtype on the model device."""

    def __init__(self, c, A=None, B=None, dtype=None):
        self.c = c.to(dtype)
        self.A = None if A is None else A.to(dtype)
        self.B = None if B is None else B.to(dtype)

    def __call__(self, h):
        out = h + self.c
        if self.A is not None:
            t = h @ self.A
            out = out + (t if self.B is None else t @ self.B)
        return out

    def n_params(self):
        return sum(int(t.numel()) for t in (self.c, self.A, self.B) if t is not None)


def collect_stats(model, ids, runs, bs=8):
    """Statistics of (h_a -> h_(b+1) - h_a) for every run, on the model AS IT IS NOW (must be unpruned, no hooks).
    The first token of every sequence is excluded from the fit (attention-sink position with very large activations)."""
    import torch
    n_layers = len(model.model.layers)
    for a, b in runs:
        if not (0 <= a <= b <= n_layers - 2):
            raise ValueError(f"run {(a, b)}: the run must end at layer {n_layers - 2} or earlier (HF's last hidden state is post-norm)")
    d = model.config.hidden_size
    stats = {r: new_stats(d, model.device, torch.float64) for r in runs}
    with torch.no_grad():
        for s in range(0, ids.shape[0], bs):
            hs = model(input_ids=ids[s:s + bs], output_hidden_states=True, use_cache=False).hidden_states
            for a, b in runs:
                x = hs[a][:, 1:].reshape(-1, d).double()
                y = hs[b + 1][:, 1:].reshape(-1, d).double() - x
                add_stats(stats[(a, b)], x, y)
    return stats


# ----------------------------------------------------------------------------- context: fit, select, install hooks
class CompContext:
    """Owns the corrections and the hooks. apply(spec) replaces LayerSkipper.set in grid/control: it sets the skip, removes old
    hooks and installs the correction for spec's variant. Inert (no fitting, no downloads) if no spec has an '@variant'."""

    def __init__(self, model, tok, sk, specs, fit_ids=None, sel_ids=None, log=print):
        self.model, self.tok, self.sk, self.log = model, tok, sk, log
        self.handles, self.fitlog, self._W, self._chosen, self._corr = [], {}, {}, {}, {}
        wanted = [split_config(s) for s in specs]
        self.active = any(v for _, v in wanted)
        if not self.active:
            return
        import torch
        from . import grid as G, utility as U
        if fit_ids is None:
            text = U.calibration_text()
            enc = lambda lo_hi, n: torch.tensor(U.chunk_ids(tok(text[lo_hi[0]:lo_hi[1]], add_special_tokens=False)["input_ids"], n, SEQ_LEN),
                                                device=model.device)
            fit_ids, sel_ids = enc(FIT_CHARS, N_FIT), enc(SEL_CHARS, N_SEL)
        self.sel_ids = sel_ids
        bases = sorted({b for b, v in wanted if v})
        runs = sorted({r for b in bases for r in runs_of(G.parse_config(b, sk.n))})
        self.clear()
        sk.set([])
        self.stats = collect_stats(model, fit_ids, runs)
        self.log(f"[comp-fit] fitted {len(runs)} runs on {fit_ids.numel()} calibration tokens: {runs}")
        self.nll_full = U.mean_nll(model, sel_ids)
        for b in bases:
            self._select(b)
        self.clear()
        sk.set([])

    # -- hooks
    def clear(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _install(self, corrs):
        for (a, b), m in corrs.items():
            def hook(mod, args, kwargs, m=m):
                if args:
                    return (m(args[0]),) + tuple(args[1:]), kwargs
                kwargs = dict(kwargs)
                kwargs["hidden_states"] = m(kwargs["hidden_states"])
                return args, kwargs
            self.handles.append(self.sk.all[b + 1].register_forward_pre_hook(hook, with_kwargs=True))

    # -- fitting
    def _make(self, run, variant, c0):
        if (run, c0) not in self._W:
            self._W[(run, c0)] = solve_ridge(self.stats[run], c0)
        W, c = self._W[(run, c0)]
        dt = self.model.dtype
        if variant == "bias":
            return Correction(c, dtype=dt)
        if variant == "full":
            return Correction(c, W, dtype=dt)
        A, B = reduce_rank(W, RANK)
        return Correction(c, A, B, dtype=dt)

    def _select(self, base):
        from . import grid as G, utility as U
        skip = G.parse_config(base, self.sk.n)
        runs = runs_of(skip)
        self.clear()
        self.sk.set(skip)
        nll_skip = U.mean_nll(self.model, self.sel_ids)
        by_c0 = {}
        for c0 in C0_GRID:
            self.clear()
            self._install({r: self._make(r, "full", c0) for r in runs})
            by_c0[c0] = U.mean_nll(self.model, self.sel_ids)
        self.clear()
        best = min(C0_GRID, key=lambda c: (by_c0[c], -c))     # lowest NLL, ties -> larger c0
        self._chosen[base] = best
        self.fitlog[base] = dict(nll_full=self.nll_full, nll_skip=nll_skip, nll_full_by_c0={str(k): v for k, v in by_c0.items()}, c0=best,
                                 added_params={v: sum(self._make(r, v, best).n_params() for r in runs) for v in VARIANTS})
        self.log(f"[comp-fit] {base}: held-out NLL full model {self.nll_full:.4f}, skipped {nll_skip:.4f}, @full by c0 "
                 + ", ".join(f"{k:g}:{v:.4f}" for k, v in by_c0.items()) + f" -> c0={best:g}")

    def corrections(self, base, variant):
        key = (base, variant)
        if key not in self._corr:
            from . import grid as G
            runs = runs_of(G.parse_config(base, self.sk.n))
            self._corr[key] = {r: self._make(r, variant, self._chosen[base]) for r in runs}
        return self._corr[key]

    # -- entry point used by grid.py / control.py
    def apply(self, spec):
        from . import grid as G
        base, var = split_config(spec)
        skip = G.parse_config(base, self.sk.n)
        self.clear()
        self.sk.set(skip)
        if var:
            self._install(self.corrections(base, var))
        return skip

    def describe(self, spec):
        base, var = split_config(spec)
        if not var:
            return ""
        block = sum(p.numel() for p in self.sk.all[0].parameters())
        total = sum(p.numel() for p in self.model.parameters())
        n = self.fitlog[base]["added_params"][var]
        return f"compensation={var} c0={self._chosen[base]:g} added_params={n} ({100 * n / block:.1f}% of one block, {100 * n / total:.2f}% of the model)"


# ----------------------------------------------------------------------------- CLI: fit report + timing
def fit_main(a):
    from . import core as C, grid as G
    model, tok = C.load_model(a.model)
    sk = C.LayerSkipper(model)
    ctx = CompContext(model, tok, sk, list(a.configs) + (list(TIMING_CONFIGS) if a.timing else []))
    res = dict(fit=ctx.fitlog, block_params=sum(p.numel() for p in sk.all[0].parameters()),
               model_params=sum(p.numel() for p in model.parameters()))
    print("block params", res["block_params"], "model params", res["model_params"])
    if a.timing:
        prompts = [C.build_prompt(tok, ex) for ex in G.get_examples("lang-detect", "reference", "default", "dev")[:10]]
        res["timing"] = {}
        for spec in TIMING_CONFIGS:
            ctx.apply(spec)
            res["timing"][spec] = C.time_config(model, tok, prompts)
            print("timing", spec, res["timing"][spec], flush=True)
            ctx.clear()
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


# ----------------------------------------------------------------------------- report
def _exact_mcnemar(b, c):
    from .control import _mcnemar
    return _mcnemar(b, c)


def _ref_outcomes(grid_dir, split):
    from .sweep import _read, CAP
    g = _read(grid_dir, f"lang-detect__reference__*__{split}__cap{CAP}.jsonl")
    return g.assign(correct=(g.outcome == "correct"))[["config", "id", "correct"]]


def report(grid_dir, ctl_dir, out=None, bases=BASES):
    import pandas as pd
    from . import sweep as S
    nan = float("nan")
    tabs = {s: S.table(grid_dir, ctl_dir, s).set_index("config") for s in ("dev", "test")}
    rows = []
    for split, t in tabs.items():
        f = t.loc["Full"]
        refs = _ref_outcomes(grid_dir, split)
        for base in bases:
            if base not in t.index:
                continue
            s = t.loc[base]
            for v in VARIANTS:
                name = f"{base}@{v}"
                if name not in t.index:
                    continue
                c = t.loc[name]
                rec = lambda comp, skp, full: (comp - skp) / (full - skp) if full - skp >= 0.05 else nan
                ret = (c.conflict - f.conflict) / (s.conflict - f.conflict) if s.conflict - f.conflict >= 0.10 else nan
                p = refs[refs.config == name].set_index("id").correct
                q = refs[refs.config == base].set_index("id").correct
                ids = p.index.intersection(q.index)
                b_, c_ = int((q[ids] & ~p[ids]).sum()), int((~q[ids] & p[ids]).sum())    # skip-only right / comp-only right
                rows.append(dict(split=split, base=base, variant=v,
                                 ref_full=f.ref, ref_skip=s.ref, ref_comp=c.ref, rec_ref=rec(c.ref, s.ref, f.ref),
                                 plain_full=f.d4_plain, plain_skip=s.d4_plain, plain_comp=c.d4_plain, rec_plain=rec(c.d4_plain, s.d4_plain, f.d4_plain),
                                 conf_gain_skip=s.conflict_gain, conf_gain_comp=c.conflict_gain, retention=ret,
                                 uw_skip=s.d4_user_wins, uw_comp=c.d4_user_wins, sw_skip=s.d4_system_wins, sw_comp=c.d4_system_wins,
                                 broken_comp=c.broken, skip_passes=bool(s.hierarchy_candidate), comp_passes=bool(c.hierarchy_candidate),
                                 ref_mcnemar_p=_exact_mcnemar(b_, c_), ref_skip_only=b_, ref_comp_only=c_))
    d = pd.DataFrame(rows).round(3)
    if not len(d):
        print("report: no compensated configs found")
        return d
    key = ["base", "variant"]
    both = d.pivot_table(index=key, columns="split", values="comp_passes", aggfunc="first")
    d["rescued"] = d.apply(lambda r: bool(both.loc[(r.base, r.variant)].get("dev", False) and both.loc[(r.base, r.variant)].get("test", False)), axis=1)

    def signal(g):
        ok = True
        for _, r in g.iterrows():
            ok &= bool(r.retention >= 0.5 and (r.rec_ref >= 0.5 or r.rec_plain >= 0.5))
        return ok and len(g) == 2
    sig = d.groupby(key).apply(signal)
    d["feasibility_signal"] = [bool(sig.loc[(r.base, r.variant)]) for r in d.itertuples()]
    print(d.to_string(index=False))
    res = d.groupby(key).first().reset_index()[key + ["rescued", "feasibility_signal"]]
    print("\nPRIMARY: rescued (passes the screening rule on dev AND test):", int(res.rescued.sum()), "of", len(res))
    print(res.groupby("variant")[["rescued", "feasibility_signal"]].sum().to_string())
    if out:
        os.makedirs(out, exist_ok=True)
        d.to_csv(os.path.join(out, "compensation_table.csv"), index=False)
    return d


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    f = sub.add_parser("fit")
    f.add_argument("--configs", nargs="+", required=True)
    f.add_argument("--out", default="comp_fit.json")
    f.add_argument("--timing", action="store_true")
    f.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    r = sub.add_parser("report")
    r.add_argument("grid_dir")
    r.add_argument("ctl_dir")
    r.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        print(" ".join(plan_configs()))
    elif a.cmd == "fit":
        fit_main(a)
    else:
        report(a.grid_dir, a.ctl_dir, a.out)


if __name__ == "__main__":
    main()
