#!/usr/bin/env python3
"""Fast, overfitting-aware parameter sweep for match.py (stdlib only).

    python3 -m entity_resolver.sweep register_a.csv register_b.csv sample_key.csv --grid thr=14,15,16,17,18
    python3 -m entity_resolver.sweep a.csv b.csv key.csv --grid thr=15,16,17 --grid n_typo=15,17,19
    python3 -m entity_resolver.sweep a.csv b.csv key.csv --final thr=16 n_typo=17          # ONE look at HOLDOUT

Only the key's A rows are scored, so each grid point takes ~1-2 s after a one-off preprocessing.
Grid points are ranked on DEV folds only. HOLDOUT is shown only with --final.
A point is only worth adopting if it beats the default by more than the fold-to-fold spread.
"""
import argparse, itertools, sys
from . import evaluate as ev
from . import match


def evaluate_params(prep, subset, P, truth, ids):
    pairs = {(a, b) for a, b, _ in match.run_match(prep, P, subset)}
    tp, npred, nt = ev.score(truth, pairs, ids)
    return ev.prf(tp, npred, nt), pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("key")
    ap.add_argument("--grid", action="append", default=[], metavar="NAME=v1,v2,...")
    ap.add_argument("--final", nargs="*", metavar="NAME=VALUE", help="evaluate these settings on DEV and HOLDOUT once")
    a = ap.parse_args()
    truth = ev.read_key(a.key)
    all_ids = set(truth)
    dev = {x for x in all_ids if ev.fold_of(x) in ev.DEV_FOLDS}
    hold = all_ids - dev
    cache = {}

    def get_prep(P):
        k = tuple(P[x] for x in match.PREP_KEYS)
        if k not in cache:
            cache[k] = match.prepare(a.a, a.b, P)
        return cache[k]

    def subset_of(prep):
        return [i for i, x in enumerate(prep["recs"]["A"]) if x.rid in all_ids]

    if a.final is not None:
        P = match.parse_overrides([f"{x}" for x in a.final])
        prep = get_prep(P)
        pairs = {(x, y) for x, y, _ in match.run_match(prep, P, subset_of(prep))}
        for name, ids in (("DEV", dev), ("HOLDOUT", hold), ("ALL", all_ids)):
            p, r, f = ev.prf(*ev.score(truth, pairs, ids))
            print(f"{name:<8} P={p:.4f} R={r:.4f} F1={f:.4f}")
        return

    grid = {}
    for g in a.grid:
        k, v = g.split("=", 1)
        if k not in match.DEFAULTS:
            sys.exit(f"unknown parameter {k}")
        grid[k] = [float(x) for x in v.split(",")]
    names = list(grid)
    base = dict(match.DEFAULTS)
    results = []
    for combo in itertools.product(*[grid[n] for n in names]) if names else [()]:
        P = dict(base)
        P.update(dict(zip(names, combo)))
        prep = get_prep(P)
        (p, r, f), pairs = evaluate_params(prep, subset_of(prep), P, truth, dev)
        folds = [ev.prf(*ev.score(truth, pairs, {x for x in dev if ev.fold_of(x) == k}))[2] for k in sorted(ev.DEV_FOLDS)]
        results.append((f, p, r, dict(zip(names, combo)), min(folds), max(folds)))
        print(f"DEV F1={f:.4f} P={p:.4f} R={r:.4f} fold-range={min(folds):.4f}..{max(folds):.4f}  {dict(zip(names, combo))}", flush=True)
    results.sort(key=lambda x: -x[0])
    print("\nbest on DEV:", results[0][3], f"F1={results[0][0]:.4f}")
    print("Adopt only if the gain over the default exceeds the fold range; then run --final once.")


if __name__ == "__main__":
    main()
