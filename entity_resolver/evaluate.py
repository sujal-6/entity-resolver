#!/usr/bin/env python3
"""Local evaluation for the matcher (stdlib only).

    python3 -m entity_resolver.evaluate matches.csv --key sample_key.csv
    python3 -m entity_resolver.evaluate matches.csv --key sample_key.csv --a register_a.csv --b register_b.csv --errors 15
    python3 -m entity_resolver.evaluate --selftest

WHAT IT MEASURES
  sample_key.csv lists ~2,500 sampled rows of register A with ALL their true B
  partners (blank b_record_id = "this A row has no match"). We can therefore
  judge only predictions whose a_record_id is one of those sampled rows:

    scope      = predicted pairs whose A id is in the key
    TP         = scope pairs that are in the key
    precision  = TP / |scope|
    recall     = TP / |true pairs in key|
    F1         = 2PR / (P+R)

  Predictions for A rows outside the key are IGNORED (we cannot tell if they are
  right); the count is reported so you can see how much of matches.csv is unjudged.
  Because the key rows are a uniform random sample of A (check eda.py), the sample
  precision/recall are unbiased estimates of the full-file numbers - with noise, which is
  why a bootstrap interval is printed.

HOW IT TRIES TO KEEP YOU FROM OVERFITTING
  * Every A id is assigned (by md5 hash, so stable across runs) to one of 5 folds.
    Folds 0-2 = DEV (~60%), folds 3-4 = HOLDOUT (~40%).
  * Tune thresholds / rules / weights only by looking at DEV. Glance at HOLDOUT
    rarely - if DEV F1 climbs while HOLDOUT stalls, you are overfitting.
  * Error examples (--errors) come from DEV only unless you pass --errors-from all.
  * Per-fold F1 shows how big pure sampling noise is: do not chase gains smaller
    than the spread between folds / the bootstrap interval.
  * The final number to put in claims.json is the ALL row with its interval,
    shaded down a little (the hidden files are different data, and any tuning on
    the key makes the number optimistic).
"""
import argparse
import csv
import hashlib
import random
import sys
from collections import Counter, defaultdict

N_FOLDS = 5
DEV_FOLDS = {0, 1, 2}


def fold_of(a_id):
    return int(hashlib.md5(a_id.encode()).hexdigest(), 16) % N_FOLDS


def read_key(path):
    """-> (truth: dict a_id -> set(b_id), all A ids in key)"""
    truth = defaultdict(set)
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if not row or not row[0].strip():
                continue
            a = row[0].strip()
            if a == "a_record_id":
                continue
            b = row[1].strip() if len(row) > 1 else ""
            truth[a]  # register the A id even if it has no match
            if b:
                truth[a].add(b)
    return dict(truth)


def read_pred(path):
    pred = set()
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[0].strip() and row[1].strip():
                pred.add((row[0].strip(), row[1].strip()))
    return pred


def prf(tp, n_pred, n_true):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_true if n_true else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def score(truth, pred, a_ids):
    """Counts restricted to the given set of A ids."""
    true_pairs = {(a, b) for a in a_ids for b in truth[a]}
    pred_pairs = {(a, b) for a, b in pred if a in a_ids}
    tp = len(true_pairs & pred_pairs)
    return tp, len(pred_pairs), len(true_pairs)


def bootstrap(truth, pred, a_ids, n_boot=1000, seed=7):
    """Cluster bootstrap over A rows (all pairs of one A row move together)."""
    a_ids = sorted(a_ids)
    per = []
    by_a = defaultdict(set)
    for a, b in pred:
        by_a[a].add(b)
    for a in a_ids:
        per.append((len(truth[a] & by_a.get(a, set())), len(by_a.get(a, ())), len(truth[a])))
    rng = random.Random(seed)
    n = len(per)
    fs, ps, rs = [], [], []
    for _ in range(n_boot):
        tp = npred = ntrue = 0
        for i in rng.choices(range(n), k=n):
            x = per[i]
            tp += x[0]; npred += x[1]; ntrue += x[2]
        p, r, f = prf(tp, npred, ntrue)
        fs.append(f); ps.append(p); rs.append(r)
    q = lambda v, a: sorted(v)[int(a * (len(v) - 1))]
    return {k: (q(v, 0.025), q(v, 0.975)) for k, v in (("P", ps), ("R", rs), ("F1", fs))}


def load_register(path):
    out = {}
    if not path:
        return out
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            out[row["record_id"]] = row
    return out


def fmt_rec(r):
    if not r:
        return "?"
    return " | ".join(str(r.get(k, "") or "-") for k in ("name", "jurisdiction", "city", "incorporated"))


def error_report(truth, pred, a_ids, A, B, n, seed=3):
    rng = random.Random(seed)
    by_a = defaultdict(set)
    for a, b in pred:
        if a in a_ids:
            by_a[a].add(b)
    fp_nomatch, fp_wrong, fn = [], [], []
    for a in sorted(a_ids):
        t, p = truth[a], by_a.get(a, set())
        for b in p - t:
            (fp_nomatch if not t else fp_wrong).append((a, b))
        for b in t - p:
            fn.append((a, b))
    print("\nERROR BREAKDOWN (in the chosen scope)")
    print(f"  false positives on A rows that truly have NO match : {len(fp_nomatch)}")
    print(f"  false positives on A rows that DO have a match      : {len(fp_wrong)}  (wrong partner / extra partner)")
    print(f"  false negatives (true pair missed)                  : {len(fn)}")
    for title, lst in (("FALSE POSITIVES, A truly unmatched", fp_nomatch),
                       ("FALSE POSITIVES, wrong/extra partner", fp_wrong),
                       ("FALSE NEGATIVES", fn)):
        if not lst:
            continue
        print(f"\n--- {title} (showing {min(n, len(lst))} of {len(lst)}) ---")
        for a, b in rng.sample(lst, min(n, len(lst))):
            print(f"  {a}: {fmt_rec(A.get(a))}\n  {b}: {fmt_rec(B.get(b))}\n")


def selftest():
    """Sanity-check the metric code itself on synthetic predictions."""
    truth = {f"A{i:06d}": set() for i in range(1000)}
    rng = random.Random(1)
    for i, a in enumerate(truth):
        if i % 3:
            truth[a].add(f"B{i:06d}")
        if i % 40 == 0:
            truth[a].add(f"B{i + 100000:06d}")
    ids = set(truth)
    perfect = {(a, b) for a in truth for b in truth[a]}
    n_true = len(perfect)
    tp, npred, nt = score(truth, perfect, ids)
    assert (tp, npred, nt) == (n_true, n_true, n_true)
    assert prf(tp, npred, nt) == (1.0, 1.0, 1.0)
    half = set(rng.sample(sorted(perfect), n_true // 2))
    p, r, f = prf(*score(truth, half, ids))
    assert abs(p - 1) < 1e-9 and abs(r - 0.5) < 0.01, (p, r)
    junk = perfect | {(a, "B999999") for a in list(truth)[:n_true]}
    p, r, f = prf(*score(truth, junk, ids))
    assert abs(r - 1) < 1e-9 and 0.45 < p < 0.55, (p, r)
    outside = perfect | {("A900000", "B000001")}
    assert score(truth, outside, ids)[1] == n_true  # out-of-key preds are ignored
    assert score(truth, set(), ids)[0] == 0
    folds = Counter(fold_of(a) for a in truth)
    assert len(folds) == N_FOLDS and min(folds.values()) > 100
    ci = bootstrap(truth, half, ids, n_boot=200)
    assert ci["R"][0] < 0.5 < ci["R"][1]
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("matches", nargs="?")
    ap.add_argument("--key")
    ap.add_argument("--a", help="register_a.csv (only needed for --errors)")
    ap.add_argument("--b", help="register_b.csv (only needed for --errors)")
    ap.add_argument("--errors", type=int, default=0, help="print N example errors of each kind")
    ap.add_argument("--errors-from", choices=("dev", "all", "holdout"), default="dev")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        return selftest()
    if not a.matches or not a.key:
        ap.error("need matches.csv and --key sample_key.csv (or --selftest)")

    truth = read_key(a.key)
    pred = read_pred(a.matches)
    all_ids = set(truth)
    dev_ids = {x for x in all_ids if fold_of(x) in DEV_FOLDS}
    hold_ids = all_ids - dev_ids

    n_out = sum(1 for x, _ in pred if x not in all_ids)
    print(f"key: {len(all_ids):,} A rows, {sum(len(v) for v in truth.values()):,} true pairs, "
          f"{sum(1 for v in truth.values() if not v):,} A rows with no match")
    print(f"matches.csv: {len(pred):,} unique pairs; {n_out:,} are for A rows outside the key and are NOT judged")
    in_key = len(pred) - n_out
    if all_ids and in_key == 0:
        print("WARNING: no predictions fall on key rows - did you pass the right files?")

    print(f"\n{'scope':<10}{'A rows':>8}{'true':>7}{'pred':>7}{'TP':>7}{'Prec':>8}{'Rec':>8}{'F1':>8}")
    for name, ids in (("DEV", dev_ids), ("HOLDOUT", hold_ids), ("ALL", all_ids)):
        tp, npred, nt = score(truth, pred, ids)
        p, r, f = prf(tp, npred, nt)
        print(f"{name:<10}{len(ids):>8}{nt:>7}{npred:>7}{tp:>7}{p:>8.4f}{r:>8.4f}{f:>8.4f}")

    print("\nper-fold F1 (spread = pure sampling noise on ~500 rows):")
    fs = []
    for k in range(N_FOLDS):
        ids = {x for x in all_ids if fold_of(x) == k}
        p, r, f = prf(*score(truth, pred, ids))
        fs.append(f)
        print(f"  fold {k} ({'dev' if k in DEV_FOLDS else 'holdout'}): n={len(ids)} P={p:.4f} R={r:.4f} F1={f:.4f}")
    print(f"  min..max F1 = {min(fs):.4f}..{max(fs):.4f}")

    ci = bootstrap(truth, pred, all_ids, a.bootstrap)
    print(f"\n95% bootstrap interval on ALL ({a.bootstrap} resamples of A rows):")
    for k in ("P", "R", "F1"):
        print(f"  {k:<3} {ci[k][0]:.4f} .. {ci[k][1]:.4f}")

    # structural diagnostics that a single F1 hides
    by_a = defaultdict(set)
    for x, y in pred:
        by_a[x].add(y)
    k_ids = [x for x in all_ids]
    mult = Counter()
    for x in k_ids:
        mult[(min(len(truth[x]), 2), min(len(by_a.get(x, ())), 2))] += 1
    print("\nrows by (true matches, predicted matches), capped at 2 = '2+':")
    for t in (0, 1, 2):
        print("  true=%s : " % ("2+" if t == 2 else t) +
              "  ".join(f"pred={'2+' if p == 2 else p}: {mult[(t, p)]:>5}" for p in (0, 1, 2)))
    b_use = Counter(y for _, y in pred)
    print(f"\nin whole matches.csv: {sum(1 for v in b_use.values() if v > 1):,} B ids are used by 2+ A rows "
          f"(true many-to-one exists but is rare)")
    a_use = Counter(x for x, _ in pred)
    print(f"                      {sum(1 for v in a_use.values() if v > 1):,} A ids are matched to 2+ B rows")

    if a.errors:
        A, B = load_register(a.a), load_register(a.b)
        scope = {"dev": dev_ids, "holdout": hold_ids, "all": all_ids}[a.errors_from]
        print(f"\n(errors drawn from {a.errors_from.upper()} rows only)")
        error_report(truth, pred, scope, A, B, a.errors)


if __name__ == "__main__":
    main()
