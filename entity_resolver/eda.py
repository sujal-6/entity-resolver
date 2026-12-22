#!/usr/bin/env python3
"""Exploratory analysis of the two registers (stdlib only, ~1-3 min on 50k x 50k rows).

    python3 -m entity_resolver.eda register_a.csv register_b.csv sample_key.csv
    python3 -m entity_resolver.eda register_a.csv register_b.csv sample_key.csv --examples 6 --out eda_report.txt

Prints a report (also saved to --out, default eda_report.txt). Paste the WHOLE
report back. It contains only record contents of the synthetic registers.
Sections:
  1 load / shape / missing values        5 registry_ref
  2 jurisdiction + city                  6 names: casing, legal suffixes, typos
  3 address                              7 duplicates, overlap, blocking cost
  4 incorporated (date formats)          8 sample_key: cardinality, field agreement,name-noise taxonomy, blocking recall,naive name-only baseline
"""
import argparse
import csv
import difflib
import io
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict

COLS = ["record_id", "name", "jurisdiction", "city", "address_line", "incorporated", "registry_ref"]
PLACEHOLDERS = {"na", "n/a", "null", "none", "nan", "-", "--", "unknown", "?", "nil", "tbd", "0"}
LEGAL = {  # seed list only; section 6 shows what the data really contains
    "ltd", "limited", "pvt", "private", "pte", "plc", "llc", "inc", "incorporated", "corp", "corporation",
    "co", "company", "gmbh", "ag", "aktiengesellschaft", "sa", "sarl", "nv", "bv", "kk", "kabushiki",
    "kaisha", "ltda", "fze", "lp", "llp", "sas", "srl", "spa", "ab", "as", "oy", "pty", "fzco", "fzc", "dmcc",
    "gesellschaft", "mbh", "limitada", "ltee", "bhd", "sdn", "pjsc", "ooo", "jsc", "cv", "ug", "kg",
}
CONNECT = {"&": "and", "bros": "brothers", "intl": "international", "natl": "national", "grp": "group",
           "mfg": "manufacturing", "ind": "industries", "inds": "industries", "svcs": "services",
           "tech": "technology", "sys": "systems"}


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def write(self, s):
        sys.__stdout__.write(s)
        self.f.write(s)

    def flush(self):
        sys.__stdout__.flush()
        self.f.flush()


def H(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def pct(n, d):
    return f"{n:,} ({100.0 * n / d:.1f}%)" if d else f"{n:,}"


def top(counter, n=15):
    return ", ".join(f"{k!r}:{v:,}" for k, v in counter.most_common(n))


# ---------------------------------------------------------------- helpers
def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def is_missing(v):
    return v is None or v.strip() == "" or v.strip().lower() in PLACEHOLDERS


def tokens(name):
    s = strip_accents(name or "").lower().replace("&", " & ")
    s = s.replace(".", "")
    s = re.sub(r"[,;:'\"()\[\]/\\\-_]", " ", s)
    return s.split()


def split_legal(toks):
    toks = list(toks)
    suf = []
    while len(toks) > 1 and toks[-1] in LEGAL:
        suf.insert(0, toks.pop())
    return toks, suf


def norm_conn(toks):
    return [CONNECT.get(t, t) for t in toks]


def osa(a, b, cap=3):
    """Optimal-string-alignment (Damerau) distance with early exit."""
    if a == b:
        return 0
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            c = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + c)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        prev2, prev = prev, cur
        if min(cur) > cap:
            return cap + 1
    return prev[-1]


MONTHS = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}


def parse_date(s):
    """-> (kind, year, month, day, ambiguous). Missing parts are None."""
    if is_missing(s):
        return ("missing", None, None, None, False)
    s = s.strip()
    m = re.fullmatch(r"(\d{4})", s)
    if m:
        return ("year_only", int(m[1]), None, None, False)
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        return ("iso", int(m[1]), int(m[2]), int(m[3]), False)
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})[T ]\d{1,2}:\d{2}(:\d{2})?(\.\d+)?(Z|[+-]\d{2}:?\d{2})?", s)
    if m:
        return ("iso_timestamp", int(m[1]), int(m[2]), int(m[3]), False)
    m = re.fullmatch(r"(\d{4})/(\d{1,2})/(\d{1,2})", s)
    if m:
        return ("ymd_slash", int(m[1]), int(m[2]), int(m[3]), False)
    m = re.fullmatch(r"(\d{4})(\d{2})(\d{2})", s)
    if m:
        return ("compact_ymd", int(m[1]), int(m[2]), int(m[3]), False)
    m = re.fullmatch(r"(\d{1,2})([/.\-])(\d{1,2})\2(\d{4})", s)
    if m:
        a, sep, b, y = int(m[1]), m[2], int(m[3]), int(m[4])
        tag = {"/": "slash", ".": "dot", "-": "dash"}[sep]
        if a > 12 and b <= 12:
            return (f"dmy_{tag}", y, b, a, False)
        if b > 12 and a <= 12:
            return (f"mdy_{tag}", y, a, b, False)
        return (f"ambiguous_{tag}", y, a, b, a != b)  # month/day order unknown; stored as (a,b)
    m = re.fullmatch(r"(\d{1,2})[ \-]([A-Za-z]{3,9})[ \-,]+(\d{4})", s)
    if m and m[2][:3].lower() in MONTHS:
        return ("d_mon_y_text", int(m[3]), MONTHS[m[2][:3].lower()], int(m[1]), False)
    m = re.fullmatch(r"([A-Za-z]{3,9})\.? (\d{1,2}),? (\d{4})", s)
    if m and m[1][:3].lower() in MONTHS:
        return ("mon_d_y_text", int(m[3]), MONTHS[m[1][:3].lower()], int(m[2]), False)
    m = re.fullmatch(r"(\d{4})-(\d{2})", s)
    if m:
        return ("year_month", int(m[1]), int(m[2]), None, False)
    return ("OTHER", None, None, None, False)


def load(path):
    raw = open(path, "rb").read()
    enc = "utf-8-sig"
    try:
        text = raw.decode(enc)
    except UnicodeDecodeError:
        enc = "latin-1"
        text = raw.decode(enc)
    rdr = csv.reader(io.StringIO(text, newline=""))
    rows, bad = [], 0
    header = next(rdr)
    for r in rdr:
        if not r:
            continue
        if len(r) != len(header):
            bad += 1
            continue
        rows.append(dict(zip(header, r)))
    return rows, header, enc, bad, raw[:3] == b"\xef\xbb\xbf"


# ---------------------------------------------------------------- sections
def sec1(name, rows, header, enc, bad, bom):
    print(f"\n--- file {name}: {len(rows):,} rows ---")
    print(f"header={header} encoding={enc} BOM={bom} malformed_rows={bad}")
    ids = [r["record_id"] for r in rows]
    pat = Counter(re.sub(r"\d", "9", i) for i in ids)
    print(f"record_id shapes: {top(pat, 5)}; unique={len(set(ids)):,}")
    print("missing / placeholder / whitespace-padded per column:")
    for c in COLS[1:]:
        vals = [r.get(c, "") for r in rows]
        empty = sum(1 for v in vals if v.strip() == "")
        ph = sum(1 for v in vals if v.strip() != "" and v.strip().lower() in PLACEHOLDERS)
        pad = sum(1 for v in vals if v != v.strip())
        print(f"  {c:<14} empty={pct(empty, len(rows)):<16} placeholder={ph:<6} padded={pad}")
    both = Counter(sum(1 for c in ("jurisdiction", "city", "address_line", "incorporated", "registry_ref")
                       if is_missing(r[c])) for r in rows)
    print(f"# of missing among the 5 optional fields per row: {sorted(both.items())}")


def sec2(name, rows, ex):
    print(f"\n--- {name}: jurisdiction & city ---")
    jur = Counter(r["jurisdiction"] for r in rows)
    print(f"jurisdiction values: {top(jur, 25)}")
    odd = [j for j in jur if j and not re.fullmatch(r"[A-Z]{2}", j)]
    print(f"  not 2 uppercase letters: {odd[:15]}")
    cities = Counter(r["city"] for r in rows if r["city"].strip())
    print(f"distinct city strings={len(cities):,}; top: {top(cities, 18)}")
    codes = Counter(c for c in cities.elements() if re.fullmatch(r"[A-Z]{2,4}", c))
    print(f"  city looks like an UPPERCASE CODE (2-4 letters): {pct(sum(codes.values()), sum(cities.values()))}; {top(codes, 15)}")
    dig = [r for r in rows if re.search(r"\d", r["city"])]
    print(f"  city contains a digit (address leaked into city?): {pct(len(dig), len(rows))}")
    for r in dig[:ex]:
        print(f"    {r['record_id']} city={r['city']!r} address={r['address_line']!r} jur={r['jurisdiction']}")
    swapped = [r for r in rows if r["city"].strip() and r["address_line"].strip()
               and re.search(r"\d", r["city"]) and not re.search(r"\d", r["address_line"])]
    print(f"  city has digits AND address has none (looks swapped): {len(swapped):,}")
    # city -> jurisdiction purity
    cj = defaultdict(Counter)
    for r in rows:
        if r["city"].strip() and r["jurisdiction"].strip() and r["city"] not in codes and not re.search(r"\d", r["city"]):
            cj[r["city"]][r["jurisdiction"]] += 1
    tot = sum(sum(c.values()) for c in cj.values())
    minority = sum(sum(c.values()) - c.most_common(1)[0][1] for c in cj.values())
    print(f"  city->jurisdiction: cities with >1 jurisdiction: {sum(1 for c in cj.values() if len(c) > 1)} of {len(cj)}; "
          f"minority-jurisdiction rows {pct(minority, tot)}")
    shown = 0
    for city, c in cj.items():
        if len(c) > 1 and shown < 5:
            print(f"    {city}: {dict(c)}")
            shown += 1
    byj = defaultdict(Counter)
    for r in rows:
        if r["jurisdiction"]:
            byj[r["jurisdiction"]][r["city"] or "<empty>"] += 1
    print("  top cities per jurisdiction:")
    for j, c in sorted(byj.items(), key=lambda x: -sum(x[1].values()))[:12]:
        print(f"    {j} (n={sum(c.values()):,}): {top(c, 8)}")


def addr_shape(a):
    a = re.sub(r"\d+", "9", a)
    return a


def sec3(name, rows, ex):
    print(f"\n--- {name}: address_line ---")
    vals = [r for r in rows if r["address_line"].strip()]
    print(f"non-empty: {pct(len(vals), len(rows))}")
    shapes = Counter()
    for r in vals:
        a = addr_shape(r["address_line"])
        a = re.sub(r",\s*[^,]+$", ", <CITY>", a)
        shapes[a] += 1
    print(f"shapes (digits->9, trailing city->CITY), {len(shapes)} distinct: {top(shapes, 14)}")
    inc_city = sum(1 for r in vals if r["city"].strip() and strip_accents(r["city"]).lower() in strip_accents(r["address_line"]).lower())
    print(f"  address contains the row's own city text: {pct(inc_city, len(vals))}")
    nocomma = [r for r in vals if "," not in r["address_line"]]
    print(f"  addresses without a comma (maybe just a city): {len(nocomma):,}; e.g. {[r['address_line'] for r in nocomma[:6]]}")
    print(f"  address == city: {sum(1 for r in vals if r['address_line'].strip().lower() == r['city'].strip().lower()):,}")
    abbr = sum(1 for r in vals if re.search(r"\b(st|rd|ave|blvd|str)\b", r["address_line"].lower()))
    print(f"  address has street abbreviations (St/Rd/Ave/...): {abbr}")


def sec4(name, rows, ex):
    print(f"\n--- {name}: incorporated ---")
    kinds = Counter()
    samples = defaultdict(list)
    years = []
    for r in rows:
        k, y, m, d, amb = parse_date(r["incorporated"])
        kinds[k] += 1
        if len(samples[k]) < 3:
            samples[k].append(r["incorporated"])
        if y:
            years.append(y)
    for k, v in kinds.most_common():
        print(f"  {k:<18}{pct(v, len(rows)):<16} e.g. {samples[k]}")
    if years:
        ys = sorted(years)
        print(f"  year range {ys[0]}..{ys[-1]}; median {ys[len(ys)//2]}; <1800: {sum(1 for y in ys if y < 1800)}; >2026: {sum(1 for y in ys if y > 2026)}")
    amb = sum(v for k, v in kinds.items() if k.startswith("ambiguous"))
    resolved = sum(v for k, v in kinds.items() if k.startswith(("dmy", "mdy")))
    print(f"  slash/dot/dash dates: day-first proven={sum(v for k,v in kinds.items() if k.startswith('dmy'))}, "
          f"month-first proven={sum(v for k,v in kinds.items() if k.startswith('mdy'))}, ambiguous (both <=12)={amb}")
    print("  -> if only one of dmy/mdy is ever proven, the file uses that one convention.")


def sec5(name, rows, ex):
    print(f"\n--- {name}: registry_ref ---")
    vals = [r["registry_ref"].strip() for r in rows if r["registry_ref"].strip()]
    print(f"non-empty: {pct(len(vals), len(rows))}; unique={len(set(vals)):,}")
    shapes = Counter(re.sub(r"[A-Za-z]", "L", re.sub(r"\d", "9", v)) for v in vals)
    print(f"shapes: {top(shapes, 6)}")
    print(f"prefix letters: {top(Counter(v[:1] for v in vals), 6)}")
    dups = [v for v, c in Counter(vals).items() if c > 1]
    print(f"duplicated within file: {len(dups)}")


def name_stats(name, rows, ex):
    print(f"\n--- {name}: name ---")
    names = [r["name"] for r in rows]
    case = Counter()
    for n in names:
        letters = [c for c in n if c.isalpha()]
        if not letters:
            case["no-letters"] += 1
        elif n.isupper():
            case["UPPER"] += 1
        elif n.islower():
            case["lower"] += 1
        elif n == n.title() or all(w[:1].isupper() for w in n.split()):
            case["Title-ish"] += 1
        else:
            case["mixed"] += 1
    print(f"casing: {top(case, 6)}")
    print(f"leading/trailing space: {sum(1 for n in names if n != n.strip())}; double spaces: {sum(1 for n in names if '  ' in n)}; "
          f"tabs/newlines: {sum(1 for n in names if re.search(r'[\t\r\n]', n))}; non-ASCII: {sum(1 for n in names if any(ord(c) > 127 for c in n))}")
    punct = Counter(c for n in names for c in n if not c.isalnum() and c != " ")
    print(f"punctuation chars: {top(punct, 12)}")
    ntok = Counter(len(tokens(n)) for n in names)
    print(f"token-count distribution: {sorted(ntok.items())}")
    last1, last2, nolegal = Counter(), Counter(), Counter()
    for n in names:
        t = tokens(n)
        if t:
            last1[t[-1]] += 1
        if len(t) > 1:
            last2[" ".join(t[-2:])] += 1
        core, suf = split_legal(t)
        if not suf:
            nolegal[t[-1] if t else ""] += 1
    print(f"last token (lowercased, periods removed), top 40: {top(last1, 40)}")
    print(f"last two tokens, top 30: {top(last2, 30)}")
    print(f"names with NO recognised legal suffix: {pct(sum(nolegal.values()), len(names))}; their last tokens: {top(nolegal, 15)}")
    # suffix variants per jurisdiction
    bj = defaultdict(Counter)
    for r in rows:
        t = tokens(r["name"])
        core, suf = split_legal(t)
        bj[r["jurisdiction"] or "<none>"][" ".join(suf) or "<nosuffix>"] += 1
    print("legal-suffix forms by jurisdiction (seed-list based; shows country<->form consistency):")
    for j, c in sorted(bj.items(), key=lambda x: -sum(x[1].values())):
        print(f"  {j} (n={sum(c.values()):,}): {top(c, 14)}")
    raw_forms = defaultdict(Counter)
    for r in rows:
        core, suf = split_legal(tokens(r["name"]))
        if suf:
            raw_forms["_".join(suf)][" ".join(r["name"].split()[-len(suf):])] += 1
    print("raw spellings of the most common suffix keys:")
    for k, c in sorted(raw_forms.items(), key=lambda x: -sum(x[1].values()))[:14]:
        print(f"  {k}: {top(c, 8)}")


def typo_scan(rowsA, rowsB, ex):
    print("\n--- typo scan over name tokens (both files) ---")
    df = Counter()
    nrows = 0
    for rows in (rowsA, rowsB):
        for r in rows:
            nrows += 1
            core, _ = split_legal(tokens(r["name"]))
            for t in set(core):
                if t.isalpha() and len(t) >= 4:
                    df[t] += 1
    freq = {t for t, c in df.items() if c >= 30}

    def variants(w):
        return {w} | {w[:i] + w[i + 1:] for i in range(len(w))}
    index = defaultdict(set)
    for f in freq:
        for v in variants(f):
            index[v].add(f)
    typos = {}
    for t, c in df.items():
        if t in freq or c > 3:
            continue
        cands = set()
        for v in variants(t):
            cands |= index.get(v, set())
        for f in cands:
            if osa(t, f, 1) == 1:
                typos[t] = f
                break
    kind = Counter()
    for t, f in typos.items():
        if len(t) == len(f):
            kind["substitution_or_transposition"] += 1
        elif len(t) < len(f):
            kind["deletion"] += 1
        else:
            kind["insertion"] += 1
    affected = 0
    for rows in (rowsA, rowsB):
        for r in rows:
            core, _ = split_legal(tokens(r["name"]))
            if any(t in typos for t in core):
                affected += 1
    print(f"frequent tokens (df>=30): {len(freq)}; rare tokens (df<=3) within edit-distance 1 of a frequent token: {len(typos)}")
    print(f"types: {dict(kind)}; names containing such a token: {pct(affected, nrows)}  (lower bound: typos in coined stems are invisible here)")
    items = list(typos.items())
    random.Random(1).shuffle(items)
    print("examples (typo -> frequent word): " + ", ".join(f"{t}->{f}" for t, f in items[:25]))
    print("top frequent tokens (df): " + top(Counter({t: df[t] for t in freq}), 45))


def core_key(name):
    core, suf = split_legal(tokens(name))
    return " ".join(norm_conn(core)), suf


def sec7(rowsA, rowsB):
    print("\n--- duplicates, overlap and blocking cost (no key needed) ---")
    for nm, rows in (("A", rowsA), ("B", rowsB)):
        g = defaultdict(list)
        for r in rows:
            g[core_key(r["name"])[0]].append(r)
        multi = {k: v for k, v in g.items() if len(v) > 1}
        gj = defaultdict(list)
        for r in rows:
            gj[(core_key(r["name"])[0], r["jurisdiction"])].append(r)
        print(f"{nm}: distinct suffix-stripped normalised names={len(g):,} of {len(rows):,}; names shared by 2+ rows={len(multi):,} "
              f"(max group {max((len(v) for v in g.values()), default=0)}); same name AND same jurisdiction: "
              f"{sum(1 for v in gj.values() if len(v) > 1 and v[0]['jurisdiction'])}")
        ex = list(multi.items())[:4]
        for k, v in ex:
            print(f"   '{k}': " + " || ".join(f"{r['record_id']}:{r['name']}|{r['jurisdiction']}|{r['city']}|{r['incorporated']}" for r in v[:3]))
    ga = defaultdict(int)
    for r in rowsA:
        ga[core_key(r["name"])[0]] += 1
    gb = defaultdict(int)
    for r in rowsB:
        gb[core_key(r["name"])[0]] += 1
    exact_a = sum(1 for r in rowsA if core_key(r["name"])[0] in gb)
    print(f"A rows whose normalised core name appears EXACTLY in B: {pct(exact_a, len(rowsA))}  (lower bound of matchable share)")

    def tok_sets(rows):
        return [set(split_legal(tokens(r["name"]))[0]) for r in rows]
    tA, tB = tok_sets(rowsA), tok_sets(rowsB)
    dfB = Counter(t for s in tB for t in s)
    dfA = Counter(t for s in tA for t in s)
    print("blocking cost (candidate pairs A x B; 90 s on 1 core ~ at most a few million cheap comparisons):")
    for label, fa, fb in (
        ("first core token", lambda r: {(core_key(r['name'])[0].split() or [''])[0]}, None),
        ("first 4 chars of core", lambda r: {core_key(r['name'])[0][:4]}, None),
        ("first 3 chars of each token", None, None),
    ):
        ia, ib = defaultdict(int), defaultdict(int)
        for rows, idx in ((rowsA, ia), (rowsB, ib)):
            for r in rows:
                if fa:
                    ks = fa(r)
                else:
                    ks = {t[:3] for t in split_legal(tokens(r["name"]))[0] if len(t) >= 3}
                for k in ks:
                    idx[k] += 1
        total = sum(ia[k] * ib.get(k, 0) for k in ia)
        mx = max(((ia[k] * ib.get(k, 0), k) for k in ia), default=(0, ""))
        print(f"  {label:<30} pairs={total:>14,}  largest block={mx[1]!r} ({ia.get(mx[1],0)}x{ib.get(mx[1],0)})  blocks={len(ia):,}")
    rare = [t for t in dfB if dfB[t] <= 20 and dfA.get(t, 0) <= 20]
    print(f"  tokens with df<=20 in both files: {len(rare):,}; pairs generated via those tokens ~ {sum(dfA[t]*dfB[t] for t in rare):,}")
    print("  most common tokens (df in A): " + top(Counter({t: dfA[t] for t in dfA}), 25))


# ---------------------------------------------------------------- key analysis
def load_key(path):
    truth = defaultdict(list)
    for row in csv.reader(open(path, newline="", encoding="utf-8-sig")):
        if not row or not row[0].strip() or row[0].strip() == "a_record_id":
            continue
        truth[row[0].strip()]
        if len(row) > 1 and row[1].strip():
            truth[row[0].strip()].append(row[1].strip())
    return truth


def short(r):
    return " | ".join(r[c] or "-" for c in ("name", "jurisdiction", "city", "address_line", "incorporated", "registry_ref"))


def classify_name_pair(na, nb):
    if na == nb:
        return "identical string"
    if re.sub(r"\s+", " ", na.strip()).lower() == re.sub(r"\s+", " ", nb.strip()).lower():
        return "case/whitespace only"
    ta, tb = tokens(na), tokens(nb)
    if ta == tb:
        return "punctuation/period only"
    ca, sa = split_legal(ta)
    cb, sb = split_legal(tb)
    if ca == cb:
        return "legal suffix variant only"
    if norm_conn(ca) == norm_conn(cb):
        return "abbrev/connector (&/and, Bros, Intl...)"
    if sorted(norm_conn(ca)) == sorted(norm_conn(cb)):
        return "token reorder"
    xa, xb = " ".join(norm_conn(ca)), " ".join(norm_conn(cb))
    d = osa(xa, xb, 3)
    if d <= 2:
        return f"typo in core (edit dist {d})" + (" + suffix differs" if sa != sb else "")
    A_, B_ = set(norm_conn(ca)), set(norm_conn(cb))
    if A_ <= B_ or B_ <= A_:
        return "token dropped/added"
    if d <= 4:
        return "larger edit (3-4)"
    return "other (big difference)"


def date_cmp(a, b):
    ka, ya, ma, da, aa = parse_date(a)
    kb, yb, mb, db, ab = parse_date(b)
    if ka == "missing" and kb == "missing":
        return "both missing"
    if ka == "missing" or kb == "missing":
        return "one missing"
    if ya is None or yb is None:
        return "unparseable"
    if ya != yb:
        return "year differs"
    if ma is None or mb is None:
        return "year equal (one/both year-only)"
    if (ma, da) == (mb, db):
        return "full date equal"
    if (ma, da) == (db, mb):
        return "same year, month/day SWAPPED"
    return "same year, different month/day"


def city_cmp(a, b):
    a, b = strip_accents(a.strip()).lower(), strip_accents(b.strip()).lower()
    if not a and not b:
        return "both missing"
    if not a or not b:
        return "one missing"
    if a == b:
        return "equal"
    for s, l in ((a, b), (b, a)):
        if len(s) <= 4 and s.isalpha() and l.startswith(s):
            return "code vs full name"
    if re.search(r"\d", a) or re.search(r"\d", b):
        return "digit in one (address in city?)"
    return "conflict"


def simple_cmp(a, b):
    a, b = a.strip().upper(), b.strip().upper()
    if not a and not b:
        return "both missing"
    if not a or not b:
        return "one missing"
    return "equal" if a == b else "conflict"


def addr_cmp(a, b):
    a, b = strip_accents(a.strip()).lower(), strip_accents(b.strip()).lower()
    if not a and not b:
        return "both missing"
    if not a or not b:
        return "one missing"
    if a == b:
        return "equal"
    na, nb = re.findall(r"\d+", a), re.findall(r"\d+", b)
    ca, cb = a.rsplit(",", 1)[-1].strip(), b.rsplit(",", 1)[-1].strip()
    if na and na == nb:
        return "same number, text differs"
    if ca == cb:
        return "same trailing city, number differs"
    return "differs"


def ref_cmp(a, b):
    a, b = a.strip(), b.strip()
    if not a and not b:
        return "both missing"
    if not a or not b:
        return "one missing"
    da, db = re.sub(r"\D", "", a), re.sub(r"\D", "", b)
    return "digits equal" if da == db else "digits differ"


def sec8(A, B, truth, ex):
    H("8  sample_key analysis")
    ids = list(truth)
    n = len(ids)
    missing_in_a = [x for x in ids if x not in A]
    mult = Counter(len(v) for v in truth.values())
    pairs = [(a, b) for a, v in truth.items() for b in v]
    print(f"key A rows={n:,}; not found in register_a: {len(missing_in_a)}; true pairs={len(pairs):,}")
    print(f"matches per A row: {sorted(mult.items())}  -> {pct(mult[0], n)} of A rows have NO partner")
    miss_b = [b for _, b in pairs if b not in B]
    print(f"pairs whose B id is not in register_b: {len(miss_b)}")
    bc = Counter(b for _, b in pairs)
    print(f"distinct B ids={len(bc):,}; B ids claimed by 2+ sampled A rows={sum(1 for v in bc.values() if v > 1)}")
    sel = sorted(int(x[1:]) for x in ids)
    dec = Counter(i * 10 // (max(int(r['record_id'][1:]) for r in A.values()) + 1) for i in sel)
    print(f"sampling uniformity across A id deciles: {sorted(dec.items())}")
    f = n / len(A)
    print(f"sampling fraction f={f:.3f}. B ids claimed by 2+ sampled A rows scale ~1/f^2 -> population many-to-one B rows est. "
          f"{sum(1 for v in bc.values() if v > 1) / (f * f):,.0f} (very rough)")
    print(f"est. matched share of A: {1 - mult[0] / n:.3f}; est. B rows with any partner ~ {len(bc) / f:,.0f} of {len(B):,} (if sample is representative)")

    rows_p = [(A[a], B[b]) for a, b in pairs if a in A and b in B]
    print("\n--- A<->B field agreement on TRUE pairs ---")
    for label, fn in (("jurisdiction", lambda x, y: simple_cmp(x["jurisdiction"], y["jurisdiction"])),
                      ("city", lambda x, y: city_cmp(x["city"], y["city"])),
                      ("address_line", lambda x, y: addr_cmp(x["address_line"], y["address_line"])),
                      ("incorporated", lambda x, y: date_cmp(x["incorporated"], y["incorporated"])),
                      ("registry_ref", lambda x, y: ref_cmp(x["registry_ref"], y["registry_ref"]))):
        c = Counter(fn(x, y) for x, y in rows_p)
        print(f"{label}:")
        for k, v in c.most_common():
            print(f"    {k:<42}{pct(v, len(rows_p))}")
        bad = [(x, y) for x, y in rows_p if fn(x, y) in ("conflict", "differs", "year differs", "same year, different month/day",
                                                           "digit in one (address in city?)", "same year, month/day SWAPPED")]
        for x, y in bad[:ex]:
            print(f"      e.g. {x['record_id']} [{x[label if label!='address_line' else 'address_line']}] vs {y['record_id']} [{y[label if label!='address_line' else 'address_line']}]")

    print("\n--- name noise taxonomy on TRUE pairs (sequential rules) ---")
    cls = defaultdict(list)
    for x, y in rows_p:
        cls[classify_name_pair(x["name"], y["name"])].append((x, y))
    for k, v in sorted(cls.items(), key=lambda kv: -len(kv[1])):
        print(f"  {k:<48}{pct(len(v), len(rows_p))}")
    for k, v in sorted(cls.items(), key=lambda kv: -len(kv[1])):
        if k.startswith("identical"):
            continue
        print(f"  [{k}]")
        for x, y in random.Random(2).sample(v, min(ex, len(v))):
            print(f"      {x['name']!r:<48} <-> {y['name']!r}")
    legal_pair = Counter()
    for x, y in rows_p:
        sa = " ".join(split_legal(tokens(x["name"]))[1])
        sb = " ".join(split_legal(tokens(y["name"]))[1])
        legal_pair[(sa, sb)] += 1
    diff = Counter({k: v for k, v in legal_pair.items() if k[0] != k[1]})
    print(f"  suffix pairs (A form -> B form) that differ, top 25: {top(diff, 25)}")

    print("\n--- A rows with 2+ true partners: what do the B rows look like? ---")
    shown = 0
    for a, v in truth.items():
        if len(v) > 1 and a in A and shown < ex + 3:
            print(f"  {a}: {short(A[a])}")
            for b in v:
                if b in B:
                    print(f"      {b}: {short(B[b])}")
            shown += 1
    print("\n--- B rows claimed by 2+ A rows ---")
    for b, c in bc.items():
        if c > 1 and b in B:
            print(f"  {b}: {short(B[b])}")
            for a, v in truth.items():
                if b in v and a in A:
                    print(f"      {a}: {short(A[a])}")
    print("\n--- random TRUE pairs, full records ---")
    for x, y in random.Random(5).sample(rows_p, min(ex, len(rows_p))):
        print(f"  A {short(x)}\n  B {short(y)}\n")

    # ---- blocking recall and naive baseline
    print("--- blocking recall on true pairs (what fraction a cheap key would keep) ---")
    def first_tok(r):
        c = core_key(r["name"])[0].split()
        return c[0] if c else ""
    dfB = Counter()
    for r in B.values():
        for t in set(split_legal(tokens(r["name"]))[0]):
            dfB[t] += 1
    stats = Counter()
    for x, y in rows_p:
        ca = set(split_legal(tokens(x["name"]))[0]); cb = set(split_legal(tokens(y["name"]))[0])
        stats["share >=1 core token"] += bool(ca & cb)
        stats["share >=1 RARE core token (df_B<=50)"] += any(dfB[t] <= 50 for t in ca & cb)
        stats["same first token"] += first_tok(x) == first_tok(y)
        stats["same first-4 chars of core"] += core_key(x["name"])[0][:4] == core_key(y["name"])[0][:4]
        stats["same first-3 chars of first token"] += first_tok(x)[:3] == first_tok(y)[:3]
        stats["same first-3 chars of first token OR any token"] += (first_tok(x)[:3] == first_tok(y)[:3]) or bool({t[:3] for t in ca} & {t[:3] for t in cb})
    for k, v in stats.items():
        print(f"  {k:<48}{pct(v, len(rows_p))}")

    print("\n--- naive baseline: best B by name-only similarity, emit if score>=t (pure diagnostic) ---")
    t0 = time.time()
    by_tok = defaultdict(list)
    by_pre = defaultdict(list)
    Bc = {}
    for bid, r in B.items():
        core, _ = split_legal(tokens(r["name"]))
        core = norm_conn(core)
        Bc[bid] = " ".join(core)
        for t in set(core):
            if dfB[t] <= 50 and len(t) >= 3:
                by_tok[t].append(bid)
        if core:
            by_pre[core[0][:4]].append(bid)
    results = []  # (a, best_b, score, juris_conflict)
    cand_hit = 0
    for a in ids:
        if a not in A:
            continue
        ra = A[a]
        core, _ = split_legal(tokens(ra["name"]))
        core = norm_conn(core)
        cands = set()
        for t in set(core):
            if dfB.get(t, 0) <= 50 and len(t) >= 3:
                cands.update(by_tok.get(t, ()))
        if core:
            cands.update(by_pre.get(core[0][:4], ()))
        sa = " ".join(core)
        best = (0.0, None)
        for b in list(cands)[:300]:
            sm = difflib.SequenceMatcher(None, sa, Bc[b])
            if sm.real_quick_ratio() <= best[0] or sm.quick_ratio() <= best[0]:
                continue
            s = sm.ratio()
            if s > best[0]:
                best = (s, b)
        if truth[a] and any(b in cands for b in truth[a]):
            cand_hit += 1
        results.append((a, best[1], best[0]))
    n_true = len(pairs)
    print(f"  candidate recall of this naive generator: {cand_hit}/{sum(1 for a in ids if truth[a])} matchable A rows; time {time.time() - t0:.0f}s")
    print(f"  {'t':>5} {'emitted':>8} {'TP':>6} {'P':>7} {'R':>7} {'F1':>7} | with jurisdiction-conflict veto: P / R / F1")
    for t in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95):
        out = [(a, b) for a, b, s in results if b and s >= t]
        tp = sum(1 for a, b in out if b in truth[a])
        out2 = [(a, b) for a, b in out if not (A[a]["jurisdiction"] and B[b]["jurisdiction"] and A[a]["jurisdiction"] != B[b]["jurisdiction"])]
        tp2 = sum(1 for a, b in out2 if b in truth[a])
        def f(tp_, n_):
            p = tp_ / n_ if n_ else 0; r = tp_ / n_true
            return p, r, (2 * p * r / (p + r) if p + r else 0)
        p, r, f1 = f(tp, len(out)); p2, r2, f12 = f(tp2, len(out2))
        print(f"  {t:>5} {len(out):>8} {tp:>6} {p:>7.3f} {r:>7.3f} {f1:>7.3f} | {p2:.3f} / {r2:.3f} / {f12:.3f}")
    # separability: score of best candidate for unmatched vs matched
    def dist(vals):
        vals = sorted(vals)
        if not vals:
            return "n/a"
        q = lambda p: vals[int(p * (len(vals) - 1))]
        return f"n={len(vals)} p10={q(.1):.2f} p25={q(.25):.2f} p50={q(.5):.2f} p75={q(.75):.2f} p90={q(.9):.2f} max={vals[-1]:.2f}"
    print("  best-candidate score distribution, A rows WITH true partner : " + dist([s for a, b, s in results if truth[a]]))
    print("  best-candidate score distribution, A rows WITHOUT partner   : " + dist([s for a, b, s in results if not truth[a]]))
    print("  hard negatives (A has no partner, best score >= 0.85):")
    hn = [(a, b, s) for a, b, s in results if not truth[a] and b and s >= 0.85]
    print(f"    count={len(hn)}")
    for a, b, s in hn[:ex]:
        print(f"      {s:.2f}  A: {short(A[a])}\n            B {b}: {short(B[b])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("key")
    ap.add_argument("--examples", type=int, default=8)
    ap.add_argument("--out", default="eda_report.txt")
    args = ap.parse_args()
    sys.stdout = Tee(args.out)
    t0 = time.time()
    ex = args.examples
    ra, ha, ea, ba, boma = load(args.a)
    rb, hb, eb, bb, bomb = load(args.b)
    for r in ra + rb:
        for c in COLS:
            r.setdefault(c, "")
    H("1  shape and missing values")
    sec1("A", ra, ha, ea, ba, boma)
    sec1("B", rb, hb, eb, bb, bomb)
    H("2  jurisdiction and city")
    sec2("A", ra, ex); sec2("B", rb, ex)
    H("3  address_line")
    sec3("A", ra, ex); sec3("B", rb, ex)
    H("4  incorporated")
    sec4("A", ra, ex); sec4("B", rb, ex)
    H("5  registry_ref")
    sec5("A", ra, ex); sec5("B", rb, ex)
    H("6  names")
    name_stats("A", ra, ex); name_stats("B", rb, ex)
    typo_scan(ra, rb, ex)
    H("7  duplicates / overlap / blocking")
    sec7(ra, rb)
    A = {r["record_id"]: r for r in ra}
    B = {r["record_id"]: r for r in rb}
    truth = load_key(args.key)
    sec8(A, B, truth, ex)
    print(f"\n[done in {time.time() - t0:.0f}s; report saved to {args.out}]")


if __name__ == "__main__":
    main()
