# entity-resolver

Match company records across two registers, even when the same company is spelled differently
(`Reliance Industries Ltd.` / `RELIANCE INDUSTRIES LIMITED` / `Reliance Inds`).

- Pure Python standard library: nothing to install, works offline
- One CPU core: about 8 s for 50,000 x 50,000 rows
- Includes an evaluator, a parameter sweep, a data profiler and a synthetic data generator

## Quick start

Requires Python 3.8+.

```bash
# 1. make synthetic registers with ground truth
python3 scripts/make_demo_data.py 50000 demo_data

# 2. match
python3 -m entity_resolver.match demo_data/register_a.csv demo_data/register_b.csv demo_data/matches.csv

# 3. score against the sample key
python3 -m entity_resolver.evaluate demo_data/matches.csv --key demo_data/sample_key.csv
```

Optional: `pip install -e .` adds the commands `er-match`, `er-eval`, `er-eda` and `er-sweep`.

## Input and output

**Input**: two CSVs with the columns
`record_id, name, jurisdiction, city, address_line, incorporated, registry_ref`.
Any field except `record_id` may be blank.

**Output**: `a_record_id,b_record_id`, one matched pair per row, **no header**.
A record can match more than one record on the other side (duplicate rows of one company).

## How it works

```mermaid
flowchart LR
    A[(register_a.csv)] --> N
    B[(register_b.csv)] --> N
    N["1. Normalise names<br/>lowercase, strip legal suffix"] --> V["2. Learn vocabulary<br/>snap typos and abbreviations"]
    V --> C["3. Candidate pairs<br/>hash joins on name, registry ref,<br/>address, date"]
    C --> S["4. Score each pair<br/>sum of log-odds evidence"]
    S --> D{"score >= thr?"}
    D -- yes --> U["5. Add near-duplicate rows"]
    D -- no --> X[discard]
    U --> O[(matches.csv)]
```

| Step | What happens |
|---|---|
| 1. Normalise | Lowercase, drop periods, `&` becomes `and`. Trailing legal forms (LTD, PTE, PVT, KK, AG, INC, CORP, ...) are split off and kept as a *suffix family*. |
| 2. Learn vocabulary | Rare tokens are snapped to frequent ones: abbreviations (`intl`, `engg`), one-edit typos, truncations. Most noisy names then become identical keys. |
| 3. Find candidates | Hash joins only, never all pairs: canonical name, stem + industry word, registry reference, address, full date. |
| 4. Score | Sum of log-odds evidence (Fellegi-Sunter style). Agreement on name, jurisdiction, city, suffix, date, address and registry ref adds points; conflicts are heavily penalised; blank fields are neutral. Pairs scoring at least `thr` are accepted. |
| 5. Duplicates | If `(a, b)` is accepted and `b2` is a near-duplicate of `b` that also fits `a`, `(a, b2)` is accepted too. |

### How a pair is scored

```mermaid
flowchart TB
    P(["Candidate pair (a, b)"]) --> E1["Name agreement<br/>exact / reordered / typo / fuzzy"]
    P --> E2["Registry ref digits equal"]
    P --> E3["Address, full date equal"]
    P --> E4["Jurisdiction, city, suffix"]
    E1 --> T(("Total bits"))
    E2 -->|"big bonus"| T
    E3 -->|"bonus"| T
    E4 -->|"bonus"| T
    P --> K["Conflict on jurisdiction, city,<br/>address or date"]
    K -->|"heavy penalty"| T
    P --> M["Field blank on either side"]
    M -->|"0, neutral"| T
    T --> R{">= thr ?"}
    R -- yes --> Y[match]
    R -- no --> Z[no match]
```

If anything fails, an exact-name fallback still writes a valid output file.

### Tuning

Every weight is a named entry in `DEFAULTS` in `entity_resolver/match.py`. Override from the
command line without editing code:

```bash
python3 -m entity_resolver.match a.csv b.csv out.csv --set thr=15 --set n_exact=19
python3 -m entity_resolver.match a.csv b.csv out.csv --only-key sample_key.csv   # fast: only judged rows
```

`thr` is the main knob: higher means fewer, more certain matches.

## Evaluating honestly

`evaluate.py` scores against a key that lists *sampled* A rows with all their true partners.

```mermaid
flowchart LR
    K[(sample_key.csv<br/>sampled A rows)] --> H{"md5 of A id<br/>mod 5"}
    H -->|"folds 0-2"| DEV["DEV 60%<br/>tune here"]
    H -->|"folds 3-4"| HO["HOLDOUT 40%<br/>look rarely"]
    M[(matches.csv)] --> J["Judge only pairs whose<br/>A id is in the key"]
    DEV --> J
    HO --> J
    J --> F["Precision, Recall, F1<br/>+ 95% bootstrap"]
```

- Only predictions on sampled A rows are judged, so precision and recall are unbiased if the
  sample is uniform.
- A stable hash splits the key into **DEV** (about 60%) for tuning and **HOLDOUT** (about 40%)
  to check you are not overfitting.
- Per-fold F1 and a 95% bootstrap interval show how large sampling noise is. Ignore gains
  smaller than that.
- `--errors N` prints example false positives and false negatives (DEV rows by default).

`sweep.py` grid-searches parameters on DEV only and shows HOLDOUT once with `--final`:

```bash
python3 -m entity_resolver.sweep a.csv b.csv sample_key.csv --grid thr=14,16,18
```

`eda.py` profiles a pair of registers (missing values, date formats, legal-suffix variants,
typo rates, blocking cost) and is how the matcher's rules were chosen.

## Results

| Data | Precision | Recall | F1 |
|---|---|---|---|
| Bundled synthetic demo, 50k x 50k | 0.989 | 0.962 | 0.975 (95% CI 0.970 to 0.980) |
| Private real-world benchmark | about 0.99 | about 0.94 | about 0.967 |

The synthetic demo is easier than real data, so the two rows are not comparable.
The private benchmark data cannot be published.

## Known limits

- About 5-6% of true pairs on the private benchmark are missed: companies whose names are
  completely different between registers. Accepting them would cost more precision than it gains.
- Records with an empty name can only match through address, date or registry reference.
- Vocabulary thresholds (`gen_df`, `vocab_df`) assume registers of tens of thousands of rows;
  lower them for much smaller inputs.
- Weights were tuned on one benchmark. Treat the defaults as a good starting point.

## Tests

```bash
python3 -m unittest discover -s tests          # fast unit tests
RUN_SLOW=1 python3 -m unittest discover -s tests   # adds a 20k-row end-to-end test
```

## Layout

```
entity_resolver/   match.py  evaluate.py  sweep.py  eda.py
scripts/           make_demo_data.py
tests/             test_units.py
```

## License

MIT
