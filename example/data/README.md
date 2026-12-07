# Example datasets

Six synthetic datasets for trying grove end to end. Their labels follow rules
written down in [`gen/`](gen), so you can check what grove reports
against the truth: whether it found the thresholds, where it is unsure, and where
it is wrong.

Each walkthrough quotes real output, and a test checks the quotes. Floating-point
rounding differs a little between machines (arm64 probably fuses some
multiply-adds, and Go's `math.Exp` on amd64 takes a fused path on CPUs with FMA),
so elsewhere a model hash and the last digit of a few numbers can differ. Each
walkthrough says where it saw a difference.

| Dataset | Task | Files | What it shows | Walkthrough |
|---|---|---|---|---|
| [`phishing/`](phishing) | Binary: legit or phish, from URL and DNS signals | `train.csv` 3000, `calib.csv` 1500, `test.csv` 1500, `review.csv` 8 rows | The whole CLI process: train, eval, tune, calibrate, coverage, predict, why, sweep, counterfactual. A text column to drop, an out-of-range row, a missing value, a verdict no single change explains | [phishing/README.md](phishing/README.md) |
| [`sensors/`](sensors) | Multiclass: normal, overheat or bearing_wear, from machine sensors | `train.csv` 3000, `calib.csv` 1500, `test.csv` 1500, `review.csv` 6 rows | Labels that are genuinely uncertain near the boundaries, two-class conformal sets, a sensor dropout | [sensors/README.md](sensors/README.md) |
| [`trading/`](trading) | Multiclass buy, hold or sell, and binary buy, from price indicators | `train.csv` 6160 (2021–2023), `calib.csv` 2016 (2024), `recent.csv` 952 and `test.csv` 976 (2025), and a shuffled split for comparison | Rows in time order: why a random split flatters, a drifting column to drop, accuracy that cannot see a faint edge, a cut chosen from a payoff, and a market that changes under the model | [trading/README.md](trading/README.md) |
| [`fraud/`](fraud) | Binary: fraud or not, from card purchases, about 3% fraud | `train.csv` 10446, `calib.csv` 5111, `test.csv` 5187 (split by card), `review.csv` 4 rows | A rare class where accuracy misleads, a column known only after the fact, rows that come in groups, choosing rounds (`-earlystop`, `-valfrac`, `-valgroup`, `-lr`, `-subsample`), `-mode marginal` against `-mode class`, sizing a review queue, and weighing a sample to stand for every purchase (`-rowweight`) | [fraud/README.md](fraud/README.md) |
| [`loan/`](loan) | Binary: loan repaid or not, from an application | `train.csv` 3000, `calib.csv` 1500, `test.csv` 1500, `review.csv` 4 applicants | Counterfactual advice for declined applicants: what they can change (`-fixed`, `-up`, `-down`, `-min`, `-max`), how hard it is (`-weight`), one change or two (`-features`), the cut in use (`-margin`), a missing value (`-any-status`), a work budget (`-max-eval`), a cut from costs, a symptom that is not a cause, and a model constrained to the rule's directions (`-increasing`, `-decreasing`) | [loan/README.md](loan/README.md) |
| [`latency/`](latency) | Regression: request latency in ms | `train.json` 3000, `calib.json` 1000, `test.json` 1000, `rows.json` 4 rows | The HTTP server and its JSON format, `null` for missing values in training, a category coded as integers, and why to transform a target whose noise grows with its size | [latency/README.md](latency/README.md) |

Build the CLI once, from the repository root, and run the walkthroughs from each
dataset's directory:

```sh
GOWORK=off go install ./app/grove    # installs grove into $(go env GOPATH)/bin; put that on your PATH
cd example/data/phishing
```

## The process

Each walkthrough follows the same steps; skip the ones you do not need.

1. **Split the labelled data three ways**, with no row in two splits: train
   (fit the model), calibrate (choose the cut and calibrate conformal sets) and
   test (check the result). grove warns when evaluation or calibration rows are
   training rows, but it cannot split for you. When rows arrive in time order,
   split by date (see `trading/`); when they come in groups, such as a card's
   purchases, split by group (see `fraud/`).
2. **Train** (`grove train`), and read the top features: do they make sense?
3. **Evaluate on the test rows** (`grove eval`). Evaluating on training rows
   prints a warning, and the numbers are optimistic.
4. **Choose the decision cut** on the calibration rows (`grove tune`), from the
   metric you care about: f1, a cost, or the most recall above a precision floor.
5. **Calibrate conformal sets** on the calibration rows (`grove calibrate`), and
   **check them** on the test rows (`grove coverage`). Choose `alpha` from the miss
   rate you can accept and the review load you can afford.
6. **Score** new rows (`grove predict -assess -set`): the prediction, whether
   the model has evidence for the row, and its set.
7. **Explain** single rows (`grove why`, `grove sweep`, `grove counterfactual`)
   when someone asks why, or disputes a verdict.
8. **Record the model hash** (`grove info`) with every decision, and recalibrate
   when the data changes.

[docs/usecases.md](../../docs/usecases.md) describes the patterns these steps
support; [docs/why.md](../../docs/why.md) explains each tool's output.

## Formatting your data

### CSV, for the CLI

The header and first row of `phishing/train.csv`:

```csv
source,url,domain_age_days,cert_age_days,ip_count,url_length,num_subdomains,has_https,path_entropy,label
train-00001,https://update.media994.example/itln6n81eywbwwqo49-ky700,190,68,1,56,1,1,4.214,legit
```

- **A header row, then one row per record**, every row with the same number of
  fields. Standard CSV quoting applies.
- **One label column**, named with `-target`. Any text works as a label.
- **Every other column is a feature and must be a number**, unless you drop it
  with `-ignore` (default `source,rule_score`). Here `url` is the raw record and
  must be dropped; `url_length`, `num_subdomains` and `has_https` are numbers
  computed from it. Encode the rest the same way:
  - yes/no as `0`/`1`;
  - a date as an age or a duration (`domain_age_days`), not a calendar date;
  - a category as an integer code (`region` 0–3 in `latency/`). Trees split on
    the code's order, which works for a few categories; for many unordered
    categories, use one 0/1 column each.
- **A `source` column** (any id) is optional. `predict` prints it, and `why`,
  `sweep` and `counterfactual` select rows by it with `-source`.
- **Class order is alphabetical.** For a binary model the second label is the
  positive class: `P(phish)` with labels `legit`/`phish`. With `bad`/`benign`,
  `P` and every cut would be about `benign`. Name labels so the class you want to
  catch sorts second, or use `0`/`1`.
- **Missing values**: an empty cell. Only `why`, `sweep` and `counterfactual`
  accept one. `train`, `predict`, `eval`, `tune`, `calibrate` and `coverage`
  refuse it, so to train on data with missing values use the HTTP server, MCP or
  the library, where a missing value is `null` (see `latency/`). A model that
  never saw a feature missing reports a row missing it as `unresolved`.
- **Column order does not matter after training**: `predict` and the rest match
  columns to the model's features by name, and ignore extra columns.
- **The CLI trains classifiers only.** A numeric label column is read as text,
  one class per distinct value: train Regression over HTTP, MCP or the library.

What the CLI says when a rule is broken, run on `phishing/train.csv` with the
mistake made on line 5 (line 2 for the first). A line number is the line of
the file, so it counts blank lines and every line of a quoted cell that spans
several lines:

| Mistake | Message |
|---|---|
| A text column not dropped | `grove: line 2: column "url": "https://update.media994.example/itln6n81eywbwwqo49-ky700" is not numeric` |
| An empty cell in `train`, `predict`, `eval`, `tune`, `calibrate` or `coverage` | `grove: line 5: column "ip_count": "" is not numeric` |
| `NaN` or `Inf` in a cell | `grove: line 5: column "ip_count": "NaN" is not finite` |
| A row with an extra field (an unquoted comma) | `grove: record on line 5: wrong number of fields` |
| A misspelled target, or a header with a stray space (`label `) | `grove: target column "label" not in header` |
| Only one class in the label column | `grove: target "label" has 1 classes, need >= 2` |
| A feature column missing at prediction time | `grove: model feature "ip_count" missing from input header` |
| A numeric label (Regression): `-target url_length` | no error, and a useless model: `trained multiclass model: 3000 rows, 6 features, 128 classes [100 101 102 103 ...` (the list of 128 is cut here) |

`why`, `sweep` and `counterfactual` read an empty cell as missing, and report
any other bad cell by the row number their `-row` flag uses:
`row 4: column "ip_count": "NaN" is not finite`.

`predict` writes rows as it reads them, so on an empty cell it prints the rows
before it and then stops with the error.

### JSON, for HTTP and MCP

Rows 1 and 58 of the 3000 in `latency/train.json`, a `/train` request body
(spaced out here; the file writes each row on one line and the `params` keys
in alphabetical order):

```json
{
  "params": {"Objective": "regression", "Rounds": 200, "MaxDepth": 5, "LearningRate": 0.1},
  "feature_names": ["payload_kb", "concurrency", "cache_hit", "region", "hour"],
  "features": [
    [10.2, 108, 0, 2, 7],
    [null, 57, 0, 1, 0]
  ],
  "labels": [196.6, 110.3]
}
```

- `features` is one array per row, in the order of `feature_names`. `null` is a
  missing value, in training rows and in rows to score; JSON has no NaN.
- `labels` are numbers: `0`/`1` for Binary, the class index for Multiclass (with
  `classes` naming them, index order), the value for Regression. A label is
  never `null`.
- `/calibrate` and `/coverage` take `features` and `labels`; `/predict` and
  `/why` take `features`. See [docs/userguide.md](../../docs/userguide.md) for
  every endpoint.

## The rules behind the data

| Dataset | Truth | Noise |
|---|---|---|
| phishing | phish when (`domain_age_days` < 60 and `ip_count` ≥ 6) or (`num_subdomains` ≥ 3 and `url_length` ≥ 90) | 2% of labels flipped at random |
| sensors | the class is drawn from the softmax of (0, (`temperature_c` − 85)/3, (`vibration_rms` − 4.5)/0.5) for (normal, overheat, bearing_wear): near a boundary either label is plausible | the draw itself |
| trading | ten-day return above 3% is `buy`, below −3% `sell`, else `hold`; prices drift up 1.2% the day after `rsi_14` < 35 and `support_gap_pct` < 3, and down 1.2% the day after `rsi_14` > 65 and `resistance_gap_pct` < 3 | a shared market move and each instrument's own, about 1% a day, half again as large in 2025 |
| fraud | a compromised card's burst of two to six purchases is fraud; bursts lean to larger or tiny amounts, far away, any hour, new and riskier merchants, and a burst's purchases resemble each other | honest purchases overlap fraud in every column; travellers buy far from home; `chargeback_filed` is set for 92% of fraud and 0.4% of honest purchases |
| loan | repaid with probability 1/(1 + e^−z), z = 1.6 − 9 × (payment burden − 0.25) − 0.5 × `late_2y` + 0.3 × ln(1 + `savings_k`) + 0.04 × min(`employment_years`, 10) − 0.9 × hidden strain; burden is `debt_ratio` plus the loan's monthly payment over monthly income | the draw itself; the hidden strain also raises `debt_ratio`, `late_2y` and `utilization`, which is not in z |
| latency | 20 + 0.8 × `payload_kb` × (1 − 0.8 × `cache_hit`) + 0.03 × max(0, `concurrency` − 50)² + region cost (0, 80, 35, 140 ms) + 15 ms from 09:00 to 18:00 | × a log-normal factor (σ 0.15), so larger latencies are noisier; 5% of `payload_kb` values missing |

`has_https`, `path_entropy`, `cert_age_days`, `ambient_c`, `current_amps`,
`rpm`, `hours_since_service`, the trading indicators other than `rsi_14` and
the two gaps, and the loan's `credit_years` and `utilization`, are not in the
rules directly; some are correlated with features that are.

To regenerate the files after changing a rule (the output is deterministic, and
a test checks the committed files match it):

```sh
GOWORK=off go run ./example/data/gen
```
