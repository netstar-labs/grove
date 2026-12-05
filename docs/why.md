# Why this prediction: assess, explain, sweep, flips, tune, conformal sets

For a dispute reviewer or a researcher who has one verdict in front of them and
needs to know whether to trust it, why the model gave it, and what would have
changed it; and for whoever sets the decision threshold. The ideas come from
formula-graph analysis (three-valued outcomes, cited branches, exact regimes,
minimal flips), applied to a tree ensemble.

| Question | Library | CLI | Exact? |
|---|---|---|---|
| Can the model speak to this input at all? | `Assess`, `PredictChecked` | `why` (status line), `predict -assess` | yes, by construction |
| Which features moved this score? | `Explain` | `why` | additive (to float rounding); an attribution, not a Shapley value |
| How does the output change along one feature? | `Sweep` | `sweep` | yes |
| What is the smallest change that flips the class? | `Flips` | `why` | yes, one feature at a time |
| What cut should we use, and how good is it? | `TuneCut`, `ConfusionAt`, `Calibration` | `tune` | yes, on the rows given |
| Which classes is this row plausibly, at a promised error rate? | `Calibrate`, `PredictSet`, `PredictInterval`, `Coverage` | `calibrate`, `coverage`, `predict -set`, `why` | a guarantee, for rows like the calibration rows |
| Are these evaluation rows the training rows? | `Overlap` | `eval`, `tune` (warning line) | exact for every row it samples |
| Which model is this, and what was it trained on? | `Sum`, `Provenance`, `Ranges` | `info` | yes |

Over the network, `grove serve` answers the same questions at `POST /why`
(assess, explain and flips per row, and the conformal set), `POST /sweep`,
`POST /tune`, `POST /calibrate`, `POST /coverage`, `POST /predict` with
`assess` or `set`, and `GET /model` (hash, ranges, provenance, calibration);
`grove mcp` has them as the tools `grove_why`, `grove_sweep`, `grove_tune`,
`grove_calibrate`, `grove_coverage`, `grove_predict` with `assess` or `set`
and `grove_model_info`. Each reply carries the
library's answer (`/why` lists only the features that have a flip, and takes at
most 10000 / features rows a request); see
[howto.md](howto.md#8-connectors--http--unix--mcp).

## Assess: determined, unresolved, outsideScope

A tree ensemble always returns a number, even for an input it has no evidence
about. `Assess` says when that number should not be acted on.

It walks the path the input takes through every tree, and looks only at the
features those paths read:

- **outsideScope**: a feature on the path is below the training minimum or above
  the training maximum. Past the data, a tree extends its edge leaf flat, so the
  model is repeating its nearest evidence, not judging the input.
- **unresolved**: a feature on the path is missing, and no training row with that
  feature missing reached that node. The direction a missing value takes there is
  a default, not something learned. A missing value at a node that did see
  missing training rows is fine.
- **determined**: neither.

When both apply, outsideScope wins, and every issue is listed. A bad value in a
feature that the input's paths never read is not an issue, because it cannot
affect this prediction.

`PredictChecked` returns the prediction and the assessment together.

## Explain: what moved the score

`Explain(x, class)` splits a raw score into a bias and one contribution per
feature, and they add up: `Raw == Bias + sum(Delta)`, to float rounding (a
difference of order 1e-15).

- The raw score is the log-odds of class 1 for Binary (pass class 0, whatever
  the decided class), the class's softmax input for Multiclass, and the
  predicted value for Regression (class 0; a Regression sweep's regimes also
  report class 0, which means nothing there).
- The bias is the base score plus each tree's average over its training rows:
  the score of a typical input.
- At each split on the input's path, the feature split on is credited with how
  much the expected score changes on taking that branch. The expected value of a
  subtree is its leaves' average, weighted by how many training rows (strictly,
  how much hessian) reached each.

This is the path attribution of Saabas. It is deterministic, additive and cheap. It is
not a Shapley value: a feature split near the root can be credited with effects
it shares with features split below it, so read the ranking as "what the paths
turned on", not as a fair division.

## Sweep: the output along one feature

`Sweep(x, f, margin)` holds every other feature at its value in `x` and lists every
regime of feature `f`: intervals `(Lo, Hi]` over which the output is constant,
plus a missing regime if any tree splits on `f`.

It is exact, not sampled. A tree compares a feature only with its split
thresholds, so between two adjacent thresholds every tree routes the input the
same way. Each regime is scored once at a point inside it, and neighbours with
identical scores are merged. The CLI marks the input's own regime and every
place the class changes.

## Flips: the smallest change that changes the class

`Flips(x, margin)` reads each feature's sweep and reports, in each direction, the
nearest regime whose class differs from the input's, as a `Move` holding that
regime's interval `(Lo, Hi]`:

- moving down (`Down`), `Hi` is the nearest value that flips;
- moving up (`Up`), the nearest values that flip are just above `Lo`; `Lo`
  itself does not, because the trees route `v <= threshold` to the left.

Only that interval is promised: values past its far end may flip back. The
feature's sweep shows the whole picture.

It also reports whether making the feature missing changes the class
(`Missing`). When the input's value is the missing one, there is no "nearer",
so `Fills` lists instead every stretch of values that, filled in, changes the
class. Features are ranked by distance as a share of the training range; a
feature with no down or up move (its value is missing, or only making it
missing flips) has no distance and sorts last. Without ranges (an older model)
or for a feature constant in training, the distance is in the feature's own
units, and the ranking across features is not comparable.

It changes one feature at a time. The smallest change across several features at
once is not searched; it is a much harder problem for an ensemble.

## Tune: the cut, its counts and calibration

`TuneCut(raw, y, metric)` finds the Binary cut that maximizes a metric on
labelled rows. The counts change only between adjacent distinct scores, so it
tries every such interval and is exact. It reports the whole interval of
equally good cuts, the counts there, and how many other intervals tie; among
ties it takes the highest cut, which predicts the fewest positives.

Metrics: `f1`, `youden` (recall minus false-positive rate), `accuracy`, `cost`
(minimize `FPCost*FP + FNCost*FN`) and `precision` (maximize recall with
precision at or above a floor, the usual choice for publishing). Costs so large
that the total overflows are refused.

`Calibration(prob, y, bins)` compares the mean predicted probability with the
observed rate in each probability band, and returns the Brier score. A boosted
model's probabilities are not calibrated by default; check them before reading
a cut of 0.9 as "90% likely".

The library's tools take the decision threshold as a raw-score margin: class 1
when the raw score is at least `margin`. `Margin(cut)` turns a probability cut
into one (`log(cut/(1-cut))`; 0 is the 0.5 default). `TuneCut` returns both the
exact `Margin` and its probability `Cut`; pass the margin to `Sweep` and `Flips`,
or `-margin` to the CLI. The probability is rounded, and on a very narrow
interval or a saturated score it no longer reproduces the counts; `tune` says
so when that happens.

## Conformal sets: which classes are plausible, at a promised rate

A probability of 0.7 does not say how often the model is wrong about rows like
this one; a boosted model's probabilities are not calibrated. Split conformal
prediction gives a promise that does not depend on the model being good or
calibrated. Calibrate once on labelled rows the model was not trained on; then
each prediction becomes a **set** of classes that holds the true class with
probability at least `1 - alpha`. A poor model gets bigger sets, not a broken
promise.

How it works, for a classifier: a calibration row's score is `1 - P(its true
class)`. The threshold `Q` is the `ceil((n+1)(1-alpha))`-th smallest of the `n`
calibration scores. A class is in a row's set when `1 - P(class) <= Q`, that is
when `P(class) >= 1 - Q`. For Regression the score is `|y - prediction|` and the
set is the interval `prediction ± Q`.

```sh
grove calibrate -model model.json -in calib.csv -target type -alpha 0.1   # stores the calibration in the model
grove coverage  -model model.json -in test.csv  -target type              # checks the promise on other rows
grove predict   -model model.json -in rows.csv -set                       # a set column: {legit}, {legit|phish}, {}
```

### Per class, not on average

`Mode` is `class` (the default everywhere) or `marginal`. Marginal uses one
threshold over all calibration rows, and its promise holds only on average over
all rows. On imbalanced data the average is the common class: the rare class can
be left out of its own set almost every time. Class mode (Mondrian conformal)
computes one threshold per class from that class's calibration rows, so the
promise holds for each class.

Measured on synthetic phishing-like data (about 6.5% phish; 20000 training rows, one
calibration draw of 4000 rows with 270 phish, 8000 test rows with 510 phish), at
`alpha` 0.1:

| Mode | All rows covered | Legit covered | Phish covered |
|---|---|---|---|
| marginal | 89.8% | 95.9% | **0.39%** (2 of 510) |
| class | 89.7% | 89.6% | 90.2% |

Marginal keeps its promise and is useless for phish. A library test asserts the
same pattern over 200 fresh draws of the same kind of data.

### Reading a set

- **One class**: the only class plausible at this level.
- **Two or more**: the model cannot tell them apart at this level.
- **Empty**: no class is plausible. The row is unlike the calibration rows, or
  `alpha` is large.

Coverage promises that the true class is in the set. It does **not** promise
that a one-class set is right. At `alpha` 0.1, a tenth of the legit rows fall
out of their own set by design; when phish is in their set, they become
`{phish}` singletons, and on data with 6.5% phish they outnumber the real phish there.

For a binary model in class mode, "phish is in the set" is exactly a cut on
P(phish) at `1 - Q_phish`, and the promise says that cut catches at least
`1 - alpha` of phish. So the reliable use is triage: clear the `{legit}`-alone
rows automatically and review everything else. The same data, class mode:

| `alpha` | Phish caught (in the set) | Rows cleared (`{legit}` alone) | Phish among the cleared | `{phish}`-alone rows that are phish |
|---|---|---|---|---|
| 0.1 | 90.2% | 48% (3857) | 50 | 25% |
| 0.05 | 93.5% | 38% (3028) | 33 | 31% |
| 0.01 | 99.2% | 17% (1370) | 4 | 52% |

A smaller `alpha` catches more phish and clears fewer rows; choose it from the
phish miss rate you can accept. `grove coverage` prints these counts for your
own rows. The numbers above come from one synthetic draw; yours will differ.

### Limits

- **Exchangeability.** The promise holds for rows drawn like the calibration
  rows. Under drift (new campaigns, a new feed), it no longer holds. Recalibrate
  on recent rows and rerun `coverage`.
- **On average over rows, not per row.** A hard subgroup can be missed more often
  than `alpha` while the class as a whole is not.
- **On average over calibration draws.** One calibration can come in slightly
  under: 89.6% at a promised 90% above. `coverage` marks a class as short only
  when the shortfall exceeds two standard errors, counting both the test rows
  and that class's calibration rows.
- **Enough calibration rows.** A threshold needs at least
  `ConformalMinRows(alpha)` rows (per class in class mode): about `1/alpha - 1`,
  so 9 at 0.1 and 99 at 0.01. With fewer, the class is always in the set (a
  Regression interval is unbounded), which keeps the promise and says nothing.
  `calibrate` says when this happens.
- **Keep the three sets apart.** Calibration rows must not be training rows
  (`calibrate` runs the overlap check), and test rows must not be calibration
  rows: `coverage` warns when they are exactly the calibration rows. A partial
  overlap with the calibration rows is not detected, because only their
  fingerprint is stored.

The calibration is saved in the model (`conformal`) and covered by its hash, so
calibrating changes the hash. The scores do not change, so a cut tuned before
calibration still holds; re-pin the hash. Any model can be calibrated, including
one saved by an older grove.

## Overlap: is this evaluation in-sample?

A cut tuned, or a score measured, on training rows looks better than it is.
`Fit` stores an order-independent fingerprint of the training rows and the 256
smallest row hashes. `Overlap(X, y)` then reports:

- **SameData**: the rows are exactly the training rows, in any order;
- **Found / Sampled**: the share of rows that are training rows. A row whose hash
  is in the stored range is checked exactly; rows are picked by hash, so the
  estimate is unbiased. When the training set had fewer than 256 distinct rows,
  every row is checked.

A row counts as a training row only if its features and its label both match.
Rows that a fit held out for early stopping count as training rows, because
they chose the number of trees. `eval` and `tune` print the result as their
first line; `eval` says the check is unavailable when the model stores no class
names or a label is not one of them.

## Info, hash and ranges

`Save` writes a SHA-256 of the model's content, and `Load` refuses a file whose
content no longer matches the hash it stores. A file with no `hash` field loads
unchecked, as models from older versions must; so the hash catches corruption
and accidental edits, not a deliberate one that also removes it. Fields Load
does not know are ignored and not covered. `Sum` computes the same hash without saving. Pin
that hash next to any decision threshold or policy tuned against the model:
retraining moves the score distribution, and a cut tuned for one model is stale
for the next.

`grove info` prints the hash, the training provenance (rows, data fingerprint,
parameters, seed) and each feature's training range, missing count and total
gain.

## Older models

Models saved before these tools existed load and predict as before. The tools
that need new fields say so: `ErrNoCover` (Explain), `ErrNoSchema` (Assess),
`ErrNoProvenance` (Overlap). `Sweep`, `Flips`, `TuneCut` and `Calibration` work
on any model; `Flips` ranks by raw distance and cannot mark out-of-range flips
without ranges. Retrain to get everything.

## How these are tested

- `Sweep`: every regime is probed at points other than the one it was scored
  at (its upper end, just above its lower end, a random interior point, far
  out on open ends), through the production scoring path; about 12,000 probes
  per run, on Binary, Multiclass and Regression models.
- `Flips`: compared with a brute-force search that scores every split threshold
  directly with `Predict`, at three cuts, including inputs with a feature
  missing (checking `Fills` and the class each one reaches).
- `Explain`: additivity on every objective and class, and a one-tree model worked
  out by hand.
- `Assess`: a hand-built model covering each rule, the boundaries (exactly the
  training minimum and maximum) and the precedence.
- `TuneCut`: compared with scoring every candidate cut, on 200 random labelled
  sets with many ties, for each metric.
- `Overlap`, hashing, metadata: training data, reordered, fresh, half and half,
  flipped labels, a tampered file, a file without a hash, infinite training
  values.
- `MissLearned`: every training row routed down every tree of deep, noisy fits,
  compared node by node with the stored flag.
- Conformal: thresholds and sets worked out by hand on a four-leaf model
  (including too few rows and class mode); the rank compared with integer
  arithmetic for every n up to 5000 at every alpha in steps of 0.001; the guarantee itself over 200
  fresh calibration and test draws (mean coverage at least `1 - alpha`, by class
  for the rare class, and marginal shown to miss it); Regression intervals over
  150 draws, against both bounds; every `Coverage` count recounted from the
  sets; save, load and a tampered calibration. The connectors and the CLI are
  compared with the library field by field (sets, labels, intervals, coverage,
  the saved calibration), and the MCP tool schemas against their request types.
  74 bugs planted in the conformal code and its fixes (17 library, 26
  connector, 20 CLI, 11 in the fixes below) are all caught; the one that turns
  on how a float converts to int is caught only when the tests run as amd64,
  which `build/test` does wherever the host can. Five were missed by the first
  tests, which were then strengthened; two more removed checks that turned out
  to be redundant, so those checks were deleted. An agent reviewer, checked by
  agent skeptics, then found what the planted bugs had not: a hand-edited
  one-class "multiclass" file that made `PredictSet` panic, calibration values
  `Load` did not range-check, labels such as 1e300 that panicked on amd64 (and
  NaN labels `Fit` accepted for Multiclass), a refused `/calibrate` or `/train`
  that had already swapped the model, `predict -set` failing on a Regression
  model, a rank test that never exercised the float nudge, and an untested
  closed interval. Each now has a test that fails without its fix.
- Each test was checked by planting bugs in the code under test, one at a time
  (27 of them, from an off-by-one regime probe to a reversed margin sign); every
  one is caught. An independent agent reviewer found five defects the first
  round of tests missed (a false learned-missing flag from float residue, no
  flips for a missing value, models with infinite values failing to save, a
  tuned cut that did not survive rounding, calibration bands); each now has a
  test that fails without its fix.
- The connectors (`pkg/serve`, `pkg/mcp`): every field of every `/why`,
  `/sweep` and `/tune` reply, read back from JSON as a client sees it, is
  compared with the library run on the same model, on Binary, Multiclass and
  Regression models and an older model without the new fields. The fixtures
  assert that each part of the reply (issues, contributions, down and up moves,
  missing flips, fills) actually occurs. A first version of these tests compared
  much less than it claimed; an agent reviewer found at least 25 planted bugs
  it missed, and agent skeptics confirmed them. Those (34 re-planted) and 15
  more aimed at the fixes that followed are now all caught. The fuzz targets fail on any panic (MCP) and
  on any 500 (HTTP).
