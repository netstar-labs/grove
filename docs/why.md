# Why this prediction: assess, explain (Saabas or SHAP), sweep, flips, counterfactuals, tune, conformal sets

For a dispute reviewer or a researcher who has one verdict in front of them and
needs to know whether to trust it, why the model gave it, and what would have
changed it; and for whoever sets the decision threshold. The ideas come from
formula-graph analysis (three-valued outcomes, cited branches, exact regimes,
minimal flips), applied to a tree ensemble.

The outputs quoted here come from an earlier synthetic phishing set that is not
shipped, so their numbers will not reproduce; the format will. The walkthroughs
in [example/data](../example/data/README.md) run every tool on shipped data, and
tests check that their quoted output still matches.

| Question | Library | CLI | Exact? |
|---|---|---|---|
| Can the model speak to this input at all? | `Assess`, `PredictChecked` | `why` (status line), `predict -assess` | yes, by construction |
| Which features moved this score? | `SHAP`, `Explain` | `why` (`-method saabas` for `Explain`) | additive (to float rounding); `SHAP` gives exact Shapley values, `Explain` a faster path attribution |
| How does the output change along one feature? | `Sweep` | `sweep` | yes |
| How does the average output over a set of rows change along one feature? | `PartialDependence` | `viz` (model page, with `-in`) | yes for those rows, to float rounding (about 1e-13) |
| What is the smallest change that flips the class? | `Flips` | `why` | yes, one feature at a time |
| What is the cheapest change, to one or two features, that flips the class? | `Counterfactuals` | `counterfactual` | yes, inside the training range and the rules given |
| What cut should we use, and how good is it? | `TuneCut`, `ConfusionAt`, `Calibration` | `tune` | yes, on the rows given |
| Which classes is this row plausibly, at a promised error rate? | `Calibrate`, `PredictSet`, `PredictInterval`, `Coverage` | `calibrate`, `coverage`, `predict -set`, `why` | a guarantee, for rows like the calibration rows |
| Are these evaluation rows the training rows? | `Overlap` | `eval`, `tune` (warning line) | exact for every row it samples |
| Which model is this, and what was it trained on? | `Sum`, `Provenance`, `Ranges` | `info` | yes |
| How do I show one row's why, sweeps, the model's cuts and its path through a tree to a person? ([guide](viz/README.md)) | `viz.Waterfall`, `viz.Sweep`, `viz.SplitMap`, `viz.TreePath` (`pkg/viz`) | `viz` | draws `SHAP`, `Sweep`, `Importance` and `TreePath` as they are, so as exact as they are |
| How do I show what the model uses, and what it did to a set of rows? ([guide](viz/README.md#the-model-page)) | `viz.Importance`, `viz.ShapImportance`, `viz.Dependence`, `viz.ModelCard`, `viz.Ranges` (`pkg/viz`) | `viz` (no row) | `Importance()` as shares (split gain: what the model used; favours features with many split points) and the mean \|`SHAP`\| over the rows given (what it did to those rows, in score units); neither is about any one row or says what a change would do |

Over the network, `grove serve` answers the same questions at `POST /why`
(assess, explain and flips per row, and the conformal set), `POST /sweep`,
`POST /counterfactual`, `POST /tune`, `POST /calibrate`, `POST /coverage`, `POST /predict` with
`assess` or `set`, and `GET /model` (hash, ranges, provenance, calibration);
`grove mcp` has them as the tools `grove_why`, `grove_sweep`,
`grove_counterfactual`, `grove_tune`,
`grove_calibrate`, `grove_coverage`, `grove_predict` with `assess` or `set`
and `grove_model_info`. Each reply carries the
library's answer (`/why` lists only the features that have a flip, and takes at
most 10000 / features rows and 10000000 rows × nodes × depth a request); see
[howto.md](howto.md#9-connectors--http--unix--mcp). `/why` and `grove_why` take
`method`: `shap` (the default) or `saabas`.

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
difference of order 1e-15). It is what `why -method saabas` and `method:
"saabas"` give; the default is `SHAP`, below, which splits the same score
fairly.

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

### SHAP: a fair division

`SHAP(x, class)` returns the same kind of explanation, with the same bias and
the same total, but each contribution is the feature's Shapley value. Take a
feature as "unknown" when, at each split on it, the expected score averages
the two branches by training cover; as "known" when it follows the input. A
feature's Shapley value is its average effect on the expected score when it
becomes known, over every order in which the features could become known.
That is the path-dependent TreeSHAP of Lundberg, Erion and Lee (2018). Unlike
Saabas, a feature's credit does not depend on how deep the trees split on it,
and two features that matter equally get equal credit. A missing value counts
as known and follows the split's default direction, as in `Predict`.

The same phishing row as in the counterfactual example, both ways (`grove why`, Shapley
values by default, and `grove why -method saabas`):

| feature | value | Saabas | SHAP |
|---|---|---|---|
| ips | 39 | +1.0046 | +0.8849 |
| age | 490.21 | -0.4964 | -0.5505 |
| entropy | 4.8994 | +0.4274 | +0.4958 |
| cert | 48.02 | -0.1877 | -0.0825 |

Both start from a bias of -2.6730 and add up to -1.9252. Saabas gives `ips`
more credit than its Shapley value, and `cert` more than twice its Shapley
value. The ranking is the same here; on other rows it need not be.

SHAP costs about the square of the depth times the leaves, per tree. On a
50-feature model of 300 trees of depth 6 whose labels depend on 20 features,
it takes 3.4 ms a row against 0.12 ms for `Explain`, about 28 times; with a
two-feature signal the trees are smaller, 1.6 ms against 0.09 ms, about 17
times. In `why` and `/why` the flips cost more (about 6 ms a row), so
SHAP is the default there; use `Explain` (`-method saabas`) where every
fraction of a millisecond counts, or to see which paths the input took. Its "unknown"
follows the training cover, not independent feature values (the
interventional variant), so a feature correlated with another can share its
credit.

`SHAP` and `Explain` return `ErrNonFinite`, not an explanation, when `Raw`,
`Bias` or a `Delta` is NaN or infinite, as it can be for a model whose covers
or leaf values are near the largest float. `why` prints "not available" for
that row and `/why` adds a note; neither fails.

## Sweep: the output along one feature

`Sweep(x, f, margin)` holds every other feature at its value in `x` and lists every
regime of feature `f`: intervals `(Lo, Hi]` over which the output is constant,
plus a missing regime if any tree splits on `f`.

It is exact, not sampled. A tree compares a feature only with its split
thresholds, so between two adjacent thresholds every tree routes the input the
same way. Each regime is scored once at a point inside it, and neighbours with
identical scores are merged. The CLI marks the input's own regime and every
place the class changes.

## PartialDependence: the average output along one feature

`PartialDependence(X, f)` is a `Sweep` averaged over many rows: for every regime of
feature `f` it gives the mean output of the model over the rows `X` with `f` set,
on every row, to a value in the regime. The output layout is `Predict`'s.

It is exact for the rows given, for the same reason `Sweep` is, and it is cheap: each
row is walked once through each tree carrying the range of regimes that reach the
node, so the cost is rows times trees however many regimes there are. The sums are
taken in a different order from `Predict`'s, so a mean agrees with a loop over
`Predict` to about 1e-13, and regimes whose means differ by at most 1e-12 times
(1 + the mean's size) are merged: at an output scale near 1e9, steps under about
1e-3 are merged.

What it is not: a claim about the world or about cause. Setting `f` pairs each
value with every row's other features, including combinations the data never has
when features are correlated, and where no row has values of `f` near a regime
the mean is an extrapolation. A flat average does not mean no row moved; effects
of opposite sign cancel in a mean, and one row's `Sweep` shows them.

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

It changes one feature at a time. For two features at once, see
[Counterfactuals](#counterfactuals-the-cheapest-change-to-one-or-two-features).

## Counterfactuals: the cheapest change to one or two features

Often a verdict changes only when two things change together. In the test
data, class 1 needs `x0` and `x1` both high, so a row low on both has no
single flip. `Counterfactuals(x, opts)` finds the cheapest changes to at most
two features that give the row a different decided class (or `opts.Target`).
Here is a phishing row the model let through, and what would have flagged it
(the synthetic phishing data of the conformal section below):

```sh
grove counterfactual -model model.json -in test.csv -row 16
```
```
row 16 (d3-15): predicted legit, P(phish) = 0.1273, cut 0.5; status determined
cheapest changes to reach any other class (inside the training range; cost is each change as a share of its feature's range, times its weight):
  1. cost 0.00208: age 490.21 -> 47.085 (any of (44.99, 47.085]) -> phish, P(phish) = 0.5287
  2. cost 0.0339: cert 48.02 -> 6.765 (any of (6.155, 6.765]) and entropy 4.8994 -> 4.75685 (any of (4.71705, 4.75685]) -> phish, P(phish) = 0.5007
search complete: 53054 changed rows scored
```

**Cost.** A change costs `weight * |to - from| / (training max - training
min)`, and a pair costs the sum of its two changes. Answers come cheapest
first, each over a different set of features, `N` of them (default 5). A pair
is listed only when it costs less than a change to either of its features
alone. Otherwise the single change is the answer.

**Exact.** A tree compares a feature only with its split thresholds. So the
thresholds of two features cut their plane into a grid of cells. Inside a
cell every tree routes the row the same way, so the class and the Assess
status are constant there, and the cell's cheapest point is its corner
nearest the row. The search scores every cell of a pair at once: each tree
is constant on rectangles cut by its own thresholds, so a difference array
and one prefix sum give the whole grid. It then walks the cells cheapest
first and stops at the first one that reaches the class. It skips a pair
when no leaf values its trees could reach within the current cost bound
could change the class. Every answer is scored again the way `Predict`
scores, so its class and score are exactly what `Predict` gives the changed
row.

**What it will change.** Values stay inside the training range, because the
model has no evidence beyond it. A value already outside the range comes back
to its nearest end, which counts as a change. A missing value is never changed
or filled (`Flips` lists fills). By default an answer must be Determined, so
the model has evidence for the changed row; `AllowUndetermined`
(`-any-status`, `any_status`) relaxes that. Rules, per feature:

- `Fixed`: never change it (what the subject cannot change);
- `Dir`: only up, or only down;
- `Min`, `Max`: the values it may take;
- `Weight`: cost per unit, default 1. Larger is harder to change.

Each change's `To` is the value nearest the row. Any value in its `(Lo, Hi]`
does the same, with the other change held. For an up move the nearest value
is the next float above `Lo`, because `Lo` itself goes the other way; the CLI
prints it as "just above `Lo`".

**Cost is a share of the range, and ranges have long tails.** In the phishing
data, `age` runs from 0.95 to 213002. So moving it from 490 to 47 costs 0.002,
less than any other change, although it cuts the age by 90%. When a tail dominates a feature's range, give the feature a weight
(`-weight age=100`) or train on its logarithm. Beyond the range and the rules,
the cost says nothing about how plausible a change is. Features that move
together in the world, such as two counts from the same source, are changed
as if they were independent.

Rules that leave a feature no allowed value inside the training range (`Min`
above `Max`, or a bound beyond the range) mean it does not change. A change
whose cost overflows a float (a value near 1e308, or an infinite one, that
would have to move) is an error rather than a silent omission.

**Work.** `MaxEval` (`-max-eval`, `max_eval`) bounds how many changed rows are
scored: default 100,000,000, the most a connector request may ask for; a
pair's grid counts one per cell. The search never scores more than `MaxEval`.
When it still needs more, `Complete` is false and cheaper answers may exist,
and the CLI and connectors say so. A budget equal to the work is enough. On the
phishing model (150 trees of depth 4, 4 features) the CLI answered 500 test
rows in 1.8 seconds, about 3.5 ms a row, and every search completed. 489 rows
had an answer; 11 had none with evidence. Cost grows with features, trees,
depth and classes: on a 5-class, 40-feature model of 300 trees of depth 8, one
row took 1.2 to 5 seconds, depending on the data. Set `max_eval` to bound the
time a request can take.

**Limits.** At most two features change; three or more is a much larger
search. An answer describes the model, not the world. That this row would be
flagged at age 47 says what the model has learned, not what makes a domain
dangerous.

## Tune: the cut, its counts and calibration

`TuneCut(raw, y, metric)` finds the Binary cut that maximizes a metric on
labelled rows. The counts change only between adjacent distinct scores, so it
tries every such interval and is exact. It reports the whole interval of
equally good cuts, the counts there, and how many other intervals tie; among
ties it takes the highest cut, which predicts the fewest positives.

Metrics: `f1`, `youden` (recall minus false-positive rate), `accuracy`, `cost`
(minimize `FPCost*FP + FNCost*FN`) and `precision` (maximize recall with
precision at or above a floor, the usual choice for publishing). Costs so large
that the total overflows are refused. If every label is 0, or every label is 1,
there is no cut to tune: `TuneCut` returns an error, `tune` prints it and
`/tune` answers 400.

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

`Mode` is `class` (the default in the CLI and the connectors; the library's
`Calibrate` takes it as an argument) or `marginal`. Marginal uses one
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
they chose the number of trees. `eval`, `tune`, `calibrate` and `coverage`
print the result as their first line; `eval` says the check is unavailable when the model stores no class
names or a label is not one of them.

## Info, hash and ranges

`Save` writes a SHA-256 of the model's content, and `Load` refuses a file whose
content no longer matches the hash it stores. A file with no `hash` field loads
unchecked, as models from older versions must; so the hash catches corruption
and accidental edits, not a deliberate one that also removes it. Fields Load
does not know are ignored and not covered. `Sum` computes the same hash without saving. Pin
that hash next to any decision threshold or policy tuned against the model (over
HTTP and MCP every scoring reply carries the `hash` of the model that computed it):
retraining moves the score distribution, and a cut tuned for one model is stale
for the next.

`grove info` prints the hash, the training provenance (rows, data fingerprint,
parameters, seed) and each feature's training range, missing count and total
gain.

## Older models

Models saved before these tools existed load and predict as before. The tools
that need new fields say so: `ErrNoCover` (Explain and SHAP), `ErrNoSchema` (Assess),
`ErrNoProvenance` (Overlap); `Counterfactuals` also needs ranges. `Sweep`, `Flips`, `TuneCut` and `Calibration` work
on any model; `Flips` ranks by raw distance and cannot mark out-of-range flips
without ranges. Retrain to get everything.

## How these are tested

- `Sweep`: every regime is probed at points other than the one it was scored
  at (its upper end, just above its lower end, a random interior point, far
  out on open ends), through the production scoring path; about 12,000 probes
  per run, on Binary, Multiclass and Regression models.
- `PartialDependence`: every regime's mean against a plain loop over `Predict`
  with the feature set to probe points (every threshold, just either side of
  it, gap midpoints, random values and missing), on all objectives with rows
  placed exactly on thresholds; and a one-row dependence against `Sweep`.
- `Flips`: compared with a brute-force search that scores every split threshold
  directly with `Predict`, at three cuts, including inputs with a feature
  missing (checking `Fills` and the class each one reaches).
- `Explain`: additivity on every objective and class, and a one-tree model worked
  out by hand.
- `SHAP`: compared with Shapley values computed by brute force over every
  subset of features (the cover-weighted expectation, written from its
  definition) on Binary, Multiclass and Regression models, every class, with
  missing values, values outside the range and deep trees that split on one
  feature more than once along a path; and a one-tree model worked out by hand
  against both methods. All 19 bugs planted in it and its wiring are caught.
  An agent reviewer, checked by agent skeptics, found no wrong value in
  random trees up to depth 20 with covers down to 1e-12 per level. It did
  find that a hand-edited model whose nodes share a child loaded fine and made
  `SHAP` and the counterfactual bound take time exponential in depth. `Load`
  now refuses any node with two parents, which `Fit` never makes. It also
  found that the Multiclass and Regression `/why` tests could not tell whether
  `shap` was honoured, and cost figures taken from two different models; both
  are fixed.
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
- `Counterfactuals`: compared with exhaustion, which scores every candidate
  value (each threshold, just above each, the ends of the allowed range) alone
  and in every pair through `rawScores`. The cases cover Binary and Multiclass
  models, rules, targets, values outside the range on either side, missing
  values and both status settings, and values, rule bounds and margins placed
  exactly on a boundary. The pruning bound is checked for soundness against
  every pair at four cost limits, the grid cell by cell, and every budget from
  1 up never to exceed itself and, when the search completes, to give the full
  answer. The connectors and the CLI are compared with the library field by
  field and line by line. Building against exhaustion found two bugs: a sum
  taken in parts that differed from `Predict` by one unit in the last place at
  the boundary, and a value outside the range that could not come back inside
  its own interval. Of 72 planted bugs (38 library, 15 server, 19 CLI), 20
  got past the tests as first written, which were then strengthened. Three of
  those sat in code that was redundant or dead, and that code was deleted. Six
  library changes cannot change an answer, so no test can catch them: three
  comparisons the rounding slack already covers, a bound window wider than it
  needs to be, an early exit the inner loop repeats, and a zero-cost move that
  is always beaten. Every other planted bug is now caught, as are 2 in the MCP
  tool. An agent reviewer, checked by agent skeptics, then found what the
  planted bugs had not: rules that leave a feature no allowed value still let
  a value outside the range come back to one end, breaking the rule; a cost
  that overflowed dropped a real answer while the result claimed to be
  complete; `-features 0` printed "at most 0"; a feature given to both `-up`
  and `-down` was resolved silently; a wrong bound in the documentation; and
  21 seconds a row, with 14 GB allocated, on a large 5-class model. Each of the
  first five now has a test that fails without its fix. The last is down to 5
  seconds and 0.4 GB: the search reuses its buffers, scans the scored grid
  instead of walking it with a heap, and sorts each tree's thresholds once.
  `max_eval` now lets a caller bound the time.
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
