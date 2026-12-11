# grove — user guide

## Library

```go
import "github.com/netstar-labs/grove"

// X is row-major n×d float64 (NaN = missing); y is 0/1 (Binary), class indices
// (Multiclass) or finite values (Regression).
m, err := grove.Fit(X, y, grove.Params{
    Objective:    grove.Binary, // or grove.Multiclass with NumClass
    Rounds:       120,
    MaxDepth:     4,
    LearningRate: 0.2,
})

prob  := m.Predict(x)       // []float64: {P(1)} Binary, distribution Multiclass, {value} Regression
class := m.PredictClass(x)  // int argmax (classification)
val   := m.PredictValue(x)  // float64 raw target (Regression)
imp   := m.Importance()     // []float64 per-feature total split gain

m.Save(w)                   // JSON, with a content hash that Load verifies
m2, _ := grove.Load(r)
```

### Why this prediction

These answer "why" for one input and "how good" for a labelled set. Each is
explained, with its exactness and limits, in [why.md](why.md).

```go
a, _   := m.Assess(x)               // Determined, Unresolved (missing where never learned) or OutsideScope (outside training range)
p, a, _ := m.PredictChecked(x)      // Predict and Assess together
sh, _  := m.SHAP(x, class)          // raw score = sh.Bias + sum of sh.Contribs[i].Delta, each a Shapley value (TreeSHAP); why's default
e, _   := m.Explain(x, class)       // the same bias and total as a faster path attribution (why -method saabas)
s, _   := m.Sweep(x, f, margin)     // exact output along feature f, other features fixed
pd, _  := m.PartialDependence(X, f) // the same, averaged over the rows X: partial dependence, exact for those rows
fl, _  := m.Flips(x, margin)        // nearest single-feature change that changes the class, per feature
cf, _  := m.Counterfactuals(x, grove.CounterfactualOptions{   // cheapest changes to one or two features
	Rules: map[int]grove.FeatureRule{0: {Fixed: true}, 2: {Dir: -1, Weight: 2}}, // optional
})                                  // cf.Found cheapest first; cf.Complete false if MaxEval ran out
res, _ := grove.TuneCut(raw, yi, grove.Metric{Kind: "f1"}) // exact best Binary cut (yi []int: 0/1 labels); res.Margin feeds Sweep/Flips
bins, brier, _ := grove.Calibration(prob, yi, 10)
o, _   := m.Overlap(X, y)           // is this labelled set the training data, or how much of it is?
sum, _ := m.Sum()                   // content hash
nodes, _ := m.TreeNodes(round, class)   // a read-only copy of one tree: feature, threshold, children, leaf value, gain, cover
path, _  := m.TreePath(round, class, x) // the node indices x passes through, routed as Predict routes it

// conformal sets: calibrate on held-out labelled rows, then sets hold the true class >= 1-alpha of the time
m.Conformal, _ = m.Calibrate(Xcal, ycal, 0.1, grove.ConformalByClass) // ConformalMarginal: only on average
set, _ := m.PredictSet(x)           // []int classes; empty = none plausible
lo, hi, _ := m.PredictInterval(x)   // Regression: prediction ± calibrated half-width
cov, _ := m.Coverage(Xtest, ytest)  // coverage overall and per class, set sizes, singletons
```

`margin` is the Binary decision threshold on the raw score (class 1 when
raw >= margin); 0 is a raw score of at least 0 (P(class 1) >= 0.5, but decided
on the raw score, which rounding of P can blur). `PredictClass`,
`PredictClassProba`, `/predict` and the why tools all use it; `ClassOf`, which
has only the probability, tests P >= 0.5. `grove.Margin(cut)` converts a
probability cut. The CLI (`why`, `sweep`,
`counterfactual`, `tune`, `info`, `calibrate`, `coverage`, plus `viz`, which draws them) and the connectors
(`/why`, `/sweep`, `/counterfactual`, `/tune`, `/calibrate`, `/coverage`,
`/model`, and the MCP tools) expose the same tools. Use class mode for imbalanced data: marginal can leave a rare class
out of its own set almost always ([why.md](why.md#per-class-not-on-average)).

### Params

| Field | Default | Meaning |
|---|---|---|
| `Objective` | `Binary` | `Binary` (logistic), `Multiclass` (softmax), or `Regression` (squared error) |
| `NumClass` | — | number of classes (Multiclass only, 2 to 10,000) |
| `Rounds` | 100 | boosting rounds, at most 1,000,000 (Binary: 1 tree/round; Multiclass: `NumClass`/round) |
| `LearningRate` | 0.1 | shrinkage per tree |
| `MaxDepth` | 6 | max tree depth, at most 64 (a deeper tree makes SHAP cost cubic in depth) |
| `MaxBins` | 255 | regular histogram bins per feature (2..255); one additional bin (beyond `MaxBins`) always holds missing values — the 255 cap keeps regular+missing within a `uint8` index |
| `Lambda` | 1 | L2 regularization on leaf weights (0 → the default 1; pass a negative value for none) |
| `Gamma` | 0 | minimum gain to split, 0 or more (a negative value is refused) |
| `MinChildWeight` | 1 | minimum summed hessian in a child |
| `Subsample` | 1 | row fraction sampled per tree |
| `ValFraction` | 0 | rows held out for early-stopping validation (auto 0.1 when `EarlyStop` set; capped 0.5) |
| `EarlyStop` | 0 | stop after this many rounds with no held-out loss improvement (log-loss, or MSE for regression), then keep the best round (0 = off; needs at least 4 rows) |
| `Seed` | 1 | RNG seed (subsampling + val split); a fit is reproducible for a fixed seed |

Unset (zero) fields are filled with the defaults above, so `grove.Fit(X, y,
grove.Params{Objective: grove.Binary})` is valid.

`grove.FitGrouped(X, y, groups, p)` is `Fit` for rows that come in groups (a
customer's orders, a card's purchases), with `groups[i]` naming row `i`'s group.
The early-stopping hold-out then takes whole groups: it shuffles them (seeded by
`Seed`) and holds out each one that still fits within `ValFraction` of the rows,
so it shares no group with the rows that grow trees, and one large group cannot
swallow the training set. It needs `EarlyStop`. The model records how many
groups were held out (`provenance.val_groups`), not the ids, so refitting from
the saved `params` alone holds out rows at random. A model that records it
needs grove 0.4.0 or later to load.

`grove.FitWith(X, y, grove.Options{Params: p, Groups: g, Weights: w})` takes
everything that comes one value per row; `Fit` and `FitGrouped` are `FitWith`
with only `Params`, or `Params` and `Groups`, and give the same model.
`Weights[i]` says how much row `i` counts in the loss: weight 2 counts as two
copies of the row would. Use it when rows stand for more than one (a sample of
the common class kept one in five weighs 5) or matter more. Weights multiply
each row's gradient and hessian and are not rescaled, so `MinChildWeight` and
`Lambda` see their scale; weights that average about 1 keep the defaults
meaningful. A row with weight 0 grows nothing: it is left out of the base
score, the trees and the feature ranges, though it still shapes the bin edges
and can be held out for early stopping, where it counts for nothing (the
held-out loss is the weighted mean). The model records that it was weighted
and how many training rows weighed 0 (`provenance.weighted`,
`provenance.zero_weight_rows`), not the weights, so refitting from the saved
`params` alone trains unweighted. A model that records them is saved as format
version 2, which grove 0.5.0 and earlier refuse as too new.

`Options.Monotone` constrains each feature's effect, one entry per feature:
`1` means the prediction never falls as the feature rises with every other
feature held, `-1` never rises, `0` is free. The constraint holds at every
value, not only those seen in training; a missing value has no order and
follows its learned direction. Binary and Regression only (for Binary it is on
the log-odds, so on P(class 1) too). Use it for directions you know (a risk
that can only grow with debt, a premium that can only grow with cover); the
held-out score cannot always confirm a weak one
([example/data/loan](../example/data/loan/README.md#12-a-monotone-model)). The
model records the constraints (`monotone`), and `Load` refuses a model whose
trees break them. All zeros constrains nothing and gives the unconstrained
model.

`Fit` refuses, with an error, a NaN or infinite `LearningRate`, `Lambda`,
`Gamma`, `MinChildWeight`, `Subsample` or `ValFraction`; a negative `Gamma`
(it would let splits with no gain through); `EarlyStop` on fewer than 4 rows
(there is nothing to hold out; earlier versions dropped it without a word); a
Regression label that is NaN or infinite; a Multiclass label that is not a whole number in
`[0, NumClass)` (NaN, 1.5 and 1e300 included; earlier versions truncated a
fractional label); and a fit whose scores, split gains or early-stopping
loss turn non-finite (a gain squares a sum of gradients, so regression labels
or weights large enough for such a sum to pass about 1e154 do it, as can
weights so small that a hessian underflows; rescale them). A model it returns
is always finite, so it can be saved and served. `FitGrouped` also refuses
groups whose length is not the number of
rows, groups without `EarlyStop`, fewer than two distinct groups, and groups
that are each larger than the hold-out may be. `FitWith` refuses the same, and
weights whose length is not the number of rows, a weight that is negative,
NaN or infinite, weights that sum past the float64 range, weight 0 on every
training row, and weight 0 on every row of the early-stopping hold-out (the
hold-out is drawn by `Seed` without regard to the weights, so a different
`Seed` or `ValFraction` can fix that); and monotone constraints whose length
is not the number of features, with an entry other than 1, -1 or 0, or on a
Multiclass fit.

## CLI (`app/grove`)

The CLI operates on any CSV feature matrix with a header row. Non-feature columns
(an id, a leaky score) are dropped with `-ignore`; a name you give it that is not in
the header is an error, but the default list may name columns a file lacks. Every remaining column must be
numeric or empty (an empty cell is a missing value; train warns about a column empty in every
training row), and `-target` names the label column; its cells are trimmed and may not
be empty. A byte-order mark at the start of the file (Excel's "CSV UTF-8") is
ignored. Two columns may not share a name, and a line may hold at most 65536 fields (commas inside quotes count). A word left over after the flags is
an error, and a boolean flag is turned off with `-flag=false`, not `-flag false`.

```sh
# train — auto-selects binary (2 classes) or multiclass (>2)
grove train -in data.csv -target type -ignore source,rule_score -out model.json \
    -rounds 200 -depth 5 -lr 0.1 -subsample 0.8 -seed 1

# predict — emits source,predicted,probability as CSV (probability to 4 decimals)
grove predict -model model.json -in data.csv

# eval — accuracy, log loss, per-class precision/recall/F1 + macro-F1, and the
# actual→predicted confusion, against a labelled column
grove eval -model model.json -in data.csv -target type

# info — content hash (verified), training provenance, monotone constraints, per-feature training range and gain
# (a feature with no name and zero gain is counted in one line, not listed)
grove info -model model.json

# why — per row: prediction, whether the model can speak to it, what drove it,
# and the nearest single-feature change that flips it (empty cell = missing)
grove why -model model.json -in rows.csv [-row N | -source S] [-cut 0.5 | -margin m] [-top 8] [-method shap|saabas]

# sweep — the exact output along one feature for one row, every regime listed
grove sweep -model model.json -in rows.csv -row N -feature name [-cut 0.5 | -margin m]

# viz — one row as a single HTML page: a waterfall of what moved its score and the
# exact sweep of the features that moved it most. -o is required (- for stdout)
grove viz -model model.json -in rows.csv [-row N | -source S] -o row.html \
    [-feature a,b | -sweeps 3] [-top 10] [-splits 6] [-tree N] [-class name] [-tables] [-cut 0.5 | -margin m]
# ...or, with no -row or -source, the model itself: card, gain importance, cuts, ranges,
# and with -in the mean |Shapley| of each feature over those rows (-rows caps them) and
# how the average output depends on the four features with the most gain (-dependence)
grove viz -model model.json [-in rows.csv] -o model.html [-class name] [-rows 2000] [-dependence 4] [-top 10] [-splits 6] [-tables]

# counterfactual — the cheapest changes to one or two features that change a
# row's class, inside the training range; rules say what may change and how
grove counterfactual -model model.json -in rows.csv [-row N | -source S] [-cut 0.5 | -margin m] \
    [-target class] [-n 5] [-features 2] [-fixed age] [-up a,b] [-down c] \
    [-min name=v,...] [-max name=v,...] [-weight name=w,...] [-any-status] [-max-eval 100000000]

# tune — exact best Binary cut on labelled rows (f1, youden, accuracy, cost,
# precision), the counts at it and at 0.5, a calibration table, and an
# in-sample warning when the rows overlap the training data
grove tune -model model.json -in heldout.csv -target type [-metric f1] \
    [-fp-cost 1 -fn-cost 1] [-min-precision 0.95] [-bins 10]

# calibrate — conformal calibration on held-out labelled rows, stored in the
# model (-out, default: overwrite -model; never the -in file); prints each
# class's threshold
grove calibrate -model model.json -in calib.csv -target type [-alpha 0.1] [-mode class|marginal] [-out m2.json]

# coverage — check the calibration on rows used for neither training nor
# calibration: coverage per class against 1-alpha, set sizes, singletons
grove coverage -model model.json -in test.csv -target type

grove version
```

### viz

[viz/README.md](viz/README.md) shows each chart, how to read it and example pages
to open; this section is the reference.

`grove viz` draws one row: it needs exactly one (`-row` or a unique `-source`, with
`-in`) unless it is drawing the model (below). It writes one self-contained HTML
page to `-o`, or to stdout for `-o -`; it writes no file if anything fails, and
refuses an `-o` that is its `-model` or `-in` file (a link to one counts). The
page has:

- **What moved this score**: a waterfall from the bias, through one bar per
  feature (largest first, `-top` bars before the rest fold into one), to the
  row's score. Red bars raise the score and blue bars lower it; the direction is
  also the sign on the number and which way the bar runs. The values are the
  Shapley values `why` prints, so each line of `why` appears on the chart. On a
  multiclass model it explains the predicted class's score; `-class` picks
  another, by name or index.
- **Sweep: feature**: for each feature named in `-feature`, or else the `-sweeps`
  features that moved the score most (default 3, 0 for none), the model's exact
  output as that feature varies and the others stay at the row's values. It is
  a step function drawn from `sweep`'s regimes, not sampled. The row's own value
  is marked, the span the model trained on is shaded (outside it the output is a
  flat extrapolation), a binary model's decision cut is a line, and a missing
  value is a point set apart on the right. A multiclass sweep plots the
  probability of the class the model predicts at each value and colours each
  stretch by that class.

- **Where the model cuts**: for the `-splits` features with the most split gain
  (default 6, 0 for none), a panel with a stem at each value the model splits on,
  as tall as the gain those splits earned, and a line at this row's value. It
  shows which side of the model's cuts the row falls on, and whether it sits in a
  region the model barely cuts. Nearby thresholds share a stem (at most 120 per
  panel); the stems of a panel sum to the feature's entry in `Importance()`.
  Heights scale within a panel, and the percentage in each title, the feature's
  share of all gain, compares features. A feature the model never split on has no
  panel.
- **Tree N of R: the path this row took**: one tree drawn as the row's route
  through it. Each box is a test the row passed, with the row's value against the
  threshold and the way it went (a missing value says it took the learned
  default); beside it, the branch it did not take, as a leaf or as a subtree's
  size and leaf range. The route ends at a leaf, which is what that tree adds to
  the row's raw score. By default it is the tree whose leaf moved the score most;
  `-tree N` picks round N (1-based) and `-tree -1` leaves the chart out. On a
  multiclass model it is a tree of the class being explained. Only the path is
  drawn, so the chart is the same size for a tree of any depth.

Under each chart a **Table view** holds the same numbers as text, with every
contribution and every regime, which is also the text alternative to the picture.
It is collapsed by default; `-tables` writes every table open, for a page that
will be printed or saved as a PDF.

With no `-row` or `-source`, `grove viz` draws the model, with four sections from
the model file alone (and a fifth when `-in` gives it rows): **The model** (a table of the content hash and
whether the file stored it, the objective, classes, tree and feature counts,
learning rate, training provenance and parameters, monotone constraints,
calibration; a fact an older file lacks is said to be unrecorded), **What the
model uses** (each feature's share of the total split gain as ranked bars, `-top`
before the rest fold into one, features never split on named under the chart),
**What moved the scores** (only with `-in`: each feature's mean absolute Shapley
value over the file's rows, in the units of the score, with the mean signed value
and the share of split gain in its table; `-top` bars before the rest fold into
one, as in the gain chart; one chart per class on a multiclass
model, or the one `-class` names; at most `-rows` rows, default 2000, evenly
spaced, 0 for all), **How the output depends on each feature** (only with `-in`:
the model's average output over those rows as one feature takes each value, an
exact step function between the feature's split thresholds, for the `-dependence`
features with the most split gain, default 4, 0 for none; decile ticks show where
the rows are and a shaded band the trained range; the average describes the model
on these rows, and where they are sparse or the features correlated it
extrapolates), **Where the model cuts** (the split map with no row line;
`-splits`) and **What training saw** (each feature's training range and missing count; left out, with a
note on stderr, for a model that records none). The flags that describe one row
(`-feature`, `-sweeps`, `-tree`, `-cut`, `-margin`) are refused on it, and `-class`
without `-in`. The first importance chart is split gain, `Importance()` over its
sum: what the model used. The Shapley chart is what it did to the rows given; the
two can disagree.

The page honours light and dark mode. It has no script and no external file, and
it carries a Content-Security-Policy that forbids both: a feature name comes from
your CSV header and is escaped wherever it is drawn.

The charts are drawn by `pkg/viz` (`viz.Waterfall`, `viz.Sweep`, `viz.SplitMap`,
`viz.TreePath`, `viz.Importance`, `viz.ShapImportance`, `viz.Dependence`, `viz.ModelCard`, `viz.Ranges`, `viz.Page`), which a program can call with an `Explanation`, a
`SweepResult`, a model, or the nodes of one tree of its own. The trees reach
`pkg/viz` through two library methods that any program can use to audit a model:
`Model.TreeNodes(round, class)` returns a copy of one tree as `[]grove.Node`
(feature, threshold, children, leaf value, gain, cover, default direction), and
`Model.TreePath(round, class, x)` returns the node indices a row passes through,
routed exactly as `Predict` routes it. A row's raw score is `Base` plus the leaf
value it reaches in every tree.
`Waterfall` refuses an explanation whose bias and contributions do not add up to
its score, because a chart whose bars do not chain to the total would be a wrong
picture.

Limits: the horizontal axis of a sweep is linear, so a feature that spans
several orders of magnitude, with the interesting threshold near zero, draws
that threshold as a sliver; read the table. The page grows with the
number of regimes, about 0.5 KB each: measured on the 100-tree `loan` example
(row 1, `-sweeps 3 -splits 0 -tree -1`), a page with three sweeps is 39 KB at
depth 3, which is how the walkthrough trains it, and 46 KB at depth 6. The split map's bins are thresholds merged by
position, so its stems sum to the right gain but one stem can stand for several
nearby thresholds; the tooltip says how many and where.

`tune` (and `/tune`, and `TuneCut`) refuses labels that are all one class: there
is no cut to tune. `eval`, `tune` and `calibrate` print an in-sample warning when the rows they
score are, or partly are, the training rows; `coverage` also warns when its
rows are the calibration rows. `eval`, `tune`, `calibrate` and `coverage`
refuse a label that is not one of the model's classes, and name the line.
`eval` also refuses a model whose class names repeat, and names the repeated one.
`predict` writes a text cell (the source and the class) that a spreadsheet would
read as a formula, one starting with `=`, `+`, `@` or `-` (unless the cell is a
number such as `-5`), with a leading `'`. Every command prints a feature or class
name, or a CSV cell, with each control character (escape, tab, newline, DEL and
the C1 range) and invalid UTF-8 replaced by U+FFFD, so a model or a CSV cannot
steer the terminal.
`predict -assess` adds a `status` column, and
`predict -set` a `set` column (`{legit}`, `{legit|phish}`, `{}` for empty) on a
calibrated model. `why` and `info` show the set and the calibration. The CLI
evaluates and calibrates classifiers; use the library or the connectors for a
Regression model. On a Regression model (saved by the library or a connector),
`predict` prints the value with an empty probability, and `-set` the interval
`[lo, hi]`. `predict` and `eval` take no cut: they decide at 0.5, and `predict`
prints the probability of the class it chose. To apply a cut from `tune`, flag
the positive class when its probability (one minus the printed one for the
other class) is at least the cut. The printed probability is rounded to 4
decimals and a regression interval to 6 significant digits, so a row within
the rounding of the cut can land on the wrong side: for an exact decision use
`why -margin` or the library, not the CSV. `counterfactual -target` over
several rows prints `row N: already <class>` for a row already in that class
and goes on; with `-row N` it refuses.

### train flags

| Flag | Default | Meaning |
|---|---|---|
| `-in` | — | input CSV with a header (required) |
| `-target` | — | label column name (required) |
| `-ignore` | `source,rule_score` | comma list of columns to drop before training. A name you give that is not in the header is an error; the default list is not checked |
| `-out` | `model.json` | model output path; refused if it is the `-in` file |
| `-rounds` / `-depth` / `-lr` | 100 / 6 / 0.1 | boosting rounds (1 or more) / max depth (1 to 64) / learning rate (above 0) |
| `-subsample` / `-seed` | 1.0 / 1 | row subsample fraction (above 0, at most 1) / RNG seed (0 takes the default, 1) |
| `-earlystop` / `-valfrac` | 0 / 0.1 | stop after N rounds w/o val-loss gain (0=off, below 0 is an error) / hold-out fraction (0 to 0.5) |
| `-valgroup` | — | column naming each row's group: the `-earlystop` hold-out takes whole groups (`FitGrouped`; needs `-earlystop`). The column is not a feature; its values may be text, are trimmed, and may not be empty |
| `-increasing` / `-decreasing` | — | comma lists of features the prediction (P of the second class, alphabetically) may only rise / only fall with, all else held (`Options.Monotone`); two-class targets only. `info` lists them |
| `-rowweight` | — | column giving each row's weight in the loss (`FitWith`'s `Weights`): a number, 0 or more and finite; 0 leaves the row out of training. The column is not a feature, and every row needs a value. Train prints the mean weight, how many training rows weigh 0 when any do, and a warning when no tree split (each side of a split needs a weighted hessian of at least 1, so weights far below 1 stop every split) |

`predict`, `eval`, `why`, `sweep`, `tune`, `calibrate` and `coverage` align input columns to the model's
stored feature names by name, so column order in the input need not match
training. Every command reads an empty cell as a missing value (NaN), in training rows and in rows
to score, and refuses a non-numeric cell, `NaN` and `Inf` included.

## Model format

A model is JSON: `version`, `objective`, `num_class`, `num_feature`, `base` (per-class
scores), `learning_rate`, `rounds` (a list of rounds, each a list of trees; a
tree is a flat `nodes` array), and optional `feature_names` / `classes`. It is
inspectable and diffable — a retrain's changes show up in a `git diff`.

`Load` reads one model, and nothing may follow it but white space. It refuses
a file with no `version` or one below 1, a `version` it does not support, and
a `num_feature` above 16777216 (2^24), a `num_class` above 10000, a feature or
class name over 1024 bytes, and a model in which a feature's split gains sum
past the float range (its importance would not encode). `Save` refuses a model
whose version is below 1 or whose name is over 1024 bytes, and `Fit` data with
more than 2^24 features or 10000 classes, or gains that sum past the float
range, so neither writes a file `Load` refuses.

Models trained by this version also carry:

| Field | What it is | Used by |
|---|---|---|
| node `c` | the node's training cover (summed hessian, 6 significant digits) | `Explain`, `SHAP` |
| node `ml` | missing values reached this node in training, so its `dl` direction was learned | `Assess` |
| `ranges` | per feature: training `lo`, `hi`, `seen`, `missing` | `Assess`, `Flips`, `info` |
| `monotone` | per feature: `1` rising, `-1` falling, `0` free; only after a fit with constraints | `Load` (checks the trees keep it), `info` |
| `provenance` | rows, training rows, `data_hash` (order-independent fingerprint of the training rows), `sketch` (256 smallest row hashes), `params`, `val_groups` when the early-stopping hold-out took whole groups, and `weighted` and `zero_weight_rows` after a fit with row weights (the hash and sketch cover every row given, zero-weight and hold-out rows included) | `Overlap`, `info` |
| `conformal` | `alpha`, `mode`, `thresholds` (`n`, `q`, `all`), calibration `rows` and `data_hash`; only after `Calibrate` | `PredictSet`, `PredictInterval`, `Coverage`, `info` |
| `hash` | SHA-256 of the compact JSON with `hash` empty; written by `Save`, checked by `Load` | `Load`, `info` |

All of them are optional: an older model loads and predicts as before, and the
tools that need a field return `ErrNoCover`, `ErrNoSchema` or `ErrNoProvenance`
until it is retrained. They make a saved model roughly a third larger (27% to
47% measured, more for deep trees). The format version stays 1 unless the model has monotone constraints or
row weights (below). The other way
round does not hold: an older binary refuses a model that carries a field it
does not know, because the content hash covers that field and the older binary
drops it before checking. A model with `conformal` needs 0.3.0 or later, one
with `provenance.val_groups` needs 0.4.0 or later. A model with
`provenance.weighted`, `provenance.zero_weight_rows` or `monotone` is saved as
format `version` 2, so grove 0.5.0 and earlier refuse it plainly ("model
version 2 newer than supported 1") rather than by its hash, or, for a file
without a hash, by loading it without its constraints; a version-1 file with
those fields, as grove 0.5.0 wrote it, still loads.

## Connectors (`serve` / `mcp`)

One model server, three transports over the same core. Full walkthrough in
[howto.md](howto.md#9-connectors--http--unix--mcp).

```sh
grove serve -http 127.0.0.1:8080 -unix /run/grove.sock -dir models   # HTTP and/or unix
grove mcp   -dir models                                              # MCP stdio (AI agents)
```

The server has no authentication: anyone who can reach it can train, load and
save models. Keep it on loopback (the default) or a unix socket, or put it
behind an authenticating proxy. `-http :8080` listens on every interface.
On a shared host, use `127.0.0.1` in client URLs, not `localhost`, or use `-unix`
with the socket in a directory only you can open (0700).
The server does not limit how much it writes to `-dir`; put `-dir` on a
filesystem where that is acceptable.
Saved models get the file mode the process umask gives (0666 less the umask).
Both commands write one timestamped line to stderr for every change of the
current model and every save, with the model's hash and name, for example
`grove: load "fraud": current model 3f9c… (was a07e…)`. Requests carry no
identity, so the line says what changed, not who changed it.
A browser request from another site that is not GET, HEAD or OPTIONS gets a 403;
`curl` and other tools that send no `Origin` or `Sec-Fetch-Site` header are not
affected. On a loopback `-http` address, a request whose `Host` is not
`localhost`, `127.0.0.1`, `::1` or the listen host also gets a 403 (this stops
DNS rebinding), so a web page cannot drive the server. A `-http :8080` bind and
the unix socket are not checked: a page can reach a wildcard bind through DNS
rebinding, so bind a wildcard only on a network you trust.
`serve -unix PATH` replaces a stale socket at PATH. It refuses a path that is
another kind of file, or a socket another server is listening on, and leaves it.
The socket's mode follows the umask; put it in a directory only you can open
(0700).

HTTP endpoints (the unix socket serves the same mux):

| Method + path | Body / query | Returns |
|---|---|---|
| `POST /train` | `{params, features, labels, groups?, weights?, monotone?, feature_names?, classes?, save?}`; `groups` (one integer per row, with `params.EarlyStop`) holds out whole groups, as `FitGrouped`; `weights` (one number per row, finite and not negative) weighs each row in the loss, as `FitWith`; `monotone` (one of 1, -1, 0 per feature) constrains each feature's direction, as `Options.Monotone`; `feature_names` must be one distinct name per feature and `classes` one name per class (2 for binary, none for regression), each at most 1024 bytes, or the request is refused; a null label, group, weight or constraint is refused, not read as 0; at most 300000 trees (`Rounds` × classes, where only multiclass has more than one), 2000000 rows × classes, 1048576 features (what `/load` accepts), 2000000 tree nodes in all, and 4000000000 rows × features × trees × depth | model summary, importance, hash |
| `POST /predict` | `{features:[[...]], assess?, set?}`; at most 600000 rows × classes, and 800000000 rows × trees × depth | `{classes,labels,probabilities}` or `{values}` (regression); with `assess`, `status` per row; with `set`, `sets` + `set_labels` (regression: `intervals`) |
| `POST /why` | `{features:[[...]], method? ("shap" (default) \| "saabas"), margin? \| cut?}`; at most 10000 / features rows, rows × nodes × depth at most 10000000 (the model's total tree nodes and its deepest tree), rows × (distinct thresholds + features) × trees at most 500000000, and rows × classes at most 600000 | per row: prediction, `status` + `issues`, `explanation` (with its `method`), `flips`, and on a calibrated model `set` + `set_labels` (regression: `interval`); `notes` for any part an older model cannot do |
| `POST /sweep` | `{row:[...], feature \| feature_name, margin? \| cut?}`; (the feature's distinct thresholds + 1) × trees at most 500000000, and (thresholds + 1) × classes at most 600000 | every regime of the feature, and the row's own (`current`) |
| `POST /counterfactual` | `{row:[...], target? \| target_label?, max_features? (2), n? (5, at most 50), rules?: {name: {fixed?, dir? ("up" \| "down"), min?, max?, weight?}}, any_status?, max_eval? (at most 100000000), margin? \| cut?}` | the row's `class`, `found` (cheapest first: `changes` with `from`, `to`, `lo`, `hi`; `class`, `score`, `cost`, `status`), `complete`, `evaluated` |
| `POST /tune` | `{features, labels, metric?, fp_cost?, fn_cost?, min_precision?, bins? (1 to 1000, default 10)}`; `/predict`'s limits | `best` cut and exact `margin`, counts, `at_half`, `calibration`, `brier`, `overlap` (or `overlap_note` for an older model) |
| `POST /calibrate` | `{features, labels, alpha? (0.1), mode? ("class" \| "marginal"), save?}`; `/predict`'s limits | the `calibration`, `min_rows`, the new `hash` and `previous_hash`, `overlap`; the calibrated model becomes current |
| `POST /coverage` | `{features, labels}`; `/predict`'s limits | `coverage` overall and `per_class` (with `alone` / `right` singletons), `empty` / `single` / `multi`, `mean_size`, `calibration_rows`, `overlap` |
| `POST /save?name=` | — | `{saved}`; replaces an existing file of that name |
| `POST /load?name=` | — | model metadata (reloads from disk) |
| `GET /model` | — | current model metadata: also `hash`, `ranges`, `provenance`, `monotone`, `conformal` |

`params` mirrors the `Params` struct (fields by name, e.g. `MaxDepth`; an
unknown field is a 400 that names it, as is any data after the JSON value). Model names use only letters, digits, `.`, `_` and
`-`, and are not `.` or `..`; anything else, a path separator or a space
included, is a 400. A Windows device name is a 400 too: `CON`, `PRN`, `AUX`,
`NUL`, `COM1` to `COM9` and `LPT1` to `LPT9`, in any case, alone or before a
dot (`con.v2`). A save is also a 400 when the name differs only in case from a
model already saved (`Model` beside `model`), because on macOS and Windows
that is one file. Save under the existing name or pick another. Load does
not fold case: the filesystem decides. A missing feature value is sent as `null` in any `features` or
`row`; a label can never be missing, and a `null` label is a 400. Replies write
a missing value as `null` and an open end of a range as `"+Inf"` / `"-Inf"`.
`margin` / `cut` is the Binary decision threshold (`cut` in (0,1), or 0 for the
0.5 default; give one, not both). Status codes:

| Code | When |
|---|---|
| 400 | the request must change: bad JSON, an unknown field (the reply names it), data after the JSON value, a short row (except `/predict`, which scores a short row as neutral, P = 0.5; send `assess` to see it flagged), a null label, an unknown feature, both `margin` and `cut`, too many rows for `/why`, a request over a size limit (the reply names the limit and the value), `bins` outside 1 to 1000 for `/tune`, a fit that cannot be trained, a `/load` of a model of more than 1048576 features, or of a name that is not a regular file (a directory, a FIFO; a symlink to a file is followed) |
| 403 | a browser request from another site that changes state (`Sec-Fetch-Site: cross-site`, or an `Origin` that is not the server's own host); `curl` sends neither header; on a loopback `-http` bind, a `Host` header that is not a loopback name |
| 404 | `/load` of a name with no saved model |
| 405 | the wrong method for the path |
| 409 | no model is loaded; `/predict` with `assess` or `/counterfactual` on a model saved before grove recorded ranges (retry without `assess`); `/predict` with `set` or `/coverage` on an uncalibrated model; a `/calibrate` whose model was replaced meanwhile (retry) |
| 408 | the body was not all sent within a minute of the headers |
| 413 | a body over 32 MiB (about 150000 rows of 20 features; split a larger batch, or score it with `grove predict`) |
| 500 | the disk fails on a save (`/save`, or the `save` of `/train` or `/calibrate`, which then also says `"current": true`: the new model is current but not saved), or on `/load`, or a stored model will not load (corrupt, or its hash does not match); a model that scores a row as NaN or ±Inf in `/predict`, `/why` or `/sweep` (its leaf values overflow; the error names the model's hash and the row); a reply that cannot be encoded; a bug, never a 200 with an empty body |
| 503 | the bodies of the requests being handled already add up to 128 MiB, counting each request's `Content-Length` (32 MiB for a chunked one) when it is over 256 KiB; a body of 256 KiB or less is always admitted; the reply has `Retry-After: 1` and the connection closes. Retry in a moment |

A model saved before the why tools still works with `/why` (its `notes` say
what it cannot do), `/sweep` and `/tune` (an `overlap_note` instead of
`overlap`). A refused `/train` or `/calibrate` (bad rows, labels, parameters or save name)
leaves the current model in place; if only the save to disk fails, the reply is a
500, the new model is current, and the error body says `"current": true` and
gives the new model's `hash` beside `error`. An error names the model, never the models directory.
Every reply computed from the current model (`/predict`, `/why`, `/sweep`, `/tune`,
`/coverage`, `/counterfactual`) has a `hash`: the content hash of the model that
computed it, so a decision can be logged with the model that made it even when
another client swaps the model meanwhile. See
[why.md](why.md) for what each why tool answers. MCP exposes the same operations
as tools `grove_train` / `grove_predict` / `grove_save` / `grove_load` /
`grove_model_info` / `grove_why` / `grove_sweep` / `grove_counterfactual` /
`grove_tune` / `grove_calibrate` / `grove_coverage`.

MCP reads one JSON-RPC message per line. A bad line does not end the session or
lose the model: invalid JSON gets error -32700, and a batch (an array) or any
line that is not a request object gets -32600, each with `"id": null` (or the
request's id, for a non-string `method`). A line over 32 MiB gets -32700 and is
dropped. Blank lines are skipped, and a message with no `id` still gets no reply.

MCP is stricter than HTTP about arguments. A tool call with an argument the tool
does not have is refused as a tool error that names it, and so is an unknown key
inside `params`. `params` keys are the `Params` field names (`MaxDepth`, not
`max_depth`); the `grove_train` schema lists them all.

## Building

```sh
GOWORK=off go build ./...          # standalone (grove has no workspace siblings)
GOWORK=off go test ./...           # unit tests + validation
build/test                         # full gauntlet: fmt, vet, race, fuzz (library, CLI, connectors), harness
build/grove                        # cross-compile + package the CLI (build/install/)
build/grove user@host              # also scp + install on a host
```
