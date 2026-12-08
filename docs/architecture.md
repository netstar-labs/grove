# grove — architecture

grove is a flat library at the repo root (`package grove`), a thin CLI under
`app/grove`, two connector sub-packages (`pkg/serve` for HTTP/unix, `pkg/mcp`
for MCP) and a chart package (`pkg/viz`). The root is one concern per file. This doc walks the pipeline from raw
features to a scored prediction, then the layer that explains a prediction
(`why.go`, `tune.go`, `provenance.go`), counterfactual search
(`counterfactual.go`), conformal prediction sets
(`conformal.go`) and the connectors that carry it all over
a network.

## Data flow

```
X [][]float64 ─▶ fitBinner ─▶ binner.edges ─┐
                                             ├─▶ transpose ─▶ bt [][]uint8 (feature-major)
y []float64 ────────────────────────────────┘
                              │
        baseScores ─▶ raw[n][K] (running per-class score, init = base)
                              │
        for round in Rounds:
          for class c in K:
            gradients(raw, y, c) ─▶ g[i], h[i]         (logistic / softmax / squared-error)
            buildTree(bt, edges, g, h, idx) ─▶ tree    (histogram split finding)
            raw[i][c] += tree.predict(X[i])            (add the correction)
                              │
        finite check (no NaN/Inf base, leaf, threshold, gain or cover, else Fit errors)
        newRanges, newProvenance (training range per feature; rows, data hash, sketch, params)
                              │
        Model{Base, Rounds:[][]tree, Ranges, Provenance}
              ├─▶ Predict / PredictClass / PredictValue / Importance
              ├─▶ Assess / Explain / Sweep / Flips            (why.go: one input)
              ├─▶ TuneCut / ConfusionAt / Calibration         (tune.go: a labelled set)
              ├─▶ Calibrate ─▶ Model.Conformal ─▶ PredictSet / PredictInterval / Coverage  (conformal.go)
              └─▶ Overlap / Sum                               (provenance.go, model.go)
```

## Binning (`bins.go`)

Continuous features are mapped to at most `MaxBins` (≤255) ordinal bins via
**quantile edges**, plus one additional bin for missing values (`MaxBins` is
capped at 255 so that ≤255 regular + 1 missing still fits a `uint8` index, not
because the missing bin is carved out of the `MaxBins` count itself) — for a
high-cardinality column, split
points sit at equal steps through the sorted distinct values, so each bin holds
a roughly equal number of distinct values (not of rows: a value that repeats a
lot can fill most of one bin); a column with at most `MaxBins` distinct values
simply gets one bin per value. A constant
column collapses to one bin. An edge lies midway between the two values it
separates; next to -Inf or +Inf it is the largest finite value on that side,
so +Inf gets its own bin, and so does -Inf, except that -Inf and -MaxFloat64
share one (no finite edge lies between them). Every threshold still saves. Bins
exist only during training: each tree node stores the real edge value as its
threshold, so `Predict` compares raw features and never needs the binner. The
binned matrix is stored **feature-major** (`bt[feature][sample]`) so building a
feature's histogram is a linear, cache-friendly pass.

## Tree growth (`tree.go`)

Each tree is grown depth-first to `MaxDepth` (at most 64: SHAP cost is cubic in depth). A node's histogram — per-feature,
per-bin sums of gradients and hessians, packed into one flat array by per-feature
offset (so a high-cardinality feature doesn't inflate the stride for the rest) —
is built once; the best split is found by scanning it left→right tracking the
cumulative left sum, maximizing the regularized gain

```
gain = ½ [ GL²/(HL+λ) + GR²/(HR+λ) − G²/(H+λ) ]
```

subject to `MinChildWeight` (minimum child hessian) and `Gamma` (minimum gain, not negative).
If no split clears the bar, the node becomes a leaf with the regularized optimal
weight `−G/(H+λ)`, shrunk by the learning rate. The gain of each split is recorded
on the node — that's what powers `Importance()`.

**Monotone constraints** (`Options.Monotone`) follow XGBoost's method. Every
node carries bounds `[lo, hi]` on its values, unbounded at the root. A
candidate split clamps both children's values `−G/(H+λ)` into the bounds and,
on a constrained feature, is refused when they go the wrong way; its gain is
the second-order loss reduction at the clamped values, `L(w) = G·w + ½(H+λ)·w²`
(which equals the formula above when nothing is clamped). A split on a feature
with constraint +1 gives the left child `[lo, mid]` and the right `[mid, hi]`,
where `mid` is halfway between the two children's values (−1 mirrors it);
other splits pass the bounds down unchanged; leaves are clamped. So at every
constrained split each leaf on the lower side is at most each leaf on the
upper side, which makes the tree, and the sum of trees, monotone in that
feature at every value; a missing value has no order and follows its default
direction. `Load` re-checks exactly that property per split from the stored
leaf values (a min and max per subtree, one reverse pass), so a model file
cannot claim constraints its trees break. An unconstrained fit takes the
original split search and leaf arithmetic, unchanged.

Each node also records two facts the why layer needs. Its **cover** (`c`) is the
hessian sum of the training rows that reached it, rounded to 6 significant
digits to keep the file small; `Explain` weights subtrees by it. **MissLearned**
(`ml`) says that at least one training row with the split feature missing reached
the node, so its default direction was learned rather than assumed; `Assess`
reads it. MissLearned is counted from the rows routed in the split loop, not
read off the histogram: a subtracted histogram can leave a tiny nonzero residue
in the missing bin when no missing row is there.

**Histogram subtraction.** On a split, only the *smaller* child's histogram is
built from its samples; the *larger* child's is derived by subtracting it from
the parent's (`large = parent − small`). Since the smaller child holds ≤ half the
samples, this roughly halves the histogram-building work per level. Node
histograms come from a small **arena** (a free-list of flat buffers) shared
across the whole forest, so subtraction reuses memory instead of allocating per
node. (Subtraction introduces floating-point drift versus a fresh build, which
can flip a near-tie split — accepted, as in the mainstream GBDT engines; fits
stay deterministic.)

## Boosting (`boost.go`)

The ensemble is additive. `raw[i]` holds sample `i`'s running score per class,
seeded with a constant base (label log-odds for binary; per-class log-frequency
for multiclass; the target mean for regression). Each round computes the loss
gradient/hessian at the current `raw`, fits one tree per class to those
gradients, and adds the tree's (shrunk) output back into `raw`. Logistic loss
gives `g = p − y`, `h = max(p(1−p), 1e-6)` (the floor keeps the hessian off zero
at the p≈0/1 extremes); softmax gives the per-class analogue; regression
(squared error) gives `g = pred − y`, `h = 1`. Optional row `Subsample` (seeded) adds stochastic
regularization. The whole loop is deterministic for a fixed `Seed`.

`FitWith`'s row weights multiply each row's gradient and hessian, so a node's
sums, its leaf value and `MinChildWeight` all count weighted rows, and the base
score is the weighted log-odds, class frequency or mean. Rows of weight 0 are
dropped from the rows that grow trees before the first round, so they shape
neither the base score, the subsample, nor the ranges; the bin edges still come
from every row. The unweighted path keeps its own arithmetic (the weighted
base score and hold-out loss are separate functions) because rewriting `s +=
d*d` as `s += w*(d*d)` would change where the compiler fuses a multiply-add,
and so the bits of every unweighted model.

Early stopping holds out `ValFraction` of the rows, chosen by a seeded shuffle,
before the first round. Held-out rows grow no tree and do not shape the base
score or the ranges (the bin edges come from every row); their running score
only measures held-out loss, and the fit keeps the trees up to the best round.
`FitGrouped` passes a group id per row, and `groupHoldout` then shuffles the
distinct groups and holds out each one that still fits within `ValFraction` of
the rows, stopping when it has exactly that many. The hold-out shares no group
with training, and at least half the rows always train. The ids are not saved;
`Provenance.ValGroups` records how many groups were held out. With weights, the
held-out loss is the weighted mean; the split itself ignores them, so a seed
holds out the same rows weighted or not.

## Model + inference (`model.go`)

A `Model` is pure data: the base scores and `Rounds[][]tree` (one tree per class
per round; one per round for binary), plus optional feature/class names.
`Predict` re-accumulates `base + Σ trees` and maps through sigmoid/softmax;
`PredictClass` returns the argmax. `Importance()` sums each feature's split gains
across the ensemble. Models serialize to indented JSON (`Save`/`Load`) — inspect
them, embed them, diff them across retrains.

A model also describes itself. `Ranges` holds each feature's training minimum,
maximum, seen and missing counts (±Inf bounds are written as the strings
`"+Inf"`/`"-Inf"`, since JSON has none). `Provenance` holds the row counts, the
fit's `Params`, an order-independent `DataHash` of the training rows (SHA-256 of
the sorted 64-bit row hashes and their count) and a **sketch**: the 256 smallest
distinct row hashes. `Save` writes a SHA-256 content `hash` of the compact JSON
(computed with the hash field empty), and `Load` refuses a file whose content no
longer matches it; `Sum` computes it without saving. All of these fields are
optional, so older models load and predict unchanged. An older binary refuses a
newer model that carries a field it does not know (`conformal` before 0.3.0,
`provenance.val_groups` before 0.4.0), because it drops the field and the hash
no longer matches. A model with monotone constraints or row weights is written
as format version 2 (others stay 1), so a binary from 0.5.0 or earlier refuses
it as too new, even with no hash, instead of scoring trees whose constraints it
cannot check.

`Fit` refuses non-finite parameters and Regression labels, and checks the
finished model: if any base score, leaf value, split threshold, gain or cover
is not finite, it returns an error instead of a model that could not be saved
or served. A split's gain squares a sum of gradients, so it overflows first,
once such a sum passes about 1e154 (large regression labels, or huge
weights); before 0.5.0 `Fit` checked only scores and leaves, and returned
such a model, which `Save` then refused.

## Why this prediction (`why.go`, `tune.go`, `provenance.go`)

Everything here reads the trees; nothing retrains or approximates. The decision
threshold is a raw-score **margin** throughout (class 1 when the log-odds is at
least the margin), so a cut tuned by `TuneCut` passes to `Sweep` and `Flips`
exactly; `Margin(cut)` converts a probability.

- **Assess** walks the path the input takes through every tree. A feature on
  the path outside its training range makes the input OutsideScope; a missing
  feature at a node without MissLearned makes it Unresolved; OutsideScope wins.
  Features the paths never read cannot matter, so they are not checked.
- **SHAP** is path-dependent TreeSHAP (Algorithm 2 of Lundberg et al.): one
  recursion over each tree carries, for the distinct features split on above
  the node, the share of cover that follows the path with the feature unknown
  and whether the input follows it, plus the weights of the feature subsets by
  size. At a leaf, each feature's Shapley weight is read off by unwinding it
  from those weights. A feature met twice on a path is unwound and re-added, so
  repeats count once. O(leaves × depth²) per tree.
  SHAP, partial dependence and counterfactuals walk a tree by recursion, so
  they refuse a tree more than 100,000 levels deep (one forward pass checks it
  once per call); `Fit` stops at 64, so only a crafted file has one.
- **Explain** is the path attribution of Saabas. One backward pass over a
  tree's node array gives every node's expected value (the cover-weighted mean
  of its children; children always follow their parent in the array). Each step
  of the input's path credits the split feature with the change in expected
  value. The bias plus the contributions equals the raw score, to float
  rounding.
- **Sweep** collects every threshold any tree uses on one feature. Between two
  adjacent thresholds every tree routes the input the same way, so scoring one
  point per interval `(lo, hi]`, plus the missing case, gives the output along
  that feature exactly. Neighbouring intervals with identical raw scores merge.
  Only the trees that split on the feature are walked again for each interval.
- **PartialDependence** is the same argument averaged over a set of rows. It does
  not predict once per regime and row. Each row is walked once through each tree
  carrying the stretch of the feature's thresholds that reaches the node: at a
  split on another feature it follows the row, at a split on the feature it
  narrows the stretch to the thresholds on each side, and at a leaf it adds the
  value to every regime in the stretch through a difference array. The cost is
  rows times trees whatever the number of regimes; a version that predicted once
  per regime took up to 2.4 s per feature on the sensors example model, where
  this takes 0.05 to 0.25 s for every feature (measured once, on a laptop). The
  leaf values are added in a different order from `predict`, so the means agree
  with it to about 1e-13, not bit for bit; the tests allow 1e-12.
- **Flips** sweeps each feature and reports the nearest interval each way whose
  class differs, whether making the feature missing changes it, and (for a
  missing value) every interval that would. It ranks by distance as a share of
  the training range. One feature at a time; `Counterfactuals` (below) searches
  two at once.
- **TuneCut** sorts the raw scores once and walks the cut down through every
  gap between distinct scores, the only places the counts change, keeping the
  best interval for the metric (f1, youden, accuracy, cost, precision floor);
  O(n log n), exact. `Calibration` bins probabilities and returns the Brier
  score.
- **Overlap** hashes each labelled row the same way as training and checks the
  rows whose hash falls at or below the sketch's largest entry against the
  sketch (every row, when training had fewer than 256 distinct rows): exact for
  those, and an unbiased sample of the rest, because hashes are uniform. It also compares the whole set's `DataHash`.

Cost, measured on a 50-feature, 300-round, depth-6 binary model: Assess about
7 µs and Explain about 80 µs a row; one Sweep about 0.3 ms; Flips, a Sweep per
feature, about 6 ms a row. A Sweep scores each interval by re-walking only the
trees that split on the feature; the other trees keep their leaf values for the
input, and every tree is still summed in order, so the scores are bit for bit
those of a whole-ensemble pass. Flips reads the trees once for all its
features. Prediction is unchanged at microseconds. SHAP, measured separately on the same shape of
model: 1.6 ms a row against Explain's 0.09 ms with a two-feature signal, and
3.4 ms against 0.12 ms with labels that depend on 20 features (fuller trees).

## Counterfactuals (`counterfactual.go`)

`Counterfactuals` finds the cheapest changes to at most two features that give
an input a different class. Cost is distance as a share of the training range,
times a per-feature weight. It is exact for the same reason Sweep is: for two
features, their thresholds cut the plane into a grid of cells, every tree
routes the input the same way inside a cell, and the cheapest point of a cell
is its corner nearest the input. So the candidate values per feature are one
per interval between thresholds: the top of the interval when moving down,
just above its bottom when moving up, clipped to the training range and the
rules.

- **Singles first.** For each feature, its moves in cost order, scoring only
  the trees that split on it against the rest of the score held fixed.
- **Pairs, cheapest lower bound first.** A pair is skipped when its cheapest
  cell already costs as much as the N-th answer so far, or as much as a change
  to either feature alone (that single is then the better answer). It is also
  skipped when `possible` rules it out: walking each involved tree with both
  features free over every value they could reach within the cost bound gives
  the smallest and largest leaf. If the summed range, widened by a rounding
  slack, cannot change the class, no cell can. The pairs are made one at a
  time, in that order, from a heap. The list of all pairs is never built, and
  once the budget is spent or the bound rules out the rest, none are made.
- **The grid in one pass.** Each tree is constant on rectangles cut by its own
  thresholds on the two features: (t_f+1)(t_g+1) of them for t_f and t_g
  distinct thresholds on each, at most about 4^(depth-1) for a full tree. A tree walk per
  rectangle adds its value into a 2D difference array over the moves sorted by
  value, and one prefix sum gives the raw score of every cell. A scan then
  keeps the cells under the cost bound that reach the class (or lie within
  rounding of it), and confirms them cheapest first, stopping at the first
  with an acceptable status. Each tree's thresholds per feature are sorted
  once per call, and the grid's buffers are reused across pairs.
- **Exact against Predict.** A score assembled from parts can round
  differently from a full pass. Any cell that looks like an answer, or lies
  within the slack of the decision, is scored again with the whole ensemble.

Work is counted in changed inputs scored (a pair's grid counts one per cell)
and capped by `MaxEval` (100,000,000); `Complete` says whether the search ran
to the end within the cap. The pair walk has its own cap, 16,777,216 pairs
visited, kept apart from that count; reaching it also gives `Complete` false.
So does a pair whose grid is too big to build (classes times (I+1)(J+1) over
16,777,216 floats, so a model with thousands of classes): that pair is left out
and the answers found are unchanged.
Measured on 50-feature, 300-round, depth-6 binary models: with two
features carrying the signal, 88 ms a row; with twenty, 0.17 s a row on
average and 0.25 s at worst. On 5-class, 40-feature models: 100 trees of
depth 6, 0.33 s a row; 300 trees of depth 8, 1.2 s a row, and 5 s on harder
data (50 million cells). Every search completed. The connectors take
`max_eval` to bound a request.

## Conformal sets (`conformal.go`)

`Calibrate` scores held-out labelled rows (`1 - P(true class)`, or
`|y - prediction|` for Regression), and keeps the `ceil((n+1)(1-alpha))`-th
smallest score as the threshold: one over all rows (marginal) or one per class
from that class's rows (class, the default in the CLI and connectors). The rank
is computed in floating point with a relative nudge downward, so a product like
`90.00000000000001` does not round up; a test checks it against integer
arithmetic. Too few rows for the level gives a threshold marked `all`.
`Calibrate` returns the calibration without touching the model; storing it in
`Model.Conformal` makes `PredictSet`, `PredictInterval` and `Coverage` work.
It is saved with the model, covered by the hash, and checked by `Load`:
alpha in (0,1), the threshold count against mode and classes, each `q` in
range (0 to 1 for a classifier, at least 0 for Regression), and no negative row
counts. `Load` also refuses a Multiclass model with fewer than two classes,
which would be scored as Binary, a version below 1 (or none), a `num_feature`
above 2^24, a `num_class` above 10000, a feature or class name over 1024 bytes,
a feature whose split gains sum past the float range, and any data after the
model but white space. `Save` refuses a version below 1 or a name over 1024
bytes, and `Fit` more than 2^24 features or 10000 classes, or gains that sum
past the float range, so neither writes a file `Load` refuses. Labels are checked as class indices in
floating point before any conversion to int, because converting NaN, an
infinity or a value past int's range gives a different int on amd64 than on
arm64.
A set costs one `Predict`, so it is as cheap as a prediction.

## Charts (`pkg/viz`)

`pkg/viz` draws four row charts: an `Explanation` as a waterfall, a `SweepResult` as a
step chart, a model's splits as a per-feature split map, and one row's route
through one tree; and five model-wide pieces: a model card, the share of split
gain per feature as ranked bars, a table of training ranges, the mean
absolute Shapley value of each feature over a set of rows, and the average
output as a feature varies over those rows (`SplitMap` with no row is the
model's cuts). Only the last two need rows. It reads only exported types
and recomputes nothing, so a chart cannot disagree with `why` or `sweep`, which
call the same library functions; `grove viz` is a thin caller. `Waterfall`
rechecks the identity the library promises (bias plus contributions equals the
score) and refuses a chart that would not chain.

A chart is an inline SVG built by hand with the standard library, followed by the
same numbers as a table. Every string that came from a model or a CSV header is
escaped, and the page carries a Content-Security-Policy of `default-src 'none';
style-src 'unsafe-inline'`, so even a missed escape could not run script or fetch
anything. Colours are CSS custom properties, once, with a dark scheme: the two
polarities are the palette's blue and red, and a multiclass sweep uses its
categorical slots in class order, so a class keeps its colour. A class past the
eighth is drawn neutral, never a generated hue.

[docs/viz/](viz/README.md) is the reader's guide to the four charts, with example
pages. The trees reach `pkg/viz` through `Model.TreeNodes` and `Model.TreePath`
(`trees.go`): a copy of a tree's nodes and the indices a row passes through. The
path is routed by separate code from `predict`, which stays untouched because it
is the scoring hot path; a test pins them together on every tree of binary,
multiclass and regression models, with missing values and with rows exactly on
every threshold, where `<=` and `<` disagree. The tree chart draws only the
row's path with the branch not taken summarised beside each step, so it stays
the same size for any tree, and it refuses nodes that loop or point outside
the tree. The split map's stems sum to `Importance()`, which a test checks. The
importance bars are `Importance()` over its sum, the Shapley bars average
`SHAP` over the rows after checking each row's bias and contributions add up to
its score, the dependence steps are `Model.PartialDependence` (the chart's tests
fit the drawn pixels back to the library's means and thresholds, and a test
checks each mean against a loop over `Predict`), and the split counts in their table
are counted from `TreeNodes`; nothing is recomputed from the data. `grove viz` draws
the model-wide page when it is given no row, from the model file alone.

The tests check the drawing against the data it came from, not just that it
renders: each bar's start is the previous bar's end, pixel position is linear in
the value, a sweep's marker sits inside the regime that holds the row's value,
a split map's stems sum to the feature's importance, the importance bars are the
model's importances in falling order, the leaves of a row's paths
sum to its raw score, and the SVG parses as XML.

## Connectors (`pkg/serve`, `pkg/mcp`)

`serve.Server` holds one current model and its content hash under a read-write
lock. The hash is computed once, before a model becomes current (or taken from
the file `Load` just verified), because the model never changes afterwards. A
`/train` or `/calibrate` is checked in full (rows, labels, parameters, save
name) before the swap, so a refused one leaves the current model in place; a
save that fails on disk after the swap says the new model is current. Every request takes one
snapshot of the model and works on it, so a concurrent `/train` or `/load`
cannot tear a reply.

One method per operation (`Train`, `Predict`, `Why`, `Sweep`, `Counterfactual`, `Tune`,
`Calibrate`, `Coverage`, `Save`, `Load`, `Info`) backs both transports: an HTTP mux, also served on a unix socket,
and the MCP stdio server, which binds each tool's JSON arguments to the same
request types. The MCP bind is strict: an unknown field, in the arguments or in
`params`, or data after them, is a tool error that names it. A test keeps the
`grove_train` `params` schema in step with the fields of `grove.Params`. The wire types carry what JSON cannot:

- `Matrix` / `Row` decode a feature `null` as a missing value (NaN); plain
  `[]float64` would read it as 0, silently. A body without `null` decodes on the
  fast path.
- `Labels` refuse a `null`: a label cannot be missing.
- `Weights`, `Groups` and `Constraints` refuse a `null` element too: every row
  needs a weight and a group, and every feature a constraint. A `null` for the
  whole array means it was not given.
- A body is decoded strictly: a field the request does not have, such as a
  misspelt `Rounds` in `params`, and any data after the JSON value, are a 400
  that says so.
- `Num` writes NaN as `null` and ±Inf as `"+Inf"` / `"-Inf"`, for missing values
  and the open ends of regimes and cut intervals.

`Calibrate` is the one operation that changes the current model without
retraining. It copies the model struct (the trees are shared, never written),
sets the calibration, hashes the copy, and installs it only if the current
model is still the one it calibrated; otherwise it fails with a 409 and the
newer model stays. An empty conformal set goes out as `[]`, never `null`.

A reply that still cannot be encoded is a 500 (HTTP) or a tool error (MCP),
never an empty success. Errors map to 400 when the request must change and 409
when the server's state is the problem: no model, `/predict` asking to assess a
model without ranges, a set asked of an uncalibrated model;
`/why` on an older model answers what it can and lists the rest in `notes`.
`/why` costs a Sweep per feature per row, so a request is limited to
10000 / features rows, rows × nodes × depth to 10000000, rows × (distinct
thresholds + features) × trees to 500000000 for its flips, and rows × classes
to 600000; `/sweep` is limited to 500000000 (the feature's distinct thresholds
+ 1) × trees and 600000 regimes × classes. `/predict` with `assess` is the bulk
path. `/train` and `/predict` have size limits too (300000 trees, 2000000 and
600000 rows × classes, and 2000000 tree nodes for `/train`), and limits on
their cost:
4000000000 rows × features × trees × depth for `/train`, 800000000
rows × trees × depth for `/predict` and for `/tune`, `/calibrate` and
`/coverage`, which score every row. The HTTP server
has no authentication: keep it on loopback or a unix socket, or behind a proxy.
It gives a client 10 seconds to send its request headers and a minute to send
its body (a 408 after that), then no deadline: the work a request asks for can
run as long as it needs (`/train` and `/tune` take minutes). A refused body is
not read to its end: the reply closes the connection. A kept-alive connection with no next request is closed after 2 minutes. The MCP loop reads one message per line, capped at 32 MiB like the
HTTP body. A bad line (invalid JSON, a batch, not a request, or over the cap)
gets a JSON-RPC error and the loop goes on, so it never ends the session or
drops the model; only a failed read or write ends it. The loop also recovers a
panic in a tool into an internal-error response so one bad call cannot end the
session; the fuzz target treats such a response as a failure.

## Parallel histogram building

For a large node (≥2048 samples) on a wide feature set (≥16 features), the
histogram *fill* fans out across `GOMAXPROCS` workers — each owns a disjoint
stripe of features, and therefore a disjoint index range of the flat histogram,
so the workers write in parallel with no lock and no race (`go test -race`). The
result is independent of worker count, so the fit stays deterministic. Narrow
fits and small (deep) nodes stay serial and never pay the goroutine tax. With
histogram subtraction already halving the fill work, the parallel path is a
smaller additional win on top.

## Trade-offs

- **Depth-first, exact histograms with subtraction.** O(n·d·depth) per tree,
  halved per level by parent−sibling subtraction. Fine for in-memory corpora; a
  persistent worker pool (to cut per-node goroutine spawns) is the next lever.
- **`float64` throughout.** Accuracy and simplicity over the memory/speed of
  `float32`.
- **Missing values (NaN)** get their own bin per feature, additional to the
  regular quantile bins, and a learned default direction per split (the side
  that maximized gain during training), so a missing feature at predict time
  routes deterministically. `MaxBins` is capped at 255 so the regular bins plus
  the one missing bin (≤256 total) still fit within a `uint8` index. Clean data
  is unaffected — the missing bin is empty, so splits are identical to having
  no missing bin.
- **Single-machine, in-memory.** No distribution, no out-of-core. Deliberate: the
  target is inline scoring and modest corpora, not leaderboard scale.
- **Self-describing models cost size and a little fit time.** Covers,
  MissLearned flags, ranges, provenance and the hash make a saved model 27–47%
  larger (more for deep trees) and `Fit` 1–3% slower; prediction is unchanged.
- **Shapley by default, Saabas on request.** `SHAP` divides credit fairly for
  about 15 to 30 times the cost of `Explain`, which is still small beside the
  flips `why` computes for each row (milliseconds against tens of
  milliseconds). `Explain` is exact, additive and cheaper, but a feature split
  near the root can be credited with effects it shares with features below it;
  it stays available as `-method saabas`. It is path-dependent
  (unknown features follow the training cover), not interventional, which
  would need background data and cost more again.
- **Two features, not more.** Counterfactuals are exact over one or two
  features, because a pair's grid of cells is small enough to score whole. The
  smallest change across three or more is a much harder search (MILP or SAT
  territory for an ensemble) and is not attempted. The cost is a share of each
  feature's range: plain and explainable, but a long-tailed feature looks
  cheap to move unless it gets a weight.
- **Evidence and guarantees are separate tools.** Assess says whether training
  data supports an input (inside the range, missing values learned); it
  promises nothing statistical. Conformal sets promise coverage, but only for
  rows exchangeable with the calibration rows, and only on average over rows:
  a drifted feed or a hard subgroup can be covered less. Neither replaces the
  other.
- **Split conformal, not full or cross conformal.** One calibration set gives
  the promise for the price of holding those rows out of training. Cross
  conformal would reuse every row at the cost of refitting K models and a
  weaker guarantee; it is not offered.

## Scale

grove is single-machine and in-memory, everything `float64`. The footprint is
dominated by the feature matrix: `X` = `8·n·d` bytes, plus the binned copy `n·d`
(uint8), plus `~8·n·K` for running scores and gradients — roughly **~9·n·d
bytes**. The node-histogram arena is a fixed handful of buffers sized to Σnb (per-
feature bins), independent of `n`. Fit time ≈ `rounds·K·n·d·depth`, halved per
level by histogram subtraction.

| Tier | Size | Footprint | Fit |
|---|---|---|---|
| **Comfortable** | ≤ ~1M rows × ~50–100 feat (n·d ≲ 10⁸) | ≲ 1 GB | seconds–a minute |
| **Large** (where float32 would help) | ~1M–10M rows × 100+ feat (n·d ≳ 10⁸) | ~1–40 GB, dominated by float64 `X` | minutes; strains RAM |
| **Beyond grove** | > ~10M rows / tens of GB | exceeds RAM | out-of-core / distributed (XGBoost/LightGBM) |

So `float32` (halving `X`) and an out-of-core/mmap loader only start paying off
past **~1M rows or ~10⁸ feature-cells / a few GB**. Both are on the roadmap.
