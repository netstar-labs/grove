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
e, _   := m.Explain(x, class)       // raw score = e.Bias + sum of e.Contribs[i].Delta, to float rounding
s, _   := m.Sweep(x, f, margin)     // exact output along feature f, other features fixed
fl, _  := m.Flips(x, margin)        // nearest single-feature change that changes the class, per feature
res, _ := grove.TuneCut(raw, y, grove.Metric{Kind: "f1"}) // exact best Binary cut; res.Margin feeds Sweep/Flips
bins, brier, _ := grove.Calibration(prob, y, 10)
o, _   := m.Overlap(X, y)           // is this labelled set the training data, or how much of it is?
sum, _ := m.Sum()                   // content hash
```

`margin` is the Binary decision threshold on the raw score (class 1 when
raw >= margin); 0 is P(class 1) >= 0.5, what `PredictClass` uses, and
`grove.Margin(cut)` converts a probability cut. The CLI (`why`, `sweep`,
`tune`, `info`) and the connectors (`/why`, `/sweep`, `/tune`, `/model`, and
the MCP tools) expose the same tools.

### Params

| Field | Default | Meaning |
|---|---|---|
| `Objective` | `Binary` | `Binary` (logistic), `Multiclass` (softmax), or `Regression` (squared error) |
| `NumClass` | — | number of classes (Multiclass only) |
| `Rounds` | 100 | boosting rounds (Binary: 1 tree/round; Multiclass: `NumClass`/round) |
| `LearningRate` | 0.1 | shrinkage per tree |
| `MaxDepth` | 6 | max tree depth |
| `MaxBins` | 255 | regular histogram bins per feature (2..255); one additional bin (beyond `MaxBins`) always holds missing values — the 255 cap keeps regular+missing within a `uint8` index |
| `Lambda` | 1 | L2 regularization on leaf weights (0 → the default 1; pass a negative value for none) |
| `Gamma` | 0 | minimum gain to split |
| `MinChildWeight` | 1 | minimum summed hessian in a child |
| `Subsample` | 1 | row fraction sampled per tree |
| `ValFraction` | 0 | rows held out for early-stopping validation (auto 0.1 when `EarlyStop` set; capped 0.5) |
| `EarlyStop` | 0 | stop after this many rounds with no held-out loss improvement (log-loss, or MSE for regression), then keep the best round (0 = off) |
| `Seed` | 1 | RNG seed (subsampling + val split); a fit is reproducible for a fixed seed |

Unset (zero) fields are filled with the defaults above, so `grove.Fit(X, y,
grove.Params{Objective: grove.Binary})` is valid.

`Fit` refuses, with an error, a NaN or infinite `LearningRate`, `Lambda`,
`Gamma`, `MinChildWeight`, `Subsample` or `ValFraction`; a Regression label
that is NaN or infinite; and a fit whose scores overflow (finite labels near
±1e308; rescale them). A model it returns is always finite, so it can be saved
and served.

## CLI (`app/grove`)

The CLI operates on any CSV feature matrix with a header row. Non-feature columns
(an id, a leaky score) are dropped with `-ignore`; every remaining column must be
numeric, and `-target` names the label column.

```sh
# train — auto-selects binary (2 classes) or multiclass (>2)
grove train -in data.csv -target type -ignore source,rule_score -out model.json \
    -rounds 200 -depth 5 -lr 0.1 -subsample 0.8 -seed 1

# predict — emits source,predicted,probability as CSV
grove predict -model model.json -in data.csv

# eval — accuracy, log loss, per-class precision/recall/F1 + macro-F1, and the
# actual→predicted confusion, against a labelled column
grove eval -model model.json -in data.csv -target type

# info — content hash (verified), training provenance, per-feature training range and gain
grove info -model model.json

# why — per row: prediction, whether the model can speak to it, what drove it,
# and the nearest single-feature change that flips it (empty cell = missing)
grove why -model model.json -in rows.csv [-row N | -source S] [-cut 0.5 | -margin m] [-top 8]

# sweep — the exact output along one feature for one row, every regime listed
grove sweep -model model.json -in rows.csv -row N -feature name [-cut 0.5 | -margin m]

# tune — exact best Binary cut on labelled rows (f1, youden, accuracy, cost,
# precision), the counts at it and at 0.5, a calibration table, and an
# in-sample warning when the rows overlap the training data
grove tune -model model.json -in heldout.csv -target type [-metric f1] \
    [-fp-cost 1 -fn-cost 1] [-min-precision 0.95]

grove version
```

`eval` and `tune` print an in-sample warning when the rows they score are, or
partly are, the training rows. `predict -assess` adds a `status` column.

### train flags

| Flag | Default | Meaning |
|---|---|---|
| `-in` | — | input CSV with a header (required) |
| `-target` | — | label column name (required) |
| `-ignore` | `source,rule_score` | comma list of columns to drop before training |
| `-out` | `model.json` | model output path |
| `-rounds` / `-depth` / `-lr` | 100 / 6 / 0.1 | boosting rounds / max depth / learning rate |
| `-subsample` / `-seed` | 1.0 / 1 | row subsample fraction / RNG seed |
| `-earlystop` / `-valfrac` | 0 / 0.1 | stop after N rounds w/o val-loss gain (0=off) / hold-out fraction |

`predict`, `eval`, `why`, `sweep` and `tune` align input columns to the model's
stored feature names by name, so column order in the input need not match
training. `train`, `predict`, `eval` and `tune` refuse empty or non-numeric
cells; `why` and `sweep` read an empty cell as a missing value.

## Model format

A model is JSON: `version`, `objective`, `num_class`, `num_feature`, `base` (per-class
scores), `learning_rate`, `rounds` (a list of rounds, each a list of trees; a
tree is a flat `nodes` array), and optional `feature_names` / `classes`. It is
inspectable and diffable — a retrain's changes show up in a `git diff`.

Models trained by this version also carry:

| Field | What it is | Used by |
|---|---|---|
| node `c` | the node's training cover (summed hessian, 6 significant digits) | `Explain` |
| node `ml` | missing values reached this node in training, so its `dl` direction was learned | `Assess` |
| `ranges` | per feature: training `lo`, `hi`, `seen`, `missing` | `Assess`, `Flips`, `info` |
| `provenance` | rows, training rows, `data_hash` (order-independent fingerprint of the training rows), `sketch` (256 smallest row hashes), `params` | `Overlap`, `info` |
| `hash` | SHA-256 of the compact JSON with `hash` empty; written by `Save`, checked by `Load` | `Load`, `info` |

All of them are optional: an older model loads and predicts as before, and the
tools that need a field return `ErrNoCover`, `ErrNoSchema` or `ErrNoProvenance`
until it is retrained. They make a saved model roughly a third larger (27% to
47% measured, more for deep trees). The format
version stays 1, because older binaries ignore the fields and predict the same.

## Connectors (`serve` / `mcp`)

One model server, three transports over the same core. Full walkthrough in
[howto.md](howto.md#8-connectors--http--unix--mcp).

```sh
grove serve -http :8080 -unix /run/grove.sock -dir models   # HTTP and/or unix
grove mcp   -dir models                                     # MCP stdio (AI agents)
```

HTTP endpoints (the unix socket serves the same mux):

| Method + path | Body / query | Returns |
|---|---|---|
| `POST /train` | `{params, features, labels, feature_names?, classes?, save?}` | model summary, importance, hash |
| `POST /predict` | `{features:[[...]], assess?}` | `{classes,labels,probabilities}` or `{values}` (regression); with `assess`, `status` per row |
| `POST /why` | `{features:[[...]], margin? \| cut?}`; at most 10000 / features rows | per row: prediction, `status` + `issues`, `explanation`, `flips`; `notes` for any part an older model cannot do |
| `POST /sweep` | `{row:[...], feature \| feature_name, margin? \| cut?}` | every regime of the feature, and the row's own (`current`) |
| `POST /tune` | `{features, labels, metric?, fp_cost?, fn_cost?, min_precision?, bins?}` | `best` cut and exact `margin`, counts, `at_half`, `calibration`, `brier`, `overlap` (or `overlap_note` for an older model) |
| `POST /save?name=` | — | `{saved}` |
| `POST /load?name=` | — | model metadata (reloads from disk) |
| `GET /model` | — | current model metadata: also `hash`, `ranges`, `provenance` |

`params` mirrors the `Params` struct (fields by name, e.g. `MaxDepth`; an
unknown field is ignored). Model names must be plain base names — no path
separators. A missing feature value is sent as `null` in any `features` or
`row`; a label can never be missing, and a `null` label is a 400. Replies write
a missing value as `null` and an open end of a range as `"+Inf"` / `"-Inf"`.
`margin` / `cut` is the Binary decision threshold (`cut` in (0,1), or 0 for the
0.5 default; give one, not both). Status codes:

| Code | When |
|---|---|
| 400 | the request must change: bad JSON, a short row, a null label, an unknown feature, both `margin` and `cut`, too many rows for `/why`, a fit that cannot be trained |
| 404 | `/load` of a name with no saved model |
| 405 | the wrong method for the path |
| 409 | no model is loaded; or `/predict` with `assess` on a model saved before grove recorded ranges (retry without `assess`) |
| 500 | a reply that cannot be encoded; a bug, never a 200 with an empty body |

A model saved before the why tools still works with `/why` (its `notes` say
what it cannot do), `/sweep` and `/tune` (an `overlap_note` instead of
`overlap`). A failed `/train` leaves the current model in place. See
[why.md](why.md) for what each why tool answers. MCP exposes the same operations
as tools `grove_train` / `grove_predict` / `grove_save` / `grove_load` /
`grove_model_info` / `grove_why` / `grove_sweep` / `grove_tune`.

## Building

```sh
GOWORK=off go build ./...          # standalone (grove has no workspace siblings)
GOWORK=off go test ./...           # unit tests + validation
build/test                         # full gauntlet: fmt, vet, race, fuzz (library, CLI, connectors), harness
build/grove                        # cross-compile + package the CLI (build/install/)
build/grove user@host              # also scp + install on a host
```
