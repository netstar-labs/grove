# grove — how to use it, step by step

A tour of every path: the library (binary, multiclass, regression, importance,
save/load, batch, missing values, early stopping, row weights), the CLI over
CSV, and the HTTP / unix / MCP connectors. Every CLI/curl snippet runs as
shown; the library snippets are illustrative fragments (`X`, `y`, `x` aren't
defined inline) — see `example/` for complete, runnable versions. Build
standalone with `GOWORK=off`.

## 1. Library — binary classification

```go
import "github.com/netstar-labs/grove"

// X: row-major n×d; y: 0/1.
m, err := grove.Fit(X, y, grove.Params{
    Objective: grove.Binary, Rounds: 200, MaxDepth: 4, LearningRate: 0.1,
})
p     := m.Predict(x)[0]    // P(class = 1)
class := m.PredictClass(x)  // 0 or 1
imp   := m.Importance()     // per-feature total split gain
```

## 2. Multiclass

```go
// y: class indices in [0, NumClass).
m, _ := grove.Fit(X, y, grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 200, MaxDepth: 4})
dist  := m.Predict(x)      // length-3 probability distribution
class := m.PredictClass(x) // argmax
```

## 3. Regression

```go
// y: continuous.
m, _ := grove.Fit(X, y, grove.Params{Objective: grove.Regression, Rounds: 300, MaxDepth: 4, EarlyStop: 20})
v := m.PredictValue(x)     // the predicted value
```

## 4. Early stopping

```go
// Hold out 20% for validation; stop after 15 rounds with no held-out
// improvement, then keep the best round.
m, _ := grove.Fit(X, y, grove.Params{
    Objective: grove.Binary, Rounds: 1000, MaxDepth: 4,
    EarlyStop: 15, ValFraction: 0.2,
})
// m.TreeCount() is well below 1000 — it found its own length.
```

When rows come in groups (a customer's orders, a card's purchases), a random
hold-out shares groups with training. If the features identify a group (a
customer's fixed attributes, a card's age and limit), early stopping keeps
adding trees that recognize the groups it has seen, and stops late. Hold out
whole groups instead:

```go
// groups[i] names row i's customer, as any int
m, _ := grove.FitGrouped(X, y, groups, grove.Params{
    Objective: grove.Binary, Rounds: 1000, MaxDepth: 4,
    EarlyStop: 15, ValFraction: 0.2,
})
// m.Provenance.ValGroups: how many customers the hold-out took
```

Over HTTP and MCP, send `groups` beside `params` in the train request. On the
CLI, `-valgroup customer` names the column
([example/data/fraud](../example/data/fraud/README.md#4-how-many-rounds-the-knobs-and-a-trap-in-early-stopping)).

## 5. Row weights and monotone constraints

When a row stands for more than one (you kept one common-class row in five to
train faster) or matters more, weigh it:

```go
// w[i] is how many rows row i counts as: 5 for a kept honest purchase, 1 for a fraud
m, _ := grove.FitWith(X, y, grove.Options{
    Params:  grove.Params{Objective: grove.Binary, Rounds: 50, MaxDepth: 4},
    Weights: w,
})
// m.Provenance.Weighted is true; weight 0 leaves a row out of training
```

`Options` also takes `Groups`, so grouped early stopping and weights combine.
Weights are not rescaled, and `MinChildWeight` counts weighted hessian, so keep
them near 1 on average. A cost known when a row is scored, such as a
purchase's amount, belongs in the decision (rank by P × amount), not in the
weights. The provenance fingerprints every row given, weight 0 included, so
`Overlap` counts a zero-weight row as training data. Over HTTP and MCP, send
`weights` beside `params`; on the CLI,
`-rowweight share` names the column
([example/data/fraud](../example/data/fraud/README.md#7-weights-rows-that-stand-for-more-than-one)).

When you know a feature's direction, make the model keep it:

```go
// risk may only fall with savings (feature 0) and only rise with debt (feature 1)
m, _ := grove.FitWith(X, y, grove.Options{
    Params:   grove.Params{Objective: grove.Binary, Rounds: 100, MaxDepth: 3},
    Monotone: []int{-1, 1, 0}, // one per feature: 1 rising, -1 falling, 0 free
})
// m.Monotone records it; Load checks every tree keeps it
```

The prediction then moves only one way with that feature, everything else
held, at every value; `Sweep` shows it moving one way, so advice from
`Counterfactuals` moves a constrained feature only the way that helps. Binary and Regression only. Over HTTP and MCP, send `monotone`
beside `params`; on the CLI, `-increasing savings_k -decreasing debt_ratio`
([example/data/loan](../example/data/loan/README.md#12-a-monotone-model)).

## 6. Missing values

A `NaN` feature is fine — it gets its own bin and a learned default direction:

```go
import "math"
X[i][3] = math.NaN()       // "missing" — no need to impute
m, _ := grove.Fit(X, y, grove.Params{Objective: grove.Binary, Rounds: 100})
// A NaN feature at predict time follows the split's learned direction.
```

## 7. Save, load, batch score

```go
var buf bytes.Buffer
m.Save(&buf)                       // indented, diffable JSON (versioned, validated on load)
m2, _ := grove.Load(&buf)          // rejects corrupt/hostile models

classes := m2.PredictClassBatch(X) // []int over many rows
probs   := m2.PredictBatch(X)      // [][]float64
```

Set human labels so predictions read back by name:

```go
m.FeatureNames = []string{"url_count", "has_form", "wallet"}
m.Classes = []string{"bulk", "phish", "scam"}
```

Runnable: [`example/embed`](../example/embed), [`example/roundtrip`](../example/roundtrip),
[`example/validate`](../example/validate).

## 8. CLI over CSV

Any CSV with a header; non-feature columns are dropped with `-ignore`. A name
you give it that is not in the header is an error.

```sh
# data.csv:  id,f0,f1,f2,label
grove train   -in data.csv -target label -ignore id -out model.json \
    -rounds 200 -depth 5 -earlystop 12
grove predict -model model.json -in data.csv          # source,predicted,probability
grove eval    -model model.json -in data.csv -target label
#   accuracy, log loss, per-class precision/recall/F1, macro-F1, confusion
grove viz     -model model.json -in data.csv -row 3 -o row3.html   # one row, drawn (step 10)
grove viz     -model model.json -in data.csv -o model.html         # the model, drawn (step 10)
```

## 9. Connectors — HTTP / unix / MCP

One model server; three transports over the same core.

### HTTP (or unix socket)

```sh
grove serve -http 127.0.0.1:8080 -dir models   # loopback by default; add -unix /run/grove.sock too
```

> The server has **no authentication**. It defaults to loopback; keep it on
> loopback or a unix socket, or front it with a proxy that authenticates before
> exposing it (`-http :8080` binds all interfaces).
>
> On a shared host, use `127.0.0.1` in client URLs, not `localhost`, or use `-unix`
> with the socket in a directory only you can open (0700).

```sh
# receive raw data → train → save
curl -s 127.0.0.1:8080/train -d '{
  "params": {"Objective":"multiclass","NumClass":3,"Rounds":120,"MaxDepth":4},
  "features": [[0.1,0.5],[0.9,0.2], ...],
  "labels":   [0,2, ...],
  "classes":  ["low","mid","high"],
  "save":     "demo"
}'
# → {"objective":"multiclass","num_class":3,"trees":360,"classes":[...],"importance":[...],"hash":"f202...","saved":"demo"}

# reload into any server (survives a restart) and score
curl -s -XPOST '127.0.0.1:8080/load?name=demo'
curl -s 127.0.0.1:8080/predict -d '{"features":[[0.9,0.2]]}'
# → {"classes":[2],"labels":["high"],"probabilities":[[...]]}

curl -s 127.0.0.1:8080/model     # metadata: objective, classes, trees, importance, hash, ranges, provenance
```

A missing feature value is `null`, in training rows and in rows to score.
Without it there is no way to send one: JSON has no NaN. A label cannot be
missing: a `null` label is refused with a 400, not read as 0.

Why a row scored as it did (a binary model over `age`, `ips`, classes
`["benign","bad"]`; [why.md](why.md) explains each part). The replies below
are from an illustrative model that is not shipped, so expect their shape,
not their numbers; [example/data/latency](../example/data/latency/README.md)
is a full HTTP session on shipped data:

```sh
curl -s 127.0.0.1:8080/predict -d '{"features":[[50,30],[5000,30],[50,null]],"assess":true}'
# → {..., "status":["determined","outsideScope","determined"]}

curl -s 127.0.0.1:8080/why -d '{"features":[[50,null]],"method":"saabas"}'
# → {"rows":[{"class":0,"label":"benign","probabilities":[0.2416],"status":"determined",
#     "explanation":{"method":"saabas","class":0,"raw":-1.1437,"bias":-2.4331,
#       "contribs":[{"feature":0,"name":"age","value":50,"delta":2.9956},
#                   {"feature":1,"name":"ips","value":null,"delta":-1.7061}]},
#     "flips":[{"name":"age","value":50,"down":{"lo":41.5,"hi":46.5,"to":1,"label":"bad",...},
#               "missing":1,"missing_label":"bad","distance":0.0035,...},
#              {"name":"ips","value":null,"fills":[{"lo":20.5,"hi":"+Inf","to":1,"label":"bad",...}],
#               "distance":null,...}]}]}

# without "method", the default: the same row as Shapley values (TreeSHAP), same bias and total, a fair split
curl -s 127.0.0.1:8080/why -d '{"features":[[50,null]]}'
# → "explanation":{"method":"shap", the same raw and bias, each delta a Shapley value}

curl -s 127.0.0.1:8080/sweep -d '{"row":[50,30],"feature_name":"ips"}'
# → {"feature":1,"name":"ips","value":30,"current":9,
#    "regimes":[{"lo":"-Inf","hi":4.5,"class":0,...}, ..., {"lo":21.5,"hi":"+Inf","class":1,...},
#               {"lo":null,"hi":null,"missing":true,"class":0,...}]}

# the cheapest changes, to one or two features, that change the class
curl -s 127.0.0.1:8080/counterfactual -d '{"row":[50,30]}'
# → {"class":1,"label":"bad","found":[
#     {"changes":[{"feature":0,"name":"age","from":50,"to":100.50000000000001,"lo":100.5,"hi":108.5}],
#      "class":0,"label":"benign","score":0.0188,"cost":0.0506,"status":"determined"},
#     {"changes":[{"feature":1,"name":"ips","from":30,"to":20.5,"lo":17.5,"hi":20.5}],
#      "class":0,"label":"benign","score":0.0256,"cost":0.1939,"status":"determined"}],
#    "complete":true,"evaluated":1053}
curl -s 127.0.0.1:8080/counterfactual -d '{"row":[50,30],"rules":{"age":{"fixed":true}}}'
# → only the ips change; "evaluated":6

curl -s 127.0.0.1:8080/tune -d '{"features":[...held-out rows...],"labels":[...],"metric":"f1"}'
# → {"overlap":{"same_data":false,"rows":600,"sampled":86,"found":8,...},
#    "best":{"metric":"f1","cut":0.5578,"margin":0.2323,"margin_lo":-1.8226,"margin_hi":2.2872,
#            "cut_exact":true,"value":0.8364,"confusion":{"tp":46,"fp":0,"tn":536,"fn":18,...}},
#    "at_half":{...}, "brier":0.0292, "calibration":[...]}

# then decide at the tuned cut, exactly
curl -s 127.0.0.1:8080/why -d '{"features":[[50,null]],"margin":0.2323055764813753}'

# conformal sets: calibrate on held-out rows (not training, not test), check on others
curl -s 127.0.0.1:8080/calibrate -d '{"features":[...calibration rows...],"labels":[...],"alpha":0.1}'
# → {"calibration":{"alpha":0.1,"mode":"class","rows":1500,"data_hash":"d013...",
#      "thresholds":[{"n":1362,"q":0.0493},{"n":138,"q":0.9835}]},
#    "min_rows":9,"hash":"7d01...","previous_hash":"0f8c...","overlap":{...}}
curl -s 127.0.0.1:8080/coverage -d '{"features":[...test rows...],"labels":[...]}'
# → {"alpha":0.1,"mode":"class","rows":1500,"covered":1362,"coverage":0.908,
#    "per_class":[{"label":"benign","rows":1378,"coverage":0.9049,"alone":199,"right":192,...},
#                 {"label":"bad","rows":122,"coverage":0.9426,"alone":226,"right":95,...}],
#    "empty":0,"single":425,"multi":1075,"mean_size":1.7167,"calibration_rows":false,...}
curl -s 127.0.0.1:8080/predict -d '{"features":[[50,30],[700,3]],"set":true}'
# → {..., "probabilities":[[0.9801],[0.0210]], "sets":[[1],[0,1]], "set_labels":[["bad"],["benign","bad"]]}
```

`margin` is the binary decision threshold on the log-odds; `cut` is the same as
a probability in (0,1) (give one, not both; neither, or `cut` 0, means 0.5).
Pass `tune`'s `margin` rather than its rounded `cut`; `best.cut_exact` says
whether the cut would do. Pin the model's `hash` next to any cut you keep: a
retrained model needs a new one. `/calibrate` changes the hash but not the
scores. In the reply above, "bad" is in a row's set whenever P(bad) is at least
1 − 0.9835 = 0.0165: the 3% label noise puts some "bad" labels on benign-looking
rows, and covering 90% of the bad labels means reaching down for them. So a row
at P(bad) = 0.021 gets both classes, and only 95 of the 226 rows with "bad"
alone were bad. Conformal sets promise coverage, not one-class verdicts. `mode`
defaults to `class`, which keeps the promise for each class
([why.md](why.md#conformal-sets-which-classes-are-plausible-at-a-promised-rate)
explains why marginal is wrong for a rare class, and how to read a set).

A counterfactual's `cost` is each change as a share of the feature's training
range (`age` 50 to 100.5 over a range of about 999 is 0.0506), times its
`weight`. `to` is the value nearest the row; any value in `(lo, hi]` does the
same. An upward `to` is the next number above `lo` (100.50000000000001),
because `lo` itself goes the other way. Rules are keyed by feature name:
`fixed`, `dir` (`"up"` or `"down"`), `min`, `max`, `weight`. Values stay inside
the training range, a missing value is never changed, and by default an answer
must be `determined` (`any_status` relaxes that). `complete` false means the
work budget (`max_eval`, changed rows scored, at most and by default
100000000) ran out and cheaper answers may exist. A large multiclass model can
take seconds a row; set `max_eval` lower to bound a request
([why.md](why.md#counterfactuals-the-cheapest-change-to-one-or-two-features)).

`/why` sweeps every feature of every row, which costs far more than scoring
(tens of milliseconds a row on a large model), so a request takes at most
10000 / features rows, and at most 10000000 rows × nodes × depth (the model's
total tree nodes and its deepest tree), and at most 500000000 rows × (distinct
thresholds over all features + features) × trees (about four seconds; a
regression model has no flips and is not charged this), and at most 600000
rows × classes. `/sweep` takes at most 500000000 (the feature's distinct
thresholds + 1) × trees, and 600000 (thresholds + 1) × classes. For many rows, use
`/predict` with `assess`. `/train` takes at most 300000 trees (`Rounds` ×
classes), 2000000 rows × classes and 2000000 tree nodes in all (about 1 GB while
it fits), and `/predict` at most 600000 rows × classes. Cost is limited too:
`/train` at 4000000000 rows × features × trees × depth (about a minute in
the slowest shape measured, a few hundred rows of many features; most fits take
far less), `/predict` at 800000000 rows × trees × depth (about five seconds).
`/tune`, `/calibrate` and `/coverage` score every row, so they take `/predict`'s
limits. A request over a limit is a 400 that names it. A body is at most 32 MiB
(a 413 over it), which binds before the row limits once rows are more than a few
numbers wide: about 150000 rows of 20 features fit. The bodies over 256 KiB of the
requests being handled together are at most 128 MiB; past that such a request
is a 503 with `Retry-After: 1` until another finishes. A body of 256 KiB or less
is always admitted.

Endpoints: `POST /train`, `POST /predict`, `POST /why`, `POST /sweep`,
`POST /counterfactual`, `POST /tune`, `POST /calibrate`, `POST /coverage`, `POST /save?name=`,
`POST /load?name=`, `GET /model`. Model names
use only letters, digits, `.`, `_` and `-`, and are not `.` or `..`. A Windows
device name (`CON`, `PRN`, `AUX`, `NUL`, `COM1-9`, `LPT1-9`) is refused. So is a
save whose name differs only in case from a saved model, since that is one file
on macOS and Windows. A request that must change is a
400 (with the reason); `/load` of a missing name is a 404; no model loaded is a
409, as are `/predict` with `assess` and `/counterfactual` on a model saved
before grove recorded ranges, and `/predict` with `set` or `/coverage` before `/calibrate`. A refused `/train` or `/calibrate` (bad rows, labels, parameters or save name)
leaves the current model in place; if only the save to disk fails, the reply is a
500, the new model is current, and the error body has `"current": true` and the
new model's `hash` beside `error`. Every scoring reply carries the `hash` of the
model that computed it; log it with the decision. A failed save or load on disk is a 500 and names the model, not the
models directory; a stored model that will not load (corrupt, or its hash does
not match) is a 500 too. A model saved
before the why tools still answers `/why` (listing what it cannot do in
`notes`), `/sweep` and `/tune` (with `overlap_note` instead of `overlap`).

### MCP (for AI agents)

```sh
grove mcp -dir models
```

Newline-delimited JSON-RPC 2.0 on stdin/stdout, tools: `grove_train`,
`grove_predict`, `grove_save`, `grove_load`, `grove_model_info`, `grove_why`,
`grove_sweep`, `grove_counterfactual`, `grove_tune`, `grove_calibrate`,
`grove_coverage`. Arguments mirror the HTTP request bodies; results
come back as a JSON text content block, and an error as a tool result with
`isError` set.

One message per line, no newline inside it. A bad line does not end the session
or lose the model: you get an error reply and the next line is served. Invalid
JSON is -32700 (`parse error`). A batch array is -32600 (`batch requests are not
supported`), and so is a line that is not a request object or has a `method`
that is not a string (`invalid request`); the reply carries the request's `id`
if it has one, else `null`. A line over 32 MiB is -32700 and is dropped. End
the session by closing stdin.

Like HTTP, MCP refuses an argument it does not know, and says which. That
includes a key inside `params`: use the field names from the `Params` struct
(`MaxDepth`, not `max_depth`). The `grove_train` schema lists every one.

## 10. Draw one row

To show one verdict to a person, or attach it to a case, draw it. The page is one
HTML file with no script or outside files.

```sh
# 1. a model and the rows to look at (here the shipped phishing example)
cd example/data/phishing
grove train -in train.csv -target label -ignore source,url -rounds 200 -depth 4 -out model.json

# 2. one row to a page: the row's number (1 = first after the header) or its source
grove viz -model model.json -in review.csv -row 1 -o row1.html
open row1.html                       # macOS; any browser opens it

# 3. tune it: pick the sweeps, fewer panels, a different tree, a different class
grove viz -model model.json -in review.csv -source fastflux -o row1.html \
    -feature domain_age_days,ip_count -splits 3 -tree 5
grove viz -model model.json -in review.csv -row 1 -tables -o row1.html   # tables open: print it or save a PDF
grove viz -model m.json -in rows.csv -row 2 -class bearing_wear -o row2.html   # multiclass: whose score to explain
```

The page has four charts: what moved the score (a waterfall that ends at the row's
score), the exact output along the features that mattered (with the row's value
and the trained range marked), where the model cuts each of its most used features,
and the row's path through one tree. [viz/README.md](viz/README.md) shows each,
how to read it, and its limits, with four example pages to open. With no
`-row`, `grove viz -model model.json -in review.csv -o model.html` draws the model
instead: its card, the share of gain each feature earned, how far each moved the
rows in `review.csv` and how its average output depends on the top few features
(leave `-in` off for everything but those two), where it cuts and
what it trained on ([the model page](viz/README.md#the-model-page)). A regression
model cannot be trained from the CLI; draw one from the library
([`example/viz`](../example/viz)):

```go
e, _ := m.SHAP(x, 0)
wf, _ := viz.Waterfall(e, viz.WaterfallOptions{Scale: "value", Label: "row 3"})
viz.Page(w, viz.Doc{Title: "row 3", Sections: []viz.Section{{Heading: "Why", Body: wf}}})
```

Runnable: [`example/viz`](../example/viz).

## 11. Scale — how big before this stops fitting in memory

grove is single-machine, in-memory `float64`. Footprint ≈ `9·n·d` bytes (the
feature matrix dominates); fit time ≈ `rounds·K·n·d·depth` (halved by histogram
subtraction).

| Tier | Size | Footprint | Notes |
|---|---|---|---|
| Comfortable | ≤ ~1M rows × ~50–100 feat (n·d ≲ 10⁸) | ≲ 1 GB | seconds–a minute |
| Large (float32 would help) | ~1M–10M rows × 100+ feat (n·d ≳ 10⁸) | ~1–40 GB | minutes; strains RAM |
| Beyond grove | > ~10M rows / tens of GB | > RAM | use out-of-core / a distributed engine |

See [architecture.md](architecture.md#scale) for the memory model.
