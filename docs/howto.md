# grove — how to use it, step by step

A tour of every path: the library (binary, multiclass, regression, importance,
save/load, batch, missing values, early stopping), the CLI over CSV, and the
HTTP / unix / MCP connectors. Every CLI/curl snippet runs as shown; the
library snippets are illustrative fragments (`X`, `y`, `x` aren't defined
inline) — see `example/` for complete, runnable versions. Build standalone
with `GOWORK=off`.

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

## 5. Missing values

A `NaN` feature is fine — it gets its own bin and a learned default direction:

```go
import "math"
X[i][3] = math.NaN()       // "missing" — no need to impute
m, _ := grove.Fit(X, y, grove.Params{Objective: grove.Binary, Rounds: 100})
// A NaN feature at predict time follows the split's learned direction.
```

## 6. Save, load, batch score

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

## 7. CLI over CSV

Any CSV with a header; non-feature columns are dropped with `-ignore`.

```sh
# data.csv:  id,f0,f1,f2,label
grove train   -in data.csv -target label -ignore id -out model.json \
    -rounds 200 -depth 5 -earlystop 12
grove predict -model model.json -in data.csv          # source,predicted,probability
grove eval    -model model.json -in data.csv -target label
#   accuracy, log loss, per-class precision/recall/F1, macro-F1, confusion
```

## 8. Connectors — HTTP / unix / MCP

One model server; three transports over the same core.

### HTTP (or unix socket)

```sh
grove serve -http 127.0.0.1:8080 -dir models   # loopback by default; add -unix /run/grove.sock too
```

> The server has **no authentication**. It defaults to loopback; keep it on
> loopback or a unix socket, or front it with a proxy that authenticates before
> exposing it (`-http :8080` binds all interfaces).

```sh
# receive raw data → train → save
curl -s localhost:8080/train -d '{
  "params": {"Objective":"multiclass","NumClass":3,"Rounds":120,"MaxDepth":4},
  "features": [[0.1,0.5],[0.9,0.2], ...],
  "labels":   [0,2, ...],
  "classes":  ["low","mid","high"],
  "save":     "demo"
}'
# → {"objective":"multiclass","num_class":3,"trees":360,"classes":[...],"importance":[...],"hash":"f202...","saved":"demo"}

# reload into any server (survives a restart) and score
curl -s -XPOST 'localhost:8080/load?name=demo'
curl -s localhost:8080/predict -d '{"features":[[0.9,0.2]]}'
# → {"classes":[2],"labels":["high"],"probabilities":[[...]]}

curl -s localhost:8080/model     # metadata: objective, classes, trees, importance, hash, ranges, provenance
```

A missing feature value is `null`, in training rows and in rows to score.
Without it there is no way to send one: JSON has no NaN. A label cannot be
missing: a `null` label is refused with a 400, not read as 0.

Why a row scored as it did (a binary model over `age`, `ips`, classes
`["benign","bad"]`; [why.md](why.md) explains each part):

```sh
curl -s localhost:8080/predict -d '{"features":[[50,30],[5000,30],[50,null]],"assess":true}'
# → {..., "status":["determined","outsideScope","determined"]}

curl -s localhost:8080/why -d '{"features":[[50,null]]}'
# → {"rows":[{"class":0,"label":"benign","probabilities":[0.2416],"status":"determined",
#     "explanation":{"class":0,"raw":-1.1437,"bias":-2.4331,
#       "contribs":[{"feature":0,"name":"age","value":50,"delta":2.9956},
#                   {"feature":1,"name":"ips","value":null,"delta":-1.7061}]},
#     "flips":[{"name":"age","value":50,"down":{"lo":41.5,"hi":46.5,"to":1,"label":"bad",...},
#               "missing":1,"missing_label":"bad","distance":0.0035,...},
#              {"name":"ips","value":null,"fills":[{"lo":20.5,"hi":"+Inf","to":1,"label":"bad",...}],
#               "distance":null,...}]}]}

curl -s localhost:8080/sweep -d '{"row":[50,30],"feature_name":"ips"}'
# → {"feature":1,"name":"ips","value":30,"current":9,
#    "regimes":[{"lo":"-Inf","hi":4.5,"class":0,...}, ..., {"lo":21.5,"hi":"+Inf","class":1,...},
#               {"lo":null,"hi":null,"missing":true,"class":0,...}]}

curl -s localhost:8080/tune -d '{"features":[...held-out rows...],"labels":[...],"metric":"f1"}'
# → {"overlap":{"same_data":false,"rows":600,"sampled":86,"found":8,...},
#    "best":{"metric":"f1","cut":0.5578,"margin":0.2323,"margin_lo":-1.8226,"margin_hi":2.2872,
#            "cut_exact":true,"value":0.8364,"confusion":{"tp":46,"fp":0,"tn":536,"fn":18,...}},
#    "at_half":{...}, "brier":0.0292, "calibration":[...]}

# then decide at the tuned cut, exactly
curl -s localhost:8080/why -d '{"features":[[50,null]],"margin":0.2323055764813753}'
```

`margin` is the binary decision threshold on the log-odds; `cut` is the same as
a probability in (0,1) (give one, not both; neither, or `cut` 0, means 0.5).
Pass `tune`'s `margin` rather than its rounded `cut`; `best.cut_exact` says
whether the cut would do. Pin the model's `hash` next to any cut you keep: a
retrained model needs a new one.

`/why` sweeps every feature of every row, which costs far more than scoring
(tens of milliseconds a row on a large model), so a request takes at most
10000 / features rows. For many rows, use `/predict` with `assess`.

Endpoints: `POST /train`, `POST /predict`, `POST /why`, `POST /sweep`,
`POST /tune`, `POST /save?name=`, `POST /load?name=`, `GET /model`. Model names
must be plain base names (no path separators). A request that must change is a
400 (with the reason); `/load` of a missing name is a 404; no model loaded is a
409, as is `/predict` with `assess` on a model saved before grove recorded
ranges. A failed `/train` leaves the current model in place. A model saved
before the why tools still answers `/why` (listing what it cannot do in
`notes`), `/sweep` and `/tune` (with `overlap_note` instead of `overlap`).

### MCP (for AI agents)

```sh
grove mcp -dir models
```

Newline-delimited JSON-RPC 2.0 on stdin/stdout, tools: `grove_train`,
`grove_predict`, `grove_save`, `grove_load`, `grove_model_info`, `grove_why`,
`grove_sweep`, `grove_tune`. Arguments mirror the HTTP request bodies; results
come back as a JSON text content block, and an error as a tool result with
`isError` set.

## 9. Scale — how big before this stops fitting in memory

grove is single-machine, in-memory `float64`. Footprint ≈ `9·n·d` bytes (the
feature matrix dominates); fit time ≈ `rounds·K·n·d·depth` (halved by histogram
subtraction).

| Tier | Size | Footprint | Notes |
|---|---|---|---|
| Comfortable | ≤ ~1M rows × ~50–100 feat (n·d ≲ 10⁸) | ≲ 1 GB | seconds–a minute |
| Large (float32 would help) | ~1M–10M rows × 100+ feat (n·d ≳ 10⁸) | ~1–40 GB | minutes; strains RAM |
| Beyond grove | > ~10M rows / tens of GB | > RAM | use out-of-core / a distributed engine |

See [architecture.md](architecture.md#scale) for the memory model.
