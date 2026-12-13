<!-- markframe:start -->
<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="./brand/readme/hero.svg"/><source media="(prefers-color-scheme: light)" srcset="./brand/readme/hero-light.svg"/><img src="./brand/readme/hero.svg" width="100%" alt="grove -- Gradient-boosted trees, with inline explanations."/></picture>
</p>

<p align="center">
  <a href="#documentation"><picture><source media="(prefers-color-scheme: dark)" srcset="./brand/readme/nav-documentation.svg"/><source media="(prefers-color-scheme: light)" srcset="./brand/readme/nav-documentation-light.svg"/><img src="./brand/readme/nav-documentation.svg" alt="Documentation"/></picture></a>&nbsp;
  <a href="#quick-start"><picture><source media="(prefers-color-scheme: dark)" srcset="./brand/readme/nav-quick-start.svg"/><source media="(prefers-color-scheme: light)" srcset="./brand/readme/nav-quick-start-light.svg"/><img src="./brand/readme/nav-quick-start.svg" alt="Quick Start"/></picture></a>&nbsp;
  <a href="#layout"><picture><source media="(prefers-color-scheme: dark)" srcset="./brand/readme/nav-layout.svg"/><source media="(prefers-color-scheme: light)" srcset="./brand/readme/nav-layout-light.svg"/><img src="./brand/readme/nav-layout.svg" alt="Layout"/></picture></a>&nbsp;
  <a href="docs/viz/README.md"><picture><source media="(prefers-color-scheme: dark)" srcset="./brand/readme/nav-visuals-viz.svg"/><source media="(prefers-color-scheme: light)" srcset="./brand/readme/nav-visuals-viz-light.svg"/><img src="./brand/readme/nav-visuals-viz.svg" alt="Visuals (viz)"/></picture></a>&nbsp;
  <a href="docs/why.md"><picture><source media="(prefers-color-scheme: dark)" srcset="./brand/readme/nav-why-shap.svg"/><source media="(prefers-color-scheme: light)" srcset="./brand/readme/nav-why-shap-light.svg"/><img src="./brand/readme/nav-why-shap.svg" alt="Why &amp; SHAP"/></picture></a>
</p>

<p align="center">
  <a href="docs/architecture.md"><picture><source media="(prefers-color-scheme: dark)" srcset="./brand/readme/card-one-toolchain-zero-deps.svg"/><source media="(prefers-color-scheme: light)" srcset="./brand/readme/card-one-toolchain-zero-deps-light.svg"/><img src="./brand/readme/card-one-toolchain-zero-deps.svg" width="48.8%" alt="One Toolchain, Zero Deps"/></picture></a>&nbsp;
  <a href="docs/why.md"><picture><source media="(prefers-color-scheme: dark)" srcset="./brand/readme/card-every-verdict-accounted-for.svg"/><source media="(prefers-color-scheme: light)" srcset="./brand/readme/card-every-verdict-accounted-for-light.svg"/><img src="./brand/readme/card-every-verdict-accounted-for.svg" width="48.8%" alt="Every Verdict Accounted For"/></picture></a>
</p>

---
<!-- markframe:end -->

A small, dependency-free **gradient-boosted decision tree** library in pure Go —
train binary/multiclass/regression models offline, score them inline anywhere Go runs,
and explain each verdict: Shapley-value contributions, an evidence check, exact
what-ifs, the cheapest changes that flip it, and conformal prediction sets with a
coverage guarantee.

<!-- markframe:block:grove-pipeline:start -->
<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="./brand/readme/diagram-grove-pipeline.svg"/><source media="(prefers-color-scheme: light)" srcset="./brand/readme/diagram-grove-pipeline-light.svg"/><img src="./brand/readme/diagram-grove-pipeline.svg" width="100%" alt="TRAINING, SCORING &amp; EXPLANATION FLOW -- FEATURES → BOOST LOOP → MODEL JSON → VERDICT"/></picture>
</p>
<!-- markframe:block:grove-pipeline:end -->

The library is the core; `app/grove` is a thin CLI over any CSV feature matrix
(numeric columns + a categorical or numeric target). Training and inference share
one toolchain and zero third-party deps — a model fit offline scores inline on any
host, no Python, no native library.

<!-- markframe:block:sec-docs:start -->
<a id="documentation"></a>
<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="./brand/readme/section-sec-docs.svg"/><source media="(prefers-color-scheme: light)" srcset="./brand/readme/section-sec-docs-light.svg"/><img src="./brand/readme/section-sec-docs.svg" width="100%" alt="01 -- Documentation"/></picture>
</p>
<!-- markframe:block:sec-docs:end -->

- **Start here** — [docs/introduction.md](docs/introduction.md) (what it is and
  what the name means) · [docs/executive-summary.md](docs/executive-summary.md)
  (what and why).
- **Deep dive** — [docs/architecture.md](docs/architecture.md) (binning, split
  finding, the boosting loop, the model format, trade-offs).
- **Operations** — [docs/userguide.md](docs/userguide.md) (library API, CLI
  flags, CSV/model formats).
- **Why this prediction** — [docs/why.md](docs/why.md) (assess, explain, sweep,
  flips, counterfactuals, tune, conformal sets: what each answers, how exact it is, and its
  limits).
- **See a row, or the model** — [docs/viz/](docs/viz/README.md) (`grove viz`: the
  waterfall, the exact sweeps, where the model cuts and a row's path through a
  tree, drawn as one self-contained page; or, with no row, the model's card, what
  it uses, how far each feature moved a set of rows, and what it trained on; with
  example pages you can open).
- **Use cases** — [docs/usecases.md](docs/usecases.md) (patterns, a worked
  pipeline, a tour by domain, comparison with other tools, and where grove is
  not enough).
- **Examples** — [example/README.md](example/README.md) (runnable programs) ·
  [example/data/README.md](example/data/README.md) (synthetic datasets, how to
  format data, and the whole process walked through on each).
- **How-to** — [docs/howto.md](docs/howto.md) (step-by-step: library, CLI, and the HTTP/unix/MCP connectors).

<!-- markframe:block:sec-quickstart:start -->
<a id="quick-start"></a>
<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="./brand/readme/section-sec-quickstart.svg"/><source media="(prefers-color-scheme: light)" srcset="./brand/readme/section-sec-quickstart-light.svg"/><img src="./brand/readme/section-sec-quickstart.svg" width="100%" alt="02 -- Quick Start"/></picture>
</p>
<!-- markframe:block:sec-quickstart:end -->

```go
m, _ := grove.Fit(X, y, grove.Params{Objective: grove.Binary, Rounds: 120, MaxDepth: 4})
p := m.Predict(x)          // []float64 probabilities
c := m.PredictClass(x)     // argmax class
imp := m.Importance()      // per-feature total split gain
a, _ := m.Assess(x)        // can the model speak to x? determined / unresolved / outsideScope
e, _ := m.SHAP(x, 0)       // which features moved this score: Shapley values (TreeSHAP), what why shows
s, _ := m.Explain(x, 0)    // the same split as a faster path attribution (why -method saabas)
fl, _ := m.Flips(x, 0)     // the smallest single-feature change that flips the class
cf, _ := m.Counterfactuals(x, grove.CounterfactualOptions{}) // the cheapest changes to one or two features
m.Conformal, _ = m.Calibrate(Xcal, ycal, 0.1, grove.ConformalByClass)
set, _ := m.PredictSet(x)  // classes that hold the truth >= 90% of the time, per class
```

```sh
grove train   -in data.csv -target type -out model.json
grove predict -model model.json -in data.csv
grove eval    -model model.json -in data.csv -target type
grove why     -model model.json -in rows.csv -row 3      # why this verdict, and what flips it
grove sweep   -model model.json -in rows.csv -row 3 -feature x
grove viz     -model model.json -in rows.csv -row 3 -o row3.html   # the why, the sweeps, the model's cuts and a tree path, drawn
grove viz     -model model.json -in rows.csv -o model.html   # no row: the model's card, what it uses, what moved these rows, where it cuts, what it trained on
grove counterfactual -model model.json -in rows.csv -row 3 -fixed age   # cheapest changes that flip it
grove tune    -model model.json -in heldout.csv -target type
grove info    -model model.json                          # hash, provenance, training ranges
grove calibrate -model model.json -in calib.csv -target type -alpha 0.1   # conformal sets
grove coverage  -model model.json -in test.csv -target type
```

<!-- markframe:block:sec-layout:start -->
<a id="layout"></a>
<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="./brand/readme/section-sec-layout.svg"/><source media="(prefers-color-scheme: light)" srcset="./brand/readme/section-sec-layout-light.svg"/><img src="./brand/readme/section-sec-layout.svg" width="100%" alt="03 -- Layout"/></picture>
</p>
<!-- markframe:block:sec-layout:end -->

| File | Purpose |
|------|---------|
| [`grove.go`](grove.go) | package doc, `Params`, defaults, numeric helpers (sigmoid/softmax) |
| [`bins.go`](bins.go) | quantile feature binning (the histogram substrate) |
| [`tree.go`](tree.go) | regression tree: node/tree types, histogram split finding, growth, monotone constraints |
| [`boost.go`](boost.go) | the boosting loop (`Fit`, `FitGrouped`, `FitWith` with row weights), base scores, logistic/softmax/regression gradients, early stopping (on whole groups with `FitGrouped`) |
| [`model.go`](model.go) | `Model`: `Predict`/`PredictClass`/`PredictValue`, batch, `Importance`, versioned JSON save/load with a content hash, and the check that trees keep their monotone constraints |
| [`why.go`](why.go) | per-input "why": `Assess`, `Explain`, `Sweep`, `Flips` ([docs/why.md](docs/why.md)) |
| [`pdp.go`](pdp.go) | `PartialDependence`: the model's average output over a set of rows as one feature varies, exact ([docs/why.md](docs/why.md#partialdependence-the-average-output-along-one-feature)) |
| [`counterfactual.go`](counterfactual.go) | `Counterfactuals`: the cheapest change to one or two features that flips the class |
| [`tune.go`](tune.go) | labelled-set checks: `TuneCut`, `ConfusionAt`, `Calibration` |
| [`shap.go`](shap.go) | `SHAP`: path-dependent TreeSHAP, the Shapley-value split of a score |
| [`conformal.go`](conformal.go) | conformal prediction: `Calibrate`, `PredictSet`, `PredictInterval`, `Coverage` |
| [`provenance.go`](provenance.go) | training fingerprint, feature ranges, `Overlap` (in-sample check) |
| [`app/grove/`](app/grove) | CLI: `train`/`predict`/`eval`/`info`/`why`/`sweep`/`viz`/`counterfactual`/`tune`/`calibrate`/`coverage`/`serve`/`mcp` |
| [`pkg/serve/`](pkg/serve) | HTTP + unix-socket connector: train/predict/why/sweep/counterfactual/tune/calibrate/coverage/save/load/model |
| [`pkg/mcp/`](pkg/mcp) | MCP stdio connector (same core) for AI agents |
| [`trees.go`](trees.go) | `TreeNodes` and `TreePath`: a read-only view of the trees, and a row's route through one |
| [`pkg/viz/`](pkg/viz) | `Waterfall`, `Sweep`, `SplitMap`, `TreePath`, `Importance`, `ShapImportance`, `Dependence`, `ModelCard` and `Ranges` as self-contained HTML/SVG, for `grove viz` ([guide and examples](docs/viz/README.md)) |
| [`example/`](example) | runnable demos (library embed, validation harness, model roundtrip, drawing a row with `pkg/viz`) and [six example datasets](example/data/README.md) walked through end to end |
| [`build/grove`](build/grove) | cross-compile + package the CLI |

<!-- markframe:block:sec-notes:start -->
<a id="notes"></a>
<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="./brand/readme/section-sec-notes.svg"/><source media="(prefers-color-scheme: light)" srcset="./brand/readme/section-sec-notes-light.svg"/><img src="./brand/readme/section-sec-notes.svg" width="100%" alt="04 -- Notes"/></picture>
</p>
<!-- markframe:block:sec-notes:end -->

- Go module `github.com/netstar-labs/grove` (Go 1.26), **standard library only**.
- Deterministic: a fit with a fixed `Seed` reproduces exactly on the same
  platform. Across architectures (arm64, amd64) floating-point rounding differs
  in the last bits, which can tip a near-tie between two splits: a retrain on
  the other architecture can grow some different trees, with a different hash,
  slightly different gains and probabilities (by about 0.01 in one example
  dataset). A saved model predicts the same everywhere, so deploy the file, not
  a retrain.
- Build standalone with `GOWORK=off go build ./...`.

## License

Licensed under the Apache License, Version 2.0 — see [LICENSE](LICENSE).

---

<div align="center">

<sub>Visual modules rendered with [markframe](https://github.com/grassclaw/markframe)</sub>

</div>
