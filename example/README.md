# grove examples

Runnable programs, one per way to use the library. Build standalone with
`GOWORK=off` (grove has no workspace siblings).

| Example | What it shows | Run |
|---|---|---|
| [`embed/`](embed) | Use the library directly: fit a model in-process, score rows, read feature importance. | `GOWORK=off go run ./example/embed` |
| [`validate/`](validate) | Validation harness: train grove to recover a **known** decision function and confirm near-100% held-out accuracy. Exits non-zero on regression, so it doubles as a gate. | `GOWORK=off go run ./example/validate` |
| [`roundtrip/`](roundtrip) | Model lifecycle: fit with named features/classes + early stopping, save → reload, batch-predict with labels, and read feature importance. | `GOWORK=off go run ./example/roundtrip` |
| [`viz/`](viz) | Draw a row from the library: a waterfall, a sweep, a split map and a tree path in one self-contained page, for a binary model and a regression model (the CLI trains classifiers only). | `GOWORK=off go run ./example/viz -o /tmp/grove-viz` |
| [`data/`](data) | Synthetic datasets (binary, multiclass, regression, time-ordered, rare-class, recourse) whose labels follow known rules, how to format your own data, and the whole process walked through on each: train, evaluate, tune, calibrate, predict, explain. | see [data/README.md](data/README.md) |

For the CLI over CSV feature matrices, see [../docs/userguide.md](../docs/userguide.md):

```sh
grove train   -in data.csv -target type -out model.json
grove predict -model model.json -in data.csv
grove eval    -model model.json -in data.csv -target type
grove viz     -model model.json -in data.csv -row 3 -o row3.html   # one row, drawn
grove viz     -model model.json -o model.html                      # the model, drawn
```

Example pages made with `grove viz` on the datasets below are in
[../docs/viz/examples](../docs/viz/examples), described in
[../docs/viz/README.md](../docs/viz/README.md).
