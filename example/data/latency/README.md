# Latency: regression over HTTP

Each row is one request to a service: payload size, concurrent requests, whether
the cache hit, the region it was served from and the hour, and its latency in
ms. The truth, before noise:

```
latency = 20 + 0.8 × payload_kb × (1 − 0.8 × cache_hit)       base cost and payload work, mostly saved by a cache hit
        + 0.03 × max(0, concurrency − 50)²                    queueing above 50 concurrent requests
        + (0, 80, 35, 140)[region]                            network cost per region
        + 15 if 9 ≤ hour < 18                                 busy hours
```

times a random factor (log-normal, σ 0.15), so a 500 ms request varies by about
±75 ms and a 20 ms one by about ±3 ms. 5% of training rows are missing
`payload_kb`: the client did not report it.

The CLI trains classifiers only, so this walkthrough uses the HTTP server, and
the files are request bodies:

| File | Endpoint | Contents |
|---|---|---|
| `train.json` | `POST /train` | `params`, `feature_names`, 3000 rows, labels |
| `calib.json` | `POST /calibrate` | `alpha` 0.1, 1000 rows, labels |
| `test.json` | `POST /coverage` | 1000 rows, labels |
| `rows.json` | `POST /predict` | `set`, `assess`, 4 rows to score |
| `bands.jq` | — | a jq filter that checks interval coverage by latency band |

What it shows about formatting:

- **`null` is a missing value**, in training rows too. Because training saw
  missing payload sizes, a row missing one is `determined`, not `unresolved`
  (compare `noips` in the phishing walkthrough, whose training data had none).
  If a value can be missing in production, let it be missing in training.
- **`region` is a category coded 0 to 3.** The codes have no order (region 1 is
  the slowest but one), and trees cope by splitting more than once.
- **The target's scale matters.** The noise grows with latency, and the
  intervals below show what that does.

All output below is real, produced on arm64; on amd64 every number was the
same except the last digit or two of some `/why` contributions. `jq` formats and transforms the JSON.

## Start the server and train

```sh
grove serve -dir models &        # loopback only; it has no authentication
```

```
$ curl -s localhost:8080/train -d @train.json
{"objective":"regression","num_class":1,"trees":200,"importance":[38897079.834500894,15384418.692436017,15519988.966631405,22207287.3831003,1510184.8292583677],"hash":"983e28283a01cbed7d1fe2b41fb9bd4bf98a13c59616dce4f81ba2ced053da11"}
```

`importance` is in `feature_names` order: payload size first, then region,
cache hit and concurrency; the hour adds 15 ms at most and comes last.

## Calibrate intervals, and check them

```
$ curl -s localhost:8080/calibrate -d @calib.json | jq -c '{calibration, hash}'
{"calibration":{"alpha":0.1,"mode":"marginal","thresholds":[{"n":1000,"q":51.69092470690806}],"rows":1000,"data_hash":"a9fec0d2b1ea7910149af87c3030d766e1ffcd460647bba53ed1e5d42aee7474"},"hash":"f6bbb83ec8a0ca4b4b29b04b9fb65769401d915f365fbc3b9f3d3edd59dce984"}

$ curl -s localhost:8080/coverage -d @test.json | jq -c '{rows, covered, coverage, mean_size}'
{"rows":1000,"covered":900,"coverage":0.9,"mean_size":103.38184941381475}
```

For Regression the set is an interval, prediction ± `q`: here ± 51.7 ms, 103.4
ms wide, and it held the true latency for exactly 90% of the test rows, as
promised.

## Score rows

```
$ curl -s localhost:8080/predict -d @rows.json
{"values":[20.898235439118544,497.9032844856438,180.06442010994547,198.32996061230142],"status":["determined","determined","determined","determined"],"intervals":[[-30.79268926778952,72.58916014602661],[446.21235977873573,549.5942091925518],[128.3734954030374,231.75534481685355],[146.63903590539337,250.02088531920947]]}
```

The four rows of `rows.json`, with the truth before noise:

| Row | Request | Truth | Predicted | Interval |
|---|---|---|---|---|
| 1 | 4 KB, cached, region 0, 03:00 | 20.6 | 20.9 | −30.8 to 72.6 |
| 2 | 400 KB, uncached, region 3, 03:00 | 480 | 497.9 | 446.2 to 549.6 |
| 3 | 50 KB, uncached, 110 concurrent, 12:00 | 183 | 180.1 | 128.4 to 231.8 |
| 4 | payload not reported, region 1, 14:00 | 115 + 0.8 × payload | 198.3 | 146.6 to 250.0 |

The predictions are good; the intervals are not. Row 1's interval runs below
zero, and a 500 ms request gets the same ± 52 ms as a 20 ms one, though its noise
is twenty-five times larger.

## Coverage is on average: check it by band

```
$ curl -s localhost:8080/predict -d "$(jq '{features, set: true}' test.json)" > pred.json
$ jq -c -s -f bands.jq pred.json test.json
{"band":"< 60 ms","rows":134,"covered":132,"mean_width":103}
{"band":"60-200 ms","rows":583,"covered":558,"mean_width":103}
{"band":">= 200 ms","rows":283,"covered":210,"mean_width":103}
```

90% overall is 98.5% for fast requests and 74.2% for slow ones: the promise
holds on average over rows, not for each kind of row. Fixed-width intervals
cannot fit noise that grows with the value.

## The fix: train on the log of the target

On a log scale this noise has the same size everywhere, so a fixed-width
interval in log ms becomes a width proportional to the latency in ms.

```
$ for f in train calib test; do jq '.labels |= map(log)' $f.json > log-$f.json; done
$ curl -s localhost:8080/train -d @log-train.json | jq -c '{objective, trees}'
{"objective":"regression","trees":200}
$ curl -s localhost:8080/calibrate -d @log-calib.json | jq -c '.calibration.thresholds'
[{"n":1000,"q":0.2864173059483539}]
$ curl -s localhost:8080/coverage -d @log-test.json | jq -c '{coverage}'
{"coverage":0.915}
$ curl -s localhost:8080/predict -d "$(jq '{features, set: true}' log-test.json)" | jq '.intervals |= map(map(exp))' > pred.json
$ jq -c -s -f bands.jq pred.json test.json
{"band":"< 60 ms","rows":134,"covered":116,"mean_width":24}
{"band":"60-200 ms","rows":583,"covered":538,"mean_width":77}
{"band":">= 200 ms","rows":283,"covered":261,"mean_width":164}
```

Coverage by band is now 86.6%, 92.3% and 92.2%, with intervals that scale:
24 ms wide for fast requests, 164 ms for slow ones. It is closer to even, not
perfect: the fast band now comes in a little short. The four rows, converted
back to ms:

```
$ curl -s localhost:8080/predict -d @rows.json | jq -c '{ms: [.values[] | exp], intervals_ms: [.intervals[] | map(exp)]}'
{"ms":[20.83932979282057,550.8131468209775,154.40931895767025,174.466806856202],"intervals_ms":[[15.649277515334227,27.750652756231357],[413.63267818073786,733.4892495564834],[115.95355068255698,205.6188675605443],[131.01570467239972,232.32838208755302]]}
```

Row 1 is now 15.6 to 27.8 ms instead of −30.8 to 72.6. A model trained on logs
predicts the median latency, not the mean, and each interval is lopsided in ms,
as the noise is. Single rows can still go either way: the log model is higher
on row 2 (550.8 against a truth of 480) and lower on row 3 (154.4 against 183),
where the ms model was closer on both. Over all 949 test rows with a reported
payload it is closer to the truth on average (mean error 5.1% against 5.9%),
so judge the two models by band, not by a few rows.

## Explain a prediction

Back on the first (ms) model, retrained with `curl -s localhost:8080/train -d @train.json`:

```
$ curl -s localhost:8080/why -d '{"features":[[null,30,0,1,14]]}' | jq '.rows[0].explanation'
{
  "method": "shap",
  "class": 0,
  "raw": 198.32996061230142,
  "bias": 165.69115156152844,
  "contribs": [
    {"feature": 2, "name": "cache_hit", "value": 0, "delta": 25.102509442583038},
    {"feature": 3, "name": "region", "value": 1, "delta": 11.620459226562716},
    {"feature": 1, "name": "concurrency", "value": 30, "delta": -11.61541071344219},
    {"feature": 4, "name": "hour", "value": 14, "delta": 4.984481643266649},
    {"feature": 0, "name": "payload_kb", "value": null, "delta": 2.5467694518029242}
  ]
}
```

(jq prints each contribution over six lines; they are joined here.) The bias,
165.7 ms, is the average latency over the training rows; this one misses the cache (+25.1), is in region 1
(+11.6), has low concurrency (−11.6) and runs in a busy hour (+5.0). Its payload
size is unknown, and an unknown value is credited too: +2.5 ms, what the trees'
default branches for a missing size add. The contributions sum to the
prediction, 198.3 ms. On the log model the same call gives contributions in
log ms, which multiply: +0.21 is × 1.23.
