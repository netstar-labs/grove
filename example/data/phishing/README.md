# Phishing: a binary classifier, end to end

Each row is a website: a raw `url`, seven numbers computed from it or from DNS, and
a `label`, `legit` or `phish`. The labels follow a rule grove is not told:

- **A**, a new domain on many addresses: `domain_age_days` < 60 and `ip_count` ≥ 6;
- **B**, a long URL with many subdomains: `num_subdomains` ≥ 3 and `url_length` ≥ 90;
- phish when A or B, with 2% of labels then flipped at random.

So we can check what the model learned against the truth. All output below is
real, from these files; run the commands from this directory. Where a long
output is cut, the cut is marked. It was produced on arm64; on amd64 every
number printed was the same, but the model hash differs (step 10).

## 1. Look at the data

```
$ head -3 train.csv
source,url,domain_age_days,cert_age_days,ip_count,url_length,num_subdomains,has_https,path_entropy,label
train-00001,https://update.media994.example/itln6n81eywbwwqo49-ky700,190,68,1,56,1,1,4.214,legit
train-00002,https://secure.www.secure.service.account.files949.test/xdovo8hz_yopgtuu7rxclss9uqqy3rdyya5lzo9ss-kq483wl5j0az,130,130,3,110,5,1,4.708,phish
```

`source` is an id and `url` is text: neither is a feature, so both are dropped
with `-ignore`. Everything else except `label` must be a number. Row 2 is phish
by rule B: 5 subdomains and 110 characters.

## 2. Train

```
$ grove train -in train.csv -target label -ignore source,url -rounds 200 -depth 4 -out model.json
trained binary model: 3000 rows, 7 features, 2 classes [legit phish], 200 trees -> model.json
top features by gain:
  url_length                   1961.5
  ip_count                     1122.4
  num_subdomains               1119.9
  domain_age_days              1025.2
  cert_age_days                249.3
  path_entropy                 146.1
  has_https                    10.4
```

The classes sort as `[legit phish]`, so `phish` is class 1 and every probability
below is `P(phish)`. The four features in the rule lead; `has_https` is not in it
and gets almost nothing. `cert_age_days` gets some gain, probably because a
certificate is never older than its domain, so a young certificate partly
stands in for a young domain.

## 3. Evaluate on the test rows

```
$ grove eval -model model.json -in test.csv -target label
in-sample check: no training rows found (of 127 sampled rows)
accuracy: 0.9840 (1476/1500)
log loss: 0.0847
class              precision    recall        f1  support
legit                  0.983     0.998     0.991     1311
phish                  0.988     0.884     0.933      189
macro-F1: 0.9619
actual→predicted:
  legit→legit                  1309
  legit→phish                  2
  phish→legit                  22
  phish→phish                  167
```

With 2% of labels flipped, about 2% of rows are wrong whatever the model does,
so 98.4% is close to the best possible. Of the 22 phish it missed, 21 are
label noise: rows labelled phish that match neither rule, which no model
should catch.

Evaluating on the training rows instead is flagged:

```
$ grove eval -model model.json -in train.csv -target label | head -3
WARNING: these are exactly the training rows; every number below is in-sample and optimistic
accuracy: 0.9807 (2942/3000)
log loss: 0.0471
```

## 4. Choose the cut

Tune on the calibration rows, not the test rows, so the test rows stay an
honest check. Here: the most recall with at least 98% precision.

```
$ grove tune -model model.json -in calib.csv -target label -metric precision -min-precision 0.98
in-sample check: no training rows found (of 124 sampled rows)
best cut for precision: predict phish when P(phish) >= 0.575037 (log-odds 0.302433)
  every cut in (0.521611, 0.626766] gives the same counts; 0 other interval(s) tie
  at the best cut          TP 175  FP 3  TN 1287  FN 35   precision 0.9831  recall 0.8333  F1 0.9021  FPR 0.0023
  at 0.5, for comparison   TP 175  FP 4  TN 1286  FN 35   precision 0.9777  recall 0.8333  F1 0.8997  FPR 0.0031
calibration (Brier 0.0265; lower is better):
  P band           rows     mean P   observed
  [0.00, 0.10)    1267     0.0166     0.0260
  [0.10, 0.20)      39     0.1357     0.0513
  ... (bands 0.2 to 0.9: 26 rows)
  [0.90, 1.00]     168     0.9769     0.9821
```

`why`, `sweep` and `counterfactual` take the cut as `-margin 0.302433` (exact)
or `-cut 0.575`. `predict` and `eval` take no cut: they decide at 0.5, and
`predict` prints the probability of the class it chose, so to apply the tuned
cut, flag a row as phish when P(phish) ≥ 0.575 (the printed probability for
phish rows, one minus it for legit rows). The calibration table says the
probabilities are roughly right at both ends, where nearly all rows are; the
label noise shows in the lowest band, where 2.6% are phish against 1.7%
predicted.

## 5. Calibrate conformal sets, and check them

```
$ grove calibrate -model model.json -in calib.csv -target label -alpha 0.1
in-sample check: no training rows found (of 124 sampled rows)
conformal: alpha 0.1 (sets hold the true class at least 90% of the time), mode class, 1500 calibration rows, data hash 5c2419571b5bf01810cf550f2f269817a6b5c3c1c21b09c9f8013f973a28cc80
  class                    rows  in the set when P(class) is at least
  legit                    1290  0.946633
  phish                     210  0.0138539
wrote model.json: hash 75005478bac82f93d14e898d87cf62ca7ef16f7a9a7522632f9515e4eea486d0 (was f6f135e2f5d759f6b2f5a33fb21a167b93e6d639c0c8843183478b462ab64c95); the scores are unchanged, so a cut tuned before still holds, but re-pin the hash

$ grove coverage -model model.json -in test.csv -target label
in-sample check: no training rows found (of 127 sampled rows)
coverage, promised at least 90% (alpha 0.1, mode class):
  true class               rows  covered  coverage
  all rows                 1500     1360    90.67%
  legit                    1311     1181    90.08%
  phish                     189      179    94.71%
sets: 1114 with one class, 386 with two or more, 0 empty; mean size 1.257
  {legit} alone             815 rows, 805 truly legit (98.77%)
  {phish} alone             299 rows, 169 truly phish (56.52%)
  coverage is a promise about the true class being in the set, not that a one-class set is right
```

The promise held on the test rows for both classes. Read the last lines
carefully:

- **`{legit}` alone is safe to clear automatically**: 98.8% of those rows are
  legit. The bound from [docs/usecases.md](../../../docs/usecases.md) is 0.1 ×
  189 ÷ 815, at most 2.3% phish among them; 1.2% were.
- **`{phish}` alone is not safe to act on**: only 56.5% are phish. Coverage
  promises the true class is in the set, not that a one-class set is right.

The phish threshold is very low (P(phish) ≥ 0.014) because of the label noise:
32 of the 210 phish labels in `calib.csv`, about one in seven, sit on rows that
match neither rule, and to keep 90% of phish in their sets the threshold must
reach down to some of them. The noise
sets how small `alpha` can usefully go. The same model at other values of
`alpha`, on the same test rows:

| `alpha` | phish covered | `{legit}` alone (cleared) | phish among cleared | two-class sets | empty sets |
|---|---|---|---|---|---|
| 0.05 | 98.9% | 442 | 2 | 839 | 0 |
| 0.10 | 94.7% | 815 | 10 | 386 | 0 |
| 0.15 | 88.9% | 1139 | 17 | 0 | 104 |
| 0.20 | 86.2% | 1068 | 14 | 0 | 268 |

From 0.05 to 0.15, a larger `alpha` misses more phish and clears more rows. At
0.15 and 0.20 some sets come back empty: no class is plausible at that level,
those rows go to review too, and at 0.20 so many do that fewer rows are cleared
than at 0.15.

## 6. Score new rows

```
$ grove predict -model model.json -in test.csv -assess -set | head -5
source,predicted,probability,status,set
test-00001,legit,0.9975,determined,{legit}
test-00002,legit,0.9861,determined,{legit|phish}
test-00003,legit,0.9942,determined,{legit}
test-00004,phish,0.9925,determined,{phish}
```

The triage rule from step 5: clear rows that are `determined` with `{legit}`
alone; send everything else to review. Row 2 is predicted legit at 98.6%, but
phish is still in its set, so it goes to review.

## 7. Explain single rows

[`review.csv`](review.csv) holds eight hand-made rows, each showing one thing.
Its `label` column is the truth by the rule (empty where the rule cannot tell);
`why`, `sweep` and `counterfactual` ignore it.

```
$ grove why -model model.json -in review.csv -top 3
row 1 (fastflux): predicted phish, P(phish) = 0.9906, cut 0.5
set at 90%: {phish}
status: determined (every feature this row's paths read is inside the training data)
why (Shapley values, log-odds of phish: bias -1.9400, total +4.6534):
    +4.2231  domain_age_days = 12
    +2.3054  ip_count = 14
    +1.1398  cert_age_days = 5
  ... 4 more
nearest flips (one feature changed at a time; other features fixed):
  domain_age_days      12: up past 58.5 -> legit (0.0554) for (58.5, 64.5]  [0.00665 of range]
  ip_count             14: down to 5.5 -> legit (0.0308) for (3.5, 5.5]; missing -> legit  [0.447 of range]
```

`fastflux` is phish by rule A only. The Shapley values say domain age and
address count drove it. The flips found rule A's thresholds from the data
alone: 58.5 days and 5.5 addresses, against the rule's 60 days and 6
addresses. For whole-day ages the rule's boundary lies between 59 and 60, so
the model is a day early: at 59 days it says legit where the rule says phish.

```
row 3 (both): predicted phish, P(phish) = 0.9955, cut 0.5
...
nearest flips (one feature changed at a time; other features fixed):
  none: no single-feature change flips this row
```

`both` matches rules A and B, so undoing either alone leaves it phish. "No
single flip" here does not mean the verdict is beyond doubt: it means two
independent signals each condemn it. Step 9 shows what would have to change.

```
row 5 (oldsite): predicted legit, P(phish) = 0.0538, cut 0.5
set at 90%: {phish}
...
row 6 (ancient): predicted legit, P(phish) = 0.0073, cut 0.5
set at 90%: {legit}
status: outsideScope; the model has no evidence for this row:
  domain_age_days = 12000: above training maximum 6993
...
row 7 (noips): predicted legit, P(phish) = 0.1361, cut 0.5
set at 90%: {phish}
status: unresolved; the model has no evidence for this row:
  ip_count = missing: missing, and training never saw it missing where this path reads it
...
nearest flips (one feature changed at a time; other features fixed):
  ip_count             missing: filled in as (5.5, +inf) -> phish
```

- `oldsite` is an ordinary legit site, predicted legit at 94.6%, yet its set is
  `{phish}`: legit enters the set only when P(legit) ≥ 0.9466, and this row
  falls just short. That is why `{phish}` alone is not acted on.
- `ancient` is older than any training site. The model predicts legit, but it
  is extrapolating, and `outsideScope` says so: send it to review.
- `noips` is missing its address count (an empty cell). Training never saw a
  missing count, so the row is `unresolved`. The flips say why it matters: a
  domain this new is phish if it has 6 or more addresses.

The rows not shown: `lookalike` (rule B only; its flips find B's thresholds,
89.5 characters and 2.5 subdomains), `nearmiss` (step 9), and `borderline`.

## 8. Sweep one feature

```
$ grove sweep -model model.json -in review.csv -source borderline -feature domain_age_days | head -12
domain_age_days for row 8 (value 58), other features fixed, cut 0.5
training range [1, 6993]
  values                             class              P(phish)
  (-inf, 20.5]                       phish                0.9538
  (20.5, 26.5]                       phish                0.9600
  (26.5, 32.5]                       phish                0.9652
  (32.5, 39.5]                       phish                0.9542
  (39.5, 51.5]                       phish                0.9185
  (51.5, 58.5]                       phish                0.8760  <- this row
  (58.5, 64.5]                       legit                0.0236  * class changes
  (64.5, 102.5]                      legit                0.0164
  (102.5, 109.5]                     legit                0.0187
```

The model's exact output for `borderline` as its domain age changes, every
interval between the thresholds its trees use. The class changes between 58.5
and 64.5 days, close to the rule's 60.

## 9. Counterfactuals: what would have to change

```
$ grove counterfactual -model model.json -in review.csv -source both -fixed domain_age_days,cert_age_days -n 2
row 3 (both): predicted phish, P(phish) = 0.9955, cut 0.5; status determined
cheapest changes to reach any other class (inside the training range; cost is each change as a share of its feature's range, times its weight):
  1. cost 0.4421: ip_count 12 -> 5.5 (any of (4.5, 5.5]) and num_subdomains 3 -> 2.5 (any of (1.5, 2.5]) -> legit, P(phish) = 0.1385
  2. cost 0.4511: ip_count 12 -> 5.5 (any of (4.5, 5.5]) and url_length 104 -> 89.5 (any of (88.5, 89.5]) -> legit, P(phish) = 0.0805
search complete: 6175 changed rows scored
```

A domain cannot get younger or older on request, so `-fixed` holds the ages.
Each answer breaks both rules: fewer addresses for A, and fewer subdomains or a
shorter URL for B.

Without `-fixed`, the cheapest answer shows where the model is wrong:

```
$ grove counterfactual -model model.json -in review.csv -source both -n 3
...
  1. cost 0.1028: domain_age_days 20 -> just above 39.5 (any of (39.5, 51.5]) and num_subdomains 3 -> 2.5 (any of (1.5, 2.5]) -> legit, P(phish) = 0.2872
...
```

At 40 to 51 days with 12 addresses the site still matches rule A, so the true
label is phish; the model says legit. A cheap counterfactual that the truth
disagrees with marks a weak region of the model. On real data you have no rule
to compare with, which is why counterfactuals are read as "what changes the
model's mind", never as "what makes the site safe".

Asked the other way, for a missed case:

```
$ grove counterfactual -model model.json -in review.csv -source nearmiss -target phish -n 2
row 4 (nearmiss): predicted legit, P(phish) = 0.0111, cut 0.5; status determined
cheapest changes to reach phish (inside the training range; cost is each change as a share of its feature's range, times its weight):
  1. cost 0.08202: domain_age_days 80 -> 58.5 (any of (51.5, 58.5]) and ip_count 4 -> just above 5.5 (any of (5.5, 6.5]) -> phish, P(phish) = 0.7200
  2. cost 0.1905: domain_age_days 80 -> just above 823.5 (any of (823.5, 831]) and cert_age_days 40 -> 6.5 (any of (4.5, 6.5]) -> phish, P(phish) = 0.5428
search complete: 28360 changed rows scored
```

`nearmiss` fails both halves of rule A, so no single change makes it phish; the
cheapest pair is exactly rule A. The second answer is another weak region.

Keep flips and counterfactuals with your own reviewers: for a phishing model
they are instructions for evading it.

## 10. Record the model

```
$ grove info -model model.json
hash:      75005478bac82f93d14e898d87cf62ca7ef16f7a9a7522632f9515e4eea486d0 (verified)
objective: binary, 7 features, 200 trees, classes [legit phish]
trained:   3000 rows (3000 grew trees), data hash 683d819ea419a9ce8645723a3a7df29a67e4f835da50a7be5d67fc8367469002
params:    rounds 200, depth 4, lr 0.1, bins 255, lambda 1, subsample 1, early stop off, seed 1
conformal: alpha 0.1 (sets hold the true class at least 90% of the time), mode class, 1500 calibration rows, data hash 5c2419571b5bf01810cf550f2f269817a6b5c3c1c21b09c9f8013f973a28cc80
  ... (the class thresholds, as in step 5)
feature                         train min    train max     seen  missing         gain
domain_age_days                         1         6993     3000        0       1025.2
...
```

Log the hash and the cut with each decision. Training is deterministic on one
platform: these files and flags give this hash on arm64 every time. On amd64
the hash differs, because floating-point rounding differs in the last bits
(probably because arm64 fuses some multiply-adds); every number printed above
was the same there. Pin the hash of the model file you deploy, not one from a
retrain on another machine. The same saved model gave the same predictions on
both.

## The same over HTTP

```sh
mkdir -p models && cp model.json models/phish.json
grove serve -dir models &        # loopback only; it has no authentication
curl -s -X POST 'localhost:8080/load?name=phish'
```

Rows go as JSON, one array per row in the model's feature order, with `null`
for a missing value (`fastflux` and `noips` from `review.csv`):

```
$ curl -s localhost:8080/why -d '{"features":[[12,5,14,33,1,1,1.585],[25,10,null,34,1,1,2.75]]}' \
    | jq -c '.rows[] | {label, status, top: .explanation.contribs[0].name}'
{"label":"phish","status":"determined","top":"domain_age_days"}
{"label":"legit","status":"unresolved","top":"ip_count"}
```

To train over HTTP instead, send labels as `0` (legit) and `1` (phish) with
`"classes": ["legit","phish"]`; see [../latency/README.md](../latency/README.md)
for a full HTTP session, and [docs/howto.md](../../../docs/howto.md) for every
endpoint.
