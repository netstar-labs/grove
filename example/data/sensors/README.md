# Sensors: a multiclass model with uncertain labels

Each row is one reading from a machine: ambient temperature, motor current,
speed, hours since service, motor temperature and vibration, and its `state`:
`normal`, `overheat` or `bearing_wear`. Unlike the phishing data, the labels are
soft. Near a boundary either label is plausible, as in real fault data where
engineers disagree:

- overheat becomes likely as `temperature_c` passes 85;
- bearing wear becomes likely as `vibration_rms` passes 4.5;
- the state is drawn from the softmax of (0, (temperature − 85)/3,
  (vibration − 4.5)/0.5), so at 86 °C a reading is overheat only a little more
  often than normal.

The motor temperature follows load and ambient temperature, and worn bearings
add heat: two classes overlap where hot, high-vibration readings live. This is
what conformal sets are for. All output below is real; run the commands from
this directory. It was produced on arm64. A retrain on amd64 grows some
different trees (near-ties between splits tip the other way), so there the gain
table, the model hash and a few probabilities differ slightly (by up to 0.011
on the test rows); every other line quoted here, and every predicted class,
status and set, was the same. The phishing walkthrough explains each step in more detail; this
one covers what is different with three classes.

## Train and evaluate

```
$ head -3 train.csv
source,ambient_c,current_amps,rpm,hours_since_service,temperature_c,vibration_rms,state
train-00001,33.4,30.4,1552,3646,62.6,4.58,normal
train-00002,21.9,21.0,2686,1835,44.4,3.44,normal

$ grove train -in train.csv -target state -rounds 150 -depth 4 -out model.json
trained multiclass model: 3000 rows, 6 features, 3 classes [bearing_wear normal overheat], 450 trees -> model.json
top features by gain:
  temperature_c                3435.1
  vibration_rms                2840.2
  hours_since_service          692.8
  rpm                          653.1
  ambient_c                    595.0
  current_amps                 564.9

$ grove eval -model model.json -in test.csv -target state
in-sample check: no training rows found (of 102 sampled rows)
accuracy: 0.8027 (1204/1500)
log loss: 0.4669
class              precision    recall        f1  support
bearing_wear           0.555     0.344     0.425      221
normal                 0.853     0.915     0.883     1136
overheat               0.614     0.622     0.618      143
macro-F1: 0.6418
actual→predicted:
  bearing_wear→bearing_wear    76
  bearing_wear→normal          131
  bearing_wear→overheat        14
  normal→bearing_wear          55
  normal→normal                1039
  normal→overheat              42
  overheat→bearing_wear        6
  overheat→normal              48
  overheat→overheat            89
```

Three classes make three models' worth of trees (150 rounds × 3 = 450). 80%
accuracy looks poor, but the labels themselves are uncertain: guessing the most
likely class under the true rule would score about 83% on these rows. When
labels are this soft, a single predicted class hides the uncertainty, and a set
shows it.

`grove tune` is for binary models: on this one it says
`tune needs a binary model, this one is multiclass`.

## Conformal sets: "the model cannot tell these apart"

```
$ grove calibrate -model model.json -in calib.csv -target state -alpha 0.1
in-sample check: no training rows found (of 107 sampled rows)
conformal: alpha 0.1 (sets hold the true class at least 90% of the time), mode class, 1500 calibration rows, data hash 72c91a8ba866362ba4153880b66bef72ffd8c254570e82c2c5c07674ac5c1c00
  class                    rows  in the set when P(class) is at least
  bearing_wear              222  0.0547027
  normal                   1115  0.522763
  overheat                  163  0.115197
wrote model.json: hash 576c03195435b4bf22b29611118d5fe9fcdabc97f7b635c7bdf8115a09c106fe (was 3b0a3245455d60b01cb182d3222ba69e66763e123d0c1727bbb168d1c55094f0); the scores are unchanged, so a cut tuned before still holds, but re-pin the hash

$ grove coverage -model model.json -in test.csv -target state
in-sample check: no training rows found (of 102 sampled rows)
coverage, promised at least 90% (alpha 0.1, mode class):
  true class               rows  covered  coverage
  all rows                 1500     1341     89.4%
  bearing_wear              221      194    87.78%
  normal                   1136     1028    90.49%
  overheat                  143      119    83.22%
sets: 972 with one class, 528 with two or more, 0 empty; mean size 1.359
  {bearing_wear} alone      140 rows, 75 truly bearing_wear (53.57%)
  {normal} alone            712 rows, 678 truly normal (95.22%)
  {overheat} alone          120 rows, 81 truly overheat (67.5%)
  coverage is a promise about the true class being in the set, not that a one-class set is right
```

- **Over a third of readings get two classes.** That is the honest answer for
  soft labels, and the reading goes to an engineer instead of being forced into
  one class.
- **Overheat came in at 83.2%** against a promise of 90%. The promise is on
  average over calibration draws, and `coverage` marks a class short only when
  the shortfall exceeds two standard errors, counting both the 143 test rows and
  the 163 calibration rows. This one is just inside that line: 6.8 points short
  against a limit of 6.9. On your own data, a class that stays short on fresh
  rows means recalibrate.
- **`{normal}` alone is the only set worth clearing automatically**, and only if
  you can accept what it misses: 95.2% of those readings were normal, and the
  bound from [docs/usecases.md](../../../docs/usecases.md) allows up to 5.1% to
  be faults (0.1 × 364 ÷ 712). A fault class alone is right only half to
  two-thirds of the time.

```
$ grove predict -model model.json -in test.csv -assess -set | head -6
source,predicted,probability,status,set
test-00001,normal,0.6828,determined,{bearing_wear|normal}
test-00002,overheat,0.9713,determined,{overheat}
test-00003,normal,0.9051,determined,{bearing_wear|normal}
test-00004,normal,0.9982,determined,{normal}
test-00005,normal,0.9967,determined,{normal}
```

Row 3 is predicted normal at 90.5%, but bearing wear stays in its set: it was a
close call by the calibration rows' standard.

## Explain single readings

[`review.csv`](review.csv) holds six hand-made readings. Their `state` column is
the likely state, empty where it is a toss-up or a reading is missing.

```
$ grove why -model model.json -in review.csv -top 3
...
row 4 (unclear): predicted bearing_wear, P = 0.3812
set at 90%: {bearing_wear|overheat}; the model cannot tell these apart at this level
status: determined (every feature this row's paths read is inside the training data)
why (Shapley values, raw score of bearing_wear: bias -1.9471, total -1.1208):
    +1.2316  vibration_rms = 4.7
    -0.2964  temperature_c = 86
    -0.0871  rpm = 2400
  ... 3 more
...
row 5 (dropout): predicted normal, P = 0.9998
set at 90%: {normal}
status: unresolved; the model has no evidence for this row:
  vibration_rms = missing: missing, and training never saw it missing where this path reads it
...
row 6 (furnace): predicted overheat, P = 0.9902
set at 90%: {overheat}
status: outsideScope; the model has no evidence for this row:
  temperature_c = 140: above training maximum 99.8
...
```

- `unclear` is near both boundaries (86 °C, vibration 4.7). The model leans to
  bearing wear at only 38%, and the set says what the engineer needs to know:
  bearing wear or overheat, not normal. For a multiclass model the explanation
  is of the predicted class's raw score.
- `dropout` lost its vibration sensor (an empty cell). The model is 99.98% sure
  it is normal and the set is `{normal}`, yet the status is `unresolved`:
  training never saw vibration missing, so that confidence rests on nothing.
  **The set alone would have cleared this reading; the status catches it.**
  Check both.
- `furnace` reads 140 °C, beyond any training reading. Overheat is the obvious
  answer and the model gives it, but `outsideScope` says the model is
  extrapolating: here the extrapolation is right, and it still deserves a person.

## Sweeps hold the other features fixed

```
$ grove sweep -model model.json -in review.csv -source steady -feature temperature_c
temperature_c for row 1 (value 56), other features fixed
training range [30.8, 99.8]
  values                             class                 score
  (-inf, 36.8]                       normal               0.9815
  ... (78 more intervals, all normal)
  (90.75, 90.95]                     normal               0.6549
  (90.95, 91.45]                     normal               0.6547
  (91.45, 93.15]                     overheat             0.6422  * class changes
  (93.15, +inf)                      overheat             0.6767
  missing                            normal               0.9815
```

The rule says overheat becomes the likeliest state at 85 °C; for this reading
the model switches at 91.45. Two things make the gap:

- **The sweep holds the reading's 35 A current fixed**, and in this data no
  reading at 33 to 37 A is hotter than 75.1 °C: temperature follows current.
  Above that, the sweep reads a region the model never saw at this current.
  Sweeping the same reading at 62 A and 33 °C ambient, where 88 °C is an
  ordinary temperature, moves the switch to 88.2, about 3 °C closer.
- **The model blurs the boundary.** Near 85 °C the true chance of overheat is
  only 50–70%, and each degree holds a few dozen training rows, so the trees
  place the boundary between about 84 and 88 °C depending on the other
  features, where the rule says 85 for all of them.

Sweeps, flips and counterfactuals can all visit combinations that do not occur;
check that a suggested change is physically possible before reading anything
into it, and expect a learned boundary to be a few units off where the labels
are uncertain.
