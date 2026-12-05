# Trading: time-ordered rows, a faint signal and a market that changes

> **Synthetic data, not a strategy.** SYN-A to SYN-H are made-up instruments,
> the signal in them is planted by [the generator](../gen/trading.go), and
> nothing here is investment advice. Real markets have no rule this simple, and
> a model that worked on past prices can stop working without notice. The
> lessons below are about evaluating any model on rows that arrive in time
> order.

Each row is one instrument on one weekday: a few indicators computed from its
past prices, and what happened over the next ten trading days.

| column | meaning |
| --- | --- |
| `source` | instrument and date, such as `SYN-C/2025-08-14`; a name, not a feature |
| `ret_5d`, `ret_20d` | % change of the close over the last 5 and 20 days |
| `rsi_14` | 14-day relative strength index, 0 to 100 (simple averages) |
| `volatility_20d` | standard deviation of the last 20 daily returns, in % |
| `support_gap_pct` | how far the close is above its 60-day low, in % |
| `resistance_gap_pct` | how far the close is below its 60-day high, in % |
| `volume_ratio` | today's volume over its 20-day average |
| `close` | the price itself, left in on purpose (see step 2) |
| `signal` | **label**: `buy` if the close ten days later is more than 3% higher, `sell` if more than 3% lower, `hold` otherwise |
| `buy` | **label**: `yes` when `signal` is `buy` |

How the prices were made:

- every day's return is a market move shared by all eight instruments, plus the
  instrument's own noise and a steady drift (4% to 32% a year);
- **one weak planted signal, mean reversion at the edges:** the day after RSI
  falls below 35 within 3% of the 60-day low, the instrument drifts up 1.2%; the
  day after RSI rises above 65 within 3% of the 60-day high, it drifts down
  1.2%. Daily noise is about 1%, so the signal moves the odds, never the
  outcome;
- the market is calm from 2021 to 2024 and **half again as volatile in 2025**.

The files split the rows by date, as a model in use would meet them:

| file | dates | rows | used for |
| --- | --- | --- | --- |
| `train.csv` | 2021 to 2023 | 6160 | training |
| `calib.csv` | 2024 | 2016 | tuning and calibration |
| `recent.csv` | January to June 2025 | 952 | recalibration after the market changed |
| `test.csv` | July to December 2025 | 976 | the future |
| `shuffled-train.csv`, `shuffled-test.csv` | 2021 to 2024, shuffled 3:1 | 6132, 2044 | the wrong way, for step 1 |

A row's label looks ten trading days ahead, so the last ten days of each split
are dropped (purged): their labels would be made of the next split's prices.
The last ten days of 2025 have no label at all.

All output below is real; run the commands from this directory. It was produced
on arm64. On amd64 every line quoted here came out the same except one: on a CPU
with FMA, such as the Linux machine the tests run on, step 1's log loss with
`close` is 0.8482 (Go's `math.Exp` takes a fused path there). The model hashes,
which are not quoted, differ too.

```
$ head -3 train.csv
source,ret_5d,ret_20d,rsi_14,volatility_20d,support_gap_pct,resistance_gap_pct,volume_ratio,close,signal,buy
SYN-A/2021-01-04,-3.04,0.13,49.9,1.07,4.96,3.29,0.51,102.98,hold,no
SYN-A/2021-01-05,-0.50,2.42,43.2,0.98,5.36,2.90,0.89,103.37,buy,yes
```

## 1. A random split flatters the model

Most tutorials shuffle the rows and hold out a quarter. Do that with the
2021–2024 rows:

```
$ grove train -in shuffled-train.csv -target signal -ignore source,buy -rounds 100 -depth 3 -out shuffled.json
trained multiclass model: 6132 rows, 8 features, 3 classes [buy hold sell], 300 trees -> shuffled.json
...
$ grove eval -model shuffled.json -in shuffled-test.csv -target signal
in-sample check: no training rows found (of 71 sampled rows)
accuracy: 0.7295 (1491/2044)
log loss: 0.6676
...
```

Now the same features and settings, trained on 2021–2023 and scored on 2024:

```
$ grove train -in train.csv -target signal -ignore source,buy -rounds 100 -depth 3 -out with-close.json
trained multiclass model: 6160 rows, 8 features, 3 classes [buy hold sell], 300 trees -> with-close.json
...
$ grove eval -model with-close.json -in calib.csv -target signal
in-sample check: no training rows found (of 94 sampled rows)
accuracy: 0.6220 (1254/2016)
log loss: 0.8485
...
```

Compare each with always answering `hold`, the most common label:

| split | accuracy | always `hold` | difference |
| --- | --- | --- | --- |
| shuffled | 72.95% | 72.46% (1481/2044) | +0.5 points |
| by date | 62.20% | 69.64% (1404/2016) | **−7.4 points** |

The shuffled split says the model is a little better than doing nothing. The
date split says it is clearly worse. Only the second is the question you care
about, because you will use the model on days after the ones it learned from.
Most of the difference comes from one column, `close` (step 2): in a shuffled
split every price level in the test rows also appears in training, so a model
that leans on the level is never caught out. Without `close` a small gap
remains (+0.7 points over always-`hold` shuffled, none by date), small enough
to be chance. Its likely source is still worth knowing: a shuffled test row
has training rows from the day before and after, whose ten-day labels overlap
its own, and rows from the same day for the other instruments, which shared
its market move. A row from the future has no such neighbours.

## 2. Assess shows a feature that does not carry over

`predict -assess` checks each row against the training data's range, before
any label exists. On the July–December 2025 rows:

```
$ grove predict -model with-close.json -in test.csv -assess | cut -d, -f4 | tail -n +2 | tr ';' '\n' | grep -o '^ [a-z_0-9]*:' | sort | uniq -c | sort -rn
 473  close:
 295  volatility_20d:
  16  ret_5d:
  14  resistance_gap_pct:
  12  ret_20d:
   9  support_gap_pct:
```

(Each `outsideScope` status names every feature out of range; the pipeline
counts the names. The spacing is macOS `uniq -c`; GNU `uniq` pads wider.) Prices drift, so half the 2025 rows trade at levels the
model never saw, and even in 2024, 247 rows were outside its training price
range. A price level says when a row is from, not what comes next; the other
columns are changes and ratios, which mean the same at 50 or 250. Drop it:

```
$ grove train -in train.csv -target signal -ignore source,buy,close -rounds 100 -depth 3 -out model.json
trained multiclass model: 6160 rows, 7 features, 3 classes [buy hold sell], 300 trees -> model.json
...
$ grove eval -model model.json -in calib.csv -target signal
in-sample check: no training rows found (of 68 sampled rows)
accuracy: 0.6959 (1403/2016)
log loss: 0.7522
class              precision    recall        f1  support
buy                    0.473     0.108     0.175      325
hold                   0.709     0.957     0.815     1404
sell                   0.522     0.084     0.144      287
macro-F1: 0.3780
actual→predicted:
  buy→buy                      35
  buy→hold                     290
  hold→buy                     38
  hold→hold                    1344
  hold→sell                    22
  sell→buy                     1
  sell→hold                    262
  sell→sell                    24
```

Log loss improves from 0.8485 to 0.7522. The shuffled split could not have
told you to do this: without `close` its accuracy is 0.7319, about what it was
with it.

Accuracy now ties always-`hold`, and that is expected. Even where the planted
rule fires, the next ten days are more often inside ±3% than not (56% to 57%
of those training rows are `hold`), so the most likely label is `hold` almost
everywhere and a model that picks the most likely label says `hold`. **Accuracy
cannot see a faint edge.** The precision can: when this model says `buy` it is
right 35 times in 74 (47%), where only 16% of 2024 rows were buys.

## 3. Choose the cut from a payoff, not from 0.5

The binary `buy` target asks one question: will the close rise more than 3%?
Suppose a winning buy earns 3 units and any other buy loses 1. `tune` minimizes
false positives × `-fp-cost` + false negatives × `-fn-cost`; since every
actual winner is either caught or missed, that is the same as maximizing
3 × winners caught − 1 × losers bought, so set the costs to the payoff:

```
$ grove train -in train.csv -target buy -ignore source,signal,close -rounds 100 -depth 3 -out buy.json
trained binary model: 6160 rows, 7 features, 2 classes [no yes], 100 trees -> buy.json
...
$ grove tune -model buy.json -in calib.csv -target buy -metric cost -fp-cost 1 -fn-cost 3
in-sample check: no training rows found (of 82 sampled rows)
best cut for cost: predict yes when P(yes) >= 0.241887 (log-odds -1.14236)
  every cut in (0.24183, 0.241943] gives the same counts; 1 other interval(s) tie
  at the best cut          TP 164  FP 268  TN 1423  FN 161   precision 0.3796  recall 0.5046  F1 0.4333  FPR 0.1585
  at 0.5, for comparison   TP 33  FP 33  TN 1658  FN 292   precision 0.5000  recall 0.1015  F1 0.1688  FPR 0.0195
...
```

At 0.5 the model buys 66 times and nets 3 × 33 − 33 = 66 units. At 0.24 it buys
432 times, is wrong more often than right, and nets 3 × 164 − 268 = 224: with
winners paying three times what losers cost, a buy is worth taking at any
chance above 25%. Change the payoff and the cut moves with it.

`predict` prints the probability of the predicted class, so P(yes) is that
probability when the prediction is `yes` and one minus it otherwise. Apply the
2024 cut to every period:

```
$ for f in calib recent test; do grove predict -model buy.json -in $f.csv | paste -d, - <(cut -d, -f11 $f.csv) | awk -F, -v cut=0.241887 -v f=$f 'NR>1 { p = $2 == "yes" ? $3 : 1 - $3; rows++; up += $4 == "yes"; if (p >= cut) { n++; w += $4 == "yes" } } END { printf "%-7s %4d rows, %4.1f%% winners; %3d buys, %3d winners (%4.1f%%), payoff %+d\n", f, rows, 100*up/rows, n, w, 100*w/n, 3*w - (n-w) }'; done
calib   2016 rows, 16.1% winners; 432 buys, 164 winners (38.0%), payoff +224
recent   952 rows, 27.9% winners; 151 buys,  65 winners (43.0%), payoff +109
test     976 rows, 26.2% winners;  50 buys,  23 winners (46.0%), payoff +42
```

The 2024 line is where the cut was tuned, so it flatters; the two 2025 lines
are the honest test. The cut is 0.242 rather than the 0.25 the payoff implies
because it is fitted to a finite set of rows. The payoff also leaves out
trading costs, and it counts each row as a separate trade although the ten-day
holds overlap and the eight instruments move together.

The ranking held up in 2025: the buys it took won more often than buys at
random would have. But the model took far fewer of them, 50 in the second half
of 2025 against 432 in 2024, while winners became more common. The reason is
one feature's thin tail: 47 training rows have `volatility_20d` above 1.605,
and none of them was a buy, so the model learned "very volatile, not a buy".
In the second half of 2025, 494 of the 976 rows are that volatile, and 137 of
them were buys. The flip in step 6 shows the same cliff on one row. The next
step shows how to see this coming without labels.

## 4. The market changed, and the labels with it

The labels use a fixed ±3% band. In a calmer market fewer ten-day moves leave
it; when volatility rises, more do:

```
$ for f in train calib recent test; do echo "$f $(cut -d, -f10 $f.csv | tail -n +2 | sort | uniq -c | tr -s ' \n' ' ')"; done
train  863 buy 4554 hold 743 sell 
calib  325 buy 1404 hold 287 sell 
recent  266 buy 497 hold 189 sell 
test  256 buy 595 hold 125 sell 
```

`hold` falls from 74% of training rows to 52% in the first half of 2025. The
model's learned odds come from the calm years, so they are now wrong in a
direction you could not see in any 2024 score. Assess saw it before any 2025
label existed:

```
$ grove predict -model model.json -in test.csv -assess | cut -d, -f4 | tail -n +2 | sed 's/; .*//' | sort | uniq -c | sort -rn
 668 determined
 308 outsideScope
```

With `close` gone, almost all of those 308 are `volatility_20d` above anything
in training (295 rows). A model met with a market it never saw should have a
person look at it, whatever its probabilities say. On the multiclass test the
cost shows up plainly: `accuracy: 0.5830 (569/976)` against 61.0% for always
`hold`, and of the 256 rows that were buys the model finds 3 (`buy→buy 3` in
`grove eval -model model.json -in test.csv -target signal`).

## 5. Conformal sets need calibration rows like the future

Calibrate on 2024 and check the promise on late 2025:

```
$ grove calibrate -model model.json -in calib.csv -target signal -alpha 0.1
...
$ grove coverage -model model.json -in test.csv -target signal
in-sample check: no training rows found (of 41 sampled rows)
coverage, promised at least 90% (alpha 0.1, mode class):
  true class               rows  covered  coverage
  all rows                  976      715    73.26%
  buy                       256      125    48.83%  < below the promise by more than sampling explains
  hold                      595      476       80%  < below the promise by more than sampling explains
  sell                      125      114     91.2%
sets: 284 with one class, 692 with two or more, 0 empty; mean size 1.870
  {buy} alone                12 rows, 5 truly buy (41.67%)
  {hold} alone              114 rows, 60 truly hold (52.63%)
  {sell} alone              158 rows, 47 truly sell (29.75%)
  coverage is a promise about the true class being in the set, not that a one-class set is right
```

The promise holds only when calibration rows are like the rows you check, and
2024 is not like late 2025: a 90% promise delivered 73%. Recalibrate on the
first half of 2025, which you would have by July:

```
$ cp model.json model-2025.json
$ grove calibrate -model model-2025.json -in recent.csv -target signal -alpha 0.1
...
$ grove coverage -model model-2025.json -in test.csv -target signal
in-sample check: no training rows found (of 41 sampled rows)
coverage, promised at least 90% (alpha 0.1, mode class):
  true class               rows  covered  coverage
  all rows                  976      857    87.81%
  buy                       256      227    88.67%
  hold                      595      511    85.88%  < below the promise by more than sampling explains
  sell                      125      119     95.2%
sets: 90 with one class, 886 with two or more, 0 empty; mean size 2.418
  {buy} alone                 5 rows, 2 truly buy (40%)
  {hold} alone                2 rows, 1 truly hold (50%)
  {sell} alone               83 rows, 28 truly sell (33.73%)
  coverage is a promise about the true class being in the set, not that a one-class set is right
```

- **Coverage recovers most of the way by giving up precision.** Nine sets in
  ten now hold two or three classes: the model, honestly calibrated, mostly
  cannot tell the three outcomes apart in this market.
- **`hold` is still short**, and we have not isolated why. The first and second
  halves of 2025 are different stretches of one market path, so they need not
  be alike; and the check counts rows as independent, while here eight
  instruments share each day's market move and each label spans ten days.
- **A one-class set is not a confident call.** `{sell}` alone was right 29.75%
  and then 33.73% of the time, wrong about two times in three. That is still
  better than the 12.8% of test rows that were sells (125 of 976), but a lift
  is what step 3's payoff cut measures; coverage does not.

## 6. Explain one call

`SYN-G/2025-10-23` is a row where the planted rule fires: RSI 30.8, at its
60-day low. Explain the buy model's call at the tuned cut:

```
$ grove why -model buy.json -in test.csv -source SYN-G/2025-10-23 -margin -1.14236 -top 4
row 815 (SYN-G/2025-10-23): predicted yes, P(yes) = 0.5558, cut at log-odds -1.14236
status: determined (every feature this row's paths read is inside the training data)
why (Shapley values, log-odds of yes: bias -1.8402, total +0.2243):
    +0.7223  rsi_14 = 30.8
    +0.5686  ret_5d = -1.83
    +0.4188  resistance_gap_pct = 9.11
    +0.3432  support_gap_pct = 0
  ... 3 more
nearest flips (one feature changed at a time; other features fixed):
  ret_5d               -1.83: up past 0.945 -> no (0.2312) for (0.945, 1.075]  [0.176 of range]
  volatility_20d       1.34: up past 1.605 -> no (0.1851) for (1.605, +inf)  [0.225 of range]
  rsi_14               30.8: up past 71.95 -> no (0.2006) for (71.95, +inf)  [0.54 of range]
```

The low RSI and the zero support gap push toward `yes`, as the planted rule
says they should. The flips answer "how close was this to a different call":
a five-day gain of about 1% instead of a 1.8% loss would have made it a `no`.
The step 3 cliff is here too: `volatility_20d` above 1.605 drops P(yes) to
0.185. This row's `buy` label is `no`: the price did not rise 3%. Even a
well-calibrated 56% call is wrong 44% of the time (and this model's 2025
probabilities are not well calibrated). One losing trade says nothing about
the model; only many calls can.

A sweep shows what the model learned about one feature, holding the rest of
the row fixed:

```
$ grove sweep -model buy.json -in test.csv -source SYN-G/2025-10-23 -feature support_gap_pct -margin -1.14236
support_gap_pct for row 815 (value 0), other features fixed, cut at log-odds -1.14236
training range [0, 16.48]
  values                             class                P(yes)
  (-inf, 0.465]                      yes                  0.5558  <- this row
  (0.465, 0.515]                     yes                  0.5369
  (0.515, 0.805]                     yes                  0.4828
  (0.805, 1.175]                     yes                  0.4534
  (1.175, 2.535]                     yes                  0.4453
  (2.535, 2.855]                     yes                  0.4380
  (2.855, 2.945]                     yes                  0.3919
  (2.945, 3.265]                     yes                  0.3856
  (3.265, 3.395]                     yes                  0.3587
  (3.395, 3.765]                     yes                  0.3761
  (3.765, 7.045]                     yes                  0.3988
  (7.045, 8.485]                     yes                  0.4536
  (8.485, 9.555]                     yes                  0.4694
  (9.555, 10.655]                    yes                  0.4682
  (10.655, +inf)                     yes                  0.3732
  missing                            yes                  0.5558
```

P(yes) is highest at the low and falls in small steps to its lowest just past
3%, the planted rule's edge, blurred as in the sensors walkthrough. It rises
again from 7 to 10.7, which no rule in the generator explains: trees fit some
noise too, and a sweep shows it as faithfully as the signal. `grove counterfactual` also
works here, but its answers are changes to a market's RSI or recent return:
nobody can make them, so for this data the sweep and the flips are the useful
questions.

## What carries over to real data

- **Split by time**, and purge the rows whose labels reach into the next split.
- **Compare with a baseline** that does nothing clever, on the same rows.
- **Leave out levels that drift** (prices, counts that grow); use changes and
  ratios, and let `-assess` tell you when a feature has left its range.
- **Judge a faint edge by precision or payoff,** not accuracy, and choose the
  cut from what a right and a wrong call are worth.
- **Expect the world to change.** Watch the share of `outsideScope` rows and
  recalibrate on recent data; a calibration from a calmer period promises what
  it can no longer deliver.
