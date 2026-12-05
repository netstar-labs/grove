# Fraud: rare positives, a leaked column and rows that come in groups

Each row is one card purchase. The cards are synthetic (C0001 onwards; no real
issuer, card number or person), and so is everything they buy. About one
purchase in 35 is fraud, and the columns are what a payment system would
know at the moment of purchase, plus one it would not.

| column | meaning |
| --- | --- |
| `source` | card and purchase, such as `C0042/07`; a name, not a feature |
| `amount` | the purchase, in currency units |
| `amount_ratio` | the amount over this card's typical purchase |
| `hour` | hour of day, 0 to 23 |
| `distance_km` | how far from the cardholder's home |
| `foreign` | 1 when abroad |
| `new_merchant` | 1 when the card has not used this merchant before |
| `merchant_risk` | a score for the merchant's category, 0 to 1 |
| `txns_24h` | the card's purchases in the previous 24 hours |
| `card_age_days`, `credit_limit` | describe the card, not the purchase |
| `chargeback_filed` | 1 when the cardholder later disputed the purchase (see step 2) |
| `fraud` | **label**: `yes` or `no` |

How the data was made ([the generator](../gen/fraud.go)):

- 2400 cards make 4 to 13 honest purchases each over 90 days: mostly by day,
  close to home, near the card's typical amount, sometimes several in a few
  hours on a shopping trip. About one cardholder in eight travels, and their purchases
  far from home look like fraud.
- About 6% of cards are compromised: a **burst** of two to six fraudulent purchases
  arrives within hours. Fraud differs in degree, not kind: larger amounts or a
  tiny test charge first, more often far away, at any hour, at new merchants,
  at riskier ones. One fraudster makes the whole burst from one place, so its
  purchases look alike.
- `chargeback_filed` is set for 92% of fraud and 0.4% of honest purchases, as
  disputes are; it is known only weeks after the purchase.

The files split the **cards** in a ratio of 2 to 1 to 1: a card's purchases
are all in one file.

| file | cards | purchases | fraud |
| --- | --- | --- | --- |
| `train.csv` | 1200 | 10446 | 284 |
| `calib.csv` | 600 | 5111 | 126 |
| `test.csv` | 600 | 5187 | 174 |
| `review.csv` | | 4 hand-made purchases | |

All output below is real; run the commands from this directory. It was produced
on arm64; on amd64 every line quoted here came out the same, and only the model
hashes, which are not quoted, differed.

```
$ head -3 train.csv
source,amount,amount_ratio,hour,distance_km,foreign,new_merchant,merchant_risk,txns_24h,card_age_days,credit_limit,chargeback_filed,fraud
C0001/01,71.88,1.18,12,2,0,0,0.20,0,89,1500,0,no
C0001/02,39.51,0.65,13,2,0,0,0.28,1,89,1500,0,no
```

## 1. Accuracy is the wrong number

On the test cards, 5013 of 5187 purchases are honest: answering `no` every
time scores 96.65% accuracy and catches nothing. The accuracies below all lie
between 97% and 99.6% while the share of fraud caught runs from 17% to 91%:
accuracy hides the one difference that matters. Watch the `yes` row's
precision and recall instead: of the purchases flagged, how many were fraud,
and of the fraud, how much was flagged.

## 2. A column from the future

Train on every column:

```
$ grove train -in train.csv -target fraud -ignore source -rounds 200 -depth 4 -out leak.json
trained binary model: 10446 rows, 11 features, 2 classes [no yes], 200 trees -> leak.json
top features by gain:
  chargeback_filed             5792.7
  distance_km                  264.8
  merchant_risk                244.4
...
$ grove eval -model leak.json -in test.csv -target fraud
in-sample check: no training rows found (of 102 sampled rows)
accuracy: 0.9958 (5165/5187)
log loss: 0.0194
class              precision    recall        f1  support
no                     0.997     0.999     0.998     5013
yes                    0.958     0.914     0.935      174
...
```

91% of fraud caught at 96% precision, and one column carries twenty times the
gain of the next. That is the signal to ask: **is this column known when the
decision is made?** A chargeback comes weeks after the purchase. At the moment
of purchase it is always 0, so score the test rows that way:

```
$ awk -F, 'BEGIN { OFS = "," } NR > 1 { $12 = 0 } 1' test.csv > test-now.csv
$ grove eval -model leak.json -in test-now.csv -target fraud
in-sample check: no training rows found (of 106 sampled rows)
accuracy: 0.9720 (5042/5187)
log loss: 0.1511
class              precision    recall        f1  support
no                     0.972     1.000     0.986     5013
yes                    0.968     0.172     0.293      174
...
```

Recall falls from 91.4% to 17.2%. The model learned "fraud is what gets
disputed", which is true and useless at the till. Drop the column; from here on
every model is trained with `-ignore source,chargeback_filed`.

## 3. Split by card, not by purchase

The obvious way to hold out rows is to take every fourth purchase:

```
$ awk 'NR == 1 || NR % 4' train.csv > rows-train.csv
$ awk 'NR == 1 || NR % 4 == 0' train.csv > rows-test.csv
$ grove train -in rows-train.csv -target fraud -ignore source,chargeback_filed -rounds 200 -depth 4 -out rows.json
trained binary model: 7835 rows, 10 features, 2 classes [no yes], 200 trees -> rows.json
...
$ grove eval -model rows.json -in rows-test.csv -target fraud
in-sample check: no training rows found (of 82 sampled rows)
accuracy: 0.9916 (2589/2611)
log loss: 0.0247
class              precision    recall        f1  support
no                     0.994     0.998     0.996     2540
yes                    0.902     0.775     0.833       71
...
```

The same model on cards it has never seen:

```
$ grove eval -model rows.json -in calib.csv -target fraud
in-sample check: no training rows found (of 180 sampled rows)
accuracy: 0.9851 (5035/5111)
log loss: 0.0566
class              precision    recall        f1  support
no                     0.987     0.998     0.992     4985
yes                    0.879     0.460     0.604      126
...
```

Recall 77.5% on held-out purchases, 46.0% on held-out cards, and log loss more
than twice as high. Holding out every fourth purchase leaves the rest of each
card in training, and the model can recognize what it has seen: a burst's
purchases look alike, and `card_age_days` and `credit_limit` nearly name the
card. Both matter. Without those two columns the gap narrows but stays (log
loss 0.0275 against 0.0464, recall 74.6% against 54.8%).
New fraud comes on cards the model has not seen: **split by the unit that
repeats** (card, customer, device, patient), so each unit's rows are all on one
side. The in-sample check does not catch this; no row is in both files, only
its near-twin.

## 4. How many rounds: the knobs, and a trap in early stopping

Rounds, depth and learning rate decide how closely the trees fit the training
rows. Too few and the model misses patterns; too many and it learns noise.
Score the calibration cards at several round counts:

```
$ for n in 25 50 100 200 400 800; do grove train -in train.csv -target fraud -ignore source,chargeback_filed -rounds $n -depth 4 -out r.json > /dev/null; echo "$n rounds: $(grove eval -model r.json -in calib.csv -target fraud | grep 'log loss')"; done
25 rounds: log loss: 0.0498
50 rounds: log loss: 0.0445
100 rounds: log loss: 0.0456
200 rounds: log loss: 0.0527
400 rounds: log loss: 0.0637
800 rounds: log loss: 0.0755
```

Best near 50; the 200 used above was already fitting noise. `-earlystop`
automates the search: it holds out `-valfrac` of the training rows, adds trees
while their loss improves, and stops `-earlystop` rounds after the best one.

```
$ grove train -in train.csv -target fraud -ignore source,chargeback_filed -rounds 3000 -depth 4 -earlystop 30 -valfrac 0.2 -out es.json
trained binary model: 10446 rows, 10 features, 2 classes [no yes], 279 trees -> es.json
...
$ grove eval -model es.json -in calib.csv -target fraud
in-sample check: no training rows found (of 140 sampled rows)
accuracy: 0.9849 (5034/5111)
log loss: 0.0569
...
```

It kept 279 trees, worse on new cards than 50. Other settings do no better:
`-earlystop 10` kept 250 trees, `-valfrac 0.1` kept 325 and `-earlystop 100`
kept 517, every one worse on the calibration cards than 50 rounds. **The
hold-out is random purchases**, so it has step 3's problem: a burst's siblings sit on both sides,
and more trees keep helping it recognize them. Early stopping is only as honest
as its hold-out.

**`-valgroup`** makes the hold-out whole groups. The card is the part of
`source` before the slash, so put it in a column of its own first; the column
`-valgroup` names is not a feature.

```
$ awk -F, 'BEGIN { OFS = "," } NR == 1 { print $0, "card"; next } { split($1, c, "/"); print $0, c[1] }' train.csv > train-card.csv
$ grove train -in train-card.csv -target fraud -ignore source,chargeback_filed -rounds 3000 -depth 4 -earlystop 30 -valfrac 0.2 -valgroup card -out es.json
trained binary model: 10446 rows, 10 features, 2 classes [no yes], 53 trees -> es.json
early-stopping hold-out: 247 of 1200 groups (2089 rows)
...
$ grove eval -model es.json -in calib.csv -target fraud | grep 'log loss'
log loss: 0.0483
```

It held out 247 whole cards, 2089 purchases (20% of them, skipping any card
that would overshoot), and kept 53 trees. `-earlystop 10` and `-earlystop 100`
stop at the same 53; `-valfrac 0.1` kept 30 trees (log loss 0.0520) and
`-valfrac 0.3` kept 44 (0.0498). `grove info` records the hold-out as "early
stop 30 rounds on a 0.2 hold-out of 247 whole groups".

`-seed` picks which cards are held out, and the count moves with it. Over seeds
1 to 10, whole cards kept 19 to 117 trees, with log loss 0.0476 to 0.0559 on
the calibration cards; random purchases kept 279 to 489, at 0.0569 to 0.0723,
worse at every seed. The 50 rounds chosen by hand score 0.0445, but they were
chosen on these same calibration cards, and their trees grew on every training
card, where early stopping's grew on 80%.

When rows come in groups, hold out groups: with `-valgroup`, or by choosing the
round count on separate cards, as the loop above does. Keep the test cards for
the end. (This
walkthrough uses the calibration cards for that and for tuning and
calibrating, to keep the files few. Choosing among models on the same rows
that calibrate the sets makes their promise slightly optimistic; with more
data, keep a separate set of cards for choosing.)

Two more knobs:

```
lr 0.03, 150 rounds: log loss: 0.0469
lr 0.03, 300 rounds: log loss: 0.0470
subsample 0.7, 50 rounds: log loss: 0.0475
subsample 0.5, 50 rounds: log loss: 0.0477
```

(Each from the same loop with `-lr 0.03` or `-subsample`.) A lower `-lr` takes
smaller steps and needs more rounds; here it was no better than 50 rounds at
the default 0.1. `-subsample` trains each tree on a random share of the rows;
here it was worse. Try a knob; keep it only if the held-out score says so.

The model for the rest of this walkthrough:

```
$ grove train -in train.csv -target fraud -ignore source,chargeback_filed -rounds 50 -depth 4 -out model.json
trained binary model: 10446 rows, 10 features, 2 classes [no yes], 50 trees -> model.json
...
$ grove eval -model model.json -in test.csv -target fraud
in-sample check: no training rows found (of 141 sampled rows)
accuracy: 0.9809 (5088/5187)
log loss: 0.0535
class              precision    recall        f1  support
no                     0.982     0.998     0.990     5013
yes                    0.912     0.477     0.626      174
...
```

## 5. Two decisions: block automatically, or send to a person

A payment system usually makes two calls: block the purchase outright, which
must rarely hit an honest customer, and send it for review, which must catch
most fraud within what reviewers can handle.

**Block.** Require 90% precision on the calibration cards and take the most
fraud above it:

```
$ grove tune -model model.json -in calib.csv -target fraud -metric precision -min-precision 0.9
in-sample check: no training rows found (of 140 sampled rows)
best cut for precision: predict yes when P(yes) >= 0.536785 (log-odds 0.147408)
  every cut in (0.534928, 0.538642] gives the same counts; 1 other interval(s) tie
  at the best cut          TP 69  FP 6  TN 4979  FN 57   precision 0.9200  recall 0.5476  F1 0.6866  FPR 0.0012
  at 0.5, for comparison   TP 71  FP 8  TN 4977  FN 55   precision 0.8987  recall 0.5635  F1 0.6927  FPR 0.0016
...
```

The cut is barely above 0.5, where precision was 0.8987: with 126 frauds on
the calibration cards, a couple of purchases decide whether the floor is met.
On the test cards that cut blocks 83 purchases, 77 of them fraud: 92.8%
precision, 44% of the fraud. Blocking alone misses more than half.

**Review.** Conformal sets can promise that the true class is in the set 90% of
the time. Which 90% matters. `-mode marginal` promises it on average over all
rows:

```
$ cp model.json marginal.json
$ grove calibrate -model marginal.json -in calib.csv -target fraud -alpha 0.1 -mode marginal
...
$ grove coverage -model marginal.json -in test.csv -target fraud
in-sample check: no training rows found (of 141 sampled rows)
coverage, promised at least 90% (alpha 0.1, mode marginal):
  true class               rows  covered  coverage
  all rows                 5187     4676    90.15%
  no                       5013     4670    93.16%
  yes                       174        6    3.448%  < marginal mode does not promise per-class coverage; use -mode class
sets: 4685 with one class, 0 with two or more, 502 empty; mean size 0.903
...
```

The promise is kept, 90.15%, almost entirely on honest purchases: with 97% of
rows honest, a set can be right 90% of the time while holding `yes` for 6
frauds in 174. On a rare class, marginal coverage says nothing. `-mode class`,
the default, makes the promise for each class:

```
$ grove calibrate -model model.json -in calib.csv -target fraud -alpha 0.1
in-sample check: no training rows found (of 140 sampled rows)
conformal: alpha 0.1 (sets hold the true class at least 90% of the time), mode class, 5111 calibration rows, data hash 1375fc4affe10492c9911190a3b18c100c1625a83b72143a37503a3b30648d2f
  class                    rows  in the set when P(class) is at least
  no                       4985  0.984856
  yes                       126  0.0140649
...
$ grove coverage -model model.json -in test.csv -target fraud
in-sample check: no training rows found (of 141 sampled rows)
coverage, promised at least 90% (alpha 0.1, mode class):
  true class               rows  covered  coverage
  all rows                 5187     4735    91.29%
  no                       5013     4566    91.08%
  yes                       174      169    97.13%
sets: 5154 with one class, 33 with two or more, 0 empty; mean size 1.006
  {no} alone               4540 rows, 4535 truly no (99.89%)
  {yes} alone               614 rows, 167 truly yes (27.2%)
  coverage is a promise about the true class being in the set, not that a one-class set is right
```

`yes` joins the set whenever P(yes) is at least 0.014, so 647 purchases (614
`{yes}` plus 33 with both) go to review: one in eight, to catch 169 of the 174
frauds. That is the review queue's price, and `alpha` sets it: a smaller miss
rate costs more reviews. The 174 test frauds come from only 43 cards, so these
counts would move more between samples than 174 independent rows suggest: 97%
against a promise of 90% is one draw, not a sign the sets are too wide. The `{no}` sets, 4540 purchases, are the ones safe to
let through untouched, and 5 frauds slipped through among them.

## 6. Explain single purchases

[`review.csv`](review.csv) holds four hand-made purchases: an everyday one, a
traveller abroad, a purchase from inside a burst, and a test charge.

```
$ grove predict -model model.json -in review.csv -assess -set
source,predicted,probability,status,set
everyday,no,0.9980,determined,{no}
traveler,no,0.9523,determined,{yes}
burst,yes,0.9886,determined,{yes}
tester,yes,0.9524,determined,{yes}
```

The traveller is predicted `no` at 95%, yet the set is `{yes}`: at P(yes) =
0.048 it is above the 0.014 that review needs, and its P(no) of 0.952 is below
the 0.985 that `no` needs. The prediction says "probably honest"; the set says "send it to a
person", and here the set is the one to act on. `why` shows what made it look
risky:

```
$ grove why -model model.json -in review.csv -top 3
...
row 2 (traveler): predicted no, P(yes) = 0.0477, cut 0.5
set at 90%: {yes}
status: determined (every feature this row's paths read is inside the training data)
why (Shapley values, log-odds of yes: bias -3.7291, total -2.9936):
    +1.6068  distance_km = 6200
    -0.5292  amount_ratio = 1.1
    -0.4163  merchant_risk = 0.22
  ... 6 more
...
row 4 (tester): predicted yes, P(yes) = 0.9524, cut 0.5
set at 90%: {yes}
status: determined (every feature this row's paths read is inside the training data)
why (Shapley values, log-odds of yes: bias -3.7291, total +2.9953):
    +2.3929  amount_ratio = 0.06
    +1.8397  merchant_risk = 0.58
    +1.4136  distance_km = 900
  ... 6 more
...
```

- **The traveller**: distance alone pushes toward fraud; an ordinary amount at
  an ordinary merchant pulls back. A reviewer who sees "far from home, nothing
  else unusual" can clear it in seconds, and a note that the cardholder is
  abroad would settle it. Explanations make the review queue faster, not
  shorter.
- **The test charge**: caught mainly because the amount is 6% of the card's
  usual purchase. Every explanation starts from the same bias, −3.73 in
  log-odds (a P(yes) of 2.3%): the trees' expected output over the training
  data, weighted as the trees were grown, which lands near the 2.7% fraud rate
  but is not the same thing.

`grove counterfactual` is left out on purpose. For a blocked purchase, "what
would have let it through" is a recipe for the fraudster, not help for the
cardholder; use counterfactuals where the person asking is the one the model
should help, as in [the loan walkthrough](../loan/README.md).

## 7. Weights: rows that stand for more than one

A row's weight says how many purchases it counts as. A common use: training on
millions of honest purchases is slow, so keep every fraud and one honest
purchase in five. The sample then holds five times too much fraud, and a model
trained on it believes it:

```
$ awk -F, 'BEGIN { OFS = "," } NR == 1 { print $0, "share"; next } $NF == "yes" { print $0, 1; next } NR % 5 == 0 { print $0, 5 }' train.csv > sample.csv
$ grove train -in sample.csv -target fraud -ignore source,chargeback_filed,share -rounds 50 -depth 4 -out sample.json
trained binary model: 2313 rows, 10 features, 2 classes [no yes], 50 trees -> sample.json
...
$ grove tune -model sample.json -in calib.csv -target fraud -bins 5
...
calibration (Brier 0.0141; lower is better):
  P band           rows     mean P   observed
  [0.00, 0.20)    4852     0.0214     0.0058
  [0.20, 0.40)     105     0.2880     0.0667
  [0.40, 0.60)      46     0.4956     0.3478
  [0.60, 0.80)      46     0.6996     0.4565
  [0.80, 1.00]      62     0.9169     0.8710
```

Purchases it puts near 0.29 are fraud one time in fifteen. The `share` column
holds what each row stands for: 5 for a kept honest purchase, 1 for a fraud.
`-rowweight share` counts each row that many times; the column is not a
feature:

```
$ grove train -in sample.csv -target fraud -ignore source,chargeback_filed -rowweight share -rounds 50 -depth 4 -out weighted.json
trained binary model: 2313 rows, 10 features, 2 classes [no yes], 50 trees -> weighted.json
row weights from "share": mean 4.509
...
$ grove tune -model weighted.json -in calib.csv -target fraud -bins 5
...
calibration (Brier 0.0118; lower is better):
  P band           rows     mean P   observed
  [0.00, 0.20)    4960     0.0077     0.0075
  [0.20, 0.40)      42     0.2699     0.2619
  [0.40, 0.60)      35     0.5041     0.4286
  [0.60, 0.80)      26     0.7018     0.7308
  [0.80, 1.00]      48     0.9146     0.9167
```

The probabilities mean what they say again. On the calibration cards the log
loss is 0.0604 unweighted and 0.0471 weighted, against 0.0445 for
`model.json`, which trained on all 10446 purchases; the sample is 22% of them.
A cut chosen by `tune` hides most of the gap (best F1 0.6772 unweighted,
0.6885 weighted, at cuts of 0.50 and 0.30), but anything that reads P(yes) as a
probability, such as an expected loss or a cut from costs, needs the weights.
A weight of 0 leaves a row out of training.

**A cost known at decision time needs no weights.** Weighting each fraud by its
amount (amount ÷ 83.08, the mean fraud amount in `train.csv`, so fraud keeps
its total weight; honest purchases weigh 1) makes the model rank expensive
fraud first:

```
$ awk -F, 'BEGIN { OFS = "," } NR == 1 { print $0, "cost"; next } $NF == "yes" { printf "%s,%.4f\n", $0, $2 / 83.08; next } { print $0, 1 }' train.csv > train-cost.csv
$ grove train -in train-cost.csv -target fraud -ignore source,chargeback_filed -rowweight cost -rounds 50 -depth 4 -out cost.json
trained binary model: 10446 rows, 10 features, 2 classes [no yes], 50 trees -> cost.json
row weights from "cost": mean 1
```

Among the 100 test purchases with the highest P(yes), it catches $15,923 of
fraud in 80 purchases, where `model.json` catches $12,697 in 92. But the amount
is known when the purchase is scored, so `model.json` can order its queue by
P(yes) × amount instead: $16,586 in 78. Weighting as well does not reliably
help: among the 100 it catches $16,883 in 77, but among the top 50 it catches
$13,200 against $14,084, and among the top 25 $11,149 against $11,526; the
calibration cards agree at all three sizes. (The queues come from the library's
`Predict` at full precision, not from the CLI's rounded output;
`TestFraudWalkthrough` in `app/grove/datasets_test.go` computes them.) Put a
cost you know per row into the decision; keep weights for what the decision
cannot see, such as how many purchases a row stands for.

## What carries over to real data

- **Ignore accuracy on rare classes**; read precision and recall for the rare
  class, or a cost.
- **Ask of every strong column whether it exists at decision time**, and score
  the test rows as they would look then.
- **Split by the unit that repeats**, and hold out the same unit for early
  stopping (`-valgroup`), or choose rounds on held-out units.
- **Set the knobs by a held-out score**, held out the same way as the test.
- **Use `-mode class` for rare classes**; marginal coverage can be met by the
  common class alone. Then size the review queue from the sets.
- **Weigh a sample to stand for the data it came from** (`-rowweight`); put a
  cost known at decision time into the decision, not into the weights.
