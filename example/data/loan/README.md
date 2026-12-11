# Loan: what a declined applicant could change

Each row is one loan applicant, and the label says whether the loan was repaid.
The applicants are synthetic (A0001 onwards; no real lender or person). This
walkthrough is about `grove counterfactual`: what is the cheapest change that
gets a declined applicant approved? An honest answer must respect which
changes the applicant can make and how hard each one is. It must also use the
cut the lender actually decides with. Because the repayment rule is known, what
each piece of advice does to the chance of repaying can be checked (step 9).

| column | meaning |
| --- | --- |
| `source` | applicant id, such as `A0042`; a name, not a feature |
| `income_k` | yearly income, in thousands |
| `employment_years` | years in the current job |
| `credit_years` | length of credit history, in years |
| `late_2y` | late payments in the last two years |
| `debt_ratio` | existing monthly debt payments over monthly income |
| `utilization` | share of revolving credit in use, 0 to 1 |
| `savings_k` | savings, in thousands |
| `loan_k` | the loan asked for, in thousands |
| `term_months` | 12, 24, 36, 48 or 60 |
| `repaid` | **label**: `yes` or `no` |

How the data was made ([the generator](../gen/loan.go)):

```
burden  = debt_ratio + monthly payment / monthly income
          (the payment is loan_k with 8% simple yearly interest, over term_months)
z       = 1.6 - 9*(burden - 0.25) - 0.5*late_2y + 0.3*ln(1 + savings_k)
          + 0.04*min(employment_years, 10) - 0.9*stress
repaid  = yes with probability 1 / (1 + e^-z)
```

`stress` is a hidden financial strain, different for each applicant and not in
the data. It raises `debt_ratio`, `late_2y` and `utilization`. **`utilization`
is not in `z`**: it is a symptom of strain, not a cause of default (step 8).

| file | applicants | repaid `no` | repaid `yes` |
| --- | --- | --- | --- |
| `train.csv` | 3000 | 785 | 2215 |
| `calib.csv` | 1500 | 409 | 1091 |
| `test.csv` | 1500 | 413 | 1087 |
| `review.csv` | 4 hand-made applicants awaiting a decision (`repaid` empty) | | |

All output below is real; run the commands from this directory. It was produced
on arm64; on amd64 every line quoted here came out the same, except step 4's
count of changed rows scored, which can be 7516 there, from a difference in
float rounding. The answers did not change. Where output is cut, `...` marks it.

```
$ head -3 train.csv
source,income_k,employment_years,credit_years,late_2y,debt_ratio,utilization,savings_k,loan_k,term_months,repaid
A0001,64,5,7,0,0.07,0.00,18.7,27,48,yes
A0002,54,9,8,0,0.11,0.24,11.7,9,48,yes
```

## 1. Train and evaluate

The trees' depth and the number of rounds were chosen on the calibration rows
(lower log loss is better):

```
$ for d in 3 4; do for n in 50 100 200 400; do
    grove train -in train.csv -target repaid -rounds $n -depth $d -out r.json > /dev/null
    echo "depth $d, $n rounds: $(grove eval -model r.json -in calib.csv -target repaid | grep 'log loss')"
  done; done
depth 3, 50 rounds: log loss: 0.3692
depth 3, 100 rounds: log loss: 0.3597
depth 3, 200 rounds: log loss: 0.3612
depth 3, 400 rounds: log loss: 0.3713
depth 4, 50 rounds: log loss: 0.3632
depth 4, 100 rounds: log loss: 0.3615
depth 4, 200 rounds: log loss: 0.3705
depth 4, 400 rounds: log loss: 0.3954
```

```
$ grove train -in train.csv -target repaid -rounds 100 -depth 3 -out model.json
trained binary model: 3000 rows, 9 features, 2 classes [no yes], 100 trees -> model.json
top features by gain:
  debt_ratio                   1477.8
  loan_k                       812.7
  term_months                  661.1
  income_k                     620.7
  utilization                  317.1
  late_2y                      296.9
  savings_k                    261.1
  employment_years             41.5
  credit_years                 34.8
$ grove eval -model model.json -in test.csv -target repaid
in-sample check: no training rows found (of 127 sampled rows)
accuracy: 0.8260 (1239/1500)
log loss: 0.3811
...
```

`credit_years` is near the bottom, as it should be: it is not in `z`. It
follows `employment_years` (correlation 0.84), which is in `z` but adds at most
0.4, so some of both gains is likely noise. `utilization` outranks `late_2y` and
`savings_k`, which are causes: gain measures what the trees use, not what causes
default (step 8).

## 2. A cut from what mistakes cost

Approving a loan that is not repaid (a false positive, since `yes` is the
positive class) loses much of the loan. Declining one that would have been
repaid loses the interest. Say the first costs four times the second:

```
$ grove tune -model model.json -in calib.csv -target repaid -metric cost -fp-cost 4 -fn-cost 1
in-sample check: no training rows found (of 139 sampled rows)
best cut for cost: predict yes when P(yes) >= 0.839659 (log-odds 1.65569)
  every cut in (0.839507, 0.839811] gives the same counts; 0 other interval(s) tie
  at the best cut          TP 785  FP 45  TN 364  FN 306   precision 0.9458  recall 0.7195  F1 0.8173  FPR 0.1100
  at 0.5, for comparison   TP 1023  FP 174  TN 235  FN 68   precision 0.8546  recall 0.9377  F1 0.8942  FPR 0.4254
...
```

The break-even is P(yes) = 4/5 = 0.8, where an approval's expected gain, P,
equals its expected loss, 4(1 − P). The tuned cut, 0.84, sits a little above
it because the model overstates there: of the 70 calibration applicants with
P(yes) from 0.80 to 0.84, the mean P is 0.822 and 0.757 repaid. The calibration
table that follows (not shown) is within about 0.09 of the observed rates in
every band.

On the test applicants, this cut declines 716 of 1500. They are 367 of the 413
who defaulted, and 349 of the 1087 who would have repaid. Those 349 are why
recourse matters: what would they have had to change?

From here on every `why` and `counterfactual` takes this cut as `-margin
1.65569`, the exact log-odds `tune` printed.

## 3. Why the four applicants were declined

[`review.csv`](review.csv) holds four applicants. `selfemployed` has no
`employment_years`, a missing value (see
[Missing values](../README.md#csv-for-the-cli)). Ask `why`:

```
$ grove why -model model.json -in review.csv -margin 1.65569 -top 3
row 1 (stretched): predicted no, P(yes) = 0.4075, cut at log-odds 1.65569
status: determined (every feature this row's paths read is inside the training data)
why (Shapley values, log-odds of yes: bias +1.0663, total -0.3743):
    -0.8121  loan_k = 30
    -0.7595  debt_ratio = 0.22
    +0.3013  late_2y = 0
...
row 2 (strained): predicted no, P(yes) = 0.4314, cut at log-odds 1.65569
...
    -0.8171  debt_ratio = 0.18
    -0.5133  late_2y = 2
    -0.4854  utilization = 0.72
...
row 3 (selfemployed): predicted no, P(yes) = 0.5786, cut at log-odds 1.65569
status: unresolved; the model has no evidence for this row:
  employment_years = missing: missing, and training never saw it missing where this path reads it
...
row 4 (nearcut): predicted no, P(yes) = 0.8341, cut at log-odds 1.65569
...
```

- `stretched` asks for 30 thousand over 24 months on an income of 48, with
  existing debts of 22% of income: the payment is too large.
- `strained` has late payments and high utilization (step 8).
- `selfemployed` left `employment_years` empty (step 10).
- `nearcut` is 0.006 below the cut (step 7).

## 4. The cheapest change, with no rules

```
$ grove counterfactual -model model.json -in review.csv -source stretched -margin 1.65569 -n 3
row 1 (stretched): predicted no, P(yes) = 0.4075, cut at log-odds 1.65569; status determined
cheapest changes to reach any other class (inside the training range; cost is each change as a share of its feature's range, times its weight):
  1. cost 0.1717: income_k 48 -> just above 79.5 (any of (79.5, 81.5]) and savings_k 4 -> just above 22.85 (any of (22.85, 24.55]) -> yes, P(yes) = 0.8435
  2. cost 0.253: income_k 48 -> just above 67.5 (any of (67.5, 68.5]) and debt_ratio 0.22 -> 0.135 (any of (0.115, 0.135]) -> yes, P(yes) = 0.8430
  3. cost 0.2704: savings_k 4 -> just above 22.85 (any of (22.85, 24.55]) and loan_k 30 -> 16.5 (any of (14.5, 16.5]) -> yes, P(yes) = 0.8570
search complete: 7515 changed rows scored
```

A change costs its distance as a share of the feature's training range. The
income range is 15 to 250, so earning 31.5 thousand more costs 0.134. The
savings range is 0 to 500.6, so 18.85 thousand more costs only 0.038. Telling
an applicant to earn two-thirds more is not advice. The search knows only the
model; what a person can change is for you to say.

## 5. Rules: what can change, how far, and how hard

`$H` holds the features the applicant cannot change.

**`-fixed`**: income, job tenure, credit history and past late payments do not
change before the decision.

```
$ H=income_k,employment_years,credit_years,late_2y
$ grove counterfactual -model model.json -in review.csv -source stretched -margin 1.65569 -fixed $H -n 3
...
  1. cost 0.2704: savings_k 4 -> just above 22.85 (any of (22.85, 24.55]) and loan_k 30 -> 16.5 (any of (14.5, 16.5]) -> yes, P(yes) = 0.8570
  2. cost 0.3557: debt_ratio 0.22 -> 0.055 (any of (0.005, 0.055]) and savings_k 4 -> just above 16.85 (any of (16.85, 17.05]) -> yes, P(yes) = 0.8472
  3. cost 0.375: debt_ratio 0.22 -> 0.095 (any of (0.085, 0.095]) and term_months 24 -> just above 30 (any of (30, 42]) -> yes, P(yes) = 0.8823
search complete: 5050 changed rows scored
```

**`-max`** (and `-min`): savings still look cheap, because a handful of
applicants stretch the range: 7 have more than 200, one has 500.6. Say this
applicant could reach 10 thousand:

```
$ grove counterfactual -model model.json -in review.csv -source stretched -margin 1.65569 -fixed $H -max savings_k=10 -n 3
...
  1. cost 0.375: debt_ratio 0.22 -> 0.095 (any of (0.085, 0.095]) and term_months 24 -> just above 30 (any of (30, 42]) -> yes, P(yes) = 0.8823
  2. cost 0.3828: debt_ratio 0.22 -> 0.145 (any of (0.135, 0.145]) and loan_k 30 -> 16.5 (any of (14.5, 16.5]) -> yes, P(yes) = 0.8548
  3. cost 0.3879: loan_k 30 -> 7.5 (any of (6.5, 7.5]) -> yes, P(yes) = 0.8623
search complete: 3916 changed rows scored
```

**`-weight`**: the cost still treats paying down existing debt from 22% to
9.5% of income as no harder than any other quarter of a range. Paying down debt
needs money the applicant does not have; choosing a longer term is a box on
the form. Weights say so: 3 for debt, 0.25 for the term.

```
$ grove counterfactual -model model.json -in review.csv -source stretched -margin 1.65569 -fixed $H -max savings_k=10 \
    -weight debt_ratio=3,term_months=0.25 -n 3
...
  1. cost 0.3847: loan_k 30 -> 9.5 (any of (8.5, 9.5]) and term_months 24 -> just above 30 (any of (30, 42]) -> yes, P(yes) = 0.8536
  2. cost 0.3879: loan_k 30 -> 7.5 (any of (6.5, 7.5]) -> yes, P(yes) = 0.8623
  3. cost 0.6038: debt_ratio 0.22 -> 0.135 (any of (0.115, 0.135]) and term_months 24 -> just above 42 (any of (42, 54]) -> yes, P(yes) = 0.8593
search complete: 3916 changed rows scored
```

Each change's `to` is the end of its interval nearest the row, and the cost is
measured to it; any value in the interval gives the same result. Terms come in
steps of 12, so "just above 30 (any of (30, 42])" means 36 months, and "(42,
54]" means 48. A pair is listed only when it costs less than a change to either
of its features alone: answer 1 (cost 0.3847) beats the loan alone (0.3879) by
moving the loan a little less.

A loan of 9 thousand may be useless to someone who needs 20. **`-min`**:

```
$ grove counterfactual -model model.json -in review.csv -source stretched -margin 1.65569 -fixed $H -max savings_k=10 \
    -weight debt_ratio=3,term_months=0.25 -min loan_k=20 -n 3
...
  1. cost 0.6038: debt_ratio 0.22 -> 0.135 (any of (0.115, 0.135]) and term_months 24 -> just above 42 (any of (42, 54]) -> yes, P(yes) = 0.8593
  2. cost 1.015: debt_ratio 0.22 -> 0.095 (any of (0.085, 0.095]) and utilization 0.35 -> 0.085 (any of (0.065, 0.085]) -> yes, P(yes) = 0.8441
  3. cost 1.05: debt_ratio 0.22 -> 0.055 (any of (0.005, 0.055]) and loan_k 30 -> 26.5 (any of (25.5, 26.5]) -> yes, P(yes) = 0.8684
search complete: 1751 changed rows scored
```

**`-features 1`**: one change is easier to put in a letter. Here only the
loan, alone, gets there:

```
$ grove counterfactual -model model.json -in review.csv -source stretched -margin 1.65569 -fixed $H -max savings_k=10 \
    -weight debt_ratio=3,term_months=0.25 -features 1
...
  1. cost 0.3879: loan_k 30 -> 7.5 (any of (6.5, 7.5]) -> yes, P(yes) = 0.8623
search complete: 105 changed rows scored
```

## 6. Use the cut you decide with

Leave out `-margin` and the search aims for 0.5:

```
$ grove counterfactual -model model.json -in review.csv -source stretched -fixed $H -max savings_k=10 \
    -weight debt_ratio=3,term_months=0.25 -n 3
row 1 (stretched): predicted no, P(yes) = 0.4075, cut 0.5; status determined
...
  1. cost 0.03125: term_months 24 -> just above 30 (any of (30, 42]) -> yes, P(yes) = 0.5915
  2. cost 0.1121: loan_k 30 -> 23.5 (any of (22.5, 23.5]) -> yes, P(yes) = 0.5111
  3. cost 0.255: debt_ratio 0.22 -> 0.215 (any of (0.195, 0.215]) and utilization 0.35 -> 0.125 (any of (0.115, 0.125]) -> yes, P(yes) = 0.5158
search complete: 3972 changed rows scored
```

"Take 36 months instead of 24" is the cheapest advice yet, and wrong. The
applicant follows it and reapplies:

```
$ awk -F, 'BEGIN { OFS = "," } NR == 1 || $1 == "stretched" { if (NR > 1) { $1 = "stretched36"; $10 = 36 }; print }' review.csv > advised.csv
$ grove predict -model model.json -in advised.csv
source,predicted,probability
stretched36,yes,0.5915
```

`predict` decides at 0.5, so it says `yes`. The lender decides at 0.84, so the
applicant is declined again. A counterfactual is advice about one decision rule;
give it the rule in use.

## 7. Directions, and an applicant on the edge

```
$ grove counterfactual -model model.json -in review.csv -source nearcut -margin 1.65569 -fixed $H -n 3
row 4 (nearcut): predicted no, P(yes) = 0.8341, cut at log-odds 1.65569; status determined
...
  1. cost 0.001698: savings_k 1.3 -> 0.45 (any of (0.25, 0.45]) -> yes, P(yes) = 0.8498
  2. cost 0.005: utilization 0.07 -> 0.065 (any of (0.055, 0.065]) -> yes, P(yes) = 0.8451
  3. cost 0.01: debt_ratio 0.14 -> 0.135 (any of (0.115, 0.135]) -> yes, P(yes) = 0.8703
search complete: 8 changed rows scored
```

"Spend most of your savings" gets this applicant approved. By the rule, it
lowers `z` by 0.138: the applicant becomes less likely to repay. The trees are
not monotone; here P(yes) falls as savings rise past 0.45, and rises again
past 3.95, which is why the row's `why` (step 3, not shown) finds a flip both
ways. The reversal belongs to this fit: with 50 rounds instead of 100,
`nearcut` is approved outright, and with 200 no answer lowers savings.
**`-up` and `-down`** forbid the wrong way:

```
$ grove counterfactual -model model.json -in review.csv -source nearcut -margin 1.65569 -fixed $H \
    -up savings_k,term_months -down debt_ratio,utilization,loan_k -n 3
...
  1. cost 0.005: utilization 0.07 -> 0.065 (any of (0.055, 0.065]) -> yes, P(yes) = 0.8451
  2. cost 0.005294: savings_k 1.3 -> just above 3.95 (any of (3.95, 4.25]) -> yes, P(yes) = 0.8440
  3. cost 0.01: debt_ratio 0.14 -> 0.135 (any of (0.115, 0.135]) -> yes, P(yes) = 0.8703
search complete: 9 changed rows scored
```

Directions keep advice sensible; they do not make the model monotone (step 12
does). An applicant 0.006 from the cut is flipped by changes too small to mean anything,
in either direction: the honest answer is that this one is a coin toss for the
model. A score this close to the cut is a case for a person to review.

## 8. A symptom is not a lever

The first answer with directions lowers `utilization`; so do step 5's `-min`
answer 2 and step 6's answer 3, and `strained`'s `why` blames it (−0.4854). But
`utilization` is not in `z`. The model uses it because high
utilization goes with hidden strain, and strain causes default. Paying a card
down the week before applying lowers `utilization` and leaves the strain, and
the chance of repaying, where they were: by the rule, a change in `z` of 0.

The column still helps the model, a little. Without it (`-ignore` replaces the
default list, so `source` is named again), calibration log loss rises from
0.3597 to 0.3647:

```
$ grove train -in train.csv -target repaid -ignore source,utilization -rounds 100 -depth 3 -out r.json > /dev/null
$ grove eval -model r.json -in calib.csv -target repaid | grep 'log loss'
log loss: 0.3647
$ grove eval -model model.json -in calib.csv -target repaid | grep 'log loss'
log loss: 0.3597
```

On the test rows log loss rises from 0.3811 to 0.3849, though calibration
accuracy is slightly higher without it (0.8413 against 0.8387). A gap this size
could be noise on one split, so dropping the column is also defensible. Keeping
it for predicting and holding it in advice is the other choice:

```
$ grove counterfactual -model model.json -in review.csv -source nearcut -margin 1.65569 -fixed $H,utilization \
    -up savings_k,term_months -down debt_ratio,loan_k -n 3
...
  1. cost 0.005294: savings_k 1.3 -> just above 3.95 (any of (3.95, 4.25]) -> yes, P(yes) = 0.8440
  2. cost 0.01: debt_ratio 0.14 -> 0.135 (any of (0.115, 0.135]) -> yes, P(yes) = 0.8703
  3. cost 0.02586: loan_k 25 -> 23.5 (any of (22.5, 23.5]) -> yes, P(yes) = 0.8417
search complete: 9 changed rows scored
```

The search cannot tell a cause from a symptom; on real data neither can you,
without knowing how the data came about. Hold every feature you believe is a
symptom.

## 9. Check the advice against the truth

The rule is known, so each piece of advice can be scored by it. Strain enters
`z` by addition, so a change moves `z` by the same amount whatever the
applicant's hidden strain. The chance of repaying does depend on the strain.
"Average strain" (`stress` = 0) ignores what the applicant's own values say
about it. The generator knows how strain raises `debt_ratio`, `utilization` and
`late_2y`, so the last column averages over the strains those three values make
likely.

| applicant, advice | model P(yes) | change in `z` | rule P(repaid), average strain | rule P(repaid), given the applicant's values |
| --- | --- | --- | --- | --- |
| `stretched`, none | 0.4075 | | 0.339 | 0.276 |
| `stretched`, term 36 (step 6, aimed at 0.5) | 0.5915 | +0.938 | 0.567 | 0.483 |
| `stretched`, loan 7 (`-features 1`) | 0.8623 | +2.501 | 0.862 | 0.807 |
| `stretched`, loan 9, term 36 (weighted, answer 1) | 0.8536 | +2.565 | 0.869 | 0.816 |
| `stretched`, debt ratio 0.13, term 48 (`-min loan_k=20`) | 0.8593 | +2.216 | 0.824 | 0.760 |
| `nearcut`, none | 0.8341 | | 0.675 | 0.720 |
| `nearcut`, savings 0.45 (step 7, answer 1) | 0.8498 | −0.138 | 0.644 | 0.692 |
| `nearcut`, savings 4 (step 7, with directions) | 0.8440 | +0.233 | 0.724 | 0.763 |

- The 0.5 answer from step 6 leaves `stretched` repaying about half the time,
  far below the break-even of 0.8.
- `stretched`'s debts, 22% of income, point to above-average strain. Given that,
  the loan answers only just clear 0.8, and the debt-and-term answer, which the
  model scores 0.859, falls short at 0.760.
- By the rule, `nearcut` should stay declined whatever it changes. The model
  puts it within 0.006 of the cut: 0.834, against 0.720 by the rule.

An answer that just clears the cut has no room for the model's error, and for
one applicant that error can be larger than the margin. Leave headroom when
advising, and look at how the model does near the cut (step 2: it overstates
there).

## 10. A missing value

```
$ grove counterfactual -model model.json -in review.csv -source selfemployed -margin 1.65569 -fixed $H -n 3
row 3 (selfemployed): predicted no, P(yes) = 0.5786, cut at log-odds 1.65569; status unresolved
no change to at most 2 feature(s) reaches any other class inside the training range and the rules (with evidence; -any-status relaxes that)
search complete: 6226 changed rows scored
```

No training applicant left `employment_years` empty, so every answer would
rest on the direction a tree sends a missing value by default, which nothing
taught it. **`-any-status`** accepts such answers, and marks them:

```
$ grove counterfactual -model model.json -in review.csv -source selfemployed -margin 1.65569 -fixed $H -n 3 -any-status
...
  1. cost 0.1531: debt_ratio 0.15 -> 0.095 (any of (0.085, 0.095]) and loan_k 35 -> 32.5 (any of (30.5, 32.5]) -> yes, P(yes) = 0.8463; status unresolved
  2. cost 0.1732: savings_k 6 -> just above 19.35 (any of (19.35, 20.05]) and loan_k 35 -> 26.5 (any of (25.5, 26.5]) -> yes, P(yes) = 0.8457; status unresolved
  3. cost 0.2117: debt_ratio 0.15 -> 0.055 (any of (0.005, 0.055]) and savings_k 6 -> just above 16.85 (any of (16.85, 17.05]) -> yes, P(yes) = 0.8468; status unresolved
search complete: 6081 changed rows scored
```

Use it to see what the model would do, not to advise: the better step is to
ask the applicant for the missing value and score again.

## 11. A work budget

**`-max-eval`** caps how many changed rows a search scores (a pair's grid
counts one per cell), and says when it stopped early:

```
$ grove counterfactual -model model.json -in review.csv -source stretched -margin 1.65569 -fixed $H -max savings_k=10 \
    -n 3 -max-eval 500
...
  1. cost 0.3879: loan_k 30 -> 7.5 (any of (6.5, 7.5]) -> yes, P(yes) = 0.8623
search stopped after 105 changed rows scored; cheaper changes may exist
```

The 105 are the single changes. Every pair's grid would have taken the count
past 500, so no pair was scored, and the complete search (step 5, `-max`) found
a cheaper pair at 0.375. The default budget, 100,000,000, was never reached here.

## 12. A monotone model

Step 7's trees were not monotone, and `-up` and `-down` only kept that out of
the advice. **`-increasing`** and **`-decreasing`** constrain the fit itself:
with every other feature held, P(yes) may only rise with the features in the
first list and only fall with those in the second, at every value, not only
the values in training (a missing value has no order: it takes the direction
the trees learned for it). The directions here come from the rule (`z` above);
`utilization` (a symptom, step 8) and `credit_years` (not in `z`) stay free:

```
$ grove train -in train.csv -target repaid -rounds 100 -depth 3 \
    -increasing savings_k,income_k,term_months,employment_years -decreasing debt_ratio,loan_k,late_2y -out mono.json
trained binary model: 3000 rows, 9 features, 2 classes [no yes], 100 trees -> mono.json
...
$ grove info -model mono.json | grep monotone
monotone:  increasing income_k,employment_years,savings_k,term_months; decreasing late_2y,debt_ratio,loan_k (checked on load)
$ grove eval -model mono.json -in test.csv -target repaid
in-sample check: no training rows found (of 127 sampled rows)
accuracy: 0.8293 (1244/1500)
log loss: 0.3798
...
```

Loading the model checks that every tree keeps the constraints, so a file
whose trees break them is refused even when its hash is right. They cost nothing measurable here: log loss
0.3601 on the calibration rows and 0.3798 on the test rows, against 0.3597 and
0.3811 for `model.json`. For `nearcut`, savings now only raise P(yes):

```
$ grove sweep -model mono.json -in review.csv -row 4 -feature savings_k -margin 1.65569
savings_k for row 4 (value 1.3), other features fixed, cut at log-odds 1.65569
training range [0, 500.6]
  values                             class                P(yes)
  (-inf, 1.95]                       no                   0.8353  <- this row
  (1.95, 3.55]                       no                   0.8386
  (3.55, 4.65]                       yes                  0.8413  * class changes
  (4.65, 6.65]                       yes                  0.8466
...
```

and the cheapest advice at step 7's cut, with no `-up` or `-down`, is to save
more, not less:

```
$ grove counterfactual -model mono.json -in review.csv -source nearcut -margin 1.65569 -fixed $H -n 3
row 4 (nearcut): predicted no, P(yes) = 0.8353, cut at log-odds 1.65569; status determined
...
  1. cost 0.004495: savings_k 1.3 -> just above 3.55 (any of (3.55, 3.75]) -> yes, P(yes) = 0.8413
  2. cost 0.01: debt_ratio 0.14 -> 0.135 (any of (0.125, 0.135]) -> yes, P(yes) = 0.8670
  3. cost 0.015: utilization 0.07 -> 0.055 (any of (-inf, 0.055]) -> yes, P(yes) = 0.8429
search complete: 940 changed rows scored
```

(Step 7's cut is used to compare like with like. This model's own cut from
costs, by step 2's `tune`, is 0.809562 (log-odds 1.44717), and at that cut
`nearcut` is approved.)

**A constraint is a claim, and the score cannot always check it.** Constrain
`debt_ratio` the wrong way (rising) and the calibration log loss jumps to
0.3975. Constrain `savings_k` the wrong way and it improves, to 0.3557:
allowed only to fall, the trees ignore savings altogether (gain 0), and
dropping the column scores about the same, 0.3562. Savings moves the rule's
log-odds as much as some other terms do, but it is worth little held-out
loss: right, wrong or dropped, the three scores are within 0.005 of each
other, about what a different seed moves a fit by at 3000 rows, so held-out
loss cannot tell its direction. Dropping a feature the trees could fit noise
with may even help, as it does here. The direction has to come from what
you know about the world, as it came here from the rule.

## What this does not tell you

- **An answer describes the model, not the world.** Step 9 could check it only
  because the rule is known, and found the model's P(yes) more than 0.1 too
  optimistic for both applicants it scored.
- **At most two features change.** Three is a much larger search.
- **Costs are yours.** Ranges, weights and bounds turn your judgment of what is
  hard into numbers; the search finds the cheapest answer under them, exactly.
  The weights here (3 and 0.25) are illustrations, and which features count as
  fixed is a policy choice.
- **Advice is also a map for gaming the model.** An applicant told that lower
  utilization flips the decision can arrange it without being less strained
  (step 8). Hold symptoms fixed, and review borderline cases.
- Lending is regulated in many places, including what a declined applicant must
  be told. This data teaches the tools, not compliance.

[docs/why.md](../../../docs/why.md#counterfactuals-the-cheapest-change-to-one-or-two-features)
explains how the search is exact; [../README.md](../README.md) lists the other
datasets.
