# Use cases

grove fits wherever a tabular model makes decisions that someone may contest,
audit or need to act on: "why did it decide that, should we trust it on this
row, and what would make it decide differently?" For tree ensembles it answers
those questions exactly where it can, from a model file that says which model it
is and what it was trained on. It also fits where a single static Go binary
helps: Go services, offline or isolated machines, edge devices, and AI agents
calling it over MCP.

This page covers the patterns first, then one worked pipeline, then a tour by
domain, then how grove compares with other tools and where it is not enough.
[why.md](why.md) explains each tool, how exact it is and its limits.

| Question | Tool | CLI | HTTP / MCP |
|---|---|---|---|
| Can the model speak to this row at all? | `Assess` | `why`, `predict -assess` | `/why`, `/predict` / `grove_why`, `grove_predict` |
| Which features moved this score? | `SHAP` (default), `Explain` | `why` | `/why` / `grove_why` |
| How does the score move along one feature? | `Sweep` | `sweep` | `/sweep` / `grove_sweep` |
| How do I show this verdict to a person? | `viz.Waterfall`, `viz.Sweep`, `viz.SplitMap`, `viz.TreePath` | `viz` | (a file, not a call) |
| What is the nearest one-feature change that flips it? | `Flips` | `why` | `/why` / `grove_why` |
| What is the cheapest change to one or two features, within rules? | `Counterfactuals` | `counterfactual` | `/counterfactual` / `grove_counterfactual` |
| Which classes are plausible, at a promised rate? | `Calibrate`, `PredictSet`, `PredictInterval` | `calibrate`, `predict -set` | `/calibrate`, `/predict` / `grove_calibrate`, `grove_predict` |
| Does the promise hold on these rows? | `Coverage` | `coverage` | `/coverage` / `grove_coverage` |
| Where should the decision cut be? | `TuneCut`, `Calibration` | `tune` | `/tune` / `grove_tune` |
| Which model made this decision? | hash, `Provenance`, `Overlap` | `info` | `/model` / `grove_model_info` |

## Patterns

### Clear the confident rows automatically, review the rest

Calibrate on labelled rows the model was not trained on, and each prediction
becomes a set of classes that holds the true class at least `1 - alpha` of the
time, for each class. Use the set to split the stream:

- A row whose set is the common, low-risk class alone (`{legit}`) is cleared
  automatically.
- Everything else, including `{phish}` alone, two classes, or an empty set, goes
  to a person or a second source.

What you can promise follows from the guarantee. A cleared row that is wrong is a
row of another class that fell out of its own set, and per-class calibration caps
those at `alpha` of that class. So among rows whose set is class `c` alone:

```
share wrong  <=  alpha × (share of rows not in class c) ÷ (share of rows whose set is {c})
```

For the common class this is small. On the synthetic data in
[why.md](why.md#reading-a-set) at `alpha` 0.1 (6.4% phish, 48% of rows cleared),
the bound is 0.1 × 0.064 ÷ 0.48, about 1.3%; measured, 50 of 3857 cleared rows
were phish, 1.3%. For the rare class the same formula is weak, and it shows: on
that data only 25–52% of `{phish}`-alone rows were phish. **Coverage does not
make a one-class set right.** Act automatically only on the side where the
bound is small, and choose `alpha` from the miss rate you can accept;
`grove coverage` prints, for your own rows, how many rows each one-class set
holds and how many of them are truly that class.

For a binary model this is close to a cut on the probability chosen on held-out
data; what is new is a promise rather than a measurement. For multiclass
categorization it is new outright: a row that is genuinely "news or blog" gets
both labels, instead of a coin flip between them, and many category disputes
come down to exactly that.

For Regression the same calibration gives an interval: "between 40 and 65", not
"52". It suits forecasts of capacity, latency, cost or remaining life, where the
error bar is the decision.

Limit: the promise holds only for rows drawn like the calibration rows. Where
the inputs change over time, as in abuse, fraud or phishing, recalibrate on
recent rows on a schedule.

### Abstain on inputs the model has no evidence for

`Assess` checks each row against the paths its trees actually read. A value
beyond the training range on a feature that matters makes the row
`outsideScope`; a missing value where training never saw one missing makes it
`unresolved`. Send those rows to review rather than acting on an extrapolation.

This complements conformal sets rather than repeating them. Assess is about
evidence (is this row inside what the model saw?), not a statistical rate, and
it needs no calibration rows. Conformal sets give a rate, but only for rows like
the calibration rows. Use both: `outsideScope` first, then the set.

### Set the decision cut deliberately

`tune` finds the best cut on held-out labelled rows, exactly: for f1, Youden,
accuracy, a cost (price a false block against a miss, or a false decline against
a chargeback), or the most recall above a precision floor
(`-metric precision -min-precision 0.99`). It returns a margin that reproduces
the counts it reports, and the overlap check warns when the rows are training
rows, so you cannot tune on them by accident. The calibration table and Brier
score show whether the probabilities can be read as probabilities.

### Review disputes and appeals

A reviewer handling "this verdict is wrong" sees, for one row:

1. **Whether the model had evidence.** `outsideScope` means the verdict was an
   extrapolation and is a candidate to overturn.
2. **What drove the score**, as Shapley values that add up to the raw score.
3. **How far the row was from flipping**: the nearest one-feature changes, and
   the cheapest change to two features.
4. **Which classes were plausible**, if the model is calibrated.
5. **Which model decided**: the hash, pinned next to the cut used at the time.
6. **The picture**, for a reviewer who reads charts faster than tables: `grove viz`
   draws items 2 and 3's inputs as one page (bars that chain to the score, the
   exact sweep of the features that mattered with the row marked) that can be
   attached to the case (add `-tables` so the numbers print with the picture). See
   [viz/](viz/README.md). The same command with no row, `grove viz -model m.json
   -in recent.csv -o model.html`, draws the model for the file that pins it: its
   hash, how it was trained, which features it leans on, how far each moved the
   recent rows and what ranges it saw.

Two-feature counterfactuals matter here because of the shape of the rules a
model learns:

- **"Bad if A or B"** (a bad certificate *or* a blocklisted address). A row
  flagged on both signals does not flip on either alone, so single-feature flips
  report nothing. That reads as "rock solid" when really two independent signals
  each condemn it. The pair search shows both would have to change, and the
  reviewer can check each signal on its own.
- **"Bad if A and B"** (a new domain *and* many addresses). A flagged row flips
  when either condition is undone, so single flips explain it; but a *missed*
  row needs both changed. The pair search says "it would have been caught with
  age ≤ 99 and ips ≥ 21", which is how false negatives and gaps in a feed get
  investigated.

Keep flips and counterfactuals with the reviewer. In an adversarial setting they
are a recipe for getting past the model.

### Tell legitimate parties what would change the outcome

`Counterfactuals` returns the cheapest changes to one or two features that give
a different class (or a chosen target class), within rules you set: features
that cannot change (`-fixed`), that can only rise or only fall (`-up`, `-down`),
bounds (`-min`, `-max`) and a cost weight per feature (`-weight`). Changed rows
must stay inside the training range, a missing value is never changed, and by
default the answer must be one the model has evidence for (`determined`).

- **Recourse** for decisions that affect people (credit, fraud holds, account
  flags): "approved if income were 8% higher", not just "denied". Mark age and
  history as fixed or up-only so the advice is something a person can do.
  [example/data/loan](../example/data/loan/README.md) works through every rule
  on declined applicants, and checks the advice against the known truth.
- **Remediation** for owners of a flagged site or domain, once ownership is
  verified: "it would score as clean with these two settings". Mark what an
  owner cannot control as fixed, and settings they can add but should not remove
  as up-only.

Limits: a counterfactual says what changes the model's verdict, not what changes
the world. If a feature only tracks badness without causing it, advice built on
it can be gamed, and it is no evidence that the outcome itself would change.

### Give reasons that outside parties can rely on

Shapley values are the default explanation (`-method saabas` gives the faster
path attribution). They divide the credit fairly: a feature's share does not
depend on how deep the trees split on it, and two features that matter equally
get equal credit. That makes them suitable for:

- **Reason codes** in decision letters, statements of reasons and audit reports,
  where "the top three reasons" must mean the same thing from row to row.
- **Model-wide importance**, as the average absolute Shapley value over a set of
  rows. Split gain (`Importance`) favours features with many possible split
  points.
- **Comparing model versions**: which features gained or lost influence after
  retraining.

Limit: an unknown feature is averaged over what the training data did
(path-dependent TreeSHAP), so correlated features, such as domain age and
certificate age, can share credit in ways that look arbitrary. Treat it as a
description of the model, not of the world.

### Answer "which model decided this, on that date?"

Every saved model carries a SHA-256 content hash that `Load` verifies, the
training data's fingerprint, the parameters, each feature's training range and,
once calibrated, the calibration. Log the hash and the cut with each decision,
and any later question about a decision can be answered with the exact model.
A file edited without updating its hash is refused.

### Watch for drift

Two cheap signals, no separate drift system:

- The share of `outsideScope` and `unresolved` rows in live traffic. A rising
  share means inputs are leaving the training range.
- `coverage` on a fresh labelled sample, run on a schedule. A class marked short
  (by more than two standard errors) means the data no longer looks like the
  calibration rows; recalibrate, and consider retraining.

### Debug the model and test its robustness

- `sweep` shows the exact output along one feature, every interval between the
  thresholds the trees use, plus the missing case. It is exact, not a sampled
  partial-dependence curve, so it cannot miss a narrow step, and it shows when a
  rule you expected was barely learned.
- `grove viz` adds a **split map**: for each of the most used features, where the
  model cuts it and how much each cut earned, with the row's value marked. A row
  whose value lies beyond the model's cuts, or in a stretch it never cut, is in a
  region where the model has made no distinctions, which is worth knowing before
  trusting its verdict ([viz/](viz/README.md#3-where-the-model-cuts-split-map)).
  Drawn with no row, the same split map and a gain-importance chart show which
  features the model uses at all ([viz/](viz/README.md#the-model-page)); gain
  favours features with many split points, so read it as what the model used. Give
  it rows and it adds the mean |Shapley| of each feature over them, what the model
  did to those rows; a feature with a big share of gain and a small Shapley bar is
  one the model splits on a lot but these rows barely differ on. It also draws the
  average output as each of the top features varies over those rows (partial
  dependence), which shows the shape of an effect, such as a threshold or a
  plateau, that one number per feature hides; it is the model on those rows, not
  a claim about cause.
- Run `counterfactual` over a labelled set and look at the distribution of the
  cheapest flip. Many verdicts that flip on a tiny change, especially to a
  feature that should not matter, mark where the model is fragile. Pairs catch
  interactions that one-feature flips miss.

### Let an agent assist, not decide

Over MCP an agent can pull a row's explanation, set, flips and counterfactuals
and draft the reviewer's note or the customer's answer. Two rules make this
safe: the agent relays the model's reasons rather than inventing its own, and a
set with more than one class (or an `outsideScope` row) means "ask a person". A
set is an easier stopping rule for an agent than a probability it has to
interpret.

## A worked pipeline: classifying URLs or domains

An example of the patterns working together, for a classifier that labels
sites as phishing or legitimate from signals such as domain age, certificate
age, address count, page entropy, or DNS records (MX, TXT, CAA and so on).

1. **Train** on labelled rows; keep two other labelled sets apart from training
   rows, one for calibration and one for testing.
2. **Calibrate** on the first held-out set (`grove calibrate`, class mode);
   check with `grove coverage` on the second and choose `alpha` from the phish
   miss rate you can accept.
3. **Score** live rows with `predict -assess -set`. Clear `{legit}`-alone,
   `determined` rows automatically. Send `outsideScope`, `unresolved` and every
   other set to review. Log the model hash with each decision.
4. **Review** queued rows and disputes with `why`: status, Shapley reasons,
   flips, the set; and `counterfactual` for verdicts no single change explains.
5. **Remediate**: for verified owners only, run `counterfactual` with
   uncontrollable features fixed and protective settings up-only, and send the
   result as advice.
6. **Monitor** the `outsideScope` share weekly and coverage monthly; recalibrate
   when coverage falls short, and retrain when the out-of-range share keeps
   rising.

Before building, three checks say whether each step is worth it:

| Question | Check |
|---|---|
| How big will the review queue be? | On held-out rows at your `alpha`: all rows minus the `{legit}` alone count that `grove coverage` prints. |
| Do two-feature counterfactuals matter? | Of recent disputes, how many were flagged by two or more independent signals? |
| Do Shapley values change the reasons? | Run `why` with and without `-method saabas` on a few hundred real rows; how often does the top three change order? |

## By domain

Regulatory references are pointers, not legal advice; check the requirements
that apply to you.

| Domain | What they need | grove tools | Caveat |
|---|---|---|---|
| **Lending and credit** | Principal reasons for an adverse action (US ECOA / Regulation B); explaining automated decisions (GDPR); credit scoring is high-risk under the EU AI Act | Shapley reason codes; counterfactuals with fixed and up-only rules for recourse; monotone constraints so a risk factor never lowers the risk; the hash for which model decided | No fairness or disparate-impact metrics; compute those around it |
| **Insurance pricing and underwriting** | Justifying rating factors; regression | Shapley values on Regression; `sweep` for the exact premium curve along one factor; monotone constraints for factors whose direction is known; conformal intervals | Counterfactuals are for classification only |
| **Payments fraud** | Analyst triage; balancing false declines against chargebacks | `tune` with a cost metric; conformal triage; `outsideScope` to manual review; Shapley reasons for the analyst | Fraud drifts fast: track the out-of-range share and recalibrate often |
| **Trust and safety** (bans, takedowns, spam) | A statement of reasons for moderation decisions (EU Digital Services Act); appeals | The dispute and remediation patterns above | Keep flips and counterfactuals away from those being moderated |
| **Security** (malware, phishing, alert triage) | The "why" for analysts; runs in isolated environments | A static binary with no runtime; `Assess` on novel samples; `sweep` to sanity-check learned thresholds; conformal triage | Adversaries probe the boundary; flips and counterfactuals map it for them |
| **Predictive maintenance and IoT** | Runs on edge devices; sensors drop out | `unresolved` when a sensor is missing and training never saw that; `sweep` gives an operator threshold ("above 87°C it flips to failure"); conformal intervals on remaining life | Correlation, not physics |
| **Clinical risk scores** | Calibration; flagging patients unlike the training population | Calibration table and Brier score; conformal sets with a per-class rate; `outsideScope`; the hash for audit trails | Regulated (e.g. FDA guidance on clinical decision support software); the conformal promise is on average, not per patient |
| **Model risk management in banking** (US SR 11-7) | Inventory, independent validation, outcomes analysis | Hash and provenance for the inventory; the overlap check for test leakage; `coverage` and `tune` reports as outcome evidence | Supplies evidence, not the validation itself |
| **Customer support and agents** | "Why was my order flagged?" | Agents call `grove_why` over MCP and draft the answer | The agent must relay the model's reasons, not invent them |
| **Churn and retention** | Choosing an intervention | Counterfactuals with rules suggest the lever nearest to changing the prediction | The model changing its mind is not the customer staying |
| **Research and teaching** | Ground truth for approximate explainers | `sweep` is exact, and `SHAP` is tested against brute-force Shapley values, so both can check approximate tools or show what an ensemble learned | — |

## Compared with other tools

None of these techniques is new; each exists elsewhere, some in stronger forms.
What grove adds is the combination in one dependency-free Go binary, exact where
it can be, from a self-describing model, over a library, CLI, HTTP and MCP. The
tools below are the closest we know of; the list is not exhaustive.

| Piece | Closest tools | How grove compares |
|---|---|---|
| Per-prediction attribution | XGBoost and LightGBM `pred_contrib`, the `shap` package, `treeinterpreter` | The same path-dependent TreeSHAP, plus Saabas; no interventional variant or interaction values |
| Counterfactuals | DiCE, Alibi, OCEAN and other MILP methods, FACET | Those can change more features; grove is exact for one or two features, with rules, and needs no solver |
| Conformal prediction | MAPIE, crepes | Those offer more methods (cross-conformal, conformalized quantile regression); grove has split conformal, per class or marginal, stored in the model and checked by `coverage` |
| Plots | `shap` plots, XGBoost `plot_tree`, dtreeviz | grove draws a waterfall, an exact sweep, a split map and one tree path as a single HTML file with no script, no notebook and no plotting dependency; one row per page, or one page for the model (gain and mean \|Shapley\| importance, exact partial dependence, training ranges); not interactive ([viz/](viz/README.md)) |
| Feature response | Partial dependence and ICE plots | Those sample a grid; `sweep` enumerates the thresholds, so it is exact for one row, and `PartialDependence` (and the model page) is exact over a set of rows |
| Out-of-distribution flags | Alibi Detect | Those are statistical and global; `Assess` is per row, follows the row's tree paths and uses learned-missing flags |
| Threshold choice | scikit-learn `TunedThresholdClassifierCV` | grove searches every distinct score on the rows given, exactly, and reports the interval of equally good cuts |
| Provenance | MLflow, model cards, DVC | Those keep records in an external registry; a grove model file describes itself |
| Explanations behind a server | KServe or Seldon with Alibi, SageMaker Clarify, Vertex Explainable AI | Platforms; grove is one binary, with MCP for agents |

In Go, the tree-ensemble libraries we know of predict only.

## Where grove is not enough

- **Fairness audits.** No group metrics or disparate-impact tests; compute them
  around it where decisions affect people.
- **Counterfactuals over three or more features.** Exact search covers one or
  two features; larger changes need a solver-based tool.
- **Interventional Shapley values.** Treating features as independent needs
  background data stored with the model; grove does not do this.
- **Guarantees for one row.** Conformal coverage is a rate over rows like the
  calibration rows, not a promise about any particular row or subgroup.
- **Causal claims.** Every tool here describes the model, not the world.
- **A public endpoint.** The HTTP server has no authentication: keep it on
  loopback or a unix socket, or behind an authenticating proxy. Cap
  counterfactual work per request with `max_eval`.
