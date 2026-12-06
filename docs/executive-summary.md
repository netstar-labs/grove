# grove — executive summary

**What it is.** grove is a self-contained gradient-boosted decision tree (GBDT)
library written in pure Go, with a small CLI and HTTP/unix/MCP connectors. It
learns from a table of numeric features — binary or multiclass classification, or
regression — and produces a compact, inspectable model.

**Why it exists.** The best GBDT engines (XGBoost, LightGBM) are C++ with Python
front-ends. They're excellent for offline training but awkward to *deploy*:
scoring a single record inline means shipping a runtime, a native library, or a
model-format bridge. grove trades a slice of top-end accuracy and scale for one
property that matters when the model has to run in production: **one language,
one static binary, zero dependencies, train and score in the same place.** A
model fit offline drops onto any host — including a locked-down, no-outbound box
— and scores at the moment data arrives, with no Python and no network.

**Where it fits.** grove is the model stage of a detection or scoring pipeline: a
feature extractor produces a CSV of numeric features per record, grove turns that
into a classifier, and the trained model scores new records inline — beside, or in
place of, a hand-written rule score. The CSV/CLI path is classification; regression
is available through the library and the connectors. When a verdict is
challenged, by a site owner, a reviewer or an auditor, the same model answers
for it: whether it had evidence, what drove the score, and what would have
changed it.

**What you get.**
- Binary (logistic), multiclass (softmax), and regression (squared-error) objectives.
- Early stopping (on whole groups when rows cluster), row weights, monotone
  constraints that loading re-checks, missing-value handling, and
  HTTP/unix/MCP connectors.
- Histogram-based training that's fast enough for corpora that fit in memory.
- A JSON model you can serialize, embed, diff, and read. It carries a content
  hash that loading verifies, and a record of what it was trained on (rows, data
  fingerprint, parameters, each feature's range), so "which model made this
  call?" has a checkable answer.
- **Interpretability by default** — per-feature gain importance, so every model
  can answer "what did you actually use?"
- **Answers for one verdict.** For any input: whether the model can speak to it
  at all (inside the training data, or an extrapolation it should not be
  trusted on); which features moved its score, adding up to the score; the exact
  output along any one feature; the nearest single-feature change that would
  flip the class; and the cheapest change to one or two features together,
  within what the subject can change (some features fixed, some only up or
  down).
- **A page you can hand over.** `grove viz` draws one verdict as a single HTML
  file, no script and no outside files: the bars that add up to its score, the
  exact output along the features that mattered, where the model cuts them, and
  the row's route through a tree. Each chart carries its numbers as a table, and
  the numbers are the ones `why` and `sweep` print. With no row it draws the model
  itself: its hash and training record, which features it uses, how far each moved
  a set of rows you give it, and what ranges it trained on.
- **Threshold setting you can defend.** The exact best cut for f1, cost or a
  precision floor on held-out rows, the counts at it, a calibration table, and
  a warning when the "held-out" rows are training rows.
- **Error rates with a guarantee.** Conformal prediction turns each verdict into
  a set of plausible classes that holds the true class at a promised rate (90%,
  99%), for each class separately, with no assumption about the model. For
  triage, this means: clear the rows whose set is "legit" alone, and review the
  rest, knowing at least the promised share of phish lands in review.
- All of it from the CLI (`why`, `sweep`, `viz`, `counterfactual`, `tune`,
  `calibrate`, `coverage`, `info`), over HTTP, and to AI agents over MCP.
- Reproducibility — a seeded fit is bit-for-bit repeatable on the same platform.

**What it is not.** Not a distributed trainer, not a GPU engine, not a kitchen
sink of objectives and callbacks. For billions of rows or leaderboard-chasing
accuracy, use the C++ giants. For a few dozen features scored inline with no
dependencies, grove is the right-sized tool. Its explanations are exact Shapley values
(TreeSHAP) by default, with a faster path attribution on request, and
its "what would flip it" changes at most two features at once, and its charts draw
one row, or the model itself: its gain importance, the mean Shapley value of each
feature over the rows you give it, and the average output as the main features vary. The conformal promise holds only for data
like the calibration rows; when the feed drifts, recalibrate. See
[why.md](why.md) for each tool's exactness and limits.
