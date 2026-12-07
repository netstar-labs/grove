# grove viz: one row, or the model, drawn

`grove viz` turns one row's explanation into a single HTML page you can open, keep or
send: what moved its score, how the model's output changes along the features that
mattered, where the model cuts, and the route the row took through a tree. Every
number on the page comes from the same library call `why` or `sweep` makes. The
page only draws it, so a chart cannot disagree with the text output.

```sh
grove viz -model model.json -in rows.csv -row 3 -o row3.html
open row3.html          # macOS; any browser opens it
```

Give it no row and it draws the model instead: [the model page](#the-model-page).

The page is one file: no script, no external font or image, and a
Content-Security-Policy that forbids both. It follows the browser's light or dark
setting. Under every chart a **Table view** holds the same numbers as text.

## The four charts

### 1. What moved this score (waterfall)

![A waterfall: a bias bar, then one bar per feature, ending at the row's score](img/waterfall.png)

Read it top to bottom. The first bar is the **bias**, the score of a typical
input: the base score plus each tree's average over its training rows, weighted by
node cover (a hessian sum, not a row count), so it is not the plain mean of the
rows' scores (on the training rows of the phishing example the mean score is -3.50 and
the bias is -1.94). Each feature then moves the running total: a **red** bar raises the score and a
**blue** bar lowers it, and the next bar starts where this one ended. The last
bar is the row's own score. The numbers on the right are the Shapley values
`why` prints; the direction is also the sign on the number, so colour is never the
only cue.

In the loan example the bias is +1.07 (toward repaid), the loan amount (−0.81) and
the debt ratio (−0.76) pull hard toward not repaid, the clean late-payment record
(+0.30) pulls back, and the total is −0.37, which is P(yes) = 0.4075, just under
the 0.5 cut. The bars sum to the total (checked: `Waterfall` refuses an
explanation whose bias and contributions do not add up to its score).

`-top N` draws N bars and folds the rest into one ("3 other features"); the table
view lists every feature.

### 2. Sweep: the exact output along one feature

![A step chart of P(class) against one feature, coloured by predicted class](img/sweep-multiclass.png)

For a feature, hold every other feature at the row's values and move this one.
The output is a step function, because a tree compares a feature only with its
split thresholds: between two thresholds nothing can change. So the line is the
model's exact output, not a sample.

- The vertical line and dot mark **the row's own value** and where it sits.
- The shaded band is the span the model **trained on**. Outside it the output is a
  flat extrapolation, with no evidence behind it.
- A binary model draws its **decision cut** as a line; where the step crosses it,
  the verdict flips.
- A multiclass model plots the probability of **the class it predicts at that
  value** and colours each stretch by that class, so a colour change marks a
  class flip. A class keeps its colour whatever else is on the chart.
- A **missing** value is a separate point on the right, because a missing cell
  follows its own learned route.

By default the three features that moved the score most are swept
(`-sweeps N`); `-feature a,b` chooses.

### 3. Where the model cuts (split map)

![Panels of stems at each split threshold, one panel per feature, the row's value marked](img/split-map.png)

One panel per feature, most-used first. A stem stands at each value the model
splits that feature on, as tall as the gain those splits earned; the line is the
row's value. It answers a different question from the sweep: not "what would this
row score" but "where does the model look at all". A row beyond the stems, as
`vibration_rms` = 5.8 is in the sensors example (none of that feature's gain lies
above it), is in a region where the model has made no distinctions.

Heights scale **within** a panel to show its shape; the percentage in each title
is the feature's share of all gain, which is how to compare features. The stems of
a panel sum to the feature's entry in `Importance()` (a test checks it). Nearby
thresholds share a stem, at most 120 per panel; the tooltip says how many splits a
stem holds and where. A feature the model never split on has no panel.

### 4. The path through a tree

![One tree: the tests the row passed, the branch not taken beside each, and the leaf](img/tree-path.png)

One tree, drawn as the row's route: each box is a test the row passed, showing the
row's value against the threshold and the way it went, and the box beside it is the
branch the row did **not** take, as a leaf or as a subtree's size and leaf range.
The route ends at a leaf, which is what this tree adds to the row's raw score. A
model sums hundreds of these; the default is the tree whose leaf moved the score
most, and `-tree N` picks round N. A missing value says it took the learned default.

Only the path is drawn, so the chart is the same size for a tree of any depth.
Hover a box for the node's gain and cover. On a multiclass model it is a tree of
the class being explained (`-class`).

## The model page

```sh
grove viz -model model.json -o model.html                    # from the model file alone
grove viz -model model.json -in test.csv -o model.html       # and what moved these rows
```

With no `-row` or `-source`, `grove viz` draws the model itself, with no row marked.
The model file is enough; give it `-in` rows as well and it adds a chart of what
the model did to them:

- **The model**: a table of what the file says about itself: its content hash (and
  whether the file stored it or it was computed), what it predicts, classes,
  feature and tree counts, learning rate, how it was trained (rows, the data hash,
  the parameters), monotone constraints and calibration. A fact an older model file
  does not record is said to be unrecorded; it is never guessed.
- **What the model uses**: each feature's share of the model's total split gain,
  as ranked bars.

  ![Ranked bars of each feature's share of the model's split gain](img/importance.png)

  Split gain is what a feature's splits bought on the training rows, summed over
  every tree. It says what the model *used*, not what is true of the world, and
  it favours features with many possible split points; a feature the model never
  split on has no bar and is named under the chart. `-top N` draws N bars and folds
  the rest into one, so the bars still add up to 100%. The table view lists every
  feature with its total gain, its share and how many splits it has. The shares
  are `Model.Importance()` divided by its sum (a test checks the bars against it).
- **What moved the scores** (only with `-in`): how far each feature moved the rows'
  scores, as the mean absolute Shapley value.

  ![Ranked bars of each feature's mean absolute Shapley value over 1500 rows](img/shapley.png)

  Each bar is the average, over the file's rows, of the size of the Shapley value
  `why` prints for that feature, in the units of the score (log-odds for a binary
  model, the value for a regression). It is what the model did to *these* rows, so
  a feature the model splits on often can have a short bar if the rows hardly
  differ on it, and the bars change with the rows you give. The table view sets it
  beside the mean *signed* value (which way the feature pushed on average; the
  signed means add up to the rows' mean score minus the bias) and the feature's
  share of split gain on the same class's trees. A multiclass model gets one chart
  per class, each for that class's score; `-class` draws one. `-rows N` explains at
  most N rows (default 2000, evenly spaced from the first; 0 for all) and the page
  says when it sampled. Every row's explanation is checked to add up to its score.
- **How the output depends on each feature** (only with `-in`): the average output
  of the model over the file's rows as one feature takes each value in turn, drawn
  for the four features with the most split gain.

  ![Partial dependence of P(phish) on url_length, ip_count and others, as steps with decile ticks and the trained range shaded](img/dependence.png)

  This is partial dependence. For each value of the feature, every row has that
  feature set to the value and the model's output is averaged over the rows. A
  tree compares a feature only with its own split thresholds, so the average is
  *exactly* a step function that changes only at those thresholds, which is what
  the chart draws (one step per regime between thresholds, one line per class on a
  multiclass model, all panels on one vertical scale so the heights compare). The
  small ticks under each curve mark the deciles of the file's values, the shaded
  band is the range the model trained on, and a dot at the right is what the
  feature being missing gives (drawn only if some tree splits on it). Hover a
  column for the exact mean of the regime at the column's centre (the tooltip
  names its span); a regime too narrow to hold a column's centre has no tooltip,
  so the table view, which lists every regime of every feature, is the complete
  record. In the phishing example the average
  P(phish) rises from 0.096 to 0.429 across `url_length` (0.43 of swing, the
  largest of the four; `ip_count` has 0.10). `-dependence N` draws N panels
  (default 4, 0 for none), taking the features with the most split gain.

  Read it for what it is. It describes the model on *these* rows, not the world.
  Where the file has few rows (the ticks thin out) the curve is built from values
  of the feature paired with other features' values the data never shows together,
  and correlated features make that worse. A flat curve says the average did not
  move, not that no row's output did: the model's effect on one row can be large
  and cancel in the mean, which is what the row's sweep shows. The values are
  computed in one pass of each tree per row, and a test checks them against a
  plain loop over `Predict`.
- **Where the model cuts**: the split map of [chart 3](#3-where-the-model-cuts-split-map),
  without a row's line (`-splits N` panels, 0 for none).
- **What training saw**: each feature's lowest and highest training value and how
  many values were present or missing. A row outside a range is one the model has
  no evidence for. A model saved by an older version records none, so this section
  is left out and `viz` says so on stderr.

The two importances answer different questions, and they can disagree. In the
phishing example, scored on its 1,500 held-out test rows, `ip_count` has 19.9% of the
split gain but only 11.0% of the Shapley total, while `cert_age_days` has 4.4% of
the gain and 10.5% of the Shapley total: the trees split on the IP count a lot, but
these rows differ on it less than on the certificate age. Read gain as what the
model used and the Shapley chart as what it did to the rows you gave. Neither says
why one row got its verdict; for that, draw the row. `-tables` and `-splits` apply
to this page, and `-top` folds both its gain chart and its Shapley chart. The
options that describe one row (`-feature`, `-sweeps`, `-tree`, `-cut`, `-margin`)
are refused by name, not ignored, and so is `-class` when there is no `-in`.
`-dependence` given on purpose without `-in` is an error too, since there are no
rows to average over.

## The table under every chart

![The waterfall with its table view open: feature, value, effect and running total](img/table-view.png)

Every chart is followed by a **Table view** with the same numbers as text: each
contribution and its running total (including the features the waterfall folds
into "other features"), every sweep regime, each split-map panel's totals, every
step of the tree path. It is the text alternative to the picture, so a screen
reader, a search and a copy-paste all work. The split map's table gives each
feature's totals, not its individual thresholds.

It is collapsed by default to keep the page short. `-tables` writes every one
already open, which is the form to use when the page will be printed or saved as a
PDF, so the numbers are on the page whatever a browser does with a collapsed
section:

```sh
grove viz -model model.json -in rows.csv -row 3 -tables -o row3.html
```

## Examples

Four pages, made by [`examples/generate.sh`](examples/generate.sh) from the shipped
[example datasets](../../example/data/README.md) with the commands their
walkthroughs use. Open them in a browser:

| Page | Model | What it shows |
|---|---|---|
| [`phishing-row1.html`](examples/phishing-row1.html) | binary, 200 trees | A verdict the model is sure of: P(phish) = 0.99. A young domain (+4.2) and many IPs (+2.3) dominate; the sweep of `domain_age_days` shows the verdict flipping at about 60 days (P falls from 0.96 to 0.06 between 58.5 and 64.5). |
| [`phishing-model.html`](examples/phishing-model.html) | binary, 200 trees | The same model with no row: its card, the share of gain per feature (the URL length, the IP count, the subdomain count and the domain age take 93% between them; `has_https` takes 0.2%), the mean Shapley value of each feature over the 1,500 test rows, partial dependence for those four features (P(phish) rises from 0.096 to 0.429 across `url_length`), the split map and the training ranges. |
| [`loan-row1.html`](examples/loan-row1.html) | binary, 100 trees | An applicant just under the cut (P(yes) = 0.41). Red and blue bars pull both ways, which is the shape of a borderline verdict. |
| [`sensors-row3.html`](examples/sensors-row3.html) | multiclass, 150 rounds (450 trees) | A worn bearing (P = 0.98). Sweeps coloured by predicted class; the split map shows `vibration_rms` = 5.8 past every cut the model makes on it. |

The row pages use `-sweeps 2 -splits 4` (the defaults are 3 and 6) to keep each file
small: 77, 60 and 177 KB. With the defaults the same pages are 123, 74 and 266 KB.
The model page uses `-splits 4` and is 97 KB, about half of it the four
dependence panels (`-dependence 0` leaves them out). The
numbers quoted above are from the committed pages; floating-point rounding differs
a little between machines (see [the datasets README](../../example/data/README.md)),
so a regenerated page can differ in the last digits and, rarely, in which tree is
the most influential. Tests (`TestVizExamples`,
`TestVizModelExample`) check the committed pages are sound and have the sections
`grove viz` draws today, and fail if they go stale.

The images in this guide are the light-scheme render of these pages' charts (the
importance, Shapley and dependence images are from `phishing-model.html`); the table image is the same loan waterfall rendered from a page made with
`-sweeps 0 -splits 0 -tree -1 -tables`.

A regression model cannot be trained from the CLI, so
[`example/viz`](../../example/viz) draws a binary row and a regression row from the
library:

```sh
GOWORK=off go run ./example/viz -o /tmp/grove-viz && open /tmp/grove-viz/regression.html
```

## Flags

```
grove viz -model m.json -in rows.csv (-row N | -source S) -o page.html      one row
grove viz -model m.json [-in rows.csv] -o page.html                         the model (with -in: and what moved those rows)
    [-feature a,b | -sweeps 3]   sweeps: named features, or the N that moved the score most (0 for none)
    [-splits 6]                  split-map panels (0 for none)
    [-tree N]                    draw round N (1-based); 0 the most influential, -1 none
    [-top 10]                    bars before the rest fold into one (waterfall; model page: gain and Shapley charts)
    [-tables]                    write every table view open (for printing or a PDF)
    [-class name|index]          multiclass: which class's score to explain (model page: which Shapley chart)
    [-rows 2000]                 model page with -in: explain at most N rows, evenly spaced (0 for all)
    [-dependence 4]              model page with -in: partial-dependence panels for the N features with the most gain (0 for none)
    [-cut 0.5 | -margin m]       binary decision cut, as for why and sweep
```

`-o` is required: a file, or `-` for stdout. A row page needs exactly one row (`-row`
or a unique `-source`, with `-in`). With neither, `viz` draws the model page: from the
model file alone, or with `-in` as the rows to average Shapley values over. It
refuses the row-only flags there, and a row page refuses the model-page flags `-rows`
and `-dependence`. Nothing is written if anything fails.

## From Go

`pkg/viz` draws the same charts from a model, so a program can embed them:

```go
e, _ := m.SHAP(x, 0)
wf, _ := viz.Waterfall(e, viz.WaterfallOptions{Scale: "log-odds of bad", Label: "row 3"})
s, _ := m.Sweep(x, f, 0)
sw, _ := viz.Sweep(s, viz.SweepOptions{Score: "P(bad)", Unit: true, Cut: &cut, Range: &m.Ranges[f]})
sm, _ := viz.SplitMap(m, x, viz.SplitMapOptions{Top: 6}) // x nil: no row marked
nodes, _ := m.TreeNodes(round, 0)
path, _ := m.TreePath(round, 0, x)
tp, _ := viz.TreePath(nodes, path, viz.TreeOptions{Names: m.FeatureNames, X: x})
card, _ := viz.ModelCard(m)                              // the model page's pieces: no row needed
imp, _ := viz.Importance(m, viz.ImportanceOptions{Top: 10})
shap, _ := viz.ShapImportance(m, rows, viz.ShapOptions{Class: 0, Scale: "log-odds of bad"}) // rows: [][]float64
pd, _ := m.PartialDependence(rows, f)                    // the average output as feature f varies over rows
dep, _ := viz.Dependence([]*grove.PartialDependence{pd}, viz.DependenceOptions{Score: "P(bad)", Unit: true, Ranges: m.Ranges, X: rows})
rg, _ := viz.Ranges(m)
viz.Page(w, viz.Doc{Title: "row 3", Sections: []viz.Section{{Heading: "Why", Body: wf}, ...}})
```

`Model.TreeNodes` and `Model.TreePath` are the read-only view of the trees that the
last two charts need; `TreePath` routes exactly as `Predict` does (a test pins them
together on every tree, with missing values and rows on every threshold).
[`example/viz`](../../example/viz) is a complete program.

## Safe to open

A feature name comes from your CSV header, so it is untrusted. Every string drawn
is escaped, and the page carries `default-src 'none'; style-src 'unsafe-inline'`, so
even a missed escape could not run script or fetch anything. Tests feed a hostile
header through the package and the CLI.

## Limits

- **Linear axes.** A sweep's or split map's horizontal axis is linear. A feature
  that spans orders of magnitude, with its interesting threshold near zero, draws
  that threshold as a sliver (the `domain_age_days` cliff in the phishing example
  is one). The table view has the exact values.
- **Two importances, neither causal.** Split gain favours features with many split
  points and says nothing about any one row. Mean |Shapley| describes only the rows
  you give it (give it unrepresentative rows and it describes those), and it splits
  credit between features that carry the same information, as Shapley values do.
  Neither says what would happen if a feature changed.
- **Cost of the Shapley chart.** Each row is one TreeSHAP call per class, so the page
  takes time in proportion to rows, trees and depth squared: 1,500 rows on the
  200-tree phishing model took about half a second here. `-rows` caps it.
- **One row, or no row.** A page is one row's or the model's; there is no page that
  compares rows.
- **Size.** A page grows with the number of regimes. A sweep costs about 0.4 to
  0.5 KB per regime (from the difference between the example sweeps' sizes and
  their table rows; a multiclass sweep is at the top of that). A dependence panel
  costs about 8 KB whatever its regimes, for its grid, ticks and 40 hover columns,
  and about 0.1 KB per regime on top (4 panels with 186 regimes between them are
  50 KB of the 97 KB model page). The split map grows with `-splits`. A test
  fails if a dependence panel or a committed example page grows past these by
  much (`TestDependenceSize`, `TestVizExamplePageSizes`); `-dependence 0` and
  `-splits 0` are the ways to a smaller page.
- **Dependence.** It averages the model over the rows given, so it is only as
  representative as they are: where they are sparse (the decile ticks thin out)
  or the features are correlated, the curve at a value pairs it with combinations
  the data never has and extrapolates. Only the features with the most split gain
  get a panel, and a flat curve says the mean did not move, not that no row's
  output did. The vertical scale is shared by the panels, so a feature with a
  small swing looks flat beside a large one; its table view has the numbers.
- **Browsers.** The charts were checked in WebKit, in light and dark. Chrome and
  Firefox were not tried. Hover text is the browser's native SVG tooltip; there is
  no script, so no custom tooltip, filter or zoom.
- **Colour.** The two polarity colours and the first eight class colours were
  checked with a colour-vision validator in both schemes. A model with more than
  eight classes draws the extra classes in neutral grey and names them in the
  table; it never invents a ninth hue.
- **Sensible, not exhaustive.** Shapley values explain this model on this row, not
  the world; the sweep and flips say what the model would do, not what would happen.
  See [why.md](../why.md) for what each tool answers and where it stops.

## Regenerating

```sh
sh docs/viz/examples/generate.sh
```

builds the CLI into a temporary directory, retrains each model, and rewrites the
four pages (with their tables collapsed, as a user gets them). The PNGs in `img/`
(`importance.png`, `shapley.png` and `dependence.png` are from `phishing-model.html`)
are cropped renders of those pages' charts (macOS QuickLook, light scheme, resized
to 1000 px wide) and are not regenerated by the script.
