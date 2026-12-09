package main

import (
	"bytes"
	"errors"
	"flag"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/netstar-labs/grove"
	"github.com/netstar-labs/grove/pkg/viz"
)

// ---- viz -------------------------------------------------------------------

// viz draws one row as a single HTML page: a waterfall of what moved its score
// and, for the features that moved it most (or the ones named), the model's
// exact output along that feature. The numbers come from the same calls why
// and sweep make; viz only draws them. With no row it draws the model itself
// instead (vizModel), and with -in as well, how far each feature moved those
// rows.
func vizCmd(args []string) error {
	fs := flagset("viz")
	modelPath := fs.String("model", "model.json", "model path")
	in := fs.String("in", "", "input CSV with header; an empty cell is a missing value (with -row or -source: the row to draw; alone: the rows the model page averages Shapley values over)")
	row := fs.Int("row", 0, "data row to draw (1 = first row after the header; 0, the default, means no row: draw the model page)")
	source := fs.String("source", "", "draw the row whose source column equals this")
	out := fs.String("o", "", "file to write the HTML page to, or - for stdout (required)")
	feature := fs.String("feature", "", "comma-separated features to sweep (default: the -sweeps features that moved the score most)")
	sweeps := fs.Int("sweeps", 3, "how many sweep charts to draw when -feature is not given (0 for none)")
	top := fs.Int("top", 10, "bars before the rest fold into one (the waterfall, or the gain and Shapley charts of a model page)")
	splits := fs.Int("splits", 6, "split-map panels: the features with the most split gain, this row marked if there is one (0 for none)")
	treeN := fs.Int("tree", 0, "draw this round's tree (1-based) as the row's path through it; 0 the tree that moved this score most, -1 none")
	class := fs.String("class", "", "multiclass: the class whose score to explain, by name or index (default: the predicted class; on a model page, every class)")
	nrows := fs.Int("rows", 2000, "model page with -in: explain at most this many rows, evenly spaced (0 for all)")
	dependence := fs.Int("dependence", 4, "model page with -in: partial-dependence panels, for the features with the most split gain (0 for none)")
	tables := fs.Bool("tables", false, "write every table view open, so the page prints or saves as a PDF with its numbers")
	cut := fs.Float64("cut", 0, "binary decision cut on P(class 1) (default 0.5)")
	marginF := fs.String("margin", "", "binary decision cut as a log-odds margin, exact (overrides -cut; tune prints it)")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *out == "" {
		return fmt.Errorf("viz needs -o: a file to write, or - for stdout")
	}
	if err := notInput("-o", *out, "-model", *modelPath, "-in", *in); err != nil {
		return err
	}
	if *sweeps < 0 || *top < 1 || *splits < 0 || *treeN < -1 || *nrows < 0 || *dependence < 0 {
		return fmt.Errorf("-sweeps, -splits, -rows and -dependence must be 0 or more, -top 1 or more, and -tree -1 or more")
	}
	if *row == 0 && *source == "" {
		var rowOnly, needsIn []string
		fs.Visit(func(f *flag.Flag) {
			switch f.Name {
			case "feature", "sweeps", "tree", "cut", "margin":
				rowOnly = append(rowOnly, "-"+f.Name)
			case "dependence":
				if *in == "" {
					needsIn = append(needsIn, "-dependence")
				}
			}
		})
		if len(rowOnly) > 0 {
			return fmt.Errorf("%s apply to one row: give -row or -source, or leave them out to draw the model", strings.Join(rowOnly, ", "))
		}
		if *class != "" && *in == "" {
			return fmt.Errorf("-class on a model page picks which class's Shapley chart to draw, and that needs -in")
		}
		if len(needsIn) > 0 {
			return fmt.Errorf("%s draws from the rows in -in, and none was given", strings.Join(needsIn, ", "))
		}
		return vizModel(vizModelArgs{model: *modelPath, in: *in, out: *out, class: *class, top: *top, splits: *splits, rows: *nrows, dependence: *dependence, tables: *tables})
	}
	var modelOnly []string
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "rows" || f.Name == "dependence" {
			modelOnly = append(modelOnly, "-"+f.Name)
		}
	})
	if len(modelOnly) > 0 {
		return fmt.Errorf("%s apply to the model page: leave -row and -source out to draw it, or leave these out", strings.Join(modelOnly, ", "))
	}
	m, header, rows, cols, err := whyInput(*modelPath, *in)
	if err != nil {
		return err
	}
	sel, err := selectRows(header, rows, *row, *source)
	if err != nil {
		return err
	}
	if len(sel) != 1 {
		return fmt.Errorf("viz needs exactly one row: give -row or a unique -source (%d rows selected)", len(sel))
	}
	ri := sel[0]
	x, err := featuresMissing(header, rows[ri], cols)
	if err != nil {
		return fmt.Errorf("row %d: %w", ri+1, err)
	}
	margin, cutLabel, err := decisionCut(*cut, *marginF)
	if err != nil {
		return err
	}
	ec, scale, headline := verdict(m, x, margin, cutLabel)
	if *class != "" {
		if ec, err = classIndex(m, *class); err != nil {
			return err
		}
		scale = "raw score of " + className(m, ec)
	}
	e, err := m.SHAP(x, ec)
	if err != nil {
		return fmt.Errorf("waterfall: %w", err)
	}
	label := rowLabel(header, rows[ri], ri)

	wf, err := viz.Waterfall(e, viz.WaterfallOptions{Top: *top, Scale: scale, Label: label})
	if err != nil {
		return err
	}
	doc := viz.Doc{Title: "grove: " + label, Subtitle: headline, Sections: []viz.Section{{
		Heading: "What moved this score",
		Note:    "Shapley values on the " + scale + ": the bias plus each feature's effect adds up to this row's score.",
		Body:    wf,
	}}}

	feats, err := sweepFeatures(m, e, *feature, *sweeps)
	if err != nil {
		return err
	}
	for _, f := range feats {
		s, err := m.Sweep(x, f, margin)
		if err != nil {
			return fmt.Errorf("sweep %s: %w", featName(m, f), err)
		}
		o := viz.SweepOptions{Label: label, Unit: true, Score: "score"}
		what := ""
		switch {
		case m.Objective == grove.Regression:
			o.Unit, o.Score = false, "value"
			what = "The predicted value"
		case m.NumClass == 1:
			p := sigmoidF(margin)
			o.Score, o.Cut = "P("+className(m, 1)+")", &p
			what = "P(" + className(m, 1) + "), against the decision cut,"
		default:
			o.Score = "P(predicted class)"
			o.Classes = make([]string, m.NumClass)
			for i := range o.Classes {
				o.Classes[i] = className(m, i)
			}
			what = "The probability of the class the model predicts, coloured by that class,"
		}
		if f < len(m.Ranges) {
			o.Range = &m.Ranges[f]
		}
		body, err := viz.Sweep(s, o)
		if err != nil {
			return fmt.Errorf("sweep %s: %w", featName(m, f), err)
		}
		doc.Sections = append(doc.Sections, viz.Section{
			Heading: "Sweep: " + featName(m, f),
			Note:    what + " as " + featName(m, f) + " varies, the other features held at this row's values. Exact, not sampled: the output changes only at the model's split thresholds.",
			Body:    body,
		})
	}

	if *splits > 0 {
		sm, err := viz.SplitMap(m, x, viz.SplitMapOptions{Top: *splits, Label: label})
		if err != nil {
			return fmt.Errorf("split map: %w", err)
		}
		doc.Sections = append(doc.Sections, viz.Section{
			Heading: "Where the model cuts",
			Note: "The features with the most split gain across all " + plural(m.TreeCount(), "tree", "trees") +
				". A stem rises at each value the model splits on, as tall as the gain those splits earned; the line is this row's value. Heights scale within a panel; the percentage compares features.",
			Body: sm,
		})
	}
	if *treeN >= 0 {
		sec, err := treeSection(m, x, ec, *treeN, scale, e.Raw, label)
		if err != nil {
			return err
		}
		doc.Sections = append(doc.Sections, sec)
	}

	doc.OpenTables = *tables
	return writePage(doc, *out, label)
}

// writePage renders doc and writes it to out (a file, or - for stdout) only if
// the whole page rendered, and a file atomically; it says what it wrote on
// stderr.
func writePage(doc viz.Doc, out, label string) error {
	var page bytes.Buffer
	if err := viz.Page(&page, doc); err != nil {
		return err
	}
	if out == "-" {
		_, err := os.Stdout.Write(page.Bytes())
		return err
	}
	if err := writeFileAtomic(out, page.Bytes()); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "wrote %s: %s, %s\n", out, label, plural(len(doc.Sections), "section", "sections"))
	return nil
}

// writeFileAtomic writes data to a temporary file beside path and renames it
// over path, as Model.SaveFile does, so a failure leaves any existing file
// untouched and removes the temporary one. An existing file keeps its
// permissions; a new one gets 0666 less the umask.
func writeFileAtomic(path string, data []byte) error {
	var f *os.File
	for {
		var err error
		name := filepath.Join(filepath.Dir(path), "."+filepath.Base(path)+".tmp"+strconv.FormatUint(rand.Uint64(), 36))
		if f, err = os.OpenFile(name, os.O_RDWR|os.O_CREATE|os.O_EXCL, 0o666); !errors.Is(err, os.ErrExist) {
			if err != nil {
				return err
			}
			break
		}
	}
	var err error
	if fi, serr := os.Stat(path); serr == nil {
		err = f.Chmod(fi.Mode().Perm())
	}
	if err == nil {
		_, err = f.Write(data)
	}
	if err == nil {
		err = f.Sync()
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err == nil {
		err = os.Rename(f.Name(), path)
	}
	if err != nil {
		os.Remove(f.Name())
	}
	return err
}

type vizModelArgs struct {
	model, in, out, class string
	top, splits, rows     int
	dependence            int
	tables                bool
}

// vizModel draws the model on its own: what it says about itself, how much each
// feature earned in split gain, where it cuts, and what ranges it trained on.
// Given rows (-in) it adds how far each feature moved their scores, as the mean
// absolute Shapley value, which the gain chart cannot say: gain is what the
// model used, this is what it did to these rows.
func vizModel(a vizModelArgs) error {
	var (
		m    *grove.Model
		x    [][]float64
		nall int
		err  error
	)
	if a.in == "" {
		if m, err = grove.LoadFile(a.model); err != nil {
			return err
		}
	} else {
		var header []string
		var rows [][]string
		var cols []int
		if m, header, rows, cols, err = whyInput(a.model, a.in); err != nil {
			return err
		}
		if nall = len(rows); nall == 0 {
			return fmt.Errorf("-in has no data rows")
		}
		for _, i := range sampleRows(nall, a.rows) {
			xi, err := featuresMissing(header, rows[i], cols)
			if err != nil {
				return fmt.Errorf("row %d: %w", i+1, err)
			}
			x = append(x, xi)
		}
	}
	var classes []int // the classes to draw a Shapley chart for
	if x != nil {
		switch {
		case a.class != "":
			c, err := classIndex(m, a.class)
			if err != nil {
				return err
			}
			classes = []int{c}
		default:
			for c := 0; c < m.NumClass; c++ {
				classes = append(classes, c)
			}
		}
	}
	top, splits, out, tables := a.top, a.splits, a.out, a.tables
	sum, err := m.Sum()
	if err != nil {
		return err
	}
	label := "model " + sum[:12]
	card, err := viz.ModelCard(m)
	if err != nil {
		return err
	}
	imp, err := viz.Importance(m, viz.ImportanceOptions{Top: top, Label: label})
	if err != nil {
		return err
	}
	doc := viz.Doc{
		Title:    "grove: " + label,
		Subtitle: fmt.Sprintf("%s model, %s, %s", m.Objective, plural(m.TreeCount(), "tree", "trees"), plural(m.NumFeature, "feature", "features")),
		Sections: []viz.Section{
			{Heading: "The model", Note: "What the model file says about itself.", Body: card},
			{
				Heading: "What the model uses",
				Note:    "Each feature's share of the total split gain: what its splits bought on the training rows, summed over every tree. It says what the model used, not what is true of the world, and it favours features with many possible split points. For what moved one row, draw that row.",
				Body:    imp,
			},
		},
	}
	for _, c := range classes {
		scale := "value"
		switch {
		case m.Objective == grove.Multiclass:
			scale = "raw score of " + className(m, c)
		case m.NumClass == 1 && m.Objective != grove.Regression:
			scale = "log-odds of " + className(m, 1)
		}
		body, err := viz.ShapImportance(m, x, viz.ShapOptions{Class: c, Scale: scale, Top: top, Label: label, Of: nall})
		if err != nil {
			return fmt.Errorf("shapley importance: %w", err)
		}
		heading := "What moved the scores"
		if m.NumClass > 1 {
			heading += ": " + className(m, c)
		}
		doc.Sections = append(doc.Sections, viz.Section{
			Heading: heading,
			Note: "How far each feature moved a row's score (the " + scale + ") on average, in either direction: the mean absolute Shapley value, the figure why prints for one row. " +
				"It describes these rows, not the model alone, so a feature the model uses a lot can have a small bar if the rows barely differ on it. The table's last column gives each feature's share of split gain, to compare with what the model used.",
			Body: body,
		})
	}
	if x != nil && a.dependence > 0 {
		sec, err := dependenceSection(m, x, a.dependence, label)
		if err != nil {
			return err
		}
		if sec != nil {
			doc.Sections = append(doc.Sections, *sec)
		}
	}
	if splits > 0 {
		sm, err := viz.SplitMap(m, nil, viz.SplitMapOptions{Top: splits, Label: label})
		if err != nil {
			return fmt.Errorf("split map: %w", err)
		}
		doc.Sections = append(doc.Sections, viz.Section{
			Heading: "Where the model cuts",
			Note: "The features with the most split gain across all " + plural(m.TreeCount(), "tree", "trees") +
				". A stem rises at each value the model splits on, as tall as the gain those splits earned. Heights scale within a panel; the percentage compares features.",
			Body: sm,
		})
	}
	if len(m.Ranges) > 0 {
		rg, err := viz.Ranges(m)
		if err != nil {
			return err
		}
		doc.Sections = append(doc.Sections, viz.Section{
			Heading: "What training saw",
			Note:    "The lowest and highest value of each feature in the training data. A row outside a range is one the model has no evidence for.",
			Body:    rg,
		})
	} else {
		fmt.Fprintln(os.Stderr, "note: the model records no training ranges (saved by an older version); that table is left out")
	}
	doc.OpenTables = tables
	return writePage(doc, out, label)
}

// treeSection draws the row's path through one tree of the class being
// explained: round (1-based), or when 0 the round whose leaf moved the raw
// score most, the earliest on a tie.
func treeSection(m *grove.Model, x []float64, class, round int, scale string, raw float64, label string) (viz.Section, error) {
	rounds := m.TreeCount() / m.NumClass
	if rounds == 0 {
		return viz.Section{}, fmt.Errorf("the model has no trees to draw; give -tree -1 to leave the tree out")
	}
	if round > rounds {
		return viz.Section{}, fmt.Errorf("-tree %d: the model has %d rounds", round, rounds)
	}
	var nodes []grove.Node
	var path []int
	pick := func(r int) error {
		var err error
		if nodes, err = m.TreeNodes(r, class); err != nil {
			return err
		}
		path, err = m.TreePath(r, class, x)
		return err
	}
	r := round - 1
	if round == 0 {
		best := -1.0
		for i := 0; i < rounds; i++ {
			if err := pick(i); err != nil {
				return viz.Section{}, err
			}
			if v := math.Abs(nodes[path[len(path)-1]].Value); v > best {
				best, r = v, i
			}
		}
	}
	if err := pick(r); err != nil {
		return viz.Section{}, err
	}
	leaf := nodes[path[len(path)-1]].Value
	body, err := viz.TreePath(nodes, path, viz.TreeOptions{Names: m.FeatureNames, X: x, Label: label})
	if err != nil {
		return viz.Section{}, fmt.Errorf("tree path: %w", err)
	}
	which := "The tree that moved this score most"
	if round > 0 {
		which = "The tree you chose"
	}
	return viz.Section{
		Heading: fmt.Sprintf("Tree %d of %d: the path this row took", r+1, rounds),
		Note: fmt.Sprintf("%s. It adds %s to the %s, whose total is %s. Each box is a test the row passed; beside it is the branch it did not take.",
			which, fmtSigned(leaf), scale, fmtSigned(raw)),
		Body: body,
	}, nil
}

// sweepFeatures resolves which features to sweep: the ones named, or else the
// first n features of the explanation, which lists them largest effect first.
func sweepFeatures(m *grove.Model, e *grove.Explanation, named string, n int) ([]int, error) {
	if named != "" {
		var out []int
		for _, name := range strings.Split(named, ",") {
			name = strings.TrimSpace(name)
			if name == "" {
				continue
			}
			f := slices.Index(m.FeatureNames, name)
			if f < 0 {
				return nil, fmt.Errorf("model has no feature %q", name)
			}
			if !slices.Contains(out, f) {
				out = append(out, f)
			}
		}
		if len(out) == 0 {
			return nil, fmt.Errorf("-feature %q names no feature", named)
		}
		return out, nil
	}
	var out []int
	for _, c := range e.Contribs {
		if len(out) == n {
			break
		}
		if c.Feature >= 0 && !slices.Contains(out, c.Feature) {
			out = append(out, c.Feature)
		}
	}
	return out, nil
}

// classIndex resolves -class: a class name, or an index into the model's classes.
func classIndex(m *grove.Model, s string) (int, error) {
	if m.Objective == grove.Regression || m.NumClass == 1 {
		return 0, fmt.Errorf("-class applies to a multiclass model")
	}
	if i := slices.Index(m.Classes, s); i >= 0 {
		return i, nil
	}
	if i, err := strconv.Atoi(s); err == nil && i >= 0 && i < m.NumClass {
		return i, nil
	}
	return 0, fmt.Errorf("-class %q: want one of %s, or an index 0..%d", s, strings.Join(m.Classes, ", "), m.NumClass-1)
}

// dependenceSection draws the average output of the model as each of its n most
// used features (by split gain) varies over the rows x. It is nil for a model
// with no feature that earned any gain.
func dependenceSection(m *grove.Model, x [][]float64, n int, label string) (*viz.Section, error) {
	gain := m.Importance()
	var order []int
	for f, g := range gain {
		if g > 0 {
			order = append(order, f)
		}
	}
	slices.SortStableFunc(order, func(a, b int) int {
		switch {
		case gain[a] > gain[b]:
			return -1
		case gain[a] < gain[b]:
			return 1
		}
		return a - b
	})
	if len(order) > n {
		order = order[:n]
	}
	if len(order) == 0 {
		return nil, nil
	}
	var pds []*grove.PartialDependence
	for _, f := range order {
		pd, err := m.PartialDependence(x, f)
		if err != nil {
			return nil, fmt.Errorf("dependence on %s: %w", featName(m, f), err)
		}
		pds = append(pds, pd)
	}
	o := viz.DependenceOptions{Ranges: m.Ranges, X: x, Label: label, Unit: true, Score: "probability"}
	switch {
	case m.Objective == grove.Regression:
		o.Unit, o.Score = false, "value"
	case m.NumClass == 1:
		o.Score = "P(" + className(m, 1) + ")"
	default:
		o.Classes = make([]string, m.NumClass)
		for i := range o.Classes {
			o.Classes[i] = className(m, i)
		}
	}
	body, err := viz.Dependence(pds, o)
	if err != nil {
		return nil, fmt.Errorf("dependence: %w", err)
	}
	return &viz.Section{
		Heading: "How the output depends on each feature",
		Note: "For the " + plural(len(order), "feature", "features") + " with the most split gain: set the feature to each value in turn on all " +
			plural(len(x), "row", "rows") + " and average the model's output (partial dependence). It is exact for these rows: the output changes only at the model's split thresholds. " +
			"The panels share one vertical scale, so a flat panel is a feature that hardly moves the average. It describes the model on these rows, not the world: where the ticks, the deciles of the rows' values, are sparse the curve is extrapolation, and for correlated features it pairs values the data never has.",
		Body: body,
	}, nil
}

// sampleRows picks at most max of n row indices (0 for no limit), evenly
// spaced and always including the first row, so the same file gives the same
// page and a sorted file is not read from one end only.
func sampleRows(n, max int) []int {
	if max == 0 || n <= max {
		out := make([]int, n)
		for i := range out {
			out[i] = i
		}
		return out
	}
	out := make([]int, max)
	for i := range out {
		out[i] = i * n / max
	}
	return out
}

func plural(n int, one, many string) string {
	if n == 1 {
		return fmt.Sprintf("%d %s", n, one)
	}
	return fmt.Sprintf("%d %s", n, many)
}
