package main

import (
	"bytes"
	"fmt"
	"math"
	"os"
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
// and sweep make; viz only draws them.
func vizCmd(args []string) error {
	fs := flagset("viz")
	modelPath := fs.String("model", "model.json", "model path")
	in := fs.String("in", "", "input CSV with header (required); an empty cell is a missing value")
	row := fs.Int("row", 0, "data row to draw (1 = first row after the header)")
	source := fs.String("source", "", "draw the row whose source column equals this")
	out := fs.String("o", "", "file to write the HTML page to, or - for stdout (required)")
	feature := fs.String("feature", "", "comma-separated features to sweep (default: the -sweeps features that moved the score most)")
	sweeps := fs.Int("sweeps", 3, "how many sweep charts to draw when -feature is not given (0 for none)")
	top := fs.Int("top", 10, "waterfall bars before the rest fold into one")
	splits := fs.Int("splits", 6, "split-map panels: the features with the most split gain, this row marked (0 for none)")
	treeN := fs.Int("tree", 0, "draw this round's tree (1-based) as the row's path through it; 0 the tree that moved this score most, -1 none")
	class := fs.String("class", "", "multiclass: the class whose score to explain, by name or index (default: the predicted class)")
	tables := fs.Bool("tables", false, "write every table view open, so the page prints or saves as a PDF with its numbers")
	cut := fs.Float64("cut", 0, "binary decision cut on P(class 1) (default 0.5)")
	marginF := fs.String("margin", "", "binary decision cut as a log-odds margin, exact (overrides -cut; tune prints it)")
	fs.Parse(args)
	if *out == "" {
		return fmt.Errorf("viz needs -o: a file to write, or - for stdout")
	}
	if *sweeps < 0 || *top < 1 || *splits < 0 || *treeN < -1 {
		return fmt.Errorf("-sweeps and -splits must be 0 or more, -top 1 or more, and -tree -1 or more")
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
	var page bytes.Buffer
	if err := viz.Page(&page, doc); err != nil {
		return err
	}
	if *out == "-" {
		_, err = os.Stdout.Write(page.Bytes())
		return err
	}
	if err := os.WriteFile(*out, page.Bytes(), 0o644); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "wrote %s: %s, %s\n", *out, label, plural(len(doc.Sections), "chart", "charts"))
	return nil
}

// treeSection draws the row's path through one tree of the class being
// explained: round (1-based), or when 0 the round whose leaf moved the raw
// score most, the earliest on a tie.
func treeSection(m *grove.Model, x []float64, class, round int, scale string, raw float64, label string) (viz.Section, error) {
	rounds := m.TreeCount() / m.NumClass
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

func plural(n int, one, many string) string {
	if n == 1 {
		return fmt.Sprintf("%d %s", n, one)
	}
	return fmt.Sprintf("%d %s", n, many)
}
