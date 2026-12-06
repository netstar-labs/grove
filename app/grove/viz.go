package main

import (
	"bytes"
	"fmt"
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
	class := fs.String("class", "", "multiclass: the class whose score to explain, by name or index (default: the predicted class)")
	cut := fs.Float64("cut", 0, "binary decision cut on P(class 1) (default 0.5)")
	marginF := fs.String("margin", "", "binary decision cut as a log-odds margin, exact (overrides -cut; tune prints it)")
	fs.Parse(args)
	if *out == "" {
		return fmt.Errorf("viz needs -o: a file to write, or - for stdout")
	}
	if *sweeps < 0 || *top < 1 {
		return fmt.Errorf("-sweeps must be 0 or more and -top 1 or more")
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
	fmt.Fprintf(os.Stderr, "wrote %s: %s, %s\n", *out, label, plural(1+len(feats), "chart", "charts"))
	return nil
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
