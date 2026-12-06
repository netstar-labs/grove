package viz

import (
	"errors"
	"fmt"
	"html/template"
	"math"
	"slices"
	"strings"

	"github.com/netstar-labs/grove"
)

// ShapOptions shape a Shapley-importance chart.
type ShapOptions struct {
	// Class is the class whose raw score is explained (0 for Binary and
	// Regression).
	Class int
	// Scale says what the score is, for the axis: "log-odds of phish", "value".
	Scale string
	// Top is how many features get their own bar, largest first; the rest fold
	// into one. 0 means 10. The table lists every feature.
	Top int
	// Label names the model, for the chart's accessible name.
	Label string
	// Of is how many rows the rows given were drawn from, when they are a
	// sample: the page says "N of Of rows". 0 or len(X) means they are all of
	// them.
	Of int
}

// ShapImportance draws how far each feature moved the scores of the rows X: the
// mean of the absolute Shapley value (Model.SHAP) of the feature over the rows,
// in the units of the raw score. A feature with a large bar moved the rows' scores a
// lot on average, whichever way. It is what the model did to these rows, not
// what the model could do: a feature the model splits on often can have a
// small bar if these rows rarely differ on it, and the numbers change with the
// rows. Next to it the table gives the mean signed value (which way it pushed
// on average) and the feature's share of split gain on the same class's trees,
// so what the model used and what moved these rows can be compared.
//
// Every row's explanation is checked to add up to its score; one that does not
// is an error. X rows must have the model's features.
func ShapImportance(m *grove.Model, X [][]float64, o ShapOptions) (template.HTML, error) {
	if m == nil {
		return "", errors.New("viz: nil model")
	}
	if len(X) == 0 {
		return "", errors.New("viz: no rows to explain")
	}
	nf := m.NumFeature
	sumAbs := make([]float64, nf)
	sumSigned := make([]float64, nf)
	for i, x := range X {
		e, err := m.SHAP(x, o.Class)
		if err != nil {
			return "", fmt.Errorf("viz: row %d: %w", i+1, err)
		}
		total := e.Bias
		for _, c := range e.Contribs {
			if c.Feature < 0 || c.Feature >= nf {
				return "", fmt.Errorf("viz: row %d: a contribution names feature %d, the model has %d", i+1, c.Feature, nf)
			}
			if math.IsNaN(c.Delta) || math.IsInf(c.Delta, 0) {
				return "", fmt.Errorf("viz: row %d: feature %d has a Shapley value that is not finite", i+1, c.Feature)
			}
			total += c.Delta
			sumAbs[c.Feature] += math.Abs(c.Delta)
			sumSigned[c.Feature] += c.Delta
		}
		if math.Abs(total-e.Raw) > 1e-6*math.Max(1, math.Abs(e.Raw)) {
			return "", fmt.Errorf("viz: row %d: bias and contributions add up to %g, not the score %g", i+1, total, e.Raw)
		}
	}
	n := float64(len(X))
	mean := make([]float64, nf)
	signedMean := make([]float64, nf)
	var total float64
	for f := range mean {
		mean[f], signedMean[f] = sumAbs[f]/n, sumSigned[f]/n
		total += mean[f]
	}

	// Split gain on this class's trees, for the comparison column.
	gain := make([]float64, nf)
	var gainTotal float64
	for r := 0; r < m.TreeCount()/max(m.NumClass, 1); r++ {
		nodes, err := m.TreeNodes(r, o.Class)
		if err != nil {
			return "", err
		}
		for _, nd := range nodes {
			if !nd.Leaf && nd.Feature >= 0 && nd.Feature < nf {
				gain[nd.Feature] += nd.Gain
				gainTotal += nd.Gain
			}
		}
	}

	var used, unused []int
	for f := range mean {
		if mean[f] > 0 {
			used = append(used, f)
		} else {
			unused = append(unused, f)
		}
	}
	if len(used) == 0 {
		return "", errors.New("viz: no feature moved the score of any of these rows")
	}
	slices.SortStableFunc(used, func(a, b int) int {
		switch {
		case mean[a] > mean[b]:
			return -1
		case mean[a] < mean[b]:
			return 1
		}
		return a - b
	})
	top := o.Top
	if top <= 0 {
		top = 10
	}
	gshare := func(f int) float64 {
		if gainTotal == 0 {
			return 0
		}
		return gain[f] / gainTotal
	}
	bar := func(v float64, label, title string) barRow {
		return barRow{v: v, label: label, text: signed(v), title: title,
			attrs: fmt.Sprintf(` data-mean="%s" data-share="%s"`, esc(exact(v)), esc(exact(v/total)))}
	}
	var rows []barRow
	for i, f := range used {
		if i == top {
			break
		}
		name := featureName(m, f)
		rows = append(rows, bar(mean[f], name, fmt.Sprintf("%s: mean |Shapley| %s (%.2f%% of the total); mean signed %s; %.2f%% of the split gain",
			name, signed(mean[f]), 100*mean[f]/total, signedPlus(signedMean[f]), 100*gshare(f))))
	}
	if rest := len(used) - top; rest > 0 {
		var v float64
		for _, f := range used[top:] {
			v += mean[f]
		}
		lab := plural(rest, "other feature", "other features")
		rows = append(rows, bar(v, lab, fmt.Sprintf("%s together: the sum of their mean |Shapley| values, %s (%.2f%% of the total)", lab, signed(v), 100*v/total)))
	}

	scale := o.Scale
	if scale == "" {
		scale = "the raw score"
	}
	var b strings.Builder
	b.WriteString(`<figure>`)
	b.WriteString(rankedBars(rows, "Mean absolute Shapley value of each feature on "+orModel(o.Label)+", in "+scale,
		"mean |Shapley value|, in "+scale, "", 1))
	sample := plural(len(X), "row", "rows")
	if o.Of > len(X) {
		sample = fmt.Sprintf("%d of %s, evenly spaced", len(X), plural(o.Of, "row", "rows"))
	}
	fmt.Fprintf(&b, `<p class="sub">Averaged over %s.`, esc(sample))
	if len(unused) > 0 {
		names := make([]string, 0, 8)
		for i, f := range unused {
			if i == 8 {
				names = append(names, fmt.Sprintf("and %d more", len(unused)-8))
				break
			}
			names = append(names, featureName(m, f))
		}
		fmt.Fprintf(&b, ` Moved none of these rows (no bar): %s.`, esc(strings.Join(names, ", ")))
	}
	b.WriteString(`</p>`)

	b.WriteString(`<details><summary>Table view</summary><table><thead><tr><th>feature</th><th class="n">mean |Shapley|</th><th class="n">share</th><th class="n">mean signed</th><th class="n">share of split gain</th></tr></thead><tbody>`)
	for _, f := range append(slices.Clone(used), unused...) {
		fmt.Fprintf(&b, `<tr><td>%s</td><td class="n">%s</td><td class="n">%.2f%%</td><td class="n">%s</td><td class="n">%.2f%%</td></tr>`,
			esc(featureName(m, f)), esc(signed(mean[f])), 100*mean[f]/total, esc(signedPlus(signedMean[f])), 100*gshare(f))
	}
	b.WriteString(`</tbody></table></details></figure>`)
	return template.HTML(b.String()), nil
}
