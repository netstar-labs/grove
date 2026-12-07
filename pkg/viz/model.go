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

// featureName is a feature's name, or f<index> if the model has none for it.
func featureName(m *grove.Model, f int) string {
	if f >= 0 && f < len(m.FeatureNames) && m.FeatureNames[f] != "" {
		return m.FeatureNames[f]
	}
	return fmt.Sprintf("f%d", f)
}

// eachSplit calls fn on every split node of the model's trees that tests a
// feature the model has, round by round and, within a round, class by class.
// class selects one class's trees; a negative class selects every class's.
func eachSplit(m *grove.Model, class int, fn func(grove.Node)) error {
	c0, c1 := 0, m.NumClass
	if class >= 0 {
		c0, c1 = class, class+1
	}
	for r := 0; r < m.TreeCount()/max(m.NumClass, 1); r++ {
		for c := c0; c < c1; c++ {
			nodes, err := m.TreeNodes(r, c)
			if err != nil {
				return err
			}
			for _, n := range nodes {
				if !n.Leaf && n.Feature >= 0 && n.Feature < m.NumFeature {
					fn(n)
				}
			}
		}
	}
	return nil
}

// ModelCard lists what the model file says about itself: its content hash, what
// it predicts, its size, how it was trained, the constraints it keeps and its
// calibration. Facts a model saved by an older version does not record are
// said to be unrecorded, not guessed. It returns a table as markup for a
// Section.
func ModelCard(m *grove.Model) (template.HTML, error) {
	if m == nil {
		return "", errors.New("viz: nil model")
	}
	sum, err := m.Sum()
	if err != nil {
		return "", err
	}
	type kv struct{ k, v string }
	var rows []kv
	add := func(k, v string) { rows = append(rows, kv{k, v}) }

	hash := sum
	if m.Hash == "" {
		hash += " (computed; the file stores none)"
	} else {
		hash += " (verified)"
	}
	add("hash", hash)
	add("predicts", m.Objective)
	if len(m.Classes) > 0 {
		add("classes", strings.Join(m.Classes, ", "))
	}
	add("features", fmt.Sprint(m.NumFeature))
	add("trees", fmt.Sprintf("%d (%s)", m.TreeCount(), plural(m.TreeCount()/max(m.NumClass, 1), "round", "rounds")+" × "+plural(m.NumClass, "class", "classes")))
	add("learning rate", num(m.LearningRate))
	if pv := m.Provenance; pv != nil {
		grew := fmt.Sprintf("%d rows passed to the fit; %d grew trees", pv.Rows, pv.TrainRows)
		if pv.Weighted {
			grew += "; weighted"
		}
		if pv.ZeroWeightRows > 0 {
			grew += fmt.Sprintf("; %d weighed 0", pv.ZeroWeightRows)
		}
		add("trained on", grew)
		add("data hash", pv.DataHash)
		p := pv.Params
		es := "off"
		if p.EarlyStop > 0 {
			es = fmt.Sprintf("%d rounds on a %s hold-out", p.EarlyStop, num(p.ValFraction))
			if pv.ValGroups > 0 {
				es += fmt.Sprintf(" of %s", plural(pv.ValGroups, "whole group", "whole groups"))
			}
		}
		add("parameters", fmt.Sprintf("rounds %d, depth %d, learning rate %s, bins %d, lambda %s, gamma %s, min child weight %s, subsample %s, early stop %s, seed %d",
			p.Rounds, p.MaxDepth, num(p.LearningRate), p.MaxBins, num(p.Lambda), num(p.Gamma), num(p.MinChildWeight), num(p.Subsample), es, p.Seed))
	} else {
		add("trained on", "not recorded (the model was saved by an older version)")
	}
	var mono []string
	for f, d := range m.Monotone {
		switch {
		case d > 0:
			mono = append(mono, featureName(m, f)+" rising")
		case d < 0:
			mono = append(mono, featureName(m, f)+" falling")
		}
	}
	if len(mono) > 0 {
		add("monotone constraints", strings.Join(mono, ", "))
	}
	if c := m.Conformal; c != nil {
		add("calibrated", fmt.Sprintf("conformal %s at %s, on %s", c.Mode, num(1-c.Alpha), plural(c.Rows, "row", "rows")))
	} else {
		add("calibrated", "no")
	}

	var b strings.Builder
	b.WriteString(`<table class="card"><tbody>`)
	for _, r := range rows {
		fmt.Fprintf(&b, `<tr><th scope="row">%s</th><td>%s</td></tr>`, esc(r.k), esc(r.v))
	}
	b.WriteString(`</tbody></table>`)
	return template.HTML(b.String()), nil
}

// ImportanceOptions shape an importance chart.
type ImportanceOptions struct {
	// Top is how many features get their own bar, largest first; the rest fold
	// into one so the bars still add up to 100%. 0 means 10. The table lists
	// every feature.
	Top int
	// Label names the model, for the chart's accessible name.
	Label string
}

// barRow is one bar of a ranked-bars chart: its length v (in the chart's own
// units), its label, the text to its right, its tooltip, and any data-*
// attributes that carry the exact values.
type barRow struct {
	v                         float64
	label, text, title, attrs string
}

// rankedBars draws horizontal bars, one per row, in the order given. Bar
// length is linear in v from zero. disp is how many display units one unit of v
// is (100 to show a share as a percent, 1 otherwise), suffix follows each tick
// label, and axis titles the axis.
func rankedBars(rows []barRow, aria, axis, suffix string, disp float64) string {
	const (
		W, left, right = 760.0, 250.0, 660.0
		top0, rowH     = 8.0, 28.0
		barH           = 16.0
	)
	maxV := 0.0
	for _, r := range rows {
		maxV = math.Max(maxV, r.v)
	}
	hi := maxV * 1.05
	sc := linear{0, hi, left, right}
	plotTop, plotBot := top0, top0+rowH*float64(len(rows))
	H := plotBot + 44
	var b strings.Builder
	fmt.Fprintf(&b, `<svg viewBox="0 0 %g %g" role="img" aria-label="%s">`, W, H, esc(aria))
	for _, t := range ticks(0, hi*disp, 5) {
		x := sc.at(t / disp)
		fmt.Fprintf(&b, `<line class="grid" x1="%s" x2="%s" y1="%s" y2="%s"/>`, px(x), px(x), px(plotTop), px(plotBot))
		fmt.Fprintf(&b, `<text class="t2" x="%s" y="%s" text-anchor="middle">%s%s</text>`, px(x), px(plotBot+16), esc(tickLabel(t)), esc(suffix))
	}
	fmt.Fprintf(&b, `<line class="axis" x1="%s" x2="%s" y1="%s" y2="%s"/>`, px(left), px(left), px(plotTop), px(plotBot))
	fmt.Fprintf(&b, `<text class="t2" x="%s" y="%s" text-anchor="middle">%s</text>`, px((left+right)/2), px(plotBot+36), esc(axis))
	for i, r := range rows {
		y := plotTop + rowH*float64(i)
		cy := y + rowH/2
		w := math.Max(sc.at(r.v)-left, 1.5)
		fmt.Fprintf(&b, `<g><title>%s</title><rect class="hit" x="0" y="%s" width="%g" height="%g"/>`, esc(r.title), px(y), W, rowH)
		fmt.Fprintf(&b, `<text x="%s" y="%s" text-anchor="end" dominant-baseline="central">%s</text>`, px(left-10), px(cy), esc(trunc(r.label, 34)))
		fmt.Fprintf(&b, `<rect class="bar one" x="%s" y="%s" width="%s" height="%g" rx="3"%s/>`, px(left), px(cy-barH/2), px(w), barH, r.attrs)
		fmt.Fprintf(&b, `<text x="%s" y="%s" dominant-baseline="central">%s</text></g>`, px(right+12), px(cy), esc(r.text))
	}
	b.WriteString(`</svg>`)
	return b.String()
}

// Importance draws each feature's share of the model's total split gain as a
// ranked bar. Split gain is what a split bought on the training rows, summed
// over every split on the feature in every tree: it says what the model used,
// not what is true of the world, and it tends to favour features with many
// possible split points. The shares are Model.Importance divided by its sum.
// Features the model never split on get no bar and are named under the chart;
// the table lists every feature with its gain and its number of splits.
func Importance(m *grove.Model, o ImportanceOptions) (template.HTML, error) {
	if m == nil {
		return "", errors.New("viz: nil model")
	}
	gain := m.Importance()
	splits := make([]int, len(gain))
	if err := eachSplit(m, -1, func(n grove.Node) { splits[n.Feature]++ }); err != nil {
		return "", err
	}
	total := 0.0
	for f, g := range gain {
		if math.IsNaN(g) || math.IsInf(g, 0) {
			return "", fmt.Errorf("viz: feature %d has a gain that is not finite", f)
		}
		if g > 0 { // the ranked features share the positive gain; a negative one (an old file) is not part of it
			total += g
		}
	}
	used, unused := rank(gain)
	if len(used) == 0 {
		return "", errors.New("viz: the model has no splits that earned any gain")
	}
	top := o.Top
	if top <= 0 {
		top = 10
	}
	bar := func(g float64, label, title string) barRow {
		return barRow{v: g / total, label: label, text: fmt.Sprintf("%.1f%%", 100*g/total), title: title,
			attrs: fmt.Sprintf(` data-gain="%s" data-share="%s"`, esc(exact(g)), esc(exact(g/total)))}
	}
	var rows []barRow
	for i, f := range used {
		if i == top {
			break
		}
		n := featureName(m, f)
		rows = append(rows, bar(gain[f], n,
			fmt.Sprintf("%s: %.2f%% of the gain (%s, %s)", n, 100*gain[f]/total, num(gain[f]), plural(splits[f], "split", "splits"))))
	}
	if rest := len(used) - top; rest > 0 {
		var g float64
		for _, f := range used[top:] {
			g += gain[f]
		}
		lab := plural(rest, "other feature", "other features")
		rows = append(rows, bar(g, lab, fmt.Sprintf("%s together: %.2f%% of the gain", lab, 100*g/total)))
	}

	var b strings.Builder
	b.WriteString(`<figure>`)
	b.WriteString(rankedBars(rows, "Each feature's share of the split gain of "+orModel(o.Label), "share of the model's total split gain", "%", 100))
	if len(unused) > 0 {
		names := make([]string, 0, 8)
		for i, f := range unused {
			if i == 8 {
				names = append(names, fmt.Sprintf("and %d more", len(unused)-8))
				break
			}
			names = append(names, featureName(m, f))
		}
		fmt.Fprintf(&b, `<p class="sub">Never split on (no bar): %s.</p>`, esc(strings.Join(names, ", ")))
	}

	b.WriteString(`<details><summary>Table view</summary><table><thead><tr><th>feature</th><th class="n">total gain</th><th class="n">share</th><th class="n">splits</th></tr></thead><tbody>`)
	order := append(slices.Clone(used), unused...)
	for _, f := range order {
		fmt.Fprintf(&b, `<tr><td>%s</td><td class="n">%s</td><td class="n">%.2f%%</td><td class="n">%d</td></tr>`,
			esc(featureName(m, f)), esc(num(gain[f])), 100*gain[f]/total, splits[f])
	}
	b.WriteString(`</tbody></table></details></figure>`)
	return template.HTML(b.String()), nil
}

// Ranges tabulates what training saw of each feature: the lowest and highest
// value, how many values were present, and how many were missing. A row outside
// a feature's range is one the model has no evidence for. It refuses a model
// that records no ranges (one saved by an older version).
func Ranges(m *grove.Model) (template.HTML, error) {
	if m == nil {
		return "", errors.New("viz: nil model")
	}
	if len(m.Ranges) == 0 {
		return "", errors.New("viz: the model records no training ranges")
	}
	var b strings.Builder
	b.WriteString(`<table><thead><tr><th>feature</th><th class="n">lowest</th><th class="n">highest</th><th class="n">values seen</th><th class="n">missing</th><th class="n">missing share</th></tr></thead><tbody>`)
	for f, r := range m.Ranges {
		lo, hi := "no values", "no values"
		if r.Seen > 0 {
			lo, hi = cellText(r.Lo), cellText(r.Hi)
		}
		share := "0%"
		if n := r.Seen + r.Missing; n > 0 {
			share = fmt.Sprintf("%.1f%%", 100*float64(r.Missing)/float64(n))
		}
		fmt.Fprintf(&b, `<tr><td>%s</td><td class="n">%s</td><td class="n">%s</td><td class="n">%d</td><td class="n">%d</td><td class="n">%s</td></tr>`,
			esc(featureName(m, f)), esc(lo), esc(hi), r.Seen, r.Missing, share)
	}
	b.WriteString(`</tbody></table>`)
	return template.HTML(b.String()), nil
}
