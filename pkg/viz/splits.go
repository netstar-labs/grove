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

// SplitMapOptions shape a split map.
type SplitMapOptions struct {
	// Top is how many features get a panel, most total gain first. 0 means 6.
	Top int
	// Label names the model or row, for the chart's accessible name.
	Label string
}

type splitAt struct{ thr, gain float64 }

// SplitMap draws where the model cuts. Each of the Top features that earned the
// most split gain gets a panel: the feature's value runs along the axis and a
// stem rises at every value the model splits on, as tall as the gain those
// splits earned (nearby thresholds share a stem, so a panel has at most 120).
// The summed stem heights of a panel are the feature's entry in
// Model.Importance. Heights scale within a panel, to show its shape; the
// panel's title gives the feature's share of all the gain, to compare features.
//
// If x is not nil, each panel marks the row's own value, to show which side of
// the model's cuts it falls on. It returns the chart (an SVG and a table of
// every panel) as markup for a Section.
func SplitMap(m *grove.Model, x []float64, o SplitMapOptions) (template.HTML, error) {
	if m == nil {
		return "", errors.New("viz: nil model")
	}
	if x != nil && len(x) < m.NumFeature {
		return "", fmt.Errorf("viz: row has %d features, the model needs %d", len(x), m.NumFeature)
	}
	feats := make([][]splitAt, m.NumFeature)
	gain := make([]float64, m.NumFeature)
	total := 0.0
	splits := 0
	rounds := m.TreeCount() / max(m.NumClass, 1)
	for r := 0; r < rounds; r++ {
		for c := 0; c < m.NumClass; c++ {
			nodes, err := m.TreeNodes(r, c)
			if err != nil {
				return "", err
			}
			for _, n := range nodes {
				if n.Leaf || n.Feature < 0 || n.Feature >= m.NumFeature {
					continue
				}
				feats[n.Feature] = append(feats[n.Feature], splitAt{n.Threshold, n.Gain})
				gain[n.Feature] += n.Gain
				total += n.Gain
				splits++
			}
		}
	}
	var order []int
	for f := range feats {
		if gain[f] > 0 {
			order = append(order, f)
		}
	}
	if len(order) == 0 {
		return "", errors.New("viz: the model has no splits that earned any gain")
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
	top := o.Top
	if top <= 0 {
		top = 6
	}
	if len(order) > top {
		order = order[:top]
	}

	const (
		W, left, right = 760.0, 44.0, 724.0
		pitch, plotH   = 100.0, 48.0
		nbins          = 120
	)
	H := 8 + pitch*float64(len(order))
	var b strings.Builder
	fmt.Fprintf(&b, `<figure><svg viewBox="0 0 %g %g" role="img" aria-label="%s">`, W, H,
		esc("Where the model splits each of its "+fmt.Sprint(len(order))+" most used features, "+orModel(o.Label)))
	type trow struct {
		name             string
		gain, share, val float64
		n, distinct      int
		marker           bool
	}
	var table []trow
	for i, f := range order {
		name := fmt.Sprintf("f%d", f)
		if f < len(m.FeatureNames) && m.FeatureNames[f] != "" {
			name = m.FeatureNames[f]
		}
		val := math.NaN()
		if x != nil {
			val = x[f]
		}
		lo, hi := math.Inf(1), math.Inf(-1)
		for _, s := range feats[f] {
			lo, hi = math.Min(lo, s.thr), math.Max(hi, s.thr)
		}
		if f < len(m.Ranges) && m.Ranges[f].Seen > 0 {
			for _, v := range []float64{m.Ranges[f].Lo, m.Ranges[f].Hi} {
				if !math.IsInf(v, 0) && !math.IsNaN(v) {
					lo, hi = math.Min(lo, v), math.Max(hi, v)
				}
			}
		}
		marker := !math.IsNaN(val) && !math.IsInf(val, 0)
		if marker {
			lo, hi = math.Min(lo, val), math.Max(hi, val)
		}
		if lo == hi {
			lo, hi = lo-1, hi+1
		}
		p := 0.03 * (hi - lo)
		lo, hi = lo-p, hi+p
		if err := axisOK("split map", lo, hi); err != nil {
			return "", err
		}
		sc := linear{lo, hi, left, right}

		type bin struct {
			gain, a, z float64
			n          int
		}
		bins := make([]bin, nbins)
		distinct := map[float64]bool{}
		for _, s := range feats[f] {
			k := min(nbins-1, max(0, int((s.thr-lo)/(hi-lo)*nbins)))
			if bins[k].n == 0 {
				bins[k].a, bins[k].z = s.thr, s.thr
			}
			bins[k].gain += s.gain
			bins[k].a, bins[k].z = math.Min(bins[k].a, s.thr), math.Max(bins[k].z, s.thr)
			bins[k].n++
			distinct[s.thr] = true
		}
		peak := 0.0
		for _, bn := range bins {
			peak = math.Max(peak, bn.gain)
		}

		y0 := 8 + pitch*float64(i)
		plotTop, plotBot := y0+26, y0+26+plotH
		title := fmt.Sprintf("%s · %.1f%% of the model's gain", trunc(name, 32), 100*gain[f]/total)
		if marker {
			title += " · this row: " + num(val)
		} else if x != nil {
			title += " · this row: missing"
		}
		fmt.Fprintf(&b, `<g data-feature="%d" data-gain="%s"><text x="%g" y="%s">%s</text>`, f, esc(exact(gain[f])), left, px(y0+14), esc(title))
		for _, t := range ticks(lo, hi, 6) {
			tx := sc.at(t)
			fmt.Fprintf(&b, `<line class="grid" x1="%s" x2="%s" y1="%s" y2="%s"/>`, px(tx), px(tx), px(plotTop), px(plotBot))
			fmt.Fprintf(&b, `<text class="t2" x="%s" y="%s" text-anchor="middle">%s</text>`, px(tx), px(plotBot+14), esc(tickLabel(t)))
		}
		fmt.Fprintf(&b, `<line class="axis" x1="%g" x2="%g" y1="%s" y2="%s"/>`, left, right, px(plotBot), px(plotBot))
		bw := math.Max((right-left)/nbins-1.5, 1.5)
		for k, bn := range bins {
			if bn.n == 0 {
				continue
			}
			h := math.Max(bn.gain/peak*plotH, 2)
			bx := left + float64(k)*(right-left)/nbins
			tip := fmt.Sprintf("%s: %s, total gain %s", name, plural(bn.n, "split", "splits"), num(bn.gain))
			if bn.a != bn.z {
				tip += fmt.Sprintf(", thresholds %s to %s", num(bn.a), num(bn.z))
			} else {
				tip += ", threshold " + num(bn.a)
			}
			fmt.Fprintf(&b, `<g><title>%s</title><rect class="stem" x="%s" y="%s" width="%s" height="%s" rx="1.5" data-gain="%s" data-n="%d"/></g>`,
				esc(tip), px(bx), px(plotBot-h), px(bw), px(h), esc(exact(bn.gain)), bn.n)
		}
		if marker {
			fmt.Fprintf(&b, `<line class="here" x1="%s" x2="%s" y1="%s" y2="%s"/>`, px(sc.at(val)), px(sc.at(val)), px(plotTop), px(plotBot))
		}
		b.WriteString(`</g>`)
		table = append(table, trow{name, gain[f], gain[f] / total, val, len(feats[f]), len(distinct), marker})
	}
	b.WriteString(`</svg>`)

	b.WriteString(`<details><summary>Table view</summary><table><thead><tr><th>feature</th><th class="n">total gain</th><th class="n">share</th><th class="n">splits</th><th class="n">distinct thresholds</th>`)
	if x != nil {
		b.WriteString(`<th class="n">this row</th>`)
	}
	b.WriteString(`</tr></thead><tbody>`)
	for _, t := range table {
		fmt.Fprintf(&b, `<tr><td>%s</td><td class="n">%s</td><td class="n">%.1f%%</td><td class="n">%d</td><td class="n">%d</td>`,
			esc(t.name), esc(num(t.gain)), 100*t.share, t.n, t.distinct)
		if x != nil {
			fmt.Fprintf(&b, `<td class="n">%s</td>`, esc(cellText(t.val)))
		}
		b.WriteString(`</tr>`)
	}
	fmt.Fprintf(&b, `</tbody></table><p>%s across %s in the model.</p></details></figure>`,
		esc(plural(splits, "split", "splits")), esc(plural(m.TreeCount(), "tree", "trees")))
	return template.HTML(b.String()), nil
}

func orModel(s string) string {
	if s == "" {
		return "the model"
	}
	return s
}
