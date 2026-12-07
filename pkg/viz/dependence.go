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

// DependenceOptions shape a partial-dependence chart.
type DependenceOptions struct {
	// Score names the vertical axis: "P(phish)", "value".
	Score string
	// Unit keeps the vertical axis within [0, 1], for outputs that are
	// probabilities.
	Unit bool
	// Classes names each output when the model has more than one (multiclass):
	// one curve per class, in class order, with a legend. It must have one name
	// per output, or be empty to call them class 0, class 1, ...
	Classes []string
	// Ranges, indexed by feature, shade the span each feature trained on. Outside
	// it the output is flat extrapolation. Optional.
	Ranges []grove.Range
	// X are the rows that were averaged. If given, the deciles of each feature's
	// values are ticked under its curve, so a stretch no row reaches can be seen
	// as the extrapolation it is.
	X [][]float64
	// Label names the model, for the chart's accessible name.
	Label string
}

// Dependence draws, for each feature in pds, the average output of the model as
// that feature takes every value (Model.PartialDependence): a step function,
// constant between the feature's split thresholds, so exact for the rows
// averaged, not sampled. The panels share one vertical scale, so a flat panel is
// a feature that hardly changes the average output and a steep one is a feature
// that does. A regime for the feature missing sits apart on the right of its
// panel. It returns the chart (an SVG, a legend, and a table of every regime) as
// markup for a Section.
//
// A partial dependence describes the model on these rows, not the world; it
// pairs each value with every row's other features, including combinations the
// data never has.
func Dependence(pds []*grove.PartialDependence, o DependenceOptions) (template.HTML, error) {
	if len(pds) == 0 {
		return "", errors.New("viz: no partial dependence to draw")
	}
	k := 0 // outputs per regime
	type panel struct {
		pd    *grove.PartialDependence
		reg   []grove.PDRegime // value regimes, ascending
		miss  *grove.PDRegime
		swing float64
	}
	var ps []panel
	y0, y1 := math.Inf(1), math.Inf(-1)
	for _, pd := range pds {
		if pd == nil || len(pd.Regimes) == 0 {
			return "", errors.New("viz: a feature has no regimes to draw")
		}
		p := panel{pd: pd}
		lo, hi := math.Inf(1), math.Inf(-1)
		for i := range pd.Regimes {
			r := &pd.Regimes[i]
			if k == 0 {
				k = len(r.Mean)
			}
			if len(r.Mean) == 0 || len(r.Mean) != k {
				return "", fmt.Errorf("viz: %s regime %d has %d outputs, want %d", pd.Name, i, len(r.Mean), k)
			}
			for _, v := range r.Mean {
				if math.IsNaN(v) || math.IsInf(v, 0) {
					return "", fmt.Errorf("viz: %s regime %d has a mean that is not finite", pd.Name, i)
				}
				y0, y1 = math.Min(y0, v), math.Max(y1, v)
				lo, hi = math.Min(lo, v), math.Max(hi, v)
			}
			if r.Missing {
				p.miss = r
				continue
			}
			if !(r.Lo < r.Hi) {
				return "", fmt.Errorf("viz: %s regime %d spans (%g, %g], which is empty", pd.Name, i, r.Lo, r.Hi)
			}
			if n := len(p.reg); n > 0 && r.Lo < p.reg[n-1].Hi {
				return "", fmt.Errorf("viz: %s regime %d overlaps the one before it", pd.Name, i)
			}
			p.reg = append(p.reg, *r)
		}
		if len(p.reg) == 0 {
			return "", fmt.Errorf("viz: %s has no value regimes to draw", pd.Name)
		}
		p.swing = hi - lo
		ps = append(ps, p)
	}
	multi := k > 1
	names := make([]string, k)
	for c := range names {
		names[c] = fmt.Sprintf("class %d", c)
	}
	if len(o.Classes) > 0 {
		if len(o.Classes) != k {
			return "", fmt.Errorf("viz: %d class names for %d outputs", len(o.Classes), k)
		}
		copy(names, o.Classes)
	}
	slot := func(c int) int {
		switch {
		case !multi:
			return 1
		case c > 7:
			return 0 // past eight classes the palette stops; the table names them
		}
		return c + 1
	}

	// One vertical scale for every panel.
	if y0 == y1 {
		d := math.Max(1e-3, math.Abs(y0)*0.1)
		y0, y1 = y0-d, y1+d
	}
	pad := 0.10 * (y1 - y0)
	y0, y1 = y0-pad, y1+pad
	if o.Unit {
		y0, y1 = math.Max(0, y0), math.Min(1, y1)
	}
	if err := axisOK("dependence", y0, y1); err != nil {
		return "", err
	}

	const (
		W, left, right = 760.0, 64.0, 676.0
		plotH          = 150.0
		pitch          = plotH + 78
		missX          = 724.0
		ncol           = 40
	)
	var b strings.Builder
	fmt.Fprintf(&b, `<figure><svg viewBox="0 0 %g %g" role="img" aria-label="%s">`, W, pitch*float64(len(ps))+4,
		esc("Average output of "+orModel(o.Label)+" as each feature varies, over the same rows"))
	anyRange, anyRug := false, false
	for i, p := range ps {
		pd := p.pd
		var rng *grove.Range
		if pd.Feature >= 0 && pd.Feature < len(o.Ranges) && o.Ranges[pd.Feature].Seen > 0 {
			rng = &o.Ranges[pd.Feature]
		}
		var dec []float64 // deciles of the rows' values
		if len(o.X) > 0 {
			var vals []float64
			for _, x := range o.X {
				if pd.Feature < len(x) && !math.IsNaN(x[pd.Feature]) && !math.IsInf(x[pd.Feature], 0) {
					vals = append(vals, x[pd.Feature])
				}
			}
			slices.Sort(vals)
			for q := 0; q <= 10 && len(vals) > 0; q++ {
				dec = append(dec, vals[q*(len(vals)-1)/10])
			}
			dec = slices.Compact(dec)
		}

		// Horizontal domain: every finite threshold, the training range and the
		// rows' deciles, padded so an open end has room to show.
		d0, d1 := math.Inf(1), math.Inf(-1)
		grow := func(v float64) {
			if !math.IsNaN(v) && !math.IsInf(v, 0) {
				d0, d1 = math.Min(d0, v), math.Max(d1, v)
			}
		}
		for _, r := range p.reg {
			grow(r.Lo)
			grow(r.Hi)
		}
		if rng != nil {
			grow(rng.Lo)
			grow(rng.Hi)
		}
		for _, v := range dec {
			grow(v)
		}
		if d0 > d1 {
			d0, d1 = -1, 1
		}
		if d0 == d1 {
			d0, d1 = d0-1, d1+1
		}
		padx := 0.05 * (d1 - d0)
		d0, d1 = d0-padx, d1+padx
		if err := axisOK("dependence", d0, d1); err != nil {
			return "", err
		}
		sx := linear{d0, d1, left, right}
		sy := linear{y0, y1, 0, 0}
		top := 8 + pitch*float64(i)
		plotTop, plotBot := top+26, top+26+plotH
		sy.r0, sy.r1 = plotBot, plotTop
		clampX := func(v float64) float64 {
			switch {
			case math.IsInf(v, -1):
				return left
			case math.IsInf(v, 1):
				return right
			}
			return sx.at(v)
		}

		fmt.Fprintf(&b, `<g data-feature="%d" data-swing="%s"><text x="%g" y="%s">%s</text>`, pd.Feature, esc(exact(p.swing)), left, px(top+14),
			esc(fmt.Sprintf("%s · the mean varies by %s", trunc(pd.Name, 32), num(p.swing))))
		for _, t := range ticks(y0, y1, 4) {
			y := sy.at(t)
			fmt.Fprintf(&b, `<line class="grid" x1="%s" x2="%s" y1="%s" y2="%s"/>`, px(left), px(right), px(y), px(y))
			fmt.Fprintf(&b, `<text class="t2" x="%s" y="%s" text-anchor="end" dominant-baseline="central">%s</text>`, px(left-8), px(y), esc(tickLabel(t)))
		}
		for _, t := range ticks(d0, d1, 7) {
			x := sx.at(t)
			fmt.Fprintf(&b, `<line class="grid" x1="%s" x2="%s" y1="%s" y2="%s"/>`, px(x), px(x), px(plotTop), px(plotBot))
			fmt.Fprintf(&b, `<text class="t2" x="%s" y="%s" text-anchor="middle">%s</text>`, px(x), px(plotBot+16), esc(tickLabel(t)))
		}
		fmt.Fprintf(&b, `<line class="axis" x1="%s" x2="%s" y1="%s" y2="%s"/>`, px(left), px(right), px(plotBot), px(plotBot))
		if rng != nil {
			a, z := math.Max(rng.Lo, d0), math.Min(rng.Hi, d1)
			if a < z {
				anyRange = true
				fmt.Fprintf(&b, `<rect class="band k1" x="%s" y="%s" width="%s" height="%s" stroke="none"/>`,
					px(sx.at(a)), px(plotTop), px(sx.at(z)-sx.at(a)), px(plotBot-plotTop))
			}
		}

		// One step path per output: a 2px stretch per regime, a riser between.
		for c := 0; c < k; c++ {
			var d strings.Builder
			for j, r := range p.reg {
				if j == 0 {
					fmt.Fprintf(&d, "M%s %s", px(clampX(r.Lo)), px(sy.at(r.Mean[c])))
				} else {
					fmt.Fprintf(&d, "V%s", px(sy.at(r.Mean[c])))
				}
				fmt.Fprintf(&d, "H%s", px(clampX(r.Hi)))
			}
			fmt.Fprintf(&b, `<path class="seg k%d" d="%s" data-output="%d" data-regimes="%d"/>`, slot(c), d.String(), c, len(p.reg))
		}

		// The rows' deciles, as ticks on the axis.
		for _, v := range dec {
			anyRug = true
			fmt.Fprintf(&b, `<line class="rug" x1="%s" x2="%s" y1="%s" y2="%s"/>`, px(sx.at(v)), px(sx.at(v)), px(plotBot-8), px(plotBot))
		}

		// The missing regime, set apart.
		if p.miss != nil {
			fmt.Fprintf(&b, `<line class="grid" x1="%s" x2="%s" y1="%s" y2="%s"/>`, px(right+22), px(right+22), px(plotTop), px(plotBot))
			for c := 0; c < k; c++ {
				fmt.Fprintf(&b, `<circle class="dot k%d" cx="%s" cy="%s" r="4"/>`, slot(c), px(missX), px(sy.at(p.miss.Mean[c])))
			}
			fmt.Fprintf(&b, `<text class="t2" x="%s" y="%s" text-anchor="middle">missing</text>`, px(missX), px(plotBot+16))
			tip := pd.Name + " missing: " + meanText(p.miss.Mean, names, o.Score, multi)
			fmt.Fprintf(&b, `<g><title>%s</title><rect class="hit" x="%s" y="%s" width="36" height="%s"/></g>`, esc(tip), px(missX-18), px(plotTop), px(plotH))
		}

		// Hover columns across the plot: the regime at each column's centre.
		for j := 0; j < ncol; j++ {
			xa, xb := left+(right-left)*float64(j)/ncol, left+(right-left)*float64(j+1)/ncol
			v := d0 + ((xa+xb)/2-left)/(right-left)*(d1-d0)
			var r *grove.PDRegime
			for q := range p.reg {
				if (v > p.reg[q].Lo || math.IsInf(p.reg[q].Lo, -1)) && v <= p.reg[q].Hi {
					r = &p.reg[q]
					break
				}
			}
			if r == nil {
				continue
			}
			tip := fmt.Sprintf("%s in %s: %s", pd.Name, span(r.Lo, r.Hi), meanText(r.Mean, names, o.Score, multi))
			fmt.Fprintf(&b, `<g><title>%s</title><rect class="hit" x="%s" y="%s" width="%s" height="%s"/></g>`,
				esc(tip), px(xa), px(plotTop), px(xb-xa), px(plotH))
		}
		b.WriteString(`</g>`)
	}
	// The vertical axis title, once, rotated in the left margin of the first panel.
	if o.Score != "" {
		cy := px(8 + 26 + plotH/2)
		fmt.Fprintf(&b, `<text class="t2" x="14" y="%s" text-anchor="middle" transform="rotate(-90 14 %s)">%s</text>`, cy, cy, esc("mean "+o.Score))
	}
	b.WriteString(`</svg>`)

	var items []string
	if multi {
		for c := 0; c < k; c++ {
			items = append(items, fmt.Sprintf(`<li><i class="sw k%d"></i>%s</li>`, slot(c), esc(names[c])))
		}
	}
	if anyRange {
		items = append(items, `<li><i class="sw band"></i>range the model trained on</li>`)
	}
	if anyRug {
		items = append(items, `<li><i class="sw rug"></i>deciles of the rows' values</li>`)
	}
	if len(items) > 0 {
		b.WriteString(`<ul class="legend">` + strings.Join(items, "") + `</ul>`)
	}

	b.WriteString(`<details><summary>Table view</summary><table><thead><tr><th>feature</th><th>values</th>`)
	if multi {
		for c := 0; c < k; c++ {
			fmt.Fprintf(&b, `<th class="n">%s</th>`, esc(names[c]))
		}
	} else {
		fmt.Fprintf(&b, `<th class="n">mean %s</th>`, esc(orScore(o.Score)))
	}
	b.WriteString(`</tr></thead><tbody>`)
	for _, p := range ps {
		for _, r := range p.pd.Regimes {
			vals := "missing"
			if !r.Missing {
				vals = span(r.Lo, r.Hi)
			}
			fmt.Fprintf(&b, `<tr><td>%s</td><td>%s</td>`, esc(p.pd.Name), esc(vals))
			for _, v := range r.Mean {
				fmt.Fprintf(&b, `<td class="n">%s</td>`, esc(signed(v)))
			}
			b.WriteString(`</tr>`)
		}
	}
	b.WriteString(`</tbody></table></details></figure>`)
	return template.HTML(b.String()), nil
}

// meanText prints a regime's means for a tooltip.
func meanText(mean []float64, names []string, score string, multi bool) string {
	if !multi {
		return "mean " + orScore(score) + " = " + num(mean[0])
	}
	parts := make([]string, len(mean))
	for c, v := range mean {
		parts[c] = names[c] + " " + num(v)
	}
	return "mean " + orScore(score) + ": " + strings.Join(parts, ", ")
}
