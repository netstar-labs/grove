package viz

import (
	"errors"
	"fmt"
	"html/template"
	"math"
	"strings"

	"github.com/netstar-labs/grove"
)

// SweepOptions shape a sweep chart.
type SweepOptions struct {
	// Score names the vertical axis: "P(bad)", "value".
	Score string
	// Unit fixes the vertical axis to [0, 1], for scores that are probabilities.
	Unit bool
	// Cut, if set, draws the decision cut on Score as a line (binary models).
	Cut *float64
	// Range, if set and it has seen data, shades the span the model trained on.
	// Outside it the model's output is flat extrapolation.
	Range *grove.Range
	// Classes, one name per class index, colour each regime by its class and
	// add a legend (multiclass models). Empty draws every regime in one colour.
	Classes []string
	// Label names the row, for the chart's accessible name.
	Label string
}

// Sweep draws s: the model's exact output along one feature, the other
// features held at the row's values. The output is a step function, constant
// between a feature's split thresholds, so the chart is exact, not sampled:
// each horizontal stretch is one regime from Model.Sweep. The row's own value
// is marked. A regime for the feature missing, if any, sits apart on the right.
// It returns the chart (an SVG, a legend where one is needed, and a table of
// every regime) as markup for a Section.
func Sweep(s *grove.SweepResult, o SweepOptions) (template.HTML, error) {
	if s == nil || len(s.Regimes) == 0 {
		return "", errors.New("viz: no regimes to draw")
	}
	var reg []grove.Regime // the value regimes, ascending
	var miss *grove.Regime
	missIdx := -1
	for i := range s.Regimes {
		r := &s.Regimes[i]
		if math.IsNaN(r.Score) || math.IsInf(r.Score, 0) {
			return "", fmt.Errorf("viz: regime %d has a score that is not finite", i)
		}
		if r.Missing {
			miss, missIdx = r, i
			continue
		}
		if !(r.Lo < r.Hi) {
			return "", fmt.Errorf("viz: regime %d spans (%g, %g], which is empty", i, r.Lo, r.Hi)
		}
		reg = append(reg, *r)
	}
	if len(reg) == 0 {
		return "", errors.New("viz: no value regimes to draw")
	}
	useRange := o.Range != nil && o.Range.Seen > 0

	// Horizontal domain: every finite threshold, the row's value and the
	// training range, padded so an open end has room to show.
	d0, d1 := math.Inf(1), math.Inf(-1)
	grow := func(v float64) {
		if !math.IsNaN(v) && !math.IsInf(v, 0) {
			d0, d1 = math.Min(d0, v), math.Max(d1, v)
		}
	}
	for _, r := range reg {
		grow(r.Lo)
		grow(r.Hi)
	}
	grow(s.Value)
	if useRange {
		grow(o.Range.Lo)
		grow(o.Range.Hi)
	}
	if d0 > d1 {
		d0, d1 = -1, 1
	}
	if d0 == d1 {
		d0, d1 = d0-1, d1+1
	}
	pad := 0.10 * (d1 - d0)
	d0, d1 = d0-pad, d1+pad
	if err := axisOK("sweep", d0, d1); err != nil {
		return "", err
	}

	// Vertical domain.
	y0, y1 := 0.0, 1.0
	if !o.Unit {
		y0, y1 = math.Inf(1), math.Inf(-1)
		for _, r := range s.Regimes {
			y0, y1 = math.Min(y0, r.Score), math.Max(y1, r.Score)
		}
		if o.Cut != nil {
			y0, y1 = math.Min(y0, *o.Cut), math.Max(y1, *o.Cut)
		}
		if y0 == y1 {
			d := math.Max(1, math.Abs(y0)*0.1)
			y0, y1 = y0-d, y1+d
		}
		p := 0.10 * (y1 - y0)
		y0, y1 = y0-p, y1+p
		if err := axisOK("sweep", y0, y1); err != nil {
			return "", err
		}
	}

	const (
		W, H             = 760.0, 332.0
		left, right      = 64.0, 676.0
		plotTop, plotBot = 30.0, 266.0
		missX            = 724.0
	)
	sx := linear{d0, d1, left, right}
	sy := linear{y0, y1, plotBot, plotTop}
	clampX := func(v float64) float64 { // an infinite end runs to the plot's edge
		switch {
		case math.IsInf(v, -1):
			return left
		case math.IsInf(v, 1):
			return right
		}
		return sx.at(v)
	}

	multi := len(o.Classes) > 0
	slot := func(class int) int {
		if !multi {
			return 1
		}
		if class < 0 || class > 7 {
			return 0 // past eight classes the palette stops; the table names them
		}
		return class + 1
	}

	var b strings.Builder
	fmt.Fprintf(&b, `<figure><svg viewBox="0 0 %g %g" role="img" aria-label="%s">`, W, H,
		esc("Exact model output along "+s.Name+" for "+orRow(o.Label)+", other features held fixed"))

	// Grid and axes.
	for _, t := range ticks(y0, y1, 5) {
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
	fmt.Fprintf(&b, `<text class="t2" x="%s" y="%s" text-anchor="middle">%s</text>`, px((left+right)/2), px(plotBot+36), esc(s.Name))
	if o.Score != "" { // rotated, in the left margin, clear of the ticks and the marker label
		cy := px((plotTop + plotBot) / 2)
		fmt.Fprintf(&b, `<text class="t2" x="14" y="%s" text-anchor="middle" transform="rotate(-90 14 %s)">%s</text>`, cy, cy, esc(o.Score))
	}

	// The span the model trained on.
	if useRange {
		a, z := math.Max(o.Range.Lo, d0), math.Min(o.Range.Hi, d1)
		if a < z {
			fmt.Fprintf(&b, `<rect class="band k1" x="%s" y="%s" width="%s" height="%s" stroke="none"/>`,
				px(sx.at(a)), px(plotTop), px(sx.at(z)-sx.at(a)), px(plotBot-plotTop))
		}
	}
	if o.Cut != nil {
		y := sy.at(*o.Cut)
		fmt.Fprintf(&b, `<line class="cut" x1="%s" x2="%s" y1="%s" y2="%s"/>`, px(left), px(right), px(y), px(y))
		fmt.Fprintf(&b, `<text class="t2" x="%s" y="%s" text-anchor="end">cut %s</text>`, px(right-4), px(y-4), esc(num(*o.Cut)))
	}

	// The step function: a 2px stretch per regime, a hairline riser between.
	for i, r := range reg {
		x0, x1 := clampX(r.Lo), clampX(r.Hi)
		y := sy.at(r.Score)
		if i+1 < len(reg) {
			fmt.Fprintf(&b, `<line class="step" x1="%s" x2="%s" y1="%s" y2="%s"/>`, px(x1), px(x1), px(y), px(sy.at(reg[i+1].Score)))
		}
		fmt.Fprintf(&b, `<line class="seg k%d" x1="%s" x2="%s" y1="%s" y2="%s" data-score="%s"/>`,
			slot(r.Class), px(x0), px(x1), px(y), px(y), esc(exact(r.Score)))
	}

	// The row's own value.
	cur := -1
	if s.Current >= 0 && s.Current < len(s.Regimes) {
		cur = s.Current
	}
	if cur >= 0 && !s.Regimes[cur].Missing && !math.IsNaN(s.Value) && !math.IsInf(s.Value, 0) {
		x := sx.at(s.Value)
		r := s.Regimes[cur]
		fmt.Fprintf(&b, `<line class="here" x1="%s" x2="%s" y1="%s" y2="%s"/>`, px(x), px(x), px(plotTop), px(plotBot))
		// The label sits above the plot, centred on the marker but kept inside it.
		lx := math.Min(math.Max(x, left+50), right-50)
		fmt.Fprintf(&b, `<text x="%s" y="%s" text-anchor="middle">this row: %s</text>`, px(lx), px(plotTop-8), esc(num(s.Value)))
		fmt.Fprintf(&b, `<circle class="dot k%d" cx="%s" cy="%s" r="5"/>`, slot(r.Class), px(x), px(sy.at(r.Score)))
	}

	// The missing regime, set apart.
	if miss != nil {
		fmt.Fprintf(&b, `<line class="grid" x1="%s" x2="%s" y1="%s" y2="%s"/>`, px(right+22), px(right+22), px(plotTop), px(plotBot))
		fmt.Fprintf(&b, `<circle class="dot k%d" cx="%s" cy="%s" r="%d"/>`, slot(miss.Class), px(missX), px(sy.at(miss.Score)), map[bool]int{true: 5, false: 4}[cur == missIdx])
		fmt.Fprintf(&b, `<text class="t2" x="%s" y="%s" text-anchor="middle">missing</text>`, px(missX), px(plotBot+16))
		if cur == missIdx {
			fmt.Fprintf(&b, `<text x="%s" y="%s" text-anchor="middle">this row</text>`, px(missX), px(plotTop-8))
		}
	}

	// Hover targets, one per regime across the whole plot height.
	for i, r := range s.Regimes {
		tip := fmt.Sprintf("%s %s: %s = %s", s.Name, "missing", orScore(o.Score), num(r.Score))
		x0, x1 := missX-18, missX+18
		if !r.Missing {
			tip = fmt.Sprintf("%s in %s: %s = %s", s.Name, span(r.Lo, r.Hi), orScore(o.Score), num(r.Score))
			x0, x1 = clampX(r.Lo), clampX(r.Hi)
		}
		if multi {
			tip += ", class " + className(o.Classes, r.Class)
		}
		if i == s.Current {
			tip += " (this row)"
		}
		fmt.Fprintf(&b, `<g><title>%s</title><rect class="hit" x="%s" y="%s" width="%s" height="%s" data-lo="%s" data-hi="%s"/></g>`,
			esc(tip), px(x0), px(plotTop), px(x1-x0), px(plotBot-plotTop), esc(exact(r.Lo)), esc(exact(r.Hi)))
	}
	b.WriteString(`</svg>`)

	// The legend names what colour and shading mean: the classes that appear,
	// in class order so a class keeps its colour whatever else is on the chart,
	// and the shaded span the model trained on.
	var items []string
	if multi {
		seen := map[int]bool{}
		maxc := 0
		for _, r := range s.Regimes {
			seen[r.Class] = true
			maxc = max(maxc, r.Class)
		}
		for c := 0; c <= maxc; c++ {
			if seen[c] {
				items = append(items, fmt.Sprintf(`<li><i class="sw k%d"></i>%s</li>`, slot(c), esc(className(o.Classes, c))))
			}
		}
	}
	if useRange {
		items = append(items, `<li><i class="sw band"></i>range the model trained on</li>`)
	}
	if len(items) > 0 {
		b.WriteString(`<ul class="legend">` + strings.Join(items, "") + `</ul>`)
	}

	// The table: every regime.
	b.WriteString(`<details><summary>Table view</summary><table><thead><tr><th>values</th>`)
	if multi {
		b.WriteString(`<th>class</th>`)
	}
	fmt.Fprintf(&b, `<th class="n">%s</th><th></th></tr></thead><tbody>`, esc(orScore(o.Score)))
	for i, r := range s.Regimes {
		vals := "missing"
		if !r.Missing {
			vals = span(r.Lo, r.Hi)
		}
		cls, mark := "", ""
		if i == s.Current {
			cls, mark = ` class="here"`, "this row"
		}
		fmt.Fprintf(&b, `<tr%s><td>%s</td>`, cls, esc(vals))
		if multi {
			fmt.Fprintf(&b, `<td>%s</td>`, esc(className(o.Classes, r.Class)))
		}
		fmt.Fprintf(&b, `<td class="n">%s</td><td>%s</td></tr>`, esc(signed(r.Score)), mark)
	}
	b.WriteString(`</tbody></table></details></figure>`)
	return template.HTML(b.String()), nil
}

func orScore(s string) string {
	if s == "" {
		return "score"
	}
	return s
}

func className(names []string, c int) string {
	if c >= 0 && c < len(names) {
		return names[c]
	}
	return fmt.Sprint(c)
}
