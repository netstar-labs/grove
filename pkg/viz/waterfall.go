package viz

import (
	"errors"
	"fmt"
	"html/template"
	"math"
	"strings"

	"github.com/netstar-labs/grove"
)

// WaterfallOptions shape a waterfall.
type WaterfallOptions struct {
	// Top is how many contributions are drawn as their own bar, largest first;
	// the rest fold into one bar so the chain still ends at the row's score.
	// 0 means 10. The table below the chart lists every contribution.
	Top int
	// Scale names the units of the score, for the axis: "log-odds of bad",
	// "raw score of spam", "value".
	Scale string
	// Label names the row, for the chart's accessible name.
	Label string
}

const (
	kindBias = iota
	kindDelta
	kindTotal
)

type wfRow struct {
	kind       int
	label      string
	title      string // the hover text
	start, end float64
	value      string // right-hand column text
}

// Waterfall draws e as a waterfall: a bias bar, one floating bar per feature
// that moved the score, and a bar for the row's score. Each feature's bar
// starts where the one above it ended. It returns the chart (an SVG, a legend
// and a table of every contribution) as markup for a Section.
//
// It refuses an Explanation whose bias and contributions do not add up to its
// Raw score: a chart whose bars do not chain to its total would be a wrong
// picture, and the library promises the identity.
func Waterfall(e *grove.Explanation, o WaterfallOptions) (template.HTML, error) {
	if e == nil {
		return "", errors.New("viz: nil explanation")
	}
	sum := e.Bias
	for _, c := range e.Contribs {
		if math.IsNaN(c.Delta) || math.IsInf(c.Delta, 0) {
			return "", fmt.Errorf("viz: contribution of %q is not finite", c.Name)
		}
		sum += c.Delta
	}
	if math.IsNaN(e.Raw) || math.IsInf(e.Raw, 0) || math.IsNaN(e.Bias) || math.IsInf(e.Bias, 0) {
		return "", errors.New("viz: explanation bias or score is not finite")
	}
	if math.Abs(sum-e.Raw) > 1e-6*math.Max(1, math.Max(math.Abs(e.Raw), math.Abs(e.Bias))) {
		return "", fmt.Errorf("viz: bias %g plus contributions is %g, not the score %g", e.Bias, sum, e.Raw)
	}

	top := o.Top
	if top <= 0 {
		top = 10
	}
	rows := []wfRow{{kind: kindBias, label: "bias", title: "bias: the score of a typical input (the training rows, weighted by node cover), " + signed(e.Bias), start: 0, end: e.Bias, value: signed(e.Bias)}}
	cum := e.Bias
	for i, c := range e.Contribs {
		if i == top {
			break
		}
		lab := c.Name + " = " + num(c.Value)
		rows = append(rows, wfRow{kind: kindDelta, label: lab,
			title: fmt.Sprintf("%s: %s, running total %s", lab, signedPlus(c.Delta), signed(cum+c.Delta)),
			start: cum, end: cum + c.Delta, value: signedPlus(c.Delta)})
		cum += c.Delta
	}
	if rest := len(e.Contribs) - top; rest > 0 {
		var d float64
		for _, c := range e.Contribs[top:] {
			d += c.Delta
		}
		lab := plural(rest, "other feature", "other features")
		rows = append(rows, wfRow{kind: kindDelta, label: lab,
			title: fmt.Sprintf("%s together: %s, running total %s", lab, signedPlus(d), signed(cum+d)),
			start: cum, end: cum + d, value: signedPlus(d)})
		cum += d
	}
	rows = append(rows, wfRow{kind: kindTotal, label: "this row's score", title: "this row's score, " + signed(e.Raw), start: 0, end: e.Raw, value: signed(e.Raw)})

	// Geometry. The label column is on the left, the values on the right, the
	// plot between them.
	const (
		W, left, right = 760.0, 250.0, 660.0
		top0, rowH     = 8.0, 28.0
		barH           = 16.0
	)
	lo, hi := 0.0, 0.0
	for _, r := range rows {
		lo = math.Min(lo, math.Min(r.start, r.end))
		hi = math.Max(hi, math.Max(r.start, r.end))
	}
	if hi == lo {
		lo, hi = -1, 1
	}
	pad := 0.06 * (hi - lo)
	lo, hi = lo-pad, hi+pad
	if err := axisOK("waterfall", lo, hi); err != nil {
		return "", err
	}
	sc := linear{lo, hi, left, right}
	plotTop, plotBot := top0, top0+rowH*float64(len(rows))
	H := plotBot + 44

	var b strings.Builder
	fmt.Fprintf(&b, `<figure><svg viewBox="0 0 %g %g" role="img" aria-label="%s">`, W, H,
		esc("Waterfall of "+orRow(o.Label)+": bias plus each feature's contribution to the score"))
	tk := ticks(lo, hi, 6)
	for _, t := range tk {
		x := sc.at(t)
		fmt.Fprintf(&b, `<line class="grid" x1="%s" x2="%s" y1="%s" y2="%s"/>`, px(x), px(x), px(plotTop), px(plotBot))
		fmt.Fprintf(&b, `<text class="t2" x="%s" y="%s" text-anchor="middle">%s</text>`, px(x), px(plotBot+16), esc(tickLabel(t)))
	}
	fmt.Fprintf(&b, `<line class="axis" x1="%s" x2="%s" y1="%s" y2="%s"/>`, px(sc.at(0)), px(sc.at(0)), px(plotTop), px(plotBot))
	if o.Scale != "" {
		fmt.Fprintf(&b, `<text class="t2" x="%s" y="%s" text-anchor="middle">%s</text>`, px((left+right)/2), px(plotBot+36), esc(o.Scale))
	}
	for i, r := range rows {
		y := plotTop + rowH*float64(i)
		cy := y + rowH/2
		x0, x1 := sc.at(r.start), sc.at(r.end)
		bx, bw := math.Min(x0, x1), math.Abs(x1-x0)
		if bw < 1.5 {
			bx, bw = x1-0.75, 1.5
		}
		cls := "bar base"
		switch {
		case r.kind == kindDelta && r.end >= r.start:
			cls = "bar pos"
		case r.kind == kindDelta:
			cls = "bar neg"
		}
		// A connector from this bar down to the next, at the running total.
		if i+1 < len(rows) && r.kind != kindTotal && rows[i+1].kind == kindDelta {
			fmt.Fprintf(&b, `<line class="conn" x1="%s" x2="%s" y1="%s" y2="%s"/>`, px(x1), px(x1), px(cy+barH/2), px(cy+rowH-barH/2))
		}
		fmt.Fprintf(&b, `<g><title>%s</title>`, esc(r.title))
		fmt.Fprintf(&b, `<rect class="hit" x="0" y="%s" width="%g" height="%g"/>`, px(y), W, rowH)
		fmt.Fprintf(&b, `<text x="%s" y="%s" text-anchor="end" dominant-baseline="central">%s</text>`, px(left-10), px(cy), esc(trunc(r.label, 34)))
		fmt.Fprintf(&b, `<rect class="%s" x="%s" y="%s" width="%s" height="%g" rx="3" data-start="%s" data-end="%s"/>`,
			cls, px(bx), px(cy-barH/2), px(bw), barH, esc(exact(r.start)), esc(exact(r.end)))
		fmt.Fprintf(&b, `<text x="%s" y="%s" dominant-baseline="central">%s</text></g>`, px(right+12), px(cy), esc(r.value))
	}
	b.WriteString(`</svg>`)
	b.WriteString(`<ul class="legend"><li><i class="sw pos"></i>raises the score</li><li><i class="sw neg"></i>lowers the score</li><li><i class="sw base"></i>bias and the row's score</li></ul>`)

	// The table: every contribution, not just the ones drawn.
	b.WriteString(`<details><summary>Table view</summary><table><thead><tr><th>feature</th><th class="n">value</th><th class="n">effect</th><th class="n">running total</th></tr></thead><tbody>`)
	fmt.Fprintf(&b, `<tr><td>bias</td><td class="n"></td><td class="n"></td><td class="n">%s</td></tr>`, esc(signed(e.Bias)))
	cum = e.Bias
	for _, c := range e.Contribs {
		cum += c.Delta
		fmt.Fprintf(&b, `<tr><td>%s</td><td class="n">%s</td><td class="n">%s</td><td class="n">%s</td></tr>`,
			esc(c.Name), esc(cellText(c.Value)), esc(signedPlus(c.Delta)), esc(signed(cum)))
	}
	fmt.Fprintf(&b, `<tr class="here"><td>this row's score</td><td class="n"></td><td class="n"></td><td class="n">%s</td></tr>`, esc(signed(e.Raw)))
	b.WriteString(`</tbody></table></details></figure>`)
	return template.HTML(b.String()), nil
}

func orRow(s string) string {
	if s == "" {
		return "the row"
	}
	return s
}
