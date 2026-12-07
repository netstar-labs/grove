// Package viz draws grove's explanations and models as self-contained HTML and
// SVG.
//
// Each piece is drawn from the library's own output and never from a
// recomputation, so a picture cannot disagree with the numbers it came from.
// For one row:
//
//   - Waterfall: the row's score as a bias plus one bar per feature, from
//     Model.SHAP (or Explain). The bars chain from the bias to the row's score.
//   - Sweep: the model's exact output along one feature, from Model.Sweep, as a
//     step function with the row's own value marked.
//   - TreePath: the route the row takes through one tree, from Model.TreeNodes
//     and Model.TreePath.
//
// For the model, with or without a row:
//
//   - SplitMap: where the model cuts each feature and what the cuts earned; a
//     row's value is marked if one is given.
//   - Importance: each feature's share of the total split gain, from
//     Model.Importance, as ranked bars.
//   - ShapImportance: how far each feature moved the scores of a set of rows, as
//     the mean absolute Shapley value from Model.SHAP.
//   - Dependence: the average output of the model over a set of rows as each of
//     some features varies, from Model.PartialDependence, as exact steps.
//   - ModelCard and Ranges: what the model file says about itself, and the
//     range of each feature in training.
//
// A chart is an inline SVG followed by the same numbers as a table, which is
// the text alternative for the picture. Page wraps charts in one HTML document
// with no script and no external file: it carries a Content-Security-Policy
// that forbids both, because feature names come from a CSV header and are
// untrusted. Every string drawn is escaped.
//
// The package uses only the standard library and reads only grove's exported
// types.
package viz

import (
	"fmt"
	"html"
	"html/template"
	"io"
	"math"
	"slices"
	"strconv"
	"strings"
)

// Section is one titled block of a page: a heading, an optional line of
// explanation under it, and any chart or table from this package.
type Section struct {
	Heading string
	Note    string
	Body    template.HTML // markup this package produced; never caller text
}

// Doc is a whole page.
type Doc struct {
	Title    string // the page title and its heading
	Subtitle string // one line under the heading, e.g. the verdict
	Sections []Section
	// OpenTables writes every chart's table view already open. A collapsed
	// table is hidden when a page is printed or saved as a PDF; open, the
	// numbers go with the picture.
	OpenTables bool
}

// Page writes d as a complete HTML document.
func Page(w io.Writer, d Doc) error {
	if d.OpenTables {
		// Every table view is a <details> this package wrote. Text from a model
		// or a CSV is escaped, so it can never contain that tag: only ours match.
		secs := make([]Section, len(d.Sections))
		for i, s := range d.Sections {
			s.Body = template.HTML(strings.ReplaceAll(string(s.Body), "<details>", "<details open>"))
			secs[i] = s
		}
		d.Sections = secs
	}
	return pageTmpl.Execute(w, d)
}

var pageTmpl = template.Must(template.New("page").Parse(`<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>{{.Title}}</title>
<style>` + css + `</style>
</head>
<body>
<main class="viz">
<h1>{{.Title}}</h1>
{{with .Subtitle}}<p class="sub">{{.}}</p>{{end}}
{{range .Sections}}<section>
<h2>{{.Heading}}</h2>
{{with .Note}}<p class="sub">{{.}}</p>{{end}}
{{.Body}}
</section>
{{end}}</main>
</body>
</html>
`))

// css holds the colour roles once. Every mark and text refers to a role, so
// the dark scheme swaps them in one place. The two polarities are the
// palette's blue and red, and the class colours are its categorical slots in
// order; both sets were checked with the dataviz validator (blue/red: CVD ΔE
// 23.1 light, 20.7 dark; the eight slots pass every gate in both modes, with a
// contrast relief obligation on four light slots that the table view meets).
const css = `
.viz{--surface:#ffffff;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;
--pos:#ec4647;--neg:#257de0;--base:#8c8c8c;
--c0:#8c8c8c;--c1:#257de0;--c2:#f47230;--c3:#00b894;--c4:#f2a600;--c5:#ee7fac;--c6:#008a17;--c7:#6a4ce2;--c8:#ec4647;
color-scheme:light;background:var(--surface);color:var(--ink);
font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;max-width:820px;margin:0 auto;padding:24px 16px}
@media (prefers-color-scheme:dark){
.viz{--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;
--pos:#eb6263;--neg:#338ced;--base:#9c9c9c;
--c0:#9c9c9c;--c1:#338ced;--c2:#e76624;--c3:#00a888;--c4:#d28e05;--c5:#e24d8b;--c6:#0aac23;--c7:#9887ef;--c8:#eb6263;
color-scheme:dark}}
body{margin:0;background:#f9f9f9}
@media (prefers-color-scheme:dark){body{background:#0b0b0b}}
h1{font-size:20px;margin:0 0 4px}
h2{font-size:16px;margin:28px 0 2px}
.sub{color:var(--ink2);margin:0 0 8px}
figure{margin:8px 0 0}
svg{width:100%;height:auto;display:block;font:12px system-ui,-apple-system,"Segoe UI",sans-serif}
svg text{fill:var(--ink)}
svg .t2{fill:var(--ink2)}
.grid{stroke:var(--grid);stroke-width:1}
.axis{stroke:var(--axis);stroke-width:1}
.conn{stroke:var(--axis);stroke-width:1}
.bar.pos{fill:var(--pos)}
.bar.neg{fill:var(--neg)}
.bar.base{fill:var(--base)}
.bar.one{fill:var(--c1)}
.seg{stroke-width:2;stroke-linecap:round}
.step{stroke:var(--ink2);stroke-width:1}
.cut{stroke:var(--ink2);stroke-width:1}
.here{stroke:var(--ink);stroke-width:1}
.hit{fill:transparent}
.stem{fill:var(--c1)}
.node{fill:var(--surface);stroke:var(--axis);stroke-width:1}
.node.path{stroke:var(--ink2);stroke-width:2}
.node.off{stroke:var(--grid)}
.k0{stroke:var(--c0);fill:var(--c0)}.k1{stroke:var(--c1);fill:var(--c1)}.k2{stroke:var(--c2);fill:var(--c2)}
.k3{stroke:var(--c3);fill:var(--c3)}.k4{stroke:var(--c4);fill:var(--c4)}.k5{stroke:var(--c5);fill:var(--c5)}
.k6{stroke:var(--c6);fill:var(--c6)}.k7{stroke:var(--c7);fill:var(--c7)}.k8{stroke:var(--c8);fill:var(--c8)}
.seg{fill:none}
.dot{stroke:var(--surface);stroke-width:2}
.band{fill-opacity:.10;stroke:none}
.legend{list-style:none;display:flex;flex-wrap:wrap;gap:4px 16px;padding:0;margin:4px 0 0;color:var(--ink2);font-size:12px}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.sw.band{background:var(--c1);opacity:.3}
.rug{stroke:var(--ink2);stroke-width:1.5}
.sw.rug{background:var(--ink2);width:2px;height:10px;border-radius:0;margin-right:8px}
.sw.pos{background:var(--pos)}.sw.neg{background:var(--neg)}.sw.base{background:var(--base)}
.sw.k0{background:var(--c0)}.sw.k1{background:var(--c1)}.sw.k2{background:var(--c2)}.sw.k3{background:var(--c3)}
.sw.k4{background:var(--c4)}.sw.k5{background:var(--c5)}.sw.k6{background:var(--c6)}.sw.k7{background:var(--c7)}.sw.k8{background:var(--c8)}
.card th{font-weight:400;color:var(--ink2);white-space:nowrap;vertical-align:top;padding-right:24px}
.card td{overflow-wrap:anywhere}
details{margin-top:8px;color:var(--ink2);font-size:12px}
summary{cursor:pointer}
table{border-collapse:collapse;margin-top:6px;color:var(--ink);font-size:12px}
th,td{text-align:left;padding:2px 14px 2px 0;border-bottom:1px solid var(--grid)}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
tr.here td{font-weight:600}
@media (forced-colors:active){.bar{stroke:CanvasText}}
`

// esc escapes text for markup and attributes.
func esc(s string) string { return html.EscapeString(s) }

// num formats a value for a label: four significant digits.
func num(v float64) string {
	if v != v {
		return "missing"
	}
	return strconv.FormatFloat(v, 'g', 4, 64)
}

// exact formats a value for a table and for the data-* attributes tests read:
// the shortest text that parses back to the same float.
func exact(v float64) string {
	switch {
	case v != v:
		return "missing"
	case math.IsInf(v, 1):
		return "+Inf"
	case math.IsInf(v, -1):
		return "-Inf"
	}
	return strconv.FormatFloat(v, 'g', -1, 64)
}

// signed formats a contribution the way the CLI's why does.
func signed(v float64) string { return strconv.FormatFloat(v, 'f', 4, 64) }

// signedPlus is signed with an explicit sign, and NaN as "NaN".
func signedPlus(v float64) string {
	if v != v {
		return "NaN"
	}
	return fmt.Sprintf("%+.4f", v)
}

// px formats a coordinate: hundredths of a pixel, far finer than the eye and
// coarse enough to keep the markup small.
func px(v float64) string { return strconv.FormatFloat(v, 'f', 2, 64) }

// trunc shortens s to at most n runes, ending in an ellipsis.
func trunc(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n-1]) + "…"
}

// span prints the interval a regime covers: (lo, hi], with infinite ends open.
func span(lo, hi float64) string {
	l, h := "-inf", num(hi)+"]"
	if !math.IsInf(lo, -1) {
		l = num(lo)
	}
	if math.IsInf(hi, 1) {
		h = "+inf)"
	}
	return "(" + l + ", " + h
}

// linear maps the domain [d0, d1] onto the range [r0, r1].
type linear struct{ d0, d1, r0, r1 float64 }

func (s linear) at(v float64) float64 {
	return s.r0 + (v-s.d0)/(s.d1-s.d0)*(s.r1-s.r0)
}

// axisOK refuses an axis whose ends or width are not finite: the width is the
// divisor in linear.at, and an infinite one turns every coordinate into NaN.
func axisOK(chart string, lo, hi float64) error {
	if w := hi - lo; math.IsInf(w, 0) || math.IsNaN(w) {
		return fmt.Errorf("viz: %s axis range overflows float64", chart)
	}
	return nil
}

// slotOf is the colour slot of class c: 1 for a single output, class+1 for a
// multiclass one, and 0 past eight classes (the palette stops; the table names
// them).
func slotOf(multi bool, c int) int {
	switch {
	case !multi:
		return 1
	case c < 0 || c > 7:
		return 0
	}
	return c + 1
}

// clamp is at, except an infinite end runs to the edge of the range.
func (s linear) clamp(v float64) float64 {
	switch {
	case math.IsInf(v, -1):
		return s.r0
	case math.IsInf(v, 1):
		return s.r1
	}
	return s.at(v)
}

// ticks returns round tick values covering part of [lo, hi], about n of them.
// Each is k×step for an integer k, so the labels carry no float noise. At most
// 2n+2 are returned.
func ticks(lo, hi float64, n int) []float64 {
	span := hi - lo
	if !(span > 0) || n < 1 {
		return nil
	}
	raw := span / float64(n)
	mag := math.Pow(10, math.Floor(math.Log10(raw)))
	step := mag
	switch r := raw / mag; {
	case r > 5:
		step = 10 * mag
	case r > 2:
		step = 5 * mag
	case r > 1:
		step = 2 * mag
	}
	// Past 2^52 steps from zero k++ no longer advances k, and no tick is a
	// round number of steps anyway: draw none.
	if math.Max(math.Abs(lo), math.Abs(hi))/step >= 1<<52 {
		return nil
	}
	var out []float64
	for k := math.Ceil(lo / step); k*step <= hi && len(out) < 2*n+2; k++ {
		v := k * step
		if v == 0 {
			v = 0 // not -0
		}
		out = append(out, v)
	}
	return out
}

// tickLabel prints a tick at the precision its step needs.
func tickLabel(v float64) string { return strconv.FormatFloat(v, 'g', 6, 64) }

// cellText is a table cell for a feature value.
func cellText(v float64) string {
	if v != v {
		return "missing"
	}
	return strconv.FormatFloat(v, 'g', 6, 64)
}

// plural picks the noun form.
func plural(n int, one, many string) string {
	if n == 1 {
		return strconv.Itoa(n) + " " + one
	}
	return strconv.Itoa(n) + " " + many
}

// rank splits the indices of v into those where v > 0, largest first (ties by
// index), and the rest in index order.
func rank(v []float64) (used, unused []int) {
	for i, x := range v {
		if x > 0 {
			used = append(used, i)
		} else {
			unused = append(unused, i)
		}
	}
	slices.SortStableFunc(used, func(a, b int) int {
		switch {
		case v[a] > v[b]:
			return -1
		case v[a] < v[b]:
			return 1
		}
		return a - b
	})
	return used, unused
}
