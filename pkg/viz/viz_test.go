package viz

import (
	"bytes"
	"encoding/xml"
	"fmt"
	"html/template"
	"io"
	"math"
	"math/rand"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// wellFormed fails unless every <svg> in s parses as XML: matched tags and
// escaped text. Inline SVG that is not well-formed XML is broken markup.
func wellFormed(t *testing.T, s string) {
	t.Helper()
	i := strings.Index(s, "<svg")
	j := strings.LastIndex(s, "</svg>")
	if i < 0 || j < 0 {
		t.Fatalf("no svg in output:\n%s", s)
	}
	dec := xml.NewDecoder(strings.NewReader(s[i : j+len("</svg>")]))
	for {
		_, err := dec.Token()
		if err == io.EOF {
			return
		}
		if err != nil {
			t.Fatalf("svg is not well-formed: %v", err)
		}
	}
}

var attrRe = regexp.MustCompile(`([a-z0-9-]+)="([^"]*)"`)

// tags returns the attributes of every <name ...> element of s whose class
// attribute contains class.
func tags(s, name, class string) []map[string]string {
	var out []map[string]string
	for _, m := range regexp.MustCompile(`<`+name+`\b[^>]*>`).FindAllString(s, -1) {
		a := map[string]string{}
		for _, kv := range attrRe.FindAllStringSubmatch(m, -1) {
			a[kv[1]] = kv[2]
		}
		if class == "" || containsWord(a["class"], class) {
			out = append(out, a)
		}
	}
	return out
}

func containsWord(s, w string) bool {
	for _, f := range strings.Fields(s) {
		if f == w {
			return true
		}
	}
	return false
}

func f(t *testing.T, s string) float64 {
	t.Helper()
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		t.Fatalf("parse %q: %v", s, err)
	}
	return v
}

func TestWaterfallBarsChainAndScaleLinearly(t *testing.T) {
	e := &grove.Explanation{
		Raw: 1.25, Bias: 0.5,
		Contribs: []grove.Contribution{
			{Feature: 0, Name: "age", Value: 10, Delta: 1.0},
			{Feature: 1, Name: "ips", Value: 40, Delta: -0.25},
		},
	}
	out, err := Waterfall(e, WaterfallOptions{Scale: "log-odds of bad", Label: "row 3"})
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	wellFormed(t, s)
	bars := tags(s, "rect", "bar")
	if len(bars) != 4 { // bias, age, ips, total
		t.Fatalf("%d bars, want 4:\n%s", len(bars), s)
	}
	// The bars chain: each delta starts where the previous ended, bias to total.
	want := [][2]float64{{0, 0.5}, {0.5, 1.5}, {1.5, 1.25}, {0, 1.25}}
	for i, b := range bars {
		if f(t, b["data-start"]) != want[i][0] || f(t, b["data-end"]) != want[i][1] {
			t.Errorf("bar %d runs %s to %s, want %v", i, b["data-start"], b["data-end"], want[i])
		}
	}
	// x is linear in the value: fit the scale on bar 1, check the rest.
	x := func(i int, v float64) float64 { // pixel of value v on bar i, from its own edges
		b := bars[i]
		s0, e0 := f(t, b["data-start"]), f(t, b["data-end"])
		bx, bw := f(t, b["x"]), f(t, b["width"])
		lo, hi := math.Min(s0, e0), math.Max(s0, e0)
		return bx + (v-lo)/(hi-lo)*bw
	}
	k := (f(t, bars[1]["x"]) + f(t, bars[1]["width"]) - f(t, bars[1]["x"])) / (1.5 - 0.5) // px per unit
	for i, b := range bars {
		s0, e0 := f(t, b["data-start"]), f(t, b["data-end"])
		if got := f(t, b["width"]); math.Abs(got-math.Abs(e0-s0)*k) > 0.03 {
			t.Errorf("bar %d width %g px for %g units, want %g (k=%g)", i, got, math.Abs(e0-s0), math.Abs(e0-s0)*k, k)
		}
	}
	// Bar 1 ends at 1.5 and bar 2 starts there: same pixel.
	if a, b := x(1, 1.5), x(2, 1.5); math.Abs(a-b) > 0.03 {
		t.Errorf("age ends at x=%g but ips starts at x=%g", a, b)
	}
	// Direction is encoded in the class: age raises, ips lowers.
	if !containsWord(bars[1]["class"], "pos") || !containsWord(bars[2]["class"], "neg") {
		t.Errorf("classes %q, %q: want pos then neg", bars[1]["class"], bars[2]["class"])
	}
	for _, want := range []string{"age = 10", "ips = 40", "+1.0000", "-0.2500", "1.2500", "log-odds of bad", "Table view"} {
		if !strings.Contains(s, want) {
			t.Errorf("output lacks %q", want)
		}
	}
}

func TestWaterfallFoldsTheRest(t *testing.T) {
	e := &grove.Explanation{Raw: 0.6, Bias: 0}
	for i := 0; i < 5; i++ {
		e.Contribs = append(e.Contribs, grove.Contribution{Name: fmt.Sprintf("f%d", i), Delta: 0.3 - 0.1*float64(i)})
	}
	// 0.3+0.2+0.1+0+(-0.1) = 0.5, so set Raw to match.
	e.Raw = 0.5
	out, err := Waterfall(e, WaterfallOptions{Top: 2})
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	wellFormed(t, s)
	bars := tags(s, "rect", "bar")
	if len(bars) != 5 { // bias, 2 features, the fold, total
		t.Fatalf("%d bars, want 5", len(bars))
	}
	if !strings.Contains(s, "3 other features") {
		t.Error("the fold is not labelled with its count")
	}
	// The fold chains from 0.5 to the total of 0.5.
	last := bars[3]
	if f(t, last["data-start"]) != 0.5 || math.Abs(f(t, last["data-end"])-0.5) > 1e-12 {
		t.Errorf("fold bar runs %s to %s", last["data-start"], last["data-end"])
	}
	// The table is not folded: every feature is listed.
	for i := 0; i < 5; i++ {
		if !strings.Contains(s, fmt.Sprintf("<td>f%d</td>", i)) {
			t.Errorf("table lacks f%d", i)
		}
	}
	// One left over reads in the singular.
	out, err = Waterfall(e, WaterfallOptions{Top: 4})
	if err != nil || !strings.Contains(string(out), "1 other feature<") {
		t.Errorf("singular fold: %v", err)
	}
}

func TestWaterfallRefusesWrongSum(t *testing.T) {
	bad := []*grove.Explanation{
		nil,
		{Raw: 2, Bias: 0.5, Contribs: []grove.Contribution{{Name: "a", Delta: 1}}}, // sums to 1.5
		{Raw: math.NaN(), Bias: 0}, // not finite
		{Raw: 1, Bias: 0, Contribs: []grove.Contribution{{Name: "a", Delta: math.Inf(1)}}}, // not finite
		{Raw: 1, Bias: math.Inf(-1)}, // not finite
	}
	for i, e := range bad {
		if _, err := Waterfall(e, WaterfallOptions{}); err == nil {
			t.Errorf("case %d: no error", i)
		}
	}
}

func TestWaterfallNoContributions(t *testing.T) {
	out, err := Waterfall(&grove.Explanation{Raw: 0, Bias: 0}, WaterfallOptions{})
	if err != nil {
		t.Fatal(err)
	}
	wellFormed(t, string(out)) // all-zero domain must not divide by zero
	if strings.Contains(string(out), "NaN") || strings.Contains(string(out), "Inf") {
		t.Error("degenerate waterfall produced a non-number coordinate")
	}
}

// hostile is a feature name an attacker could put in a CSV header.
const hostile = `<script>alert(1)</script>"&'</title><img src=x onerror=alert(1)>`

func TestEverythingDrawnIsEscaped(t *testing.T) {
	e := &grove.Explanation{Raw: 1, Bias: 0, Contribs: []grove.Contribution{{Name: hostile, Value: 3, Delta: 1}}}
	w, err := Waterfall(e, WaterfallOptions{Scale: hostile, Label: hostile})
	if err != nil {
		t.Fatal(err)
	}
	sw := &grove.SweepResult{Name: hostile, Value: 3, Current: 0, Regimes: []grove.Regime{
		{Lo: math.Inf(-1), Hi: 5, Score: 0.2, Class: 0}, {Lo: 5, Hi: math.Inf(1), Score: 0.9, Class: 1}, {Missing: true, Score: 0.5, Class: 0}}}
	sv, err := Sweep(sw, SweepOptions{Score: hostile, Label: hostile, Classes: []string{hostile, "ok"}, Unit: true})
	if err != nil {
		t.Fatal(err)
	}
	var page bytes.Buffer
	if err := Page(&page, Doc{Title: hostile, Subtitle: hostile, Sections: []Section{{Heading: hostile, Note: hostile, Body: w + sv}}}); err != nil {
		t.Fatal(err)
	}
	s := page.String()
	for _, bad := range []string{"<script", "<img", "onerror=alert(1)>"} {
		if strings.Contains(s, bad) {
			t.Errorf("page contains unescaped %q", bad)
		}
	}
	// The one <script substring that may appear is none: the page has no script.
	if strings.Contains(strings.ToLower(s), "<script") {
		t.Error("page has a script element")
	}
	wellFormed(t, string(w))
	wellFormed(t, string(sv))
	if !strings.Contains(s, "Content-Security-Policy") || !strings.Contains(s, "default-src 'none'") {
		t.Error("page lacks its Content-Security-Policy")
	}
}

func regimes(lo float64, rs ...float64) []grove.Regime {
	// rs are alternating hi, score pairs: (lo, hi1] score1, (hi1, hi2] score2, ...
	var out []grove.Regime
	for i := 0; i+1 < len(rs); i += 2 {
		out = append(out, grove.Regime{Lo: lo, Hi: rs[i], Score: rs[i+1]})
		lo = rs[i]
	}
	return out
}

func TestSweepStepsAndMarker(t *testing.T) {
	s := &grove.SweepResult{Name: "age", Value: 60, Current: 1,
		Regimes: regimes(math.Inf(-1), 50, 0.9, 100, 0.4, math.Inf(1), 0.1)}
	cut := 0.5
	out, err := Sweep(s, SweepOptions{Score: "P(bad)", Unit: true, Cut: &cut, Range: &grove.Range{Lo: 0, Hi: 200, Seen: 10}, Label: "row 1"})
	if err != nil {
		t.Fatal(err)
	}
	h := string(out)
	wellFormed(t, h)
	segs := tags(h, "line", "seg")
	if len(segs) != 3 {
		t.Fatalf("%d segments, want 3", len(segs))
	}
	// y is linear in score and within the plot: higher score is higher up.
	y := func(i int) float64 { return f(t, segs[i]["y1"]) }
	if !(y(0) < y(1) && y(1) < y(2)) {
		t.Errorf("segment heights %g %g %g do not fall with the scores 0.9 0.4 0.1", y(0), y(1), y(2))
	}
	// Linear in the score: (0.9-0.4)/(0.4-0.1) = 5/3 as a ratio of pixel gaps.
	if r := (y(1) - y(0)) / (y(2) - y(1)); math.Abs(r-0.5/0.3) > 0.01 {
		t.Errorf("vertical scale not linear: ratio %g, want %g", r, 0.5/0.3)
	}
	// The open ends reach the plot's edges, the rest is contiguous.
	if f(t, segs[0]["x1"]) != 64 || f(t, segs[2]["x2"]) != 676 {
		t.Errorf("open ends run %s..%s, want 64..676", segs[0]["x1"], segs[2]["x2"])
	}
	if segs[0]["x2"] != segs[1]["x1"] || segs[1]["x2"] != segs[2]["x1"] {
		t.Errorf("regimes are not contiguous: %v", segs)
	}
	// The row's marker sits in regime 1 (50, 100]: between its edges, on its height.
	here := tags(h, "line", "here")
	dot := tags(h, "circle", "dot")
	if len(here) != 1 || len(dot) != 1 {
		t.Fatalf("%d markers, %d dots", len(here), len(dot))
	}
	hx := f(t, here[0]["x1"])
	if hx < f(t, segs[1]["x1"]) || hx > f(t, segs[1]["x2"]) {
		t.Errorf("marker at x=%g is outside its regime %s..%s", hx, segs[1]["x1"], segs[1]["x2"])
	}
	if f(t, dot[0]["cy"]) != y(1) {
		t.Errorf("dot at y=%s, its regime is at y=%g", dot[0]["cy"], y(1))
	}
	for _, want := range []string{"this row: 60", "cut 0.5", "range the model trained on", "(50, 100]", "(100, +inf)", "-inf", "this row"} {
		if !strings.Contains(h, want) {
			t.Errorf("output lacks %q", want)
		}
	}
}

func TestSweepMissingAndMulticlass(t *testing.T) {
	rs := append(regimes(math.Inf(-1), 5, 0.7, math.Inf(1), 0.2), grove.Regime{Missing: true, Score: 0.6, Class: 2})
	rs[0].Class, rs[1].Class = 0, 1
	s := &grove.SweepResult{Name: "ips", Value: math.NaN(), Current: 2, Regimes: rs}
	out, err := Sweep(s, SweepOptions{Score: "P(class)", Unit: true, Classes: []string{"a", "b", "c"}})
	if err != nil {
		t.Fatal(err)
	}
	h := string(out)
	wellFormed(t, h)
	if n := len(tags(h, "line", "here")); n != 0 {
		t.Errorf("a missing value drew a value marker")
	}
	dots := tags(h, "circle", "dot")
	if len(dots) != 1 || f(t, dots[0]["cx"]) < 700 {
		t.Errorf("the missing regime's dot is not apart on the right: %v", dots)
	}
	// Colour follows the class, not its position on the chart.
	segs := tags(h, "line", "seg")
	if !containsWord(segs[0]["class"], "k1") || !containsWord(segs[1]["class"], "k2") || !containsWord(dots[0]["class"], "k3") {
		t.Errorf("class colours %q %q %q, want k1 k2 k3", segs[0]["class"], segs[1]["class"], dots[0]["class"])
	}
	if n := strings.Count(h, `<i class="sw k`); n != 3 {
		t.Errorf("%d legend entries, want 3", n)
	}
	// A class past the palette is drawn neutral, never a generated hue.
	rs[0].Class = 11
	out, err = Sweep(s, SweepOptions{Classes: make([]string, 12)})
	if err != nil || !strings.Contains(string(out), `seg k0`) {
		t.Errorf("class 11 should fall back to the neutral slot: %v", err)
	}
}

func TestSweepDegenerate(t *testing.T) {
	cases := map[string]*grove.SweepResult{
		"one regime, no thresholds": {Name: "x", Value: 3, Current: 0, Regimes: []grove.Regime{{Lo: math.Inf(-1), Hi: math.Inf(1), Score: 0.3}}},
		"one regime, value is 0":    {Name: "x", Value: 0, Current: 0, Regimes: []grove.Regime{{Lo: math.Inf(-1), Hi: math.Inf(1), Score: 0.3}}},
		"regression, flat":          {Name: "x", Value: 1, Current: 0, Regimes: []grove.Regime{{Lo: math.Inf(-1), Hi: math.Inf(1), Score: 7}}},
		"current out of range":      {Name: "x", Value: 1, Current: 9, Regimes: []grove.Regime{{Lo: math.Inf(-1), Hi: math.Inf(1), Score: 7}}},
	}
	for name, s := range cases {
		out, err := Sweep(s, SweepOptions{Score: "value"})
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		wellFormed(t, string(out))
		// data-lo/data-hi legitimately hold -Inf and +Inf; no coordinate may.
		coords := regexp.MustCompile(` data-[a-z]+="[^"]*"`).ReplaceAllString(string(out), "")
		if strings.Contains(coords, "NaN") || strings.Contains(coords, "Inf") {
			t.Errorf("%s: a non-finite coordinate", name)
		}
	}
	for name, s := range map[string]*grove.SweepResult{
		"nil":          nil,
		"no regimes":   {},
		"empty span":   {Regimes: []grove.Regime{{Lo: 3, Hi: 3, Score: 1}}},
		"nan score":    {Regimes: []grove.Regime{{Lo: 0, Hi: 1, Score: math.NaN()}}},
		"only missing": {Regimes: []grove.Regime{{Missing: true, Score: 1}}},
	} {
		if _, err := Sweep(s, SweepOptions{}); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestTicks(t *testing.T) {
	cases := []struct {
		lo, hi float64
		n      int
		want   []float64
	}{
		{0, 1, 4, []float64{0, 0.5, 1}},
		{0, 1, 5, []float64{0, 0.2, 0.4, 0.6, 0.8, 1}},
		{-0.3, 1.7, 6, []float64{0, 0.5, 1, 1.5}},
		{0, 100, 5, []float64{0, 20, 40, 60, 80, 100}},
	}
	for _, c := range cases {
		got := ticks(c.lo, c.hi, c.n)
		if len(got) != len(c.want) {
			t.Errorf("ticks(%g,%g,%d) = %v, want %v", c.lo, c.hi, c.n, got, c.want)
			continue
		}
		for i := range got {
			if math.Abs(got[i]-c.want[i]) > 1e-12 {
				t.Errorf("ticks(%g,%g,%d) = %v, want %v", c.lo, c.hi, c.n, got, c.want)
				break
			}
		}
	}
	if ticks(1, 1, 4) != nil || ticks(2, 1, 4) != nil {
		t.Error("a empty domain has no ticks")
	}
}

// TestRealModel draws a trained model's own SHAP and Sweep output: the
// identity check in Waterfall must hold on real attributions, for every row.
func TestRealModel(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	X := make([][]float64, 600)
	y := make([]float64, 600)
	for i := range X {
		X[i] = []float64{rng.Float64() * 100, rng.Float64() * 50, rng.Float64()}
		if X[i][0] < 30 && X[i][1] > 20 {
			y[i] = 1
		}
	}
	m, err := grove.Fit(X, y, grove.Params{Objective: grove.Binary, Rounds: 40, MaxDepth: 3, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < len(X); i += 7 {
		e, err := m.SHAP(X[i], 0)
		if err != nil {
			t.Fatal(err)
		}
		out, err := Waterfall(e, WaterfallOptions{Top: 3})
		if err != nil {
			t.Fatalf("row %d: %v", i, err)
		}
		wellFormed(t, string(out))
		for f := 0; f < 3; f++ {
			s, err := m.Sweep(X[i], f, 0)
			if err != nil {
				t.Fatal(err)
			}
			cut := 0.5
			out, err := Sweep(s, SweepOptions{Unit: true, Cut: &cut, Range: &m.Ranges[f]})
			if err != nil {
				t.Fatalf("row %d feature %d: %v", i, f, err)
			}
			wellFormed(t, string(out))
			// The marker's regime holds the row's value.
			if !s.Regimes[s.Current].Contains(s.Value) {
				t.Fatalf("library says regime %d holds %g", s.Current, s.Value)
			}
		}
	}
}

// TestTicksHugeMagnitude: near 2^53 steps k++ stops advancing, so the loop
// must not depend on it ending by itself. The result is small and finite.
func TestTicksHugeMagnitude(t *testing.T) {
	for _, c := range [][2]float64{{1e17, 1e17 + 32}, {1e16, 1e16 + 4}, {-1e17 - 32, -1e17}} {
		got := ticks(c[0], c[1], 5)
		if len(got) > 12 {
			t.Errorf("ticks(%g,%g,5) returned %d values", c[0], c[1], len(got))
		}
		for _, v := range got {
			if v < c[0] || v > c[1] {
				t.Errorf("ticks(%g,%g,5) has %g outside the domain", c[0], c[1], v)
			}
		}
	}
	// Ordinary domains keep every tick: the cap is above what n asks for.
	if got := ticks(0, 1, 5); len(got) != 6 {
		t.Errorf("ticks(0,1,5) = %v", got)
	}
}

// TestChartsOverHugeDomain trains on a feature whose only values are 1e17 and
// the next float up, and draws the split map and the sweep.
func TestChartsOverHugeDomain(t *testing.T) {
	lo, hi := 1e17, math.Nextafter(1e17, math.Inf(1))
	var X [][]float64
	var y []float64
	for i := 0; i < 60; i++ {
		v := lo
		if i%2 == 1 {
			v = hi
		}
		X = append(X, []float64{v})
		y = append(y, float64(i%2))
	}
	m, err := grove.Fit(X, y, grove.Params{Objective: grove.Binary, Rounds: 5, MaxDepth: 2, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	out, err := SplitMap(m, X[1], SplitMapOptions{})
	if err != nil {
		t.Fatalf("SplitMap: %v", err)
	}
	wellFormed(t, string(out))
	s, err := m.Sweep(X[1], 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	out, err = Sweep(s, SweepOptions{Unit: true})
	if err != nil {
		t.Fatalf("Sweep: %v", err)
	}
	wellFormed(t, string(out))
}

// TestChartsRefuseOverflowingDomain: a domain whose width is not a float64
// would put NaN into the coordinates, so each chart refuses it.
func TestChartsRefuseOverflowingDomain(t *testing.T) {
	big := 1e308
	check := func(name string, out template.HTML, err error) {
		t.Helper()
		if err == nil || !strings.Contains(err.Error(), "overflows float64") {
			t.Errorf("%s: err = %v, want an overflow error", name, err)
		}
		if strings.Contains(string(out), "NaN") {
			t.Errorf("%s: output has NaN", name)
		}
	}

	out, err := Waterfall(&grove.Explanation{Raw: big, Bias: -big,
		Contribs: []grove.Contribution{{Name: "a", Delta: big}, {Name: "b", Delta: big}}}, WaterfallOptions{})
	check("Waterfall", out, err)

	regs := []grove.Regime{
		{Lo: math.Inf(-1), Hi: -big, Score: 0, Class: 0},
		{Lo: -big, Hi: big, Score: 1},
		{Lo: big, Hi: math.Inf(1), Score: 0},
	}
	out, err = Sweep(&grove.SweepResult{Name: "a", Value: 0, Regimes: regs, Current: 1}, SweepOptions{Unit: true})
	check("Sweep x", out, err)
	rs := []grove.Regime{{Lo: math.Inf(-1), Hi: 0, Score: -big}, {Lo: 0, Hi: math.Inf(1), Score: big}}
	out, err = Sweep(&grove.SweepResult{Name: "a", Value: 1, Regimes: rs, Current: 1}, SweepOptions{})
	check("Sweep y", out, err)

	pdx := &grove.PartialDependence{Name: "a", Rows: 3, Regimes: []grove.PDRegime{
		{Lo: math.Inf(-1), Hi: -big, Mean: []float64{0.2}},
		{Lo: -big, Hi: big, Mean: []float64{0.4}},
		{Lo: big, Hi: math.Inf(1), Mean: []float64{0.6}},
	}}
	out, err = Dependence([]*grove.PartialDependence{pdx}, DependenceOptions{Unit: true})
	check("Dependence x", out, err)
	pdy := &grove.PartialDependence{Name: "a", Rows: 3, Regimes: []grove.PDRegime{
		{Lo: math.Inf(-1), Hi: 0, Mean: []float64{-big}},
		{Lo: 0, Hi: math.Inf(1), Mean: []float64{big}},
	}}
	out, err = Dependence([]*grove.PartialDependence{pdy}, DependenceOptions{})
	check("Dependence y", out, err)

	var X [][]float64
	var y []float64
	for i := 0; i < 90; i++ {
		v := []float64{-big, 0, big}[i%3]
		X = append(X, []float64{v})
		y = append(y, float64(i%3/2))
	}
	m, err := grove.Fit(X, y, grove.Params{Objective: grove.Binary, Rounds: 3, MaxDepth: 2, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	out, err = SplitMap(m, X[0], SplitMapOptions{})
	check("SplitMap", out, err)
}

func TestSignedPlus(t *testing.T) {
	for _, c := range []struct {
		v    float64
		want string
	}{
		{1.5, "+1.5000"}, {0, "+0.0000"}, {-2.25, "-2.2500"},
		{math.Copysign(0, -1), "-0.0000"},
		{math.Inf(1), "+Inf"}, {math.Inf(-1), "-Inf"},
		{math.NaN(), "NaN"},
	} {
		if got := signedPlus(c.v); got != c.want {
			t.Errorf("signedPlus(%g) = %q, want %q", c.v, got, c.want)
		}
	}
}
