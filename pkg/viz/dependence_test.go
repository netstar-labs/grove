package viz

import (
	"html"
	"math"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// stepPath reads a Dependence step path: the pixel y of each regime and the
// pixel x at which each regime ends.
func stepPath(t *testing.T, d string) (ys, xEnds []float64) {
	t.Helper()
	for _, mt := range regexp.MustCompile(`([MHV])(-?[\d.]+)(?: (-?[\d.]+))?`).FindAllStringSubmatch(d, -1) {
		v, err := strconv.ParseFloat(mt[2], 64)
		if err != nil {
			t.Fatal(err)
		}
		switch mt[1] {
		case "M":
			y, _ := strconv.ParseFloat(mt[3], 64)
			ys = append(ys, y)
		case "V":
			ys = append(ys, v)
		case "H":
			xEnds = append(xEnds, v)
		}
	}
	return ys, xEnds
}

// affine fits y = a + b*x through the points with the least and the greatest x,
// the pair least spoiled by coordinates rounded to a hundredth of a pixel.
func affine(xs, ys []float64) (a, b float64, ok bool) {
	if len(xs) == 0 {
		return 0, 0, false
	}
	lo, hi := 0, 0
	for i := range xs {
		if xs[i] < xs[lo] {
			lo = i
		}
		if xs[i] > xs[hi] {
			hi = i
		}
	}
	if xs[lo] == xs[hi] {
		return 0, 0, false
	}
	b = (ys[hi] - ys[lo]) / (xs[hi] - xs[lo])
	return ys[lo] - b*xs[lo], b, true
}

// dependences computes the partial dependence of every feature of m over X.
func dependences(t *testing.T, m *grove.Model, X [][]float64) []*grove.PartialDependence {
	t.Helper()
	var out []*grove.PartialDependence
	for f := 0; f < m.NumFeature; f++ {
		pd, err := m.PartialDependence(X, f)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, pd)
	}
	return out
}

// checkDependenceGeometry holds the drawing to the library's numbers: in every
// panel and for every output, the path's heights are one straight-line function
// of the mean (the same line in every panel, since the scale is shared) and its
// step positions one straight-line function of the thresholds.
func checkDependenceGeometry(t *testing.T, s string, pds []*grove.PartialDependence, unit bool) (xfits [][2]float64) {
	t.Helper()
	panelsOf := strings.Split(s, `<g data-feature="`)[1:]
	if len(panelsOf) != len(pds) {
		t.Fatalf("%d panels for %d features", len(panelsOf), len(pds))
	}
	var slopes, intercepts, at []float64
	xfits = make([][2]float64, len(pds))
	for pi, pd := range pds {
		var panelMeans, panelYs []float64
		var reg []grove.PDRegime
		for _, r := range pd.Regimes {
			if !r.Missing {
				reg = append(reg, r)
			}
		}
		paths := tags(panelsOf[pi], "path", "seg")
		k := len(reg[0].Mean)
		if len(paths) != k {
			t.Fatalf("%s: %d paths, want one per output (%d)", pd.Name, len(paths), k)
		}
		for c, p := range paths {
			ys, xEnds := stepPath(t, p["d"])
			if len(ys) != len(reg) || len(xEnds) != len(reg) || p["data-regimes"] != strconv.Itoa(len(reg)) {
				t.Fatalf("%s output %d: path has %d heights and %d ends for %d regimes", pd.Name, c, len(ys), len(xEnds), len(reg))
			}
			for i, r := range reg {
				panelMeans = append(panelMeans, r.Mean[c])
				panelYs = append(panelYs, ys[i])
			}
			// x: the finite boundaries (every regime's end but the last) are linear in the thresholds.
			var th, px []float64
			for i := 0; i < len(reg)-1; i++ {
				th, px = append(th, reg[i].Hi), append(px, xEnds[i])
			}
			// The open ends run to the plot's edges.
			if m := regexp.MustCompile(`^M(-?[\d.]+) `).FindStringSubmatch(p["d"]); m == nil || f(t, m[1]) != 64 || xEnds[len(xEnds)-1] != 676 {
				t.Fatalf("%s: the curve does not run edge to edge (starts %v, ends at %g)", pd.Name, m, xEnds[len(xEnds)-1])
			}
			if a, b, ok := affine(th, px); ok {
				xfits[pi] = [2]float64{a, b}
				for i := range th {
					if math.Abs(a+b*th[i]-px[i]) > 0.02 {
						t.Fatalf("%s: step %d at x=%g, thresholds put it at %g", pd.Name, i, px[i], a+b*th[i])
					}
				}
				if b <= 0 {
					t.Fatalf("%s: the horizontal axis runs backwards", pd.Name)
				}
			}
			if xEnds[len(xEnds)-1] <= xEnds[0] && len(reg) > 1 {
				t.Fatalf("%s: steps run backwards", pd.Name)
			}
		}
		// y: one line through (mean, pixel) for every output of the panel.
		a, b, ok := affine(panelMeans, panelYs)
		if !ok { // a flat panel, a feature no tree splits on: nothing to fit
			for _, y := range panelYs {
				if y != panelYs[0] {
					t.Fatalf("%s: equal means drawn at different heights", pd.Name)
				}
			}
			continue
		}
		if b >= 0 {
			t.Errorf("%s: higher means are drawn lower (slope %g)", pd.Name, b)
		}
		for i := range panelMeans {
			if math.Abs(a+b*panelMeans[i]-panelYs[i]) > 0.02 {
				t.Fatalf("%s: mean %g drawn at %g, a straight scale puts it at %g", pd.Name, panelMeans[i], panelYs[i], a+b*panelMeans[i])
			}
		}
		slopes, intercepts, at = append(slopes, b), append(intercepts, a), append(at, float64(pi))
		// A probability axis bottoms out at exactly 0: the axis line is where mean 0 is drawn.
		// The line is fitted to means near 0 and read at 0, so rounding to a hundredth
		// of a pixel is magnified by how far 0 is from the fitted means, in spans.
		mlo, mhi := slices.Min(panelMeans), slices.Max(panelMeans)
		tol := 0.011 * (2 + 2*math.Abs(mlo)/(mhi-mlo))
		if axis := regexp.MustCompile(`class="axis" x1="[^"]*" x2="[^"]*" y1="([^"]*)"`).FindStringSubmatch(panelsOf[pi]); unit && (axis == nil || math.Abs(f(t, axis[1])-a) > tol) {
			t.Errorf("%s: mean 0 is drawn at %g, the axis is at %v", pd.Name, a, axis)
		}
		// Each output's missing-value dot is at that output's mean.
		for _, r := range pd.Regimes {
			if !r.Missing {
				continue
			}
			dots := tags(panelsOf[pi], "circle", "dot")
			if len(dots) != len(r.Mean) {
				t.Fatalf("%s: %d missing dots for %d outputs", pd.Name, len(dots), len(r.Mean))
			}
			for c, d := range dots {
				if want := a + b*r.Mean[c]; math.Abs(f(t, d["cy"])-want) > 0.02 {
					t.Errorf("%s output %d: missing dot at %s, its mean puts it at %g", pd.Name, c, d["cy"], want)
				}
			}
		}
	}
	// The scale is shared: every panel has the same slope, and the panels are
	// stacked at an even pitch.
	if len(slopes) < 2 {
		t.Fatal("fewer than two panels vary: the fixture cannot show the scale is shared")
	}
	pitch := (intercepts[1] - intercepts[0]) / (at[1] - at[0])
	for i := range slopes {
		if math.Abs(slopes[i]-slopes[0]) > 1e-3*math.Abs(slopes[0]) {
			t.Errorf("panel %v has slope %g, the first has %g: the vertical scales differ", at[i], slopes[i], slopes[0])
		}
		if math.Abs(intercepts[i]-intercepts[0]-pitch*(at[i]-at[0])) > 0.1 {
			t.Errorf("panel %v is not stacked at an even pitch", at[i])
		}
	}
	return xfits
}

func TestDependenceMatchesModel(t *testing.T) {
	m, X := splitModel(t)
	X = X[:200]
	pds := dependences(t, m, X)
	ranges := m.Ranges
	out, err := Dependence(pds, DependenceOptions{Score: "P(yes)", Unit: true, Ranges: ranges, X: X, Label: "model"})
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	wellFormed(t, s)
	xfits := checkDependenceGeometry(t, s, pds, true)

	// Each hover column shows the regime at its own centre.
	hitRe := regexp.MustCompile(`<g><title>([^<]*) in (\([^<]*?[\])\)]): [^<]*</title><rect class="hit" x="([^"]+)" y="[^"]+" width="([^"]+)"`)
	for pi, pd := range pds {
		part := strings.Split(s, `<g data-feature="`)[pi+1]
		a, b := xfits[pi][0], xfits[pi][1]
		if b == 0 {
			continue
		}
		for _, mt := range hitRe.FindAllStringSubmatch(part, -1) {
			centre := (a1(t, mt[3]) + a1(t, mt[4])/2 - a) / b
			var want string
			for _, r := range pd.Regimes {
				if !r.Missing && (centre > r.Lo || math.IsInf(r.Lo, -1)) && centre <= r.Hi {
					want = span(r.Lo, r.Hi)
				}
			}
			if html.UnescapeString(mt[2]) != want {
				t.Fatalf("%s: the column at x=%s (value %g) shows %s, the regime there is %s", pd.Name, mt[3], centre, mt[2], want)
			}
		}
	}

	for pi, pd := range pds {
		part := strings.Split(s, `<g data-feature="`)[pi+1]
		// The swing in the title is the range of the means.
		lo, hi := math.Inf(1), math.Inf(-1)
		missing := 0
		for _, r := range pd.Regimes {
			lo, hi = math.Min(lo, r.Mean[0]), math.Max(hi, r.Mean[0])
			if r.Missing {
				missing++
			}
		}
		if got := f(t, regexp.MustCompile(`data-swing="([^"]+)"`).FindStringSubmatch(part)[1]); math.Abs(got-(hi-lo)) > 1e-12 {
			t.Errorf("%s: swing %g, the means range over %g", pd.Name, got, hi-lo)
		}
		if n := len(tags(part, "circle", "dot")); n != missing {
			t.Errorf("%s: %d missing dots, want %d", pd.Name, n, missing)
		}
		// Deciles of the rows' values: up to 11 ticks, none outside the plot.
		if n := len(tags(part, "line", "rug")); n < 2 || n > 11 {
			t.Errorf("%s: %d decile ticks", pd.Name, n)
		}
		if len(tags(part, "rect", "band")) != 1 {
			t.Errorf("%s: no band for the trained range", pd.Name)
		}
	}
	// Every hover title names a regime and its mean, as the library has them.
	titleRe := regexp.MustCompile(`<title>([^<]*) in (\([^<]*?[\])\)]): mean P\(yes\) = ([^<]*)</title>`)
	for pi, pd := range pds {
		part := strings.Split(s, `<g data-feature="`)[pi+1]
		titles := titleRe.FindAllStringSubmatch(part, -1)
		if len(titles) < 10 {
			t.Errorf("%s: %d hover regions, want a fine grid of them", pd.Name, len(titles))
		}
		for _, mt := range titles {
			found := false
			for _, r := range pd.Regimes {
				if !r.Missing && html.UnescapeString(mt[2]) == span(r.Lo, r.Hi) {
					found = true
					if want := num(r.Mean[0]); mt[3] != want {
						t.Errorf("%s in %s: hover says mean %s, the regime's is %s", pd.Name, mt[2], mt[3], want)
					}
				}
			}
			if !found {
				t.Errorf("%s: hover names the span %s, which is no regime", pd.Name, mt[2])
			}
		}
	}
	for _, want := range []string{"Table view", "mean P(yes)", "range the model trained on", "deciles of the rows"} {
		if !strings.Contains(s, want) {
			t.Errorf("output lacks %q", want)
		}
	}
	// The table has every regime of every feature.
	rows := 0
	for _, pd := range pds {
		rows += len(pd.Regimes)
	}
	if n := strings.Count(s[strings.Index(s, "<tbody>"):], "<tr>"); n != rows {
		t.Errorf("table has %d rows, want one per regime (%d)", n, rows)
	}
	// The vertical axis stays within [0, 1] when asked to, and does not when not.
	if !regexp.MustCompile(`text-anchor="end"[^>]*>0<`).MatchString(s) {
		t.Error("a Unit chart has no 0 on its axis")
	}
	if strings.Contains(s, `dominant-baseline="central">-`) {
		t.Error("a Unit chart has a negative tick")
	}
}

func TestDependenceMulticlass(t *testing.T) {
	m, X := threeClass(t)
	X = X[:150]
	pds := dependences(t, m, X)
	out, err := Dependence(pds, DependenceOptions{Score: "probability", Unit: true, Classes: []string{"low", "mid", "high"}, X: X})
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	wellFormed(t, s)
	checkDependenceGeometry(t, s, pds, true)
	for c, name := range []string{"low", "mid", "high"} {
		if !strings.Contains(s, `<li><i class="sw k`+strconv.Itoa(c+1)+`"></i>`+name+`</li>`) {
			t.Errorf("legend lacks class %s in slot %d", name, c+1)
		}
		if n := len(tags(s, "path", "k"+strconv.Itoa(c+1))); n != len(pds) {
			t.Errorf("class %s: %d curves, want one per feature", name, n)
		}
	}
	// Probabilities of the classes add to one in every regime, and the table shows each class.
	for _, pd := range pds {
		for _, r := range pd.Regimes {
			if sum := r.Mean[0] + r.Mean[1] + r.Mean[2]; math.Abs(sum-1) > 1e-9 {
				t.Fatalf("%s: class means add to %g", pd.Name, sum)
			}
		}
	}
	for _, want := range []string{"<th class=\"n\">low</th>", "<th class=\"n\">high</th>"} {
		if !strings.Contains(s, want) {
			t.Errorf("table lacks %q", want)
		}
	}
	// Past the eighth class the palette stops: the ninth is neutral, not a new hue.
	many := &grove.PartialDependence{Feature: 0, Name: "x", Rows: 1, Regimes: []grove.PDRegime{{Lo: math.Inf(-1), Hi: math.Inf(1), Mean: make([]float64, 10)}}}
	for i := range many.Regimes[0].Mean {
		many.Regimes[0].Mean[i] = float64(i) / 20
	}
	big, err := Dependence([]*grove.PartialDependence{many}, DependenceOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if n := len(tags(string(big), "path", "k0")); n != 2 {
		t.Errorf("%d neutral curves for 10 outputs, want the 2 past the eighth", n)
	}
}

func TestDependenceRefusals(t *testing.T) {
	good := func() *grove.PartialDependence {
		return &grove.PartialDependence{Name: "a", Rows: 1, Regimes: []grove.PDRegime{
			{Lo: math.Inf(-1), Hi: 1, Mean: []float64{0.2}}, {Lo: 1, Hi: math.Inf(1), Mean: []float64{0.4}}}}
	}
	if _, err := Dependence([]*grove.PartialDependence{good()}, DependenceOptions{}); err != nil {
		t.Fatalf("a good one is refused: %v", err)
	}
	mut := func(f func(p *grove.PartialDependence)) []*grove.PartialDependence {
		p := good()
		f(p)
		return []*grove.PartialDependence{p}
	}
	cases := map[string][]*grove.PartialDependence{
		"none":           nil,
		"nil":            {nil},
		"no regimes":     {{Name: "a"}},
		"NaN mean":       mut(func(p *grove.PartialDependence) { p.Regimes[0].Mean[0] = math.NaN() }),
		"infinite mean":  mut(func(p *grove.PartialDependence) { p.Regimes[1].Mean[0] = math.Inf(1) }),
		"empty regime":   mut(func(p *grove.PartialDependence) { p.Regimes[0].Hi = p.Regimes[0].Lo }),
		"overlap":        mut(func(p *grove.PartialDependence) { p.Regimes[1].Lo = 0 }),
		"ragged outputs": mut(func(p *grove.PartialDependence) { p.Regimes[1].Mean = []float64{0.1, 0.9} }),
		"no outputs":     mut(func(p *grove.PartialDependence) { p.Regimes[0].Mean = nil }),
		"only missing": mut(func(p *grove.PartialDependence) {
			p.Regimes = []grove.PDRegime{{Missing: true, Lo: math.NaN(), Hi: math.NaN(), Mean: []float64{0.5}}}
		}),
		"differing count": {good(), {Name: "b", Regimes: []grove.PDRegime{{Lo: math.Inf(-1), Hi: math.Inf(1), Mean: []float64{0.1, 0.9}}}}},
	}
	for name, pds := range cases {
		if _, err := Dependence(pds, DependenceOptions{}); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	two := &grove.PartialDependence{Name: "a", Regimes: []grove.PDRegime{{Lo: math.Inf(-1), Hi: math.Inf(1), Mean: []float64{0.1, 0.9}}}}
	if _, err := Dependence([]*grove.PartialDependence{two}, DependenceOptions{Classes: []string{"only one"}}); err == nil {
		t.Error("one class name for two outputs: no error")
	}
}

func TestDependenceEscapes(t *testing.T) {
	m, X := splitModel(t)
	m.FeatureNames = []string{hostile, hostile + "b", "ok"}
	X = X[:60]
	pds := dependences(t, m, X)
	out, err := Dependence(pds, DependenceOptions{Score: hostile, Label: hostile, X: X})
	if err != nil {
		t.Fatal(err)
	}
	wellFormed(t, string(out))
	if strings.Contains(string(out), "<script") || strings.Contains(string(out), "<img") {
		t.Error("a name became markup")
	}
	mm, MX := threeClass(t)
	mpds := dependences(t, mm, MX[:60])
	out, err = Dependence(mpds, DependenceOptions{Classes: []string{hostile, "b", "c"}})
	if err != nil {
		t.Fatal(err)
	}
	wellFormed(t, string(out))
	if strings.Contains(string(out), "<script") || !slices.Contains([]bool{strings.Contains(string(out), "&lt;script&gt;")}, true) {
		t.Error("a class name is not escaped")
	}
}

func a1(t *testing.T, s string) float64 {
	t.Helper()
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

// A panel costs a fixed 8.3 KB (grid, deciles, hover columns, legend) and about
// 0.1 to 0.2 KB per regime (path and table row). The docs quote these, so a
// change that makes a panel much bigger must fail here and be a decision, not
// a surprise on the page. Measured on the fixture: 8.3 KB at 1 regime, 8.9 KB at 6.
func TestDependenceSize(t *testing.T) {
	m, X := splitModel(t)
	const fixed, perRegime = 9000, 150
	for _, pd := range dependences(t, m, X) {
		out, err := Dependence([]*grove.PartialDependence{pd}, DependenceOptions{Score: "P(yes)", Unit: true, Ranges: m.Ranges, X: X})
		if err != nil {
			t.Fatal(err)
		}
		if budget := fixed + perRegime*len(pd.Regimes); len(out) > budget {
			t.Errorf("%s: a panel of %d regimes is %d bytes, over the %d the guide promises (%d + %d per regime)",
				pd.Name, len(pd.Regimes), len(out), budget, fixed, perRegime)
		}
	}
}
