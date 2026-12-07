package viz

import (
	"html/template"
	"math"
	"math/rand"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// shapRow is one row of a ShapImportance table.
type shapRow struct {
	name                       string
	mean, share, signed, gainS float64
}

func shapTable(t *testing.T, s string) []shapRow {
	t.Helper()
	pct := func(x string) float64 {
		v, err := strconv.ParseFloat(strings.TrimSuffix(x, "%"), 64)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	var out []shapRow
	re := regexp.MustCompile(`<tr><td>([^<]*)</td><td class="n">([^<]*)</td><td class="n">([^<]*)</td><td class="n">([^<]*)</td><td class="n">([^<]*)</td></tr>`)
	for _, mt := range re.FindAllStringSubmatch(s, -1) {
		out = append(out, shapRow{mt[1], pct(mt[2]), pct(mt[3]), pct(mt[4]), pct(mt[5])})
	}
	return out
}

func TestShapImportanceMatchesModel(t *testing.T) {
	m, X := splitModel(t)
	out, err := ShapImportance(m, X, ShapOptions{Scale: "log-odds of yes", Label: "model"})
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	wellFormed(t, s)

	// The bars are the mean |Shapley value| of each feature, found here by a
	// plain loop over Model.SHAP, largest first.
	want := make([]float64, m.NumFeature)
	var bias float64
	for _, x := range X {
		e, err := m.SHAP(x, 0)
		if err != nil {
			t.Fatal(err)
		}
		bias = e.Bias
		for _, c := range e.Contribs {
			want[c.Feature] += math.Abs(c.Delta) / float64(len(X))
		}
	}
	var wantBars []float64
	for _, v := range want {
		if v > 0 {
			wantBars = append(wantBars, v)
		}
	}
	slices.SortFunc(wantBars, func(a, b float64) int { return -cmpF(a, b) })
	var got []float64
	var shares float64
	for _, b := range tags(s, "rect", "bar") {
		got = append(got, f(t, b["data-mean"]))
		shares += f(t, b["data-share"])
	}
	if len(got) != len(wantBars) {
		t.Fatalf("%d bars, want %d", len(got), len(wantBars))
	}
	for i := range got {
		if math.Abs(got[i]-wantBars[i]) > 1e-12*math.Max(1, wantBars[i]) {
			t.Errorf("bar %d is %g, the mean |Shapley| is %g", i, got[i], wantBars[i])
		}
	}
	if math.Abs(shares-1) > 1e-9 {
		t.Errorf("bar shares add to %g, want 1", shares)
	}
	if !strings.Contains(s, "Averaged over 800 rows.") || !strings.Contains(s, "Moved none of these rows (no bar): noise.") {
		t.Error("the note under the chart is wrong")
	}

	// Efficiency, found from RawScore and not from SHAP: the signed means add up
	// to the mean score minus the bias.
	var meanRaw float64
	for _, x := range X {
		meanRaw += m.RawScore(x, 0) / float64(len(X))
	}
	rows := shapTable(t, s)
	if len(rows) != 3 {
		t.Fatalf("table has %d rows, want every feature", len(rows))
	}
	var sumSigned, sumGain, sumShare float64
	for _, r := range rows {
		sumSigned += r.signed
		sumGain += r.gainS
		sumShare += r.share
		if math.Abs(r.signed) > r.mean+1e-4 {
			t.Errorf("%s: |mean signed| %g exceeds mean |Shapley| %g", r.name, r.signed, r.mean)
		}
	}
	if math.Abs(sumSigned-(meanRaw-bias)) > 5e-4 {
		t.Errorf("signed means add up to %g, mean score - bias is %g", sumSigned, meanRaw-bias)
	}
	if math.Abs(sumGain-100) > 0.02 || math.Abs(sumShare-100) > 0.02 {
		t.Errorf("shares add up to %g%% (Shapley) and %g%% (gain), want 100", sumShare, sumGain)
	}
	// The gain column is the model's own importance as a share (binary: one class).
	imp := m.Importance()
	var tot float64
	for _, g := range imp {
		tot += g
	}
	for _, r := range rows {
		i := slices.Index(m.FeatureNames, r.name)
		if math.Abs(r.gainS-100*imp[i]/tot) > 0.006 {
			t.Errorf("%s: gain share %g%%, Importance says %g%%", r.name, r.gainS, 100*imp[i]/tot)
		}
	}
	// age and ips decide the label, so each moves the scores far more than noise.
	if rows[2].name != "noise" || rows[2].mean != 0 {
		t.Errorf("last row %+v, want noise at zero", rows[2])
	}
}

func cmpF(a, b float64) int {
	switch {
	case a < b:
		return -1
	case a > b:
		return 1
	}
	return 0
}

func TestShapImportanceOptionsAndRefusals(t *testing.T) {
	m, X := splitModel(t)

	// Top folds the rest into one bar worth their sum; Of says it is a sample.
	out, err := ShapImportance(m, X[:100], ShapOptions{Top: 1, Of: 800})
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	bars := tags(s, "rect", "bar")
	if len(bars) != 2 || !strings.Contains(s, "1 other feature") {
		t.Fatalf("Top 1: %d bars", len(bars))
	}
	rows := shapTable(t, s)
	if d := f(t, bars[1]["data-mean"]) - rows[1].mean; math.Abs(d) > 1e-4 {
		t.Errorf("the folded bar differs from the other feature's mean by %g", d)
	}
	if !strings.Contains(s, "Averaged over 100 of 800 rows, evenly spaced.") {
		t.Error("a sample is not described as one")
	}
	if strings.Contains(string(mustShap(t, m, X, ShapOptions{Of: 800})), "evenly spaced") {
		t.Error("Of larger than the rows given is read as a sample, but all 800 were given")
	}

	short := [][]float64{{1, 2}}
	cases := []struct {
		name string
		m    *grove.Model
		X    [][]float64
		o    ShapOptions
	}{
		{"nil model", nil, X, ShapOptions{}},
		{"no rows", m, nil, ShapOptions{}},
		{"short row", m, short, ShapOptions{}},
		{"class out of range", m, X, ShapOptions{Class: 3}},
	}
	for _, c := range cases {
		if _, err := ShapImportance(c.m, c.X, c.o); err == nil {
			t.Errorf("%s: no error", c.name)
		}
	}
	if _, err := ShapImportance(m, nil, ShapOptions{}); err == nil || !strings.Contains(err.Error(), "no rows") {
		t.Errorf("no rows: error %v", err)
	}
	// A row that is wrong is named by its position.
	bad := [][]float64{X[0], X[1], {1, 2}}
	if _, err := ShapImportance(m, bad, ShapOptions{}); err == nil || !strings.Contains(err.Error(), "row 3") {
		t.Errorf("error %v, want one naming row 3", err)
	}
}

func mustShap(t *testing.T, m *grove.Model, X [][]float64, o ShapOptions) template.HTML {
	t.Helper()
	out, err := ShapImportance(m, X, o)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func TestShapImportanceEscapes(t *testing.T) {
	m, X := splitModel(t)
	m.FeatureNames = []string{hostile, hostile + "b", "ok"}
	out := mustShap(t, m, X[:50], ShapOptions{Label: hostile, Scale: hostile})
	wellFormed(t, string(out))
	if strings.Contains(string(out), "<script") || strings.Contains(string(out), "<img") {
		t.Error("a name became markup")
	}
}

// threeClass fits a three-class model whose classes depend on different
// features, so each class's importance is different.
func threeClass(t *testing.T) (*grove.Model, [][]float64) {
	t.Helper()
	rng := rand.New(rand.NewSource(6))
	X := make([][]float64, 900)
	y := make([]float64, 900)
	for i := range X {
		X[i] = []float64{rng.Float64(), rng.Float64(), rng.Float64()}
		switch {
		case X[i][0] > 0.7:
			y[i] = 2
		case X[i][1] > 0.5:
			y[i] = 1
		}
	}
	m, err := grove.Fit(X, y, grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 30, MaxDepth: 3, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	m.FeatureNames = []string{"a", "b", "c"}
	return m, X
}

// Each class is its own score with its own trees: the bars and the gain column
// of class c are those of class c.
func TestShapImportanceClass(t *testing.T) {
	m, X := threeClass(t)
	var firstBars [3]float64
	var gainShare [3][]float64
	for c := 0; c < 3; c++ {
		out := string(mustShap(t, m, X, ShapOptions{Class: c, Scale: "raw score"}))
		want := make([]float64, 3)
		for _, x := range X {
			e, err := m.SHAP(x, c)
			if err != nil {
				t.Fatal(err)
			}
			for _, ct := range e.Contribs {
				want[ct.Feature] += math.Abs(ct.Delta) / float64(len(X))
			}
		}
		rows := shapTable(t, out)
		for _, r := range rows {
			i := slices.Index(m.FeatureNames, r.name)
			if math.Abs(r.mean-want[i]) > 6e-5 {
				t.Errorf("class %d %s: table says %g, mean |Shapley| is %g", c, r.name, r.mean, want[i])
			}
			gainShare[c] = append(gainShare[c], r.gainS)
		}
		// The gain column is this class's trees' gain alone.
		var g [3]float64
		var tot float64
		for r := 0; r < m.TreeCount()/3; r++ {
			nodes, _ := m.TreeNodes(r, c)
			for _, n := range nodes {
				if !n.Leaf {
					g[n.Feature] += n.Gain
					tot += n.Gain
				}
			}
		}
		for _, r := range rows {
			i := slices.Index(m.FeatureNames, r.name)
			if math.Abs(r.gainS-100*g[i]/tot) > 0.006 {
				t.Errorf("class %d %s: gain share %g%%, its trees give %g%%", c, r.name, r.gainS, 100*g[i]/tot)
			}
		}
		firstBars[c] = f(t, tags(out, "rect", "bar")[0]["data-mean"])
	}
	if slices.Equal(gainShare[0], gainShare[2]) || firstBars[0] == firstBars[2] {
		t.Error("classes 0 and 2 draw the same chart; the fixture does not tell them apart or the class is ignored")
	}
}

// The split-gain column is a share of the positive gain, so a negative gain on
// another feature does not push age past 100%.
func TestShapImportanceNegativeGain(t *testing.T) {
	m, X := negativeGainModel(t)
	out, err := ShapImportance(m, X, ShapOptions{Label: "model"})
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	wellFormed(t, s)
	for _, r := range shapTable(t, s) {
		if r.name == "age" && math.Abs(r.gainS-100) > 0.005 {
			t.Errorf("age's split gain share is %.2f%%, want 100%%", r.gainS)
		}
	}
}
