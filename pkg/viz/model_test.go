package viz

import (
	"bytes"
	"encoding/json"
	"math"
	"math/rand"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// negativeGainModel is splitModel with the gain of every split on "ips"
// negated, as a model saved by grove 0.1.0 to 0.5.0 with a negative Gamma can
// hold. It is loaded from JSON with no hash. age keeps a positive gain, ips
// ends with a negative total, and noise is never split on.
func negativeGainModel(t *testing.T) (*grove.Model, [][]float64) {
	t.Helper()
	m, X := splitModel(t)
	var buf bytes.Buffer
	if err := m.Save(&buf); err != nil {
		t.Fatal(err)
	}
	var doc map[string]any
	if err := json.Unmarshal(buf.Bytes(), &doc); err != nil {
		t.Fatal(err)
	}
	delete(doc, "hash")
	for _, round := range doc["rounds"].([]any) {
		for _, tr := range round.([]any) {
			for _, n := range tr.(map[string]any)["nodes"].([]any) {
				nd := n.(map[string]any)
				if nd["leaf"] != true && nd["f"] == float64(1) {
					nd["g"] = -math.Abs(nd["g"].(float64))
				}
			}
		}
	}
	b, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	neg, err := grove.Load(bytes.NewReader(b))
	if err != nil {
		t.Fatal(err)
	}
	neg.FeatureNames = m.FeatureNames
	if imp := neg.Importance(); imp[0] <= 0 || imp[1] >= 0 || imp[2] != 0 {
		t.Fatalf("fixture: importance %v, want age > 0, ips < 0, noise 0", imp)
	}
	return neg, X
}

// A negative split gain must not push a share past 100%: the ranked features
// are the ones with a positive gain, so they share a total that counts only
// those. Here age is the only one, so it holds all of it.
func TestImportanceNegativeGain(t *testing.T) {
	m, _ := negativeGainModel(t)
	out, err := Importance(m, ImportanceOptions{Label: "model"})
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	wellFormed(t, s)
	bars := tags(s, "rect", "bar")
	if len(bars) != 1 {
		t.Fatalf("%d bars, want 1 (age)", len(bars))
	}
	if sh := f(t, bars[0]["data-share"]); math.Abs(sh-1) > 1e-12 {
		t.Errorf("age's share is %g, want 1", sh)
	}
	if !strings.Contains(s, "100.00% of the gain") {
		t.Errorf("age's title is not 100.00%%:\n%s", s)
	}
}

func TestImportanceMatchesModel(t *testing.T) {
	m, _ := splitModel(t) // features age, ips, noise; noise is never split on
	out, err := Importance(m, ImportanceOptions{Label: "model"})
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	wellFormed(t, s)
	imp := m.Importance()
	if imp[2] != 0 {
		t.Fatalf("fixture: noise has importance %g", imp[2])
	}
	bars := tags(s, "rect", "bar")
	if len(bars) != 2 { // age and ips; noise has none
		t.Fatalf("%d bars, want 2", len(bars))
	}
	total := imp[0] + imp[1] + imp[2]
	var shares float64
	prev := math.Inf(1)
	for i, b := range bars {
		g, sh := f(t, b["data-gain"]), f(t, b["data-share"])
		if want := imp[i]; math.Abs(g-want) > 1e-9*want { // age (0) out-gains ips (1) in this fixture
			t.Errorf("bar %d: gain %g, Importance %g", i, g, want)
		}
		if math.Abs(sh-g/total) > 1e-12 {
			t.Errorf("bar %d: share %g, want %g", i, sh, g/total)
		}
		if sh > prev {
			t.Errorf("bars are not in falling order at %d", i)
		}
		prev = sh
		shares += sh
	}
	if math.Abs(shares-1) > 1e-9 {
		t.Errorf("bar shares sum to %g, want 1", shares)
	}
	// Bar length is linear in share: width ratio equals share ratio.
	if r, want := f(t, bars[0]["width"])/f(t, bars[1]["width"]), f(t, bars[0]["data-share"])/f(t, bars[1]["data-share"]); math.Abs(r-want) > 0.01 {
		t.Errorf("bar widths ratio %g, share ratio %g", r, want)
	}
	for _, want := range []string{"age", "ips", "Never split on (no bar): noise.", "Table view", "<td>noise</td><td class=\"n\">0</td><td class=\"n\">0.00%</td><td class=\"n\">0</td>"} {
		if !strings.Contains(s, want) {
			t.Errorf("output lacks %q", want)
		}
	}
	// The table's split counts are the trees' own.
	splits := 0
	for r := range m.Rounds {
		nodes, _ := m.TreeNodes(r, 0)
		for _, n := range nodes {
			if !n.Leaf && n.Feature == 0 {
				splits++
			}
		}
	}
	row := regexp.MustCompile(`<tr><td>age</td><td class="n">[^<]*</td><td class="n">[^<]*</td><td class="n">(\d+)</td></tr>`).FindStringSubmatch(s)
	if row == nil || row[1] != strconv.Itoa(splits) || splits == 0 {
		t.Errorf("age's table row has splits %v, the trees have %d", row, splits)
	}
}

func TestImportanceFoldsAndRefuses(t *testing.T) {
	m, _ := splitModel(t)
	out, err := Importance(m, ImportanceOptions{Top: 1})
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	wellFormed(t, s)
	bars := tags(s, "rect", "bar")
	if len(bars) != 2 || !strings.Contains(s, "1 other feature") {
		t.Fatalf("Top 1: %d bars, fold label present = %v", len(bars), strings.Contains(s, "1 other feature"))
	}
	imp := m.Importance()
	if g := f(t, bars[1]["data-gain"]); math.Abs(g-imp[1]) > 1e-9*imp[1] {
		t.Errorf("the fold's gain %g, want ips' %g", g, imp[1])
	}
	if sum := f(t, bars[0]["data-share"]) + f(t, bars[1]["data-share"]); math.Abs(sum-1) > 1e-9 {
		t.Errorf("folded shares sum to %g", sum)
	}
	if _, err := Importance(nil, ImportanceOptions{}); err == nil {
		t.Error("nil model: no error")
	}
	if _, err := Importance(&grove.Model{NumClass: 1, NumFeature: 2}, ImportanceOptions{}); err == nil {
		t.Error("a model with no splits: no error")
	}
}

func TestModelCard(t *testing.T) {
	m, _ := splitModel(t)
	sum, _ := m.Sum()
	out, err := ModelCard(m)
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	for _, want := range []string{sum + " (computed; the file stores none)", "<td>binary</td>", "<td>40 (40 rounds × 1 class)</td>", "learning rate", "800 rows passed to the fit", "rounds 40, depth 4", "<td>no</td>"} {
		if !strings.Contains(s, want) {
			t.Errorf("card lacks %q\n%s", want, s)
		}
	}
	// Saved and reloaded, the hash is verified.
	var buf bytes.Buffer
	if err := m.Save(&buf); err != nil {
		t.Fatal(err)
	}
	loaded, err := grove.Load(&buf)
	if err != nil {
		t.Fatal(err)
	}
	out, _ = ModelCard(loaded)
	if !strings.Contains(string(out), "(verified)") {
		t.Error("a loaded model's hash should read verified")
	}
	// Calibrated, constrained, and an older model with no provenance.
	rng := rand.New(rand.NewSource(9))
	var Xc [][]float64
	var yc []float64
	for i := 0; i < 400; i++ {
		x := []float64{rng.Float64() * 100, rng.Float64() * 50, rng.Float64()}
		Xc = append(Xc, x)
		if x[0] < 30 && x[1] > 20 {
			yc = append(yc, 1)
		} else {
			yc = append(yc, 0)
		}
	}
	if m.Conformal, err = m.Calibrate(Xc, yc, 0.1, grove.ConformalByClass); err != nil {
		t.Fatal(err)
	}
	m.Monotone = []int{-1, 0, 1}
	m.Provenance = nil
	out, _ = ModelCard(m)
	s = string(out)
	for _, want := range []string{"conformal class at 0.9, on 400 rows", "age falling, noise rising", "not recorded (the model was saved by an older version)"} {
		if !strings.Contains(s, want) {
			t.Errorf("card lacks %q", want)
		}
	}
	if _, err := ModelCard(nil); err == nil {
		t.Error("nil model: no error")
	}
}

func TestRanges(t *testing.T) {
	m, X := splitModel(t)
	lo, hi := math.Inf(1), math.Inf(-1)
	for _, x := range X {
		lo, hi = math.Min(lo, x[0]), math.Max(hi, x[0])
	}
	out, err := Ranges(m)
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	if n := strings.Count(s, "<tr><td>"); n != 3 { // the header row is <tr><th>
		t.Errorf("%d rows, want 3 features", n)
	}
	if r := m.Ranges[0]; r.Lo != lo || r.Hi != hi || r.Seen != len(X) {
		t.Errorf("fixture range %+v, data %g..%g over %d rows", r, lo, hi, len(X))
	}
	if !strings.Contains(s, "<td>age</td><td class=\"n\">"+cellText(lo)+"</td><td class=\"n\">"+cellText(hi)+"</td><td class=\"n\">800</td><td class=\"n\">0</td><td class=\"n\">0.0%</td>") {
		t.Errorf("age row wrong:\n%s", s)
	}
	m.Ranges[2] = grove.Range{Seen: 0, Missing: 5}
	m.Ranges[1] = grove.Range{Lo: 1, Hi: 2, Seen: 3, Missing: 1}
	out, _ = Ranges(m)
	s = string(out)
	for _, want := range []string{"<td>noise</td><td class=\"n\">no values</td><td class=\"n\">no values</td><td class=\"n\">0</td><td class=\"n\">5</td><td class=\"n\">100.0%</td>", "<td class=\"n\">25.0%</td>"} {
		if !strings.Contains(s, want) {
			t.Errorf("table lacks %q", want)
		}
	}
	m.Ranges = nil
	if _, err := Ranges(m); err == nil {
		t.Error("a model with no ranges: no error")
	}
	if _, err := Ranges(nil); err == nil {
		t.Error("nil model: no error")
	}
}

func TestModelPieceEscape(t *testing.T) {
	m, _ := splitModel(t)
	m.FeatureNames = []string{hostile, hostile + "b", "ok"}
	m.Classes = []string{hostile}
	m.Monotone = []int{1, 0, 0}
	imp, err := Importance(m, ImportanceOptions{Label: hostile})
	if err != nil {
		t.Fatal(err)
	}
	card, err := ModelCard(m)
	if err != nil {
		t.Fatal(err)
	}
	rng, err := Ranges(m)
	if err != nil {
		t.Fatal(err)
	}
	wellFormed(t, string(imp))
	for name, h := range map[string]string{"importance": string(imp), "card": string(card), "ranges": string(rng)} {
		if strings.Contains(h, "<script") || strings.Contains(h, "<img") {
			t.Errorf("%s: a name became markup", name)
		}
	}
	if !strings.Contains(string(card), "&lt;script&gt;") {
		t.Error("the card does not show the escaped class name")
	}
}
