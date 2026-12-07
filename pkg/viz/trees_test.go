package viz

import (
	"math"
	"math/rand"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// splitModel trains a small binary model with three features, the third noise.
func splitModel(t *testing.T) (*grove.Model, [][]float64) {
	t.Helper()
	rng := rand.New(rand.NewSource(4))
	X := make([][]float64, 800)
	y := make([]float64, 800)
	for i := range X {
		X[i] = []float64{rng.Float64() * 100, rng.Float64() * 50, rng.Float64()}
		if X[i][0] < 30 && X[i][1] > 20 {
			y[i] = 1
		}
	}
	m, err := grove.Fit(X, y, grove.Params{Objective: grove.Binary, Rounds: 40, MaxDepth: 4, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	m.FeatureNames = []string{"age", "ips", "noise"}
	return m, X
}

// panels splits a split-map SVG into its per-feature <g data-feature> groups.
func panels(s string) []string {
	parts := strings.Split(s, `<g data-feature="`)
	return parts[1:]
}

func TestSplitMapMatchesImportance(t *testing.T) {
	m, X := splitModel(t)
	out, err := SplitMap(m, X[0], SplitMapOptions{Label: "model"})
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	wellFormed(t, s)
	imp := m.Importance()
	ps := panels(s)
	// The noise feature (index 2) is never split on, so it has no panel.
	if imp[2] != 0 || len(ps) != 2 || strings.Contains(s, ">noise") {
		t.Fatalf("%d panels with importance %v, want 2 and no panel for the unused feature", len(ps), imp)
	}
	prev := math.Inf(1)
	for _, p := range ps {
		// The panel's own feature and gain come from its opening tag.
		feat := int(f(t, p[:strings.Index(p, `"`)]))
		head := tags(`<g data-feature="`+p[:strings.Index(p, ">")+1], "g", "")[0]
		gain := f(t, head["data-gain"])
		if math.Abs(gain-imp[feat]) > 1e-9*imp[feat] {
			t.Errorf("feature %d: panel gain %g, Importance %g", feat, gain, imp[feat])
		}
		if gain > prev {
			t.Errorf("panels are not in falling gain order at feature %d", feat)
		}
		prev = gain
		// The stems are the whole of the feature's gain and splits, binned.
		var sum float64
		var n int
		stems := tags(p, "rect", "stem")
		if len(stems) == 0 || len(stems) > 120 {
			t.Errorf("feature %d has %d stems, want 1..120", feat, len(stems))
		}
		peak := 0.0
		for _, st := range stems {
			g := f(t, st["data-gain"])
			sum += g
			n += int(f(t, st["data-n"]))
			peak = math.Max(peak, g)
		}
		if math.Abs(sum-imp[feat]) > 1e-9*imp[feat] {
			t.Errorf("feature %d: stems sum to %g, Importance %g", feat, sum, imp[feat])
		}
		want := 0
		for r := range m.Rounds {
			nodes, _ := m.TreeNodes(r, 0)
			for _, nd := range nodes {
				if !nd.Leaf && nd.Feature == feat {
					want++
				}
			}
		}
		if n != want {
			t.Errorf("feature %d: stems count %d splits, the trees have %d", feat, n, want)
		}
		// Height is proportional to gain within a panel (floor of 2px aside).
		for _, st := range stems {
			if h := f(t, st["height"]); h > 2.5 {
				if r := h / f(t, st["data-gain"]) * peak; math.Abs(r-48) > 0.1 {
					t.Errorf("feature %d: stem height scale %g, want the 48px plot height at the peak", feat, r)
				}
			}
		}
		if len(tags(p, "line", "here")) != 1 {
			t.Errorf("feature %d: want one marker for the row", feat)
		}
	}
	for _, want := range []string{"age", "ips", "% of the model&#39;s gain", "this row: ", "Table view", "distinct thresholds"} {
		if !strings.Contains(s, want) {
			t.Errorf("output lacks %q", want)
		}
	}
}

func TestSplitMapOptions(t *testing.T) {
	m, X := splitModel(t)
	out, err := SplitMap(m, X[0], SplitMapOptions{Top: 1})
	if err != nil || len(panels(string(out))) != 1 {
		t.Errorf("Top 1: %v, %d panels", err, len(panels(string(out))))
	}
	// No row: no marker. A missing value: said, not drawn.
	out, err = SplitMap(m, nil, SplitMapOptions{})
	if err != nil || len(tags(string(out), "line", "here")) != 0 || strings.Contains(string(out), "this row") {
		t.Errorf("no row should draw no marker: %v", err)
	}
	x := []float64{math.NaN(), 10, 0.5}
	out, err = SplitMap(m, x, SplitMapOptions{})
	if err != nil {
		t.Fatal(err)
	}
	wellFormed(t, string(out))
	if !strings.Contains(string(out), "this row: missing") || len(tags(string(out), "line", "here")) != 1 { // age missing, ips drawn
		t.Error("a missing value should be said and not drawn")
	}
	for name, run := range map[string]func() error{
		"nil model": func() error { _, e := SplitMap(nil, nil, SplitMapOptions{}); return e },
		"short row": func() error { _, e := SplitMap(m, []float64{1}, SplitMapOptions{}); return e },
	} {
		if run() == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestSplitMapEscapes(t *testing.T) {
	m, X := splitModel(t)
	m.FeatureNames = []string{hostile, hostile + "2", "ok"}
	out, err := SplitMap(m, X[0], SplitMapOptions{Label: hostile})
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	wellFormed(t, s)
	if strings.Contains(s, "<script") || strings.Contains(s, "<img") {
		t.Error("a feature name became markup")
	}
}

// hand-built tree used below:
//
//	0: f0 <= 5  ── left 1: leaf +0.3
//	            └─ right 2: f1 <= 2 ── left 3: leaf -0.2
//	                                └─ right 4: f0 <= 9 ── left 5: leaf +0.1
//	                                                    └─ right 6: leaf +0.4
func handTree() []grove.Node {
	return []grove.Node{
		{Feature: 0, Threshold: 5, Left: 1, Right: 2, Gain: 9, Cover: 100},
		{Leaf: true, Value: 0.3},
		{Feature: 1, Threshold: 2, Left: 3, Right: 4, Gain: 4, Cover: 60},
		{Leaf: true, Value: -0.2},
		{Feature: 0, Threshold: 9, Left: 5, Right: 6, Gain: 1, Cover: 30},
		{Leaf: true, Value: 0.1},
		{Leaf: true, Value: 0.4},
	}
}

func TestTreePathHand(t *testing.T) {
	nodes := handTree()
	names := []string{"age", "ips"}
	out, err := TreePath(nodes, []int{0, 2, 4, 5}, TreeOptions{Names: names, X: []float64{7, 3}, Label: "row 1"})
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	wellFormed(t, s)
	if n := len(tags(s, "rect", "path")); n != 4 { // 3 tests and the leaf
		t.Errorf("%d path boxes, want 4", n)
	}
	if n := len(tags(s, "rect", "off")); n != 3 {
		t.Errorf("%d branch-not-taken boxes, want 3", n)
	}
	for _, want := range []string{
		"age &lt;= 5", "row: 7 &gt; 5, so right", // step 1
		"ips &lt;= 2", "row: 3 &gt; 2, so right", // step 2
		"age &lt;= 9", "row: 7 &lt;= 9, so left", // step 3
		"leaf +0.3000", // step 1's other branch: a lone leaf
		"leaf -0.2000", "leaf +0.4000",
		"leaf +0.1000", "adds +0.1000",
	} {
		if !strings.Contains(s, want) {
			t.Errorf("output lacks %q", want)
		}
	}
	if bars := tags(s, "rect", "bar"); len(bars) != 1 || bars[0]["data-leaf"] != "0.1" || !containsWord(bars[0]["class"], "pos") {
		t.Errorf("leaf mark: %v", bars)
	}

	// A path down the other side: the branch not taken is a subtree.
	out, err = TreePath(nodes, []int{0, 1}, TreeOptions{Names: names, X: []float64{2, 0}})
	if err != nil {
		t.Fatal(err)
	}
	s = string(out)
	wellFormed(t, s)
	if !strings.Contains(s, "5 nodes, leaves -0.2000 to +0.4000") || !strings.Contains(s, "row: 2 &lt;= 5, so left") {
		t.Errorf("subtree summary or step missing:\n%s", s)
	}
	if bars := tags(s, "rect", "bar"); len(bars) != 1 || !containsWord(bars[0]["class"], "pos") {
		t.Errorf("leaf +0.3 should be a raising leaf: %v", bars)
	}

	// A missing value and no names; a lowering leaf.
	out, err = TreePath(nodes, []int{0, 2, 3}, TreeOptions{X: []float64{math.NaN(), 1}})
	if err != nil {
		t.Fatal(err)
	}
	s = string(out)
	if !strings.Contains(s, "f0 &lt;= 5") { // an unnamed feature is f<index>
		t.Error("unnamed feature not drawn as f0")
	}
	if !strings.Contains(s, "row: missing, so right (the learned default)") { // the path says right
		t.Error("a missing value should say it took the default way")
	}
	if bars := tags(s, "rect", "bar"); !containsWord(bars[0]["class"], "neg") {
		t.Errorf("leaf -0.2 should be a lowering leaf: %v", bars)
	}
	// Without the row there is no comparison, only the way taken.
	out, err = TreePath(nodes, []int{0, 1}, TreeOptions{})
	if err != nil || !strings.Contains(string(out), "went left") {
		t.Errorf("no row: %v", err)
	}
	// A single-leaf tree is a path of one.
	out, err = TreePath([]grove.Node{{Leaf: true, Value: 0.5}}, []int{0}, TreeOptions{})
	if err != nil {
		t.Fatal(err)
	}
	wellFormed(t, string(out))
}

func TestTreePathRefuses(t *testing.T) {
	loop := handTree()
	loop[1] = grove.Node{Feature: 0, Threshold: 1, Left: 0, Right: 0} // a node pointing back at the root
	outside := handTree()
	outside[2].Right = 99
	badLeaf := handTree()
	badLeaf[5].Value = math.NaN()
	cases := map[string]struct {
		nodes []grove.Node
		path  []int
	}{
		"empty tree":      {nil, []int{0}},
		"empty path":      {handTree(), nil},
		"not from root":   {handTree(), []int{2, 4, 5}},
		"not a child":     {handTree(), []int{0, 4}},
		"past a leaf":     {handTree(), []int{0, 1, 2}},
		"stops mid-tree":  {handTree(), []int{0, 2}},
		"index outside":   {handTree(), []int{0, 2, 40}},
		"negative index":  {handTree(), []int{0, -1}},
		"loop":            {loop, []int{0, 2, 3}},
		"child outside":   {outside, []int{0, 2, 3}},
		"leaf not finite": {badLeaf, []int{0, 2, 4, 5}},
	}
	for name, c := range cases {
		if _, err := TreePath(c.nodes, c.path, TreeOptions{}); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestTreePathEscapes(t *testing.T) {
	out, err := TreePath(handTree(), []int{0, 2, 4, 5}, TreeOptions{Names: []string{hostile, hostile}, X: []float64{7, 3}, Label: hostile})
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	wellFormed(t, s)
	if strings.Contains(s, "<script") || strings.Contains(s, "<img") {
		t.Error("a feature name became markup")
	}
}

// TestTreePathRealModel draws every tree's path for rows of a trained model:
// the chart's leaf is the value Predict adds, and the leaves sum to the score.
func TestTreePathRealModel(t *testing.T) {
	m, X := splitModel(t)
	for i := 0; i < len(X); i += 97 {
		x := X[i]
		raw := m.Base[0]
		for r := range m.Rounds {
			nodes, err := m.TreeNodes(r, 0)
			if err != nil {
				t.Fatal(err)
			}
			path, err := m.TreePath(r, 0, x)
			if err != nil {
				t.Fatal(err)
			}
			out, err := TreePath(nodes, path, TreeOptions{Names: m.FeatureNames, X: x})
			if err != nil {
				t.Fatalf("row %d round %d: %v", i, r, err)
			}
			wellFormed(t, string(out))
			bars := tags(string(out), "rect", "bar")
			if len(bars) != 1 {
				t.Fatalf("%d leaf marks", len(bars))
			}
			raw += f(t, bars[0]["data-leaf"])
		}
		if want := m.RawScore(x, 0); math.Abs(raw-want) > 1e-9 {
			t.Fatalf("row %d: the charts' leaves sum to %g, the raw score is %g", i, raw, want)
		}
	}
}

// TestPageOpenTables: OpenTables opens every table view and changes nothing
// else, and a feature name that spells the tag cannot forge one.
func TestPageOpenTables(t *testing.T) {
	m, X := splitModel(t)
	forged := "<details>" + hostile
	m.FeatureNames = []string{forged, "ips", "noise"}
	e, err := m.SHAP(X[0], 0)
	if err != nil {
		t.Fatal(err)
	}
	wf, err := Waterfall(e, WaterfallOptions{})
	if err != nil {
		t.Fatal(err)
	}
	sw, err := m.Sweep(X[0], 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	sv, err := Sweep(sw, SweepOptions{Unit: true})
	if err != nil {
		t.Fatal(err)
	}
	sm, err := SplitMap(m, X[0], SplitMapOptions{})
	if err != nil {
		t.Fatal(err)
	}
	nodes, _ := m.TreeNodes(0, 0)
	path, _ := m.TreePath(0, 0, X[0])
	tp, err := TreePath(nodes, path, TreeOptions{Names: m.FeatureNames, X: X[0]})
	if err != nil {
		t.Fatal(err)
	}
	secs := []Section{{Heading: forged, Body: wf}, {Heading: "b", Body: sv}, {Heading: "c", Body: sm}, {Heading: "d", Body: tp}}

	render := func(open bool) string {
		var b strings.Builder
		if err := Page(&b, Doc{Title: forged, Sections: secs, OpenTables: open}); err != nil {
			t.Fatal(err)
		}
		return b.String()
	}
	closed, open := render(false), render(true)
	if n := strings.Count(closed, "<details>"); n != 4 || strings.Contains(closed, "<details open>") {
		t.Errorf("closed page: %d <details>, want 4 and none open", n)
	}
	if n := strings.Count(open, "<details open>"); n != 4 || strings.Contains(open, "<details>") {
		t.Errorf("open page: %d <details open>, want 4 and no closed one", n)
	}
	// Open and closed differ only by the word "open" on those four tags.
	if strings.ReplaceAll(open, "<details open>", "<details>") != closed {
		t.Error("OpenTables changed more than the <details> tags")
	}
	// The feature name that spells the tag is escaped everywhere it is drawn.
	if strings.Count(open, "<details") != 4 {
		t.Errorf("%d <details tags on the page, want exactly the 4 tables", strings.Count(open, "<details"))
	}
	if !strings.Contains(open, "&lt;details&gt;") {
		t.Error("the feature name is not on the page, escaped")
	}
	// The caller's sections are not changed.
	if strings.Contains(string(secs[0].Body), "<details open>") {
		t.Error("Page rewrote the caller's Body")
	}
}

// A negative split gain must not push a panel's share past 100%.
func TestSplitMapNegativeGain(t *testing.T) {
	m, X := negativeGainModel(t)
	out, err := SplitMap(m, X[0], SplitMapOptions{Label: "model"})
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	wellFormed(t, s)
	if ps := panels(s); len(ps) != 1 {
		t.Fatalf("%d panels, want 1 (age)", len(ps))
	}
	for _, want := range []string{"age \u00b7 100.0% of the model&#39;s gain", `<td>age</td><td class="n">`} {
		if !strings.Contains(s, want) {
			t.Errorf("output lacks %q", want)
		}
	}
	if !strings.Contains(s, `</td><td class="n">100.0%</td>`) {
		t.Errorf("age's table share is not 100.0%%:\n%s", s)
	}
}
