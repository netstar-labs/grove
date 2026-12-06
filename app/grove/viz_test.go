package main

import (
	"encoding/json"
	"encoding/xml"
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// vizPage runs `grove viz` with args and returns the page it wrote to -o.
func vizPage(t *testing.T, args ...string) string {
	t.Helper()
	out := filepath.Join(t.TempDir(), "page.html")
	if err := vizCmd(append(args, "-o", out)); err != nil {
		t.Fatalf("viz %v: %v", args, err)
	}
	b, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestVizPage(t *testing.T) {
	dir, model := whyFixture(t)
	review := filepath.Join(dir, "review.csv")
	base := []string{"-model", model, "-in", review}

	page := vizPage(t, append(base, "-row", "1")...)
	for _, want := range []string{"<svg", "grove: row 1 (fast)", "predicted bad", "What moved this score", "Sweep: ", "log-odds of benign", "cut 0.5", "Table view"} {
		if !strings.Contains(page, want) {
			t.Errorf("page lacks %q", want)
		}
	}
	if strings.Contains(strings.ToLower(page), "<script") {
		t.Error("page has a script")
	}
	if n := strings.Count(page, "<h2>Sweep: "); n != 3 {
		t.Errorf("%d sweeps, want the default 3", n)
	}

	// -feature picks the sweeps, in the order given; -sweeps 0 draws none.
	page = vizPage(t, append(base, "-row", "1", "-feature", "ips, age")...)
	if i, j := strings.Index(page, "<h2>Sweep: ips"), strings.Index(page, "<h2>Sweep: age"); i < 0 || j < i || strings.Count(page, "<h2>Sweep: ") != 2 {
		t.Errorf("-feature ips,age: sweeps at %d, %d", i, j)
	}
	// Each sweep is of this row: its marker shows the row's own value (fast is age 10, ips 40).
	for _, w := range []string{"this row: 40", "this row: 10"} {
		if !strings.Contains(page, w) {
			t.Errorf("sweeps of row 1 lack the marker %q", w)
		}
	}
	page = vizPage(t, append(base, "-row", "1", "-sweeps", "0")...)
	if strings.Contains(page, "<h2>Sweep: ") || !strings.Contains(page, "What moved this score") {
		t.Error("-sweeps 0 should leave only the waterfall")
	}

	// A missing value is drawn, and a row the model has no evidence for still draws.
	page = vizPage(t, append(base, "-source", "gap", "-feature", "ips")...)
	if !strings.Contains(page, "ips = missing") || !strings.Contains(page, ">missing<") {
		t.Error("the missing value is not shown")
	}
	vizPage(t, append(base, "-source", "far")...)

	// -cut and -margin reach the chart and the headline.
	page = vizPage(t, append(base, "-row", "1", "-cut", "0.9")...)
	if !strings.Contains(page, "cut 0.9") {
		t.Error("-cut 0.9 not on the chart")
	}
}

// TestVizAgreesWithWhy: the waterfall draws the contributions why prints, so
// each line of why's attribution must appear in the page, with its value.
func TestVizAgreesWithWhy(t *testing.T) {
	dir, model := whyFixture(t)
	review := filepath.Join(dir, "review.csv")
	for _, row := range []string{"1", "2", "3"} {
		whyOut, err := capture(t, func() error {
			return why([]string{"-model", model, "-in", review, "-row", row, "-top", "50"})
		})
		if err != nil {
			t.Fatal(err)
		}
		page := vizPage(t, "-model", model, "-in", review, "-row", row, "-top", "50")
		re := regexp.MustCompile(`(?m)^\s+([+-]\d+\.\d{4})\s+(\w+) = \S+$`)
		ms := re.FindAllStringSubmatch(whyOut, -1)
		if len(ms) == 0 {
			t.Fatalf("row %s: found no contribution lines in why output:\n%s", row, whyOut)
		}
		for _, m := range ms {
			delta, name := m[1], m[2]
			if !strings.Contains(page, ">"+delta+"</text>") {
				t.Errorf("row %s: why says %s %s, the page has no bar labelled %s", row, name, delta, delta)
			}
			if !strings.Contains(page, name+" = ") {
				t.Errorf("row %s: page lacks feature %s", row, name)
			}
		}
		// The headline is the one why prints.
		head := strings.SplitN(whyOut, "\n", 2)[0] // "row 1 (fast): predicted bad, ..."
		if _, after, ok := strings.Cut(head, ": "); !ok || !strings.Contains(page, after) {
			t.Errorf("row %s: headline %q not in the page", row, head)
		}
	}
}

func TestVizStdoutAndErrors(t *testing.T) {
	dir, model := whyFixture(t)
	review := filepath.Join(dir, "review.csv")
	out, err := capture(t, func() error {
		return vizCmd([]string{"-model", model, "-in", review, "-row", "1", "-o", "-", "-sweeps", "0"})
	})
	if err != nil || !strings.HasPrefix(out, "<!DOCTYPE html>") {
		t.Fatalf("-o - : %v, %.40q", err, out)
	}

	target := filepath.Join(t.TempDir(), "nope.html")
	cases := []struct {
		name string
		args []string
		want string
	}{
		{"no -o", []string{"-model", model, "-in", review, "-row", "1"}, "needs -o"},
		{"no -in", []string{"-model", model, "-row", "1", "-o", target}, "needs -in"},
		{"source without -in", []string{"-model", model, "-source", "fast", "-o", target}, "needs -in"},
		{"all rows", []string{"-model", model, "-in", review, "-o", target}, "exactly one row"},
		{"row out of range", []string{"-model", model, "-in", review, "-row", "9", "-o", target}, "out of range"},
		{"unknown feature", []string{"-model", model, "-in", review, "-row", "1", "-feature", "nope", "-o", target}, `no feature "nope"`},
		{"class on binary", []string{"-model", model, "-in", review, "-row", "1", "-class", "bad", "-o", target}, "multiclass"},
		{"bad -top", []string{"-model", model, "-in", review, "-row", "1", "-top", "0", "-o", target}, "-top"},
		{"bad -sweeps", []string{"-model", model, "-in", review, "-row", "1", "-sweeps", "-1", "-o", target}, "-sweeps"},
		{"bad margin", []string{"-model", model, "-in", review, "-row", "1", "-margin", "x", "-o", target}, "not a number"},
	}
	for _, c := range cases {
		err := vizCmd(c.args)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: error %v, want one containing %q", c.name, err, c.want)
		}
	}
	// No error leaves a file behind.
	if _, err := os.Stat(target); err == nil {
		t.Error("a failed run wrote its output file")
	}
}

// threeClass writes a three-class CSV and a model trained on it.
func threeClass(t *testing.T) (dir, model string) {
	t.Helper()
	dir = t.TempDir()
	rng := rand.New(rand.NewSource(5))
	var b strings.Builder
	b.WriteString("source,a,b,c,state\n")
	for i := 0; i < 900; i++ {
		a, bb, c := rng.Float64()*10, rng.Float64()*10, rng.Float64()
		st := "low"
		switch {
		case a > 6:
			st = "high"
		case bb > 6:
			st = "mid"
		}
		fmt.Fprintf(&b, "r%d,%.3f,%.3f,%.3f,%s\n", i, a, bb, c, st)
	}
	os.WriteFile(filepath.Join(dir, "train.csv"), []byte(b.String()), 0o644)
	os.WriteFile(filepath.Join(dir, "rows.csv"), []byte("source,a,b,c\nx,8,1,0.5\ny,1,8,0.5\nz,1,1,0.5\n"), 0o644)
	model = filepath.Join(dir, "m.json")
	if _, err := capture(t, func() error {
		return train([]string{"-in", filepath.Join(dir, "train.csv"), "-target", "state", "-ignore", "source", "-out", model, "-rounds", "30", "-depth", "3"})
	}); err != nil {
		t.Fatal(err)
	}
	return dir, model
}

func TestVizMulticlass(t *testing.T) {
	dir, model := threeClass(t)
	rows := filepath.Join(dir, "rows.csv")
	page := vizPage(t, "-model", model, "-in", rows, "-source", "x", "-feature", "a")
	for _, want := range []string{"predicted high", "raw score of high", "P(predicted class)", `class="sw k`} {
		if !strings.Contains(page, want) {
			t.Errorf("page lacks %q", want)
		}
	}
	if strings.Contains(page, "decision cut") || strings.Contains(page, `class="cut"`) {
		t.Error("a multiclass sweep has no single cut to draw")
	}
	// -class explains another class, by name or by index, and says which.
	byName := vizPage(t, "-model", model, "-in", rows, "-source", "x", "-class", "mid", "-sweeps", "0")
	byIdx := vizPage(t, "-model", model, "-in", rows, "-source", "x", "-class", fmt.Sprint(indexOf(t, model, "mid")), "-sweeps", "0")
	if !strings.Contains(byName, "raw score of mid") || byName != byIdx {
		t.Error("-class mid and its index should draw the same page, for the mid score")
	}
	if err := vizCmd([]string{"-model", model, "-in", rows, "-row", "1", "-class", "nope", "-o", filepath.Join(dir, "x.html")}); err == nil || !strings.Contains(err.Error(), "-class") {
		t.Errorf("-class nope: %v", err)
	}
}

func indexOf(t *testing.T, model, class string) int {
	t.Helper()
	m, err := loadModel(model)
	if err != nil {
		t.Fatal(err)
	}
	for i, c := range m.Classes {
		if c == class {
			return i
		}
	}
	t.Fatalf("no class %q in %v", class, m.Classes)
	return -1
}

func TestVizRegression(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	X := make([][]float64, 500)
	y := make([]float64, 500)
	for i := range X {
		a, b := rng.Float64()*10, rng.Float64()*5
		X[i], y[i] = []float64{a, b}, 3*a-2*b
	}
	m, err := grove.Fit(X, y, grove.Params{Objective: grove.Regression, Rounds: 20, MaxDepth: 3, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	m.FeatureNames = []string{"a", "b"}
	dir := t.TempDir()
	model := filepath.Join(dir, "m.json")
	if err := m.SaveFile(model); err != nil {
		t.Fatal(err)
	}
	rows := filepath.Join(dir, "rows.csv")
	os.WriteFile(rows, []byte("source,a,b\nr,5,1\n"), 0o644)
	page := vizPage(t, "-model", model, "-in", rows, "-row", "1", "-sweeps", "1")
	for _, want := range []string{"predicted value", "Shapley values on the value", "The predicted value as", ">value<"} {
		if !strings.Contains(page, want) {
			t.Errorf("page lacks %q", want)
		}
	}
	if strings.Contains(page, `class="cut"`) {
		t.Error("a regression sweep has no cut")
	}
}

// TestVizHostileHeader: a feature name from an untrusted CSV header is data,
// not markup, on a page that has no script to run it anyway.
func TestVizHostileHeader(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewSource(8))
	hdr := `a<script>alert(1)</script>"&`
	var b strings.Builder
	b.WriteString("source,\"" + strings.ReplaceAll(hdr, `"`, `""`) + "\",b,label\n")
	for i := 0; i < 400; i++ {
		a := rng.Float64() * 10
		lbl := "n"
		if a > 5 {
			lbl = "y"
		}
		fmt.Fprintf(&b, "r%d,%.3f,%.3f,%s\n", i, a, rng.Float64(), lbl)
	}
	train1 := filepath.Join(dir, "t.csv")
	os.WriteFile(train1, []byte(b.String()), 0o644)
	model := filepath.Join(dir, "m.json")
	if _, err := capture(t, func() error {
		return train([]string{"-in", train1, "-target", "label", "-ignore", "source", "-out", model, "-rounds", "10", "-depth", "2"})
	}); err != nil {
		t.Fatal(err)
	}
	page := vizPage(t, "-model", model, "-in", train1, "-row", "1")
	if strings.Contains(page, "<script>") || strings.Contains(page, "alert(1)</script>") {
		t.Error("a header became markup")
	}
	if !strings.Contains(page, "a&lt;script&gt;alert(1)&lt;/script&gt;&#34;&amp;") {
		t.Error("the escaped header is not on the page")
	}
	// The model page draws the name in the bars, the split map and the ranges.
	page = vizPage(t, "-model", model)
	if strings.Contains(page, "<script>") || strings.Contains(page, "alert(1)</script>") {
		t.Error("a header became markup on the model page")
	}
	if n := strings.Count(page, "a&lt;script&gt;alert(1)&lt;/script&gt;&#34;&amp;"); n < 3 {
		t.Errorf("the escaped name is on the model page %d times, want it in the bars, the split map and the ranges", n)
	}
}

// TestVizTreeAndSplits: the page's tree is the round whose leaf moved the raw
// score most, found here independently from the library, and the split map and
// tree can each be turned off or aimed.
func TestVizTreeAndSplits(t *testing.T) {
	dir, model := whyFixture(t)
	review := filepath.Join(dir, "review.csv")
	m, err := loadModel(model)
	if err != nil {
		t.Fatal(err)
	}
	x := []float64{10, 40, 0.5} // review.csv row 1 (fast): age, ips, noise
	best, bestR := -1.0, -1
	for r := range m.Rounds {
		nodes, _ := m.TreeNodes(r, 0)
		p, _ := m.TreePath(r, 0, x)
		if v := math.Abs(nodes[p[len(p)-1]].Value); v > best {
			best, bestR = v, r
		}
	}
	rounds := len(m.Rounds)
	base := []string{"-model", model, "-in", review, "-row", "1", "-sweeps", "0"}

	page := vizPage(t, base...)
	want := fmt.Sprintf("Tree %d of %d: the path this row took", bestR+1, rounds)
	for _, w := range []string{want, "The tree that moved this score most", "Where the model cuts", "not taken: the"} {
		if !strings.Contains(page, w) {
			t.Errorf("page lacks %q", w)
		}
	}
	nodes, _ := m.TreeNodes(bestR, 0)
	p, _ := m.TreePath(bestR, 0, x)
	if leaf := fmt.Sprintf("It adds %+.4f to the", nodes[p[len(p)-1]].Value); !strings.Contains(page, leaf) {
		t.Errorf("page lacks %q", leaf)
	}

	// -tree N picks a round; -tree -1 and -splits 0 leave the section out.
	page = vizPage(t, append(base, "-tree", "2")...)
	if !strings.Contains(page, fmt.Sprintf("Tree 2 of %d: ", rounds)) || !strings.Contains(page, "The tree you chose") {
		t.Error("-tree 2 did not draw round 2")
	}
	page = vizPage(t, append(base, "-tree", "-1")...)
	if strings.Contains(page, "Tree ") && strings.Contains(page, "the path this row took") {
		t.Error("-tree -1 still drew a tree")
	}
	page = vizPage(t, append(base, "-splits", "0")...)
	if strings.Contains(page, "Where the model cuts") {
		t.Error("-splits 0 still drew the split map")
	}
	page = vizPage(t, append(base, "-splits", "1")...)
	if n := strings.Count(page, `data-feature="`); n != 1 {
		t.Errorf("-splits 1 drew %d panels", n)
	}
	for _, bad := range [][]string{{"-tree", fmt.Sprint(rounds + 1)}, {"-tree", "-2"}, {"-splits", "-1"}} {
		if err := vizCmd(append(append([]string(nil), base...), append(bad, "-o", filepath.Join(dir, "x.html"))...)); err == nil {
			t.Errorf("%v: no error", bad)
		}
	}
}

// TestVizTreeMulticlass draws the tree of the class being explained.
func TestVizTreeMulticlass(t *testing.T) {
	dir, model := threeClass(t)
	rows := filepath.Join(dir, "rows.csv")
	m, _ := loadModel(model)
	k := indexOf(t, model, "mid")
	page := vizPage(t, "-model", model, "-in", rows, "-source", "x", "-class", "mid", "-sweeps", "0", "-tree", "1")
	nodes, _ := m.TreeNodes(0, k)
	p, _ := m.TreePath(0, k, []float64{8, 1, 0.5})
	if leaf := fmt.Sprintf("It adds %+.4f to the raw score of mid", nodes[p[len(p)-1]].Value); !strings.Contains(page, leaf) {
		t.Errorf("the tree should be the mid class's: want %q", leaf)
	}
}

// TestVizExamples guards the pages committed in docs/viz/examples: each must be
// sound (every SVG parses, no script, a Content-Security-Policy) and have the
// same sections, in the same order, as a fresh run of the command that made it
// (docs/viz/examples/generate.sh). A change to viz that adds, drops or reorders
// a section fails here until the pages are regenerated. Bytes are not compared:
// float rounding differs across architectures, which can change the last digits
// and, rarely, which tree is the most influential.
// exampleSections lists a page's section headings with the numbers and the
// per-feature sweep names normalised, so a regenerated page compares equal.
func exampleSections(page string) []string {
	var out []string
	for _, m := range regexp.MustCompile(`<h2>([^<]*)</h2>`).FindAllStringSubmatch(page, -1) {
		h := regexp.MustCompile(`^Sweep: .*`).ReplaceAllString(m[1], "Sweep")
		h = regexp.MustCompile(`\d+`).ReplaceAllString(h, "N")
		out = append(out, h)
	}
	return out
}

// readExample reads a committed example page and checks it is sound: no script,
// its Content-Security-Policy, and wantSVGs charts that are well-formed XML.
func readExample(t *testing.T, file string, wantSVGs int) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("..", "..", "docs", "viz", "examples", file))
	if err != nil {
		t.Fatal(err)
	}
	page := string(b)
	if strings.Contains(strings.ToLower(page), "<script") || !strings.Contains(page, "default-src 'none'") {
		t.Errorf("%s: has a script or lacks its Content-Security-Policy", file)
	}
	svgs := regexp.MustCompile(`(?s)<svg.*?</svg>`).FindAllString(page, -1)
	if len(svgs) != wantSVGs {
		t.Errorf("%s: %d charts, want %d", file, len(svgs), wantSVGs)
	}
	for _, s := range svgs {
		dec := xml.NewDecoder(strings.NewReader(s))
		for {
			if _, err := dec.Token(); err != nil {
				if err != io.EOF {
					t.Errorf("%s: an svg is not well-formed: %v", file, err)
				}
				break
			}
		}
	}
	return page
}

func TestVizExamples(t *testing.T) {
	cases := []struct {
		file, data, target, ignore string
		rounds, depth, row         int
		headline                   string
	}{
		{"phishing-row1.html", "phishing", "label", "source,url", 200, 4, 1, "predicted phish"},
		{"loan-row1.html", "loan", "repaid", "", 100, 3, 1, "predicted no"},
		{"sensors-row3.html", "sensors", "state", "", 150, 4, 3, "predicted bearing_wear"},
	}
	for _, c := range cases {
		committed := readExample(t, c.file, 5) // waterfall, two sweeps, split map, tree
		if !strings.Contains(committed, c.headline) {
			t.Errorf("%s: headline lacks %q", c.file, c.headline)
		}

		// A fresh run of the same command.
		dir := datasetDir(c.data)
		model := filepath.Join(t.TempDir(), "m.json")
		targs := []string{"-in", filepath.Join(dir, "train.csv"), "-target", c.target, "-rounds", fmt.Sprint(c.rounds), "-depth", fmt.Sprint(c.depth), "-out", model}
		if c.ignore != "" {
			targs = append(targs, "-ignore", c.ignore)
		}
		run(t, train, targs...)
		fresh := vizPage(t, "-model", model, "-in", filepath.Join(dir, "review.csv"), "-row", fmt.Sprint(c.row), "-sweeps", "2", "-splits", "4")
		if got, want := exampleSections(fresh), exampleSections(committed); !slices.Equal(got, want) {
			t.Errorf("%s is stale: the command now draws sections %v, the committed page has %v; run docs/viz/examples/generate.sh", c.file, got, want)
		}
	}
}

// TestVizTables: -tables opens every table view, and without it none is open.
func TestVizTables(t *testing.T) {
	dir, model := whyFixture(t)
	base := []string{"-model", model, "-in", filepath.Join(dir, "review.csv"), "-row", "1"}
	closed := vizPage(t, base...)
	open := vizPage(t, append(base, "-tables")...)
	charts := strings.Count(closed, "<svg")
	if charts < 5 {
		t.Fatalf("%d charts, want at least 5", charts)
	}
	if n := strings.Count(closed, "<details>"); n != charts || strings.Contains(closed, "<details open>") {
		t.Errorf("default page: %d closed tables for %d charts, or an open one", n, charts)
	}
	if n := strings.Count(open, "<details open>"); n != charts || strings.Contains(open, "<details>") {
		t.Errorf("-tables page: %d open tables for %d charts, or a closed one", n, charts)
	}
	if strings.ReplaceAll(open, "<details open>", "<details>") != closed {
		t.Error("-tables changed more than the tables' open state")
	}
}

// TestVizModelPage: with no -in and no row, viz draws the model itself. What it
// shows is checked against the library, not against the page's own text.
func TestVizModelPage(t *testing.T) {
	_, model := whyFixture(t)
	m, err := grove.LoadFile(model)
	if err != nil {
		t.Fatal(err)
	}
	sum, _ := m.Sum()
	page := vizPage(t, "-model", model)

	// The four sections, in order, and nothing that needs a row.
	last := -1
	for _, h := range []string{"The model", "What the model uses", "Where the model cuts", "What training saw"} {
		i := strings.Index(page, "<h2>"+h+"</h2>")
		if i <= last {
			t.Errorf("section %q at %d, after %d", h, i, last)
		}
		last = i
	}
	for _, no := range []string{"What moved this score", "Sweep: ", "this row", "Tree ", "<script"} {
		if strings.Contains(page, no) {
			t.Errorf("a model page contains %q", no)
		}
	}
	if !strings.Contains(page, "grove: model "+sum[:12]) || !strings.Contains(page, sum+" (verified)") {
		t.Error("the page does not carry the model's hash")
	}

	// The bars are the model's gain importance, largest first.
	imp := m.Importance()
	var want []float64
	for _, g := range imp {
		if g > 0 {
			want = append(want, g)
		}
	}
	slices.SortFunc(want, func(a, b float64) int { return -cmpFloat(a, b) })
	var got []float64
	for _, mt := range regexp.MustCompile(`class="bar one"[^>]*data-gain="([^"]+)"`).FindAllStringSubmatch(page, -1) {
		var g float64
		if _, err := fmt.Sscan(mt[1], &g); err != nil {
			t.Fatal(err)
		}
		got = append(got, g)
	}
	if !slices.Equal(got, want) {
		t.Errorf("bar gains %v, the model's importances are %v", got, want)
	}
	if strings.Contains(page, "Never split on") {
		t.Error("every feature of this model is split on, yet the page names unused ones")
	}

	// -top folds, -splits 0 drops the split map, -tables opens the tables.
	if p := vizPage(t, "-model", model, "-top", "1"); !strings.Contains(p, "2 other features") || strings.Count(p, `class="bar one"`) != 2 {
		t.Error("-top 1 should leave one bar and one folded bar of the other two features")
	}
	p := vizPage(t, "-model", model, "-splits", "0")
	if strings.Contains(p, "Where the model cuts") || !strings.Contains(p, "What training saw") {
		t.Error("-splits 0 should drop only the split map")
	}
	if n := strings.Count(page, "of the model&#39;s gain"); n != 3 {
		t.Errorf("the default draws %d split-map panels, want the model's 3 features", n)
	}
	if p := vizPage(t, "-model", model, "-splits", "1"); strings.Count(p, "of the model&#39;s gain") != 1 {
		t.Error("-splits 1 should draw one panel")
	}
	p = vizPage(t, "-model", model, "-tables")
	if n := strings.Count(p, "<details open>"); n != 2 || strings.Contains(p, "<details>") {
		t.Errorf("-tables: %d open tables, want the importance and the split map open and none closed", n)
	}

	// Flags that describe a row are refused, by name, rather than ignored.
	target := filepath.Join(t.TempDir(), "nope.html")
	for _, c := range [][]string{{"-feature", "age"}, {"-sweeps", "2"}, {"-tree", "3"}, {"-class", "x"}, {"-cut", "0.4"}, {"-margin", "0.1"}} {
		err := vizCmd(append([]string{"-model", model, "-o", target}, c...))
		if err == nil || !strings.Contains(err.Error(), c[0]) || !strings.Contains(err.Error(), "one row") {
			t.Errorf("%v: error %v", c, err)
		}
	}
	if _, err := os.Stat(target); err == nil {
		t.Error("a refused run wrote its output file")
	}
	if err := vizCmd([]string{"-model", filepath.Join(t.TempDir(), "absent.json"), "-o", target}); err == nil {
		t.Error("a missing model file: no error")
	}
}

func cmpFloat(a, b float64) int {
	switch {
	case a < b:
		return -1
	case a > b:
		return 1
	}
	return 0
}

// TestVizModelPageOldModel: a model saved before the file recorded provenance,
// ranges and a hash is drawn with what it has, and says what it lacks.
func TestVizModelPageOldModel(t *testing.T) {
	_, model := whyFixture(t)
	b, err := os.ReadFile(model)
	if err != nil {
		t.Fatal(err)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		t.Fatal(err)
	}
	for _, k := range []string{"hash", "ranges", "provenance"} {
		if _, ok := raw[k]; !ok {
			t.Fatalf("the model file has no %q to remove", k)
		}
		delete(raw, k)
	}
	b, _ = json.Marshal(raw)
	old := filepath.Join(t.TempDir(), "old.json")
	if err := os.WriteFile(old, b, 0o644); err != nil {
		t.Fatal(err)
	}
	page := vizPage(t, "-model", old)
	for _, want := range []string{"(computed; the file stores none)", "not recorded (the model was saved by an older version)", "What the model uses"} {
		if !strings.Contains(page, want) {
			t.Errorf("page lacks %q", want)
		}
	}
	if strings.Contains(page, "What training saw") || strings.Contains(page, "(verified)") {
		t.Error("the page claims what the file does not hold")
	}
}

// TestVizModelPageUnusedFeature: a feature the model never splits on gets no
// bar, is named under the chart, and is still in the table with zero gain.
func TestVizModelPageUnusedFeature(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewSource(4))
	var b strings.Builder
	b.WriteString("a,flat,label\n")
	for i := 0; i < 400; i++ {
		a := rng.Float64() * 10
		lbl := "n"
		if a > 5 {
			lbl = "y"
		}
		fmt.Fprintf(&b, "%.3f,7,%s\n", a, lbl)
	}
	data := filepath.Join(dir, "d.csv")
	os.WriteFile(data, []byte(b.String()), 0o644)
	model := filepath.Join(dir, "m.json")
	if _, err := capture(t, func() error {
		return train([]string{"-in", data, "-target", "label", "-out", model, "-rounds", "10", "-depth", "2"})
	}); err != nil {
		t.Fatal(err)
	}
	page := vizPage(t, "-model", model)
	if !strings.Contains(page, "Never split on (no bar): flat.") || strings.Count(page, `class="bar one"`) != 1 {
		t.Error("the unused feature should be named and have no bar")
	}
	if !strings.Contains(page, `<tr><td>flat</td><td class="n">0</td><td class="n">0.00%</td><td class="n">0</td></tr>`) {
		t.Error("the table lacks the unused feature at zero")
	}
}

// TestVizModelExample: the committed model page is sound, and a fresh run of
// the command in generate.sh draws the same sections.
func TestVizModelExample(t *testing.T) {
	committed := readExample(t, "phishing-model.html", 2) // importance, split map
	dir := datasetDir("phishing")
	model := filepath.Join(t.TempDir(), "m.json")
	run(t, train, "-in", filepath.Join(dir, "train.csv"), "-target", "label", "-ignore", "source,url", "-rounds", "200", "-depth", "4", "-out", model)
	fresh := vizPage(t, "-model", model, "-splits", "4")
	if got, want := exampleSections(fresh), exampleSections(committed); !slices.Equal(got, want) {
		t.Errorf("phishing-model.html is stale: the command now draws sections %v, the committed page has %v; run docs/viz/examples/generate.sh", got, want)
	}
	for _, want := range []string{"200 (200 rounds × 1 class)", "(verified)", "domain_age_days"} {
		if !strings.Contains(committed, want) {
			t.Errorf("phishing-model.html lacks %q", want)
		}
	}
}
