package grove

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"slices"
	"strings"
	"testing"
)

// genWhy is a binary problem with the feature shapes the why-tools must
// handle: an integer feature (x0, which carries most of the signal), a
// continuous one (x1), one missing 20% of the time (x2), pure noise (x3) and a
// constant (x4) that no tree can split on.
func genWhy(n int, seed int64) ([][]float64, []float64) {
	rng := rand.New(rand.NewSource(seed))
	X := make([][]float64, n)
	y := make([]float64, n)
	for i := range X {
		x0 := float64(rng.Intn(100))
		x1 := rng.Float64() * 10
		x2 := rng.Float64()
		lbl := 0.0
		if x0 > 60 || (x0 > 30 && x1 > 6) || x2 > 0.9 {
			lbl = 1
		}
		if rng.Float64() < 0.05 {
			lbl = 1 - lbl
		}
		if rng.Float64() < 0.2 {
			x2 = math.NaN()
		}
		X[i], y[i] = []float64{x0, x1, x2, rng.Float64(), 7}, lbl
	}
	return X, y
}

type namedModel struct {
	name string
	m    *Model
	X    [][]float64
}

// whyModels trains one model of each objective for the property tests.
func whyModels(t *testing.T) []namedModel {
	t.Helper()
	Xb, yb := genWhy(1500, 11)
	bm, err := Fit(Xb, yb, Params{Objective: Binary, Rounds: 40, MaxDepth: 4})
	if err != nil {
		t.Fatal(err)
	}
	Xm, ym := gen3(1500, 12)
	mm, err := Fit(Xm, ym, Params{Objective: Multiclass, NumClass: 3, Rounds: 25, MaxDepth: 3})
	if err != nil {
		t.Fatal(err)
	}
	Xr, yr := genWhy(1500, 13)
	for i := range yr {
		yr[i] = Xr[i][0]/10 + yr[i]
	}
	rm, err := Fit(Xr, yr, Params{Objective: Regression, Rounds: 30, MaxDepth: 3})
	if err != nil {
		t.Fatal(err)
	}
	return []namedModel{{"binary", bm, Xb}, {"multiclass", mm, Xm}, {"regression", rm, Xr}}
}

// thresholds lists every split threshold on feature f, sorted and unique.
func thresholds(m *Model, f int) []float64 {
	var ts []float64
	for _, round := range m.Rounds {
		for c := range round {
			for _, n := range round[c].Nodes {
				if !n.Leaf && n.Feature == f {
					ts = append(ts, n.Threshold)
				}
			}
		}
	}
	slices.Sort(ts)
	return slices.Compact(ts)
}

func with(x []float64, f int, v float64) []float64 {
	c := slices.Clone(x)
	c[f] = v
	return c
}

// TestSweepIsExact probes every regime at points other than the one Sweep
// scored it at, using the production scoring path, and checks the regimes
// tile the line with no two neighbours alike.
func TestSweepIsExact(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	probes := 0
	for _, nm := range whyModels(t) {
		m := nm.m
		for k := 0; k < 25; k++ {
			x := nm.X[rng.Intn(len(nm.X))]
			for f := 0; f < m.NumFeature; f++ {
				s, err := m.Sweep(x, f, 0)
				if err != nil {
					t.Fatal(err)
				}
				if !s.Regimes[s.Current].Contains(x[f]) {
					t.Fatalf("%s f%d: current regime %+v does not hold %g", nm.name, f, s.Regimes[s.Current], x[f])
				}
				var line []Regime
				for _, r := range s.Regimes {
					if !r.Missing {
						line = append(line, r)
					}
				}
				if !math.IsInf(line[0].Lo, -1) || !math.IsInf(line[len(line)-1].Hi, 1) {
					t.Fatalf("%s f%d: regimes do not cover the line", nm.name, f)
				}
				for i, r := range line {
					if !math.IsInf(r.Lo, -1) && r.Contains(r.Lo) {
						t.Fatalf("%s f%d: regime (%g,%g] claims its open end", nm.name, f, r.Lo, r.Hi)
					}
					if i > 0 && (line[i-1].Hi != r.Lo || slices.Equal(line[i-1].Raw, r.Raw)) {
						t.Fatalf("%s f%d: regimes %d and %d not contiguous or not merged", nm.name, f, i-1, i)
					}
					var pts []float64
					if !math.IsInf(r.Hi, 1) {
						pts = append(pts, r.Hi)
					}
					switch {
					case !math.IsInf(r.Lo, -1) && !math.IsInf(r.Hi, 1):
						pts = append(pts, math.Nextafter(r.Lo, math.Inf(1)), r.Lo+(r.Hi-r.Lo)*rng.Float64())
					case math.IsInf(r.Lo, -1) && !math.IsInf(r.Hi, 1):
						pts = append(pts, r.Hi-1e3*rng.Float64(), math.Inf(-1))
					case !math.IsInf(r.Lo, -1):
						pts = append(pts, math.Nextafter(r.Lo, math.Inf(1)), r.Lo+1e3*rng.Float64(), math.Inf(1))
					default:
						pts = append(pts, 0, -1e9, 1e9)
					}
					for _, v := range pts {
						if !r.Contains(v) {
							continue // a random point that rounded onto Lo
						}
						if got := m.rawScores(with(x, f, v)); !slices.Equal(got, r.Raw) {
							t.Fatalf("%s f%d: at %g raw %v, regime (%g,%g] says %v", nm.name, f, v, got, r.Lo, r.Hi, r.Raw)
						}
						probes++
					}
				}
				for _, r := range s.Regimes {
					if r.Missing && !slices.Equal(m.rawScores(with(x, f, math.NaN())), r.Raw) {
						t.Fatalf("%s f%d: missing regime wrong", nm.name, f)
					}
				}
			}
		}
	}
	t.Logf("%d probes agree with the scoring path", probes)
}

// TestFlipsAgainstBruteForce finds each feature's nearest class change by
// scoring every threshold directly, without Sweep, and compares.
func TestFlipsAgainstBruteForce(t *testing.T) {
	rng := rand.New(rand.NewSource(4))
	checked := 0
	for _, nm := range whyModels(t)[:2] {
		m := nm.m
		for _, cut := range []float64{0, 0.3, 0.8} {
			if cut != 0 && m.NumClass != 1 {
				continue
			}
			pcut := cut
			if pcut == 0 {
				pcut = 0.5
			}
			class := func(x []float64) int { // decided from the probability, not from Margin
				if m.NumClass == 1 {
					if m.Predict(x)[0] >= pcut {
						return 1
					}
					return 0
				}
				return m.PredictClass(x)
			}
			for k := 0; k < 25; k++ {
				x := nm.X[rng.Intn(len(nm.X))]
				margin, err := Margin(cut)
				if err != nil {
					t.Fatal(err)
				}
				if k%3 == 0 { // some inputs with a feature missing, to check Fills
					x = with(x, rng.Intn(m.NumFeature), math.NaN())
				}
				fl, err := m.Flips(x, margin)
				if err != nil {
					t.Fatal(err)
				}
				for _, got := range fl {
					f := got.Feature
					cur := class(x)
					if x[f] != x[f] {
						// every threshold (a regime's upper end) and the open top
						// regime: flips exactly when some Fill holds it
						ts := thresholds(m, f)
						pts := slices.Clone(ts)
						if len(ts) > 0 {
							pts = append(pts, math.Nextafter(ts[len(ts)-1], math.Inf(1)))
						}
						for _, v := range pts {
							in, to := false, -1
							for _, mv := range got.Fills {
								if v > mv.Lo && v <= mv.Hi {
									in, to = true, mv.To
								}
							}
							c := class(with(x, f, v))
							if in && c != to {
								t.Fatalf("%s f%d missing: value %g reaches class %d, Fills says %d", nm.name, f, v, c, to)
							}
							if flips := c != cur; flips != in {
								t.Fatalf("%s f%d missing: value %g flips=%v, Fills %+v", nm.name, f, v, flips, got.Fills)
							}
						}
						if got.Down != nil || got.Up != nil {
							t.Fatalf("%s f%d missing: has Down/Up", nm.name, f)
						}
						checked++
						continue
					}
					if got.Fills != nil {
						t.Fatalf("%s f%d present: has Fills", nm.name, f)
					}
					var down, up *float64
					for _, th := range thresholds(m, f) {
						th := th
						if th < x[f] && class(with(x, f, th)) != cur {
							down = &th // ascending, so the last one is nearest
						}
						if th >= x[f] && up == nil && class(with(x, f, math.Nextafter(th, math.Inf(1)))) != cur {
							up = &th
						}
					}
					if (down == nil) != (got.Down == nil) || (down != nil && *down != got.Down.Hi) {
						t.Fatalf("%s cut %g f%d at %g: brute down %v, Flips %+v", nm.name, cut, f, x[f], down, got.Down)
					}
					if (up == nil) != (got.Up == nil) || (up != nil && *up != got.Up.Lo) {
						t.Fatalf("%s cut %g f%d at %g: brute up %v, Flips %+v", nm.name, cut, f, x[f], up, got.Up)
					}
					if got.Down != nil && class(with(x, f, got.Down.Hi)) != got.Down.To {
						t.Fatalf("%s f%d: Down.To wrong", nm.name, f)
					}
					wantMiss := -1
					if c := class(with(x, f, math.NaN())); c != cur {
						wantMiss = c
					}
					if got.Missing != wantMiss {
						t.Fatalf("%s f%d: missing flips to %d, Flips says %d", nm.name, f, wantMiss, got.Missing)
					}
					checked++
				}
			}
		}
	}
	t.Logf("%d feature flips match brute force", checked)
}

// TestExplainAdditive checks Raw == Bias + sum of deltas on every objective and
// class, and that a feature no tree splits on is never credited.
func TestExplainAdditive(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	for _, nm := range whyModels(t) {
		m := nm.m
		for k := 0; k < 50; k++ {
			x := nm.X[rng.Intn(len(nm.X))]
			for c := 0; c < m.NumClass; c++ {
				e, err := m.Explain(x, c)
				if err != nil {
					t.Fatal(err)
				}
				sum := e.Bias
				for _, ct := range e.Contribs {
					sum += ct.Delta
					if len(thresholds(m, ct.Feature)) == 0 {
						t.Fatalf("%s: credited feature %d that no tree splits on", nm.name, ct.Feature)
					}
				}
				if math.Abs(sum-e.Raw) > 1e-9*max(1, math.Abs(e.Raw)) {
					t.Fatalf("%s class %d: bias+deltas %g != raw %g", nm.name, c, sum, e.Raw)
				}
				if want := m.RawScore(x, c); e.Raw != want {
					t.Fatalf("%s: Explain raw %g != RawScore %g", nm.name, e.Raw, want)
				}
			}
		}
	}
}

// handTree is a one-tree regression model whose explanation is worked out by
// hand below.
func handTree() *Model {
	return &Model{
		Version: modelVersion, Objective: Regression, NumClass: 1, NumFeature: 2, Base: []float64{0.5},
		Rounds: [][]tree{{{Nodes: []node{
			{Feature: 0, Threshold: 1, Left: 1, Right: 2, Cover: 4, MissLearned: true},
			{Leaf: true, Value: 1, Cover: 3},
			{Feature: 1, Threshold: 5, Left: 3, Right: 4, Cover: 1},
			{Leaf: true, Value: 10, Cover: 0.5},
			{Leaf: true, Value: -2, Cover: 0.5},
		}}}},
		Ranges: []Range{{Lo: 0, Hi: 3, Seen: 10}, {Lo: 0, Hi: 9, Seen: 10}},
	}
}

func TestExplainByHand(t *testing.T) {
	// Expected values: node 2 = (10+(-2))/2 = 4; root = (3*1 + 1*4)/4 = 1.75.
	// x = (2, 7) goes right at the root, then right to the -2 leaf:
	// f0 gets 4-1.75 = 2.25, f1 gets -2-4 = -6, bias = 0.5+1.75 = 2.25,
	// raw = 0.5-2 = -1.5 = 2.25+2.25-6.
	e, err := handTree().Explain([]float64{2, 7}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if e.Bias != 2.25 || e.Raw != -1.5 || len(e.Contribs) != 2 ||
		e.Contribs[0].Feature != 1 || e.Contribs[0].Delta != -6 ||
		e.Contribs[1].Feature != 0 || e.Contribs[1].Delta != 2.25 {
		t.Fatalf("got %+v", e)
	}
	// x0 = 0.5 stops at the left leaf: only f0 is read, credited 1-1.75.
	e, _ = handTree().Explain([]float64{0.5, 7}, 0)
	if len(e.Contribs) != 1 || e.Contribs[0].Feature != 0 || e.Contribs[0].Delta != -0.75 {
		t.Fatalf("left path: got %+v", e)
	}
	old := handTree()
	old.Rounds[0][0].Nodes[3].Cover = 0
	if _, err := old.Explain([]float64{2, 7}, 0); !errors.Is(err, ErrNoCover) {
		t.Fatalf("model without covers: err %v, want ErrNoCover", err)
	}
}

func TestAssessByHand(t *testing.T) {
	m := handTree()
	nan := math.NaN()
	cases := []struct {
		name   string
		x      []float64
		want   Status
		issues []int // features named in the issues, in order
	}{
		{"in range, right path", []float64{2, 7}, Determined, nil},
		{"f1 out of range but not read on the left path", []float64{0.5, 99}, Determined, nil},
		{"f1 out of range on the right path", []float64{2, 99}, OutsideScope, []int{1}},
		{"f0 below range", []float64{-1, 7}, OutsideScope, []int{0}},
		{"f0 at the training maximum is in range", []float64{3, 9}, Determined, nil},
		{"f0 at the training minimum is in range", []float64{0, 7}, Determined, nil},
		{"f0 missing where missing was learned", []float64{nan, 7}, Determined, nil},
		{"f1 missing where it never was", []float64{2, nan}, Unresolved, []int{1}},
		{"both kinds: outsideScope wins", []float64{9, nan}, OutsideScope, []int{0, 1}},
		{"short vector", []float64{2}, Unresolved, []int{-1}},
	}
	// f0 missing routes by DefaultLeft (false here), so it reaches node 2.
	for _, c := range cases {
		a, err := m.Assess(c.x)
		if err != nil {
			t.Fatal(err)
		}
		var feats []int
		for _, is := range a.Issues {
			feats = append(feats, is.Feature)
		}
		if a.Status != c.want || !slices.Equal(feats, c.issues) {
			t.Errorf("%s: got %v %+v, want %v on %v", c.name, a.Status, a.Issues, c.want, c.issues)
		}
	}
	m.Ranges = nil
	if _, err := m.Assess([]float64{2, 7}); !errors.Is(err, ErrNoSchema) {
		t.Fatalf("no ranges: err %v, want ErrNoSchema", err)
	}
}

// TestFitRecordsMetadata checks what Fit now stores against the data.
func TestFitRecordsMetadata(t *testing.T) {
	X, y := genWhy(1200, 21)
	m, err := Fit(X, y, Params{Objective: Binary, Rounds: 20, MaxDepth: 4})
	if err != nil {
		t.Fatal(err)
	}
	for f := 0; f < 5; f++ {
		var r Range
		for _, x := range X {
			v := x[f]
			if v != v {
				r.Missing++
				continue
			}
			if r.Seen == 0 || v < r.Lo {
				r.Lo = v
			}
			if r.Seen == 0 || v > r.Hi {
				r.Hi = v
			}
			r.Seen++
		}
		if m.Ranges[f] != r {
			t.Errorf("f%d: range %+v, data says %+v", f, m.Ranges[f], r)
		}
	}
	learned := map[int]bool{}
	for _, round := range m.Rounds {
		for _, n := range round[0].Nodes {
			if n.Cover <= 0 {
				t.Fatal("a node has no cover")
			}
			if n.MissLearned {
				learned[n.Feature] = true
			}
		}
	}
	if !learned[2] || learned[0] || learned[1] || learned[3] {
		t.Errorf("missing learned on features %v; only x2 has missing values", learned)
	}
	if m.Provenance.Rows != 1200 || m.Provenance.TrainRows != 1200 || m.Provenance.DataHash != DataHash(X, y) {
		t.Errorf("provenance %+v", m.Provenance)
	}
	es, _ := Fit(X, y, Params{Objective: Binary, Rounds: 20, EarlyStop: 3, ValFraction: 0.25})
	if es.Provenance.TrainRows != 900 {
		t.Errorf("early stopping: train rows %d, want 900", es.Provenance.TrainRows)
	}
	for f, r := range es.Ranges {
		if r.Seen+r.Missing != 900 {
			t.Errorf("early stopping: f%d range counts %d rows, want the 900 training rows", f, r.Seen+r.Missing)
		}
	}
	// a NaN in a feature training never saw missing is unresolved on any path that reads it
	a, _ := m.Assess([]float64{math.NaN(), 5, 0.5, 0.5, 7})
	if a.Status != Unresolved {
		t.Errorf("x0 missing: %v, want unresolved", a.Status)
	}
	// the constant x4 is never split on, so any value of it is fine
	a, _ = m.Assess(with(X[0], 4, 1e9))
	if a.Status == OutsideScope {
		t.Errorf("unread constant feature flagged: %+v", a.Issues)
	}
	a, _ = m.Assess(with(X[0], 0, 1e9))
	if a.Status != OutsideScope {
		t.Errorf("x0 = 1e9: %v, want outsideScope", a.Status)
	}
}

func TestHashSaveLoad(t *testing.T) {
	X, y := genWhy(600, 31)
	m, _ := Fit(X, y, Params{Objective: Binary, Rounds: 10, Subsample: 0.7})
	m.FeatureNames = []string{"a", "b", "c", "d", "e"}
	sum, err := m.Sum()
	if err != nil {
		t.Fatal(err)
	}
	var b1 bytes.Buffer
	if err := m.Save(&b1); err != nil {
		t.Fatal(err)
	}
	if m.Hash != "" {
		t.Fatal("Save modified the model")
	}
	m2, err := Load(bytes.NewReader(b1.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	if m2.Hash != sum {
		t.Fatalf("saved hash %s, Sum %s", m2.Hash, sum)
	}
	var b2 bytes.Buffer
	m2.Save(&b2)
	if !bytes.Equal(b1.Bytes(), b2.Bytes()) {
		t.Fatal("save, load, save is not byte-identical")
	}
	// change one leaf weight in the file: Load must refuse it
	s := b1.String()
	i := strings.Index(s, `"v": `)
	j := i + 5 + strings.IndexAny(s[i+5:], ",\n}")
	tampered := s[:i+5] + "0.123" + s[j:]
	if _, err := Load(strings.NewReader(tampered)); err == nil || !strings.Contains(err.Error(), "hash mismatch") {
		t.Fatalf("tampered model: err %v", err)
	}
	// a file without a hash (older grove) still loads
	nohash := strings.Replace(s, `"hash": "`+sum+`"`, `"hash": ""`, 1)
	if _, err := Load(strings.NewReader(nohash)); err != nil {
		t.Fatalf("hashless model: %v", err)
	}
	// seeded fits reproduce the hash; a different seed changes it
	again, _ := Fit(X, y, Params{Objective: Binary, Rounds: 10, Subsample: 0.7})
	again.FeatureNames = m.FeatureNames
	other, _ := Fit(X, y, Params{Objective: Binary, Rounds: 10, Subsample: 0.7, Seed: 99})
	other.FeatureNames = m.FeatureNames
	s1, _ := again.Sum()
	s2, _ := other.Sum()
	if s1 != sum || s2 == sum {
		t.Fatalf("seeded sums: same seed %v, other seed differs %v", s1 == sum, s2 != sum)
	}
}

func TestRowHashCanonical(t *testing.T) {
	negZero := math.Copysign(0, -1)
	otherNaN := math.Float64frombits(0x7ff8000000000123)
	if RowHash([]float64{negZero, 1}, 0) != RowHash([]float64{0, 1}, 0) {
		t.Error("-0 and 0 hash differently")
	}
	if RowHash([]float64{otherNaN, 1}, 0) != RowHash([]float64{math.NaN(), 1}, 0) {
		t.Error("two NaN payloads hash differently")
	}
	if RowHash([]float64{1, 2}, 0) == RowHash([]float64{2, 1}, 0) || RowHash([]float64{1}, 0) == RowHash([]float64{1}, 1) {
		t.Error("distinct rows collide")
	}
}

func TestOverlap(t *testing.T) {
	X, y := genWhy(2000, 41)
	m, _ := Fit(X, y, Params{Objective: Binary, Rounds: 5})
	o, err := m.Overlap(X, y)
	if err != nil {
		t.Fatal(err)
	}
	if !o.SameData || o.Exact || o.Sampled < 200 || o.Found != o.Sampled {
		t.Fatalf("training data: %+v", o)
	}
	// same rows, other order: still the training data
	rev := slices.Clone(X)
	ry := slices.Clone(y)
	slices.Reverse(rev)
	slices.Reverse(ry)
	if o, _ := m.Overlap(rev, ry); !o.SameData {
		t.Fatal("reordered training data not recognised")
	}
	X2, y2 := genWhy(2000, 42)
	if o, _ := m.Overlap(X2, y2); o.SameData || o.Found != 0 || o.Sampled < 150 {
		t.Fatalf("fresh data: %+v", o)
	}
	// half training rows, half fresh: the estimate should land near 0.5
	half := append(slices.Clone(X[:1000]), X2[:1000]...)
	hy := append(slices.Clone(y[:1000]), y2[:1000]...)
	o, _ = m.Overlap(half, hy)
	if f := o.Fraction(); f < 0.37 || f > 0.63 {
		t.Fatalf("half overlap estimated at %.3f (%+v)", f, o)
	}
	// a flipped label is a different row
	fy := slices.Clone(y)
	for i := range fy {
		fy[i] = 1 - fy[i]
	}
	if o, _ := m.Overlap(X, fy); o.Found != 0 {
		t.Fatalf("label-flipped rows matched training: %+v", o)
	}
	// a small training set is listed in full, so every row is checked
	sm, _ := Fit(X[:100], y[:100], Params{Objective: Binary, Rounds: 3})
	if o, _ := sm.Overlap(X[:150], y[:150]); !o.Exact || o.Sampled != 150 || o.Found != 100 {
		t.Fatalf("small model: %+v", o)
	}
	mix := append(slices.Clone(X[:100]), X2...)
	my := append(slices.Clone(y[:100]), y2...)
	if o, _ := sm.Overlap(mix, my); !o.Exact || o.Sampled != len(mix) || o.Found != 100 {
		t.Fatalf("small model, mostly fresh rows: %+v", o)
	}
	sm.Provenance = nil
	if _, err := sm.Overlap(X, y); !errors.Is(err, ErrNoProvenance) {
		t.Fatalf("no provenance: %v", err)
	}
}

// TestTuneCutBruteForce compares TuneCut with scoring every candidate margin.
func TestTuneCutBruteForce(t *testing.T) {
	rng := rand.New(rand.NewSource(6))
	metrics := []Metric{{Kind: "f1"}, {Kind: "youden"}, {Kind: "accuracy"},
		{Kind: "cost", FPCost: 5, FNCost: 1}, {Kind: "cost", FPCost: 1, FNCost: 3}, {Kind: "precision", MinPrecision: 0.8}}
	for trial := 0; trial < 200; trial++ {
		n := 1 + rng.Intn(60)
		raw := make([]float64, n)
		y := make([]int, n)
		for i := range raw {
			y[i] = rng.Intn(2)
			raw[i] = math.Round((rng.NormFloat64()+float64(y[i]))*4) / 4 // coarse, so ties are common
		}
		if ones := slices.Max(y) + slices.Min(y); ones == 0 || ones == 2 { // one class: nothing to tune
			for _, mt := range metrics {
				if _, err := TuneCut(raw, y, mt); err == nil {
					t.Fatalf("trial %d %s: labels %v are one class, want an error", trial, mt.Kind, y)
				}
			}
			continue
		}
		cands := slices.Clone(raw)
		slices.Sort(cands)
		cands = slices.Compact(cands)
		cands = append(cands, cands[len(cands)-1]+1) // above everything: nothing positive
		for _, mt := range metrics {
			bestV, bestM, ok := math.Inf(-1), 0.0, false
			for _, c := range cands {
				v, adm := mt.value(ConfusionAt(raw, y, c))
				if adm && (!ok || v >= bestV) { // >= keeps the highest margin among ties
					bestV, bestM, ok = v, c, true
				}
			}
			res, err := TuneCut(raw, y, mt)
			if !ok {
				if err == nil {
					t.Fatalf("trial %d %s: brute force found no admissible cut, TuneCut returned %+v", trial, mt.Kind, res)
				}
				continue
			}
			if err != nil {
				t.Fatalf("trial %d %s: %v", trial, mt.Kind, err)
			}
			v := res.Value
			if mt.Kind == "cost" {
				v = -v
			}
			if v != bestV {
				t.Fatalf("trial %d %s: TuneCut value %g, brute %g", trial, mt.Kind, v, bestV)
			}
			if !(res.MarginLo < res.Margin && res.Margin <= res.MarginHi) {
				t.Fatalf("trial %d %s: margin %g outside (%g,%g]", trial, mt.Kind, res.Margin, res.MarginLo, res.MarginHi)
			}
			if got := ConfusionAt(raw, y, res.Margin); got != res.Confusion || got != ConfusionAt(raw, y, bestM) {
				t.Fatalf("trial %d %s: confusion at margin %+v, reported %+v, brute's best %+v", trial, mt.Kind, got, res.Confusion, ConfusionAt(raw, y, bestM))
			}
		}
	}
	if _, err := TuneCut([]float64{1, 2}, []int{0, 0}, Metric{Kind: "precision", MinPrecision: 0.5}); err == nil {
		t.Fatal("no positives: a precision floor cannot be met, want an error")
	}
}

func TestInfiniteValuesSave(t *testing.T) {
	X, y := genWhy(300, 51)
	X[0][1], X[1][1] = math.Inf(1), math.Inf(-1)
	m, err := Fit(X, y, Params{Objective: Binary, Rounds: 5})
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsInf(m.Ranges[1].Hi, 1) || !math.IsInf(m.Ranges[1].Lo, -1) {
		t.Fatalf("range %+v, want both ends infinite", m.Ranges[1])
	}
	var b bytes.Buffer
	if err := m.Save(&b); err != nil {
		t.Fatalf("save with an infinite training value: %v", err)
	}
	m2, err := Load(&b)
	if err != nil {
		t.Fatal(err)
	}
	if m2.Ranges[1] != m.Ranges[1] || m2.Ranges[0] != m.Ranges[0] {
		t.Fatalf("ranges changed across save/load: %+v vs %+v", m2.Ranges[:2], m.Ranges[:2])
	}
	if a, _ := m2.Assess(with(X[2], 1, math.Inf(1))); a.Status == OutsideScope {
		t.Fatal("+Inf was seen in training, so it is in range")
	}
	for _, p := range []Params{{Gamma: math.Inf(1)}, {LearningRate: math.NaN()}, {Lambda: math.Inf(-1)}} {
		if _, err := Fit(X, y, p); err == nil || !strings.Contains(err.Error(), "must be finite") {
			t.Errorf("params %+v: err %v, want a refusal", p, err)
		}
	}
}

func TestMarginAndCostChecks(t *testing.T) {
	// a tuned margin reproduces its counts even where the probability cannot
	for _, raw := range [][]float64{{20, 20 + 3e-8, 20 + 6e-8}, {40, 41, 42}} {
		y := []int{0, 1, 1}
		res, err := TuneCut(raw, y, Metric{Kind: "accuracy"})
		if err != nil {
			t.Fatal(err)
		}
		if ConfusionAt(raw, y, res.Margin) != res.Confusion || res.Confusion.TP != 2 || res.Confusion.FP != 0 {
			t.Fatalf("raw %v: margin %g gives %+v, reported %+v", raw, res.Margin, ConfusionAt(raw, y, res.Margin), res.Confusion)
		}
	}
	for _, c := range [][2]float64{{math.NaN(), 1}, {math.Inf(1), 1}, {1, math.Inf(1)}} {
		if _, err := TuneCut([]float64{1, 2, 3}, []int{0, 1, 1}, Metric{Kind: "cost", FPCost: c[0], FNCost: c[1]}); err == nil {
			t.Errorf("cost %v accepted", c)
		}
	}
	if _, err := handTree().Sweep([]float64{2, 7}, 0, math.NaN()); err == nil {
		t.Error("NaN margin accepted")
	}
}

func TestMargin(t *testing.T) {
	if m, _ := Margin(0.8); math.Abs(m-math.Log(4)) > 1e-12 {
		t.Errorf("Margin(0.8) = %g, want log 4", m)
	}
	if m, _ := Margin(0); m != 0 {
		t.Errorf("Margin(0) = %g, want 0 (the 0.5 default)", m)
	}
	for _, bad := range []float64{-0.1, 1, 1.5, math.NaN()} {
		if _, err := Margin(bad); err == nil {
			t.Errorf("Margin(%g) accepted", bad)
		}
	}
}

func TestCalibrationByHand(t *testing.T) {
	bins, brier, err := Calibration([]float64{0.05, 0.15, 0.95, 0.92}, []int{0, 1, 1, 1}, 10)
	if err != nil {
		t.Fatal(err)
	}
	if bins[0].N != 1 || bins[0].Observed != 0 || bins[1].N != 1 || bins[1].Observed != 1 ||
		bins[9].N != 2 || math.Abs(bins[9].MeanPred-0.935) > 1e-12 || bins[9].Observed != 1 {
		t.Fatalf("bins %+v", bins)
	}
	want := (0.05*0.05 + 0.85*0.85 + 0.05*0.05 + 0.08*0.08) / 4
	if math.Abs(brier-want) > 1e-12 {
		t.Fatalf("brier %g, want %g", brier, want)
	}
	if b, _, _ := Calibration([]float64{1}, []int{1}, 4); b[3].N != 1 {
		t.Fatal("p = 1 must land in the last band")
	}
	// p*bins rounds down for these (0.29*100 = 28.999...); each belongs to the band starting at p
	for _, p := range []float64{0.29, 0.57, 0.58, 0.07} {
		b, _, _ := Calibration([]float64{p}, []int{1}, 100)
		for i, bin := range b {
			if bin.N == 1 && !(bin.Lo <= p && p < bin.Hi) {
				t.Errorf("p = %g landed in band %d [%g, %g)", p, i, bin.Lo, bin.Hi)
			}
		}
	}
}

// TestMissLearnedMatchesRouting routes every training row down every tree and
// checks MissLearned against whether a row missing that node's feature
// actually reached it. Deep trees on many rows are where a histogram derived
// by subtraction leaves float residue in an empty missing bin.
func TestMissLearnedMatchesRouting(t *testing.T) {
	rng := rand.New(rand.NewSource(77))
	const n, d = 6000, 8
	X := make([][]float64, n)
	y := make([]float64, n)
	for i := range X {
		x := make([]float64, d)
		for f := range x {
			x[f] = math.Round(rng.NormFloat64() * 3) // integers: many ties, few bins
			if f >= 4 && rng.Float64() < 0.02 {
				x[f] = math.NaN()
			}
		}
		if x[0]+x[2] > 1 || (x[5] == x[5] && x[5] > 2) {
			y[i] = 1
		}
		if rng.Float64() < 0.1 { // label noise grows deep, small nodes
			y[i] = 1 - y[i]
		}
		X[i] = x
	}
	wrong, splits := 0, 0
	for _, p := range []Params{
		{Objective: Binary, Rounds: 40, MaxDepth: 8, MinChildWeight: 0.01},
		{Objective: Multiclass, NumClass: 2, Rounds: 20, MaxDepth: 8, MinChildWeight: 0.01},
	} {
		m, err := Fit(X, y, p)
		if err != nil {
			t.Fatal(err)
		}
		for _, round := range m.Rounds {
			for c := range round {
				tr := &round[c]
				reached := make([]bool, len(tr.Nodes)) // a row missing the node's feature got here
				for _, x := range X {
					i := 0
					for !tr.Nodes[i].Leaf {
						nd := &tr.Nodes[i]
						v := x[nd.Feature]
						if v != v {
							reached[i] = true
						}
						if (v == v && v <= nd.Threshold) || (v != v && nd.DefaultLeft) {
							i = nd.Left
						} else {
							i = nd.Right
						}
					}
				}
				for i, nd := range tr.Nodes {
					if nd.Leaf {
						continue
					}
					splits++
					if nd.MissLearned != reached[i] {
						wrong++
					}
				}
			}
		}
	}
	if wrong > 0 {
		t.Fatalf("%d of %d split nodes have MissLearned wrong", wrong, splits)
	}
}

// Fit refuses regression labels that are not finite, and a fit whose scores
// overflow (finite labels near ±1e308), rather than return a model it cannot
// save or serve.
func TestFitRejectsNonFinite(t *testing.T) {
	X := [][]float64{{0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}}
	p := Params{Objective: Regression, Rounds: 3}
	for _, bad := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		y := []float64{1, 2, 3, 4, 5, 6, 7, bad}
		if _, err := Fit(X, y, p); err == nil || !strings.Contains(err.Error(), "must be finite") {
			t.Errorf("label %g: err %v", bad, err)
		}
	}
	huge := []float64{1e308, 1e308, 1e308, 1e308, -1e308, -1e308, -1e308, -1e308}
	if _, err := Fit(X, huge, p); err == nil || !strings.Contains(err.Error(), "overflowed") {
		t.Errorf("overflowing labels: err %v", err)
	}
	if _, err := Fit(X, []float64{1, 2, 3, 4, 5, 6, 7, 8}, p); err != nil {
		t.Errorf("ordinary labels: %v", err)
	}
}

// With every label one class there is no cut to tune: every metric would pick
// an extreme one (everything positive, or nothing) and look like an answer.
func TestTuneCutRefusesOneClass(t *testing.T) {
	raw := []float64{-2, -1, 0, 1, 2}
	for _, y := range [][]int{{0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}} {
		for _, mt := range []Metric{
			{Kind: "f1"}, {Kind: "accuracy"}, {Kind: "youden"},
			{Kind: "cost", FPCost: 1, FNCost: 2}, {Kind: "precision", MinPrecision: 0.9},
		} {
			_, err := TuneCut(raw, y, mt)
			if err == nil || !strings.Contains(err.Error(), "labels are all one class") {
				t.Errorf("%s on labels %v: error %v", mt.Kind, y, err)
			}
		}
	}
	if _, err := TuneCut(raw, []int{0, 0, 0, 0, 1}, Metric{Kind: "f1"}); err != nil {
		t.Errorf("one positive among five: %v", err)
	}
}

// The top interval of TuneCut is (top, +Inf]. Its margin must lie above the
// highest score, but top+1 is top again once |top| reaches 2^53, so the rows
// at the top were counted as positive, against the Confusion it returned.
// Scores like these are unreachable from Fit but a hand-built model has them.
func TestTuneCutTopMarginAtLargeScores(t *testing.T) {
	for _, top := range []float64{1 << 53, 1<<53 + 2, 1 << 60, 1e300, -(1 << 53), -1e300, math.MaxFloat64} {
		// three negatives at the top and one positive below: the best cut is above them all
		raw := []float64{top, top, top, top - math.Abs(top)/2}
		if top == 1<<53 || top == -(1<<53) {
			raw[3] = top - 4
		}
		y := []int{0, 0, 0, 1}
		res, err := TuneCut(raw, y, Metric{Kind: "accuracy"})
		if err != nil {
			t.Fatal(err)
		}
		if res.MarginLo != top || !math.IsInf(res.MarginHi, 1) {
			t.Fatalf("top %g: interval (%g, %g], want the top one", top, res.MarginLo, res.MarginHi)
		}
		if !(res.Margin > top) {
			t.Errorf("top %g: margin %g is not above the top score", top, res.Margin)
		}
		if got := ConfusionAt(raw, y, res.Margin); got != res.Confusion {
			t.Errorf("top %g: ConfusionAt(margin) = %+v, TuneCut says %+v", top, got, res.Confusion)
		}
		// where top+1 already moves the float the margin stays top+1; elsewhere
		// it is the next float up, the nearest margin that is strictly above
		want := top + 1
		if !(want > top) {
			want = math.Nextafter(top, math.Inf(1))
		}
		if res.Margin != want {
			t.Errorf("top %g: margin %g, want %g", top, res.Margin, want)
		}
	}
}

// refSweep is Sweep as it was before it re-walked only the trees that split on
// the swept feature: it scores the whole ensemble at every probe.
func refSweep(m *Model, x []float64, f int, margin float64) *SweepResult {
	ts := m.thresholds(f)
	usesF := len(ts) > 0
	xs := slices.Clone(x)
	at := func(v float64) Regime {
		xs[f] = v
		raw := m.rawScores(xs)
		cls, score := m.decide(raw, margin)
		return Regime{Raw: raw, Class: cls, Score: score}
	}
	res := &SweepResult{Feature: f, Name: m.featureName(f), Value: x[f]}
	lo := math.Inf(-1)
	for i := 0; i <= len(ts); i++ {
		var hi, probe float64
		switch {
		case i < len(ts):
			hi, probe = ts[i], ts[i]
		case len(ts) > 0:
			hi, probe = math.Inf(1), math.Nextafter(ts[len(ts)-1], math.Inf(1))
		default:
			hi = math.Inf(1)
		}
		r := at(probe)
		r.Lo, r.Hi = lo, hi
		if k := len(res.Regimes); k > 0 && slices.Equal(res.Regimes[k-1].Raw, r.Raw) {
			res.Regimes[k-1].Hi = hi
		} else {
			res.Regimes = append(res.Regimes, r)
		}
		lo = hi
	}
	if usesF || x[f] != x[f] {
		r := at(math.NaN())
		r.Missing, r.Lo, r.Hi = true, math.NaN(), math.NaN()
		res.Regimes = append(res.Regimes, r)
	}
	res.Current = slices.IndexFunc(res.Regimes, func(r Regime) bool { return r.Contains(x[f]) })
	return res
}

// sweepBits is every number of a SweepResult by its bits, so two results
// match only when they are identical to the last bit (NaN included).
func sweepBits(s *SweepResult) string {
	var b strings.Builder
	fmt.Fprintf(&b, "f%d %q %x cur %d\n", s.Feature, s.Name, math.Float64bits(s.Value), s.Current)
	for _, r := range s.Regimes {
		fmt.Fprintf(&b, "%x %x %v %d %x", math.Float64bits(r.Lo), math.Float64bits(r.Hi), r.Missing, r.Class, math.Float64bits(r.Score))
		for _, v := range r.Raw {
			fmt.Fprintf(&b, " %x", math.Float64bits(v))
		}
		b.WriteByte('\n')
	}
	return b.String()
}

// Sweep re-walks only the trees that split on the feature but sums every
// tree's value in the original order, so it matches the whole-ensemble pass
// bit for bit, for every objective, margin, feature and input (a missing value
// included).
func TestSweepMatchesWholeEnsembleBitForBit(t *testing.T) {
	rng := rand.New(rand.NewSource(8))
	checked := 0
	for _, nm := range whyModels(t) {
		m := nm.m
		for k := 0; k < 30; k++ {
			x := slices.Clone(nm.X[rng.Intn(len(nm.X))])
			if k%5 == 4 {
				x[rng.Intn(len(x))] = math.NaN()
			}
			for _, margin := range []float64{0, -1.3, 2.5} {
				for f := 0; f < m.NumFeature; f++ {
					got, err := m.Sweep(x, f, margin)
					if err != nil {
						t.Fatal(err)
					}
					if g, w := sweepBits(got), sweepBits(refSweep(m, x, f, margin)); g != w {
						t.Fatalf("%s f%d margin %g x %v:\ngot\n%swant\n%s", nm.name, f, margin, x, g, w)
					}
					checked++
				}
			}
		}
	}
	if checked == 0 {
		t.Fatal("nothing checked")
	}
}

// Flips shares one pass over the trees across its features' sweeps; it still
// refuses what Sweep refuses, and each flip matches a Sweep of that feature.
func TestFlipsSharesSweepBase(t *testing.T) {
	nm := whyModels(t)[0]
	m, x := nm.m, nm.X[3]
	if _, err := m.Flips(x[:2], 0); err == nil {
		t.Error("a short row was accepted")
	}
	if _, err := m.Flips(x, math.NaN()); err == nil {
		t.Error("a NaN margin was accepted")
	}
	fl, err := m.Flips(x, 0.4)
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range fl {
		s, err := m.Sweep(x, f.Feature, 0.4)
		if err != nil {
			t.Fatal(err)
		}
		if g, w := sweepBits(s), sweepBits(refSweep(m, x, f.Feature, 0.4)); g != w {
			t.Fatalf("f%d: Sweep differs from the whole-ensemble pass", f.Feature)
		}
		cur := s.Regimes[s.Current]
		if f.Missing >= 0 && f.Missing == cur.Class {
			t.Errorf("f%d: Missing flip to the current class", f.Feature)
		}
	}
}

// Flips reuses one scorer across features. Each feature's sweep through the
// reused scorer is bit for bit the sweep Sweep gives from a fresh one, in any
// feature order: a probe of one feature must not leave its leaf values or its
// input value behind for the next.
func TestFlipsReusedScorerMatchesFresh(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	checked := 0
	for _, nm := range whyModels(t) {
		m := nm.m
		for k := 0; k < 10; k++ {
			x := slices.Clone(nm.X[rng.Intn(len(nm.X))])
			if k%3 == 2 {
				x[rng.Intn(len(x))] = math.NaN()
			}
			base := m.newSweepBase(x, -1)
			var sc *sweepScorer
			for _, f := range rng.Perm(m.NumFeature) {
				var got *SweepResult
				got, sc = m.sweepFeature(base, f, 0.3, sc)
				want, err := m.Sweep(x, f, 0.3)
				if err != nil {
					t.Fatal(err)
				}
				if g, w := sweepBits(got), sweepBits(want); g != w {
					t.Fatalf("%s f%d x %v: reused scorer\n%swant\n%s", nm.name, f, x, g, w)
				}
				checked++
			}
		}
	}
	if checked == 0 {
		t.Fatal("nothing checked")
	}
}

// A middle interval wider than MaxFloat64 gets a finite margin inside it: the
// plain midpoint lo + (hi-lo)/2 overflows to +Inf there.
func TestTuneCutMiddleMarginWiderThanMaxFloat(t *testing.T) {
	for _, c := range [][2]float64{{-1e308, 1e308}, {-math.MaxFloat64, math.MaxFloat64}, {-1e308, 5e307}} {
		raw, y := []float64{c[0], c[1]}, []int{0, 1}
		res, err := TuneCut(raw, y, Metric{Kind: "accuracy"})
		if err != nil {
			t.Fatal(err)
		}
		if res.MarginLo != c[0] || res.MarginHi != c[1] {
			t.Fatalf("%v: interval (%g, %g], want (%g, %g]", c, res.MarginLo, res.MarginHi, c[0], c[1])
		}
		if !(res.Margin > res.MarginLo && res.Margin <= res.MarginHi) {
			t.Errorf("%v: margin %g is outside (%g, %g]", c, res.Margin, res.MarginLo, res.MarginHi)
		}
		if got := ConfusionAt(raw, y, res.Margin); got != res.Confusion {
			t.Errorf("%v: ConfusionAt(margin) = %+v, TuneCut says %+v", c, got, res.Confusion)
		}
	}
}
