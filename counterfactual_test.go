package grove

import (
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"slices"
	"sort"
	"testing"
	"time"
)

// bruteCF is Counterfactuals by exhaustion: every candidate value of every
// feature (each threshold, just above each threshold, and the ends of the
// allowed range: every cell's nearest corner is one of them), alone and in
// every pair, scored by the whole ensemble through rawScores. It shares no
// code with the search but decide and Assess.
func bruteCF(m *Model, x []float64, o CounterfactualOptions) []Counterfactual {
	nmax, maxF := o.N, o.MaxFeatures
	if nmax == 0 {
		nmax = 5
	}
	if maxF == 0 {
		maxF = 2
	}
	cur, _ := m.decide(m.rawScores(x), o.Margin)
	type cand struct{ v, cost float64 }
	cands := make([][]cand, m.NumFeature)
	for f := 0; f < m.NumFeature; f++ {
		r := o.Rules[f]
		rg := m.Ranges[f]
		if r.Fixed || x[f] != x[f] || rg.Seen == 0 {
			continue
		}
		var vals []float64
		for _, round := range m.Rounds {
			for _, t := range round {
				for _, nd := range t.Nodes {
					if !nd.Leaf && nd.Feature == f {
						vals = append(vals, nd.Threshold, math.Nextafter(nd.Threshold, math.Inf(1)))
					}
				}
			}
		}
		if len(vals) == 0 {
			continue
		}
		lo, hi := rg.Lo, rg.Hi
		if r.Min != nil {
			lo = max(lo, *r.Min)
		}
		if r.Max != nil {
			hi = min(hi, *r.Max)
		}
		vals = append(vals, lo, hi)
		scale, w := 1.0, r.Weight
		if rg.Hi > rg.Lo {
			scale = rg.Hi - rg.Lo
		}
		if w == 0 {
			w = 1
		}
		for _, v := range vals {
			if v < lo || v > hi || v == x[f] || (r.Dir > 0 && v < x[f]) || (r.Dir < 0 && v > x[f]) {
				continue
			}
			cands[f] = append(cands[f], cand{v, w * math.Abs(v-x[f]) / scale})
		}
	}
	xs := slices.Clone(x)
	try := func() (bool, int, float64) {
		cls, score := m.decide(m.rawScores(xs), o.Margin)
		ok := cls != cur
		if o.Target != nil {
			ok = cls == *o.Target
		}
		if !ok {
			return false, 0, 0
		}
		if a, _ := m.Assess(xs); a.Status != Determined && !o.AllowUndetermined {
			return false, 0, 0
		}
		return true, cls, score
	}
	var out []Counterfactual
	single := make([]float64, m.NumFeature)
	for f := range cands {
		single[f] = math.Inf(1)
		var best *Counterfactual
		for _, c := range cands[f] {
			xs[f] = c.v
			if ok, cls, score := try(); ok && (best == nil || c.cost < best.Cost) {
				best = &Counterfactual{Changes: []Change{{Feature: f, To: c.v}}, Class: cls, Score: score, Cost: c.cost}
			}
		}
		xs[f] = x[f]
		if best != nil {
			single[f] = best.Cost
			out = append(out, *best)
		}
	}
	if maxF == 2 {
		for f := range cands {
			for g := f + 1; g < len(cands); g++ {
				var best *Counterfactual
				for _, a := range cands[f] {
					for _, b := range cands[g] {
						xs[f], xs[g] = a.v, b.v
						if ok, cls, score := try(); ok && (best == nil || a.cost+b.cost < best.Cost) {
							best = &Counterfactual{Changes: []Change{{Feature: f, To: a.v}, {Feature: g, To: b.v}}, Class: cls, Score: score, Cost: a.cost + b.cost}
						}
					}
				}
				xs[f], xs[g] = x[f], x[g]
				if best != nil && best.Cost < min(single[f], single[g]) {
					out = append(out, *best)
				}
			}
		}
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].Cost < out[j].Cost })
	if len(out) > nmax {
		out = out[:nmax]
	}
	return out
}

func near(a, b float64) bool { return math.Abs(a-b) <= 1e-12*max(1, math.Abs(a), math.Abs(b)) }

// checkCF compares the search with exhaustion: the same costs, in order, and
// each answer verified on its own: the changed input reaches the class, has
// the status, costs what it says, and each To lies in its (Lo, Hi].
func checkCF(t *testing.T, tag string, m *Model, x []float64, o CounterfactualOptions) *CounterfactualResult {
	t.Helper()
	got, err := m.Counterfactuals(x, o)
	if err != nil {
		t.Fatalf("%s: %v", tag, err)
	}
	want := bruteCF(m, x, o)
	if !got.Complete {
		t.Fatalf("%s: search incomplete after %d", tag, got.Evaluated)
	}
	if len(got.Found) != len(want) {
		t.Fatalf("%s: %d answers, exhaustion %d\n got %+v\nwant %+v", tag, len(got.Found), len(want), got.Found, want)
	}
	for i, cf := range got.Found {
		if !near(cf.Cost, want[i].Cost) {
			t.Fatalf("%s answer %d: cost %v, exhaustion %v\n got %+v\nwant %+v", tag, i, cf.Cost, want[i].Cost, got.Found, want)
		}
		xs := slices.Clone(x)
		cost := 0.0
		for _, ch := range cf.Changes {
			if ch.From != x[ch.Feature] || !(ch.To > ch.Lo && ch.To <= ch.Hi) {
				t.Fatalf("%s answer %d: change %+v", tag, i, ch)
			}
			xs[ch.Feature] = ch.To
			rg, w := m.Ranges[ch.Feature], o.Rules[ch.Feature].Weight
			if w == 0 {
				w = 1
			}
			scale := 1.0
			if rg.Hi > rg.Lo {
				scale = rg.Hi - rg.Lo
			}
			cost += w * math.Abs(ch.To-ch.From) / scale
			if ch.To < rg.Lo || ch.To > rg.Hi {
				t.Fatalf("%s answer %d: %g outside the training range", tag, i, ch.To)
			}
			r := o.Rules[ch.Feature]
			if r.Fixed || (r.Min != nil && ch.To < *r.Min) || (r.Max != nil && ch.To > *r.Max) ||
				(r.Dir > 0 && ch.To < ch.From) || (r.Dir < 0 && ch.To > ch.From) {
				t.Fatalf("%s answer %d: change %+v breaks rule %+v", tag, i, ch, r)
			}
		}
		cls, score := m.decide(m.rawScores(xs), o.Margin)
		a, _ := m.Assess(xs)
		if cls != cf.Class || score != cf.Score || a.Status != cf.Status || !near(cost, cf.Cost) || cls == got.Class {
			t.Fatalf("%s answer %d: %+v; rescored class %d score %v status %v cost %v", tag, i, cf, cls, score, a.Status, cost)
		}
		if o.Target != nil && cls != *o.Target {
			t.Fatalf("%s answer %d: class %d, target %d", tag, i, cls, *o.Target)
		}
	}
	return got
}

// cfData has an interaction: class 1 needs x0 and x1 both high, so a row low
// on both needs two changes. For three classes, x2 high is class 2. x3 is
// weak, x4 and x5 noise; x1 is missing in 5% of rows, x2 never.
func cfData(n int, seed int64, classes int) ([][]float64, []float64) {
	rng := rand.New(rand.NewSource(seed))
	X, y := make([][]float64, n), make([]float64, n)
	for i := range X {
		x := []float64{rng.Float64(), rng.Float64(), rng.Float64(), rng.Float64(), rng.Float64(), rng.Float64()}
		c := 0.0
		if x[0]+0.1*x[3] > 0.6 && x[1] > 0.5 && rng.Float64() > 0.05 {
			c = 1
		}
		if classes == 3 && x[2] > 0.75 && c == 0 {
			c = 2
		}
		if rng.Float64() < 0.05 {
			x[1] = math.NaN()
		}
		X[i], y[i] = x, c
	}
	return X, y
}

func TestCounterfactualsMatchExhaustion(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	f64 := func(v float64) *float64 { return &v }
	for _, obj := range []struct {
		p       Params
		classes int
	}{
		{Params{Objective: Binary, Rounds: 20, MaxDepth: 3, MaxBins: 16}, 2},
		{Params{Objective: Multiclass, NumClass: 3, Rounds: 12, MaxDepth: 3, MaxBins: 16}, 3},
	} {
		X, y := cfData(2000, 1, obj.classes)
		m, err := Fit(X, y, obj.p)
		if err != nil {
			t.Fatal(err)
		}
		probe, _ := cfData(150, 2, obj.classes)
		var pairs, full, outside, rejected int
		for i, x := range probe {
			switch {
			case i%4 == 0: // low on both: needs a pair
				x[0], x[1] = 0.1+0.3*rng.Float64(), 0.1+0.3*rng.Float64()
			case i%9 == 1: // outside the training range: the answer must come back inside
				x[0] = 1.2 + rng.Float64()
				if i%4 == 3 {
					x[0] = -0.2 - rng.Float64() // below it
				}
				outside++
			case i%7 == 2: // missing where training never was: paths through x2 are unresolved
				x[2] = math.NaN()
			}
			o := CounterfactualOptions{N: 1 + rng.Intn(3)}
			switch i % 6 {
			case 1:
				o.Margin = rng.NormFloat64()
			case 2:
				o.Rules = map[int]FeatureRule{0: {Fixed: true}, 2: {Weight: 3}}
			case 3:
				o.Rules = map[int]FeatureRule{1: {Dir: 1}, 0: {Dir: -1, Min: f64(0.2)}, 3: {Max: f64(0.5)}}
			case 4: // tight bounds around the value
				o.Rules = map[int]FeatureRule{0: {Min: f64(x[0] - 0.15), Max: f64(x[0] + 0.15)}}
				if x[1] == x[1] {
					o.Rules[1] = FeatureRule{Min: f64(x[1] - 0.2), Max: f64(x[1] + 0.25)}
				}
			case 5:
				o.N = 6
				if x[0] > 0.3 { // a ceiling below the value: x0 must come down to it
					o.Rules = map[int]FeatureRule{0: {Max: f64(x[0] - 0.2)}}
				}
			}
			if (x[0] > 1.1 || x[0] < -0.1) && i%2 == 1 { // bounds beyond the training range: the range still holds
				o.Rules = map[int]FeatureRule{0: {Min: f64(-10), Max: f64(10)}}
			}
			if i%10 == 3 {
				o.MaxFeatures = 1
			}
			if obj.classes == 3 && i%4 == 1 {
				cur, _ := m.decide(m.rawScores(x), o.Margin)
				tgt := (cur + 1 + rng.Intn(2)) % 3
				o.Target = &tgt
			}
			res := checkCF(t, obj.p.Objective, m, x, o)
			if len(res.Found) == o.N || (o.N == 0 && len(res.Found) == 5) {
				full++
			}
			for _, cf := range res.Found {
				if len(cf.Changes) == 2 {
					pairs++
				}
			}
			o.AllowUndetermined = true
			loose := checkCF(t, obj.p.Objective+" any status", m, x, o)
			if len(loose.Found) > 0 && (len(res.Found) == 0 || loose.Found[0].Cost < res.Found[0].Cost) {
				rejected++
			}
		}
		// the fixture must exercise what it means to: pairs, a full list (so the
		// bound prunes), inputs outside the range, answers refused for status
		if pairs < 15 || full < 15 || outside == 0 || rejected == 0 {
			t.Errorf("%s fixture: %d pair answers, %d full lists, %d outside, %d with an undetermined answer refused", obj.p.Objective, pairs, full, outside, rejected)
		}
	}
}

// Everything that can land exactly on a boundary does: values on a threshold,
// rule bounds on a threshold, and a margin equal to the full score of a
// candidate, where a sum taken in parts can round to the other side.
func TestCounterfactualOnBoundaries(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	X, y := cfData(2000, 5, 2)
	m, err := Fit(X, y, Params{Objective: Binary, Rounds: 30, MaxDepth: 3, MaxBins: 16})
	if err != nil {
		t.Fatal(err)
	}
	ts := make([][]float64, m.NumFeature)
	for _, round := range m.Rounds {
		for _, nd := range round[0].Nodes {
			if !nd.Leaf {
				ts[nd.Feature] = append(ts[nd.Feature], nd.Threshold)
			}
		}
	}
	pick := func(f int) float64 { return ts[f][rng.Intn(len(ts[f]))] }
	probe, _ := cfData(200, 6, 2)
	for i, x := range probe {
		if x[1] != x[1] {
			x[1] = 0.5
		}
		o := CounterfactualOptions{N: 3}
		switch i % 4 {
		case 0: // values on thresholds
			x[0], x[1] = pick(0), pick(1)
		case 1: // rule bounds on thresholds
			a, b := pick(0), pick(1)
			o.Rules = map[int]FeatureRule{0: {Min: &a}, 1: {Max: &b}}
			if a > x[0] {
				o.Rules[0] = FeatureRule{Max: &a}
			}
		}
		if i%2 == 0 { // the margin is a candidate's exact score
			xs := slices.Clone(x)
			xs[0], xs[1] = pick(0), math.Nextafter(pick(1), 2)
			o.Margin = m.rawScores(xs)[0]
		}
		checkCF(t, "boundary", m, x, o)
	}
}

// Rules that leave a feature no value inside the training range (Min above
// Max, or a bound beyond the range) mean it cannot change, even when its value
// is outside the range and would otherwise be brought back.
func TestCounterfactualEmptyRule(t *testing.T) {
	X, y := cfData(2000, 1, 2)
	m, err := Fit(X, y, Params{Objective: Binary, Rounds: 20, MaxDepth: 3, MaxBins: 16})
	if err != nil {
		t.Fatal(err)
	}
	f64 := func(v float64) *float64 { return &v }
	// the top and bottom of x0's thresholds: a bound past them lands in the
	// same interval as a value outside the range, the case that broke
	top, bottom := math.Inf(-1), math.Inf(1)
	for _, round := range m.Rounds {
		for _, nd := range round[0].Nodes {
			if !nd.Leaf && nd.Feature == 0 {
				top, bottom = max(top, nd.Threshold), min(bottom, nd.Threshold)
			}
		}
	}
	rg := m.Ranges[0]
	rules := []FeatureRule{
		{Min: f64((top + rg.Hi) / 2), Max: f64(0.3)},    // min above max
		{Min: f64(0.7), Max: f64((bottom + rg.Lo) / 2)}, // the same, low end
		{Max: f64(rg.Lo - 0.5)},                         // below the training range
		{Min: f64(rg.Hi + 0.5)},                         // above it
	}
	used, ruled := 0, 0
	for _, x0 := range []float64{2, 1.5, -1, 0.4} {
		for _, x1 := range []float64{0.1, 0.9} {
			for _, loose := range []bool{false, true} {
				for _, r := range rules {
					x := []float64{x0, x1, 0.5, 0.5, 0.5, 0.5}
					o := CounterfactualOptions{N: 6, Rules: map[int]FeatureRule{0: r}, AllowUndetermined: loose}
					res := checkCF(t, "empty rule", m, x, o) // checkCF checks every change against the rule
					ruled += len(res.Found)
					for _, cf := range res.Found {
						for _, ch := range cf.Changes {
							if ch.Feature == 0 {
								t.Errorf("x %v rule %+v: feature 0 changed: %+v", x[:2], r, cf)
							}
						}
					}
					free, _ := m.Counterfactuals(x, CounterfactualOptions{N: 6, AllowUndetermined: loose})
					for _, cf := range free.Found {
						for _, ch := range cf.Changes {
							if ch.Feature == 0 && (ch.From < rg.Lo || ch.From > rg.Hi) {
								used++ // without the rule, x0 comes back into range
							}
						}
					}
				}
			}
		}
	}
	if used == 0 || ruled == 0 {
		t.Errorf("fixture: x0 brought back %d times without the rule, %d answers with it", used, ruled)
	}
}

// A row low on both x0 and x1 cannot reach class 1 by one change; the search
// finds the two together.
func TestCounterfactualNeedsTwo(t *testing.T) {
	X, y := cfData(3000, 3, 2)
	m, err := Fit(X, y, Params{Objective: Binary, Rounds: 40, MaxDepth: 3})
	if err != nil {
		t.Fatal(err)
	}
	x := []float64{0.2, 0.2, 0.5, 0.5, 0.5, 0.5}
	one, _ := m.Counterfactuals(x, CounterfactualOptions{MaxFeatures: 1})
	two, _ := m.Counterfactuals(x, CounterfactualOptions{})
	if len(one.Found) != 0 {
		t.Errorf("one feature should not be enough: %+v", one.Found)
	}
	if len(two.Found) == 0 || len(two.Found[0].Changes) != 2 {
		t.Fatalf("want a two-feature answer, got %+v", two.Found)
	}
	got := map[int]bool{two.Found[0].Changes[0].Feature: true, two.Found[0].Changes[1].Feature: true}
	if !got[0] || !got[1] {
		t.Errorf("the answer should change x0 and x1, got %+v", two.Found[0].Changes)
	}
	for _, ch := range two.Found[0].Changes {
		if ch.To <= 0.45 {
			t.Errorf("%s to %g: class 1 needs it high", ch.Name, ch.To)
		}
	}
}

func TestCounterfactualBudgetAndErrors(t *testing.T) {
	X, y := cfData(800, 4, 2)
	m, _ := Fit(X, y, Params{Objective: Binary, Rounds: 20, MaxDepth: 3})
	x := []float64{0.2, 0.2, 0.5, 0.5, 0.5, 0.5}
	if r, err := m.Counterfactuals(x, CounterfactualOptions{MaxEval: 3}); err != nil || r.Complete || r.Evaluated != 3 {
		t.Errorf("budget 3: %+v %v; want incomplete after 3", r, err)
	}
	full, err := m.Counterfactuals(x, CounterfactualOptions{})
	if err != nil || !full.Complete {
		t.Fatalf("default budget: %+v %v", full, err)
	}
	// any budget: never more work than allowed, and a complete search is the full answer
	for b := 1; b <= full.Evaluated+1; b += 1 + full.Evaluated/200 {
		r, _ := m.Counterfactuals(x, CounterfactualOptions{MaxEval: b})
		if r.Evaluated > b || (r.Complete && fmt.Sprint(r.Found) != fmt.Sprint(full.Found)) {
			t.Fatalf("budget %d: evaluated %d, complete %v, found %+v (full %+v)", b, r.Evaluated, r.Complete, r.Found, full.Found)
		}
	}
	nan := math.NaN()
	for i, o := range []CounterfactualOptions{
		{MaxFeatures: 3}, {N: -1}, {MaxEval: -1}, {Margin: math.NaN()},
		{Rules: map[int]FeatureRule{9: {}}}, {Rules: map[int]FeatureRule{0: {Dir: 2}}},
		{Rules: map[int]FeatureRule{0: {Weight: -1}}}, {Rules: map[int]FeatureRule{0: {Min: &nan}}},
	} {
		if _, err := m.Counterfactuals(x, o); err == nil {
			t.Errorf("options %d accepted: %+v", i, o)
		}
	}
	one := 1
	if _, err := m.Counterfactuals(x, CounterfactualOptions{Target: &one}); err != nil {
		t.Errorf("target 1, another class: %v", err)
	}
	zero := 0
	if _, err := m.Counterfactuals(x, CounterfactualOptions{Target: &zero}); err == nil {
		t.Error("target equal to the current class accepted")
	}
	if _, err := m.Counterfactuals(x[:2], CounterfactualOptions{}); err == nil {
		t.Error("short row accepted")
	}
	// moving an infinite value, or any change whose cost overflows, cannot be
	// ranked: an error, not an empty answer that claims to be complete
	inf := slices.Clone(x)
	inf[0] = math.Inf(1)
	if _, err := m.Counterfactuals(inf, CounterfactualOptions{}); err == nil {
		t.Error("infinite value accepted")
	}
	huge := slices.Clone(x)
	huge[0] = 1e307
	if _, err := m.Counterfactuals(huge, CounterfactualOptions{Rules: map[int]FeatureRule{0: {Weight: 10}}}); err == nil {
		t.Error("overflowing cost accepted")
	}
	if r, err := m.Counterfactuals(huge, CounterfactualOptions{N: 1, AllowUndetermined: true}); err != nil || len(r.Found) == 0 {
		t.Errorf("1e307 at weight 1 has an answer: %+v %v", r, err)
	}
	old := *m
	old.Ranges = nil
	if _, err := old.Counterfactuals(x, CounterfactualOptions{}); err != ErrNoSchema {
		t.Errorf("model without ranges: %v, want ErrNoSchema", err)
	}
	reg, _ := Fit(X, y, Params{Objective: Regression, Rounds: 3})
	if _, err := reg.Counterfactuals(x, CounterfactualOptions{}); err == nil {
		t.Error("regression accepted")
	}
}

// Every cell of a pair's grid equals the full ensemble's raw score at that
// pair of moves, to rounding, on a deeper multiclass model with many
// thresholds per feature.
func TestCounterfactualGrid(t *testing.T) {
	X, y := cfData(3000, 5, 3)
	m, err := Fit(X, y, Params{Objective: Multiclass, NumClass: 3, Rounds: 25, MaxDepth: 5})
	if err != nil {
		t.Fatal(err)
	}
	x := []float64{0.3, 0.4, 0.6, 0.5, 0.5, 0.5}
	s := &cfSearch{m: m, x: x, n: 5, budget: 1 << 40, res: &CounterfactualResult{}}
	s.prepare()
	checked := 0
	for f := 0; f < m.NumFeature; f++ {
		for g := f + 1; g < m.NumFeature; g++ {
			trees := s.involved(f, g)
			grid := s.grid(s.baseWithout(trees), trees, f, g)
			xs := slices.Clone(x)
			for i, a := range s.moves[f] {
				for j, b := range s.moves[g] {
					xs[f], xs[g] = a.to, b.to
					want := m.rawScores(xs)
					for k := range want {
						if got := grid[k][i*len(s.moves[g])+j]; math.Abs(got-want[k]) > 1e-9 {
							t.Fatalf("f%d move %d, f%d move %d, class %d: grid %v, ensemble %v", f, i, g, j, k, got, want[k])
						}
					}
					checked++
				}
			}
		}
	}
	if checked < 5000 {
		t.Errorf("fixture: only %d cells checked", checked)
	}
}

// possible may only rule a pair out when no change within the limit reaches
// the class: checked against every cell, on every probe, at several limits.
func TestCounterfactualPossibleIsSound(t *testing.T) {
	for _, obj := range []struct {
		p       Params
		classes int
	}{
		{Params{Objective: Binary, Rounds: 20, MaxDepth: 3, MaxBins: 16}, 2},
		{Params{Objective: Multiclass, NumClass: 3, Rounds: 12, MaxDepth: 3, MaxBins: 16}, 3},
	} {
		X, y := cfData(2000, 1, obj.classes)
		m, _ := Fit(X, y, obj.p)
		probe, _ := cfData(40, 3, obj.classes)
		ruledOut, reachable := 0, 0
		for _, x := range probe {
			r0 := m.rawScores(x)[0] // margins just either side of the score: the class is close to changing
			for _, margin := range []float64{0, -1, 1, r0 - 0.05, r0 + 0.05} {
				s := &cfSearch{m: m, x: x, opts: CounterfactualOptions{Margin: margin}, n: 5, budget: 1 << 40, res: &CounterfactualResult{}}
				s.cur, _ = m.decide(m.rawScores(x), margin)
				s.prepare()
				for f := 0; f < m.NumFeature; f++ {
					for g := f + 1; g < m.NumFeature; g++ {
						trees := s.involved(f, g)
						base := s.baseWithout(trees)
						for _, limit := range []float64{0.05, 0.2, 0.5, math.Inf(1)} {
							reach := false
							xs := slices.Clone(x)
							for _, a := range s.moves[f] {
								for _, b := range s.moves[g] {
									if a.cost+b.cost >= limit {
										continue
									}
									xs[f], xs[g] = a.to, b.to
									if cls, _ := m.decide(m.rawScores(xs), margin); cls != s.cur {
										reach = true
									}
								}
							}
							ok := s.possible(base, trees, f, g, limit)
							if reach && !ok {
								t.Fatalf("%s f%d f%d limit %g margin %g: reachable, but possible says no", obj.p.Objective, f, g, limit, margin)
							}
							if reach {
								reachable++
							} else if !ok {
								ruledOut++
							}
						}
					}
				}
			}
		}
		t.Logf("%s: %d reachable, %d ruled out", obj.p.Objective, reachable, ruledOut)
		if reachable < 50 || ruledOut < 50 {
			t.Errorf("%s fixture: %d reachable, %d ruled out", obj.p.Objective, reachable, ruledOut)
		}
	}
}

// window is exact at its edge: every move that costs less than a limit lies
// inside the window for that limit, however close its cost is to the limit,
// with and without weights. The pruning test above uses round limits, which no
// move sits just under.
func TestCounterfactualWindowHoldsCheaperMoves(t *testing.T) {
	X, y := cfData(2000, 1, 2)
	m, _ := Fit(X, y, Params{Objective: Binary, Rounds: 20, MaxDepth: 3, MaxBins: 16})
	probe, _ := cfData(40, 3, 2)
	checked := 0
	for _, rules := range []map[int]FeatureRule{nil, {0: {Weight: 3}, 1: {Weight: 0.25}}} {
		for _, x := range probe {
			s := &cfSearch{m: m, x: x, opts: CounterfactualOptions{Rules: rules}, n: 5, budget: 1 << 40, res: &CounterfactualResult{}}
			s.cur, _ = m.decide(m.rawScores(x), 0)
			if err := s.prepare(); err != nil {
				t.Fatal(err)
			}
			for f := range s.moves {
				for _, mv := range s.moves[f] {
					w := s.window(f, math.Nextafter(mv.cost, math.Inf(1)))
					if mv.to < w[0] || mv.to > w[1] {
						t.Fatalf("f%d: move to %v costs %v, outside the window %v for a limit just above it", f, mv.to, mv.cost, w)
					}
					checked++
				}
			}
		}
	}
	if checked < 500 {
		t.Errorf("fixture: %d moves checked", checked)
	}
}

// The bound is the N-th cheapest answer so far, and the list keeps the N
// cheapest, whatever order they arrive in.
func TestCounterfactualKeepsCheapest(t *testing.T) {
	m := handBinary()
	m.Ranges = []Range{{Lo: 0, Hi: 10, Seen: 9}}
	s := &cfSearch{m: m, x: []float64{1}, xs: []float64{1}, n: 3, res: &CounterfactualResult{}}
	for _, c := range []float64{0.5, 0.3, 0.9, 0.4, 0.1} {
		if !math.IsInf(s.bound(), 1) && c >= s.bound() {
			continue // what the search does: anything at or above the bound is not tried
		}
		s.accept(c, 1, 0.5, nil)
	}
	var got []float64
	for _, cf := range s.res.Found {
		got = append(got, cf.Cost)
	}
	if !slices.Equal(got, []float64{0.1, 0.3, 0.4}) || s.bound() != 0.4 {
		t.Errorf("kept %v, bound %v; want [0.1 0.3 0.4] and 0.4", got, s.bound())
	}
}

// leafRange takes a branch exactly when some value in the window goes that
// way: v <= threshold goes left, so a window starting on the threshold still
// reaches the left leaf, and one ending on it does not reach the right.
func TestLeafRangeEdges(t *testing.T) {
	tr := &tree{Nodes: []node{
		{Feature: 0, Threshold: 0.5, Left: 1, Right: 2},
		{Leaf: true, Value: -1},
		{Leaf: true, Value: 2},
	}}
	x := []float64{0.3}
	for _, c := range []struct {
		win    [2]float64
		lo, hi float64
	}{
		{[2]float64{0.5, 1}, -1, 2},  // 0.5 itself goes left
		{[2]float64{0, 0.5}, -1, -1}, // nothing above 0.5
		{[2]float64{0.6, 1}, 2, 2},
		{[2]float64{0.2, 0.7}, -1, 2},
	} {
		lo, hi := leafRange(tr, x, map[int][2]float64{0: c.win})
		if lo != c.lo || hi != c.hi {
			t.Errorf("window %v: leaves [%g, %g], want [%g, %g]", c.win, lo, hi, c.lo, c.hi)
		}
	}
	if lo, hi := leafRange(tr, x, nil); lo != -1 || hi != -1 { // no window: x's own leaf
		t.Errorf("no window: [%g, %g]", lo, hi)
	}
}

// stumpModel is a Binary model of one stump per feature: left of 0.5 is -1,
// right of it 0.1, so a row of ones scores 0.1 per stump and no single change
// to one feature crosses zero.
func stumpModel(n int) *Model {
	m := &Model{Version: modelVersion, Objective: Binary, NumClass: 1, NumFeature: n, Base: []float64{0}}
	m.Ranges = make([]Range, n)
	for f := 0; f < n; f++ {
		m.Ranges[f] = Range{Lo: 0, Hi: 1, Seen: 10}
		m.Rounds = append(m.Rounds, []tree{{Nodes: []node{
			{Feature: f, Threshold: 0.5, Left: 1, Right: 2},
			{Leaf: true, Value: -1}, {Leaf: true, Value: 0.1},
		}}})
	}
	return m
}

// Once the budget is spent the search does no pair work: it does not list and
// sort the pairs of features first. With thousands of features that list is
// millions of entries.
func TestCounterfactualBudgetSpentBuildsNoPairs(t *testing.T) {
	m := stumpModel(4000)
	x := make([]float64, 4000)
	for i := range x {
		x[i] = 1
	}
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	start := time.Now()
	r, err := m.Counterfactuals(x, CounterfactualOptions{MaxFeatures: 2, MaxEval: 1})
	took := time.Since(start)
	runtime.ReadMemStats(&after)
	if err != nil {
		t.Fatal(err)
	}
	if r.Complete || r.Evaluated != 1 || len(r.Found) != 0 {
		t.Errorf("want an incomplete search after one evaluation and no answer, got %+v", r)
	}
	if took > 2*time.Second {
		t.Errorf("took %v", took)
	}
	if a := after.TotalAlloc - before.TotalAlloc; a > 8<<20 {
		t.Errorf("allocated %d MB", a>>20)
	}
}

// Complete means the search ran to the end within MaxEval. A budget equal to
// the work the search needs is enough, and one less is not; neither may
// evaluate more than MaxEval candidates.
func TestCounterfactualCompleteAtBudgetEqualToWork(t *testing.T) {
	X, y := cfData(800, 4, 2)
	fit, _ := Fit(X, y, Params{Objective: Binary, Rounds: 20, MaxDepth: 3})
	for name, c := range map[string]struct {
		m *Model
		x []float64
		o CounterfactualOptions
	}{
		"fitted pairs":  {fit, []float64{0.2, 0.2, 0.5, 0.5, 0.5, 0.5}, CounterfactualOptions{}},
		"fitted single": {fit, []float64{0.2, 0.2, 0.5, 0.5, 0.5, 0.5}, CounterfactualOptions{MaxFeatures: 1}},
		"stumps":        {stumpModel(5), []float64{1, 1, 1, 1, 1}, CounterfactualOptions{}},
		"stumps single": {stumpModel(5), []float64{1, 1, 1, 1, 1}, CounterfactualOptions{MaxFeatures: 1}},
	} {
		full, err := c.m.Counterfactuals(c.x, c.o)
		if err != nil || !full.Complete || full.Evaluated < 2 {
			t.Fatalf("%s: default budget: %+v %v", name, full, err)
		}
		work := full.Evaluated
		at := func(budget int) *CounterfactualResult {
			o := c.o
			o.MaxEval = budget
			r, err := c.m.Counterfactuals(c.x, o)
			if err != nil {
				t.Fatalf("%s: budget %d: %v", name, budget, err)
			}
			if r.Evaluated > budget {
				t.Errorf("%s: budget %d: evaluated %d, over the cap", name, budget, r.Evaluated)
			}
			return r
		}
		if r := at(work); !r.Complete || r.Evaluated != work || fmt.Sprint(r.Found) != fmt.Sprint(full.Found) {
			t.Errorf("%s: budget = work = %d: %+v, want Complete with the full answer", name, work, r)
		}
		if r := at(work - 1); r.Complete {
			t.Errorf("%s: budget %d (work-1): Complete is true", name, work-1)
		}
		if r := at(work * 10); !r.Complete || r.Evaluated != work {
			t.Errorf("%s: budget %d: %+v, want Complete after %d", name, work*10, r, work)
		}
		// every budget: Complete exactly when the budget covers the work
		for b := 1; b <= work+1; b += 1 + work/300 {
			if r := at(b); r.Complete != (b >= work) {
				t.Errorf("%s: budget %d of work %d: Complete %v", name, b, work, r.Complete)
			}
		}
	}
}

// The pair walk is capped apart from the budget: a search that needs more than
// maxPairVisits pairs stops with Complete false, and Evaluated is untouched.
func TestCounterfactualPairVisitCap(t *testing.T) {
	m := stumpModel(5)
	x := []float64{0.4, 0.4, 0.4, 0.4, 0.4} // class 0, and no pair of stumps can reach class 1
	full, err := m.Counterfactuals(x, CounterfactualOptions{})
	if err != nil || !full.Complete || len(full.Found) != 0 {
		t.Fatalf("uncapped: %+v %v", full, err)
	}
	defer func(v int) { maxPairVisits = v }(maxPairVisits)
	maxPairVisits = 1
	r, err := m.Counterfactuals(x, CounterfactualOptions{})
	if err != nil || r.Complete {
		t.Fatalf("capped at one pair: %+v %v, want Complete false", r, err)
	}
	if r.Evaluated != full.Evaluated {
		t.Errorf("Evaluated %d with the cap, %d without: pair visits must not be charged to it", r.Evaluated, full.Evaluated)
	}
	maxPairVisits = 10 // the pairs of 5 features: the cap is reached, not exceeded
	if r, err := m.Counterfactuals(x, CounterfactualOptions{}); err != nil || !r.Complete {
		t.Errorf("capped at exactly the pairs needed: %+v %v, want Complete", r, err)
	}
}

// Memoising x's raw scores across pairs is a speed fix: answers and Evaluated
// are what they were. These are the counts of the search before it.
func TestCounterfactualMemoisedBaseSameResults(t *testing.T) {
	X, y := cfData(800, 4, 3)
	m, err := Fit(X, y, Params{Objective: Multiclass, NumClass: 3, Rounds: 20, MaxDepth: 3})
	if err != nil {
		t.Fatal(err)
	}
	x := []float64{0.2, 0.2, 0.5, 0.5, 0.5, 0.5}
	a := checkCF(t, "multiclass", m, x, CounterfactualOptions{N: 8})
	b := checkCF(t, "again", m, x, CounterfactualOptions{N: 8})
	if fmt.Sprint(a.Found) != fmt.Sprint(b.Found) || a.Evaluated != b.Evaluated {
		t.Errorf("two searches differ: %d vs %d evaluated", a.Evaluated, b.Evaluated)
	}
	if a.Evaluated != 227 || len(a.Found) != 2 {
		t.Errorf("evaluated %d, found %d; the search before the fix: 227 and 2", a.Evaluated, len(a.Found))
	}
}

// A pair's grid holds a layer per class, so its memory grows with the class
// count while the budget counts one per cell. A pair whose grid is over
// maxGridCells is left out and the search says Complete false; nothing else
// about it changes, and a pair left out is not charged to Evaluated.
func TestCounterfactualGridCap(t *testing.T) {
	X, y := cfData(800, 4, 3)
	m, err := Fit(X, y, Params{Objective: Multiclass, NumClass: 3, Rounds: 20, MaxDepth: 3})
	if err != nil {
		t.Fatal(err)
	}
	x := []float64{0.2, 0.2, 0.5, 0.5, 0.5, 0.5}
	full := checkCF(t, "uncapped", m, x, CounterfactualOptions{N: 8})
	if len(full.Found) == 0 {
		t.Fatal("the model gives no pair answer to cap")
	}
	defer func(v int) { maxGridCells = v }(maxGridCells)
	maxGridCells = 1000000 // roomy: the same search
	if r, _ := m.Counterfactuals(x, CounterfactualOptions{N: 8}); !r.Complete || fmt.Sprint(r.Found) != fmt.Sprint(full.Found) || r.Evaluated != full.Evaluated {
		t.Errorf("a roomy cap changed the search: %+v", r)
	}
	maxGridCells = 100 // every grid of three classes is bigger
	r, err := m.Counterfactuals(x, CounterfactualOptions{N: 8})
	if err != nil || r.Complete {
		t.Fatalf("pair grids over the cap: %+v %v, want Complete false", r, err)
	}
	if r.Evaluated >= full.Evaluated {
		t.Errorf("Evaluated %d, with pairs left out it should be under %d", r.Evaluated, full.Evaluated)
	}
	for _, cf := range r.Found {
		if len(cf.Changes) > 1 {
			t.Errorf("a pair answer came from a pair left out: %+v", cf)
		}
	}
}
