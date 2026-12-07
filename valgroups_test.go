package grove

import (
	"bytes"
	"math/rand"
	"slices"
	"strings"
	"testing"
)

// Params stays comparable: groups are an argument of FitGrouped, not a field.
var _ = Default(Binary, 0) == Default(Binary, 0)

// groupHoldout holds out whole groups, never more than nv rows, stops at
// exactly nv, and lists both sides in row order.
func TestGroupHoldout(t *testing.T) {
	groups := []int{7, 7, 3, 9, 9, 9, 3, 5, 7, 2} // sizes: 7:3, 3:2, 9:3, 5:1, 2:1
	for nv := 1; nv <= 5; nv++ {
		for seed := int64(1); seed <= 20; seed++ {
			val, train, held, err := groupHoldout(groups, nv, rand.New(rand.NewSource(seed)))
			if err != nil {
				t.Fatal(err)
			}
			if len(val)+len(train) != len(groups) || !slices.IsSorted(val) || !slices.IsSorted(train) {
				t.Fatalf("nv %d: val %v train %v", nv, val, train)
			}
			in := map[int]bool{}
			for _, i := range val {
				in[groups[i]] = true
			}
			for _, i := range train {
				if in[groups[i]] {
					t.Fatalf("nv %d: group %d is on both sides", nv, groups[i])
				}
			}
			if len(in) != held || held < 1 || len(val) > nv {
				t.Errorf("nv %d seed %d: %d rows in %d groups (%d reported)", nv, seed, len(val), len(in), held)
			}
			// the two one-row groups can always top it up, so it ends at nv
			// whenever the groups it skipped do not block that: at nv 1 and 2
			// it must
			if nv <= 2 && len(val) != nv {
				t.Errorf("nv %d seed %d: held %d rows", nv, seed, len(val))
			}
		}
	}
	a1, _, _, _ := groupHoldout(groups, 4, rand.New(rand.NewSource(1)))
	a2, _, _, _ := groupHoldout(groups, 4, rand.New(rand.NewSource(1)))
	if !slices.Equal(a1, a2) {
		t.Error("the same seed gave different hold-outs")
	}
	// the groups are shuffled: seeds pick different ones, not the first seen
	many := make([]int, 500)
	for i := range many {
		many[i] = i / 10
	}
	firsts := map[int]bool{}
	for seed := int64(1); seed <= 5; seed++ {
		val, _, _, _ := groupHoldout(many, 50, rand.New(rand.NewSource(seed)))
		firsts[val[0]] = true
	}
	if len(firsts) < 4 {
		t.Errorf("5 seeds held out only %d different first rows; the groups are not shuffled", len(firsts))
	}
	if _, _, _, err := groupHoldout([]int{1, 1, 1, 2, 2, 2}, 2, rand.New(rand.NewSource(1))); err == nil {
		t.Error("every group larger than nv: want an error")
	}
}

// One group far larger than the hold-out is skipped, not taken whole: the
// fit still trains on most rows.
func TestFitGroupedLargeGroup(t *testing.T) {
	X, y, _ := groupedData(100, 10, 7)
	g := make([]int, len(X))
	for i := range g {
		if i >= 950 {
			g[i] = 1 + (i-950)/10 // five groups of 10; rows 0..949 are group 0
		}
	}
	for seed := int64(1); seed <= 8; seed++ {
		m, err := FitGrouped(X, y, g, Params{Objective: Binary, Rounds: 20, EarlyStop: 5, ValFraction: 0.1, Seed: seed})
		if err != nil {
			t.Fatal(err)
		}
		if pv := m.Provenance; pv.TrainRows != 950 || pv.ValGroups != 5 {
			t.Errorf("seed %d: trained %d rows, held %d groups; want 950 and the five small groups", seed, pv.TrainRows, pv.ValGroups)
		}
	}
	two := []int{0, 0, 0, 0, 0, 1, 1, 1, 1, 1}
	if _, err := FitGrouped(X[:10], y[:10], two, Params{Objective: Binary, EarlyStop: 5}); err == nil ||
		!strings.Contains(err.Error(), "every group has more than the 1 rows") {
		t.Errorf("no group fits: error %v", err)
	}
}

// groupedData's label is a coin tossed once per group (kept for nine rows in
// ten); x0 is noise, and x1 is a per-group value, so the only way to fit the
// label is to memorize groups, which does not carry to a new group.
func groupedData(groups, per int, seed int64) (X [][]float64, y []float64, g []int) {
	r := rand.New(rand.NewSource(seed))
	for k := range groups {
		id, coin := r.Float64(), r.Float64() < 0.5
		for range per {
			label := 0.0
			if coin != (r.Float64() < 0.1) {
				label = 1
			}
			X = append(X, []float64{r.Float64(), id})
			y = append(y, label)
			g = append(g, k)
		}
	}
	return X, y, g
}

// With rows at random, the hold-out shares groups with training, so trees
// that memorize groups keep lowering its loss and early stopping runs long.
// Whole groups show memorizing does not help, and stop far sooner (over six
// seeds of this data: 232 to 572 trees against 1 to 40).
func TestFitGroupedStopsSooner(t *testing.T) {
	X, y, g := groupedData(300, 10, 3)
	p := Params{Objective: Binary, Rounds: 2000, MaxDepth: 4, EarlyStop: 30, ValFraction: 0.2}
	rows, err := Fit(X, y, p)
	if err != nil {
		t.Fatal(err)
	}
	keep := slices.Clone(g)
	whole, err := FitGrouped(X, y, g, p)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(g, keep) {
		t.Error("FitGrouped changed the caller's groups")
	}
	t.Logf("trees: rows at random %d, whole groups %d", rows.TreeCount(), whole.TreeCount())
	if rows.TreeCount() < 200 || whole.TreeCount()*5 > rows.TreeCount() {
		t.Errorf("rows at random kept %d trees, whole groups %d; want at least 200 and under a fifth", rows.TreeCount(), whole.TreeCount())
	}
	pv := whole.Provenance
	if pv.ValGroups != 60 || pv.TrainRows != 2400 || pv.Rows != 3000 {
		t.Errorf("provenance: %d groups held, %d of %d rows trained; want 60, 2400, 3000", pv.ValGroups, pv.TrainRows, pv.Rows)
	}
	for f, r := range whole.Ranges {
		if r.Seen+r.Missing != 2400 {
			t.Errorf("f%d range counts %d rows, want the 2400 training rows", f, r.Seen+r.Missing)
		}
	}
	if rows.Provenance.ValGroups != 0 {
		t.Errorf("rows at random: ValGroups %d, want 0", rows.Provenance.ValGroups)
	}
	// the count is saved, only when set; the ids never are
	for _, c := range []struct {
		m    *Model
		want bool
	}{{whole, true}, {rows, false}} {
		var buf bytes.Buffer
		if err := c.m.Save(&buf); err != nil {
			t.Fatal(err)
		}
		if strings.Contains(buf.String(), `"val_groups"`) != c.want {
			t.Errorf("saved model (grouped %v): val_groups %v", c.want, !c.want)
		}
		if _, err := Load(&buf); err != nil {
			t.Fatal(err)
		}
	}
	again, _ := FitGrouped(X, y, g, p)
	if again.Hash != whole.Hash {
		t.Error("the same grouped fit gave a different model")
	}
	// multiclass and regression take groups too
	for _, q := range []Params{
		{Objective: Multiclass, NumClass: 2, Rounds: 50, EarlyStop: 5, ValFraction: 0.2},
		{Objective: Regression, Rounds: 50, EarlyStop: 5, ValFraction: 0.2},
	} {
		m, err := FitGrouped(X, y, g, q)
		if err != nil || m.Provenance.ValGroups != 60 || m.Provenance.TrainRows != 2400 {
			t.Errorf("%s: err %v, provenance %+v", q.Objective, err, m.Provenance)
		}
	}
}

func TestFitGroupedErrors(t *testing.T) {
	X, y, g := groupedData(10, 4, 5)
	for name, c := range map[string]struct {
		groups []int
		p      Params
		want   string
	}{
		"nil":               {nil, Params{EarlyStop: 5}, "FitGrouped needs groups"},
		"short":             {g[1:], Params{EarlyStop: 5}, "39 groups for 40 rows"},
		"no EarlyStop":      {g, Params{}, "groups need EarlyStop"},
		"one group":         {make([]int, len(g)), Params{EarlyStop: 5}, "at least two distinct groups"},
		"one group, 3 rows": {[]int{4, 4, 4}, Params{EarlyStop: 5}, "at least two distinct groups"},
	} {
		XX, yy := X, y
		if len(c.groups) == 3 {
			XX, yy = X[:3], y[:3]
		}
		if _, err := FitGrouped(XX, yy, c.groups, c.p); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: error %v, want %q", name, err, c.want)
		}
	}
}

// With fewer than 4 rows there is no hold-out worth drawing, and Fit used to
// drop EarlyStop (and FitGrouped its groups) without a word. Both refuse.
func TestEarlyStopNeedsFourRows(t *testing.T) {
	X := [][]float64{{1}, {2}, {3}, {4}}
	y := []float64{0, 1, 0, 1}
	for n := 1; n <= 3; n++ {
		_, err := Fit(X[:n], y[:n], Params{EarlyStop: 5})
		if err == nil || !strings.Contains(err.Error(), "EarlyStop needs at least 4 rows") {
			t.Errorf("Fit, %d rows: error %v, want a refusal", n, err)
		}
		if n >= 2 {
			g := []int{1, 2, 1}[:n]
			_, err = FitGrouped(X[:n], y[:n], g, Params{EarlyStop: 5})
			if err == nil || !strings.Contains(err.Error(), "EarlyStop needs at least 4 rows") {
				t.Errorf("FitGrouped, %d rows: error %v, want a refusal", n, err)
			}
		}
		// without EarlyStop a tiny fit is still fine
		if _, err := Fit(X[:n], y[:n], Params{Rounds: 2}); err != nil {
			t.Errorf("Fit, %d rows, no EarlyStop: %v", n, err)
		}
	}
	if _, err := Fit(X, y, Params{Rounds: 2, EarlyStop: 5}); err != nil {
		t.Errorf("Fit, 4 rows: %v", err)
	}
}
