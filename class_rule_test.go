package grove

import (
	"strings"
	"testing"
)

// A Binary class is decided by the raw score, class 1 when raw >= 0, in
// PredictClass and PredictClassProba alike. Just below 0, within about 2e-16,
// the sigmoid rounds to exactly 0.5; a rule on the probability (ClassOf) would
// say class 1 there, the raw score says 0.
func TestBinaryClassRuleIsRaw(t *testing.T) {
	load := func(base string) *Model {
		t.Helper()
		m, err := Load(strings.NewReader(`{"version":1,"objective":"binary","num_class":1,"num_feature":1,"base":[` + base + `],"learning_rate":0.1,"rounds":[]}`))
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	for _, c := range []struct {
		base  string
		class int
		prob  float64 // of the chosen class
	}{
		{"-1e-17", 0, 0.5},
		{"0", 1, 0.5},
		{"1e-17", 1, 0.5},
		{"-1", 0, 1 - sigmoid(-1)},
		{"1", 1, sigmoid(1)},
	} {
		m := load(c.base)
		x := []float64{0}
		if got := m.PredictClass(x); got != c.class {
			t.Errorf("base %s: PredictClass = %d, want %d", c.base, got, c.class)
		}
		if got, p := m.PredictClassProba(x); got != c.class || p != c.prob {
			t.Errorf("base %s: PredictClassProba = %d, %v, want %d, %v", c.base, got, p, c.class, c.prob)
		}
	}
	// ClassOf is a rule on probabilities: 0.5 is class 1.
	if got := load("-1e-17").ClassOf([]float64{0.5}); got != 1 {
		t.Errorf("ClassOf(0.5) = %d, want 1", got)
	}
}
