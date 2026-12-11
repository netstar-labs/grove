package main

import (
	"math"
	"strings"
	"testing"
)

// FuzzFeatures fuzzes the CSV cell parser: it must never panic, must read only
// a blank cell as missing (NaN), and must never accept a non-numeric value or
// NaN/Inf written out.
func FuzzFeatures(f *testing.F) {
	for _, s := range []string{"1.5", "-3", "0", "NaN", "Inf", "-Inf", "1e400", "abc", "", "  4  ", "1,2"} {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, cell string) {
		x, err := features([]string{"f"}, []string{cell}, []int{0})
		if err != nil {
			return // rejected — fine
		}
		if len(x) != 1 {
			t.Fatalf("accepted %q but returned %d values", cell, len(x))
		}
		if blank := strings.TrimSpace(cell) == ""; blank != math.IsNaN(x[0]) {
			t.Fatalf("%q read as %v: only a blank cell is missing (NaN)", cell, x[0])
		}
		if math.IsInf(x[0], 0) {
			t.Fatalf("accepted infinite value from %q", cell)
		}
	})
}

// FuzzSplitSet ensures the -ignore parser is total.
func FuzzSplitSet(f *testing.F) {
	f.Add("source,rule_score")
	f.Add(",,,")
	f.Fuzz(func(t *testing.T, s string) {
		_ = splitSet(s)
	})
}
