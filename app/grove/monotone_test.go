package main

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// -increasing and -decreasing constrain the fit by feature name, info lists
// them, and the CLI's model is FitWith's with the same constraints.
func TestTrainMonotone(t *testing.T) {
	dir := t.TempDir()
	data := filepath.Join(dir, "rows.csv")
	var sb strings.Builder
	sb.WriteString("source,a,b,c,label,kind\n")
	X, y := make([][]float64, 300), make([]float64, 300)
	for i := range 300 {
		a, b, c := float64(i%17), float64((i*7)%13), float64((i*5)%11)
		label := "no"
		if (int(a)*3+int(b)*2+i)%7 < 3 {
			label, y[i] = "yes", 1
		}
		X[i] = []float64{a, b, c}
		fmt.Fprintf(&sb, "r%d,%g,%g,%g,%s,k%d\n", i, a, b, c, label, i%3)
	}
	if err := os.WriteFile(data, []byte(sb.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	model := filepath.Join(dir, "m.json")
	base := []string{"-in", data, "-target", "label", "-ignore", "source,kind", "-rounds", "20", "-depth", "3", "-out", model}
	run(t, train, append(base, "-increasing", " a ", "-decreasing", "c")...)
	if got := run(t, info, "-model", model); !strings.Contains(got, "monotone:  increasing a; decreasing c (checked on load)\n") {
		t.Errorf("info:\n%s", got)
	}
	m, err := grove.LoadFile(model)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(m.Monotone, []int{1, 0, -1}) {
		t.Errorf("model records %v", m.Monotone)
	}
	lib, err := grove.FitWith(X, y, grove.Options{Params: m.Provenance.Params, Monotone: []int{1, 0, -1}})
	if err != nil {
		t.Fatal(err)
	}
	lib.FeatureNames, lib.Classes = m.FeatureNames, m.Classes
	if a, b := sum(t, lib), sum(t, m); a != b {
		t.Errorf("CLI model %s, FitWith %s", b, a)
	}
	// one list alone; info says none for the other
	run(t, train, append(base, "-decreasing", "b")...)
	if got := run(t, info, "-model", model); !strings.Contains(got, "monotone:  increasing none; decreasing b (checked on load)\n") {
		t.Errorf("info, one list:\n%s", got)
	}
	run(t, train, base...)
	if strings.Contains(run(t, info, "-model", model), "monotone") {
		t.Error("without the flags, info should not mention monotone")
	}
	multi := filepath.Join(dir, "multi.csv")
	if err := os.WriteFile(multi, []byte("a,label\n1,x\n2,y\n3,z\n4,x\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"-increasing", "label"}, `-increasing "label" is the target column`},
		{[]string{"-increasing", "kind"}, `-increasing "kind" is ignored (-ignore)`},
		{[]string{"-rowweight", "b", "-increasing", "b"}, `-increasing "b" is the -rowweight column, not a feature`},
		{[]string{"-decreasing", "d"}, `-decreasing "d" is not a feature (features: a,b,c)`},
		{[]string{"-increasing", " , "}, `-increasing " , " names no feature`},
		{[]string{"-increasing", "a,b", "-decreasing", "b"}, `"b" is in both -increasing and -decreasing`},
		{[]string{"-in", multi, "-ignore", "", "-increasing", "a"}, `-increasing and -decreasing need a two-class target; "label" has 3 classes`},
	} {
		_, err := capture(t, func() error { return train(append(slices.Clone(base), c.args...)) })
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%v: error %v, want %q", c.args, err, c.want)
		}
	}
}
