package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// -rowweight weighs each row in the loss, is not a feature, reports the
// weights in train's output and in info, and refuses bad cells by line.
func TestTrainRowWeight(t *testing.T) {
	dir := t.TempDir()
	data := filepath.Join(dir, "rows.csv")
	var sb strings.Builder
	sb.WriteString("source,x0,x1,customer,w,label\n")
	for i := range 400 {
		label := "no"
		if (i*7)%5 < 2 {
			label = "yes"
		}
		w := []string{"1", "2", " 0.5 ", "0"}[i%4] // a quarter weigh 0
		fmt.Fprintf(&sb, "r%d,%d,%d,cust-%02d,%s,%s\n", i, i%13, (i*7)%11, i/8, w, label)
	}
	if err := os.WriteFile(data, []byte(sb.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	model := filepath.Join(dir, "m.json")
	out := run(t, train, "-in", data, "-target", "label", "-ignore", "source,customer", "-rounds", "20", "-rowweight", "w", "-out", model)
	for _, want := range []string{"400 rows, 2 features, 2 classes", `row weights from "w": mean 0.875; 100 training rows weigh 0 and grew nothing` + "\n"} {
		if !strings.Contains(out, want) {
			t.Errorf("train output lacks %q:\n%s", want, out)
		}
	}
	if got := run(t, info, "-model", model); !strings.Contains(got, "trained:   400 rows (300 grew trees, weighted; 100 weighed 0)") {
		t.Errorf("info:\n%s", got)
	}
	// the CLI's model is the library's FitWith with the same weights
	m, err := grove.LoadFile(model)
	if err != nil {
		t.Fatal(err)
	}
	X, y, w := make([][]float64, 400), make([]float64, 400), make([]float64, 400)
	for i := range X {
		X[i] = []float64{float64(i % 13), float64((i * 7) % 11)}
		if (i*7)%5 < 2 {
			y[i] = 1
		}
		w[i] = []float64{1, 2, 0.5, 0}[i%4]
	}
	lib, err := grove.FitWith(X, y, grove.Options{Params: m.Provenance.Params, Weights: w})
	if err != nil {
		t.Fatal(err)
	}
	lib.FeatureNames, lib.Classes = m.FeatureNames, m.Classes
	if a, b := sum(t, lib), sum(t, m); a != b {
		t.Errorf("CLI model %s, FitWith %s", b, a)
	}
	// with -valgroup, the hold-out's row count leaves out the zero-weight rows
	// that trained
	out = run(t, train, "-in", data, "-target", "label", "-ignore", "source", "-rounds", "50", "-earlystop", "5", "-valfrac", "0.2", "-valgroup", "customer", "-rowweight", "w", "-out", model)
	if !strings.Contains(out, "early-stopping hold-out: 10 of 50 groups (80 rows)\n") || !strings.Contains(out, "2 features") {
		t.Errorf("-valgroup with -rowweight:\n%s", out)
	}
	plain := run(t, train, "-in", data, "-target", "label", "-ignore", "source,customer,w", "-rounds", "20", "-out", model)
	if strings.Contains(plain, "row weights") || strings.Contains(run(t, info, "-model", model), "weighted") {
		t.Errorf("without -rowweight, nothing should mention weights:\n%s", plain)
	}
	// weights with no zeros say nothing about zeros; weights far below 1 stop
	// every split, and train says why
	for _, c := range []struct{ w, want, not string }{
		{"1", `row weights from "w": mean 1` + "\n", "WARNING"},
		{"0.001", "WARNING: no tree split; each side of a split needs a summed weighted hessian of at least 1", "weigh 0"},
	} {
		var sb strings.Builder
		sb.WriteString("x0,w,label\n")
		for i := range 200 {
			fmt.Fprintf(&sb, "%d,%s,%d\n", i%10, c.w, i%10/5)
		}
		p := filepath.Join(dir, "w"+c.w+".csv")
		if err := os.WriteFile(p, []byte(sb.String()), 0o644); err != nil {
			t.Fatal(err)
		}
		got := run(t, train, "-in", p, "-target", "label", "-rounds", "5", "-rowweight", "w", "-out", model)
		if !strings.Contains(got, c.want) || strings.Contains(got, c.not) {
			t.Errorf("weights %s: train output should have %q and not %q:\n%s", c.w, c.want, c.not, got)
		}
		if got := run(t, info, "-model", model); !strings.Contains(got, "trained:   200 rows (200 grew trees, weighted)") {
			t.Errorf("weights %s: info:\n%s", c.w, got)
		}
	}
	nbad := 0
	bad := func(cell string) string { // a file per case: the table is built before any runs
		nbad++
		p := filepath.Join(dir, fmt.Sprintf("bad%d.csv", nbad))
		if err := os.WriteFile(p, []byte("x0,w,label\n1,1,no\n2,"+cell+",yes\n3,1,no\n4,1,yes\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"-rowweight", "label"}, `-rowweight "label" is the target column`},
		{[]string{"-rowweight", "customer", "-valgroup", "customer", "-earlystop", "5"}, `-rowweight and -valgroup both name column "customer"`},
		{[]string{"-rowweight", "weight"}, `-rowweight column "weight" not in header`},
		{[]string{"-rowweight", "w", "-in", bad("")}, `line 3: column "w": empty; every row needs a weight`},
		{[]string{"-rowweight", "w", "-in", bad("-1")}, `line 3: column "w": "-1" is not a finite weight of 0 or more`},
		{[]string{"-rowweight", "w", "-in", bad("heavy")}, `line 3: column "w": "heavy" is not a finite weight`},
		{[]string{"-rowweight", "w", "-in", bad("Inf")}, `line 3: column "w": "Inf" is not a finite weight`},
		{[]string{"-rowweight", "w", "-in", bad("NaN")}, `line 3: column "w": "NaN" is not a finite weight`},
	} {
		_, err := capture(t, func() error {
			return train(append([]string{"-in", data, "-target", "label", "-out", model}, c.args...))
		})
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%v: error %v, want %q", c.args, err, c.want)
		}
	}
	// every row weighing 0 is the library's error, passed through
	zero := filepath.Join(dir, "zero.csv")
	if err := os.WriteFile(zero, []byte("x0,w,label\n1,0,no\n2,0,yes\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := capture(t, func() error {
		return train([]string{"-in", zero, "-target", "label", "-rowweight", "w", "-out", model})
	}); err == nil || !strings.Contains(err.Error(), "every training row has weight 0") {
		t.Errorf("all zero: error %v", err)
	}
}

func sum(t *testing.T, m *grove.Model) string {
	t.Helper()
	s, err := m.Sum()
	if err != nil {
		t.Fatal(err)
	}
	return s
}
