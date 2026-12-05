package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// -valgroup holds out whole groups for early stopping, names the hold-out in
// train's output and in info, and is not a feature; its values may be text.
func TestTrainValGroup(t *testing.T) {
	dir := t.TempDir()
	data := filepath.Join(dir, "rows.csv")
	var sb strings.Builder
	sb.WriteString("source,x0,x1,customer,label\n")
	for i := range 400 {
		g := i / 8 // 50 customers of 8 rows
		label := "no"
		if (g*7+i)%5 < 2 {
			label = "yes"
		}
		fmt.Fprintf(&sb, "r%d,%d,%d,cust-%02d,%s\n", i, i%13, (i*7)%11, g, label)
	}
	if err := os.WriteFile(data, []byte(sb.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	model := filepath.Join(dir, "m.json")
	out := run(t, train, "-in", data, "-target", "label", "-rounds", "200", "-earlystop", "5", "-valfrac", "0.2", "-valgroup", "customer", "-out", model)
	if !strings.Contains(out, "2 features, 2 classes") {
		t.Errorf("customer should not be a feature:\n%s", out)
	}
	if !strings.Contains(out, "early-stopping hold-out: 10 of 50 groups (80 rows)\n") {
		t.Errorf("train output:\n%s", out)
	}
	if got := run(t, info, "-model", model); !strings.Contains(got, "early stop 5 rounds on a 0.2 hold-out of 10 whole groups,") {
		t.Errorf("info:\n%s", got)
	}
	// a group named with spaces around it is the same group; the column may
	// also be listed in -ignore
	spaced := strings.Replace(sb.String(), ",cust-03,", ", cust-03 ,", 1)
	if err := os.WriteFile(data, []byte(spaced), 0o644); err != nil {
		t.Fatal(err)
	}
	out = run(t, train, "-in", data, "-target", "label", "-ignore", "source,customer", "-rounds", "200", "-earlystop", "5", "-valfrac", "0.2", "-valgroup", "customer", "-out", model)
	if !strings.Contains(out, "of 50 groups") {
		t.Errorf("trimmed group names:\n%s", out)
	}
	plain := run(t, train, "-in", data, "-target", "label", "-ignore", "source,customer", "-rounds", "200", "-earlystop", "5", "-out", model)
	if strings.Contains(plain, "hold-out") || strings.Contains(run(t, info, "-model", model), "whole groups") {
		t.Errorf("without -valgroup, nothing should mention groups:\n%s", plain)
	}
	one, blank := filepath.Join(dir, "one.csv"), filepath.Join(dir, "blank.csv")
	if err := os.WriteFile(one, []byte("source,x0,label\na,1,no\na,2,yes\na,3,no\na,4,yes\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(blank, []byte("source,x0,label\na,1,no\n,2,yes\nb,3,no\nb,4,yes\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	// one group of a few rows: info says group, not groups
	two := filepath.Join(dir, "two.csv")
	if err := os.WriteFile(two, []byte("source,x0,label\na,1,no\na,2,yes\nb,3,no\nb,4,yes\nc,5,no\nc,6,yes\nd,7,no\nd,8,yes\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	run(t, train, "-in", two, "-target", "label", "-rounds", "5", "-earlystop", "2", "-valfrac", "0.25", "-valgroup", "source", "-out", model)
	if got := run(t, info, "-model", model); !strings.Contains(got, "hold-out of 1 whole group,") {
		t.Errorf("info for one held group:\n%s", got)
	}
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"-valgroup", "customer"}, "-valgroup needs -earlystop"},
		{[]string{"-valgroup", "label", "-earlystop", "5"}, "is the target column"},
		{[]string{"-valgroup", "account", "-earlystop", "5"}, `-valgroup column "account" not in header`},
		{[]string{"-valgroup", "source", "-earlystop", "5", "-in", one}, `-valgroup "source" has one distinct value`},
		{[]string{"-valgroup", "source", "-earlystop", "5", "-in", blank}, `line 3: column "source": empty; every row needs a group`},
	} {
		_, err := capture(t, func() error {
			return train(append([]string{"-in", data, "-target", "label", "-out", model}, c.args...))
		})
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%v: error %v, want %q", c.args, err, c.want)
		}
	}
}
