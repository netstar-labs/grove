package main

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// A flag that the page being drawn ignores is refused by name, and a -feature
// that names nothing is an error rather than a page with no sweeps.
func TestVizRefusesFlagsThePageIgnores(t *testing.T) {
	dir, model := whyFixture(t)
	review := filepath.Join(dir, "review.csv")
	out := filepath.Join(t.TempDir(), "page.html")
	cases := []struct {
		name string
		args []string
		want string
	}{
		{"-rows with -row", []string{"-model", model, "-in", review, "-row", "1", "-rows", "5"}, "-rows"},
		{"-dependence with -source", []string{"-model", model, "-in", review, "-source", "fast", "-dependence", "2"}, "-dependence"},
		{"both are named", []string{"-model", model, "-in", review, "-row", "1", "-rows", "5", "-dependence", "0"}, "-dependence, -rows"},
		{"-feature of only commas", []string{"-model", model, "-in", review, "-row", "1", "-feature", ","}, "-feature"},
	}
	for _, c := range cases {
		err := vizCmd(append(c.args, "-o", out))
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: error %v, want one containing %q", c.name, err, c.want)
		}
	}
}

// A model with no rounds has no tree to draw: say so instead of failing on
// "round -1".
func TestVizRowPageModelWithoutTrees(t *testing.T) {
	dir, model := whyFixture(t)
	m, err := grove.LoadFile(model)
	if err != nil {
		t.Fatal(err)
	}
	m.Rounds = nil
	empty := filepath.Join(t.TempDir(), "empty.json")
	if err := m.SaveFile(empty); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(t.TempDir(), "page.html")
	err = vizCmd([]string{"-model", empty, "-in", filepath.Join(dir, "review.csv"), "-row", "1", "-splits", "0", "-sweeps", "0", "-o", out})
	if err == nil || !strings.Contains(err.Error(), "no trees") {
		t.Errorf("error %v, want one saying the model has no trees", err)
	}
}
