//go:build unix

package main

import (
	"os"
	"path/filepath"
	"syscall"
	"testing"
)

// A new page gets 0666 less the umask, as Model.SaveFile's file does.
func TestVizWriteNewFileFollowsUmask(t *testing.T) {
	dir, model := whyFixture(t)
	review := filepath.Join(dir, "review.csv")
	old := syscall.Umask(0o027)
	defer syscall.Umask(old)
	out := filepath.Join(t.TempDir(), "page.html")
	if err := vizCmd([]string{"-model", model, "-in", review, "-row", "1", "-o", out, "-sweeps", "0"}); err != nil {
		t.Fatal(err)
	}
	fi, err := os.Stat(out)
	if err != nil {
		t.Fatal(err)
	}
	if got := fi.Mode().Perm(); got != 0o640 {
		t.Errorf("new page mode %o under umask 027, want 640", got)
	}
}
