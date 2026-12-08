//go:build unix

package serve

import (
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/netstar-labs/grove"
)

// A FIFO in the models directory is not opened: open(2) of one waits for a
// writer, so /load would never answer. It is refused as not a regular file,
// as is a directory; a symlink to a model still loads.
func TestLoadRefusesIrregularFiles(t *testing.T) {
	dir := t.TempDir()
	fifo := filepath.Join(dir, "pipe.json")
	if err := syscall.Mkfifo(fifo, 0o600); err != nil {
		t.Skipf("no FIFO here: %v", err)
	}
	if err := os.Mkdir(filepath.Join(dir, "adir.json"), 0o755); err != nil {
		t.Fatal(err)
	}
	s := New(dir)
	h := s.Handler()

	for _, name := range []string{"pipe", "adir"} {
		type result struct {
			code int
			body string
		}
		done := make(chan result, 1)
		go func() {
			w, _ := hreq(t, h, "POST", "/load?name="+name, nil)
			done <- result{w.Code, w.Body.String()}
		}()
		select {
		case r := <-done:
			if r.code != http.StatusBadRequest || !strings.Contains(r.body, "not a regular file") {
				t.Errorf("/load of %s: %d %s, want 400 not a regular file", name, r.code, r.body)
			}
		case <-time.After(3 * time.Second):
			t.Errorf("/load of %s did not answer within 3 s", name) // its goroutine stays blocked in open until the test binary exits
		}
	}
	if _, err := s.Info(); !errors.Is(err, errNoModel) {
		t.Errorf("a refused file became current: %v", err)
	}
	if w, _ := hreq(t, h, "POST", "/load?name=absent", nil); w.Code != http.StatusNotFound {
		t.Errorf("/load of a missing model: %d, want 404", w.Code)
	}

	// a symlinked model file still loads
	X, y := trainData(60)
	if _, err := New(dir).Train(TrainRequest{Params: grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 2}, Features: X, Labels: y, Save: "real"}); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(dir, "real.json"), filepath.Join(dir, "link.json")); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Load("link"); err != nil {
		t.Errorf("Load through a symlink: %v", err)
	}
}
