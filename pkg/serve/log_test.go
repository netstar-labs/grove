package serve

import (
	"bytes"
	"fmt"
	"log"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// Every change of the current model and every save is one line in Log, with
// the model's hash, the name, and the model it replaced; a refused request
// writes nothing.
func TestLogModelChangesAndSaves(t *testing.T) {
	var buf bytes.Buffer
	s := New(t.TempDir())
	s.Log = log.New(&buf, "", 0)
	X, y := whyRows(1, 400)
	train := TrainRequest{Params: grove.Params{Objective: grove.Binary, Rounds: 5}, Features: X, Labels: y}

	bad := train
	bad.Params.MaxDepth = 65 // Fit refuses it: nothing changes
	if _, err := s.Train(bad); err == nil {
		t.Fatal("MaxDepth 65 trained")
	}
	tr := train
	tr.Save = "a"
	r, err := s.Train(tr)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Save("b"); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Load("a"); err != nil {
		t.Fatal(err)
	}
	c, err := s.Calibrate(CalibrateRequest{Features: X[:200], Labels: y[:200]})
	if err != nil {
		t.Fatal(err)
	}
	h1, h2 := r.Hash, c.Hash
	want := strings.Join([]string{
		fmt.Sprintf("train: current model %s (was none)", h1),
		fmt.Sprintf(`save "a": model %s`, h1),
		fmt.Sprintf(`save "b": model %s`, h1),
		fmt.Sprintf(`load "a": current model %s (was %s)`, h1, h1),
		fmt.Sprintf("calibrate: current model %s (was %s)", h2, h1),
	}, "\n") + "\n"
	if got := buf.String(); got != want {
		t.Errorf("log:\n%s\nwant:\n%s", got, want)
	}
}
