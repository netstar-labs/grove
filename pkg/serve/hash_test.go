package serve

import (
	"net/http"
	"testing"

	"github.com/netstar-labs/grove"
)

// Every reply computed from the current model carries that model's hash, so a
// client can log which model decided a row even when another client swaps the
// model between its GET /model and its request (D10).
func TestRepliesCarryTheModelHash(t *testing.T) {
	h := New(t.TempDir()).Handler()
	X, y := trainData(400)
	for i := range y {
		y[i] = min(y[i], 1) // Binary: class 0 against the rest
	}
	p := grove.Params{Objective: grove.Binary, Rounds: 5}
	if w, _ := hreq(t, h, "POST", "/train", TrainRequest{Params: p, Features: X[:300], Labels: y[:300]}); w.Code != http.StatusOK {
		t.Fatalf("/train: %d %s", w.Code, w.Body)
	}
	w, out := hreq(t, h, "POST", "/calibrate", CalibrateRequest{Features: X[300:], Labels: y[300:]})
	if w.Code != http.StatusOK {
		t.Fatalf("/calibrate: %d %s", w.Code, w.Body)
	}
	hash, _ := out["hash"].(string)
	if _, mi := getModel(t, h); hash == "" || mi.Hash != hash {
		t.Fatalf("calibrated hash %q, GET /model %q", hash, mi.Hash)
	}
	zero, one := 0, 1
	for _, c := range []struct {
		path string
		body any
	}{
		{"/predict", PredictRequest{Features: X[:2]}},
		{"/why", WhyRequest{Features: X[:2]}},
		{"/sweep", SweepRequest{Row: X[0], Feature: &one}},
		{"/tune", TuneRequest{Features: X[:200], Labels: y[:200]}},
		{"/coverage", CoverageRequest{Features: X[:200], Labels: y[:200]}},
		{"/counterfactual", CounterfactualRequest{Row: X[0], Target: &zero}},
	} {
		w, out := hreq(t, h, "POST", c.path, c.body)
		if got, _ := out["hash"].(string); w.Code != http.StatusOK || got != hash {
			t.Errorf("%s: %d, hash %q; want 200 and the current model's hash %q\n%s", c.path, w.Code, got, hash, w.Body)
		}
	}
}
