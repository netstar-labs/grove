package serve

import (
	"fmt"
	"math"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// sweepServer trains a small model of three features and returns the server's
// handler, the rows and, per feature, its distinct thresholds counted here by
// sorting, apart from the server's own count, and the model's tree count.
func sweepServer(t *testing.T, params grove.Params) (h http.Handler, X [][]float64, thresholds []int, trees int) {
	t.Helper()
	X, y := trainData(300)
	for i := range y {
		if params.Objective == grove.Binary { // depends on every feature, so each is split on
			y[i] = 0
			if X[i][0]+X[i][1]+0.3*X[i][2] > 1.1 {
				y[i] = 1
			}
		}
	}
	s := New(t.TempDir())
	h = s.Handler()
	if w, _ := hreq(t, h, "POST", "/train", TrainRequest{Params: params, Features: X, Labels: y}); w.Code != 200 {
		t.Fatalf("train: %d %s", w.Code, w.Body)
	}
	m, _ := s.snapshot()
	per := make([][]float64, m.NumFeature)
	for _, round := range m.Rounds {
		trees += len(round)
		for _, tr := range round {
			for _, n := range tr.Nodes {
				if !n.Leaf {
					per[n.Feature] = append(per[n.Feature], n.Threshold)
				}
			}
		}
	}
	for _, ts := range per {
		slices.Sort(ts)
		thresholds = append(thresholds, len(slices.Compact(ts)))
	}
	return h, X, thresholds, trees
}

// A /why charges its flips rows x (distinct thresholds + features) x trees,
// which checkWhySize's rows x nodes x depth does not follow; the reply names
// the numbers. A regression model has no flips and is not charged.
func TestWhyFlipsWorkLimit(t *testing.T) {
	h, X, ths, trees := sweepServer(t, grove.Params{Objective: grove.Binary, Rounds: 20, MaxDepth: 3})
	th := 0
	for _, n := range ths {
		th += n
	}
	per := (th + len(ths)) * trees
	lower(t, &maxSweepWork, 2*per) // two rows
	if w, out := hreq(t, h, "POST", "/why", WhyRequest{Features: X[:2]}); w.Code != 200 {
		t.Errorf("at the limit: %d %v, want 200", w.Code, out)
	}
	w, out := hreq(t, h, "POST", "/why", WhyRequest{Features: X[:3]})
	want := fmt.Sprintf("3 rows x (%d distinct thresholds + %d features) x %d trees = %d; at most %d", th, len(ths), trees, 3*per, 2*per)
	if msg, _ := out["error"].(string); w.Code != http.StatusBadRequest || !strings.Contains(msg, want) {
		t.Errorf("over the limit: %d %v, want 400 containing %q", w.Code, out, want)
	}

	h, X, _, _ = sweepServer(t, grove.Params{Objective: grove.Regression, Rounds: 20, MaxDepth: 3})
	lower(t, &maxSweepWork, 1)
	if w, out := hreq(t, h, "POST", "/why", WhyRequest{Features: X[:2]}); w.Code != 200 {
		t.Errorf("regression: %d %v, want 200 (no flips)", w.Code, out)
	}
}

// A /sweep charges (distinct thresholds of its feature + 1) x trees. The same
// Server.Sweep and Server.Why answer the MCP tools, so MCP is held to it too.
func TestSweepWorkLimit(t *testing.T) {
	h, X, ths, trees := sweepServer(t, grove.Params{Objective: grove.Binary, Rounds: 20, MaxDepth: 3})
	for f := range ths {
		work := (ths[f] + 1) * trees
		lower(t, &maxSweepWork, work)
		if w, out := hreq(t, h, "POST", "/sweep", SweepRequest{Row: X[0], Feature: &f}); w.Code != 200 {
			t.Errorf("feature %d at the limit: %d %v, want 200", f, w.Code, out)
		}
		lower(t, &maxSweepWork, work-1)
		w, out := hreq(t, h, "POST", "/sweep", SweepRequest{Row: X[0], Feature: &f})
		want := fmt.Sprintf("feature %d: (%d distinct thresholds + 1) x %d trees = %d; at most %d", f, ths[f], trees, work, work-1)
		if msg, _ := out["error"].(string); w.Code != http.StatusBadRequest || !strings.Contains(msg, want) {
			t.Errorf("feature %d over the limit: %d %v, want 400 containing %q", f, w.Code, out, want)
		}
	}
}

// maxSweepWork stays at least 100 times the largest documented use: 2 rows of
// /why on the largest example model (sensors README: 150 rounds, 3 classes, 969
// distinct thresholds over 6 features, 450 trees), and about 4 s at the slowest
// cost measured per probe x tree.
func TestSweepWorkLimitHeadroom(t *testing.T) {
	if using := 2 * (969 + 6) * 450; maxSweepWork < 100*using {
		t.Errorf("limit %d is under 100 x the documented %d", maxSweepWork, using)
	}
	if s := float64(maxSweepWork) * 8e-9; s > 5 {
		t.Errorf("a request at the limit can run about %.0f s at 8 ns per probe x tree", s)
	}
}

// A /why carries K probabilities a row, and a /sweep K raw scores a regime, so
// both are bounded by rows x classes against maxPredictRows, as /predict is.
// Neither relies on the work limit, which is lifted here.
func TestWhySweepClassLimit(t *testing.T) {
	lower(t, &maxSweepWork, math.MaxInt)
	h, X, ths, _ := sweepServer(t, grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 8, MaxDepth: 3})
	lower(t, &maxPredictRows, 2*3) // two rows of three classes
	if w, out := hreq(t, h, "POST", "/why", WhyRequest{Features: X[:2]}); w.Code != 200 {
		t.Errorf("/why at the limit: %d %v, want 200", w.Code, out)
	}
	w, out := hreq(t, h, "POST", "/why", WhyRequest{Features: X[:3]})
	want := "3 rows x 3 classes = 9; at most 6"
	if msg, _ := out["error"].(string); w.Code != http.StatusBadRequest || !strings.Contains(msg, want) {
		t.Errorf("/why over the limit: %d %v, want 400 containing %q", w.Code, out, want)
	}
	for f := range ths {
		lower(t, &maxPredictRows, (ths[f]+1)*3) // one raw score per class in each regime
		if w, out := hreq(t, h, "POST", "/sweep", SweepRequest{Row: X[0], Feature: &f}); w.Code != 200 {
			t.Errorf("/sweep feature %d at the limit: %d %v, want 200", f, w.Code, out)
		}
		lower(t, &maxPredictRows, (ths[f]+1)*3-1)
		w, out := hreq(t, h, "POST", "/sweep", SweepRequest{Row: X[0], Feature: &f})
		want := fmt.Sprintf("feature %d: (%d distinct thresholds + 1) regimes x 3 classes = %d; at most %d", f, ths[f], (ths[f]+1)*3, (ths[f]+1)*3-1)
		if msg, _ := out["error"].(string); w.Code != http.StatusBadRequest || !strings.Contains(msg, want) {
			t.Errorf("/sweep feature %d over the limit: %d %v, want 400 containing %q", f, w.Code, out, want)
		}
	}
}
