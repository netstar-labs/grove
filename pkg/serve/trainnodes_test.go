package serve

import (
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// The row, feature, tree and depth limits do not bound a fit's nodes: one
// feature, deep trees and a tiny MinChildWeight grow hundreds of nodes a tree.
// Train passes maxTrainNodes to the fit, which refuses with a 400 that names
// the cap once the trees pass it; at the cap a request trains, and a refused
// request leaves the current model alone.
func TestTrainNodeLimit(t *testing.T) {
	X := make([][]float64, 300)
	y := make([]float64, 300)
	for i := range X {
		X[i] = []float64{float64(i)}
		y[i] = float64(i % 2) // alternating labels: the tree splits down to single rows
	}
	req := TrainRequest{Params: grove.Params{Rounds: 10, MaxDepth: 8, MinChildWeight: 1e-9, Lambda: -1}, Features: X, Labels: y}
	s := New(t.TempDir())
	if _, err := s.Train(req); err != nil {
		t.Fatal(err)
	}
	m, hash := s.snapshot()
	nodes, _ := modelShape(m)
	if nodes < 150 {
		t.Fatalf("the model has %d nodes; the test needs a deep one", nodes)
	}

	lower(t, &maxTrainNodes, nodes)
	if _, err := s.Train(req); err != nil {
		t.Fatalf("at the cap of %d nodes: %v", nodes, err)
	}
	lower(t, &maxTrainNodes, nodes-1)
	h := s.Handler()
	w, out := hreq(t, h, "POST", "/train", req)
	if msg, _ := out["error"].(string); w.Code != http.StatusBadRequest || !strings.Contains(msg, fmt.Sprintf("MaxNodes, %d tree nodes", nodes-1)) {
		t.Errorf("one node over the cap: %d %v, want a 400 naming the cap", w.Code, out)
	}
	if _, h2 := s.snapshot(); h2 != hash {
		t.Error("a refused /train replaced the current model")
	}
}
