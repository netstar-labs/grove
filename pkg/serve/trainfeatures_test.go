package serve

import (
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// /load refuses a model of more than maxModelFeatures features, so /train
// refuses to fit one: otherwise /save would write a file this server cannot
// load back. At the cap a request trains.
func TestTrainFeatureLimit(t *testing.T) {
	X := [][]float64{{0, 1, 2}, {1, 2, 3}, {2, 3, 4}, {3, 4, 5}}
	req := TrainRequest{Params: grove.Params{Rounds: 2}, Features: X, Labels: []float64{0, 1, 0, 1}}
	s := New(t.TempDir())
	lower(t, &maxModelFeatures, 3)
	if _, err := s.Train(req); err != nil {
		t.Fatalf("at the cap: %v", err)
	}
	lower(t, &maxModelFeatures, 2)
	_, err := s.Train(req)
	if err == nil || statusOf(err, 0) != 400 || !strings.Contains(err.Error(), "3 features; at most 2") {
		t.Fatalf("3 features with the cap at 2: %v, want a 400 naming the cap", err)
	}
}
