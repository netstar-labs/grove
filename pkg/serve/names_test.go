package serve

import (
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// A feature or class name comes back in every reply that names one, so /train
// takes none over grove.MaxNameBytes: a 400 before any fit, which names the
// limit. A name at the limit trains.
func TestTrainNameLength(t *testing.T) {
	X, y := trainData(30)
	bin := make([]float64, len(y))
	for i, v := range y {
		if v > 0 {
			bin[i] = 1
		}
	}
	h := New(t.TempDir()).Handler()
	train := func(feature, class string) (int, string) {
		w, out := hreq(t, h, "POST", "/train", TrainRequest{Params: grove.Params{Rounds: 2}, Features: X, Labels: bin,
			FeatureNames: []string{feature, "b", "c"}, Classes: []string{class, "other"}})
		msg, _ := out["error"].(string)
		return w.Code, msg
	}
	at, over := strings.Repeat("x", grove.MaxNameBytes), strings.Repeat("x", grove.MaxNameBytes+1)
	if code, msg := train(at, at); code != http.StatusOK {
		t.Fatalf("names at the limit: %d %s", code, msg)
	}
	for name, c := range map[string][2]string{"feature_names": {over, "a"}, "classes": {"a", over}} {
		want := fmt.Sprintf("%s has a name of %d bytes; at most %d", name, grove.MaxNameBytes+1, grove.MaxNameBytes)
		if code, msg := train(c[0], c[1]); code != http.StatusBadRequest || !strings.Contains(msg, want) {
			t.Errorf("%s over the limit: %d %q, want a 400 with %q", name, code, msg, want)
		}
	}
}
