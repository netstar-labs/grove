package serve

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math/rand"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// trainData builds a small separable 3-class set: class from x0 (and x1).
func trainData(n int) ([][]float64, []float64) {
	rng := rand.New(rand.NewSource(1))
	X := make([][]float64, n)
	y := make([]float64, n)
	for i := range X {
		x := []float64{rng.Float64(), rng.Float64(), rng.Float64()}
		c := 0.0
		if x[0] > 0.66 {
			c = 2
		} else if x[0] > 0.33 {
			c = 1
		}
		X[i], y[i] = x, c
	}
	return X, y
}

// post is a tiny JSON HTTP helper against a handler.
func hreq(t *testing.T, h http.Handler, method, path string, body any) (*httptest.ResponseRecorder, map[string]any) {
	t.Helper()
	var buf bytes.Buffer
	if body != nil {
		_ = json.NewEncoder(&buf).Encode(body)
	}
	r := httptest.NewRequest(method, path, &buf)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, r)
	var out map[string]any
	if w.Body.Len() > 0 {
		_ = json.Unmarshal(w.Body.Bytes(), &out)
	}
	return w, out
}

func TestConnectorFlow(t *testing.T) {
	dir := t.TempDir()
	X, y := trainData(1200)

	// 1. receive raw data → train → save (server A)
	a := New(dir).Handler()
	w, out := hreq(t, a, "POST", "/train", TrainRequest{
		Params:   grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 80, MaxDepth: 4},
		Features: X, Labels: y,
		Classes: []string{"low", "mid", "high"},
		Save:    "demo",
	})
	if w.Code != 200 {
		t.Fatalf("train: %d %v", w.Code, out)
	}
	if out["saved"] != "demo" || out["trees"].(float64) == 0 {
		t.Fatalf("train response: %v", out)
	}

	// 2. reload into a FRESH server (proves save/load round-trips through disk)
	b := New(dir).Handler()
	if w, out := hreq(t, b, "POST", "/load?name=demo", nil); w.Code != 200 || out["num_class"].(float64) != 3 {
		t.Fatalf("load: %d %v", w.Code, out)
	}

	// 3. predict on the reloaded model → model response with class labels
	w, _ = hreq(t, b, "POST", "/predict", PredictRequest{Features: [][]float64{
		{0.1, 0.5, 0.5}, // low
		{0.5, 0.5, 0.5}, // mid
		{0.9, 0.5, 0.5}, // high
	}})
	if w.Code != 200 {
		t.Fatalf("predict: %d", w.Code)
	}
	var pr PredictResponse
	_ = json.Unmarshal(w.Body.Bytes(), &pr)
	if len(pr.Labels) != 3 || pr.Labels[0] != "low" || pr.Labels[2] != "high" {
		t.Fatalf("predict labels = %v, want [low mid high]", pr.Labels)
	}

	// 4. GET /model metadata
	if w, out := hreq(t, b, "GET", "/model", nil); w.Code != 200 || out["num_feature"].(float64) != 3 {
		t.Fatalf("model info: %d %v", w.Code, out)
	}
}

func TestConnectorErrors(t *testing.T) {
	h := New(t.TempDir()).Handler()
	// predict with no model loaded → 409
	if w, _ := hreq(t, h, "POST", "/predict", PredictRequest{Features: [][]float64{{1, 2}}}); w.Code != http.StatusConflict {
		t.Errorf("predict-no-model code = %d, want 409", w.Code)
	}
	// load a missing model → 404
	if w, _ := hreq(t, h, "POST", "/load?name=nope", nil); w.Code != http.StatusNotFound {
		t.Errorf("load-missing code = %d, want 404", w.Code)
	}
	// path-traversal model name rejected
	if _, err := New(t.TempDir()).path("../../etc/passwd"); err == nil {
		t.Error("path traversal name should be rejected")
	}
	// an invalid name (fails path()'s own validation, never touches disk) is
	// a bad request, distinct from a valid name with no file behind it (404
	// above) — the two used to be conflated into a single 404.
	if w, _ := hreq(t, h, "POST", "/load?name=..%2F..%2Fetc%2Fpasswd", nil); w.Code != http.StatusBadRequest {
		t.Errorf("load-invalid-name code = %d, want 400", w.Code)
	}
}

// /train refuses feature_names or classes that do not fit the model, before
// fitting: a wrong count would be accepted, and name lookups would fail later.
func TestTrainNamesMustFit(t *testing.T) {
	X, y := trainData(300) // 3 features, classes 0..2
	bin := make([]float64, len(y))
	for i, v := range y {
		if v > 0 {
			bin[i] = 1
		}
	}
	multi := grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 3}
	binary := grove.Params{Objective: grove.Binary, Rounds: 3}
	regr := grove.Params{Objective: grove.Regression, Rounds: 3}
	abc := []string{"a", "b", "c"}
	for _, c := range []struct {
		name string
		req  TrainRequest
		want string // "" when it should train
	}{
		{"names fit", TrainRequest{Params: multi, Features: X, Labels: y, FeatureNames: abc, Classes: abc}, ""},
		{"binary classes fit", TrainRequest{Params: binary, Features: X, Labels: bin, Classes: []string{"no", "yes"}}, ""},
		{"default objective is binary", TrainRequest{Params: grove.Params{Rounds: 3}, Features: X, Labels: bin, Classes: []string{"no", "yes"}}, ""},
		{"too few names", TrainRequest{Params: multi, Features: X, Labels: y, FeatureNames: []string{"a"}}, "feature_names"},
		{"too many names", TrainRequest{Params: multi, Features: X, Labels: y, FeatureNames: []string{"a", "b", "c", "d"}}, "feature_names"},
		{"duplicate names", TrainRequest{Params: multi, Features: X, Labels: y, FeatureNames: []string{"a", "b", "a"}}, "duplicate"},
		{"too few classes", TrainRequest{Params: multi, Features: X, Labels: y, Classes: []string{"x", "y"}}, "classes"},
		{"binary, one class", TrainRequest{Params: binary, Features: X, Labels: bin, Classes: []string{"no"}}, "classes"},
		{"binary, three classes", TrainRequest{Params: binary, Features: X, Labels: bin, Classes: abc}, "classes"},
		{"regression with classes", TrainRequest{Params: regr, Features: X, Labels: y, Classes: []string{"a"}}, "classes"},
	} {
		w, out := hreq(t, New(t.TempDir()).Handler(), "POST", "/train", c.req)
		if c.want == "" {
			if w.Code != http.StatusOK {
				t.Errorf("%s: %d %s, want 200", c.name, w.Code, w.Body)
			}
			continue
		}
		if msg, _ := out["error"].(string); w.Code != http.StatusBadRequest || !strings.Contains(msg, c.want) {
			t.Errorf("%s: %d %s, want 400 mentioning %q", c.name, w.Code, w.Body, c.want)
		}
	}
	// a refused request changes nothing: the current model stays
	h := New(t.TempDir()).Handler()
	if w, _ := hreq(t, h, "POST", "/train", TrainRequest{Params: multi, Features: X, Labels: y}); w.Code != http.StatusOK {
		t.Fatalf("train: %d %s", w.Code, w.Body)
	}
	_, before := getModel(t, h)
	hreq(t, h, "POST", "/train", TrainRequest{Params: multi, Features: X, Labels: y, FeatureNames: []string{"a"}})
	if _, after := getModel(t, h); after.Hash != before.Hash {
		t.Error("a refused /train replaced the current model")
	}
}

// /train takes groups beside params (grove.FitGrouped): the saved model
// records how many groups were held out, and a bad list is a 400.
func TestTrainValGroups(t *testing.T) {
	dir := t.TempDir()
	X, y := trainData(600)
	groups := make([]int, len(X))
	for i := range groups {
		groups[i] = i / 6 // 100 groups
	}
	h := New(dir).Handler()
	p := grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 300, MaxDepth: 3, EarlyStop: 10, ValFraction: 0.2}
	if w, out := hreq(t, h, "POST", "/train", TrainRequest{Params: p, Features: X, Labels: y, Groups: groups, Save: "g"}); w.Code != 200 {
		t.Fatalf("train: %d %v", w.Code, out)
	}
	m, err := grove.LoadFile(filepath.Join(dir, "g.json"))
	if err != nil {
		t.Fatal(err)
	}
	if pv := m.Provenance; pv.ValGroups != 20 || pv.TrainRows != 480 {
		t.Errorf("provenance: %d groups held, %d rows trained", pv.ValGroups, pv.TrainRows)
	}
	if w, out := hreq(t, h, "POST", "/train", TrainRequest{Params: p, Features: X, Labels: y, Groups: groups[1:]}); w.Code != 400 {
		t.Errorf("short groups: %d %v, want 400", w.Code, out)
	}
}

// monotone reaches FitWith; /model shows it; a bad constraint is a 400.
func TestTrainMonotone(t *testing.T) {
	X, y := trainData(300)
	h := New(t.TempDir()).Handler()
	p := grove.Params{Objective: grove.Regression, Rounds: 20, MaxDepth: 3}
	mono := make([]int, len(X[0]))
	mono[0] = 1
	if w, out := hreq(t, h, "POST", "/train", TrainRequest{Params: p, Features: X, Labels: y, Monotone: mono}); w.Code != 200 {
		t.Fatalf("train: %d %v", w.Code, out)
	}
	w, out := hreq(t, h, "GET", "/model", nil)
	if w.Code != 200 || !strings.Contains(w.Body.String(), `"monotone":[1,`) {
		t.Errorf("model: %d %v", w.Code, out)
	}
	mono[1] = 3
	if w, out := hreq(t, h, "POST", "/train", TrainRequest{Params: p, Features: X, Labels: y, Monotone: mono}); w.Code != 400 || !strings.Contains(fmt.Sprint(out), "monotone constraint 1 is 3") {
		t.Errorf("bad constraint: %d %v, want 400", w.Code, out)
	}
}

// weights reach FitWith beside groups; bad weights are a 400.
func TestTrainWeights(t *testing.T) {
	dir := t.TempDir()
	X, y := trainData(600)
	groups, weights := make([]int, len(X)), make([]float64, len(X))
	for i := range groups {
		groups[i], weights[i] = i/6, float64(i%3) // a third weigh 0
	}
	h := New(dir).Handler()
	p := grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 300, MaxDepth: 3, EarlyStop: 10, ValFraction: 0.2}
	if w, out := hreq(t, h, "POST", "/train", TrainRequest{Params: p, Features: X, Labels: y, Groups: groups, Weights: weights, Save: "w"}); w.Code != 200 {
		t.Fatalf("train: %d %v", w.Code, out)
	}
	m, err := grove.LoadFile(filepath.Join(dir, "w.json"))
	if err != nil {
		t.Fatal(err)
	}
	want, err := grove.FitWith(X, y, grove.Options{Params: p, Groups: groups, Weights: weights})
	if err != nil {
		t.Fatal(err)
	}
	if pv, wv := m.Provenance, want.Provenance; !pv.Weighted || pv.ValGroups != 20 || pv.ZeroWeightRows != wv.ZeroWeightRows || pv.ZeroWeightRows == 0 || m.TreeCount() != want.TreeCount() {
		t.Errorf("provenance %+v, want %+v; trees %d, want %d", pv, wv, m.TreeCount(), want.TreeCount())
	}
	weights[5] = -2
	if w, out := hreq(t, h, "POST", "/train", TrainRequest{Params: p, Features: X, Labels: y, Weights: weights}); w.Code != 400 || !strings.Contains(fmt.Sprint(out), "weight 5 is -2") {
		t.Errorf("negative weight: %d %v, want 400", w.Code, out)
	}
}
