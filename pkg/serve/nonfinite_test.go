package serve

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// overflowModel is a Regression model Load accepts whose prediction is +Inf:
// base and both leaves are near the largest float, so their sum overflows.
const overflowModel = `{"version":1,"objective":"regression","num_class":1,"num_feature":2,"base":[1.7e308],"learning_rate":0.1,` +
	`"rounds":[[{"nodes":[{"f":0,"t":0.5,"l":1,"r":2,"c":1},{"leaf":true,"v":1.7e308,"c":3},{"leaf":true,"v":1.7e308,"c":4}]}]]}`

// A row the model scores as ±Inf or NaN is the model's fault: /predict, /why
// and /sweep answer a 500 that names the model by its hash and the row, not
// "json: unsupported value".
func TestNonFiniteScoreNamesTheModel(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "big.json"), []byte(overflowModel), 0o644); err != nil {
		t.Fatal(err)
	}
	s := New(dir)
	mi, err := s.Load("big")
	if err != nil {
		t.Fatal(err)
	}
	h := s.Handler()
	for path, body := range map[string]string{
		"/predict": `{"features":[[0.25,1]]}`,
		"/why":     `{"features":[[0.25,1]]}`,
		"/sweep":   `{"row":[0.25,1],"feature":0}`,
	} {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest("POST", path, strings.NewReader(body)))
		var reply struct{ Error string }
		_ = json.Unmarshal(w.Body.Bytes(), &reply)
		if w.Code != http.StatusInternalServerError || !strings.Contains(reply.Error, "model "+mi.Hash) ||
			!strings.Contains(reply.Error, "row 0") || !strings.Contains(reply.Error, "not a finite number") {
			t.Errorf("%s: %d %s; want 500 naming model %s, row 0, not a finite number", path, w.Code, w.Body, mi.Hash)
		}
	}
}

// A model whose gains are each finite but sum past the float range has an
// importance that cannot be encoded. Load refuses it, so /load fails without
// swapping the model, and GET /model keeps answering for the one before.
func TestLoadRefusesOverflowingGains(t *testing.T) {
	const bad = `{"version":1,"objective":"regression","num_class":1,"num_feature":1,"base":[0],"learning_rate":0.1,"rounds":[[{"nodes":[` +
		`{"f":0,"t":0.5,"l":1,"r":2,"g":1e308},{"f":0,"t":0.25,"l":3,"r":4,"g":1e308},{"leaf":true,"v":1},{"leaf":true,"v":1},{"leaf":true,"v":1}]}]]}`
	dir := t.TempDir()
	for name, body := range map[string]string{"ok": overflowModel, "bad": bad} {
		if err := os.WriteFile(filepath.Join(dir, name+".json"), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	s := New(dir)
	mi, err := s.Load("ok")
	if err != nil {
		t.Fatal(err)
	}
	h := s.Handler()
	w, out := hreq(t, h, "POST", "/load?name=bad", nil)
	if msg, _ := out["error"].(string); w.Code == http.StatusOK || !strings.Contains(msg, "sum past the float64 range") {
		t.Errorf("/load of the overflowing model: %d %v, want a refusal", w.Code, out)
	}
	if w, out := hreq(t, h, "GET", "/model", nil); w.Code != http.StatusOK || out["hash"] != mi.Hash {
		t.Errorf("GET /model after the refused load: %d %v, want the model before (%s)", w.Code, out, mi.Hash)
	}
}

// /calibrate on a model whose scores are NaN is the model's fault, as /predict
// is: a 500 that names the model by its hash and the row, not a 400 with the
// encoder's "json: unsupported value: NaN".
func TestCalibrateNonFiniteScoresNamesTheModel(t *testing.T) {
	// two rounds of 1e308 on class 0 sum to +Inf, and the softmax of that is NaN
	leaf := func(v string) string { return `{"nodes":[{"leaf":true,"v":` + v + `}]}` }
	round := `[` + leaf("1e308") + `,` + leaf("0") + `,` + leaf("0") + `]`
	const head = `{"version":1,"objective":"multiclass","num_class":3,"num_feature":1,"base":[0,0,0],"learning_rate":0.1,"rounds":[`
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "nan.json"), []byte(head+round+","+round+"]}"), 0o644); err != nil {
		t.Fatal(err)
	}
	s := New(dir)
	mi, err := s.Load("nan")
	if err != nil {
		t.Fatal(err)
	}
	X := make([][]float64, 20)
	y := make([]float64, 20)
	for i := range X {
		X[i] = []float64{float64(i)}
	}
	w, out := hreq(t, s.Handler(), "POST", "/calibrate", map[string]any{"features": X, "labels": y})
	msg, _ := out["error"].(string)
	if w.Code != http.StatusInternalServerError || !strings.Contains(msg, "model "+mi.Hash) || !strings.Contains(msg, "row 0") || !strings.Contains(msg, "not a finite number") {
		t.Errorf("/calibrate: %d %v; want 500 naming model %s and row 0", w.Code, out, mi.Hash)
	}
	if _, h := s.snapshot(); h != mi.Hash {
		t.Error("a refused /calibrate replaced the current model")
	}
}
