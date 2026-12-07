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
