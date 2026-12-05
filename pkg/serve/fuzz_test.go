package serve

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// isWithinDir reports whether path is dir or a descendant of it.
func isWithinDir(path, dir string) bool {
	rel, err := filepath.Rel(dir, path)
	if err != nil {
		return false
	}
	return rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

// FuzzTrainBody feeds arbitrary bytes as the raw POST /train body — the
// exact trust boundary an unauthenticated network peer reaches (see this
// pass's NumClass/Rounds finding, which lived here). The only invariant:
// never panic, never hang; a decode or validation error is an ordinary,
// expected response.
func FuzzTrainBody(f *testing.F) {
	f.Add([]byte(`{"params":{"objective":"binary","rounds":5},"features":[[1],[2]],"labels":[0,1]}`))
	f.Add([]byte(`{"params":{"objective":"multiclass","num_class":3},"features":[[1]],"labels":[0]}`))
	f.Add([]byte(`{}`))
	f.Add([]byte(`not json`))
	f.Add([]byte(`{"params":{"num_class":-1}}`))
	h := New(f.TempDir()).Handler()
	f.Fuzz(func(t *testing.T, body []byte) {
		req := httptest.NewRequest(http.MethodPost, "/train", bytes.NewReader(body))
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
	})
}

// FuzzLoadName feeds arbitrary bytes as the ?name= query parameter to
// POST /load — the path-validation trust boundary (path traversal, invalid
// characters). Never panic, never escape the model directory.
func FuzzLoadName(f *testing.F) {
	f.Add("model")
	f.Add("../../etc/passwd")
	f.Add("")
	f.Add(".")
	f.Add("..")
	f.Add("a/b")
	s := New(f.TempDir())
	f.Fuzz(func(t *testing.T, name string) {
		path, err := s.path(name)
		if err == nil && !isWithinDir(path, s.dir) {
			t.Fatalf("path(%q) = %q escapes model dir %q", name, path, s.dir)
		}
	})
}

// FuzzWhyBody feeds arbitrary bodies to /why, /sweep, /tune, /predict,
// /calibrate, /coverage and /counterfactual against a trained, calibrated model. Never panic, and never a 500: every reply must
// encode, so a NaN or infinity that escaped Num would show up here.
func FuzzWhyBody(f *testing.F) {
	f.Add(uint8(0), []byte(`{"features":[[1,null,3],[1e308,-1e308,0]],"cut":0.2}`))
	f.Add(uint8(1), []byte(`{"row":[null,2,3],"feature":1,"margin":-3}`))
	f.Add(uint8(1), []byte(`{"row":[1,2,3],"feature_name":"b"}`))
	f.Add(uint8(2), []byte(`{"features":[[1,2,3],[3,2,1]],"labels":[0,1],"metric":"cost","fp_cost":3}`))
	f.Add(uint8(3), []byte(`{"features":[[null,null,null]],"assess":true}`))
	f.Add(uint8(0), []byte(`{"features":[[]]}`))
	f.Add(uint8(0), []byte(`{"features":[[1,null,3],[1e308,-1e308,0]],"method":"saabas"}`))
	f.Add(uint8(3), []byte(`{"features":[[1,2,3],[null,1,1]],"set":true}`))
	f.Add(uint8(4), []byte(`{"features":[[1,2,3],[3,2,1],[2,2,2]],"labels":[0,1,1],"alpha":0.3,"mode":"marginal"}`))
	f.Add(uint8(5), []byte(`{"features":[[1,2,3],[3,2,1]],"labels":[0,1]}`))
	f.Add(uint8(6), []byte(`{"row":[1,null,3],"rules":{"a":{"fixed":true},"b":{"dir":"down","min":-1e308,"weight":1e300}},"target":1,"n":50}`))
	s := New(f.TempDir())
	X, y := trainData(300)
	for i := range y {
		y[i] = float64(int(y[i]) % 2)
	}
	if _, err := s.Train(TrainRequest{Params: grove.Params{Objective: grove.Binary, Rounds: 10, MaxDepth: 3}, Features: X, Labels: y, FeatureNames: []string{"a", "b", "c"}}); err != nil {
		f.Fatal(err)
	}
	if _, err := s.Calibrate(CalibrateRequest{Features: X[:100], Labels: y[:100]}); err != nil {
		f.Fatal(err)
	}
	h := s.Handler()
	paths := []string{"/why", "/sweep", "/tune", "/predict", "/calibrate", "/coverage", "/counterfactual"}
	f.Fuzz(func(t *testing.T, which uint8, body []byte) {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, paths[int(which)%len(paths)], bytes.NewReader(body)))
		if w.Code == http.StatusInternalServerError {
			t.Fatalf("500: %s", w.Body.String())
		}
		if w.Code == 200 && !json.Valid(w.Body.Bytes()) {
			t.Fatalf("200 with invalid JSON: %q", w.Body.String())
		}
	})
}
