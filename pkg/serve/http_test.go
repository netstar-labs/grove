package serve

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// sendHdr sends body (JSON-encoded, or as is when a string) with extra headers and no Content-Type, as
// curl -d does.
func sendHdr(t *testing.T, h http.Handler, method, path, host string, hdr map[string]string, body any) *httptest.ResponseRecorder {
	t.Helper()
	var buf bytes.Buffer
	switch b := body.(type) {
	case nil:
	case string: // sent as is
		buf.WriteString(b)
	default:
		_ = json.NewEncoder(&buf).Encode(body)
	}
	r := httptest.NewRequest(method, path, &buf)
	if host != "" {
		r.Host = host
	}
	for k, v := range hdr {
		r.Header.Set(k, v)
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, r)
	return w
}

// A browser page on another site must not be able to drive the server: a
// non-safe request marked cross-site, or with a foreign Origin, is refused.
// Requests with neither header (curl, the CLI) pass.
func TestCrossOriginRefused(t *testing.T) {
	X, y := trainData(100)
	req := TrainRequest{Params: grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 3}, Features: X, Labels: y}
	h := New(t.TempDir()).Handler()

	if w := sendHdr(t, h, "POST", "/train", "localhost:8080", map[string]string{"Sec-Fetch-Site": "cross-site"}, req); w.Code != http.StatusForbidden {
		t.Errorf("Sec-Fetch-Site cross-site: %d %s, want 403", w.Code, w.Body)
	}
	if w := sendHdr(t, h, "POST", "/train", "localhost:8080", map[string]string{"Origin": "http://evil.example"}, req); w.Code != http.StatusForbidden {
		t.Errorf("foreign Origin: %d %s, want 403", w.Code, w.Body)
	}
	if w := sendHdr(t, h, "GET", "/model", "localhost:8080", nil, nil); w.Code != http.StatusConflict {
		t.Fatalf("a refused request still trained a model: GET /model = %d, want 409 (no model)", w.Code)
	}
	if w := sendHdr(t, h, "POST", "/train", "localhost:8080", nil, req); w.Code != http.StatusOK {
		t.Errorf("no browser headers: %d %s, want 200", w.Code, w.Body)
	}
	if w := sendHdr(t, h, "POST", "/predict", "localhost:8080", map[string]string{"Origin": "http://localhost:8080", "Sec-Fetch-Site": "same-origin"}, PredictRequest{Features: [][]float64{{0.5, 0.5, 0.5}}}); w.Code != http.StatusOK {
		t.Errorf("same-origin: %d %s, want 200", w.Code, w.Body)
	}
	if w := sendHdr(t, h, "GET", "/model", "localhost:8080", map[string]string{"Origin": "http://evil.example", "Sec-Fetch-Site": "cross-site"}, nil); w.Code != http.StatusOK {
		t.Errorf("GET /model with a foreign Origin: %d, want 200 (a safe method)", w.Code)
	}
}

// A body over the limit is a 413, not a 400: the request is well formed, only
// too large. The limit is lowered here so the test need not send 32 MiB.
func TestBodyTooLarge(t *testing.T) {
	old := maxBody
	maxBody = 200
	defer func() { maxBody = old }()

	h := New(t.TempDir()).Handler()
	small := PredictRequest{Features: [][]float64{{1, 2}}}
	if w := sendHdr(t, h, "POST", "/predict", "", nil, small); w.Code != http.StatusConflict { // no model: 409, past the decoder
		t.Errorf("a body under the limit: %d %s, want 409", w.Code, w.Body)
	}
	big := PredictRequest{Features: make([][]float64, 100)}
	for i := range big.Features {
		big.Features[i] = []float64{1, 2}
	}
	w := sendHdr(t, h, "POST", "/predict", "", nil, big)
	if w.Code != http.StatusRequestEntityTooLarge {
		t.Errorf("a body over the limit: %d %s, want 413", w.Code, w.Body)
	}
	if w := sendHdr(t, h, "POST", "/predict", "", nil, `{"features":[[1,2],`); w.Code != http.StatusBadRequest {
		t.Errorf("truncated JSON: %d %s, want 400", w.Code, w.Body)
	}
}

// shape is a model's total node count and its deepest tree (edges from the
// root), counted here by walking the trees, apart from the server's own count.
func shape(m *grove.Model) (nodes, depth int) {
	for _, round := range m.Rounds {
		for _, t := range round {
			nodes += len(t.Nodes)
			var walk func(i, d int)
			walk = func(i, d int) {
				depth = max(depth, d)
				if n := t.Nodes[i]; !n.Leaf {
					walk(n.Left, d+1)
					walk(n.Right, d+1)
				}
			}
			walk(0, 0)
		}
	}
	return
}

// lower sets a limit to v for the test.
func lower(t *testing.T, p *int, v int) {
	t.Helper()
	old := *p
	*p = v
	t.Cleanup(func() { *p = old })
}

// A /train past the tree or row limit is refused before any fit, with a 400
// that names the limit and the value; one at the limit trains.
func TestTrainWorkLimits(t *testing.T) {
	lower(t, &maxTrainTrees, 12)
	lower(t, &maxTrainRows, 100)
	h := New(t.TempDir()).Handler()
	X, y := trainData(33) // 99 row-classes, one under the limit
	bin := make([]float64, len(y))
	for i, v := range y {
		if v > 0 {
			bin[i] = 1
		}
	}
	multi := func(rounds int) grove.Params {
		return grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: rounds}
	}
	for _, c := range []struct {
		name string
		req  TrainRequest
		want string // "" when it should train
	}{
		{"multiclass at the tree limit", TrainRequest{Params: multi(4), Features: X, Labels: y}, ""},
		{"multiclass over the tree limit", TrainRequest{Params: multi(5), Features: X, Labels: y}, "Rounds 5 x 3 classes = 15 trees; at most 12"},
		{"binary at the tree limit", TrainRequest{Params: grove.Params{Rounds: 12}, Features: X, Labels: bin}, ""},
		{"binary over the tree limit", TrainRequest{Params: grove.Params{Rounds: 13}, Features: X, Labels: bin}, "Rounds 13 = 13 trees; at most 12"},
		{"binary ignores NumClass", TrainRequest{Params: grove.Params{Rounds: 12, NumClass: 1000}, Features: X, Labels: bin}, ""},
		{"huge rounds do not overflow", TrainRequest{Params: grove.Params{Rounds: math.MaxInt}, Features: X, Labels: bin}, "trees; at most 12"},
		{"huge classes do not overflow", TrainRequest{Params: grove.Params{Objective: grove.Multiclass, NumClass: math.MaxInt, Rounds: 2}, Features: X, Labels: y}, "trees; at most 12"},
		{"multiclass rows under the row limit", TrainRequest{Params: multi(1), Features: X, Labels: y}, ""},
		{"multiclass rows over the row limit", TrainRequest{Params: multi(1), Features: append(X[:33:33], X[0]), Labels: append(y[:33:33], y[0])}, "34 rows x 3 classes = 102; at most 100"},
	} {
		w, out := hreq(t, h, "POST", "/train", c.req)
		if c.want == "" {
			if w.Code != http.StatusOK {
				t.Errorf("%s: %d %s, want 200", c.name, w.Code, w.Body)
			}
			continue
		}
		if msg, _ := out["error"].(string); w.Code != http.StatusBadRequest || !strings.Contains(msg, c.want) {
			t.Errorf("%s: %d %s, want 400 containing %q", c.name, w.Code, w.Body, c.want)
		}
	}
	// a refused request changes nothing
	_, before := getModel(t, h)
	hreq(t, h, "POST", "/train", TrainRequest{Params: multi(5), Features: X, Labels: y})
	if _, after := getModel(t, h); after.Hash != before.Hash {
		t.Error("a refused /train replaced the current model")
	}
}

func TestPredictWorkLimit(t *testing.T) {
	lower(t, &maxPredictRows, 12)
	X, y := trainData(200)
	bin := make([]float64, len(y))
	for i, v := range y {
		if v > 0 {
			bin[i] = 1
		}
	}
	rows := func(n int) PredictRequest { return PredictRequest{Features: X[:n]} }
	for _, c := range []struct {
		name   string
		params grove.Params
		labels []float64
		n      int
		want   string
	}{
		{"binary at the limit", grove.Params{Rounds: 3}, bin, 12, ""},
		{"binary over the limit", grove.Params{Rounds: 3}, bin, 13, "13 rows; at most 12"},
		{"multiclass at the limit", grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 3}, y, 4, ""},
		{"multiclass over the limit", grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 3}, y, 5, "5 rows x 3 classes = 15; at most 12"},
		{"regression over the limit", grove.Params{Objective: grove.Regression, Rounds: 3}, y, 13, "13 rows; at most 12"},
	} {
		h := New(t.TempDir()).Handler()
		if w, _ := hreq(t, h, "POST", "/train", TrainRequest{Params: c.params, Features: X, Labels: c.labels}); w.Code != 200 {
			t.Fatalf("%s: train: %d %s", c.name, w.Code, w.Body)
		}
		w, out := hreq(t, h, "POST", "/predict", rows(c.n))
		if c.want == "" {
			if w.Code != http.StatusOK {
				t.Errorf("%s: %d %s, want 200", c.name, w.Code, w.Body)
			}
			continue
		}
		if msg, _ := out["error"].(string); w.Code != http.StatusBadRequest || !strings.Contains(msg, c.want) {
			t.Errorf("%s: %d %s, want 400 containing %q", c.name, w.Code, w.Body, c.want)
		}
	}
}

// /why is limited by rows x nodes x depth beside the older rows x features.
func TestWhyWorkLimit(t *testing.T) {
	dir := t.TempDir()
	X, y := trainData(300)
	s := New(dir)
	h := s.Handler()
	if w, _ := hreq(t, h, "POST", "/train", TrainRequest{Params: grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 8, MaxDepth: 3}, Features: X, Labels: y, Save: "m"}); w.Code != 200 {
		t.Fatalf("train: %d %s", w.Code, w.Body)
	}
	m, err := grove.LoadFile(filepath.Join(dir, "m.json"))
	if err != nil {
		t.Fatal(err)
	}
	nodes, depth := shape(m)
	per := nodes * depth
	lower(t, &maxWhyTreeWork, 5*per) // five rows
	if w, out := hreq(t, h, "POST", "/why", WhyRequest{Features: X[:5]}); w.Code != 200 {
		t.Errorf("at the limit: %d %v, want 200", w.Code, out)
	}
	w, out := hreq(t, h, "POST", "/why", WhyRequest{Features: X[:6]})
	want := fmt.Sprintf("6 rows x %d nodes x depth %d = %d; at most %d", nodes, depth, 6*per, 5*per)
	if msg, _ := out["error"].(string); w.Code != http.StatusBadRequest || !strings.Contains(msg, want) {
		t.Errorf("over the limit: %d %v, want 400 containing %q", w.Code, out, want)
	}
	// the rows x features limit still holds when the model limit does not
	lower(t, &maxWhyTreeWork, math.MaxInt)
	tooMany := make([][]float64, 10000/3+1)
	for i := range tooMany {
		tooMany[i] = X[0]
	}
	if w, out := hreq(t, h, "POST", "/why", WhyRequest{Features: tooMany}); w.Code != http.StatusBadRequest || !strings.Contains(fmt.Sprint(out), "at most 3333 per request") {
		t.Errorf("rows x features: %d %v", w.Code, out)
	}
}

// The limits stay at least 100 times the largest use in the docs (see limits.go
// for where each figure comes from), and the documented requests pass them.
func TestWorkLimitsHeadroom(t *testing.T) {
	for _, c := range []struct {
		name         string
		limit, using int
	}{
		{"train trees", maxTrainTrees, 3000},
		{"train rows x classes", maxTrainRows, 6160 * 3},
		{"predict rows x classes", maxPredictRows, 5187},
		{"why rows x nodes x depth", maxWhyTreeWork, 2 * 9706 * 4},
		{"train nodes", maxTrainNodes, 9706}, // the largest example model
		// the largest documented HTTP requests (latency README): a /train of
		// 3000 rows x 5 features x 200 trees at depth 5, a /predict of 1000 rows
		{"train rows x features x trees x depth", maxTrainWork, 3000 * 5 * 200 * 5},
		{"predict rows x trees x depth", maxPredictWork, 1000 * 200 * 5},
	} {
		if c.limit < 100*c.using {
			t.Errorf("%s: limit %d is under 100 x the documented %d", c.name, c.limit, c.using)
		}
	}
	// The slowest fit measured per unit over many features was 13.4 ns per row x
	// feature x tree x depth (256 rows x 20000 features, depth 6, on an arm64
	// laptop); 1000+ rows of few features run 1.6 to 7. A /train at the limit
	// must stay near a minute even in that shape. (Deep trees over one feature
	// ran 27 ns; maxTrainNodes bounds that shape.)
	if s := float64(maxTrainWork) * 13.4e-9; s > 75 {
		t.Errorf("a /train at the limit can run about %.0f s in the slowest shape measured", s)
	}
	// the docs' own requests, at the real limits: the howto /train body, and
	// /why on a model near the largest example
	X, y := trainData(300)
	h := New(t.TempDir()).Handler()
	if w, out := hreq(t, h, "POST", "/train", TrainRequest{Params: grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 120, MaxDepth: 4}, Features: X, Labels: y, Classes: []string{"low", "mid", "high"}, Save: "demo"}); w.Code != 200 {
		t.Fatalf("howto /train: %d %v", w.Code, out)
	}
	if w, out := hreq(t, h, "POST", "/why", WhyRequest{Features: X[:2]}); w.Code != 200 {
		t.Errorf("/why on 2 rows: %d %v", w.Code, out)
	}
}

// /predict decides a Binary class by the raw score (class 1 when raw >= 0), as
// PredictClass does. A raw score of -1e-17 has P = 0.5 exactly; the class is
// still 0. A row too short for the model has no raw score and is class 0, as
// in the library.
func TestPredictBinaryClassIsRaw(t *testing.T) {
	dir := t.TempDir()
	model := `{"version":1,"objective":"binary","num_class":1,"num_feature":1,"base":[-1e-17],"learning_rate":0.1,"rounds":[]}`
	if err := os.WriteFile(filepath.Join(dir, "tiny.json"), []byte(model), 0o644); err != nil {
		t.Fatal(err)
	}
	h := New(dir).Handler()
	if w, _ := hreq(t, h, "POST", "/load?name=tiny", nil); w.Code != 200 {
		t.Fatalf("load: %d %s", w.Code, w.Body)
	}
	var pr PredictResponse
	w := sendHdr(t, h, "POST", "/predict", "", nil, `{"features":[[0],[7],[]]}`)
	if w.Code != 200 {
		t.Fatalf("predict: %d %s", w.Code, w.Body)
	}
	if err := json.Unmarshal(w.Body.Bytes(), &pr); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(pr.Classes, []int{0, 0, 0}) || pr.Probabilities[0][0] != 0.5 || pr.Probabilities[2][0] != 0.5 {
		t.Errorf("classes %v, probabilities %v, want classes [0 0 0] and P 0.5 for rows 1 and 3", pr.Classes, pr.Probabilities)
	}
	m, err := grove.LoadFile(filepath.Join(dir, "tiny.json"))
	if err != nil {
		t.Fatal(err)
	}
	if c := m.PredictClass([]float64{0}); c != 0 {
		t.Errorf("PredictClass = %d, want 0", c)
	}
}

// Cost follows the product of the request's sizes, so /train caps rows x
// features x trees x depth and /predict rows x trees x depth: a small body
// cannot ask for a long fit, and a big model cannot make a /predict of allowed
// rows run long. At the limit a request still runs.
func TestRowsTimesTreesLimits(t *testing.T) {
	lower(t, &maxTrainWork, 300)   // 25 rows x 3 features x 4 trees x depth 1
	lower(t, &maxPredictWork, 100) // 25 rows x 4 trees x depth 1
	X, y := trainData(40)
	bin := make([]float64, len(y))
	for i, v := range y {
		if v > 0 {
			bin[i] = 1
		}
	}
	h := New(t.TempDir()).Handler()
	train := func(n, rounds int) (int, string) {
		w, out := hreq(t, h, "POST", "/train", TrainRequest{Params: grove.Params{Rounds: rounds, MaxDepth: 1}, Features: X[:n], Labels: bin[:n]})
		msg, _ := out["error"].(string)
		return w.Code, msg
	}
	if code, msg := train(25, 4); code != 200 {
		t.Fatalf("train at the limit: %d %s, want 200", code, msg)
	}
	if code, msg := train(26, 4); code != 400 || !strings.Contains(msg, "26 rows x 3 features x 4 trees x depth 1 = 312; at most 300") {
		t.Errorf("train over the limit: %d %q, want 400 naming the product", code, msg)
	}
	if w, out := hreq(t, h, "POST", "/predict", PredictRequest{Features: X[:25]}); w.Code != 200 {
		t.Errorf("predict at the limit: %d %v, want 200", w.Code, out)
	}
	w, out := hreq(t, h, "POST", "/predict", PredictRequest{Features: X[:26]})
	if msg, _ := out["error"].(string); w.Code != 400 || !strings.Contains(msg, "26 rows x 4 trees x depth 1 = 104; at most 100") {
		t.Errorf("predict over the limit: %d %v, want 400 naming the product", w.Code, out)
	}
}

// TestLabelledWorkLimit: /tune, /calibrate and /coverage score every row they
// are sent, as /predict does, so they take /predict's limits.
func TestLabelledWorkLimit(t *testing.T) {
	lower(t, &maxPredictRows, 12)
	X, y := trainData(200)
	for i := range y {
		y[i] = min(y[i], 1)
	}
	h := New(t.TempDir()).Handler()
	if w, _ := hreq(t, h, "POST", "/train", TrainRequest{Params: grove.Params{Rounds: 3}, Features: X, Labels: y}); w.Code != 200 {
		t.Fatalf("train: %d %s", w.Code, w.Body)
	}
	if w, _ := hreq(t, h, "POST", "/calibrate", CalibrateRequest{Features: X[:12], Labels: y[:12]}); w.Code != 200 {
		t.Fatalf("calibrate at the limit: %d %s", w.Code, w.Body)
	}
	for _, path := range []string{"/tune", "/calibrate", "/coverage"} {
		w, _ := hreq(t, h, "POST", path, map[string]any{"features": X[:13], "labels": y[:13]})
		if w.Code != http.StatusBadRequest || !strings.Contains(w.Body.String(), "13 rows; at most 12") {
			t.Errorf("%s with 13 rows: %d %s, want 400 naming the limit", path, w.Code, w.Body)
		}
	}
}

// TestBodyCapSize: the real cap is 32 MiB. Decoding takes up to about 41 times
// a hostile body's size in memory (millions of tiny rows, `[[null],[],...]`),
// so the cap is what bounds one request's memory: a body just over 32 MiB is a
// 413, one just under it is decoded.
func TestBodyCapSize(t *testing.T) {
	h := New(t.TempDir()).Handler()
	body := func(n int) string { // a valid /predict body of exactly n bytes, padded with spaces
		const a, b = `{"features":`, `[[1,2]]}`
		return a + strings.Repeat(" ", n-len(a)-len(b)) + b
	}
	if w := sendHdr(t, h, "POST", "/predict", "", nil, body(32<<20)); w.Code != http.StatusConflict { // no model: 409, past the decoder
		t.Errorf("a body of 32 MiB: %d, want 409", w.Code)
	}
	if w := sendHdr(t, h, "POST", "/predict", "", nil, body(32<<20+1)); w.Code != http.StatusRequestEntityTooLarge {
		t.Errorf("a body of 32 MiB + 1: %d, want 413", w.Code)
	}
}
