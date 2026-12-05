package serve

import (
	"bytes"
	"encoding/json"
	"math"
	"math/rand"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// whyRows builds a binary set over (age, ips, noise): bad when age < 100 and
// ips > 20, with 3% label noise. Every tenth row has ips missing. The rows
// go out as JSON text, so a missing value travels as null, as a client sends it.
func whyRows(seed int64, n int) (body []any, X [][]float64, y []float64) {
	rng := rand.New(rand.NewSource(seed))
	for i := 0; i < n; i++ {
		age, ips := float64(1+rng.Intn(1000)), float64(1+rng.Intn(50))
		lbl := 0.0
		if (age < 100 && ips > 20) || rng.Float64() < 0.03 {
			lbl = 1
		}
		row := []any{age, ips, rng.Float64()}
		x := []float64{age, ips, row[2].(float64)}
		if i%10 == 0 {
			row[1], x[1] = nil, math.NaN()
		}
		body, X, y = append(body, row), append(X, x), append(y, lbl)
	}
	return body, X, y
}

// call posts a raw JSON body and decodes the reply into out (if non-nil).
func call(t *testing.T, h http.Handler, path string, body any, out any) int {
	t.Helper()
	b, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", path, bytes.NewReader(b)))
	if out != nil && w.Code == 200 {
		if err := json.Unmarshal(w.Body.Bytes(), out); err != nil {
			t.Fatalf("%s: reply is not JSON: %v\n%s", path, err, w.Body.String())
		}
	}
	return w.Code
}

// whyServer trains a binary model over HTTP from rows with nulls, saves it,
// and returns the handler, the model loaded back from disk (the reference
// every reply is checked against) and the training data.
func whyServer(t *testing.T) (http.Handler, *grove.Model, string, [][]float64, []float64) {
	t.Helper()
	dir := t.TempDir()
	h := New(dir).Handler()
	body, X, y := whyRows(1, 2000)
	var tr TrainResponse
	if c := call(t, h, "/train", map[string]any{
		"params":        map[string]any{"objective": "binary", "Rounds": 40, "MaxDepth": 4},
		"features":      body,
		"labels":        y,
		"feature_names": []string{"age", "ips", "noise"},
		"classes":       []string{"benign", "bad"},
		"save":          "m",
	}, &tr); c != 200 {
		t.Fatalf("train: %d", c)
	}
	m, err := grove.LoadFile(filepath.Join(dir, "m.json"))
	if err != nil {
		t.Fatal(err)
	}
	if want, _ := m.Sum(); tr.Hash != want {
		t.Fatalf("train hash %q, saved model's %q", tr.Hash, want)
	}
	return h, m, dir, X, y
}

func TestNullIsMissingInTraining(t *testing.T) {
	h, m, _, X, _ := whyServer(t)
	// Before Matrix, null decoded as 0: the model would have seen 200 zeros
	// for ips, Lo 0 and no missing values.
	if r := m.Ranges[1]; r.Missing != 200 || r.Lo != 1 || r.Seen != 1800 {
		t.Fatalf("ips range %+v, want 200 missing, lo 1, 1800 seen", r)
	}
	var mi ModelInfo
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/model", nil))
	if err := json.Unmarshal(w.Body.Bytes(), &mi); err != nil || w.Code != 200 {
		t.Fatalf("model: %d %v", w.Code, err)
	}
	if want, _ := m.Sum(); mi.Hash != want {
		t.Errorf("model hash %q, want %q", mi.Hash, want)
	}
	if len(mi.Ranges) != 3 || mi.Ranges[1].Missing != 200 || mi.Provenance == nil || mi.Provenance.Rows != len(X) {
		t.Errorf("model info ranges %v provenance %+v", mi.Ranges, mi.Provenance)
	}
	if mi.Provenance != nil && mi.Provenance.Sketch != nil {
		t.Error("model info should omit the overlap sketch")
	}
}

func TestPredictAssess(t *testing.T) {
	h, _, _, _, _ := whyServer(t)
	var pr PredictResponse
	rows := []any{[]any{50, 30, 0.5}, []any{5000, 30, 0.5}, []any{50, nil, 0.5}}
	if c := call(t, h, "/predict", map[string]any{"features": rows, "assess": true}, &pr); c != 200 {
		t.Fatalf("predict: %d", c)
	}
	// ips is missing in training, so a missing ips is learned at most nodes;
	// the status for row 3 is whatever Assess says, checked in TestWhyMatchesLibrary.
	if len(pr.Status) != 3 || pr.Status[0] != "determined" || pr.Status[1] != "outsideScope" {
		t.Fatalf("status %v", pr.Status)
	}
	var loose map[string]any
	if call(t, h, "/predict", map[string]any{"features": rows}, &loose); loose["status"] != nil {
		t.Error("predict without assess returned status")
	}
}

// TestWhyMatchesLibrary checks every field of /why against the library run
// directly on the same model.
func TestWhyMatchesLibrary(t *testing.T) {
	h, m, _, _, _ := whyServer(t)
	body, X, _ := whyRows(2, 60)
	body = append(body, []any{5000, 30, 0.5}, []any{50, nil, 0.5})
	X = append(X, []float64{5000, 30, 0.5}, []float64{50, math.NaN(), 0.5})
	for _, margin := range []float64{0, -1.5, 2} {
		var wr WhyResponse
		if c := call(t, h, "/why", map[string]any{"features": body, "margin": margin}, &wr); c != 200 {
			t.Fatalf("why: %d", c)
		}
		// decode again loosely, to see nulls and strings as the client does
		var loose struct{ Rows []map[string]any }
		b, _ := json.Marshal(map[string]any{"features": body, "margin": margin})
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest("POST", "/why", bytes.NewReader(b)))
		json.Unmarshal(w.Body.Bytes(), &loose)

		if len(wr.Rows) != len(X) || len(wr.Notes) != 0 {
			t.Fatalf("rows %d notes %v", len(wr.Rows), wr.Notes)
		}
		for i, x := range X {
			r := wr.Rows[i]
			wantClass := 0
			if m.RawScore(x, 0) >= margin {
				wantClass = 1
			}
			if r.Class == nil || *r.Class != wantClass || r.Label != []string{"benign", "bad"}[wantClass] {
				t.Errorf("margin %g row %d: class %v %q, want %d", margin, i, r.Class, r.Label, wantClass)
			}
			if p := m.Predict(x)[0]; len(r.Probabilities) != 1 || r.Probabilities[0] != p {
				t.Errorf("row %d: probabilities %v, want [%g]", i, r.Probabilities, p)
			}
			a, _ := m.Assess(x)
			if r.Status != a.Status.String() || len(r.Issues) != len(a.Issues) {
				t.Errorf("row %d: status %s %d issues, want %s %d", i, r.Status, len(r.Issues), a.Status, len(a.Issues))
			}
			e, _ := m.Explain(x, 0)
			sum := r.Explanation.Bias
			for _, c := range r.Explanation.Contribs {
				sum += c.Delta
			}
			if r.Explanation.Raw != e.Raw || r.Explanation.Bias != e.Bias || len(r.Explanation.Contribs) != len(e.Contribs) || math.Abs(sum-e.Raw) > 1e-9 {
				t.Errorf("row %d: explanation %+v, library %+v", i, r.Explanation, e)
			}
			fl, _ := m.Flips(x, margin)
			k := 0
			for _, f := range fl {
				if f.Down == nil && f.Up == nil && f.Missing < 0 && len(f.Fills) == 0 {
					continue
				}
				o := r.Flips[k]
				k++
				if o.Feature != f.Feature || (o.Down == nil) != (f.Down == nil) || (o.Up == nil) != (f.Up == nil) || len(o.Fills) != len(f.Fills) {
					t.Errorf("row %d flip %d: %+v, library %+v", i, k, o, f)
					continue
				}
				if f.Down != nil && (float64(o.Down.Hi) != f.Down.Hi || o.Down.To != f.Down.To) {
					t.Errorf("row %d: down %+v, library %+v", i, o.Down, f.Down)
				}
				if f.Up != nil && (float64(o.Up.Lo) != f.Up.Lo || o.Up.To != f.Up.To) {
					t.Errorf("row %d: up %+v, library %+v", i, o.Up, f.Up)
				}
				if (o.Missing == nil) != (f.Missing < 0) {
					t.Errorf("row %d: missing %v, library %d", i, o.Missing, f.Missing)
				}
			}
			if k != len(r.Flips) {
				t.Errorf("row %d: %d flips, library has %d with a move", i, len(r.Flips), k)
			}
		}
		// the missing ips travels back as null, in the explanation and the flips
		last := loose.Rows[len(X)-1]
		for _, f := range last["flips"].([]any) {
			f := f.(map[string]any)
			if f["name"] == "ips" && (f["value"] != nil || f["distance"] != nil) {
				t.Errorf("missing ips flip: value %v distance %v, want null", f["value"], f["distance"])
			}
		}
		for _, c := range last["explanation"].(map[string]any)["contribs"].([]any) {
			if c := c.(map[string]any); c["name"] == "ips" && c["value"] != nil {
				t.Errorf("missing ips contribution value %v, want null", c["value"])
			}
		}
	}
	// cut is the same decision as its margin
	var byCut, byMargin WhyResponse
	mg, _ := grove.Margin(0.8)
	call(t, h, "/why", map[string]any{"features": body, "cut": 0.8}, &byCut)
	call(t, h, "/why", map[string]any{"features": body, "margin": mg}, &byMargin)
	for i := range byCut.Rows {
		if *byCut.Rows[i].Class != *byMargin.Rows[i].Class {
			t.Fatalf("row %d: cut 0.8 gives class %d, its margin %d", i, *byCut.Rows[i].Class, *byMargin.Rows[i].Class)
		}
	}
}

func TestSweepMatchesLibrary(t *testing.T) {
	h, m, _, _, _ := whyServer(t)
	x := []float64{50, 30, 0.5}
	want, _ := m.Sweep(x, 1, 0)
	for _, req := range []map[string]any{
		{"row": x, "feature_name": "ips"},
		{"row": x, "feature": 1},
	} {
		var sr SweepResponse
		if c := call(t, h, "/sweep", req, &sr); c != 200 {
			t.Fatalf("sweep %v: %d", req, c)
		}
		if sr.Name != "ips" || sr.Current != want.Current || len(sr.Regimes) != len(want.Regimes) {
			t.Fatalf("sweep %+v, library %+v", sr, want)
		}
		for i, r := range want.Regimes {
			o := sr.Regimes[i]
			if o.Missing != r.Missing || o.Class != r.Class || o.Score != r.Score {
				t.Errorf("regime %d: %+v, library %+v", i, o, r)
			}
			if !r.Missing && (float64(o.Lo) != r.Lo && !math.IsInf(r.Lo, -1) || float64(o.Hi) != r.Hi && !math.IsInf(r.Hi, 1)) {
				t.Errorf("regime %d: (%v, %v], library (%g, %g]", i, o.Lo, o.Hi, r.Lo, r.Hi)
			}
		}
	}
	// the open ends and the missing regime as the client sees them
	b, _ := json.Marshal(map[string]any{"row": x, "feature_name": "ips"})
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/sweep", bytes.NewReader(b)))
	var loose struct{ Regimes []map[string]any }
	json.Unmarshal(w.Body.Bytes(), &loose)
	n := len(loose.Regimes)
	if loose.Regimes[0]["lo"] != "-Inf" || loose.Regimes[n-2]["hi"] != "+Inf" {
		t.Errorf("open ends: first lo %v, last hi %v", loose.Regimes[0]["lo"], loose.Regimes[n-2]["hi"])
	}
	if miss := loose.Regimes[n-1]; miss["missing"] != true || miss["lo"] != nil || miss["hi"] != nil {
		t.Errorf("missing regime %v", miss)
	}
	// a missing value sweeps too
	if c := call(t, h, "/sweep", map[string]any{"row": []any{50, nil, 0.5}, "feature": 1}, nil); c != 200 {
		t.Errorf("sweep with the swept value missing: %d", c)
	}
}

func TestTuneMatchesLibrary(t *testing.T) {
	h, m, _, X, y := whyServer(t)
	body, hX, hy := whyRows(3, 800)
	raw, yi := make([]float64, len(hX)), make([]int, len(hX))
	for i, x := range hX {
		raw[i], yi[i] = m.RawScore(x, 0), int(hy[i])
	}
	for _, metric := range []map[string]any{
		{},
		{"metric": "cost", "fp_cost": 5},
		{"metric": "precision", "min_precision": 0.9},
	} {
		req := map[string]any{"features": body, "labels": hy, "bins": 5}
		for k, v := range metric {
			req[k] = v
		}
		var tr TuneResponse
		if c := call(t, h, "/tune", req, &tr); c != 200 {
			t.Fatalf("tune %v: %d", metric, c)
		}
		mt := grove.Metric{Kind: "f1", FPCost: 1, FNCost: 1, MinPrecision: 0.95}
		if k, ok := metric["metric"].(string); ok {
			mt.Kind = k
		}
		if v, ok := metric["fp_cost"].(int); ok {
			mt.FPCost = float64(v)
		}
		if v, ok := metric["min_precision"].(float64); ok {
			mt.MinPrecision = v
		}
		want, err := grove.TuneCut(raw, yi, mt)
		if err != nil {
			t.Fatal(err)
		}
		if tr.Best.Margin != want.Margin || tr.Best.Confusion.TP != want.Confusion.TP || tr.Best.Confusion.FP != want.Confusion.FP || tr.Best.Value != want.Value || tr.Best.Metric != mt.Kind {
			t.Errorf("%v: best %+v, library %+v", metric, tr.Best, want)
		}
		if !tr.Best.CutExact {
			t.Errorf("%v: cut %g should reproduce its interval", metric, tr.Best.Cut)
		}
		if at := grove.ConfusionAt(raw, yi, 0); tr.AtHalf.TP != at.TP || tr.AtHalf.FP != at.FP {
			t.Errorf("at half %+v, library %+v", tr.AtHalf, at)
		}
		if len(tr.Calibration) != 5 || tr.Overlap == nil || tr.Overlap.Found != 0 || tr.Overlap.SameData {
			t.Errorf("calibration %d bands, overlap %+v", len(tr.Calibration), tr.Overlap)
		}
	}
	// on the training rows, the overlap says so
	var tr TuneResponse
	trainBody, _, _ := whyRows(1, 2000)
	if c := call(t, h, "/tune", map[string]any{"features": trainBody, "labels": y}, &tr); c != 200 || tr.Overlap == nil || !tr.Overlap.SameData {
		t.Errorf("tune on training rows: %d overlap %+v (rows %d)", c, tr.Overlap, len(X))
	}
}

func TestWhyErrors(t *testing.T) {
	empty := New(t.TempDir()).Handler()
	for _, p := range []string{"/why", "/sweep", "/tune"} {
		if c := call(t, empty, p, map[string]any{"features": [][]float64{{1, 2, 3}}, "labels": []float64{0}, "row": []float64{1, 2, 3}, "feature": 0}, nil); c != http.StatusConflict {
			t.Errorf("%s with no model: %d, want 409", p, c)
		}
	}
	h, _, _, _, _ := whyServer(t)
	row := []float64{50, 30, 0.5}
	bad := []struct {
		path string
		body map[string]any
	}{
		{"/why", map[string]any{"features": [][]float64{row}, "margin": 0, "cut": 0.5}},
		{"/why", map[string]any{"features": [][]float64{row}, "cut": 1.5}},

		{"/why", map[string]any{"features": [][]float64{}}},
		{"/sweep", map[string]any{"row": row}},
		{"/sweep", map[string]any{"row": row, "feature_name": "zz"}},
		{"/sweep", map[string]any{"row": row, "feature": 3}},
		{"/sweep", map[string]any{"row": row, "feature": 0, "feature_name": "age"}},
		{"/sweep", map[string]any{"row": []float64{1}, "feature": 0}},
		{"/tune", map[string]any{"features": [][]float64{row}, "labels": []float64{2}}},
		{"/tune", map[string]any{"features": [][]float64{row}, "labels": []float64{}}},
		{"/tune", map[string]any{"features": [][]float64{row, row}, "labels": []float64{0, 1}, "metric": "nope"}},
		{"/tune", map[string]any{"features": [][]float64{row, row}, "labels": []float64{0, 1}, "metric": "cost", "fp_cost": 0, "fn_cost": 0}},
		{"/tune", map[string]any{"features": [][]float64{row, row}, "labels": []float64{0, 1}, "bins": -1}},
	}
	// a short row is refused up front, naming the row
	b, _ := json.Marshal(map[string]any{"features": [][]float64{row, {1, 2}}})
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/why", bytes.NewReader(b)))
	if w.Code != http.StatusBadRequest || !strings.Contains(w.Body.String(), "row 1 has 2 features, model needs 3") {
		t.Errorf("short row: %d %s", w.Code, w.Body.String())
	}
	for _, b := range bad {
		if c := call(t, h, b.path, b.body, nil); c != http.StatusBadRequest {
			t.Errorf("%s %v: %d, want 400", b.path, b.body, c)
		}
	}
	// tune needs a binary model
	X, y := trainData(300)
	call(t, h, "/train", TrainRequest{Params: grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 5}, Features: X, Labels: y}, nil)
	if c := call(t, h, "/tune", map[string]any{"features": X[:10], "labels": y[:10]}, nil); c != http.StatusBadRequest {
		t.Errorf("tune on multiclass: %d, want 400", c)
	}
}

// TestOlderModel loads a model with the new fields stripped, as an older
// grove saved it: predict and flips still work, and the rest say why not.
func TestOlderModel(t *testing.T) {
	h, _, dir, _, y := whyServer(t)
	path := filepath.Join(dir, "m.json")
	b, _ := os.ReadFile(path)
	var raw map[string]any
	json.Unmarshal(b, &raw)
	delete(raw, "ranges")
	delete(raw, "provenance")
	delete(raw, "hash")
	for _, round := range raw["rounds"].([]any) {
		for _, tr := range round.([]any) {
			for _, n := range tr.(map[string]any)["nodes"].([]any) {
				delete(n.(map[string]any), "c")
				delete(n.(map[string]any), "ml")
			}
		}
	}
	b, _ = json.Marshal(raw)
	if strings.Contains(string(b), `"c":`) || strings.Contains(string(b), `"ml":`) {
		t.Fatal("fixture: node fields not stripped")
	}
	os.WriteFile(filepath.Join(dir, "old.json"), b, 0o644)
	if c := call(t, h, "/load?name=old", nil, nil); c != 200 {
		t.Fatalf("load old: %d", c)
	}
	row := []float64{50, 30, 0.5}
	var wr WhyResponse
	if c := call(t, h, "/why", map[string]any{"features": [][]float64{row}}, &wr); c != 200 {
		t.Fatalf("why on an old model: %d", c)
	}
	if len(wr.Notes) != 2 || !strings.HasPrefix(wr.Notes[0], "assess: ") || !strings.HasPrefix(wr.Notes[1], "explain: ") {
		t.Errorf("notes %v", wr.Notes)
	}
	if r := wr.Rows[0]; r.Class == nil || r.Status != "" || r.Explanation != nil {
		t.Errorf("row %+v", r)
	}
	if c := call(t, h, "/predict", map[string]any{"features": [][]float64{row}, "assess": true}, nil); c != http.StatusConflict {
		t.Errorf("predict -assess on an old model: %d, want 409", c)
	}
	body, _, _ := whyRows(1, 2000)
	var tr TuneResponse
	if c := call(t, h, "/tune", map[string]any{"features": body, "labels": y}, &tr); c != 200 || tr.Overlap != nil || tr.OverlapNote == "" {
		t.Errorf("tune on an old model: %d overlap %+v note %q", c, tr.Overlap, tr.OverlapNote)
	}
}

func TestWireNumbers(t *testing.T) {
	var m Matrix
	if err := json.Unmarshal([]byte(`[[1,null,3],[4,5,6]]`), &m); err != nil || len(m) != 2 || !math.IsNaN(m[0][1]) || m[0][2] != 3 || m[1][0] != 4 {
		t.Errorf("matrix %v %v", m, err)
	}
	var r Row
	if err := json.Unmarshal([]byte(`[null,2]`), &r); err != nil || !math.IsNaN(r[0]) || r[1] != 2 {
		t.Errorf("row %v %v", r, err)
	}
	if err := json.Unmarshal([]byte(`[[1,"x"]]`), &m); err == nil {
		t.Error("a string feature should not decode")
	}
	b, _ := json.Marshal([]Num{Num(math.NaN()), Num(math.Inf(1)), Num(math.Inf(-1)), 1.5, 1e21})
	if string(b) != `[null,"+Inf","-Inf",1.5,1e+21]` {
		t.Errorf("nums %s", b)
	}
	// an unencodable reply is a 500, never a 200 with no body
	w := httptest.NewRecorder()
	writeJSON(w, map[string]float64{"v": math.NaN()})
	if w.Code != http.StatusInternalServerError || !strings.Contains(w.Body.String(), "error") {
		t.Errorf("unencodable reply: %d %q", w.Code, w.Body.String())
	}
}
