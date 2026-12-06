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

// The tests here send requests as JSON text and read the replies back, the
// way a client does, and compare every field with the library run directly on
// the same model, loaded from the file the server saved.

// whyRows builds a binary set over (age, ips, noise): bad when age < 100 and
// ips > 20, with 3% label noise. Every tenth row has ips missing.
func whyRows(seed int64, n int) (X [][]float64, y []float64) {
	rng := rand.New(rand.NewSource(seed))
	for i := 0; i < n; i++ {
		age, ips := float64(1+rng.Intn(1000)), float64(1+rng.Intn(50))
		lbl := 0.0
		if (age < 100 && ips > 20) || rng.Float64() < 0.03 {
			lbl = 1
		}
		x := []float64{age, ips, rng.Float64()}
		if i%10 == 0 {
			x[1] = math.NaN()
		}
		X, y = append(X, x), append(y, lbl)
	}
	return X, y
}

// rows turns a matrix into a request body, with null for NaN.
func rows(X [][]float64) []any {
	out := make([]any, len(X))
	for i, x := range X {
		r := make([]any, len(x))
		for j, v := range x {
			if v == v {
				r[j] = v
			}
		}
		out[i] = r
	}
	return out
}

// send posts body as JSON; it returns the status and the raw reply.
func send(t *testing.T, h http.Handler, path string, body any) (int, []byte) {
	t.Helper()
	b, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", path, bytes.NewReader(b)))
	return w.Code, w.Body.Bytes()
}

// call posts body and decodes a 200 reply into out (if non-nil).
func call(t *testing.T, h http.Handler, path string, body any, out any) int {
	t.Helper()
	code, b := send(t, h, path, body)
	if out != nil && code == 200 {
		if err := json.Unmarshal(b, out); err != nil {
			t.Fatalf("%s: reply is not JSON: %v\n%s", path, err, b)
		}
	}
	return code
}

// mustCall is call that fails the test on anything but a 200.
func mustCall(t *testing.T, h http.Handler, path string, body any, out any) {
	t.Helper()
	if code, b := send(t, h, path, body); code != 200 {
		t.Fatalf("%s: %d %s", path, code, b)
	} else if out != nil {
		if err := json.Unmarshal(b, out); err != nil {
			t.Fatalf("%s: reply is not JSON: %v\n%s", path, err, b)
		}
	}
}

func getModel(t *testing.T, h http.Handler) (int, ModelInfo) {
	t.Helper()
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/model", nil))
	var mi ModelInfo
	if w.Code == 200 {
		if err := json.Unmarshal(w.Body.Bytes(), &mi); err != nil {
			t.Fatal(err)
		}
	}
	return w.Code, mi
}

// train posts /train with save and returns the model read back from disk.
func train(t *testing.T, h http.Handler, dir string, body map[string]any) (*grove.Model, TrainResponse) {
	t.Helper()
	body["save"] = "m"
	var tr TrainResponse
	mustCall(t, h, "/train", body, &tr)
	m, err := grove.LoadFile(filepath.Join(dir, "m.json"))
	if err != nil {
		t.Fatal(err)
	}
	return m, tr
}

// whyServer trains the binary model over HTTP from rows with nulls.
func whyServer(t *testing.T) (http.Handler, *grove.Model, string, [][]float64, []float64) {
	t.Helper()
	dir := t.TempDir()
	h := New(dir).Handler()
	X, y := whyRows(1, 2000)
	m, tr := train(t, h, dir, map[string]any{
		"params":        map[string]any{"Objective": "binary", "Rounds": 40, "MaxDepth": 4},
		"features":      rows(X),
		"labels":        y,
		"feature_names": []string{"age", "ips", "noise"},
		"classes":       []string{"benign", "bad"},
	})
	if want, _ := m.Sum(); tr.Hash != want {
		t.Fatalf("train hash %q, saved model's %q", tr.Hash, want)
	}
	return h, m, dir, X, y
}

// same compares a wire number with a float, NaN equal to NaN.
func same(a Num, b float64) bool {
	return float64(a) == b || (a != a && b != b)
}

func className(m *grove.Model, c int) string {
	if c < len(m.Classes) {
		return m.Classes[c]
	}
	return ""
}

// whyCoverage counts what a checkWhy pass saw, so a test can insist that the
// cases it means to compare actually occurred.
type whyCoverage struct{ issues, contribs, downs, ups, missing, fills, nullDist int }

// wantMethod insists every row was explained by the method asked for:
// checkWhy follows the method a reply names, so it cannot see one ignored.
func wantMethod(t *testing.T, tag string, wr WhyResponse, want string) {
	t.Helper()
	for i, r := range wr.Rows {
		if r.Explanation == nil || r.Explanation.Method != want {
			t.Fatalf("%s row %d: explanation %+v, want method %q", tag, i, r.Explanation, want)
		}
	}
}

// checkWhy compares a /why reply with the library, field by field.
func checkWhy(t *testing.T, tag string, m *grove.Model, X [][]float64, margin float64, wr WhyResponse) whyCoverage {
	t.Helper()
	var cov whyCoverage
	if len(wr.Rows) != len(X) || len(wr.Notes) != 0 {
		t.Fatalf("%s: %d rows, notes %v", tag, len(wr.Rows), wr.Notes)
	}
	for i, x := range X {
		r, at := wr.Rows[i], func(f string, a ...any) { t.Errorf("%s row %d: "+f, append([]any{tag, i}, a...)...) }
		class := 0
		switch {
		case m.Objective == grove.Regression:
			if r.Value == nil || *r.Value != m.PredictValue(x) || r.Class != nil || r.Probabilities != nil || r.Flips != nil {
				at("regression row %+v, want value %g and no class or flips", r, m.PredictValue(x))
			}
		default:
			p := m.Predict(x)
			if len(r.Probabilities) != len(p) {
				at("probabilities %v, want %v", r.Probabilities, p)
			}
			for k := range p {
				if k < len(r.Probabilities) && r.Probabilities[k] != p[k] {
					at("probabilities %v, want %v", r.Probabilities, p)
				}
			}
			if m.NumClass == 1 {
				if m.RawScore(x, 0) >= margin {
					class = 1
				}
			} else {
				for k := range p {
					if p[k] > p[class] {
						class = k
					}
				}
			}
			if r.Class == nil || *r.Class != class || r.Label != className(m, class) {
				at("class %v %q, want %d %q", r.Class, r.Label, class, className(m, class))
			}
		}

		a, err := m.Assess(x)
		if err != nil {
			t.Fatal(err)
		}
		if r.Status != a.Status.String() || len(r.Issues) != len(a.Issues) {
			at("status %s, %d issues; want %s, %d", r.Status, len(r.Issues), a.Status, len(a.Issues))
		} else {
			for k, is := range a.Issues {
				o := r.Issues[k]
				if o.Status != is.Status.String() || o.Feature != is.Feature || o.Name != is.Name || !same(o.Value, is.Value) || o.Reason != is.Reason {
					at("issue %d %+v, want %+v", k, o, is)
				}
				cov.issues++
			}
		}

		ec := class
		if m.NumClass == 1 {
			ec = 0
		}
		if r.Explanation == nil {
			at("no explanation")
			continue
		}
		explain := m.Explain // the reply names its method; compare with that one
		switch r.Explanation.Method {
		case "saabas":
		case "shap":
			explain = m.SHAP
		default:
			at("method %q", r.Explanation.Method)
		}
		e, err := explain(x, ec)
		if err != nil {
			t.Fatal(err)
		}
		if o := r.Explanation; o.Class != ec || o.Raw != e.Raw || o.Bias != e.Bias || len(o.Contribs) != len(e.Contribs) {
			at("explanation %+v, want %+v", o, e)
		} else {
			for k, c := range e.Contribs {
				oc := o.Contribs[k]
				if oc.Feature != c.Feature || oc.Name != c.Name || !same(oc.Value, c.Value) || oc.Delta != c.Delta {
					at("contribution %d %+v, want %+v", k, oc, c)
				}
				cov.contribs++
			}
		}

		if m.Objective == grove.Regression {
			continue
		}
		fl, err := m.Flips(x, margin)
		if err != nil {
			t.Fatal(err)
		}
		moveEq := func(o *MoveOut, mv *grove.Move) bool {
			if o == nil || mv == nil {
				return o == nil && mv == nil
			}
			return same(o.Lo, mv.Lo) && same(o.Hi, mv.Hi) && o.To == mv.To && o.Label == className(m, mv.To) && o.Score == mv.Score
		}
		k := 0
		for _, f := range fl {
			if f.Down == nil && f.Up == nil && f.Missing < 0 && len(f.Fills) == 0 {
				continue
			}
			if k >= len(r.Flips) {
				at("only %d flips", len(r.Flips))
				break
			}
			o := r.Flips[k]
			k++
			dist := f.Distance
			if math.IsInf(dist, 1) {
				dist = math.NaN()
				cov.nullDist++
			}
			ok := o.Feature == f.Feature && o.Name == f.Name && same(o.Value, f.Value) &&
				moveEq(o.Down, f.Down) && moveEq(o.Up, f.Up) && same(o.Distance, dist) && len(o.Fills) == len(f.Fills)
			if f.Missing >= 0 {
				ok = ok && o.Missing != nil && *o.Missing == f.Missing && o.MissingLabel == className(m, f.Missing)
				cov.missing++
			} else {
				ok = ok && o.Missing == nil && o.MissingLabel == ""
			}
			for j := range f.Fills {
				ok = ok && j < len(o.Fills) && moveEq(&o.Fills[j], &f.Fills[j])
				cov.fills++
			}
			if f.Down != nil {
				cov.downs++
			}
			if f.Up != nil {
				cov.ups++
			}
			if !ok {
				at("flip %d %+v, want %+v", k-1, o, f)
			}
		}
		if k != len(r.Flips) {
			at("%d flips, library has %d with a move", len(r.Flips), k)
		}
	}
	return cov
}

func TestNullIsMissingInTraining(t *testing.T) {
	h, m, _, X, _ := whyServer(t)
	// Before Matrix, null decoded as 0: the model would have seen 200 zeros
	// for ips, Lo 0 and no missing values.
	if r := m.Ranges[1]; r.Missing != 200 || r.Lo != 1 || r.Seen != 1800 {
		t.Fatalf("ips range %+v, want 200 missing, lo 1, 1800 seen", r)
	}
	code, mi := getModel(t, h)
	if code != 200 {
		t.Fatalf("model: %d", code)
	}
	if want, _ := m.Sum(); mi.Hash != want {
		t.Errorf("model hash %q, want %q", mi.Hash, want)
	}
	if len(mi.Ranges) != 3 || mi.Ranges[1] != m.Ranges[1] || mi.Provenance == nil || mi.Provenance.Rows != len(X) || mi.Provenance.DataHash != m.Provenance.DataHash {
		t.Errorf("model info ranges %v provenance %+v", mi.Ranges, mi.Provenance)
	}
	if mi.Provenance != nil && mi.Provenance.Sketch != nil {
		t.Error("model info should omit the overlap sketch")
	}
}

func TestPredictAssess(t *testing.T) {
	h, m, _, _, _ := whyServer(t)
	X := [][]float64{{50, 30, 0.5}, {5000, 30, 0.5}, {50, math.NaN(), 0.5}, {50, 30, math.NaN()}}
	var pr PredictResponse
	mustCall(t, h, "/predict", map[string]any{"features": rows(X), "assess": true}, &pr)
	seen := map[string]bool{}
	for i, x := range X {
		a, _ := m.Assess(x)
		if i >= len(pr.Status) || pr.Status[i] != a.Status.String() {
			t.Errorf("row %d: status %v, want %s", i, pr.Status, a.Status)
		}
		seen[a.Status.String()] = true
	}
	if len(seen) != 3 {
		t.Errorf("fixture should cover all three statuses, saw %v", seen)
	}
	var loose map[string]any
	if call(t, h, "/predict", map[string]any{"features": rows(X)}, &loose); loose["status"] != nil {
		t.Error("predict without assess returned status")
	}
}

func TestWhyMatchesLibrary(t *testing.T) {
	h, m, _, _, _ := whyServer(t)
	X, _ := whyRows(2, 60)
	X = append(X, []float64{5000, 30, 0.5}, []float64{50, math.NaN(), 0.5}, []float64{50, 30, math.NaN()})
	var total whyCoverage
	for i, margin := range []float64{0, -1.5, 2} {
		var wr WhyResponse
		body := map[string]any{"features": rows(X), "margin": margin}
		want := []string{"shap", "saabas", "shap"}[i]
		if i > 0 {
			body["method"] = want
		}
		mustCall(t, h, "/why", body, &wr)
		wantMethod(t, "binary", wr, want)
		c := checkWhy(t, "binary", m, X, margin, wr)
		total.issues += c.issues
		total.contribs += c.contribs
		total.downs += c.downs
		total.ups += c.ups
		total.missing += c.missing
		total.fills += c.fills
	}
	if total.issues == 0 || total.contribs == 0 || total.downs == 0 || total.ups == 0 || total.missing == 0 || total.fills == 0 {
		t.Errorf("fixture does not exercise every part of the reply: %+v", total)
	}

	// what the client sees for the missing ips: null, in the explanation and flips
	_, b := send(t, h, "/why", map[string]any{"features": rows(X[len(X)-2 : len(X)-1])})
	var loose struct{ Rows []map[string]any }
	json.Unmarshal(b, &loose)
	sawIps := false
	for _, c := range loose.Rows[0]["explanation"].(map[string]any)["contribs"].([]any) {
		if c := c.(map[string]any); c["name"] == "ips" {
			sawIps = true
			if c["value"] != nil {
				t.Errorf("missing ips contribution value %v, want null", c["value"])
			}
		}
	}
	for _, f := range loose.Rows[0]["flips"].([]any) {
		if f := f.(map[string]any); f["name"] == "ips" && (f["value"] != nil || f["distance"] != nil) {
			t.Errorf("missing ips flip value %v distance %v, want null", f["value"], f["distance"])
		}
	}
	if !sawIps {
		t.Error("fixture: no ips contribution for the missing row")
	}

	// cut is the same decision as its margin
	var byCut, byMargin WhyResponse
	mg, _ := grove.Margin(0.8)
	mustCall(t, h, "/why", map[string]any{"features": rows(X), "cut": 0.8}, &byCut)
	mustCall(t, h, "/why", map[string]any{"features": rows(X), "margin": mg}, &byMargin)
	checkWhy(t, "cut 0.8", m, X, mg, byCut)
	if len(byCut.Rows) != len(X) || len(byMargin.Rows) != len(X) {
		t.Fatalf("rows %d / %d", len(byCut.Rows), len(byMargin.Rows))
	}
	// and cut 0 is the 0.5 default
	var byZero WhyResponse
	mustCall(t, h, "/why", map[string]any{"features": rows(X), "cut": 0}, &byZero)
	checkWhy(t, "cut 0", m, X, 0, byZero)
}

// /why on the other objectives: Multiclass explains the decided class and
// ignores the margin; Regression has a value and no class or flips.
func TestWhyOtherObjectives(t *testing.T) {
	rng := rand.New(rand.NewSource(4))
	var X [][]float64
	var cls, val []float64
	for i := 0; i < 1500; i++ {
		x := []float64{rng.Float64(), rng.Float64(), rng.Float64()}
		c := 0.0
		if x[0] > 0.66 {
			c = 2
		} else if x[0] > 0.33 {
			c = 1
		}
		if i%9 == 0 {
			x[1] = math.NaN()
		}
		X, cls, val = append(X, x), append(cls, c), append(val, 10*x[0]+x[2])
	}
	probe := append(X[:40:40], []float64{0.5, math.NaN(), 0.5}, []float64{9, 0.5, 0.5})

	dir := t.TempDir()
	h := New(dir).Handler()
	m, _ := train(t, h, dir, map[string]any{
		"params":   map[string]any{"Objective": "multiclass", "NumClass": 3, "Rounds": 30, "MaxDepth": 3},
		"features": rows(X), "labels": cls, "classes": []string{"low", "mid", "high"},
	})
	var wr WhyResponse
	mustCall(t, h, "/why", map[string]any{"features": rows(probe), "margin": 3}, &wr)
	if c := checkWhy(t, "multiclass", m, probe, 0, wr); c.contribs == 0 || c.downs+c.ups == 0 {
		t.Errorf("multiclass fixture exercises too little: %+v", c)
	}
	wantMethod(t, "multiclass", wr, "shap")
	var ws WhyResponse
	mustCall(t, h, "/why", map[string]any{"features": rows(probe), "method": "saabas"}, &ws)
	checkWhy(t, "multiclass saabas", m, probe, 0, ws)
	wantMethod(t, "multiclass", ws, "saabas")
	explained := map[int]bool{}
	for _, r := range wr.Rows {
		explained[r.Explanation.Class] = true
	}
	if len(explained) < 2 {
		t.Errorf("multiclass: explained classes %v, want the decided class, which varies", explained)
	}

	m, _ = train(t, h, dir, map[string]any{
		"params":   map[string]any{"Objective": "regression", "Rounds": 30, "MaxDepth": 3},
		"features": rows(X), "labels": val,
	})
	wr = WhyResponse{}
	mustCall(t, h, "/why", map[string]any{"features": rows(probe)}, &wr)
	checkWhy(t, "regression", m, probe, 0, wr)
	wantMethod(t, "regression", wr, "shap")
	wr = WhyResponse{}
	mustCall(t, h, "/why", map[string]any{"features": rows(probe), "method": "saabas"}, &wr)
	checkWhy(t, "regression saabas", m, probe, 0, wr)
	wantMethod(t, "regression", wr, "saabas")
	if code, body := send(t, h, "/counterfactual", map[string]any{"row": rows(probe)[0]}); code != 400 || !strings.Contains(string(body), "regression") {
		t.Errorf("counterfactual on a regression model: %d %s, want 400", code, body)
	}
}

func checkSweep(t *testing.T, tag string, m *grove.Model, x []float64, f int, margin float64, sr SweepResponse) {
	t.Helper()
	want, err := m.Sweep(x, f, margin)
	if err != nil {
		t.Fatal(err)
	}
	if sr.Feature != want.Feature || sr.Name != want.Name || !same(sr.Value, want.Value) || sr.Current != want.Current || len(sr.Regimes) != len(want.Regimes) {
		t.Fatalf("%s: sweep %+v, library %+v", tag, sr, want)
	}
	for i, r := range want.Regimes {
		o := sr.Regimes[i]
		ok := same(o.Lo, r.Lo) && same(o.Hi, r.Hi) && o.Missing == r.Missing && o.Class == r.Class &&
			o.Label == className(m, r.Class) && o.Score == r.Score && len(o.Raw) == len(r.Raw)
		for k := range r.Raw {
			ok = ok && k < len(o.Raw) && o.Raw[k] == r.Raw[k]
		}
		if !ok {
			t.Errorf("%s: regime %d %+v, library %+v", tag, i, o, r)
		}
	}
}

func TestSweepMatchesLibrary(t *testing.T) {
	h, m, _, _, _ := whyServer(t)
	x := []float64{50, 30, 0.5}
	gap := []float64{50, math.NaN(), 0.5}
	mg, _ := grove.Margin(0.8)
	classes := map[int]bool{}
	for _, c := range []struct {
		req    map[string]any
		x      []float64
		f      int
		margin float64
	}{
		{map[string]any{"row": x, "feature_name": "ips"}, x, 1, 0},
		{map[string]any{"row": x, "feature": 1}, x, 1, 0},
		{map[string]any{"row": x, "feature": 0, "margin": 9}, x, 0, 9},
		{map[string]any{"row": x, "feature": 0, "margin": -9}, x, 0, -9},
		{map[string]any{"row": x, "feature": 0, "cut": 0.8}, x, 0, mg},
		{map[string]any{"row": rows([][]float64{gap})[0], "feature": 1}, gap, 1, 0},
	} {
		var sr SweepResponse
		mustCall(t, h, "/sweep", c.req, &sr)
		checkSweep(t, "binary", m, c.x, c.f, c.margin, sr)
		for _, r := range sr.Regimes {
			classes[r.Class] = true
		}
	}
	if len(classes) != 2 {
		t.Errorf("fixture: sweeps saw classes %v, want both", classes)
	}
	// the margins above must change the decision, or they test nothing
	plain, _ := m.Sweep(x, 0, 0)
	high, _ := m.Sweep(x, 0, 9)
	low, _ := m.Sweep(x, 0, -9)
	differs := func(a, b *grove.SweepResult) bool {
		for i := range a.Regimes {
			if a.Regimes[i].Class != b.Regimes[i].Class {
				return true
			}
		}
		return false
	}
	if !differs(plain, high) || !differs(plain, low) {
		t.Error("fixture: margins 9 and -9 do not change any regime's class")
	}

	// the open ends and the missing regime as the client sees them
	_, b := send(t, h, "/sweep", map[string]any{"row": x, "feature_name": "ips"})
	var loose struct{ Regimes []map[string]any }
	json.Unmarshal(b, &loose)
	n := len(loose.Regimes)
	if loose.Regimes[0]["lo"] != "-Inf" || loose.Regimes[n-2]["hi"] != "+Inf" {
		t.Errorf("open ends: first lo %v, last hi %v", loose.Regimes[0]["lo"], loose.Regimes[n-2]["hi"])
	}
	if miss := loose.Regimes[n-1]; miss["missing"] != true || miss["lo"] != nil || miss["hi"] != nil {
		t.Errorf("missing regime %v", miss)
	}

	// a multiclass sweep decides by argmax and ignores the margin
	dir := t.TempDir()
	h2 := New(dir).Handler()
	X, y := trainData(900)
	m2, _ := train(t, h2, dir, map[string]any{
		"params":   map[string]any{"Objective": "multiclass", "NumClass": 3, "Rounds": 20, "MaxDepth": 3},
		"features": X, "labels": y, "classes": []string{"low", "mid", "high"},
	})
	var sr SweepResponse
	mustCall(t, h2, "/sweep", map[string]any{"row": []float64{0.5, 0.5, 0.5}, "feature": 0, "margin": 4}, &sr)
	checkSweep(t, "multiclass", m2, []float64{0.5, 0.5, 0.5}, 0, 0, sr)
}

func TestTuneMatchesLibrary(t *testing.T) {
	h, m, _, X, y := whyServer(t)
	hX, hy := whyRows(3, 800)
	raw, prob, yi := make([]float64, len(hX)), make([]float64, len(hX)), make([]int, len(hX))
	var brier float64
	for i, x := range hX {
		raw[i], prob[i], yi[i] = m.RawScore(x, 0), m.Predict(x)[0], int(hy[i])
		brier += (prob[i] - hy[i]) * (prob[i] - hy[i])
	}
	brier /= float64(len(hX))
	conf := func(tag string, o ConfusionOut, c grove.Confusion) {
		t.Helper()
		div := func(a, b int) float64 {
			if b == 0 {
				return 0
			}
			return float64(a) / float64(b)
		}
		p, r := div(c.TP, c.TP+c.FP), div(c.TP, c.TP+c.FN)
		f1 := 0.0
		if p+r > 0 {
			f1 = 2 * p * r / (p + r)
		}
		want := ConfusionOut{TP: c.TP, FP: c.FP, TN: c.TN, FN: c.FN, Precision: p, Recall: r,
			FPR: div(c.FP, c.FP+c.TN), Accuracy: div(c.TP+c.TN, c.TP+c.FP+c.TN+c.FN), F1: f1}
		if math.Abs(o.F1-want.F1) < 1e-12 {
			o.F1 = want.F1
		}
		if o != want {
			t.Errorf("%s: confusion %+v, want %+v", tag, o, want)
		}
	}
	for _, c := range []struct {
		req map[string]any
		mt  grove.Metric
	}{
		{map[string]any{}, grove.Metric{Kind: "f1"}},
		{map[string]any{"metric": "accuracy", "bins": 5}, grove.Metric{Kind: "accuracy"}},
		{map[string]any{"metric": "youden", "bins": 3}, grove.Metric{Kind: "youden"}},
		{map[string]any{"metric": "cost", "fp_cost": 5}, grove.Metric{Kind: "cost", FPCost: 5, FNCost: 1}},
		{map[string]any{"metric": "cost", "fn_cost": 7}, grove.Metric{Kind: "cost", FPCost: 1, FNCost: 7}},
		{map[string]any{"metric": "precision"}, grove.Metric{Kind: "precision", MinPrecision: 0.95}},
		{map[string]any{"metric": "precision", "min_precision": 0.6}, grove.Metric{Kind: "precision", MinPrecision: 0.6}},
	} {
		tag := c.mt.Kind
		c.req["features"], c.req["labels"] = rows(hX), hy
		bins := 10
		if b, ok := c.req["bins"].(int); ok {
			bins = b
		}
		var tr TuneResponse
		mustCall(t, h, "/tune", c.req, &tr)
		want, err := grove.TuneCut(raw, yi, c.mt)
		if err != nil {
			t.Fatal(err)
		}
		b := tr.Best
		if b.Metric != c.mt.Kind || b.Cut != want.Cut || b.Margin != want.Margin || !same(b.MarginLo, want.MarginLo) ||
			!same(b.MarginHi, want.MarginHi) || b.Value != want.Value || b.Ties != want.Ties {
			t.Errorf("%s: best %+v, library %+v", tag, b, want)
		}
		if mg, _ := grove.Margin(want.Cut); b.CutExact != (mg > want.MarginLo && mg <= want.MarginHi) {
			t.Errorf("%s: cut_exact %v", tag, b.CutExact)
		}
		conf(tag+" best", b.Confusion, want.Confusion)
		conf(tag+" at half", tr.AtHalf, grove.ConfusionAt(raw, yi, 0))
		if math.Abs(tr.Brier-brier) > 1e-12 {
			t.Errorf("%s: brier %g, want %g", tag, tr.Brier, brier)
		}
		cal, _, _ := grove.Calibration(prob, yi, bins)
		if len(tr.Calibration) != bins {
			t.Fatalf("%s: %d calibration bands, want %d", tag, len(tr.Calibration), bins)
		}
		for i, cb := range cal {
			if o := tr.Calibration[i]; o != (CalBinOut{Lo: cb.Lo, Hi: cb.Hi, N: cb.N, MeanPred: cb.MeanPred, Observed: cb.Observed}) {
				t.Errorf("%s: band %d %+v, library %+v", tag, i, o, cb)
			}
		}
		ov, _ := m.Overlap(hX, hy)
		if tr.Overlap == nil || *tr.Overlap != (OverlapOut{SameData: ov.SameData, Rows: ov.Rows, Sampled: ov.Sampled, Found: ov.Found, Exact: ov.Exact, Fraction: ov.Fraction()}) {
			t.Errorf("%s: overlap %+v, library %+v", tag, tr.Overlap, ov)
		}
	}

	// on the training rows, the overlap says so
	var tr TuneResponse
	mustCall(t, h, "/tune", map[string]any{"features": rows(X), "labels": y}, &tr)
	if tr.Overlap == nil || !tr.Overlap.SameData || tr.Overlap.Found != tr.Overlap.Sampled || tr.Overlap.Fraction != 1 {
		t.Errorf("tune on training rows: overlap %+v", tr.Overlap)
	}
}

func TestWhyErrors(t *testing.T) {
	empty := New(t.TempDir()).Handler()
	for p, body := range map[string]map[string]any{
		"/why":   {"features": [][]float64{{1, 2, 3}}},
		"/sweep": {"row": []float64{1, 2, 3}, "feature": 0},
		"/tune":  {"features": [][]float64{{1, 2, 3}}, "labels": []float64{0}},
	} {
		if c := call(t, empty, p, body, nil); c != http.StatusConflict {
			t.Errorf("%s with no model: %d, want 409", p, c)
		}
	}
	h, _, _, _, _ := whyServer(t)
	row := []float64{50, 30, 0.5}
	two := [][]float64{row, row}
	tooMany := make([][]float64, 3334) // 10000 / 3 features + 1
	for i := range tooMany {
		tooMany[i] = row
	}
	bad := []struct {
		path string
		body map[string]any
		want string
	}{
		{"/why", map[string]any{"features": [][]float64{row}, "margin": 0, "cut": 0.5}, "not both"},
		{"/why", map[string]any{"features": [][]float64{row}, "cut": 1.5}, "not in (0,1)"},
		{"/why", map[string]any{"features": [][]float64{row, {1, 2}}}, "row 1 has 2 features, model needs 3"},
		{"/why", map[string]any{"features": [][]float64{}}, "no rows"},
		{"/why", map[string]any{"features": tooMany}, "at most 3333 per request"},
		{"/why", map[string]any{"features": [][]float64{row}, "method": "lime"}, "want shap or saabas"},
		{"/sweep", map[string]any{"row": row}, "give feature or feature_name"},
		{"/sweep", map[string]any{"row": row, "feature_name": "zz"}, "no feature named"},
		{"/sweep", map[string]any{"row": row, "feature_name": "f1"}, "no feature named"}, // the model has names
		{"/sweep", map[string]any{"row": row, "feature": 3}, "out of range"},
		{"/sweep", map[string]any{"row": row, "feature": 0, "feature_name": "age"}, "not both"},
		{"/sweep", map[string]any{"row": []float64{1}, "feature": 0}, "row 0 has 1 features"},
		{"/tune", map[string]any{"features": [][]float64{row}, "labels": []float64{2}}, "not 0 or 1"},
		{"/tune", map[string]any{"features": [][]float64{row}, "labels": []float64{}}, "0 labels for 1 rows"},
		{"/tune", map[string]any{"features": two, "labels": []any{0, nil}}, "label 1 is null"},
		{"/tune", map[string]any{"features": two, "labels": []float64{0, 1}, "metric": "nope"}, "unknown metric"},
		{"/tune", map[string]any{"features": two, "labels": []float64{0, 1}, "metric": "cost", "fp_cost": 0, "fn_cost": 0}, "not both zero"},
		{"/tune", map[string]any{"features": [][]float64{row, row, row, row, row, row}, "labels": []float64{0, 1, 0, 1, 0, 1}, "metric": "cost", "fp_cost": 8e307, "fn_cost": 8e307}, "cost overflows"},
		{"/tune", map[string]any{"features": two, "labels": []float64{0, 1}, "bins": -1}, "bins -1"},
		{"/tune", map[string]any{"features": two, "labels": []float64{0, 1}, "bins": 1001}, "bins 1001"},
	}
	for _, b := range bad {
		code, body := send(t, h, b.path, b.body)
		if code != http.StatusBadRequest || !strings.Contains(string(body), b.want) {
			t.Errorf("%s: %d %s, want 400 %q", b.path, code, body, b.want)
		}
	}
	// tune needs a binary model
	X, y := trainData(300)
	mustCall(t, h, "/train", TrainRequest{Params: grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 5}, Features: X, Labels: y}, nil)
	if code, body := send(t, h, "/tune", map[string]any{"features": X[:10], "labels": y[:10]}); code != http.StatusBadRequest || !strings.Contains(string(body), "needs a binary model") {
		t.Errorf("tune on multiclass: %d %s", code, body)
	}
}

// Load accepts a model with no features, and /why used to divide its row
// limit by that count, panicking (net/http then drops the connection).
func TestWhyZeroFeatureModel(t *testing.T) {
	dir := t.TempDir()
	const model = `{"version":1,"objective":"binary","num_class":1,"num_feature":0,"base":[0],"learning_rate":0.1,"rounds":[]}`
	if err := os.WriteFile(filepath.Join(dir, "empty.json"), []byte(model), 0o644); err != nil {
		t.Fatal(err)
	}
	h := New(dir).Handler()
	if w, _ := hreq(t, h, "POST", "/load?name=empty", nil); w.Code != http.StatusOK {
		t.Fatalf("load: %d %s", w.Code, w.Body)
	}
	// any status will do, as long as the handler answers instead of panicking
	if code, body := send(t, h, "/why", map[string]any{"features": [][]float64{{}}}); code >= 500 {
		t.Errorf("/why on a zero-feature model: %d %s", code, body)
	}
}

// A /train that fails leaves the current model in place; that includes a
// null label and labels so large the fit overflows.
func TestFailedTrainKeepsModel(t *testing.T) {
	h, m, _, _, _ := whyServer(t)
	probe := map[string]any{"features": [][]float64{{50, 30, 0.5}}}
	var before PredictResponse
	mustCall(t, h, "/predict", probe, &before)
	_, mi := getModel(t, h)
	for _, c := range []struct {
		body map[string]any
		want string
	}{
		{map[string]any{"params": map[string]any{"Objective": "binary", "Rounds": 3}, "features": [][]float64{{1}, {2}, {3}}, "labels": []any{0, nil, 1}}, "label 1 is null"},
		{map[string]any{"params": map[string]any{"Objective": "binary", "Rounds": 3}, "features": [][]float64{{1}, {2}, {3}}, "labels": []float64{0, 1, 1}, "weights": []any{1, 1, nil}}, "weight 2 is null"},
		{map[string]any{"params": map[string]any{"Objective": "binary", "Rounds": 3, "EarlyStop": 2}, "features": [][]float64{{1}, {2}, {3}}, "labels": []float64{0, 1, 1}, "groups": []any{nil, 1, 2}}, "group 0 is null"},
		{map[string]any{"params": map[string]any{"Objective": "binary", "Rounds": 3}, "features": [][]float64{{1}, {2}, {3}}, "labels": []float64{0, 1, 1}, "monotone": []any{nil}}, "monotone constraint 0 is null"},
		{map[string]any{"params": map[string]any{"Objective": "binary", "Rounds": 3}, "features": [][]float64{{1}, {2}, {3}}, "labels": []float64{0, 1, 1}, "monotone": []int{1, 0}}, "monotone constraints: 2 given for 1 features"},
		{map[string]any{"params": map[string]any{"Objective": "multiclass", "NumClass": 3, "Rounds": 3}, "features": [][]float64{{1}, {2}, {3}}, "labels": []float64{0, 1, 2}, "monotone": []int{1}}, "monotone constraints need Binary or Regression"},
		{map[string]any{"params": map[string]any{"Objective": "regression", "Rounds": 3},
			"features": [][]float64{{0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}},
			"labels":   []float64{1e308, 1e308, 1e308, 1e308, -1e308, -1e308, -1e308, -1e308}}, "overflowed"},
	} {
		code, body := send(t, h, "/train", c.body)
		if code != http.StatusBadRequest || !strings.Contains(string(body), c.want) {
			t.Errorf("train: %d %s, want 400 %q", code, body, c.want)
		}
		var after PredictResponse
		mustCall(t, h, "/predict", probe, &after)
		if after.Probabilities[0][0] != before.Probabilities[0][0] {
			t.Errorf("a failed train replaced the model: P %v -> %v", before.Probabilities, after.Probabilities)
		}
		if _, now := getModel(t, h); now.Hash != mi.Hash {
			t.Errorf("model hash changed after a failed train: %s -> %s", mi.Hash, now.Hash)
		}
	}
	if want, _ := m.Sum(); mi.Hash != want {
		t.Errorf("model hash %s, want %s", mi.Hash, want)
	}
}

// A model trained without names answers to the names its replies use.
func TestUnnamedFeatures(t *testing.T) {
	dir := t.TempDir()
	h := New(dir).Handler()
	X, y := whyRows(5, 1000)
	m, _ := train(t, h, dir, map[string]any{"params": map[string]any{"Objective": "binary", "Rounds": 20, "MaxDepth": 3}, "features": rows(X), "labels": y})
	row := []float64{50, 30, 0.5}
	var byName, byIndex SweepResponse
	mustCall(t, h, "/sweep", map[string]any{"row": row, "feature_name": "f1"}, &byName)
	mustCall(t, h, "/sweep", map[string]any{"row": row, "feature": 1}, &byIndex)
	checkSweep(t, "by name", m, row, 1, 0, byName)
	checkSweep(t, "by index", m, row, 1, 0, byIndex)
	if byName.Name != "f1" {
		t.Errorf("name %q, want f1", byName.Name)
	}
	for _, name := range []string{"f3", "f01", "f-1", "f", "x1"} {
		if code, body := send(t, h, "/sweep", map[string]any{"row": row, "feature_name": name}); code != http.StatusBadRequest {
			t.Errorf("feature_name %q: %d %s, want 400", name, code, body)
		}
	}
}

// TestOlderModel loads a model with the new fields stripped, as an older
// grove saved it: predict, flips and sweep still work, and the rest say why not.
func TestOlderModel(t *testing.T) {
	h, _, dir, _, y := whyServer(t)
	b, _ := os.ReadFile(filepath.Join(dir, "m.json"))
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
	var mi ModelInfo
	mustCall(t, h, "/load?name=old", nil, &mi)
	old, err := grove.LoadFile(filepath.Join(dir, "old.json"))
	if err != nil {
		t.Fatal(err)
	}
	if want, _ := old.Sum(); mi.Hash != want || mi.Ranges != nil || mi.Provenance != nil {
		t.Errorf("old model info: hash %q (want %q), ranges %v, provenance %v", mi.Hash, want, mi.Ranges, mi.Provenance)
	}

	X := [][]float64{{50, 30, 0.5}, {500, 10, 0.5}}
	var wr WhyResponse
	mustCall(t, h, "/why", map[string]any{"features": X}, &wr)
	if len(wr.Notes) != 2 || !strings.HasPrefix(wr.Notes[0], "assess: ") || !strings.HasPrefix(wr.Notes[1], "explain: ") {
		t.Errorf("notes %v, want one assess and one explain note for both rows", wr.Notes)
	}
	nflips := 0
	for i, x := range X {
		r := wr.Rows[i]
		if r.Class == nil || r.Status != "" || r.Explanation != nil {
			t.Errorf("row %d: %+v", i, r)
		}
		fl, _ := old.Flips(x, 0)
		want := 0
		for _, f := range fl {
			if f.Down != nil || f.Up != nil || f.Missing >= 0 || len(f.Fills) > 0 {
				want++
			}
		}
		if len(r.Flips) != want {
			t.Errorf("row %d: %d flips, library has %d", i, len(r.Flips), want)
		}
		nflips += want
	}
	if nflips == 0 {
		t.Error("fixture: the old model has no flips to compare")
	}
	var sr SweepResponse
	mustCall(t, h, "/sweep", map[string]any{"row": X[0], "feature": 0}, &sr)
	checkSweep(t, "old model", old, X[0], 0, 0, sr)
	if code, body := send(t, h, "/predict", map[string]any{"features": X, "assess": true}); code != http.StatusConflict || !strings.Contains(string(body), "no feature ranges") {
		t.Errorf("predict with assess on an old model: %d %s, want 409", code, body)
	}
	if code, body := send(t, h, "/counterfactual", map[string]any{"row": X[0]}); code != http.StatusConflict || !strings.Contains(string(body), "no feature ranges") {
		t.Errorf("counterfactual on an old model: %d %s, want 409", code, body)
	}
	tX, _ := whyRows(1, 2000)
	var tr TuneResponse
	mustCall(t, h, "/tune", map[string]any{"features": rows(tX), "labels": y}, &tr)
	if tr.Overlap != nil || !strings.Contains(tr.OverlapNote, "no provenance") {
		t.Errorf("tune on an old model: overlap %+v note %q", tr.Overlap, tr.OverlapNote)
	}
}

// cut_exact is false when the rounded cut falls outside its interval: a
// narrow interval at a saturated score, where sigmoid rounds to 1.
func TestCutExact(t *testing.T) {
	ok := grove.CutResult{Cut: 0.5, Margin: 0, MarginLo: -1, MarginHi: 1}
	sat := grove.CutResult{Margin: 40, MarginLo: 39.9, MarginHi: 40, Cut: 1} // Margin(1) is an error
	if !cutExact(ok) || cutExact(sat) {
		t.Errorf("cutExact: ok %v, saturated %v", cutExact(ok), cutExact(sat))
	}
	// a one-float interval (m-, m]: the rounded cut maps back below it for
	// some m and above it for others; find one of each
	var below, above bool
	for m := 10.0; m < 30 && !(below && above); m += 0.37 {
		r := grove.CutResult{Margin: m, MarginLo: math.Nextafter(m, 0), MarginHi: m, Cut: 1 / (1 + math.Exp(-m))}
		mg, err := grove.Margin(r.Cut)
		if err != nil || mg == m {
			continue
		}
		if mg < m {
			below = true
		} else {
			above = true
		}
		if cutExact(r) {
			t.Errorf("cutExact(%g): the rounded cut maps to %g, outside (%g, %g]", m, mg, r.MarginLo, r.MarginHi)
		}
	}
	if !below || !above {
		t.Fatalf("fixture: found below %v above %v", below, above)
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
	var l Labels
	if err := json.Unmarshal([]byte(`[0,1,null]`), &l); err == nil || !strings.Contains(err.Error(), "label 2 is null") {
		t.Errorf("a null label: %v %v", l, err)
	}
	if err := json.Unmarshal([]byte(`[0,1.5]`), &l); err != nil || len(l) != 2 || l[1] != 1.5 {
		t.Errorf("labels %v %v", l, err)
	}
	nums := []Num{Num(math.NaN()), Num(math.Inf(1)), Num(math.Inf(-1)), 1.5, 1e21}
	b, _ := json.Marshal(nums)
	if string(b) != `[null,"+Inf","-Inf",1.5,1e+21]` {
		t.Errorf("nums %s", b)
	}
	var back []Num
	if err := json.Unmarshal(b, &back); err != nil || len(back) != len(nums) {
		t.Fatalf("nums back %v %v", back, err)
	}
	for i := range nums {
		if !same(back[i], float64(nums[i])) {
			t.Errorf("num %d: %v back as %v", i, nums[i], back[i])
		}
	}
	// an unencodable reply is a 500, never a 200 with no body
	w := httptest.NewRecorder()
	writeJSON(w, map[string]float64{"v": math.NaN()})
	if w.Code != http.StatusInternalServerError || !strings.Contains(w.Body.String(), "error") {
		t.Errorf("unencodable reply: %d %q", w.Code, w.Body.String())
	}
}
