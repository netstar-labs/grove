package serve

import (
	"bytes"
	"encoding/json"
	"math/rand"
	"net/http"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"github.com/netstar-labs/grove"
)

// calibrate posts /calibrate with save and returns the reply and the
// calibrated model read back from the file the server saved.
func calibrate(t *testing.T, h http.Handler, dir string, body map[string]any) (CalibrateResponse, *grove.Model) {
	t.Helper()
	body["save"] = "cal"
	var cr CalibrateResponse
	mustCall(t, h, "/calibrate", body, &cr)
	m, err := grove.LoadFile(filepath.Join(dir, "cal.json"))
	if err != nil {
		t.Fatal(err)
	}
	return cr, m
}

// setCases counts the set sizes a checkSets pass saw.
type setCases struct{ empty, single, multi int }

// checkSets compares the sets in a reply with the library's.
func checkSets(t *testing.T, tag string, m *grove.Model, X [][]float64, sets [][]int, labels [][]string) setCases {
	t.Helper()
	var c setCases
	if len(sets) != len(X) || (len(m.Classes) > 0 && len(labels) != len(X)) {
		t.Fatalf("%s: %d sets, %d label lists for %d rows", tag, len(sets), len(labels), len(X))
	}
	for i, x := range X {
		want, err := m.PredictSet(x)
		if err != nil {
			t.Fatal(err)
		}
		if want == nil {
			want = []int{}
		}
		if !slices.Equal(sets[i], want) || sets[i] == nil {
			t.Errorf("%s row %d: set %v, library %v", tag, i, sets[i], want)
		}
		if len(m.Classes) > 0 {
			names := make([]string, len(want))
			for j, k := range want {
				names[j] = m.Classes[k]
			}
			if !slices.Equal(labels[i], names) {
				t.Errorf("%s row %d: set labels %v, want %v", tag, i, labels[i], names)
			}
		}
		switch len(want) {
		case 0:
			c.empty++
		case 1:
			c.single++
		default:
			c.multi++
		}
	}
	return c
}

func TestCalibrateMatchesLibrary(t *testing.T) {
	h, m, dir, _, _ := whyServer(t)
	cX, cy := whyRows(2, 1500)
	tX, ty := whyRows(3, 1500)
	probe := tX[:200]

	// not calibrated yet: the set tools say so, and /why has no set
	if code := call(t, h, "/predict", map[string]any{"features": rows(probe), "set": true}, nil); code != 409 {
		t.Errorf("predict set before calibrate: %d, want 409", code)
	}
	if code := call(t, h, "/coverage", map[string]any{"features": rows(tX), "labels": ty}, nil); code != 409 {
		t.Errorf("coverage before calibrate: %d, want 409", code)
	}
	if _, b := send(t, h, "/why", map[string]any{"features": rows(probe[:3])}); bytes.Contains(b, []byte(`"set`)) {
		t.Errorf("why before calibrate has a set: %s", b)
	}

	// defaults: alpha 0.1, mode class
	cr, cm := calibrate(t, h, dir, map[string]any{"features": rows(cX), "labels": cy})
	want, err := m.Calibrate(cX, cy, 0.1, grove.ConformalByClass)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(cr.Calibration, want) || !reflect.DeepEqual(cm.Conformal, want) {
		t.Errorf("calibration %+v, saved %+v, library %+v", cr.Calibration, cm.Conformal, want)
	}
	prev, _ := m.Sum()
	if sum, _ := cm.Sum(); cr.Hash != sum || cr.PreviousHash != prev || cr.Hash == prev {
		t.Errorf("hash %s previous %s; saved model %s, uncalibrated %s", cr.Hash, cr.PreviousHash, sum, prev)
	}
	if cr.MinRows != grove.ConformalMinRows(0.1) || cr.Overlap == nil || cr.Overlap.SameData || cr.Overlap.Found != 0 {
		t.Errorf("min_rows %d overlap %+v", cr.MinRows, cr.Overlap)
	}
	if _, mi := getModel(t, h); mi.Hash != cr.Hash || !reflect.DeepEqual(mi.Conformal, want) {
		t.Errorf("/model hash %s conformal %+v after calibrate", mi.Hash, mi.Conformal)
	}

	var pr PredictResponse
	mustCall(t, h, "/predict", map[string]any{"features": rows(probe), "set": true}, &pr)
	if c := checkSets(t, "predict", cm, probe, pr.Sets, pr.SetLabels); c.single == 0 || c.multi == 0 {
		t.Errorf("fixture: want one-class and multi-class sets, got %+v", c)
	}
	var plain PredictResponse
	mustCall(t, h, "/predict", map[string]any{"features": rows(probe)}, &plain)
	if plain.Sets != nil || !reflect.DeepEqual(plain.Probabilities, pr.Probabilities) {
		t.Error("predict without set: sets present, or the scores changed with the calibration")
	}

	var wr WhyResponse
	mustCall(t, h, "/why", map[string]any{"features": rows(probe[:60])}, &wr)
	var sets [][]int
	var labels [][]string
	for _, r := range wr.Rows {
		if r.Set == nil {
			t.Fatal("why: calibrated model, row without a set")
		}
		sets, labels = append(sets, *r.Set), append(labels, r.SetLabels)
	}
	checkSets(t, "why", cm, probe[:60], sets, labels)

	var cv CoverageResponse
	mustCall(t, h, "/coverage", map[string]any{"features": rows(tX), "labels": ty}, &cv)
	checkCoverage(t, "test rows", cm, tX, ty, cv)
	if cv.CalibrationRows {
		t.Error("coverage on test rows: calibration_rows true")
	}
	cv = CoverageResponse{}
	mustCall(t, h, "/coverage", map[string]any{"features": rows(cX), "labels": cy}, &cv)
	if !cv.CalibrationRows {
		t.Error("coverage on the calibration rows: calibration_rows false")
	}

	firstHash := cr.Hash
	// marginal at a large alpha gives empty sets, which go out as [], not null
	cr, cm = calibrate(t, h, dir, map[string]any{"features": rows(cX), "labels": cy, "alpha": 0.5, "mode": "marginal"})
	if cr.Calibration.Mode != grove.ConformalMarginal || len(cr.Calibration.Thresholds) != 1 {
		t.Fatalf("marginal calibration %+v", cr.Calibration)
	}
	if cr.PreviousHash != firstHash { // recalibrating replaces the first calibration
		t.Errorf("recalibrate: previous hash %s, want the first calibration's %s", cr.PreviousHash, firstHash)
	}
	code, b := send(t, h, "/predict", map[string]any{"features": rows(probe), "set": true})
	if code != 200 {
		t.Fatalf("predict set: %d %s", code, b)
	}
	pr = PredictResponse{}
	if err := json.Unmarshal(b, &pr); err != nil {
		t.Fatal(err)
	}
	if c := checkSets(t, "marginal", cm, probe, pr.Sets, pr.SetLabels); c.empty == 0 {
		t.Errorf("fixture: want empty sets at alpha 0.5 marginal, got %+v", c)
	}
	if !bytes.Contains(b, []byte(`[]`)) || bytes.Contains(b, []byte(`null`)) {
		t.Errorf("an empty set must be [], never null: %s", b[:min(len(b), 300)])
	}
}

// checkCoverage compares a /coverage reply with the library, field by field.
func checkCoverage(t *testing.T, tag string, m *grove.Model, X [][]float64, y []float64, cv CoverageResponse) {
	t.Helper()
	r, err := m.Coverage(X, y)
	if err != nil {
		t.Fatal(err)
	}
	c := m.Conformal
	if cv.Alpha != c.Alpha || cv.Mode != c.Mode || cv.Rows != r.Rows || cv.Covered != r.Covered ||
		cv.Coverage != float64(r.Covered)/float64(r.Rows) || cv.Empty != r.Empty || cv.Single != r.Single ||
		cv.Multi != r.Multi || cv.SingleCorrect != r.SingleCorrect || !same(cv.MeanSize, r.MeanSize) {
		t.Errorf("%s: coverage %+v, library %+v", tag, cv, r)
	}
	if len(cv.PerClass) != len(r.PerClass) {
		t.Fatalf("%s: %d classes, library %d", tag, len(cv.PerClass), len(r.PerClass))
	}
	for i, pc := range r.PerClass {
		o := cv.PerClass[i]
		if o.Class != pc.Class || o.Label != className(m, pc.Class) || o.Rows != pc.Rows || o.Covered != pc.Covered ||
			o.Coverage != float64(pc.Covered)/float64(pc.Rows) || o.Alone != pc.Alone || o.Right != pc.Right {
			t.Errorf("%s class %d: %+v, library %+v", tag, i, o, pc)
		}
	}
}

func TestCalibrateOtherObjectives(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	gen := func(n int) (X [][]float64, cls, val []float64) {
		for i := 0; i < n; i++ {
			x := []float64{rng.Float64(), rng.Float64(), rng.Float64()}
			c := 0.0
			if x[0]+0.2*rng.NormFloat64() > 0.66 {
				c = 2
			} else if x[0]+0.2*rng.NormFloat64() > 0.33 {
				c = 1
			}
			X, cls, val = append(X, x), append(cls, c), append(val, 10*x[0]+x[2]+rng.NormFloat64())
		}
		return
	}
	X, cls, val := gen(2000)
	cX, ccls, cval := gen(800)
	tX, tcls, tval := gen(800)

	dir := t.TempDir()
	h := New(dir).Handler()
	train(t, h, dir, map[string]any{
		"params":   map[string]any{"Objective": "multiclass", "NumClass": 3, "Rounds": 30, "MaxDepth": 3},
		"features": rows(X), "labels": cls, "classes": []string{"low", "mid", "high"},
	})
	cr, cm := calibrate(t, h, dir, map[string]any{"features": rows(cX), "labels": ccls, "alpha": 0.1})
	if len(cr.Calibration.Thresholds) != 3 {
		t.Fatalf("multiclass class mode: %d thresholds, want 3", len(cr.Calibration.Thresholds))
	}
	var pr PredictResponse
	mustCall(t, h, "/predict", map[string]any{"features": rows(tX[:300]), "set": true}, &pr)
	if c := checkSets(t, "multiclass", cm, tX[:300], pr.Sets, pr.SetLabels); c.single == 0 || c.multi == 0 {
		t.Errorf("multiclass fixture: %+v", c)
	}
	var cv CoverageResponse
	mustCall(t, h, "/coverage", map[string]any{"features": rows(tX), "labels": tcls}, &cv)
	checkCoverage(t, "multiclass", cm, tX, tcls, cv)

	train(t, h, dir, map[string]any{
		"params":   map[string]any{"Objective": "regression", "Rounds": 30, "MaxDepth": 3},
		"features": rows(X), "labels": val,
	})
	cr, cm = calibrate(t, h, dir, map[string]any{"features": rows(cX), "labels": cval, "mode": "class"})
	if cr.Calibration.Mode != grove.ConformalMarginal {
		t.Errorf("regression mode %q, want marginal", cr.Calibration.Mode)
	}
	pr = PredictResponse{}
	mustCall(t, h, "/predict", map[string]any{"features": rows(tX[:50]), "set": true}, &pr)
	var wr WhyResponse
	mustCall(t, h, "/why", map[string]any{"features": rows(tX[:50])}, &wr)
	if len(pr.Intervals) != 50 || pr.Sets != nil {
		t.Fatalf("regression predict set: %d intervals, sets %v", len(pr.Intervals), pr.Sets)
	}
	for i, x := range tX[:50] {
		lo, hi, err := cm.PredictInterval(x)
		if err != nil {
			t.Fatal(err)
		}
		iv := wr.Rows[i].Interval
		if !same(pr.Intervals[i][0], lo) || !same(pr.Intervals[i][1], hi) || iv == nil || !same(iv[0], lo) || !same(iv[1], hi) || wr.Rows[i].Set != nil {
			t.Errorf("row %d: predict %v why %v, library [%g, %g]", i, pr.Intervals[i], iv, lo, hi)
		}
	}
	var cv2 CoverageResponse
	mustCall(t, h, "/coverage", map[string]any{"features": rows(tX), "labels": tval}, &cv2)
	checkCoverage(t, "regression", cm, tX, tval, cv2)

	// too few rows for the level: unbounded intervals, written as "-Inf"/"+Inf"
	calibrate(t, h, dir, map[string]any{"features": rows(cX[:5]), "labels": cval[:5], "alpha": 0.1})
	_, b := send(t, h, "/predict", map[string]any{"features": rows(tX[:1]), "set": true})
	if !bytes.Contains(b, []byte(`"intervals":[["-Inf","+Inf"]]`)) {
		t.Errorf("unbounded interval: %s", b)
	}
	_, b = send(t, h, "/coverage", map[string]any{"features": rows(tX), "labels": tval})
	if !bytes.Contains(b, []byte(`"mean_size":"+Inf"`)) {
		t.Errorf("unbounded coverage: %s", b)
	}
}

func TestCalibrateErrors(t *testing.T) {
	h, _, _, X, y := whyServer(t)
	X, y = X[:300], y[:300]
	for _, tc := range []struct {
		name string
		body map[string]any
		code int
	}{
		{"alpha 0", map[string]any{"features": rows(X), "labels": y, "alpha": 0}, 400},
		{"alpha 1.5", map[string]any{"features": rows(X), "labels": y, "alpha": 1.5}, 400},
		{"unknown mode", map[string]any{"features": rows(X), "labels": y, "mode": "bogus"}, 400},
		{"label not a class", map[string]any{"features": rows(X[:2]), "labels": []float64{0, 2}}, 400},
		{"null label", map[string]any{"features": rows(X[:2]), "labels": []any{0, nil}}, 400},
		{"label count", map[string]any{"features": rows(X), "labels": y[:10]}, 400},
		{"short row", map[string]any{"features": []any{[]any{1.0}}, "labels": []float64{0}}, 400},
		{"no rows", map[string]any{"features": []any{}, "labels": []float64{}}, 400},
	} {
		if code, b := send(t, h, "/calibrate", tc.body); code != tc.code {
			t.Errorf("%s: %d %s, want %d", tc.name, code, b, tc.code)
		}
	}
	// a refused request changes nothing: not even with a bad save name, which
	// is only noticed when saving
	_, before := getModel(t, h)
	for _, path := range []string{"/calibrate", "/train"} {
		body := map[string]any{"features": rows(X), "labels": y, "save": "../x", "params": map[string]any{"Objective": "binary", "Rounds": 3}}
		if code, b := send(t, h, path, body); code != 400 {
			t.Errorf("%s with save ../x: %d %s, want 400", path, code, b)
		}
		if _, after := getModel(t, h); after.Hash != before.Hash || after.Conformal != nil {
			t.Errorf("%s refused, yet the model changed: hash %s -> %s", path, before.Hash, after.Hash)
		}
	}
	// a label too large for an int is refused, not converted
	if code, b := send(t, h, "/calibrate", map[string]any{"features": rows(X[:2]), "labels": []float64{0, 1e300}}); code != 400 {
		t.Errorf("label 1e300: %d %s, want 400", code, b)
	}
	mustCall(t, h, "/calibrate", map[string]any{"features": rows(X), "labels": y}, nil)
	if code, _ := send(t, h, "/coverage", map[string]any{"features": rows(X[:2]), "labels": []float64{0, 2}}); code != 400 {
		t.Errorf("coverage with a bad label: %d, want 400", code)
	}
	if code, _ := send(t, h, "/predict", map[string]any{"features": []any{[]any{1.0}}, "set": true}); code != 400 {
		t.Errorf("predict set with a short row: %d, want 400", code)
	}
	if code, _ := send(t, New(t.TempDir()).Handler(), "/calibrate", map[string]any{"features": rows(X), "labels": y}); code != 409 {
		t.Errorf("calibrate with no model: %d, want 409", code)
	}
}

// A calibration computed for one model must not land on another that
// replaced it meanwhile.
func TestCalibrateModelChanged(t *testing.T) {
	s := New(t.TempDir())
	X, y := whyRows(1, 400)
	if _, err := s.Train(TrainRequest{Params: grove.Params{Objective: grove.Binary, Rounds: 5}, Features: X, Labels: y}); err != nil {
		t.Fatal(err)
	}
	first, _ := s.snapshot()
	calibrateHook = func() { // a /train lands while the calibration is computed
		if _, err := s.Train(TrainRequest{Params: grove.Params{Objective: grove.Binary, Rounds: 6}, Features: X, Labels: y}); err != nil {
			t.Fatal(err)
		}
	}
	defer func() { calibrateHook = nil }()
	if _, err := s.Calibrate(CalibrateRequest{Features: X, Labels: y}); err != errModelChanged {
		t.Errorf("err %v, want errModelChanged", err)
	}
	if cur, _ := s.snapshot(); cur == first || cur.Conformal != nil {
		t.Error("the newer model was replaced, or calibrated with the old model's calibration")
	}
}
