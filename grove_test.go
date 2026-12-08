package grove

import (
	"bytes"
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// genXOR builds a nonlinear binary problem: label = (x0>.5) XOR (x1>.5), with
// four noise features and 5% label noise. A linear model can't separate it; a
// depth-2+ tree ensemble can.
func genXOR(n int, seed int64) ([][]float64, []float64) {
	rng := rand.New(rand.NewSource(seed))
	X := make([][]float64, n)
	y := make([]float64, n)
	for i := 0; i < n; i++ {
		x := make([]float64, 6)
		for f := range x {
			x[f] = rng.Float64()
		}
		lbl := 0.0
		if (x[0] > 0.5) != (x[1] > 0.5) {
			lbl = 1
		}
		if rng.Float64() < 0.05 {
			lbl = 1 - lbl
		}
		X[i], y[i] = x, lbl
	}
	return X, y
}

// gen3 builds a 3-class problem: the class is a piecewise function of x0 with an
// x1 interaction, plus noise features.
func gen3(n int, seed int64) ([][]float64, []float64) {
	rng := rand.New(rand.NewSource(seed))
	X := make([][]float64, n)
	y := make([]float64, n)
	for i := 0; i < n; i++ {
		x := make([]float64, 5)
		for f := range x {
			x[f] = rng.Float64()
		}
		var c float64
		switch {
		case x[0] > 0.66:
			c = 2
		case x[0] > 0.33:
			c = 1
		default:
			c = 0
		}
		if x[1] > 0.8 { // interaction bump
			c = math.Mod(c+1, 3)
		}
		X[i], y[i] = x, c
	}
	return X, y
}

func accuracy(m *Model, X [][]float64, y []float64) float64 {
	correct := 0
	for i := range X {
		if float64(m.PredictClass(X[i])) == y[i] {
			correct++
		}
	}
	return float64(correct) / float64(len(X))
}

func binaryLogLoss(m *Model, X [][]float64, y []float64) float64 {
	var s float64
	for i := range X {
		p := clamp(m.Predict(X[i])[0], 1e-15, 1-1e-15)
		if y[i] == 1 {
			s -= math.Log(p)
		} else {
			s -= math.Log(1 - p)
		}
	}
	return s / float64(len(X))
}

func TestBinaryLearnsXOR(t *testing.T) {
	Xtr, ytr := genXOR(4000, 1)
	Xte, yte := genXOR(1000, 2)
	m, err := Fit(Xtr, ytr, Params{Objective: Binary, Rounds: 120, MaxDepth: 4, LearningRate: 0.2})
	if err != nil {
		t.Fatal(err)
	}
	acc := accuracy(m, Xte, yte)
	if acc < 0.9 {
		t.Errorf("XOR test accuracy = %.3f, want >= 0.90", acc)
	}
	t.Logf("XOR test accuracy = %.3f, trees = %d", acc, m.TreeCount())
}

func TestMulticlassLearns(t *testing.T) {
	Xtr, ytr := gen3(4000, 3)
	Xte, yte := gen3(1000, 4)
	m, err := Fit(Xtr, ytr, Params{Objective: Multiclass, NumClass: 3, Rounds: 120, MaxDepth: 4, LearningRate: 0.2})
	if err != nil {
		t.Fatal(err)
	}
	acc := accuracy(m, Xte, yte)
	if acc < 0.9 {
		t.Errorf("3-class test accuracy = %.3f, want >= 0.90", acc)
	}
	t.Logf("3-class test accuracy = %.3f", acc)
}

// TestBoostingReducesLoss confirms more rounds cut training loss — boosting works.
func TestBoostingReducesLoss(t *testing.T) {
	X, y := genXOR(3000, 5)
	shallow, _ := Fit(X, y, Params{Objective: Binary, Rounds: 5, MaxDepth: 4, LearningRate: 0.2})
	deep, _ := Fit(X, y, Params{Objective: Binary, Rounds: 150, MaxDepth: 4, LearningRate: 0.2})
	l5, l150 := binaryLogLoss(shallow, X, y), binaryLogLoss(deep, X, y)
	if l150 >= l5 {
		t.Errorf("training loss did not fall: 5 rounds=%.4f, 150 rounds=%.4f", l5, l150)
	}
	t.Logf("train logloss: 5 rounds=%.4f -> 150 rounds=%.4f", l5, l150)
}

// TestImportanceFindsSignal checks the informative features (x0,x1) dominate the
// noise features in the gain ranking.
func TestImportanceFindsSignal(t *testing.T) {
	X, y := genXOR(4000, 6)
	m, _ := Fit(X, y, Params{Objective: Binary, Rounds: 120, MaxDepth: 4, LearningRate: 0.2})
	imp := m.Importance()
	signal := imp[0] + imp[1]
	var noise float64
	for f := 2; f < len(imp); f++ {
		noise += imp[f]
	}
	if signal <= noise {
		t.Errorf("signal importance %.2f should exceed noise %.2f (imp=%v)", signal, noise, imp)
	}
}

func TestSaveLoadRoundTrip(t *testing.T) {
	X, y := genXOR(1500, 7)
	m, _ := Fit(X, y, Params{Objective: Binary, Rounds: 40, MaxDepth: 3})
	var buf bytes.Buffer
	if err := m.Save(&buf); err != nil {
		t.Fatal(err)
	}
	m2, err := Load(&buf)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 100; i++ {
		if a, b := m.Predict(X[i])[0], m2.Predict(X[i])[0]; math.Abs(a-b) > 1e-12 {
			t.Fatalf("row %d: reloaded prediction %.9f != %.9f", i, b, a)
		}
	}
}

// A SaveFile that fails (here the model can't be encoded) must leave the file
// already at path byte-identical and no temp file beside it.
func TestSaveFileFailureKeepsOldFile(t *testing.T) {
	X, y := genXOR(300, 7)
	good, err := Fit(X, y, Params{Objective: Binary, Rounds: 5, MaxDepth: 3})
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "m.json")
	if err := good.SaveFile(path); err != nil {
		t.Fatal(err)
	}
	before, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	bad := *good
	bad.Base = []float64{math.NaN()}
	if err := bad.SaveFile(path); err == nil || !strings.Contains(err.Error(), "unsupported value") {
		t.Fatalf("SaveFile of an unencodable model: err = %v, want an unsupported value error", err)
	}
	after, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(before, after) {
		t.Errorf("failed SaveFile changed the existing file: %d bytes before, %d after", len(before), len(after))
	}
	if _, err := LoadFile(path); err != nil {
		t.Errorf("old model no longer loads: %v", err)
	}
	if ents, _ := os.ReadDir(dir); len(ents) != 1 {
		t.Errorf("directory holds %d entries after a failed SaveFile, want only the model", len(ents))
	}
}

// SaveFile replaces the file in place of rewriting it: a good save leaves no
// temp file, and the file keeps the mode it had.
func TestSaveFileMode(t *testing.T) {
	X, y := genXOR(300, 7)
	m, err := Fit(X, y, Params{Objective: Binary, Rounds: 5, MaxDepth: 3})
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	fresh := filepath.Join(dir, "fresh.json")
	if err := m.SaveFile(fresh); err != nil {
		t.Fatal(err)
	}
	ref, err := os.Create(filepath.Join(t.TempDir(), "ref")) // the mode the umask gives
	if err != nil {
		t.Fatal(err)
	}
	ref.Close()
	refInfo, _ := os.Stat(ref.Name())
	if fi, err := os.Stat(fresh); err != nil || fi.Mode().Perm() != refInfo.Mode().Perm() {
		t.Errorf("new file: stat %v, err %v, want mode %v as os.Create gives", fi, err, refInfo.Mode().Perm())
	}
	kept := filepath.Join(dir, "kept.json")
	if err := os.WriteFile(kept, []byte("old"), 0o640); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(kept, 0o640); err != nil {
		t.Fatal(err)
	}
	if err := m.SaveFile(kept); err != nil {
		t.Fatal(err)
	}
	if fi, err := os.Stat(kept); err != nil || fi.Mode().Perm() != 0o640 {
		t.Errorf("overwritten file: stat %v, err %v, want mode 0640", fi, err)
	}
	if _, err := LoadFile(kept); err != nil {
		t.Errorf("saved model does not load: %v", err)
	}
	if ents, _ := os.ReadDir(dir); len(ents) != 2 {
		t.Errorf("directory holds %d entries, want 2 (no temp files)", len(ents))
	}
}

func TestDeterministicSeed(t *testing.T) {
	X, y := genXOR(2000, 8)
	p := Params{Objective: Binary, Rounds: 50, MaxDepth: 4, Subsample: 0.7, Seed: 42}
	m1, _ := Fit(X, y, p)
	m2, _ := Fit(X, y, p)
	for i := range X {
		if m1.Predict(X[i])[0] != m2.Predict(X[i])[0] {
			t.Fatalf("same seed produced different predictions at row %d", i)
		}
	}
}

func TestFitErrors(t *testing.T) {
	if _, err := Fit(nil, nil, Params{}); err == nil {
		t.Error("empty dataset should error")
	}
	if _, err := Fit([][]float64{{1}}, []float64{0, 1}, Params{}); err == nil {
		t.Error("mismatched X/y lengths should error")
	}
	if _, err := Fit([][]float64{{1}}, []float64{5}, Params{Objective: Multiclass, NumClass: 3}); err == nil {
		t.Error("label out of class range should error")
	}
	// An attacker-controlled NumClass/Rounds (e.g. over a served Train
	// endpoint) must be rejected before it drives any O(NumClass) or
	// O(Rounds*NumClass) allocation/loop — not merely accepted and left to
	// exhaust memory or CPU.
	if _, err := Fit([][]float64{{1}}, []float64{0}, Params{Objective: Multiclass, NumClass: 2_000_000_000}); err == nil {
		t.Error("absurd NumClass should error, not attempt to allocate")
	}
	if _, err := Fit([][]float64{{1}}, []float64{0, 1}, Params{Objective: Binary, Rounds: 2_000_000_000}); err == nil {
		t.Error("absurd Rounds should error, not run unbounded")
	}
}

func TestEarlyStopping(t *testing.T) {
	X, y := genXOR(4000, 20)
	es, err := Fit(X, y, Params{Objective: Binary, Rounds: 500, MaxDepth: 4, LearningRate: 0.2, EarlyStop: 12, ValFraction: 0.2})
	if err != nil {
		t.Fatal(err)
	}
	if es.TreeCount() >= 500 {
		t.Errorf("early stopping did not trim the ensemble: %d trees", es.TreeCount())
	}
	Xte, yte := genXOR(1000, 21)
	if acc := accuracy(es, Xte, yte); acc < 0.9 {
		t.Errorf("early-stopped test accuracy %.3f < 0.90", acc)
	}
	t.Logf("early stop kept %d/500 rounds, test acc %.3f", es.TreeCount(), accuracy(es, Xte, yte))
}

func TestBatchAndVersion(t *testing.T) {
	X, y := genXOR(1000, 30)
	m, _ := Fit(X, y, Params{Objective: Binary, Rounds: 30, MaxDepth: 3})
	if m.Version != baseVersion {
		t.Errorf("Version = %d, want %d", m.Version, baseVersion)
	}
	pc := m.PredictClassBatch(X[:50])
	pb := m.PredictBatch(X[:50])
	for i := 0; i < 50; i++ {
		if pc[i] != m.PredictClass(X[i]) || pb[i][0] != m.Predict(X[i])[0] {
			t.Fatalf("batch prediction disagrees with single at row %d", i)
		}
	}
	var buf bytes.Buffer
	m.Save(&buf)
	future := bytes.Replace(buf.Bytes(), []byte(`"version": 1`), []byte(`"version": 99`), 1)
	if _, err := Load(bytes.NewReader(future)); err == nil {
		t.Error("a model with a newer version should be rejected")
	}
}

func TestRegression(t *testing.T) {
	// target = 3*x0 + 2*x1^2 - x2, with light noise
	rng := rand.New(rand.NewSource(40))
	const n = 3000
	X := make([][]float64, n)
	y := make([]float64, n)
	for i := range X {
		x := []float64{rng.Float64(), rng.Float64(), rng.Float64(), rng.Float64()}
		X[i] = x
		y[i] = 3*x[0] + 2*x[1]*x[1] - x[2] + rng.NormFloat64()*0.05
	}
	m, err := Fit(X, y, Params{Objective: Regression, Rounds: 300, MaxDepth: 4, LearningRate: 0.1, EarlyStop: 15})
	if err != nil {
		t.Fatal(err)
	}
	var se float64
	const nt = 1000
	for i := 0; i < nt; i++ {
		x := []float64{rng.Float64(), rng.Float64(), rng.Float64(), rng.Float64()}
		truth := 3*x[0] + 2*x[1]*x[1] - x[2]
		d := m.PredictValue(x) - truth
		se += d * d
	}
	rmse := math.Sqrt(se / nt)
	if rmse > 0.2 {
		t.Errorf("regression RMSE %.3f too high", rmse)
	}
	var buf bytes.Buffer
	m.Save(&buf)
	m2, err := Load(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(m2.Predict(X[0])[0]-m.Predict(X[0])[0]) > 1e-12 {
		t.Fatal("regression save/load mismatch")
	}
	t.Logf("regression RMSE %.3f, %d trees", rmse, m.TreeCount())
}

func TestMissingValues(t *testing.T) {
	// x0 decides the class, but ~20% of x0 values are missing (NaN) after the
	// label is fixed; x1 is noise. The model must learn from present x0, route
	// missing without panicking, and keep present-row accuracy high.
	rng := rand.New(rand.NewSource(50))
	const n = 4000
	X := make([][]float64, n)
	y := make([]float64, n)
	for i := range X {
		x0 := rng.Float64()
		lbl := 0.0
		if x0 > 0.5 {
			lbl = 1
		}
		if rng.Float64() < 0.2 {
			x0 = math.NaN()
		}
		X[i], y[i] = []float64{x0, rng.Float64()}, lbl
	}
	m, err := Fit(X, y, Params{Objective: Binary, Rounds: 80, MaxDepth: 3, LearningRate: 0.2})
	if err != nil {
		t.Fatal(err)
	}
	correct, total := 0, 1000
	for i := 0; i < total; i++ {
		x0 := rng.Float64()
		truth := 0.0
		if x0 > 0.5 {
			truth = 1
		}
		if float64(m.PredictClass([]float64{x0, rng.Float64()})) == truth {
			correct++
		}
		_ = m.PredictClass([]float64{math.NaN(), rng.Float64()}) // must not panic
	}
	if acc := float64(correct) / float64(total); acc < 0.9 {
		t.Errorf("present-row accuracy %.3f < 0.90", acc)
	}
	var buf bytes.Buffer
	m.Save(&buf)
	m2, err := Load(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if m2.PredictClass([]float64{math.NaN(), 0.5}) != m.PredictClass([]float64{math.NaN(), 0.5}) {
		t.Fatal("missing-value routing not preserved across save/load")
	}
}

// TestGoldenPredictions is the versioned known-data confirmation: a fixed dataset
// and params produce a deterministic model, and these committed reference values
// pin its predictions. A change here means the training math moved — intended or
// not. (Tolerance absorbs cross-platform float rounding; a real regression shifts
// predictions far more.)
func TestGoldenPredictions(t *testing.T) {
	X, y := genXOR(800, 12345)
	m, err := Fit(X, y, Params{Objective: Binary, Rounds: 60, MaxDepth: 4, LearningRate: 0.2, Seed: 7})
	if err != nil {
		t.Fatal(err)
	}
	if m.TreeCount() != 60 {
		t.Fatalf("TreeCount = %d, want 60", m.TreeCount())
	}
	cases := []struct {
		x    []float64
		want float64
	}{
		{[]float64{0.2, 0.8, 0.5, 0.5, 0.5, 0.5}, 0.966291642881},
		{[]float64{0.8, 0.2, 0.5, 0.5, 0.5, 0.5}, 0.855548805048},
		{[]float64{0.2, 0.2, 0.5, 0.5, 0.5, 0.5}, 0.029341303312},
		{[]float64{0.9, 0.9, 0.5, 0.5, 0.5, 0.5}, 0.031087235307},
		{[]float64{0.4, 0.6, 0.5, 0.5, 0.5, 0.5}, 0.741519308524},
	}
	for i, c := range cases {
		got := m.Predict(c.x)[0]
		if math.Abs(got-c.want) > 1e-6 {
			t.Errorf("golden[%d]: got %.12f, want %.12f", i, got, c.want)
		}
	}
}

func TestNeutralAndInputValidation(t *testing.T) {
	X, y := genXOR(500, 60)
	m, _ := Fit(X, y, Params{Objective: Binary, Rounds: 20, MaxDepth: 3})
	// C1: a short binary vector is neutral 0.5, not a confident 1.0
	if p := m.Predict([]float64{0.5})[0]; p != 0.5 {
		t.Errorf("binary short-vector Predict = %v, want 0.5", p)
	}
	if _, p := m.PredictClassProba([]float64{0.5}); p != 0.5 {
		t.Errorf("binary short-vector PredictClassProba prob = %v, want 0.5", p)
	}
	// C2: zero-feature and ragged rows error instead of panicking
	if _, err := Fit([][]float64{{}, {}}, []float64{0, 1}, Params{}); err == nil {
		t.Error("zero-feature dataset should error")
	}
	if _, err := Fit([][]float64{{1, 2}, {3}}, []float64{0, 1}, Params{}); err == nil {
		t.Error("ragged rows should error")
	}
	// C6: an unknown objective is rejected on Load
	var buf bytes.Buffer
	m.Save(&buf)
	bad := bytes.Replace(buf.Bytes(), []byte(`"objective": "binary"`), []byte(`"objective": "bogus"`), 1)
	if _, err := Load(bytes.NewReader(bad)); err == nil {
		t.Error("unknown objective should be rejected on Load")
	}
}

// A split's gain squares a gradient sum, so it overflows long before a leaf
// value does. Fit refuses such a model, since it could not be saved, instead
// of returning it (grove 0.4.0 returned it, and Save then failed).
func TestGainOverflowRefused(t *testing.T) {
	X := [][]float64{{1}, {2}, {3}, {4}, {5}, {6}}
	y := []float64{0, 0, 0, 1e160, 1e160, 1e160}
	if _, err := Fit(X, y, Params{Objective: Regression, Rounds: 2, MaxDepth: 2}); err == nil || !strings.Contains(err.Error(), "rescale the labels") {
		t.Errorf("labels near 1e160: error %v", err)
	}
	// (FuzzFit's seed "80\xff\xff0" reaches the same through a weight of 1e300)
	// just below the overflow, the model saves
	y = []float64{0, 0, 0, 1e150, 1e150, 1e150}
	m, err := Fit(X, y, Params{Objective: Regression, Rounds: 2, MaxDepth: 2})
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := m.Save(&buf); err != nil {
		t.Errorf("labels near 1e150: %v", err)
	}
}

// Past about 1.3e154 the root's own score G²/(H+λ) overflows too, so a split's
// gain is Inf+x-Inf = NaN and never beats the best, and no tree splits. That
// used to return a mean-only model with no error, where labels just under it
// got the overflow error.
func TestHugeLabelsRefused(t *testing.T) {
	X := make([][]float64, 200)
	y := make([]float64, 200)
	for i := range X {
		X[i] = []float64{float64(i)}
		if i >= 100 {
			y[i] = 1e200
		}
	}
	for name, o := range map[string]Options{
		"plain":    {Params: Params{Objective: Regression}},
		"monotone": {Params: Params{Objective: Regression, Rounds: 3, MaxDepth: 2}, Monotone: []int{1}},
	} {
		if _, err := FitWith(X, y, o); err == nil || !strings.Contains(err.Error(), "rescale the labels") {
			t.Errorf("%s, labels of 1e200: error %v", name, err)
		}
	}
}

// An infinite feature value is binned on its own side, not merged with its
// neighbour through a NaN or infinite edge: a column with -Inf, +Inf, or both
// ±1e308 learns exactly what the same column with ordinary outliers learns,
// and the model saves.
func TestInfiniteFeatureValues(t *testing.T) {
	col := func(lo, hi float64) ([][]float64, []float64) {
		var X [][]float64
		var y []float64
		for i := range 200 {
			v, lab := float64(i%10), 0.0
			switch i % 8 {
			case 0:
				v, lab = lo, 1
			case 4:
				v = hi
			}
			X = append(X, []float64{v})
			y = append(y, lab)
		}
		return X, y
	}
	p := Params{Objective: Binary, Rounds: 20, MaxDepth: 2}
	refX, refY := col(-100, 100)
	ref, err := Fit(refX, refY, p)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct{ lo, hi float64 }{
		{math.Inf(-1), 100}, {-100, math.Inf(1)}, {math.Inf(-1), math.Inf(1)}, {-1e308, 1e308}, {-math.MaxFloat64, math.MaxFloat64},
	} {
		X, y := col(c.lo, c.hi)
		m, err := Fit(X, y, p)
		if err != nil {
			t.Fatalf("%g, %g: %v", c.lo, c.hi, err)
		}
		for i := range 8 {
			if got, want := m.Predict(X[i])[0], ref.Predict(refX[i])[0]; got != want {
				t.Errorf("%g, %g: row %d (x %g): P %v, with outliers ±100 %v", c.lo, c.hi, i, X[i][0], got, want)
			}
		}
		if err := m.Save(io.Discard); err != nil {
			t.Errorf("%g, %g: %v", c.lo, c.hi, err)
		}
	}
	// adjacent values spanning more than the float64 range, and infinities
	inf, mx := math.Inf(1), math.MaxFloat64
	for _, c := range []struct{ a, b, want float64 }{
		{-mx, mx, 0}, {-1e308, 1e308, 0}, {-inf, 5, -mx}, {5, inf, mx}, {-inf, inf, 0}, {1, 3, 2},
	} {
		if got := midpoint(c.a, c.b); got != c.want {
			t.Errorf("midpoint(%g, %g) = %g, want %g", c.a, c.b, got, c.want)
		}
	}
}

// A tree over many distinct features can reach depth n-1, and the cost of
// TreeSHAP is cubic in depth, so a depth with no cap is a way to make a model
// that cannot be explained. Fit refuses a depth above 64.
func TestFitRefusesDeepTrees(t *testing.T) {
	const n = 200
	X := make([][]float64, n)
	y := make([]float64, n)
	for i := range X {
		X[i] = make([]float64, n)
		X[i][i] = 1
		y[i] = float64(i % 2)
	}
	_, err := Fit(X, y, Params{Objective: Binary, Rounds: 1, MaxDepth: 1 << 30, MinChildWeight: 1e-9, Lambda: -1})
	if err == nil || !strings.Contains(err.Error(), "MaxDepth exceeds the maximum of 64") {
		t.Errorf("MaxDepth 1<<30: error %v", err)
	}
	if _, err := Fit(X, y, Params{Objective: Binary, Rounds: 1, MaxDepth: 65}); err == nil {
		t.Error("MaxDepth 65 accepted")
	}
	if _, err := Fit(X, y, Params{Objective: Binary, Rounds: 1, MaxDepth: 64}); err != nil {
		t.Errorf("MaxDepth 64: %v", err)
	}
}

// A negative Gamma lets a split with no gain through (the best gain starts at
// Gamma), so a fit grew nodes that predict nothing new. Fit refuses it.
func TestFitRefusesNegativeGamma(t *testing.T) {
	X, y := genXOR(200, 3)
	for _, g := range []float64{-1, -1e-9} {
		if _, err := Fit(X, y, Params{Rounds: 3, Gamma: g}); err == nil || !strings.Contains(err.Error(), "Gamma must not be negative") {
			t.Errorf("Gamma %g: error %v, want a refusal", g, err)
		}
	}
	if _, err := Fit(X, y, Params{Rounds: 3, Gamma: 0}); err != nil {
		t.Errorf("Gamma 0: %v", err)
	}
	if _, err := Fit(X, y, Params{Rounds: 3, Gamma: 0.5}); err != nil {
		t.Errorf("Gamma 0.5: %v", err)
	}
}

// MaxNodes caps the nodes of every tree the fit grows. A fit that needs no
// more than the cap is the uncapped fit, bit for bit; one more node and the
// fit is refused, for Binary and for Multiclass (where the cap spans the
// classes' trees) alike.
func TestFitWithMaxNodes(t *testing.T) {
	X, y := genXOR(300, 5)
	for _, p := range []Params{
		{Rounds: 20, MaxDepth: 5, MinChildWeight: 1e-6},
		{Objective: Multiclass, NumClass: 3, Rounds: 8, MaxDepth: 5, MinChildWeight: 1e-6},
	} {
		Xf, yf := X, y
		if p.Objective == Multiclass {
			Xf, yf = gen3(300, 5)
		}
		free, err := FitWith(Xf, yf, Options{Params: p})
		if err != nil {
			t.Fatal(err)
		}
		total := 0
		for _, round := range free.Rounds {
			for _, tr := range round {
				total += len(tr.Nodes)
			}
		}
		capped, err := FitWith(Xf, yf, Options{Params: p, MaxNodes: total})
		if err != nil {
			t.Fatalf("%s: MaxNodes = the %d nodes it needs: %v", p.Objective, total, err)
		}
		a, _ := free.Sum()
		if b, _ := capped.Sum(); a != b {
			t.Errorf("%s: a cap it does not reach changed the model", p.Objective)
		}
		_, err = FitWith(Xf, yf, Options{Params: p, MaxNodes: total - 1})
		if err == nil || !strings.Contains(err.Error(), fmt.Sprintf("MaxNodes, %d tree nodes", total-1)) {
			t.Errorf("%s: MaxNodes %d (one under): error %v, want a refusal naming it", p.Objective, total-1, err)
		}
	}
	if _, err := FitWith(X, y, Options{MaxNodes: -1}); err == nil {
		t.Error("negative MaxNodes accepted")
	}
}
