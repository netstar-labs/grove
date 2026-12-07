package grove

import (
	"math/rand"
	"testing"
)

// genWide is a wide-feature binary problem (label from x0,x1; the rest noise) —
// the shape where feature-parallel split finding pays off.
func genWide(n, d int, seed int64) ([][]float64, []float64) {
	rng := rand.New(rand.NewSource(seed))
	X := make([][]float64, n)
	y := make([]float64, n)
	for i := range X {
		x := make([]float64, d)
		for j := range x {
			x[j] = rng.Float64()
		}
		lbl := 0.0
		if (x[0] > 0.5) != (x[1] > 0.5) {
			lbl = 1
		}
		X[i], y[i] = x, lbl
	}
	return X, y
}

// BenchmarkFitWide exercises the parallel path; compare -cpu 1 (serial) vs
// -cpu 10 to see the split-finding speedup: go test -bench FitWide -cpu 1,10.
func BenchmarkFitWide(b *testing.B) {
	X, y := genWide(5000, 40, 200)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := Fit(X, y, Params{Objective: Binary, Rounds: 60, MaxDepth: 6, LearningRate: 0.1}); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkFitBinary(b *testing.B) {
	X, y := genXOR(5000, 100)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := Fit(X, y, Params{Objective: Binary, Rounds: 100, MaxDepth: 5, LearningRate: 0.1}); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkFitMulticlass(b *testing.B) {
	X, y := gen3(5000, 101)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := Fit(X, y, Params{Objective: Multiclass, NumClass: 3, Rounds: 60, MaxDepth: 5}); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkPredict(b *testing.B) {
	X, y := genXOR(5000, 102)
	m, _ := Fit(X, y, Params{Objective: Binary, Rounds: 100, MaxDepth: 5})
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		m.PredictClass(X[i%len(X)])
	}
}

// genMixed mixes low-cardinality (binary flags) and high-cardinality (continuous)
// features — the shape where a uniform histogram stride wastes work and C7's
// per-feature offsets pay off.
func genMixed(n, seed int) ([][]float64, []float64) {
	rng := rand.New(rand.NewSource(int64(seed)))
	const nbin, ncont = 20, 20
	X := make([][]float64, n)
	y := make([]float64, n)
	for i := range X {
		x := make([]float64, nbin+ncont)
		for j := 0; j < nbin; j++ {
			if rng.Float64() < 0.5 {
				x[j] = 1
			}
		}
		for j := nbin; j < nbin+ncont; j++ {
			x[j] = rng.Float64()
		}
		lbl := 0.0
		if (x[0] == 1) != (x[nbin] > 0.5) {
			lbl = 1
		}
		X[i], y[i] = x, lbl
	}
	return X, y
}

func BenchmarkFitMixed(b *testing.B) {
	X, y := genMixed(5000, 300)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := Fit(X, y, Params{Objective: Binary, Rounds: 60, MaxDepth: 6, LearningRate: 0.1}); err != nil {
			b.Fatal(err)
		}
	}
}

// sweepBenchModel is a wide model of many trees in which few split on the
// swept feature (the last, a noise feature): the shape where re-scoring every
// tree at every threshold is mostly wasted.
func sweepBenchModel(b *testing.B) (*Model, []float64) {
	X, y := genWide(3000, 40, 400)
	m, err := Fit(X, y, Params{Objective: Binary, Rounds: 400, MaxDepth: 5, LearningRate: 0.1, MinChildWeight: 3, Gamma: 0.1})
	if err != nil {
		b.Fatal(err)
	}
	return m, X[0]
}

// BenchmarkSweepFewTrees sweeps the one feature, of 40, that the fewest trees
// split on. BenchmarkSweepManyTrees sweeps the one most trees split on.
func BenchmarkSweepFewTrees(b *testing.B)  { benchSweep(b, false) }
func BenchmarkSweepManyTrees(b *testing.B) { benchSweep(b, true) }

func benchSweep(b *testing.B, most bool) {
	m, x := sweepBenchModel(b)
	pick, pickN := 0, -1
	for f := 0; f < m.NumFeature; f++ {
		n := 0
		for _, round := range m.Rounds {
			for _, t := range round {
				for _, nd := range t.Nodes {
					if !nd.Leaf && nd.Feature == f {
						n++
						break
					}
				}
			}
		}
		if n == 0 {
			continue
		}
		if pickN < 0 || (most && n > pickN) || (!most && n < pickN) {
			pick, pickN = f, n
		}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := m.Sweep(x, pick, 0); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(pickN), "trees_on_f")
	b.ReportMetric(float64(len(m.thresholds(pick))), "thresholds")
}

func BenchmarkFlips(b *testing.B) {
	m, x := sweepBenchModel(b)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := m.Flips(x, 0); err != nil {
			b.Fatal(err)
		}
	}
}
