package grove

import (
	"math"
	"testing"
)

// The golden values below were produced by running RowHash and DataHash. The
// two functions are the same code in 0.2.0 through 0.6.0, so these are the
// values those releases wrote. They are the stored format: every model file's
// provenance.sketch and data_hash, and every conformal block's data_hash, was
// computed this way.
//
// If a test here fails, a change to RowHash, DataHash or the float handling
// beneath them has made Overlap and the data-hash comparison wrong for every
// model already saved, with no error. Do NOT re-record these values to make the
// test pass. Undo the change, or version the hash (a new field, the old one
// kept).
func TestRowHashGolden(t *testing.T) {
	nz := math.Copysign(0, -1)
	hiBit := math.Float64frombits(0x8000000000000001) // sign bit set, smallest subnormal
	nanOther := math.Float64frombits(0x7ff8000000000002)
	nanNeg := math.Float64frombits(0xfff8000000000001)
	snan := math.Float64frombits(0x7ff0000000000001)
	for _, c := range []struct {
		name string
		x    []float64
		y    float64
		want uint64
	}{
		{"empty row, y 0", nil, 0, 0x7a0b81a1f57055af},
		{"empty row, y 1", []float64{}, 1, 0x6dc3b5d66e393c6c},
		{"zero", []float64{0}, 0, 0xd59d71f7ff084737},
		{"-0 feature is 0", []float64{nz}, 0, 0xd59d71f7ff084737},
		{"-0 label is 0", []float64{0}, nz, 0xd59d71f7ff084737},
		{"NaN", []float64{math.NaN()}, 0, 0x05d3f68c116282ab},
		{"NaN payload 2 is NaN", []float64{nanOther}, 0, 0x05d3f68c116282ab},
		{"negative NaN is NaN", []float64{nanNeg}, 0, 0x05d3f68c116282ab},
		{"signalling NaN is NaN", []float64{snan}, 0, 0x05d3f68c116282ab},
		{"NaN label", []float64{1}, math.NaN(), 0x0d0c9fd65f9c4871},
		{"high bit set", []float64{hiBit}, 0, 0x249e2933a796863c},
		{"-1, label 1", []float64{-1}, 1, 0x302c1dac3e1c3f72},
		{"+Inf", []float64{math.Inf(1)}, 0, 0xf92d493156bc85b4},
		{"-Inf", []float64{math.Inf(-1)}, 0, 0xbc5398c5b2dc3ec2},
		{"mixed", []float64{1, 2.5, -3, 0.1}, 2, 0x44054707faaf4640},
		{"extremes", []float64{math.MaxFloat64, math.SmallestNonzeroFloat64}, 1, 0xd9a93088fbba64f2},
	} {
		if got := RowHash(c.x, c.y); got != c.want {
			t.Errorf("RowHash(%s) = %016x, want %016x: RowHash changed, so every saved sketch and data_hash disagrees with new hashes (Overlap goes wrong silently); do not re-record this golden", c.name, got, c.want)
		}
	}
}

func TestDataHashGolden(t *testing.T) {
	hiBit := math.Float64frombits(0x8000000000000001)
	X := [][]float64{{1, 2}, {math.NaN(), math.Copysign(0, -1)}, {}, {math.Inf(1), hiBit}, {1, 2}}
	y := []float64{0, 1, 0, 1, 0}
	const want = "b7ce60960492fe21c8d5058f8bcee17b0499c1133cf54cdce58219e50759f761"
	if got := DataHash(X, y); got != want {
		t.Errorf("DataHash = %s, want %s: DataHash changed, so every saved data_hash (provenance and conformal) disagrees with new hashes; do not re-record this golden", got, want)
	}
	// The same rows in reverse order are the same set, and the same hash.
	rx := [][]float64{X[4], X[3], X[2], X[1], X[0]}
	ry := []float64{y[4], y[3], y[2], y[1], y[0]}
	if got := DataHash(rx, ry); got != want {
		t.Errorf("DataHash depends on row order: %s, want %s; do not re-record this golden", got, want)
	}
	const wantEmpty = "af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc"
	if got := DataHash(nil, nil); got != wantEmpty {
		t.Errorf("DataHash(nil, nil) = %s, want %s: DataHash changed; do not re-record this golden", got, wantEmpty)
	}
}
