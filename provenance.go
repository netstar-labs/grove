package grove

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
)

// sketchSize is how many row hashes Provenance.Sketch keeps: enough for an
// overlap estimate to within a few percent, small enough (about 5 KB of JSON)
// not to matter next to the trees.
const sketchSize = 256

// ErrNoProvenance is returned by checks that need training metadata from a
// model saved before grove recorded it.
var ErrNoProvenance = errors.New("grove: model has no provenance (saved by an older version); retrain to get it")

// RowHash is the 64-bit fingerprint of one labelled row: the SHA-256 of the
// IEEE-754 bits of every feature and then the label, truncated. -0 hashes as 0
// and every NaN as one canonical NaN, so equal rows hash equally. For a
// classifier, y is the class index as a float64, the same value Fit received.
func RowHash(x []float64, y float64) uint64 {
	buf := make([]byte, 8*(len(x)+1))
	put := func(i int, v float64) {
		switch {
		case v == 0:
			v = 0
		case math.IsNaN(v):
			v = math.NaN()
		}
		binary.LittleEndian.PutUint64(buf[8*i:], math.Float64bits(v))
	}
	for i, v := range x {
		put(i, v)
	}
	put(len(x), y)
	h := sha256.Sum256(buf)
	return binary.LittleEndian.Uint64(h[:8])
}

// DataHash is an order-independent fingerprint of a labelled dataset: the
// SHA-256 of the row count and the sorted row hashes. Two datasets with the
// same rows in any order have the same DataHash.
func DataHash(X [][]float64, y []float64) string {
	hs := rowHashes(X, y)
	slices.Sort(hs)
	return dataHashOf(hs)
}

func rowHashes(X [][]float64, y []float64) []uint64 {
	hs := make([]uint64, len(X))
	for i := range X {
		hs[i] = RowHash(X[i], y[i])
	}
	return hs
}

// dataHashOf hashes already-sorted row hashes.
func dataHashOf(sorted []uint64) string {
	buf := make([]byte, 8*(len(sorted)+1))
	binary.LittleEndian.PutUint64(buf, uint64(len(sorted)))
	for i, h := range sorted {
		binary.LittleEndian.PutUint64(buf[8*(i+1):], h)
	}
	s := sha256.Sum256(buf)
	return hex.EncodeToString(s[:])
}

// newProvenance builds the provenance block for a fit over X, y.
func newProvenance(X [][]float64, y []float64, trainRows int, p Params) *Provenance {
	hs := rowHashes(X, y)
	slices.Sort(hs)
	pv := &Provenance{Rows: len(X), TrainRows: trainRows, DataHash: dataHashOf(hs), Params: p}
	uniq := slices.Compact(hs)
	for _, h := range uniq[:min(len(uniq), sketchSize)] {
		pv.Sketch = append(pv.Sketch, strconv.FormatUint(h, 16))
	}
	return pv
}

// newRanges records what training saw per feature over the rows in idx.
func newRanges(X [][]float64, idx []int, d int) []Range {
	rs := make([]Range, d)
	for f := range rs {
		r := &rs[f]
		for _, i := range idx {
			v := X[i][f]
			if math.IsNaN(v) {
				r.Missing++
				continue
			}
			if r.Seen == 0 || v < r.Lo {
				r.Lo = v
			}
			if r.Seen == 0 || v > r.Hi {
				r.Hi = v
			}
			r.Seen++
		}
	}
	return rs
}

// rangeJSON is Range on the wire. JSON has no infinities, so a training value
// of ±Inf is written as the string "+Inf" or "-Inf".
type rangeJSON struct {
	Lo      json.RawMessage `json:"lo"`
	Hi      json.RawMessage `json:"hi"`
	Seen    int             `json:"seen"`
	Missing int             `json:"missing"`
}

func encodeBound(v float64) json.RawMessage {
	switch {
	case math.IsInf(v, 1):
		return json.RawMessage(`"+Inf"`)
	case math.IsInf(v, -1):
		return json.RawMessage(`"-Inf"`)
	}
	return json.RawMessage(strconv.FormatFloat(v, 'g', -1, 64))
}

func decodeBound(b json.RawMessage) (float64, error) {
	switch string(b) {
	case `"+Inf"`:
		return math.Inf(1), nil
	case `"-Inf"`:
		return math.Inf(-1), nil
	}
	var v float64
	err := json.Unmarshal(b, &v)
	return v, err
}

// MarshalJSON writes a Range, with infinite bounds as strings.
func (r Range) MarshalJSON() ([]byte, error) {
	if r.Lo != r.Lo || r.Hi != r.Hi {
		return nil, errors.New("grove: range bound is NaN")
	}
	return json.Marshal(rangeJSON{Lo: encodeBound(r.Lo), Hi: encodeBound(r.Hi), Seen: r.Seen, Missing: r.Missing})
}

// UnmarshalJSON reads what MarshalJSON writes.
func (r *Range) UnmarshalJSON(b []byte) error {
	var w rangeJSON
	if err := json.Unmarshal(b, &w); err != nil {
		return err
	}
	lo, err := decodeBound(w.Lo)
	if err != nil {
		return fmt.Errorf("grove: range lo: %w", err)
	}
	hi, err := decodeBound(w.Hi)
	if err != nil {
		return fmt.Errorf("grove: range hi: %w", err)
	}
	*r = Range{Lo: lo, Hi: hi, Seen: w.Seen, Missing: w.Missing}
	return nil
}

// OverlapReport says how much of a labelled dataset the model was trained on.
type OverlapReport struct {
	SameData bool // the dataset's DataHash equals the training DataHash: it is the training data
	Rows     int  // rows checked
	Sampled  int  // rows whose hash fell in the sketch's range, so membership is known exactly
	Found    int  // of those, how many are training rows
	// Exact is true when the training data had no more distinct rows than the
	// sketch holds, so every row was checked (Sampled == Rows).
	Exact bool
}

// Fraction is the estimated share of rows that appear in the training data:
// Found/Sampled, or 0 when nothing was sampled.
func (o OverlapReport) Fraction() float64 {
	if o.Sampled == 0 {
		return 0
	}
	return float64(o.Found) / float64(o.Sampled)
}

// Overlap estimates how many rows of (X, y) were in the training data, so an
// evaluation can say whether its numbers are in-sample. A row counts as a
// training row when its features and label both match one. The estimate is
// exact for every sampled row; rows are sampled by hash, so the sample is
// unbiased. Rows a fit held out for early stopping count as training rows.
func (m *Model) Overlap(X [][]float64, y []float64) (OverlapReport, error) {
	pv := m.Provenance
	if pv == nil {
		return OverlapReport{}, ErrNoProvenance
	}
	if len(X) != len(y) {
		return OverlapReport{}, errors.New("grove: len(X) != len(y)")
	}
	in := make(map[uint64]bool, len(pv.Sketch))
	var tau uint64
	for _, s := range pv.Sketch {
		h, err := strconv.ParseUint(s, 16, 64)
		if err != nil {
			return OverlapReport{}, errors.New("grove: bad provenance sketch entry " + strconv.Quote(s))
		}
		in[h] = true
		tau = max(tau, h)
	}
	exact := len(pv.Sketch) < sketchSize // every distinct training row is listed
	if exact {
		tau = math.MaxUint64
	}
	hs := rowHashes(X, y)
	o := OverlapReport{Rows: len(X), Exact: exact}
	for _, h := range hs {
		if h <= tau {
			o.Sampled++
			if in[h] {
				o.Found++
			}
		}
	}
	slices.Sort(hs)
	o.SameData = dataHashOf(hs) == pv.DataHash
	return o, nil
}
