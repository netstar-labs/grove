package grove

import (
	"errors"
	"fmt"
	"math"
	"slices"
)

// This file is split conformal prediction: calibrate once on labelled rows
// the model was not trained on, then turn each prediction into a set of
// classes (or, for Regression, an interval) that contains the true answer
// with probability at least 1-Alpha, on rows exchangeable with the
// calibration rows.
//
// The nonconformity score is 1 - P(class) for a classifier (the "LAC" score,
// which gives the smallest sets on average) and |y - prediction| for
// Regression. The threshold is the ceil((n+1)(1-Alpha))-th smallest
// calibration score; a class enters the set when its score is at most the
// threshold. With Mode "class" (Mondrian conformal) each class gets its own
// threshold from the calibration rows of that class, so the guarantee holds
// for every class separately, not just on average: for a rare class such as
// phishing this is the one to use.

// Conformal modes.
const (
	ConformalMarginal = "marginal" // one threshold: coverage holds on average over classes
	ConformalByClass  = "class"    // one threshold per class: coverage holds for each class
)

// ErrNoConformal is returned when a model has not been calibrated.
var ErrNoConformal = errors.New("grove: model is not calibrated; run Calibrate on held-out labelled rows")

// Conformal is a calibration: stored in Model.Conformal, saved with the
// model and covered by its hash.
type Conformal struct {
	Alpha float64 `json:"alpha"` // miscoverage: sets miss the true class at most this often
	Mode  string  `json:"mode"`  // ConformalMarginal or ConformalByClass (Regression: marginal)
	// Thresholds holds one entry for ConformalMarginal and Regression, and one
	// per class (two for Binary) for ConformalByClass.
	Thresholds []ConformalThreshold `json:"thresholds"`
	Rows       int                  `json:"rows"`      // calibration rows
	DataHash   string               `json:"data_hash"` // DataHash of the calibration rows
}

// ConformalThreshold is one calibrated score threshold. All is set when there
// were too few calibration rows for the level (fewer than 1/Alpha - 1): the
// guarantee then requires always including the class (or an unbounded
// interval), and Q is meaningless.
type ConformalThreshold struct {
	N   int     `json:"n"` // calibration rows behind this threshold
	Q   float64 `json:"q"` // include a class when its score (1 - P) is at most Q; Regression: half-width
	All bool    `json:"all,omitempty"`
}

// classIndex reports whether y is a class index in [0,k): a whole number,
// compared as a float before any conversion, because converting a float
// outside int's range (or NaN) to int gives a platform-dependent result.
func classIndex(y float64, k int) bool {
	return y >= 0 && y < float64(k) && y == math.Trunc(y)
}

// numLabels is the number of classes a classifier distinguishes: 2 for Binary.
func (m *Model) numLabels() int {
	if m.NumClass == 1 && m.Objective == Binary {
		return 2
	}
	return m.NumClass
}

// classProbs returns P(class) for every class, Binary included.
func (m *Model) classProbs(x []float64) []float64 {
	p := m.Predict(x)
	if m.NumClass == 1 {
		return []float64{1 - p[0], p[0]}
	}
	return p
}

// conformalRank is ceil((n+1)(1-alpha)), the rank of the calibration score
// that is the threshold. The relative nudge keeps float error just above a
// whole number (90.00000000000001) from moving the rank up by one.
func conformalRank(n int, alpha float64) int {
	x := float64(n+1) * (1 - alpha)
	return int(math.Ceil(x * (1 - 1e-12)))
}

// ConformalMinRows is the fewest calibration rows (per class, in mode
// ConformalByClass) that give a finite threshold at alpha: about 1/alpha - 1.
// With fewer, the threshold is All: the class is always in the set (a
// Regression interval is unbounded), which keeps the guarantee and says
// nothing.
func ConformalMinRows(alpha float64) int {
	if !(alpha > 0 && alpha < 1) {
		return 0
	}
	n := max(1, int((1-alpha)/alpha)-1)
	for conformalRank(n, alpha) > n {
		n++
	}
	return n
}

// threshold returns the calibrated threshold over scores.
func threshold(scores []float64, alpha float64) ConformalThreshold {
	t := ConformalThreshold{N: len(scores)}
	k := conformalRank(len(scores), alpha)
	if k > len(scores) || k < 1 {
		t.All = true
		return t
	}
	s := slices.Clone(scores)
	slices.Sort(s)
	t.Q = s[k-1]
	return t
}

// Calibrate computes a conformal calibration for the model from labelled rows
// it was not trained on (y as Fit takes it: 0/1, a class index, or a value).
// It does not change the model; set m.Conformal to the result to use it.
// alpha is the miscoverage, in (0,1): 0.01 asks for sets that contain the
// true class 99% of the time. mode is ConformalMarginal or ConformalByClass
// (Regression ignores it). Rows that are training rows make the sets too
// small; check with Overlap first.
func (m *Model) Calibrate(X [][]float64, y []float64, alpha float64, mode string) (*Conformal, error) {
	if !(alpha > 0 && alpha < 1) {
		return nil, fmt.Errorf("grove: alpha %g not in (0,1)", alpha)
	}
	if len(X) == 0 || len(X) != len(y) {
		return nil, errors.New("grove: Calibrate needs equal, non-empty X and y")
	}
	for i, x := range X {
		if len(x) < m.NumFeature {
			return nil, fmt.Errorf("grove: row %d has %d features, model needs %d", i, len(x), m.NumFeature)
		}
	}
	c := &Conformal{Alpha: alpha, Mode: mode, Rows: len(X), DataHash: DataHash(X, y)}
	if m.Objective == Regression {
		c.Mode = ConformalMarginal
		scores := make([]float64, len(X))
		for i, x := range X {
			if math.IsNaN(y[i]) || math.IsInf(y[i], 0) {
				return nil, fmt.Errorf("grove: label at row %d is not finite", i)
			}
			if scores[i] = math.Abs(y[i] - m.PredictValue(x)); math.IsInf(scores[i], 0) {
				return nil, fmt.Errorf("grove: residual at row %d overflows; rescale the labels", i)
			}
		}
		c.Thresholds = []ConformalThreshold{threshold(scores, alpha)}
		return c, nil
	}
	k := m.numLabels()
	byClass := make([][]float64, k)
	var all []float64
	for i, x := range X {
		yi := y[i]
		if !classIndex(yi, k) {
			return nil, fmt.Errorf("grove: label %g at row %d is not a class index in [0,%d)", yi, i, k)
		}
		s := 1 - m.classProbs(x)[int(yi)]
		byClass[int(yi)] = append(byClass[int(yi)], s)
		all = append(all, s)
	}
	switch mode {
	case ConformalMarginal:
		c.Thresholds = []ConformalThreshold{threshold(all, alpha)}
	case ConformalByClass:
		for _, s := range byClass {
			c.Thresholds = append(c.Thresholds, threshold(s, alpha))
		}
	default:
		return nil, fmt.Errorf("grove: unknown conformal mode %q (want %q or %q)", mode, ConformalMarginal, ConformalByClass)
	}
	return c, nil
}

// PredictSet returns the conformal prediction set for x: every class whose
// score is within its calibrated threshold, ascending. An empty set means no
// class is plausible at the calibrated level (the input is unlike the
// calibration rows, or Alpha is large); more than one means the model cannot
// tell them apart at that level. Regression models use PredictInterval.
func (m *Model) PredictSet(x []float64) ([]int, error) {
	c := m.Conformal
	if c == nil {
		return nil, ErrNoConformal
	}
	if m.Objective == Regression {
		return nil, errors.New("grove: regression has intervals, not sets; use PredictInterval")
	}
	if len(x) < m.NumFeature {
		return nil, fmt.Errorf("grove: vector has %d features, model needs %d", len(x), m.NumFeature)
	}
	p := m.classProbs(x)
	var set []int
	for k := range p {
		t := c.Thresholds[0]
		if c.Mode == ConformalByClass {
			t = c.Thresholds[k]
		}
		if t.All || 1-p[k] <= t.Q {
			set = append(set, k)
		}
	}
	return set, nil
}

// PredictInterval returns the conformal interval [lo, hi] for a Regression
// model: the prediction plus or minus the calibrated half-width. It is
// unbounded (±Inf) when calibration had too few rows for the level.
func (m *Model) PredictInterval(x []float64) (lo, hi float64, err error) {
	c := m.Conformal
	if c == nil {
		return 0, 0, ErrNoConformal
	}
	if m.Objective != Regression {
		return 0, 0, errors.New("grove: intervals are for regression; use PredictSet")
	}
	if len(x) < m.NumFeature {
		return 0, 0, fmt.Errorf("grove: vector has %d features, model needs %d", len(x), m.NumFeature)
	}
	v, t := m.PredictValue(x), c.Thresholds[0]
	if t.All {
		return math.Inf(-1), math.Inf(1), nil
	}
	return v - t.Q, v + t.Q, nil
}

// CoverageReport is how a calibration performs on labelled rows: whether the
// sets contain the true class as often as promised, and how big they are.
// Run it on rows used for neither training nor calibration.
type CoverageReport struct {
	Rows     int
	Covered  int // rows whose set (or interval) holds the true answer
	PerClass []ClassCoverage
	// Classifiers: how many sets had 0, 1 and 2+ classes. Singletons are the
	// rows a pipeline can act on alone; the rest go to review.
	Empty, Single, Multi int
	SingleCorrect        int     // singletons that are the true class
	MeanSize             float64 // mean set size; Regression: mean interval width
}

// ClassCoverage is, for one class, coverage among the rows truly of it, and
// how the rows whose set is that class alone turned out. Coverage does not
// promise those are right: at Alpha 0.1, a tenth of a common class's rows
// fall out of their own set, and when the rest of the set is a rare class
// they become singletons of the rare class.
type ClassCoverage struct {
	Class   int
	Rows    int // rows truly of Class
	Covered int // of them, rows whose set holds Class
	Alone   int // rows whose set is exactly {Class}, whatever their true class
	Right   int // of them, rows truly of Class
}

// Coverage evaluates the model's calibration on labelled rows.
func (m *Model) Coverage(X [][]float64, y []float64) (CoverageReport, error) {
	if m.Conformal == nil {
		return CoverageReport{}, ErrNoConformal
	}
	if len(X) == 0 || len(X) != len(y) {
		return CoverageReport{}, errors.New("grove: Coverage needs equal, non-empty X and y")
	}
	r := CoverageReport{Rows: len(X)}
	if m.Objective == Regression {
		var width float64
		for i, x := range X {
			lo, hi, err := m.PredictInterval(x)
			if err != nil {
				return CoverageReport{}, err
			}
			if y[i] >= lo && y[i] <= hi {
				r.Covered++
			}
			width += hi - lo
		}
		r.MeanSize = width / float64(len(X))
		return r, nil
	}
	k := m.numLabels()
	r.PerClass = make([]ClassCoverage, k)
	for c := range r.PerClass {
		r.PerClass[c].Class = c
	}
	var size int
	for i, x := range X {
		yi := y[i]
		if !classIndex(yi, k) {
			return CoverageReport{}, fmt.Errorf("grove: label %g at row %d is not a class index in [0,%d)", yi, i, k)
		}
		set, err := m.PredictSet(x)
		if err != nil {
			return CoverageReport{}, err
		}
		c := int(yi)
		r.PerClass[c].Rows++
		if slices.Contains(set, c) {
			r.Covered++
			r.PerClass[c].Covered++
		}
		switch len(set) {
		case 0:
			r.Empty++
		case 1:
			r.Single++
			r.PerClass[set[0]].Alone++
			if set[0] == c {
				r.SingleCorrect++
				r.PerClass[c].Right++
			}
		default:
			r.Multi++
		}
		size += len(set)
	}
	r.MeanSize = float64(size) / float64(len(X))
	return r, nil
}

// validateConformal checks a loaded calibration's shape against the model.
func (m *Model) validateConformal() error {
	c := m.Conformal
	if c == nil {
		return nil
	}
	if !(c.Alpha > 0 && c.Alpha < 1) {
		return fmt.Errorf("grove: conformal alpha %g not in (0,1)", c.Alpha)
	}
	want := 1
	switch {
	case m.Objective == Regression:
	case c.Mode == ConformalByClass:
		want = m.numLabels()
	case c.Mode != ConformalMarginal:
		return fmt.Errorf("grove: unknown conformal mode %q", c.Mode)
	}
	if len(c.Thresholds) != want {
		return fmt.Errorf("grove: conformal has %d thresholds, want %d", len(c.Thresholds), want)
	}
	if c.Rows < 0 {
		return fmt.Errorf("grove: conformal rows %d < 0", c.Rows)
	}
	// a classifier's score 1 - P is in [0,1]; a residual is at least 0
	hi := 1.0
	if m.Objective == Regression {
		hi = math.MaxFloat64
	}
	for _, t := range c.Thresholds {
		if t.N < 0 || !(t.Q >= 0 && t.Q <= hi) {
			return fmt.Errorf("grove: conformal threshold n %d, q %g out of range", t.N, t.Q)
		}
	}
	return nil
}
