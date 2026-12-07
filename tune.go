package grove

import (
	"errors"
	"fmt"
	"math"
	"sort"
)

// This file chooses and checks a Binary decision threshold against labelled
// data: TuneCut finds the exact best cut for a metric, Confusion scores a
// given cut, and Calibration compares predicted probabilities with outcomes.
// Tune on rows the model was not trained on (see Model.Overlap), or the cut
// will look better than it is.

// Metric names what TuneCut maximizes.
type Metric struct {
	// Kind is one of "f1", "youden" (recall minus false-positive rate),
	// "accuracy", "cost" (minimize FPCost*FP + FNCost*FN) or "precision"
	// (maximize recall subject to precision >= MinPrecision).
	Kind         string
	FPCost       float64 // "cost" only
	FNCost       float64 // "cost" only
	MinPrecision float64 // "precision" only
}

// Confusion is the count of each outcome at one cut.
type Confusion struct{ TP, FP, TN, FN int }

func (c Confusion) Precision() float64 { return ratio(c.TP, c.TP+c.FP) }
func (c Confusion) Recall() float64    { return ratio(c.TP, c.TP+c.FN) }
func (c Confusion) FPR() float64       { return ratio(c.FP, c.FP+c.TN) }
func (c Confusion) Accuracy() float64  { return ratio(c.TP+c.TN, c.TP+c.FP+c.TN+c.FN) }
func (c Confusion) F1() float64 {
	if c.TP == 0 {
		return 0
	}
	return 2 * float64(c.TP) / float64(2*c.TP+c.FP+c.FN)
}

func ratio(a, b int) float64 {
	if b == 0 {
		return 0
	}
	return float64(a) / float64(b)
}

// value is the metric to maximize at c, and whether c is admissible.
func (mt Metric) value(c Confusion) (float64, bool) {
	switch mt.Kind {
	case "f1":
		return c.F1(), true
	case "youden":
		return c.Recall() - c.FPR(), true
	case "accuracy":
		return c.Accuracy(), true
	case "cost":
		return -(mt.FPCost*float64(c.FP) + mt.FNCost*float64(c.FN)), true
	case "precision":
		// Predicting nothing positive has no precision to speak of, so it
		// cannot satisfy the floor.
		return c.Recall(), c.TP+c.FP > 0 && c.Precision() >= mt.MinPrecision
	}
	return 0, false
}

func (mt Metric) check() error {
	switch mt.Kind {
	case "f1", "youden", "accuracy":
	case "cost":
		finite := !math.IsNaN(mt.FPCost+mt.FNCost) && !math.IsInf(mt.FPCost+mt.FNCost, 0)
		if !finite || mt.FPCost < 0 || mt.FNCost < 0 || mt.FPCost+mt.FNCost == 0 {
			return errors.New("grove: cost metric needs finite, non-negative FPCost and FNCost, not both zero")
		}
	case "precision":
		if !(mt.MinPrecision > 0 && mt.MinPrecision <= 1) {
			return errors.New("grove: precision metric needs MinPrecision in (0,1]")
		}
	default:
		return fmt.Errorf("grove: unknown metric %q", mt.Kind)
	}
	return nil
}

// CutResult is the best cut TuneCut found. Every raw-score threshold m with
// MarginLo < m <= MarginHi gives the same Confusion; Margin is a point inside
// that interval and Cut is its probability, sigmoid(Margin). Pass Margin, not
// Cut, to Sweep and Flips: Cut is rounded, and on a narrow interval or a
// saturated score Margin(Cut) can fall outside it (or Cut can be exactly 1).
type CutResult struct {
	Cut                float64
	Margin             float64
	MarginLo, MarginHi float64 // may be -Inf / +Inf
	Confusion          Confusion
	Value              float64 // the metric at the cut ("cost" reports the cost, positive)
	Ties               int     // how many other cut intervals reach the same value
}

// TuneCut returns the cut that maximizes metric over the labelled scores:
// raw holds each row's raw score (log-odds of class 1), y its label (0 or 1),
// and a row is predicted positive when raw >= the cut's margin. The search is
// exact: it tries every interval between adjacent distinct scores, which are
// the only places the counts change. Among equally good intervals it returns
// the one with the highest margin, which predicts the fewest positives. It
// returns an error when every label is 0 or every label is 1, for any metric:
// the counts then give no cut worth choosing.
func TuneCut(raw []float64, y []int, metric Metric) (CutResult, error) {
	if len(raw) != len(y) || len(raw) == 0 {
		return CutResult{}, errors.New("grove: TuneCut needs equal, non-empty raw and y")
	}
	if err := metric.check(); err != nil {
		return CutResult{}, err
	}
	idx := make([]int, len(raw))
	pos := 0
	for i := range idx {
		idx[i] = i
		if math.IsNaN(raw[i]) {
			return CutResult{}, errors.New("grove: TuneCut got a NaN score")
		}
		switch y[i] {
		case 1:
			pos++
		case 0:
		default:
			return CutResult{}, fmt.Errorf("grove: label %d at row %d is not 0 or 1", y[i], i)
		}
	}
	if pos == 0 || pos == len(raw) {
		return CutResult{}, errors.New("grove: labels are all one class: there is no cut to tune")
	}
	sort.SliceStable(idx, func(a, b int) bool { return raw[idx[a]] > raw[idx[b]] })

	// Walk the cut down from above every score: at each step the next group
	// of equal scores becomes positive.
	c := Confusion{TN: len(raw) - pos, FN: pos}
	best := CutResult{Value: math.Inf(-1)}
	found := false
	consider := func(lo, hi float64) {
		v, ok := metric.value(c)
		if !ok {
			return
		}
		switch {
		case !found || v > best.Value:
			best = CutResult{MarginLo: lo, MarginHi: hi, Confusion: c, Value: v}
			found = true
		case v == best.Value:
			best.Ties++
		}
	}
	hi := math.Inf(1)
	for i := 0; i < len(idx); {
		top := raw[idx[i]]
		consider(top, hi) // cut above this group: (top, hi]
		for ; i < len(idx) && raw[idx[i]] == top; i++ {
			if y[idx[i]] == 1 {
				c.TP++
				c.FN--
			} else {
				c.FP++
				c.TN--
			}
		}
		hi = top
	}
	consider(math.Inf(-1), hi) // everything positive
	if !found {
		return CutResult{}, errors.New("grove: no cut satisfies the metric")
	}
	if math.IsInf(best.Value, 0) {
		return CutResult{}, errors.New("grove: the total cost overflows; use smaller FPCost and FNCost")
	}
	switch {
	case math.IsInf(best.MarginHi, 1):
		// Strictly above the top score. Adding 1 does that until |lo| reaches
		// 2^53, where it can round back onto lo (or land on a tie that does).
		best.Margin = best.MarginLo + 1
		if !(best.Margin > best.MarginLo) {
			best.Margin = math.Nextafter(best.MarginLo, math.Inf(1))
		}
	case math.IsInf(best.MarginLo, -1):
		best.Margin = best.MarginHi
	default:
		best.Margin = best.MarginLo + (best.MarginHi-best.MarginLo)/2
		if math.IsInf(best.Margin, 1) { // hi-lo overflows past MaxFloat64; halve first
			best.Margin = best.MarginLo/2 + best.MarginHi/2
		}
		if best.Margin <= best.MarginLo { // adjacent floats: the midpoint rounds down onto Lo
			best.Margin = best.MarginHi
		}
	}
	best.Cut = sigmoid(best.Margin)
	if metric.Kind == "cost" {
		best.Value = -best.Value
	}
	return best, nil
}

// ConfusionAt counts outcomes when rows with raw >= margin are predicted
// positive.
func ConfusionAt(raw []float64, y []int, margin float64) Confusion {
	var c Confusion
	for i, r := range raw {
		switch {
		case r >= margin && y[i] == 1:
			c.TP++
		case r >= margin:
			c.FP++
		case y[i] == 1:
			c.FN++
		default:
			c.TN++
		}
	}
	return c
}

// CalBin is one probability band of a calibration table.
type CalBin struct {
	Lo, Hi   float64 // probability band [Lo, Hi); the last band includes 1
	N        int
	MeanPred float64 // mean predicted probability in the band
	Observed float64 // share of rows in the band whose label is 1
}

// Calibration splits rows into bins equal-width probability bands and
// compares the mean predicted probability with the observed rate in each.
// It also returns the Brier score (mean squared error of the probability;
// lower is better, 0.25 is a coin flip at 0.5). A well-calibrated model has
// MeanPred close to Observed in every populated band.
func Calibration(prob []float64, y []int, bins int) ([]CalBin, float64, error) {
	if len(prob) != len(y) || len(prob) == 0 {
		return nil, 0, errors.New("grove: Calibration needs equal, non-empty prob and y")
	}
	if bins < 1 {
		return nil, 0, errors.New("grove: Calibration needs at least one bin")
	}
	out := make([]CalBin, bins)
	for b := range out {
		out[b].Lo, out[b].Hi = float64(b)/float64(bins), float64(b+1)/float64(bins)
	}
	var brier float64
	for i, p := range prob {
		if !(p >= 0 && p <= 1) {
			return nil, 0, fmt.Errorf("grove: probability %g at row %d not in [0,1]", p, i)
		}
		b := band(p, bins)
		out[b].N++
		out[b].MeanPred += p
		out[b].Observed += float64(y[i])
		d := p - float64(y[i])
		brier += d * d
	}
	for b := range out {
		if out[b].N > 0 {
			out[b].MeanPred /= float64(out[b].N)
			out[b].Observed /= float64(out[b].N)
		}
	}
	return out, brier / float64(len(prob)), nil
}

// band returns the index of the band [b/bins, (b+1)/bins) holding p, judged
// by the same division that prints the band's bounds, so that p*bins
// rounding down (0.29*100 is 28.999...) cannot put p one band low.
func band(p float64, bins int) int {
	b := min(int(p*float64(bins)), bins-1)
	for b+1 < bins && float64(b+1)/float64(bins) <= p {
		b++
	}
	for b > 0 && float64(b)/float64(bins) > p {
		b--
	}
	return b
}

// RawScore returns class's raw score for x: for Binary the log-odds of class
// 1 (class 0), for Multiclass that class's softmax input, for Regression the
// value. TuneCut takes Binary raw scores.
func (m *Model) RawScore(x []float64, class int) float64 {
	if len(x) < m.NumFeature || class < 0 || class >= m.NumClass {
		return math.NaN()
	}
	if m.NumClass == 1 {
		return m.rawBinary(x)
	}
	return m.rawScores(x)[class]
}
