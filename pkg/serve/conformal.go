package serve

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/netstar-labs/grove"
)

// This file carries conformal prediction over the wire: calibrate (store a
// calibration in the current model, which turns predictions into sets that
// hold the true class at a promised rate, or intervals for Regression) and
// coverage (check that promise on labelled rows). /predict with set and /why
// return the sets. docs/why.md explains the guarantee and its limits.

// errModelChanged is returned when the current model was replaced while a
// calibration was computed for it: retry against the new model.
var errModelChanged = errors.New("serve: the current model changed during calibration; retry")

// calibrateHook, when set by a test, runs between computing a calibration and
// installing it.
var calibrateHook func()

// CalibrateRequest calibrates the current model on labelled rows it was not
// trained on, as for /train (labels never null). Alpha is the miscoverage, in
// (0,1), default 0.1: sets miss the true class at most that often. Mode is
// "class" (the default: the promise holds for every class, which a rare class
// needs) or "marginal" (only on average over all rows); Regression ignores it.
// Save, if set, also persists the calibrated model under that name.
type CalibrateRequest struct {
	Features Matrix   `json:"features"`
	Labels   Labels   `json:"labels"`
	Alpha    *float64 `json:"alpha,omitempty"`
	Mode     string   `json:"mode,omitempty"`
	Save     string   `json:"save,omitempty"`
}

// CalibrateResponse is the calibration now stored in the current model. The
// model's hash changes (the calibration is covered by it); its scores do not,
// so a cut tuned before still holds. MinRows is the fewest rows a threshold
// (per class, in class mode) needs to be finite at this alpha; a threshold
// with fewer has all set: the class is always in the set.
type CalibrateResponse struct {
	Calibration  *grove.Conformal `json:"calibration"`
	MinRows      int              `json:"min_rows"`
	Hash         string           `json:"hash"`
	PreviousHash string           `json:"previous_hash"`
	Overlap      *OverlapOut      `json:"overlap,omitempty"`
	OverlapNote  string           `json:"overlap_note,omitempty"`
	Saved        string           `json:"saved,omitempty"`
}

// Calibrate computes a conformal calibration for the current model and makes
// the calibrated copy current.
func (s *Server) Calibrate(req CalibrateRequest) (CalibrateResponse, error) {
	s.mu.RLock()
	m, prev := s.model, s.hash
	s.mu.RUnlock()
	if m == nil {
		return CalibrateResponse{}, errNoModel
	}
	if err := checkLabelled(m, req.Features, req.Labels); err != nil {
		return CalibrateResponse{}, err
	}
	if err := s.checkName(req.Save); err != nil { // before the swap: a refused request changes nothing
		return CalibrateResponse{}, err
	}
	alpha := orDefault(req.Alpha, 0.1)
	mode := req.Mode
	if mode == "" {
		mode = grove.ConformalByClass
	}
	c, err := m.Calibrate(req.Features, req.Labels, alpha, mode)
	if err != nil {
		return CalibrateResponse{}, badInput("%v", err)
	}
	if err := nonFiniteScores(m, prev, req.Features, c); err != nil {
		return CalibrateResponse{}, err
	}
	cp := *m // trees are shared and never written; only the calibration differs
	cp.Conformal, cp.Hash = c, ""
	hash, err := cp.Sum()
	if err != nil {
		return CalibrateResponse{}, err
	}
	if calibrateHook != nil {
		calibrateHook()
	}
	s.mu.Lock()
	if s.model != m {
		s.mu.Unlock()
		return CalibrateResponse{}, errModelChanged
	}
	s.model, s.hash = &cp, hash
	s.mu.Unlock()
	s.logf("calibrate: current model %s (was %s)", hash, was(prev))

	resp := CalibrateResponse{Calibration: c, MinRows: grove.ConformalMinRows(alpha), Hash: hash, PreviousHash: prev}
	resp.Overlap, resp.OverlapNote = overlapOut(m, req.Features, req.Labels)
	if req.Save != "" {
		if err := s.persist(req.Save, &cp, hash); err != nil {
			return resp, &notSaved{fmt.Errorf("serve: the calibrated model is current but was not saved: %w", err), hash}
		}
		resp.Saved = req.Save
	}
	return resp, nil
}

// nonFiniteScores is the nonFinite error for the first row the model scores as
// NaN or ±Inf, when that left a threshold of c that is not finite (which cannot
// be encoded). A model whose leaves overflow is the model's fault, as in
// /predict. It is nil when every threshold is finite.
func nonFiniteScores(m *grove.Model, hash string, X [][]float64, c *grove.Conformal) error {
	if !slices.ContainsFunc(c.Thresholds, func(t grove.ConformalThreshold) bool {
		return math.IsNaN(t.Q) || math.IsInf(t.Q, 0)
	}) {
		return nil
	}
	for i, x := range X {
		scores := []float64{m.PredictValue(x)}
		if m.Objective != grove.Regression {
			scores = m.Predict(x)
		}
		if err := checkFinite(hash, i, scores...); err != nil {
			return err
		}
	}
	return nil
}

// CoverageRequest checks the current model's calibration on labelled rows
// used for neither training nor calibration.
type CoverageRequest struct {
	Features Matrix `json:"features"`
	Labels   Labels `json:"labels"`
}

// CoverageResponse says how often the sets (or intervals) held the true
// answer, overall and per true class, against the promised 1 - alpha; how
// big the sets were; and, per class, how the rows whose set was that class
// alone turned out (alone, of them right). The promise is about coverage: a
// one-class set is not promised to be right. calibration_rows is true when
// these are exactly the calibration rows, which tests nothing.
type CoverageResponse struct {
	Alpha           float64       `json:"alpha"`
	Mode            string        `json:"mode"`
	Rows            int           `json:"rows"`
	Covered         int           `json:"covered"`
	Coverage        float64       `json:"coverage"`
	PerClass        []ClassCovOut `json:"per_class,omitempty"`
	Empty           int           `json:"empty"`
	Single          int           `json:"single"`
	Multi           int           `json:"multi"`
	SingleCorrect   int           `json:"single_correct"`
	MeanSize        Num           `json:"mean_size"` // mean set size; Regression: mean interval width ("+Inf" when unbounded)
	CalibrationRows bool          `json:"calibration_rows"`
	Overlap         *OverlapOut   `json:"overlap,omitempty"`
	OverlapNote     string        `json:"overlap_note,omitempty"`
	Hash            string        `json:"hash"` // the content hash of the model that computed this reply (D10)
}

// ClassCovOut is one class's coverage and singletons.
type ClassCovOut struct {
	Class    int     `json:"class"`
	Label    string  `json:"label,omitempty"`
	Rows     int     `json:"rows"`
	Covered  int     `json:"covered"`
	Coverage float64 `json:"coverage"`
	Alone    int     `json:"alone"`
	Right    int     `json:"right"`
}

// Coverage evaluates the current model's calibration on labelled rows.
func (s *Server) Coverage(req CoverageRequest) (CoverageResponse, error) {
	m, hash := s.snapshot()
	if m == nil {
		return CoverageResponse{}, errNoModel
	}
	if m.Conformal == nil {
		return CoverageResponse{}, grove.ErrNoConformal
	}
	if err := checkLabelled(m, req.Features, req.Labels); err != nil {
		return CoverageResponse{}, err
	}
	r, err := m.Coverage(req.Features, req.Labels)
	if err != nil {
		return CoverageResponse{}, badInput("%v", err)
	}
	c := m.Conformal
	resp := CoverageResponse{Hash: hash, Alpha: c.Alpha, Mode: c.Mode, Rows: r.Rows, Covered: r.Covered, Coverage: frac(r.Covered, r.Rows),
		Empty: r.Empty, Single: r.Single, Multi: r.Multi, SingleCorrect: r.SingleCorrect, MeanSize: Num(r.MeanSize),
		CalibrationRows: grove.DataHash(req.Features, req.Labels) == c.DataHash}
	for _, pc := range r.PerClass {
		resp.PerClass = append(resp.PerClass, ClassCovOut{Class: pc.Class, Label: label(m, pc.Class), Rows: pc.Rows, Covered: pc.Covered,
			Coverage: frac(pc.Covered, pc.Rows), Alone: pc.Alone, Right: pc.Right})
	}
	resp.Overlap, resp.OverlapNote = overlapOut(m, req.Features, req.Labels)
	return resp, nil
}

// checkLabelled is /predict's size limits and checkRows, plus a label for every row.
func checkLabelled(m *grove.Model, X [][]float64, y []float64) error {
	if err := checkPredictSize(m, len(X)); err != nil { // each row is scored, as by /predict
		return err
	}
	if err := checkRows(m, X); err != nil {
		return err
	}
	if len(y) != len(X) {
		return badInput("%d labels for %d rows", len(y), len(X))
	}
	return nil
}

// overlapOut is Overlap for a reply: the result, or why there is none.
func overlapOut(m *grove.Model, X [][]float64, y []float64) (*OverlapOut, string) {
	o, err := m.Overlap(X, y)
	if err != nil {
		return nil, err.Error()
	}
	return &OverlapOut{SameData: o.SameData, Rows: o.Rows, Sampled: o.Sampled, Found: o.Found, Exact: o.Exact, Fraction: o.Fraction()}, ""
}

func frac(a, b int) float64 {
	if b == 0 {
		return 0
	}
	return float64(a) / float64(b)
}

// setOf is a row's conformal set, never nil (an empty set is [], not null),
// and its labels when the classes are named.
func setOf(m *grove.Model, x []float64) ([]int, []string, error) {
	set, err := m.PredictSet(x)
	if err != nil {
		return nil, nil, err
	}
	if set == nil {
		set = []int{}
	}
	var names []string
	if len(m.Classes) > 0 {
		names = make([]string, len(set))
		for i, k := range set {
			names[i] = label(m, k)
		}
	}
	return set, names, nil
}

// intervalOf is a Regression row's conformal interval; an end is "+Inf" or
// "-Inf" when calibration had too few rows.
func intervalOf(m *grove.Model, x []float64) ([2]Num, error) {
	lo, hi, err := m.PredictInterval(x)
	if err != nil {
		return [2]Num{}, err
	}
	return [2]Num{Num(lo), Num(hi)}, nil
}
