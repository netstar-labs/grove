package serve

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/netstar-labs/grove"
)

// This file carries grove's "why this prediction" tools over the wire: why
// (assess, explain and flips for each row), sweep (one feature's exact
// regimes) and tune (the best Binary cut, its counts and calibration).
// docs/why.md describes what each answers and how exact it is.

// ---- numbers on the wire ----------------------------------------------------

// Matrix is a batch of feature rows. JSON has no NaN, so a missing value is
// sent as null; without this a null would decode as 0, silently.
type Matrix [][]float64

// Row is one feature row, with null for a missing value as in Matrix.
type Row []float64

var null = []byte("null")

// UnmarshalJSON reads rows of numbers, with null as a missing value (NaN).
func (m *Matrix) UnmarshalJSON(b []byte) error {
	if !bytes.Contains(b, null) { // the common case: decode straight through
		return json.Unmarshal(b, (*[][]float64)(m))
	}
	var ps [][]*float64
	if err := json.Unmarshal(b, &ps); err != nil {
		return err
	}
	*m = make(Matrix, len(ps))
	for i, p := range ps {
		(*m)[i] = nanForNull(p)
	}
	return nil
}

// UnmarshalJSON reads numbers, with null as a missing value (NaN).
func (r *Row) UnmarshalJSON(b []byte) error {
	if !bytes.Contains(b, null) {
		return json.Unmarshal(b, (*[]float64)(r))
	}
	var p []*float64
	if err := json.Unmarshal(b, &p); err != nil {
		return err
	}
	*r = nanForNull(p)
	return nil
}

func nanForNull(p []*float64) []float64 {
	if p == nil {
		return nil
	}
	x := make([]float64, len(p))
	for i, v := range p {
		x[i] = math.NaN()
		if v != nil {
			x[i] = *v
		}
	}
	return x
}

// Labels is a batch of labels. A label cannot be missing, so a null is an
// error; without this it would decode as 0, silently.
type Labels []float64

// UnmarshalJSON reads numbers and rejects null.
func (l *Labels) UnmarshalJSON(b []byte) error {
	return noNulls(b, (*[]float64)(l), "serve: label %d is null; a label cannot be missing")
}

// Weights is a batch of row weights; like a label, a weight cannot be null.
type Weights []float64

// UnmarshalJSON reads numbers and rejects null.
func (w *Weights) UnmarshalJSON(b []byte) error {
	return noNulls(b, (*[]float64)(w), "serve: weight %d is null; every row needs a weight")
}

// Groups is a batch of group ids; like a label, a group cannot be null.
type Groups []int

// UnmarshalJSON reads integers and rejects null.
func (g *Groups) UnmarshalJSON(b []byte) error {
	return noNulls(b, (*[]int)(g), "serve: group %d is null; every row needs a group")
}

// Constraints is one monotone constraint per feature; a null is refused.
type Constraints []int

// UnmarshalJSON reads integers and rejects null.
func (c *Constraints) UnmarshalJSON(b []byte) error {
	return noNulls(b, (*[]int)(c), "serve: monotone constraint %d is null; use 1, -1 or 0")
}

// noNulls decodes a JSON array into *dst, refusing a null element with
// errf (given its index); a null array decodes as nil.
func noNulls[T any](b []byte, dst *[]T, errf string) error {
	if !bytes.Contains(b, null) {
		return json.Unmarshal(b, dst)
	}
	var p []*T
	if err := json.Unmarshal(b, &p); err != nil {
		return err
	}
	if p == nil {
		*dst = nil
		return nil
	}
	out := make([]T, len(p))
	for i, v := range p {
		if v == nil {
			return fmt.Errorf(errf, i)
		}
		out[i] = *v
	}
	*dst = out
	return nil
}

// Num is a float64 that can be NaN or infinite. It is written as null for a
// missing value and "+Inf" / "-Inf" for an open end, as the model file writes
// ranges; as a plain JSON number otherwise.
type Num float64

// MarshalJSON writes n, with the non-finite values as above.
func (n Num) MarshalJSON() ([]byte, error) {
	f := float64(n)
	switch {
	case f != f:
		return null, nil
	case math.IsInf(f, 1):
		return []byte(`"+Inf"`), nil
	case math.IsInf(f, -1):
		return []byte(`"-Inf"`), nil
	}
	return strconv.AppendFloat(nil, f, 'g', -1, 64), nil
}

// UnmarshalJSON reads what MarshalJSON writes, so Go clients can decode the
// replies.
func (n *Num) UnmarshalJSON(b []byte) error {
	switch string(b) {
	case "null":
		*n = Num(math.NaN())
	case `"+Inf"`:
		*n = Num(math.Inf(1))
	case `"-Inf"`:
		*n = Num(math.Inf(-1))
	default:
		return json.Unmarshal(b, (*float64)(n))
	}
	return nil
}

// ---- shared pieces -----------------------------------------------------------

// Decision is the Binary decision threshold: class 1 when the raw score
// (log-odds of class 1) is at least the margin. Give margin (exact; tune
// returns it) or cut (a probability in (0,1)), not both; neither, or cut 0,
// means 0.5. Multiclass and Regression ignore it.
type Decision struct {
	Margin *float64 `json:"margin,omitempty"`
	Cut    *float64 `json:"cut,omitempty"`
}

func (d Decision) margin() (float64, error) {
	switch {
	case d.Margin != nil && d.Cut != nil:
		return 0, badInput("give margin or cut, not both")
	case d.Margin != nil:
		return *d.Margin, nil
	case d.Cut != nil:
		mg, err := grove.Margin(*d.Cut)
		if err != nil {
			return 0, badInput("%v", err)
		}
		return mg, nil
	}
	return 0, nil
}

// errBadInput marks an error in the request, which the caller must fix, as
// opposed to the server's state (no model, or a model too old for the tool).
var errBadInput = errors.New("serve: bad input")

func badInput(format string, a ...any) error {
	return fmt.Errorf("%w: "+format, append([]any{errBadInput}, a...)...)
}

// checkRows rejects an empty batch and rows too short for the model: the
// tools need every feature the model reads.
func checkRows(m *grove.Model, X [][]float64) error {
	if len(X) == 0 {
		return badInput("no rows")
	}
	for i, x := range X {
		if len(x) < m.NumFeature {
			return badInput("row %d has %d features, model needs %d", i, len(x), m.NumFeature)
		}
	}
	return nil
}

// featureIndex finds a feature by name: one of the model's names, or for a
// model without names the "f<index>" the replies use; -1 if none.
func featureIndex(m *grove.Model, name string) int {
	if len(m.FeatureNames) > 0 {
		return slices.Index(m.FeatureNames, name)
	}
	if d, ok := strings.CutPrefix(name, "f"); ok {
		if f, err := strconv.Atoi(d); err == nil && f >= 0 && f < m.NumFeature && strconv.Itoa(f) == d {
			return f
		}
	}
	return -1
}

func label(m *grove.Model, c int) string {
	if c >= 0 && c < len(m.Classes) {
		return m.Classes[c]
	}
	return ""
}

// decide is the row's class at margin: the margin for Binary, argmax for
// Multiclass. It matches what Sweep and Flips decide.
func decide(m *grove.Model, x []float64, dist []float64, margin float64) int {
	if m.NumClass == 1 {
		if m.RawScore(x, 0) >= margin {
			return 1
		}
		return 0
	}
	return m.ClassOf(dist)
}

// ---- why -------------------------------------------------------------------

// maxWhyWork bounds one /why request: rows × features. Flips sweeps every
// feature of every row, about a millisecond per feature on a large model, so
// this keeps a request to seconds. For many rows, /predict with assess is
// cheap.
const maxWhyWork = 10000

// WhyRequest asks why the current model scores each row as it does: at most
// 10000 / NumFeature rows.
type WhyRequest struct {
	Features Matrix `json:"features"`
	// Method splits the score: "shap" (the default; Shapley values,
	// path-dependent TreeSHAP) or "saabas" (the path attribution, faster).
	Method string `json:"method,omitempty"`
	Decision
}

// WhyResponse holds one entry per row, and a note for each tool the model is
// too old to support (retrain to get it).
type WhyResponse struct {
	Rows  []WhyRow `json:"rows"`
	Notes []string `json:"notes,omitempty"`
	Hash  string   `json:"hash"` // the content hash of the model that computed this reply (D10)
}

// WhyRow is the whole answer for one row: the prediction, whether the model
// can speak to the row, which features moved the score, and the nearest
// single-feature changes that change the class.
type WhyRow struct {
	Class         *int         `json:"class,omitempty"` // classifiers: the decided class (Binary: at the margin)
	Label         string       `json:"label,omitempty"`
	Probabilities []float64    `json:"probabilities,omitempty"` // as /predict: [P(class 1)] for Binary
	Value         *float64     `json:"value,omitempty"`         // Regression
	Status        string       `json:"status,omitempty"`        // determined, unresolved or outsideScope
	Issues        []IssueOut   `json:"issues,omitempty"`
	Explanation   *Explanation `json:"explanation,omitempty"`
	Flips         []FlipOut    `json:"flips,omitempty"` // nearest first; only features with a move
	// With a calibrated model: the conformal set (class indices; [] when no
	// class is plausible at the calibrated level) and its labels, or for
	// Regression the interval [lo, hi].
	Set       *[]int   `json:"set,omitempty"`
	SetLabels []string `json:"set_labels,omitempty"`
	Interval  *[2]Num  `json:"interval,omitempty"`
}

// IssueOut is one reason a row is not determined.
type IssueOut struct {
	Status  string `json:"status"`
	Feature int    `json:"feature"`
	Name    string `json:"name"`
	Value   Num    `json:"value"`
	Reason  string `json:"reason"`
}

// Explanation splits a raw score into a bias and per-feature contributions
// that add up to it, up to float rounding: raw == bias + sum(delta). The raw
// score is the log-odds of class 1 for Binary (so class is 0 there, whatever
// the decided class), the decided class's softmax input for Multiclass, and
// the value for Regression (class 0, meaningless). Method says how it was
// split: shap (Shapley values) or saabas (the path attribution).
type Explanation struct {
	Method   string         `json:"method"` // shap or saabas
	Class    int            `json:"class"`
	Raw      float64        `json:"raw"`
	Bias     float64        `json:"bias"`
	Contribs []Contribution `json:"contribs"` // largest |delta| first
}

// Contribution is how much one feature moved the raw score.
type Contribution struct {
	Feature int     `json:"feature"`
	Name    string  `json:"name"`
	Value   Num     `json:"value"`
	Delta   float64 `json:"delta"`
}

// MoveOut is a stretch (lo, hi] of one feature's values over which the class
// differs from the row's. Values past the far end may change back.
type MoveOut struct {
	Lo    Num     `json:"lo"`
	Hi    Num     `json:"hi"`
	To    int     `json:"to"`
	Label string  `json:"label,omitempty"`
	Score float64 `json:"score"`
}

// FlipOut is, for one feature, the nearest class-changing stretch in each
// direction (down: hi is the nearest value that flips; up: values just above
// lo do), the class the row gets if the feature is missing (when that
// differs), and, when the row's value is missing, every stretch that would
// change the class if filled in. Distance is the nearer move's distance as a
// share of the feature's training range, or in the feature's own units when
// the model has no ranges or the feature was constant in training (then the
// order across features is not comparable); null when there is no down or up
// move (the value is missing, or only making it missing flips).
type FlipOut struct {
	Feature      int       `json:"feature"`
	Name         string    `json:"name"`
	Value        Num       `json:"value"`
	Down         *MoveOut  `json:"down,omitempty"`
	Up           *MoveOut  `json:"up,omitempty"`
	Missing      *int      `json:"missing,omitempty"`
	MissingLabel string    `json:"missing_label,omitempty"`
	Fills        []MoveOut `json:"fills,omitempty"`
	Distance     Num       `json:"distance"`
}

// Why assesses, explains and finds the flips of each row with the current
// model. A model saved before these tools existed still gets a prediction;
// the tools it cannot support are named in Notes.
func (s *Server) Why(req WhyRequest) (WhyResponse, error) {
	m, hash := s.snapshot()
	if m == nil {
		return WhyResponse{}, errNoModel
	}
	margin, err := req.Decision.margin()
	if err != nil {
		return WhyResponse{}, err
	}
	if err := checkRows(m, req.Features); err != nil {
		return WhyResponse{}, err
	}
	explain, method := m.SHAP, "shap"
	switch req.Method {
	case "", "shap":
	case "saabas":
		explain, method = m.Explain, "saabas"
	default:
		return WhyResponse{}, badInput("method %q: want shap or saabas", req.Method)
	}
	if limit := max(1, maxWhyWork/max(1, m.NumFeature)); len(req.Features) > limit {
		return WhyResponse{}, badInput("%d rows; at most %d per request for a %d-feature model (use /predict with assess for many rows)", len(req.Features), limit, m.NumFeature)
	}
	if err := checkRowSize(len(req.Features), max(1, m.NumClass), maxPredictRows); err != nil {
		return WhyResponse{}, err
	}
	if err := checkWhySize(m, len(req.Features)); err != nil {
		return WhyResponse{}, err
	}
	if err := checkFlipsSize(m, len(req.Features)); err != nil {
		return WhyResponse{}, err
	}
	resp := WhyResponse{Rows: make([]WhyRow, len(req.Features)), Hash: hash}
	note := func(tool string, err error) {
		msg := tool + ": " + err.Error()
		if !slices.Contains(resp.Notes, msg) {
			resp.Notes = append(resp.Notes, msg)
		}
	}
	for i, x := range req.Features {
		r := &resp.Rows[i]
		class := 0
		if m.Objective == grove.Regression {
			v := m.PredictValue(x)
			if err := checkFinite(hash, i, v); err != nil {
				return WhyResponse{}, err
			}
			r.Value = &v
		} else {
			r.Probabilities = m.Predict(x)
			if err := checkFinite(hash, i, r.Probabilities...); err != nil {
				return WhyResponse{}, err
			}
			class = decide(m, x, r.Probabilities, margin)
			r.Class, r.Label = &class, label(m, class)
		}
		if m.Conformal != nil {
			if m.Objective == grove.Regression {
				iv, err := intervalOf(m, x)
				if err != nil {
					return WhyResponse{}, err
				}
				r.Interval = &iv
			} else {
				set, names, err := setOf(m, x)
				if err != nil {
					return WhyResponse{}, err
				}
				r.Set, r.SetLabels = &set, names
			}
		}

		if a, err := m.Assess(x); err != nil {
			note("assess", err)
		} else {
			r.Status = a.Status.String()
			for _, is := range a.Issues {
				r.Issues = append(r.Issues, IssueOut{Status: is.Status.String(), Feature: is.Feature, Name: is.Name, Value: Num(is.Value), Reason: is.Reason})
			}
		}

		ec := class // the decided class's score; Binary explains the log-odds of class 1
		if m.NumClass == 1 {
			ec = 0
		}
		if e, err := explain(x, ec); err != nil {
			note("explain", err)
		} else {
			r.Explanation = &Explanation{Method: method, Class: e.Class, Raw: e.Raw, Bias: e.Bias, Contribs: []Contribution{}}
			for _, c := range e.Contribs {
				r.Explanation.Contribs = append(r.Explanation.Contribs, Contribution{Feature: c.Feature, Name: c.Name, Value: Num(c.Value), Delta: c.Delta})
			}
		}

		if m.Objective == grove.Regression {
			continue
		}
		fl, err := m.Flips(x, margin)
		if err != nil {
			return WhyResponse{}, err
		}
		for _, f := range fl {
			if f.Down == nil && f.Up == nil && f.Missing < 0 && len(f.Fills) == 0 {
				continue
			}
			o := FlipOut{Feature: f.Feature, Name: f.Name, Value: Num(f.Value), Down: moveOut(m, f.Down), Up: moveOut(m, f.Up), Distance: Num(f.Distance)}
			if math.IsInf(f.Distance, 1) {
				o.Distance = Num(math.NaN())
			}
			if f.Missing >= 0 {
				o.Missing, o.MissingLabel = &f.Missing, label(m, f.Missing)
			}
			for i := range f.Fills {
				o.Fills = append(o.Fills, *moveOut(m, &f.Fills[i]))
			}
			r.Flips = append(r.Flips, o)
		}
	}
	return resp, nil
}

func moveOut(m *grove.Model, mv *grove.Move) *MoveOut {
	if mv == nil {
		return nil
	}
	return &MoveOut{Lo: Num(mv.Lo), Hi: Num(mv.Hi), To: mv.To, Label: label(m, mv.To), Score: mv.Score}
}

// ---- sweep -----------------------------------------------------------------

// SweepRequest asks for every regime of one feature for one row, the other
// features held fixed. Name the feature by feature_name, or by its index; for
// a model trained without names, the names replies use ("f0", "f1", ...) work
// too.
type SweepRequest struct {
	Row         Row    `json:"row"`
	Feature     *int   `json:"feature,omitempty"`
	FeatureName string `json:"feature_name,omitempty"`
	Decision
}

// SweepResponse is the exact output along the feature: regimes ascending, the
// missing regime (if any tree splits on the feature) last, and the index of
// the row's own regime.
type SweepResponse struct {
	Feature int         `json:"feature"`
	Name    string      `json:"name"`
	Value   Num         `json:"value"`
	Current int         `json:"current"`
	Regimes []RegimeOut `json:"regimes"`
	Hash    string      `json:"hash"` // the content hash of the model that computed this reply (D10)
}

// RegimeOut is a stretch (lo, hi] of the feature, or the feature missing,
// over which the output is constant. Score is P(class 1) for Binary, P(class)
// for Multiclass and the value for Regression (where class is always 0); raw
// holds the raw scores.
type RegimeOut struct {
	Lo      Num       `json:"lo"`
	Hi      Num       `json:"hi"`
	Missing bool      `json:"missing,omitempty"`
	Class   int       `json:"class"`
	Label   string    `json:"label,omitempty"`
	Score   float64   `json:"score"`
	Raw     []float64 `json:"raw"`
}

// Sweep returns every regime of one feature for one row.
func (s *Server) Sweep(req SweepRequest) (SweepResponse, error) {
	m, hash := s.snapshot()
	if m == nil {
		return SweepResponse{}, errNoModel
	}
	margin, err := req.Decision.margin()
	if err != nil {
		return SweepResponse{}, err
	}
	if err := checkRows(m, [][]float64{req.Row}); err != nil {
		return SweepResponse{}, err
	}
	f := -1
	switch {
	case req.FeatureName != "" && req.Feature != nil:
		return SweepResponse{}, badInput("give feature or feature_name, not both")
	case req.FeatureName != "":
		if f = featureIndex(m, req.FeatureName); f < 0 {
			return SweepResponse{}, badInput("no feature named %q", req.FeatureName)
		}
	case req.Feature != nil:
		if f = *req.Feature; f < 0 || f >= m.NumFeature {
			return SweepResponse{}, badInput("feature %d out of range [0,%d)", f, m.NumFeature)
		}
	default:
		return SweepResponse{}, badInput("give feature or feature_name")
	}
	if err := checkSweepSize(m, f); err != nil {
		return SweepResponse{}, err
	}
	sw, err := m.Sweep(req.Row, f, margin)
	if err != nil {
		return SweepResponse{}, err
	}
	resp := SweepResponse{Hash: hash, Feature: sw.Feature, Name: sw.Name, Value: Num(sw.Value), Current: sw.Current}
	for _, r := range sw.Regimes {
		if err := checkFinite(hash, 0, append([]float64{r.Score}, r.Raw...)...); err != nil {
			return SweepResponse{}, err
		}
		resp.Regimes = append(resp.Regimes, RegimeOut{Lo: Num(r.Lo), Hi: Num(r.Hi), Missing: r.Missing, Class: r.Class, Label: label(m, r.Class), Score: r.Score, Raw: r.Raw})
	}
	return resp, nil
}

// ---- tune ------------------------------------------------------------------

// TuneRequest asks for the Binary cut that maximizes a metric on labelled
// rows: labels are 0 or 1, as for /train, and never null. Metric is f1 (the default), youden,
// accuracy, cost (minimize fp_cost*FP + fn_cost*FN; both default to 1) or
// precision (maximize recall with precision at least min_precision, default
// 0.95). Bins is the number of calibration bands, default 10. Use rows the
// model was not trained on; the response says if they were.
type TuneRequest struct {
	Features     Matrix   `json:"features"`
	Labels       Labels   `json:"labels"`
	Metric       string   `json:"metric,omitempty"`
	FPCost       *float64 `json:"fp_cost,omitempty"`
	FNCost       *float64 `json:"fn_cost,omitempty"`
	MinPrecision *float64 `json:"min_precision,omitempty"`
	Bins         int      `json:"bins,omitempty"`
}

// TuneResponse is the best cut, the counts at it and at 0.5, the calibration
// table and whether the rows overlap the training data.
type TuneResponse struct {
	Overlap     *OverlapOut  `json:"overlap,omitempty"`
	OverlapNote string       `json:"overlap_note,omitempty"` // why overlap is absent
	Best        CutOut       `json:"best"`
	AtHalf      ConfusionOut `json:"at_half"` // the counts at P = 0.5, for comparison
	Brier       float64      `json:"brier"`
	Calibration []CalBinOut  `json:"calibration"`
	Hash        string       `json:"hash"` // the content hash of the model that computed this reply (D10)
}

// OverlapOut says how many rows are training rows: same_data when they are
// exactly the training rows in any order; otherwise found of sampled rows,
// sampled by hash so the estimate is unbiased (exact when every row was).
type OverlapOut struct {
	SameData bool    `json:"same_data"`
	Rows     int     `json:"rows"`
	Sampled  int     `json:"sampled"`
	Found    int     `json:"found"`
	Exact    bool    `json:"exact"`
	Fraction float64 `json:"fraction"`
}

// CutOut is the best cut. Every margin in (margin_lo, margin_hi] gives the
// same counts; margin is the exact point to pass to why and sweep. cut is its
// probability, rounded: cut_exact says whether passing cut instead still lands
// inside the interval. Ties counts other intervals as good.
type CutOut struct {
	Metric    string       `json:"metric"`
	Cut       float64      `json:"cut"`
	Margin    float64      `json:"margin"`
	MarginLo  Num          `json:"margin_lo"`
	MarginHi  Num          `json:"margin_hi"`
	CutExact  bool         `json:"cut_exact"`
	Value     float64      `json:"value"`
	Ties      int          `json:"ties"`
	Confusion ConfusionOut `json:"confusion"`
}

// ConfusionOut is the counts at a cut and the rates from them.
type ConfusionOut struct {
	TP        int     `json:"tp"`
	FP        int     `json:"fp"`
	TN        int     `json:"tn"`
	FN        int     `json:"fn"`
	Precision float64 `json:"precision"`
	Recall    float64 `json:"recall"`
	FPR       float64 `json:"fpr"`
	Accuracy  float64 `json:"accuracy"`
	F1        float64 `json:"f1"`
}

// CalBinOut is one probability band [lo, hi) (the last includes 1): the mean
// predicted probability and the observed rate of class 1 there.
type CalBinOut struct {
	Lo       float64 `json:"lo"`
	Hi       float64 `json:"hi"`
	N        int     `json:"n"`
	MeanPred float64 `json:"mean_pred"`
	Observed float64 `json:"observed"`
}

func confusionOut(c grove.Confusion) ConfusionOut {
	return ConfusionOut{TP: c.TP, FP: c.FP, TN: c.TN, FN: c.FN,
		Precision: c.Precision(), Recall: c.Recall(), FPR: c.FPR(), Accuracy: c.Accuracy(), F1: c.F1()}
}

// cutExact reports whether the rounded probability cut, passed back as cut,
// still lands in the interval of equally good margins.
func cutExact(best grove.CutResult) bool {
	mg, err := grove.Margin(best.Cut)
	return err == nil && mg > best.MarginLo && mg <= best.MarginHi
}

func orDefault(p *float64, def float64) float64 {
	if p == nil {
		return def
	}
	return *p
}

// Tune finds the best Binary cut on labelled rows with the current model.
func (s *Server) Tune(req TuneRequest) (TuneResponse, error) {
	m, hash := s.snapshot()
	if m == nil {
		return TuneResponse{}, errNoModel
	}
	if m.Objective != grove.Binary {
		return TuneResponse{}, badInput("tune needs a binary model, the current one is %s", m.Objective)
	}
	if err := checkLabelled(m, req.Features, req.Labels); err != nil {
		return TuneResponse{}, err
	}
	n := len(req.Features)
	raw, prob, y := make([]float64, n), make([]float64, n), make([]int, n)
	for i, x := range req.Features {
		if l := req.Labels[i]; l != 0 && l != 1 {
			return TuneResponse{}, badInput("label %g at row %d is not 0 or 1", l, i)
		}
		raw[i] = m.RawScore(x, 0)
		prob[i] = m.Predict(x)[0]
		y[i] = int(req.Labels[i])
	}
	mt := grove.Metric{Kind: req.Metric, FPCost: orDefault(req.FPCost, 1), FNCost: orDefault(req.FNCost, 1), MinPrecision: orDefault(req.MinPrecision, 0.95)}
	if mt.Kind == "" {
		mt.Kind = "f1"
	}
	best, err := grove.TuneCut(raw, y, mt)
	if err != nil {
		return TuneResponse{}, badInput("%v", err)
	}
	bins := req.Bins
	if bins == 0 {
		bins = 10
	}
	if bins < 1 || bins > 1000 {
		return TuneResponse{}, badInput("bins %d not in [1,1000]", bins)
	}
	cal, brier, err := grove.Calibration(prob, y, bins)
	if err != nil {
		return TuneResponse{}, err
	}

	resp := TuneResponse{Hash: hash, AtHalf: confusionOut(grove.ConfusionAt(raw, y, 0)), Brier: brier}
	resp.Overlap, resp.OverlapNote = overlapOut(m, req.Features, req.Labels)
	resp.Best = CutOut{Metric: mt.Kind, Cut: best.Cut, Margin: best.Margin, MarginLo: Num(best.MarginLo), MarginHi: Num(best.MarginHi),
		CutExact: cutExact(best), Value: best.Value, Ties: best.Ties, Confusion: confusionOut(best.Confusion)}
	for _, b := range cal {
		resp.Calibration = append(resp.Calibration, CalBinOut{Lo: b.Lo, Hi: b.Hi, N: b.N, MeanPred: b.MeanPred, Observed: b.Observed})
	}
	return resp, nil
}
