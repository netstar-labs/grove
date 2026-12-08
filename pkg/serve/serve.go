// Package serve exposes grove over a network: receive raw feature data, train a
// model, save/load it to a model directory, score rows, and answer why a row
// scored as it did (why, sweep, tune; see why.go), and calibrate it for
// conformal prediction sets (calibrate, coverage; see conformal.go). A missing feature value is
// sent as null. It holds one current model, swapped atomically under a lock. The
// same core methods back both the HTTP handler (also mountable on a unix socket)
// and the MCP server, so the three transports share one implementation.
package serve

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/netstar-labs/grove"
)

// Server owns the current model and the directory saved models live in.
type Server struct {
	mu    sync.RWMutex
	model *grove.Model
	hash  string // model's content hash, computed once: the model never changes once current
	dir   string

	// Log, when not nil, gets one line for every change of the current model
	// (train, load, calibrate) and every save, with the model's content hash
	// and the name, so an operator can tell afterwards which model answered
	// when. Requests carry no identity, so neither does the line. Set it before
	// serving.
	Log *log.Logger
}

// New returns a server that saves/loads models under dir (created if absent).
func New(dir string) *Server { return &Server{dir: dir} }

// logf writes a line to s.Log, if there is one.
func (s *Server) logf(format string, args ...any) {
	if s.Log != nil {
		s.Log.Printf(format, args...)
	}
}

// was names the model a change replaced, for the log.
func was(hash string) string {
	if hash == "" {
		return "none"
	}
	return hash
}

// ---- wire types -------------------------------------------------------------

// TrainRequest carries the raw training matrix and hyperparameters.
type TrainRequest struct {
	Params       grove.Params `json:"params"`             // objective, rounds, depth, …
	Features     Matrix       `json:"features"`           // n×d row-major; null is a missing value
	Labels       Labels       `json:"labels"`             // n: 0/1, class index, or continuous; never null
	Groups       Groups       `json:"groups,omitempty"`   // n group ids: the early-stopping hold-out takes whole groups (grove.FitGrouped); never null
	Weights      Weights      `json:"weights,omitempty"`  // n row weights, finite and not negative (grove.FitWith); never null
	Monotone     Constraints  `json:"monotone,omitempty"` // d constraints: 1 rising, -1 falling, 0 free (Binary and Regression); never null
	FeatureNames []string     `json:"feature_names,omitempty"`
	Classes      []string     `json:"classes,omitempty"` // class-index → label
	Save         string       `json:"save,omitempty"`    // if set, also persist under this name
}

// TrainResponse summarizes the freshly trained (and now-current) model.
type TrainResponse struct {
	Objective  string    `json:"objective"`
	NumClass   int       `json:"num_class"`
	Trees      int       `json:"trees"`
	Classes    []string  `json:"classes,omitempty"`
	Importance []float64 `json:"importance"`
	Hash       string    `json:"hash"` // the model's content hash; pin it next to any cut tuned against it
	Saved      string    `json:"saved,omitempty"`
}

// PredictRequest is a batch of feature rows to score with the current model.
// With assess set, each row also gets its Assess status; a model saved before
// grove recorded feature ranges cannot be assessed, and the request is then a
// 409 (retry without assess to get the predictions alone).
//
// With set, each row also gets its conformal prediction set (Regression: its
// interval); the model must be calibrated (/calibrate), or the request is a
// 409.
type PredictRequest struct {
	Features Matrix `json:"features"` // null is a missing value
	Assess   bool   `json:"assess,omitempty"`
	Set      bool   `json:"set,omitempty"`
}

// PredictResponse holds classification or regression outputs (whichever fits
// the current model's objective).
type PredictResponse struct {
	Classes       []int       `json:"classes,omitempty"`       // predicted class index
	Labels        []string    `json:"labels,omitempty"`        // predicted class label (if named)
	Probabilities [][]float64 `json:"probabilities,omitempty"` // full distribution
	Values        []float64   `json:"values,omitempty"`        // regression predictions
	Status        []string    `json:"status,omitempty"`        // with assess: determined, unresolved or outsideScope
	Sets          [][]int     `json:"sets,omitempty"`          // with set: each row's conformal set; [] is empty
	SetLabels     [][]string  `json:"set_labels,omitempty"`    // with set, when the classes are named
	Intervals     [][2]Num    `json:"intervals,omitempty"`     // with set, Regression: [lo, hi] per row
	Hash          string      `json:"hash"`                    // the content hash of the model that computed this reply (D10)
}

// ModelInfo describes the current (or just-loaded) model.
type ModelInfo struct {
	Objective    string    `json:"objective"`
	NumClass     int       `json:"num_class"`
	NumFeature   int       `json:"num_feature"`
	Trees        int       `json:"trees"`
	Classes      []string  `json:"classes,omitempty"`
	FeatureNames []string  `json:"feature_names,omitempty"`
	Importance   []float64 `json:"importance"`
	Hash         string    `json:"hash"`
	// Ranges and Provenance are what training saw: each feature's range and
	// missing count, and the rows, data fingerprint and parameters. Absent for
	// a model saved before grove recorded them. The overlap sketch is omitted.
	Ranges     []grove.Range     `json:"ranges,omitempty"`
	Provenance *grove.Provenance `json:"provenance,omitempty"`
	// Conformal is the calibration from /calibrate, absent until there is one.
	Conformal *grove.Conformal `json:"conformal,omitempty"`
	// Monotone is the fit's constraint per feature, absent when it had none.
	Monotone []int `json:"monotone,omitempty"`
}

var errNoModel = errors.New("serve: no model loaded")

// nonFinite is a row the current model scores as NaN or ±Inf: its leaf values
// overflow the float range, which Load does not refuse. It is the model's
// fault, not the request's, so it is a 500 that names the model by its hash.
type nonFinite struct {
	hash string
	row  int
	v    float64
}

func (e nonFinite) Error() string {
	return fmt.Sprintf("model %s scores row %d as %v, not a finite number (its leaf values overflow); retrain it or load another model", e.hash, e.row, e.v)
}

// checkFinite returns a nonFinite error for row if any of vs is NaN or ±Inf.
// hash is that of the model that scored the row (from snapshot), so a swap
// since does not name the wrong model, and a failing row costs no re-hash.
func checkFinite(hash string, row int, vs ...float64) error {
	for _, v := range vs {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nonFinite{hash, row, v}
		}
	}
	return nil
}

// ---- core methods (transport-independent) -----------------------------------

// Train fits a model from the request, makes it current, and optionally saves it.
func (s *Server) Train(req TrainRequest) (TrainResponse, error) {
	if err := s.checkName(req.Save); err != nil { // before the swap: a refused request changes nothing
		return TrainResponse{}, err
	}
	if err := checkNames(req); err != nil {
		return TrainResponse{}, err
	}
	if err := checkTrainSize(req); err != nil {
		return TrainResponse{}, err
	}
	m, err := grove.FitWith(req.Features, req.Labels, grove.Options{Params: req.Params, Groups: req.Groups, Weights: req.Weights, Monotone: req.Monotone, MaxNodes: maxTrainNodes})
	if err != nil {
		return TrainResponse{}, err
	}
	m.FeatureNames = req.FeatureNames
	m.Classes = req.Classes
	hash, err := m.Sum() // before setModel: a model that cannot be hashed must not replace the current one
	if err != nil {
		return TrainResponse{}, err
	}
	s.setModel(m, hash, "train")

	resp := TrainResponse{
		Objective: m.Objective, NumClass: m.NumClass, Trees: m.TreeCount(),
		Classes: m.Classes, Importance: m.Importance(), Hash: hash,
	}
	if req.Save != "" {
		if err := s.persist(req.Save, m, hash); err != nil {
			return resp, &notSaved{fmt.Errorf("serve: the new model is current but was not saved: %w", err), hash}
		}
		resp.Saved = req.Save
	}
	return resp, nil
}

// checkNames refuses feature_names that are not one distinct name per feature
// column, and classes that are not one name per class (Binary has two; a
// Regression has none), before a fit is spent on them. Rows or labels Fit
// would refuse are left to it.
func checkNames(req TrainRequest) error {
	if names := req.FeatureNames; len(names) > 0 {
		if len(req.Features) > 0 && len(names) != len(req.Features[0]) {
			return badInput("feature_names has %d names for %d features", len(names), len(req.Features[0]))
		}
		seen := make(map[string]bool, len(names))
		for _, n := range names {
			if len(n) > grove.MaxNameBytes {
				return badInput("feature_names has a name of %d bytes; at most %d", len(n), grove.MaxNameBytes)
			}
			if seen[n] {
				return badInput("feature_names has a duplicate name %q", n)
			}
			seen[n] = true
		}
	}
	if len(req.Classes) == 0 {
		return nil
	}
	for _, n := range req.Classes {
		if len(n) > grove.MaxNameBytes {
			return badInput("classes has a name of %d bytes; at most %d", len(n), grove.MaxNameBytes)
		}
	}
	var want int
	switch req.Params.Objective {
	case grove.Binary, "": // "" is the default, Binary
		want = 2
	case grove.Multiclass:
		want = req.Params.NumClass
	case grove.Regression:
		return badInput("classes given for a regression model")
	default:
		return nil // Fit refuses the objective
	}
	if len(req.Classes) != want {
		return badInput("classes has %d names for %d classes", len(req.Classes), want)
	}
	return nil
}

// Predict scores rows with the current model.
func (s *Server) Predict(req PredictRequest) (PredictResponse, error) {
	m, hash := s.snapshot()
	if m == nil {
		return PredictResponse{}, errNoModel
	}
	if err := checkPredictSize(m, len(req.Features)); err != nil {
		return PredictResponse{}, err
	}
	resp := PredictResponse{Hash: hash}
	if req.Assess {
		resp.Status = make([]string, len(req.Features))
		for i, x := range req.Features {
			a, err := m.Assess(x)
			if err != nil {
				return PredictResponse{}, err
			}
			resp.Status[i] = a.Status.String()
		}
	}
	if req.Set { // PredictSet and PredictInterval refuse an uncalibrated model (409) and a short row (400)
		for _, x := range req.Features {
			if m.Objective == grove.Regression {
				iv, err := intervalOf(m, x)
				if err != nil {
					return PredictResponse{}, err
				}
				resp.Intervals = append(resp.Intervals, iv)
				continue
			}
			set, names, err := setOf(m, x)
			if err != nil {
				return PredictResponse{}, err
			}
			resp.Sets = append(resp.Sets, set)
			if names != nil {
				resp.SetLabels = append(resp.SetLabels, names)
			}
		}
	}
	if m.Objective == grove.Regression {
		resp.Values = make([]float64, len(req.Features))
		for i, x := range req.Features {
			resp.Values[i] = m.PredictValue(x)
			if err := checkFinite(hash, i, resp.Values[i]); err != nil {
				return PredictResponse{}, err
			}
		}
		return resp, nil
	}
	resp.Classes = make([]int, len(req.Features))
	resp.Probabilities = make([][]float64, len(req.Features))
	named := len(m.Classes) > 0
	if named {
		resp.Labels = make([]string, len(req.Features))
	}
	for i, x := range req.Features {
		dist := m.Predict(x) // one ensemble pass; derive the class from it
		if err := checkFinite(hash, i, dist...); err != nil {
			return PredictResponse{}, err
		}
		resp.Probabilities[i] = dist
		c := m.ClassOf(dist)
		if m.NumClass == 1 && math.Abs(dist[0]-0.5) < 1e-9 {
			// A Binary class is decided by the raw score, class 1 when raw >= 0.
			// Near P = 0.5 the sigmoid can round a raw score just below 0 to
			// exactly 0.5, which ClassOf calls class 1; a row too short for the
			// model has no raw score (NaN) and is class 0, as in PredictClass.
			c = 0
			if m.RawScore(x, 0) >= 0 {
				c = 1
			}
		}
		resp.Classes[i] = c
		if named && c < len(m.Classes) {
			resp.Labels[i] = m.Classes[c]
		}
	}
	return resp, nil
}

// Save persists the current model under name.
func (s *Server) Save(name string) error {
	m, hash := s.snapshot()
	if m == nil {
		return errNoModel
	}
	return s.persist(name, m, hash)
}

// Load reads a saved model and makes it current.
func (s *Server) Load(name string) (ModelInfo, error) {
	path, err := s.path(name)
	if err != nil {
		return ModelInfo{}, err
	}
	// Only a regular file is opened: open(2) of a FIFO blocks until something
	// writes to it, which would hold this request (and an MCP session) forever.
	// Stat, not Lstat, because a model file may be a symlink. A file replaced
	// by a FIFO between this and the open is not caught; whoever can do that
	// can already write the models directory.
	fi, err := os.Stat(path)
	if err != nil {
		return ModelInfo{}, diskErr(name, err) // a missing file is os.ErrNotExist, a 404
	}
	if !fi.Mode().IsRegular() {
		return ModelInfo{}, badInput("model %q is not a regular file", name)
	}
	m, err := grove.LoadFile(path)
	if err != nil {
		return ModelInfo{}, diskErr(name, err)
	}
	if m.NumFeature > maxModelFeatures {
		return ModelInfo{}, badInput("model %q has %d features; at most %d can be loaded", name, m.NumFeature, maxModelFeatures)
	}
	hash := m.Hash  // LoadFile verified it
	if hash == "" { // saved before models carried a hash
		if hash, err = m.Sum(); err != nil {
			return ModelInfo{}, err
		}
	}
	s.setModel(m, hash, fmt.Sprintf("load %q", name))
	return info(m, hash), nil
}

// Info returns metadata about the current model.
func (s *Server) Info() (ModelInfo, error) {
	s.mu.RLock()
	m, hash := s.model, s.hash
	s.mu.RUnlock()
	if m == nil {
		return ModelInfo{}, errNoModel
	}
	return info(m, hash), nil
}

// snapshot returns the current model and its hash, read together, so a reply
// names the model that computed it even if another request swaps it after.
func (s *Server) snapshot() (*grove.Model, string) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.model, s.hash
}

// setModel makes m current and logs the change as what (train, load "name").
func (s *Server) setModel(m *grove.Model, hash, what string) {
	s.mu.Lock()
	prev := s.hash
	s.model, s.hash = m, hash
	s.mu.Unlock()
	s.logf("%s: current model %s (was %s)", what, hash, was(prev))
}

func info(m *grove.Model, hash string) ModelInfo {
	mi := ModelInfo{
		Objective: m.Objective, NumClass: m.NumClass, NumFeature: m.NumFeature,
		Trees: m.TreeCount(), Classes: m.Classes, FeatureNames: m.FeatureNames,
		Importance: m.Importance(), Hash: hash, Ranges: m.Ranges, Conformal: m.Conformal, Monotone: m.Monotone,
	}
	if m.Provenance != nil {
		pv := *m.Provenance
		pv.Sketch = nil
		mi.Provenance = &pv
	}
	return mi
}

// checkName refuses a save name persist would refuse; "" means no save.
func (s *Server) checkName(name string) error {
	if name == "" {
		return nil
	}
	if _, err := s.path(name); err != nil {
		return badInput("%v", err)
	}
	return s.checkCase(name)
}

// checkCase refuses a save name that differs only in case from a model file
// already in the models directory. On a case-insensitive filesystem (the macOS
// and Windows default) the two are one file, so the save would overwrite the
// other model. The same name is no clash. A directory that cannot be listed
// (it does not exist yet, or is not readable) is no clash either: the write
// that follows reports what is wrong with it.
func (s *Server) checkCase(name string) error {
	file := name + ".json"
	entries, err := os.ReadDir(s.dir)
	if err != nil {
		return nil
	}
	clash := ""
	for _, e := range entries {
		switch {
		case e.IsDir():
		case e.Name() == file:
			return nil // saving over the model of this name
		case clash == "" && strings.EqualFold(e.Name(), file):
			clash = strings.TrimSuffix(e.Name(), ".json")
		}
	}
	if clash != "" {
		return badInput("model name %q differs only in case from the saved model %q; they are one file on a case-insensitive filesystem. Save under %q or choose another name", name, clash, clash)
	}
	return nil
}

// persist writes m, whose content hash is hash, to dir/<safe name>.json.
func (s *Server) persist(name string, m *grove.Model, hash string) error {
	path, err := s.path(name)
	if err != nil {
		return err
	}
	if err := s.checkCase(name); err != nil {
		return err
	}
	if err := os.MkdirAll(s.dir, 0o755); err != nil {
		return diskErr(name, err)
	}
	if err := m.SaveFile(path); err != nil {
		return diskErr(name, err)
	}
	s.logf("save %q: model %s", name, hash)
	return nil
}

// diskErr describes a failed read or write of a saved model by the model's
// name and the cause ("permission denied"), not the path: an error reply must
// not tell a client where the models directory is. It still matches
// os.ErrNotExist and the like.
func diskErr(name string, err error) error {
	var pe *fs.PathError
	var le *os.LinkError
	switch {
	case errors.As(err, &pe):
		err = pe.Err
	case errors.As(err, &le):
		err = le.Err
	}
	return fmt.Errorf("model %q: %w", name, err)
}

// badName is a model name path refuses: the caller's mistake, a 400.
type badName struct{ name, why string }

func (e badName) Error() string {
	if e.why != "" {
		return fmt.Sprintf("serve: invalid model name %q: %s", e.name, e.why)
	}
	return fmt.Sprintf("serve: invalid model name %q", e.name)
}

// isDeviceName reports whether name is a Windows device name: CON, PRN, AUX,
// NUL, COM1-COM9 or LPT1-LPT9 in any case, alone or followed by a dot and an
// extension. Windows opens the device for CON.json and for CON.v2.json alike.
func isDeviceName(name string) bool {
	stem, _, _ := strings.Cut(name, ".")
	for _, d := range []string{"CON", "PRN", "AUX", "NUL"} {
		if strings.EqualFold(stem, d) {
			return true
		}
	}
	if len(stem) == 4 && stem[3] >= '1' && stem[3] <= '9' {
		return strings.EqualFold(stem[:3], "COM") || strings.EqualFold(stem[:3], "LPT")
	}
	return false
}

// notSaved marks the error of a /train or /calibrate whose new model is
// current but could not be written: a 500 whose body says "current": true and
// gives the new model's hash.
type notSaved struct {
	err  error
	hash string // the content hash of the model now current
}

func (e *notSaved) Error() string { return e.err.Error() }
func (e *notSaved) Unwrap() error { return e.err }

// CurrentHash is the content hash of the model that is current but not saved,
// for a transport (the MCP server) that reports errors as text.
func (e *notSaved) CurrentHash() string { return e.hash }

// path resolves a model name to a file under dir, rejecting anything that isn't
// a plain base name (no separators, no traversal).
func (s *Server) path(name string) (string, error) {
	if name != filepath.Base(name) || name == "." || name == ".." {
		return "", badName{name: name}
	}
	for _, r := range name {
		if !(r == '-' || r == '_' || r == '.' || (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9')) {
			return "", badName{name: name}
		}
	}
	if isDeviceName(name) {
		return "", badName{name, "a Windows device name (CON, PRN, AUX, NUL, COM1-9, LPT1-9)"}
	}
	return filepath.Join(s.dir, name+".json"), nil
}

// ---- HTTP handler (also serves over a unix socket) --------------------------

// Handler returns the HTTP mux. Mount it on a TCP or unix listener. It has no
// authentication — bind it to loopback or a unix socket, or front it with a
// proxy that authenticates. A browser request that changes state (not GET,
// HEAD or OPTIONS) and comes from another site is refused with a 403; a
// request with no Sec-Fetch-Site or Origin header, as curl sends, is not.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /train", post(s.Train))
	mux.HandleFunc("POST /predict", post(s.Predict))
	mux.HandleFunc("POST /why", post(s.Why))
	mux.HandleFunc("POST /sweep", post(s.Sweep))
	mux.HandleFunc("POST /tune", post(s.Tune))
	mux.HandleFunc("POST /calibrate", post(s.Calibrate))
	mux.HandleFunc("POST /coverage", post(s.Coverage))
	mux.HandleFunc("POST /counterfactual", post(s.Counterfactual))
	mux.HandleFunc("POST /save", s.hSave)
	mux.HandleFunc("POST /load", s.hLoad)
	mux.HandleFunc("GET /model", s.hInfo)
	return http.NewCrossOriginProtection().Handler(mux)
}

// maxInFlight is the most body bytes the requests being handled may declare
// together. A request weighs its Content-Length, or maxBody when that is
// unknown (chunked) or larger; decoding a refused or hostile body still takes
// many times its size in memory (see maxBody), and nothing else limits how
// many are decoded at once. A request that would pass the budget is a 503 at
// once, its body unread. A variable only so a test can lower it.
var maxInFlight = 4 * maxBody

// admitFree is the largest declared body that is not charged to maxInFlight.
// Otherwise four slow clients that each declare a maximum body could hold the
// whole budget for bodyReadTimeout and turn every other request away; a body
// this small costs at most about 10 MB to decode. A variable only so a test
// can lower it.
var admitFree int64 = 256 << 10

// inFlight is the weight of the requests being handled, in bytes.
var inFlight atomic.Int64

// admit adds n to inFlight unless that passes maxInFlight.
func admit(n int64) bool {
	for {
		cur := inFlight.Load()
		if cur+n > maxInFlight {
			return false
		}
		if inFlight.CompareAndSwap(cur, cur+n) {
			return true
		}
	}
}

// post decodes a JSON body of type Req, calls a core method, and writes its
// response — the shared shape of the body-taking handlers. An error is a 409
// when it is the server's state (no model, or a model too old for the tool),
// and a 400 otherwise. A request is a 503 with Retry-After when the bodies
// being handled already weigh maxInFlight.
func post[Req, Resp any](fn func(Req) (Resp, error)) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		weight := r.ContentLength
		if weight < 0 || weight > maxBody {
			weight = maxBody
		}
		if weight <= admitFree {
			weight = 0 // small: always admitted, not charged
		}
		if weight > 0 && !admit(weight) {
			// Not read, so net/http would read the rest of a small body before
			// it closed the connection: pass the deadline, as decode does.
			_ = http.NewResponseController(w).SetReadDeadline(time.Now())
			w.Header().Set("Retry-After", "1")
			w.Header().Set("Connection", "close")
			writeErr(w, http.StatusServiceUnavailable, fmt.Errorf("the server is busy with other requests' bodies (at most %d bytes at once); retry in a moment", maxInFlight))
			return
		}
		defer inFlight.Add(-weight)
		var req Req
		if !decode(w, r, &req) {
			return
		}
		resp, err := fn(req)
		if err != nil {
			writeErr(w, statusOf(err, http.StatusBadRequest), err)
			return
		}
		writeJSON(w, resp)
	}
}

func statusOf(err error, def int) int {
	switch {
	case errors.Is(err, errNoModel), errors.Is(err, grove.ErrNoSchema), // the others become notes
		errors.Is(err, grove.ErrNoConformal), errors.Is(err, errModelChanged):
		return http.StatusConflict
	case errors.Is(err, errBadInput), errors.As(err, new(badName)):
		return http.StatusBadRequest
	case errors.As(err, new(*notSaved)), errors.As(err, new(nonFinite)):
		return http.StatusInternalServerError
	}
	return def
}

func (s *Server) hSave(w http.ResponseWriter, r *http.Request) {
	name := r.URL.Query().Get("name")
	if err := s.Save(name); err != nil {
		writeErr(w, statusOf(err, http.StatusInternalServerError), err) // no model, a bad name: 409, 400; the disk is the server's side
		return
	}
	writeJSON(w, map[string]string{"saved": name})
}

func (s *Server) hLoad(w http.ResponseWriter, r *http.Request) {
	mi, err := s.Load(r.URL.Query().Get("name"))
	if err != nil {
		// A malformed name (path() rejects it before ever touching disk) is a
		// bad request; a missing file is "not found". Any other failure, an I/O
		// error or a stored model that will not load (corrupt, or its hash does
		// not match), is the server's side and a 500: nothing in the request
		// can change it.
		code := statusOf(err, http.StatusInternalServerError)
		if errors.Is(err, os.ErrNotExist) {
			code = http.StatusNotFound
		}
		writeErr(w, code, err)
		return
	}
	writeJSON(w, mi)
}

func (s *Server) hInfo(w http.ResponseWriter, r *http.Request) {
	mi, err := s.Info()
	if err != nil {
		writeErr(w, http.StatusConflict, err)
		return
	}
	writeJSON(w, mi)
}

// maxBody caps a request body. It is what bounds one request's memory:
// decoding takes about 1.5 to 3 times a realistic body's size, but about 41
// times a hostile one's (millions of tiny rows, `[[null],[],...]`: measured
// 392 MB for 8 MiB, 733 MB for 16 MiB), so 32 MiB is about 1.3 GiB at worst.
// Requests decode at the same time, so maxInFlight limits the bodies over
// admitFree being handled to four maximum ones together: about 5 GiB at worst,
// not 1.3 GiB times the number of clients. Bodies up to admitFree are not
// counted; each costs at most about 10 MB. A variable only so a test can lower it.
var maxBody int64 = 32 << 20

// bodyReadTimeout is how long a request has to send its body once its headers
// are in. A variable only so a test can lower it.
var bodyReadTimeout = time.Minute

// decode reads the one JSON value in the body into v. A field v does not
// have is an error that names it (a misspelt "Rounds" must not train with the
// default), and so is anything but white space after the value. An error is a
// 400, a 413 when the body is over maxBody, or a 408 when it is not all sent
// within bodyReadTimeout. The deadline is lifted once the body is read, so the
// work the request asks for has no deadline; after a refusal it is set to now,
// so the connection closes without waiting for the rest of the body.
func decode(w http.ResponseWriter, r *http.Request, v any) bool {
	rc := http.NewResponseController(w)
	_ = rc.SetReadDeadline(time.Now().Add(bodyReadTimeout)) // not supported by a test recorder: no deadline there
	ok := false
	defer func() {
		if ok {
			_ = rc.SetReadDeadline(time.Time{})
		} else {
			// A refused body: net/http reads what is left of a small one
			// before it closes the connection, and with no deadline a client
			// that stops sending holds the socket. With the deadline passed
			// that read fails at once.
			_ = rc.SetReadDeadline(time.Now())
		}
	}()
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBody))
	dec.DisallowUnknownFields()
	err := dec.Decode(v)
	if err == nil {
		if _, terr := dec.Token(); terr != io.EOF {
			err = errors.New("unexpected data after the JSON body")
			if terr != nil && errors.As(terr, new(*http.MaxBytesError)) {
				err = terr
			}
		}
	}
	if err != nil {
		code := http.StatusBadRequest
		switch {
		case errors.As(err, new(*http.MaxBytesError)):
			code = http.StatusRequestEntityTooLarge
		case errors.Is(err, os.ErrDeadlineExceeded):
			code, err = http.StatusRequestTimeout, fmt.Errorf("the body was not sent within %v", bodyReadTimeout)
		}
		// The rest of a refused body is not read: close the connection rather
		// than let net/http drain it, with no deadline, before replying.
		w.Header().Set("Connection", "close")
		writeErr(w, code, err)
		return false
	}
	ok = true
	return true
}

// writeJSON writes v, or a 500 if it cannot be encoded: the client must never
// get a 200 with an empty body.
func writeJSON(w http.ResponseWriter, v any) {
	b, err := json.Marshal(v)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(append(b, '\n'))
}

// writeErr writes {"error": ...}, with "current": true and the new model's
// "hash" beside it when the model was made current but could not be saved.
func writeErr(w http.ResponseWriter, code int, err error) {
	body := map[string]any{"error": err.Error()}
	if ns := (*notSaved)(nil); errors.As(err, &ns) {
		body["current"], body["hash"] = true, ns.hash
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(body)
}
