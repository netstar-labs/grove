package grove

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
)

// modelVersion is the newest on-disk model schema Load reads. Load rejects
// anything newer, so a future format can't be silently mis-read by an older
// binary. A fit writes baseVersion unless the model records monotone
// constraints or row weights (fields grove before 0.5.0 drops): those are
// written as version 2, so a binary from 0.5.0 or earlier refuses them as
// newer than it supports, rather than failing on the content hash or, for a
// file without one, loading the trees without their constraints. Version-1
// files with those fields (written by grove 0.5.0) still load.
const modelVersion = 2

// baseVersion is the version of a model that records nothing version 2 added.
const baseVersion = 1

// maxNumFeature is the most features a model may have. A /train body is
// capped at 32 MiB and a value takes at least 2 bytes, so no request carries
// more than 2^24 features; at the bound, the slice per feature that
// Importance, SHAP and the counterfactuals allocate is 128 MB. Fit refuses
// more, so Save never writes a file Load refuses.
const maxNumFeature = 1 << 24

// Model is a trained ensemble: a base score per class plus a list of boosting
// rounds, each holding one tree per class (one tree per round for Binary). It is
// pure data — safe to serialize, embed, and score without the training code.
type Model struct {
	Version      int       `json:"version"`
	Objective    string    `json:"objective"`
	NumClass     int       `json:"num_class"` // 1 for Binary
	NumFeature   int       `json:"num_feature"`
	Base         []float64 `json:"base"`
	LearningRate float64   `json:"learning_rate"`
	Rounds       [][]tree  `json:"rounds"`
	FeatureNames []string  `json:"feature_names,omitempty"` // column order Predict expects
	Classes      []string  `json:"classes,omitempty"`       // label for each class index (optional)

	// Monotone is the fit's monotone constraint per feature (+1 rising, -1
	// falling, 0 free), or nil. Load checks that every tree keeps it: at each
	// split on a constrained feature, every leaf on the lower side is at most
	// (for -1, at least) every leaf on the upper side. A model with it is
	// written as version 2 (see modelVersion).
	Monotone []int `json:"monotone,omitempty"`

	// Ranges holds, per feature, what training saw: the observed minimum and
	// maximum and how many values were present or missing. Assess uses it to
	// refuse inputs outside the training range. Nil in models saved before it
	// existed.
	Ranges []Range `json:"ranges,omitempty"`
	// Provenance records how the model was made: the data fingerprint, a
	// sample of row hashes for overlap checks, and the parameters. Nil in
	// models saved before it existed.
	Provenance *Provenance `json:"provenance,omitempty"`
	// Conformal is a conformal calibration from Calibrate, which turns
	// predictions into sets (or intervals) with a coverage guarantee. Nil
	// until the model is calibrated.
	Conformal *Conformal `json:"conformal,omitempty"`
	// Hash is the SHA-256 of the model's compact JSON with Hash itself empty,
	// written by Save and checked by Load. Empty in models never saved by a
	// version that sets it.
	Hash string `json:"hash,omitempty"`
}

// Range is what training saw for one feature. Lo and Hi are meaningless when
// Seen is 0 (every training value was missing).
type Range struct {
	Lo      float64 `json:"lo"`
	Hi      float64 `json:"hi"`
	Seen    int     `json:"seen"`
	Missing int     `json:"missing"`
}

// Provenance describes the fit that produced a model.
type Provenance struct {
	Rows      int    `json:"rows"`       // rows passed to Fit
	TrainRows int    `json:"train_rows"` // rows that grew trees (Rows minus the early-stopping hold-out and rows of weight 0)
	DataHash  string `json:"data_hash"`  // order-independent fingerprint of every (x, y) row; see DataHash
	// Sketch is the bottom-k of the distinct row hashes (hex), sorted. A row
	// whose hash is at most the largest entry is in the training data exactly
	// when its hash is listed, which makes Overlap's estimate unbiased.
	Sketch []string `json:"sketch,omitempty"`
	Params Params   `json:"params"`
	// ValGroups is how many whole groups the early-stopping hold-out took in
	// a FitGrouped fit (0 otherwise). A model that records it needs grove
	// 0.4.0 or later to load: an older Load drops the field, and the content
	// hash no longer matches.
	ValGroups int `json:"val_groups,omitempty"`
	// Weighted reports a FitWith fit with row weights, and ZeroWeightRows how
	// many rows outside the hold-out weighed 0 and so grew nothing (TrainRows
	// leaves them out). The weights themselves are not saved. A model that
	// records either is written as version 2 (see modelVersion).
	Weighted       bool `json:"weighted,omitempty"`
	ZeroWeightRows int  `json:"zero_weight_rows,omitempty"`
}

// rawScores returns the accumulated per-class score (base + every tree).
func (m *Model) rawScores(x []float64) []float64 {
	out := append([]float64(nil), m.Base...)
	for _, round := range m.Rounds {
		for c := range round {
			out[c] += round[c].predict(x)
		}
	}
	return out
}

// rawBinary is the allocation-free score path for a Binary model — the common
// case for inline scoring.
func (m *Model) rawBinary(x []float64) float64 {
	s := m.Base[0]
	for _, round := range m.Rounds {
		s += round[0].predict(x)
	}
	return s
}

// Predict returns probabilities: a single P(class=1) for Binary (the sigmoid
// of the raw score), a NumClass-length distribution for Multiclass (softmax),
// or the raw predicted value in a 1-slice for Regression. They are not
// guaranteed to be calibrated; check with Calibration. A feature vector shorter than NumFeature yields a
// neutral prediction rather than a panic.
func (m *Model) Predict(x []float64) []float64 {
	if m.Objective == Regression {
		return []float64{m.PredictValue(x)}
	}
	if len(x) < m.NumFeature {
		if m.NumClass == 1 {
			return []float64{0.5} // Binary output is P(class=1); neutral is 0.5, not 1/1
		}
		return neutral(m.NumClass)
	}
	if m.NumClass == 1 {
		return []float64{sigmoid(m.rawBinary(x))}
	}
	out := make([]float64, m.NumClass)
	softmax(m.rawScores(x), out)
	return out
}

// PredictValue returns the raw predicted target for a Regression model (the
// ensemble sum without a link function). A short vector falls back to the base
// (the target mean the model was seeded with).
func (m *Model) PredictValue(x []float64) float64 {
	if len(x) < m.NumFeature {
		if len(m.Base) > 0 {
			return m.Base[0]
		}
		return 0
	}
	return m.rawBinary(x)
}

// neutral is the no-information prediction used when a caller passes too few
// features: 0.5 for Binary, a uniform distribution for Multiclass.
func neutral(k int) []float64 {
	out := make([]float64, max(k, 1))
	for i := range out {
		out[i] = 1 / float64(len(out))
	}
	return out
}

// PredictClassProba returns the predicted class and its probability in a
// single pass over the ensemble — cheaper than calling PredictClass and Predict
// separately (each of which walks every tree). Binary is decided by the raw
// score, class 1 when raw >= 0, as PredictClass does; the probability is that
// of the chosen class.
func (m *Model) PredictClassProba(x []float64) (int, float64) {
	if len(x) < m.NumFeature {
		if m.NumClass == 1 {
			return 0, 0.5
		}
		return 0, 1 / float64(m.NumClass)
	}
	if m.NumClass == 1 {
		raw := m.rawBinary(x)
		p := sigmoid(raw)
		if raw >= 0 {
			return 1, p
		}
		return 0, 1 - p
	}
	prob := make([]float64, m.NumClass)
	softmax(m.rawScores(x), prob)
	best := argmax(prob)
	return best, prob[best]
}

// argmax returns the index of the largest element (0 for an empty/one-element slice).
func argmax(s []float64) int {
	best := 0
	for i := 1; i < len(s); i++ {
		if s[i] > s[best] {
			best = i
		}
	}
	return best
}

// ClassOf returns the predicted class index for a distribution already
// returned by Predict — thresholds at 0.5 for Binary's compact 1-element
// shape (P(class=1)), argmax otherwise. It is a rule on probabilities, not on
// the raw score: where the sigmoid rounds to exactly 0.5 for a raw score just
// below 0 (by about 2e-16) it says class 1, while PredictClass,
// PredictClassProba and the tools that decide on the raw score say class 0.
// Use it for a dist that is all you have; with the row in hand, PredictClass
// or PredictClassProba decides by the raw score.
func (m *Model) ClassOf(dist []float64) int {
	if m.NumClass == 1 {
		if dist[0] >= 0.5 {
			return 1
		}
		return 0
	}
	return argmax(dist)
}

// ProbOf returns dist's probability for class idx, handling Binary's compact
// 1-element shape (P(class=1)) as well as the full per-class case. dist must
// already be a distribution from Predict.
func (m *Model) ProbOf(dist []float64, idx int) float64 {
	if m.NumClass == 1 {
		if idx == 1 {
			return dist[0]
		}
		return 1 - dist[0]
	}
	if idx >= 0 && idx < len(dist) {
		return dist[idx]
	}
	return 0
}

// PredictBatch returns the probability vector for each row of X.
func (m *Model) PredictBatch(X [][]float64) [][]float64 {
	out := make([][]float64, len(X))
	for i, x := range X {
		out[i] = m.Predict(x)
	}
	return out
}

// PredictClassBatch returns the predicted class index for each row of X.
func (m *Model) PredictClassBatch(X [][]float64) []int {
	out := make([]int, len(X))
	for i, x := range X {
		out[i] = m.PredictClass(x)
	}
	return out
}

// PredictClass returns the most likely class index (0/1 for Binary).
func (m *Model) PredictClass(x []float64) int {
	if len(x) < m.NumFeature {
		return 0
	}
	if m.NumClass == 1 {
		// raw >= 0 is the class rule, here and in PredictClassProba, Sweep,
		// Flips and the counterfactuals. (ClassOf, which has only the
		// probability, tests P >= 0.5; just below 0 sigmoid rounds to 0.5.)
		if m.rawBinary(x) >= 0 {
			return 1
		}
		return 0
	}
	return argmax(m.rawScores(x))
}

// Importance returns each feature's total split gain across the ensemble — a
// global, interpretable ranking of what the model actually used.
func (m *Model) Importance() []float64 {
	imp := make([]float64, m.NumFeature)
	for _, round := range m.Rounds {
		for c := range round {
			for _, nd := range round[c].Nodes {
				if !nd.Leaf && nd.Feature < len(imp) {
					imp[nd.Feature] += nd.Gain
				}
			}
		}
	}
	return imp
}

// MaxNameBytes is the longest feature or class name Load takes, and the most
// the server's /train accepts: a name is repeated in every reply that names a
// feature or class, so an unbounded one multiplies a small request's reply.
// Save refuses a longer one, so no file is written that Load would refuse.
const MaxNameBytes = 1024

// checkNames refuses a feature or class name over MaxNameBytes.
func (m *Model) checkNames() error {
	for i, n := range m.FeatureNames {
		if len(n) > MaxNameBytes {
			return fmt.Errorf("grove: feature name %d is %d bytes; at most %d", i, len(n), MaxNameBytes)
		}
	}
	for i, n := range m.Classes {
		if len(n) > MaxNameBytes {
			return fmt.Errorf("grove: class name %d is %d bytes; at most %d", i, len(n), MaxNameBytes)
		}
	}
	return nil
}

// importanceOverflow returns the first feature whose importance is not finite,
// its split gains each finite but summing past the float64 range, or -1.
func (m *Model) importanceOverflow() int {
	for f, g := range m.Importance() {
		if math.IsNaN(g) || math.IsInf(g, 0) {
			return f
		}
	}
	return -1
}

// TreeCount reports the total number of trees in the ensemble.
func (m *Model) TreeCount() int { return len(m.Rounds) * m.NumClass }

// Save writes the model as indented JSON, so a retrain produces a readable
// git diff rather than one changed line. It stamps the content hash (see
// Sum) into the written copy; m itself is not modified. It refuses a model
// whose Version is below 1, which Load would refuse: it does not set one, as
// the hash must be the hash of what is written.
func (m *Model) Save(w io.Writer) error {
	c := *m
	if c.Version < baseVersion {
		return errVersion(c.Version)
	}
	if err := c.checkNames(); err != nil {
		return err
	}
	sum, err := c.Sum()
	if err != nil {
		return err
	}
	c.Hash = sum
	enc := json.NewEncoder(w)
	enc.SetIndent("", " ")
	return enc.Encode(&c)
}

// Sum returns the SHA-256 (hex) of the model's compact JSON encoding with the
// Hash field empty. It identifies the model's content: two models with the
// same Sum score every input identically. A model needs no Save to have one.
func (m *Model) Sum() (string, error) {
	c := *m
	c.Hash = ""
	b, err := json.Marshal(&c)
	if err != nil {
		return "", err
	}
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:]), nil
}

// SaveFile writes m to path, the file-based counterpart to Save for callers
// that don't already hold an io.Writer. The write is atomic: the model is
// encoded in memory, written to a temporary file beside path, and renamed
// over it, so a failure leaves any existing file at path untouched and a
// concurrent LoadFile sees the old model or the new one, never a partial
// file. An existing file keeps its permissions; a new one gets 0666 less the
// umask, as os.Create gives.
func (m *Model) SaveFile(path string) error {
	var buf bytes.Buffer
	if err := m.Save(&buf); err != nil {
		return err
	}
	f, err := createTemp(path)
	if err != nil {
		return err
	}
	if fi, serr := os.Stat(path); serr == nil {
		err = f.Chmod(fi.Mode().Perm())
	}
	if err == nil {
		_, err = f.Write(buf.Bytes())
	}
	if err == nil {
		err = f.Sync()
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err == nil {
		err = os.Rename(f.Name(), path)
	}
	if err != nil {
		os.Remove(f.Name())
		return err
	}
	return nil
}

// createTemp opens a new file beside path with a random name. Unlike
// os.CreateTemp, which uses 0600, it asks for 0666 so the umask decides.
func createTemp(path string) (*os.File, error) {
	for {
		name := filepath.Join(filepath.Dir(path), "."+filepath.Base(path)+".tmp"+strconv.FormatUint(rand.Uint64(), 36))
		f, err := os.OpenFile(name, os.O_RDWR|os.O_CREATE|os.O_EXCL, 0o666)
		if !errors.Is(err, fs.ErrExist) {
			return f, err
		}
	}
}

// LoadFile opens path and reads a model saved by Save/SaveFile, the
// file-based counterpart to Load.
func LoadFile(path string) (*Model, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return Load(f)
}

// Load reads and validates a model written by Save. A structurally unsound
// model (bad class counts, out-of-range features, non-forward child links) is
// rejected here so Predict can never panic on a corrupt or hostile file, as is
// a file with anything but white space after the model.
func Load(r io.Reader) (*Model, error) {
	var m Model
	dec := json.NewDecoder(r)
	if err := dec.Decode(&m); err != nil {
		return nil, err
	}
	// Only white space may follow the model: a second value, or bytes that
	// Decode never reads, mean the file is not what Save wrote.
	if err := dec.Decode(new(json.RawMessage)); !errors.Is(err, io.EOF) {
		return nil, errors.New("grove: model file has data after the model")
	}
	if err := m.validate(); err != nil {
		return nil, err
	}
	if m.Hash != "" {
		sum, err := m.Sum()
		if err != nil {
			return nil, err
		}
		if sum != m.Hash {
			return nil, fmt.Errorf("grove: model hash mismatch: file says %s, content is %s", m.Hash, sum)
		}
	}
	return &m, nil
}

// errVersion is the error for a version below baseVersion. No grove release
// wrote one (they wrote 1 or 2); a file with no version field reads as 0.
func errVersion(v int) error {
	return fmt.Errorf("grove: model version %d: missing or below %d", v, baseVersion)
}

// validate checks the invariants Predict relies on.
func (m *Model) validate() error {
	if m.Version < baseVersion {
		return errVersion(m.Version)
	}
	if m.Version > modelVersion {
		return fmt.Errorf("grove: model version %d newer than supported %d", m.Version, modelVersion)
	}
	switch m.Objective {
	case Binary, Multiclass, Regression:
	default:
		return fmt.Errorf("grove: unknown objective %q", m.Objective)
	}
	if m.NumClass < 1 {
		return fmt.Errorf("grove: num_class %d < 1", m.NumClass)
	}
	if m.NumClass > maxNumClass { // the most Fit takes
		return fmt.Errorf("grove: num_class %d above the maximum %d", m.NumClass, maxNumClass)
	}
	// as Fit makes them: one score for Binary and Regression, two or more for
	// Multiclass (a one-class multiclass model would be scored as Binary)
	if (m.Objective == Multiclass) != (m.NumClass >= 2) {
		return fmt.Errorf("grove: %s model with num_class %d", m.Objective, m.NumClass)
	}
	if len(m.Base) != m.NumClass {
		return fmt.Errorf("grove: base has %d scores, want num_class %d", len(m.Base), m.NumClass)
	}
	if m.NumFeature < 0 {
		return fmt.Errorf("grove: num_feature %d < 0", m.NumFeature)
	}
	if m.NumFeature > maxNumFeature {
		return fmt.Errorf("grove: num_feature %d above the maximum %d", m.NumFeature, maxNumFeature)
	}
	if err := m.checkNames(); err != nil {
		return err
	}
	if m.Ranges != nil && len(m.Ranges) != m.NumFeature {
		return fmt.Errorf("grove: ranges has %d entries, want num_feature %d", len(m.Ranges), m.NumFeature)
	}
	if err := m.validateConformal(); err != nil {
		return err
	}
	if m.Monotone != nil {
		if m.Objective == Multiclass {
			return errors.New("grove: a multiclass model with monotone constraints")
		}
		if len(m.Monotone) != m.NumFeature {
			return fmt.Errorf("grove: monotone has %d entries, want num_feature %d", len(m.Monotone), m.NumFeature)
		}
		for f, c := range m.Monotone {
			if c < -1 || c > 1 {
				return fmt.Errorf("grove: monotone constraint %d is %d", f, c)
			}
		}
	}
	for r, round := range m.Rounds {
		if len(round) != m.NumClass {
			return fmt.Errorf("grove: round %d has %d trees, want %d", r, len(round), m.NumClass)
		}
		for c := range round {
			if err := validateTree(round[c], m.NumFeature); err != nil {
				return fmt.Errorf("grove: round %d class %d: %w", r, c, err)
			}
			if err := monotoneTree(round[c], m.Monotone); err != nil {
				return fmt.Errorf("grove: round %d class %d: %w", r, c, err)
			}
		}
	}
	// Importance sums gains: finite ones can still overflow, and every reply
	// that carries it (info, /train) would fail to encode.
	if f := m.importanceOverflow(); f >= 0 {
		return fmt.Errorf("grove: the split gains on feature %d sum past the float64 range", f)
	}
	return nil
}

// monotoneTree checks that a tree keeps the constraints in mono: at each split
// on a feature with constraint +1, the largest leaf below the left child is
// at most the smallest below the right child (for -1, the smallest at least
// the largest). Then raising the feature, all else held, can only move a row
// to a leaf no lower (no higher), and the ensemble, a sum of such trees, keeps
// the constraint. The tree must already have passed validateTree, so children
// follow their parents and a reverse pass sees every child first.
func monotoneTree(t tree, mono []int) error {
	if mono == nil {
		return nil
	}
	lo := make([]float64, len(t.Nodes))
	hi := make([]float64, len(t.Nodes))
	for i := len(t.Nodes) - 1; i >= 0; i-- {
		n := t.Nodes[i]
		if n.Leaf {
			lo[i], hi[i] = n.Value, n.Value
			continue
		}
		lo[i], hi[i] = min(lo[n.Left], lo[n.Right]), max(hi[n.Left], hi[n.Right])
		switch c := mono[n.Feature]; {
		case c > 0 && hi[n.Left] > lo[n.Right], c < 0 && lo[n.Left] < hi[n.Right]:
			return fmt.Errorf("node %d splits feature %d against its monotone constraint %+d", i, n.Feature, c)
		}
	}
	return nil
}

// validateTree confirms a tree is finite and forward-linked (children are
// appended after their parent during growth, so every child index is > its
// parent), that no node has two parents (the walks that visit both branches,
// SHAP and the counterfactual bound, would take time exponential in depth on
// a shared child), and that feature references are in range.
func validateTree(t tree, numFeature int) error {
	if len(t.Nodes) == 0 {
		return errors.New("empty tree")
	}
	parent := make([]bool, len(t.Nodes))
	for i, n := range t.Nodes {
		if n.Leaf {
			continue
		}
		if n.Feature < 0 || n.Feature >= numFeature {
			return fmt.Errorf("node %d feature %d out of range [0,%d)", i, n.Feature, numFeature)
		}
		if n.Left <= i || n.Left >= len(t.Nodes) || n.Right <= i || n.Right >= len(t.Nodes) {
			return fmt.Errorf("node %d has invalid child links l=%d r=%d (nodes=%d)", i, n.Left, n.Right, len(t.Nodes))
		}
		if n.Left == n.Right || parent[n.Left] || parent[n.Right] {
			return fmt.Errorf("node %d shares a child with another link (l=%d r=%d): not a tree", i, n.Left, n.Right)
		}
		parent[n.Left], parent[n.Right] = true, true
	}
	return nil
}
