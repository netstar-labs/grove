package grove

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"strings"
	"testing"
)

// minimalModel is a model file with no trees; the tests append to it.
const minimalModel = `{"version":1,"objective":"regression","num_class":1,"num_feature":1,"base":[0],"learning_rate":0.1,"rounds":[]}`

// TestLoadTrailingData checks that Load takes a file that is a model and
// nothing else: JSON white space may follow it (Save ends with a newline), but
// a second value or stray bytes may not.
func TestLoadTrailingData(t *testing.T) {
	const want = "grove: model file has data after the model"
	for _, c := range []struct {
		name, tail string
		refuse     bool
	}{
		{"nothing", "", false},
		{"newline", "\n", false},
		{"crlf", "\r\n", false},
		{"spaces", "   ", false},
		{"tabs", "\t\t", false},
		{"mixed", " \t\r\n\n", false},
		{"empty object", "{}", true},
		{"second model", minimalModel, true},
		{"garbage", "xyz", true},
		{"close brace", "}", true},
		{"close bracket", "]", true},
		{"null", "null", true},
		{"nul byte", "\x00", true},
		{"number", "1", true},
		{"newline then value", "\n{}", true},
		{"newline then garbage", "\nxyz", true},
	} {
		t.Run(c.name, func(t *testing.T) {
			m, err := Load(strings.NewReader(minimalModel + c.tail))
			switch {
			case c.refuse && (err == nil || err.Error() != want):
				t.Errorf("Load: err %v, want %q", err, want)
			case !c.refuse && err != nil:
				t.Errorf("Load: %v", err)
			case !c.refuse && m == nil:
				t.Error("Load: nil model without an error")
			}
		})
	}
}

// TestLoadVersion checks that a file must say which format it is: every
// released writer wrote version 1 or 2, so a missing, null, zero or negative
// version is not a model grove wrote.
func TestLoadVersion(t *testing.T) {
	const rest = `"objective":"regression","num_class":1,"num_feature":1,"base":[0],"learning_rate":0.1,"rounds":[]}`
	for _, c := range []struct {
		name, head string
		want       string // the error, or "" if the file loads
	}{
		{"missing", `{`, "grove: model version 0: missing or below 1"},
		{"null", `{"version":null,`, "grove: model version 0: missing or below 1"},
		{"zero", `{"version":0,`, "grove: model version 0: missing or below 1"},
		{"negative", `{"version":-1,`, "grove: model version -1: missing or below 1"},
		{"one", `{"version":1,`, ""},
		{"two", `{"version":2,`, ""},
		{"three", `{"version":3,`, "grove: model version 3 newer than supported 2"},
	} {
		t.Run(c.name, func(t *testing.T) {
			_, err := Load(strings.NewReader(c.head + rest))
			switch {
			case c.want == "" && err != nil:
				t.Errorf("Load: %v", err)
			case c.want != "" && (err == nil || err.Error() != c.want):
				t.Errorf("Load: err %v, want %q", err, c.want)
			}
		})
	}
}

// TestSaveRefusesVersionBelowOne checks that Save does not write a model Load
// would refuse. It does not stamp a version in: the hash it writes must be
// the hash of the model as written.
func TestSaveRefusesVersionBelowOne(t *testing.T) {
	m := &Model{Objective: Regression, NumClass: 1, NumFeature: 1, Base: []float64{0}}
	for _, v := range []int{0, -1} {
		m.Version = v
		var buf bytes.Buffer
		err := m.Save(&buf)
		if err == nil || buf.Len() != 0 {
			t.Errorf("Version %d: Save err %v, wrote %d bytes; want an error and no bytes", v, err, buf.Len())
		}
		if m.Version != v {
			t.Errorf("Version %d: Save changed it to %d", v, m.Version)
		}
	}
	m.Version = baseVersion
	var buf bytes.Buffer
	if err := m.Save(&buf); err != nil {
		t.Fatalf("Version %d: Save: %v", baseVersion, err)
	}
	if _, err := Load(&buf); err != nil {
		t.Errorf("Load of what Save wrote: %v", err)
	}
}

// TestNumFeatureBound checks that num_feature has an upper bound, so a short
// file cannot make Importance, SHAP or the counterfactuals allocate a slice
// per feature of any size: a 2^62 header used to load and then panic in
// Importance (makeslice: len out of range).
func TestNumFeatureBound(t *testing.T) {
	file := func(n string) string {
		return `{"version":1,"objective":"regression","num_class":1,"num_feature":` + n + `,"base":[0],"rounds":[]}`
	}
	huge := file("4611686018427387904") // 2^62
	if len(huge) > 300 {
		t.Fatalf("the file is %d bytes, want a short one", len(huge))
	}
	_, err := Load(strings.NewReader(huge))
	if want := "grove: num_feature 4611686018427387904 above the maximum 16777216"; err == nil || err.Error() != want {
		t.Errorf("num_feature 2^62: err %v, want %q", err, want)
	}
	if _, err := Load(strings.NewReader(file("16777217"))); err == nil {
		t.Error("num_feature 2^24+1 loaded")
	}
	// the bound itself is allowed; Importance is not called, as it would
	// allocate 128 MB
	if m, err := Load(strings.NewReader(file("16777216"))); err != nil || m.NumFeature != maxNumFeature {
		t.Errorf("num_feature 2^24: %v", err)
	}
}

// TestFitNumFeatureBound checks that Fit and FitWith refuse more features
// than Load takes, so Save never writes a file Load refuses. The row is
// zero-filled and never read, so its pages are not touched.
func TestFitNumFeatureBound(t *testing.T) {
	X := [][]float64{make([]float64, maxNumFeature+1)}
	y := []float64{0}
	if _, err := Fit(X, y, Params{Objective: Regression}); err == nil || !strings.Contains(err.Error(), "above the maximum") {
		t.Errorf("Fit: err %v, want a refusal naming the maximum", err)
	}
	if _, err := FitWith(X, y, Options{Params: Params{Objective: Regression}}); err == nil || !strings.Contains(err.Error(), "above the maximum") {
		t.Errorf("FitWith: err %v, want a refusal naming the maximum", err)
	}
}

// nonFiniteModel is a one-split regression model that Load accepts: a root on
// feature 0 at 0.5 with two leaves, repeated for each of rounds rounds.
func nonFiniteModel(t *testing.T, rounds int, lv, rv, lc, rc string) *Model {
	t.Helper()
	tr := `[{"nodes":[{"f":0,"t":0.5,"l":1,"r":2},{"leaf":true,"v":` + lv + `,"c":` + lc + `},{"leaf":true,"v":` + rv + `,"c":` + rc + `}]}]`
	rs := strings.Repeat(","+tr, rounds)[1:]
	m, err := Load(strings.NewReader(`{"version":1,"objective":"regression","num_class":1,"num_feature":1,"base":[0],"learning_rate":1,"rounds":[` + rs + `]}`))
	if err != nil {
		t.Fatalf("Load refused the crafted model: %v", err)
	}
	return m
}

// TestNonFiniteExplanation checks that SHAP and Explain return ErrNonFinite
// when the explanation holds a NaN or an infinity, which json.Marshal then
// cannot write (serve's /why answered 500 "unsupported value: NaN"). Each
// model is one Load accepts.
func TestNonFiniteExplanation(t *testing.T) {
	for _, c := range []struct {
		name           string
		rounds         int
		lv, rv, lc, rc string
		x              float64
		explainFails   bool // Explain too; else only SHAP
	}{
		// the covers sum to +Inf, and Inf/Inf is NaN in Bias and Delta
		{"covers overflow", 1, "1", "2", "1e308", "1e308", 0, true},
		// the cover-weighted leaves sum past the largest float: Bias is +Inf
		{"leaves overflow in the bias", 1, "1.7e308", "1.7e308", "1", "1", 0, true},
		// two trees of 1.7e308 add to an infinite raw score
		{"leaves overflow in the raw score", 2, "1.7e308", "-1.7e308", "1", "1", 0, true},
		// the left share of the cover underflows to 0, and SHAP divides by it
		{"cover ratio underflows", 1, "1", "2", "1e-300", "1e300", 1, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			m := nonFiniteModel(t, c.rounds, c.lv, c.rv, c.lc, c.rc)
			x := []float64{c.x}
			if e, err := m.SHAP(x, 0); !errors.Is(err, ErrNonFinite) || e != nil {
				t.Errorf("SHAP: %+v, %v; want nil and ErrNonFinite", e, err)
			}
			e, err := m.Explain(x, 0)
			if c.explainFails && (!errors.Is(err, ErrNonFinite) || e != nil) {
				t.Errorf("Explain: %+v, %v; want nil and ErrNonFinite", e, err)
			}
			if !c.explainFails && err != nil {
				t.Errorf("Explain: %v; its output is finite here", err)
			}
		})
	}
}

// num_class sizes what /why and /sweep reply with, so Load takes no more than
// Fit does: maxNumClass. A model at the bound loads; one class more does not.
func TestLoadNumClassBound(t *testing.T) {
	file := func(k int) string {
		return fmt.Sprintf(`{"version":1,"objective":"multiclass","num_class":%d,"num_feature":1,"base":[%s0],"learning_rate":0.1,"rounds":[]}`,
			k, strings.Repeat("0,", k-1))
	}
	if _, err := Load(strings.NewReader(file(maxNumClass))); err != nil {
		t.Errorf("num_class %d: %v", maxNumClass, err)
	}
	_, err := Load(strings.NewReader(file(maxNumClass + 1)))
	if want := fmt.Sprintf("num_class %d above the maximum %d", maxNumClass+1, maxNumClass); err == nil || !strings.Contains(err.Error(), want) {
		t.Errorf("num_class %d: err %v, want %q", maxNumClass+1, err, want)
	}
}

// Importance adds each feature's gains, and every reply that carries it is
// JSON, so Load refuses a model whose gains are each finite but sum past the
// float range: it would otherwise load, and then fail to encode its own info.
func TestLoadRefusesOverflowingImportance(t *testing.T) {
	const head = `{"version":1,"objective":"regression","num_class":1,"num_feature":2,"base":[0],"learning_rate":0.1,"rounds":[[{"nodes":[`
	leaf := `{"leaf":true,"v":1}`
	two := func(f2 string) string { // the root splits feature 0, its left child feature f2
		return head + `{"f":0,"t":0.5,"l":1,"r":2,"g":1e308},{"f":` + f2 + `,"t":0.5,"l":3,"r":4,"g":1e308},` + leaf + `,` + leaf + `,` + leaf + `]}]]}`
	}
	if _, err := Load(strings.NewReader(two("1"))); err != nil { // two features, one gain each
		t.Errorf("1e308 on two features: %v", err)
	}
	_, err := Load(strings.NewReader(two("0")))
	if err == nil || !strings.Contains(err.Error(), "split gains on feature 0 sum past the float64 range") {
		t.Errorf("1e308 twice on one feature: err %v, want a refusal", err)
	}
}

// Fit writes only what Load takes: a fit whose finite gains sum past the float
// range is refused, as one whose gain overflows is. Labels of 1e154 grow two
// roots of about 1e308 on the one feature; 1e153 is ordinary.
func TestFitRefusesOverflowingImportance(t *testing.T) {
	X := [][]float64{{0}, {1}, {2}, {3}}
	fit := func(a float64) (*Model, error) {
		return Fit(X, []float64{-a, a, -a, a}, Params{Objective: Regression, Rounds: 6, MaxDepth: 2, LearningRate: 1, Lambda: -1, MinChildWeight: 0.5})
	}
	m, err := fit(1e153)
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := m.Save(&buf); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(&buf); err != nil {
		t.Errorf("a fit's own file: %v", err)
	}
	if _, err := fit(1e154); err == nil || !strings.Contains(err.Error(), "overflowed") {
		t.Errorf("labels 1e154: err %v, want the overflow refusal", err)
	}
}

// A name comes back in every reply that names a feature or a class, so Load
// takes none over MaxNameBytes, and Save writes none Load would refuse.
func TestNameLength(t *testing.T) {
	const head = `{"version":1,"objective":"regression","num_class":1,"num_feature":1,"base":[0],"learning_rate":0.1,"rounds":[],`
	for _, field := range []string{"feature_names", "classes"} {
		file := func(n int) string { return head + `"` + field + `":["` + strings.Repeat("x", n) + `"]}` }
		if _, err := Load(strings.NewReader(file(MaxNameBytes))); err != nil {
			t.Errorf("%s: a name of %d bytes: %v", field, MaxNameBytes, err)
		}
		if _, err := Load(strings.NewReader(file(MaxNameBytes + 1))); err == nil || !strings.Contains(err.Error(), "at most 1024") {
			t.Errorf("%s: a name of %d bytes: err %v, want a refusal", field, MaxNameBytes+1, err)
		}
	}
	m, err := Load(strings.NewReader(minimalModel))
	if err != nil {
		t.Fatal(err)
	}
	m.FeatureNames = []string{strings.Repeat("é", MaxNameBytes/2+1)} // bytes, not characters
	if err := m.Save(io.Discard); err == nil || !strings.Contains(err.Error(), "feature name 0 is 1026 bytes") {
		t.Errorf("Save with a long name: err %v, want a refusal", err)
	}
	m.FeatureNames = []string{strings.Repeat("é", MaxNameBytes/2)}
	if err := m.Save(io.Discard); err != nil {
		t.Errorf("Save with a name of %d bytes: %v", MaxNameBytes, err)
	}
}
