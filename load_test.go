package grove

import (
	"bytes"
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
