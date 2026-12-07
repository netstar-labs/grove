package grove

import (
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
