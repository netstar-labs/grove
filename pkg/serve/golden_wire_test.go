package serve

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"
)

// The HTTP replies below are the wire format: what every client of /predict,
// /load, /model and the error replies parses. The bytes were produced by
// running the handler and pasted; none is written by hand. The model is
// testdata/tiny-regression.json, a Regression model whose output is a sum of
// leaves exact in binary, so the reply bytes are the same on every platform.
// testdata/tiny-binary.json was fitted by grove 0.6.0 and is used only for the
// key sets of the routes whose numbers come from float arithmetic.
//
// A failure means a reply a client parses changed shape. Do NOT re-record a
// golden to make the test pass: a renamed or removed field breaks every client
// of the route, so add a field beside the old one and keep the old one.
const wireWhy = "the HTTP reply a client parses changed. Do not re-record this golden to make the test pass: a renamed or removed field breaks every client of the route; add a field beside the old one"

const wireFeatures16 = `[[0.0,0.0],[0.0625,1.25],[0.125,2.5],[0.1875,3.75],[0.25,1.0],[0.3125,2.25],[0.375,3.5],[0.4375,0.75],[0.5,2.0],[0.5625,3.25],[0.625,0.5],[0.6875,1.75],[0.75,3.0],[0.8125,0.25],[0.875,1.5],[0.9375,2.75]]`
const wireLabels16 = `[0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1]`

type wireCase struct {
	name, method, path, body string
	code                     int
	want                     string // the exact reply body; "" means check the key sets (keys) instead
	keys                     string // the sorted key set of each nesting level of the reply
}

// wireCases run in order against one server: a case may rely on the model an
// earlier one made current.
var wireCases = []wireCase{
	{name: "model before any load", code: 409,
		want:   "{\"error\":\"serve: no model loaded\"}\n",
		method: "GET", path: "/model"},
	{name: "load a name with no file", code: 404,
		want:   "{\"error\":\"model \\\"nope\\\": no such file or directory\"}\n",
		method: "POST", path: "/load?name=nope"},
	{name: "load", code: 200,
		want:   "{\"objective\":\"regression\",\"num_class\":1,\"num_feature\":2,\"trees\":2,\"feature_names\":[\"a\",\"b\"],\"importance\":[4,2],\"hash\":\"4a53ebd7b41817d8d955565de78856328291a732c55c05984d1a03c7fc88020a\",\"ranges\":[{\"lo\":0,\"hi\":1,\"seen\":8,\"missing\":0},{\"lo\":0,\"hi\":3,\"seen\":8,\"missing\":0}]}\n",
		method: "POST", path: "/load?name=tiny-regression"},
	{name: "model", code: 200,
		want:   "{\"objective\":\"regression\",\"num_class\":1,\"num_feature\":2,\"trees\":2,\"feature_names\":[\"a\",\"b\"],\"importance\":[4,2],\"hash\":\"4a53ebd7b41817d8d955565de78856328291a732c55c05984d1a03c7fc88020a\",\"ranges\":[{\"lo\":0,\"hi\":1,\"seen\":8,\"missing\":0},{\"lo\":0,\"hi\":3,\"seen\":8,\"missing\":0}]}\n",
		method: "GET", path: "/model"},
	{name: "predict with assess", code: 200,
		want:   "{\"values\":[0.625,1.375,1.125,1.125],\"status\":[\"determined\",\"determined\",\"unresolved\",\"outsideScope\"],\"hash\":\"4a53ebd7b41817d8d955565de78856328291a732c55c05984d1a03c7fc88020a\"}\n",
		method: "POST", path: "/predict",
		body: `{"features":[[0.25,1],[0.75,3],[null,1],[2,1]],"assess":true}`},
	{name: "predict set on an uncalibrated model", code: 409,
		want:   "{\"error\":\"grove: model is not calibrated; run Calibrate on held-out labelled rows\"}\n",
		method: "POST", path: "/predict",
		body: `{"features":[[0.25,1]],"set":true}`},
	{name: "unknown field", code: 400,
		want:   "{\"error\":\"json: unknown field \\\"bogus\\\"\"}\n",
		method: "POST", path: "/predict",
		body: `{"features":[[0.25,1]],"bogus":1}`},
	{name: "save with a path in the name", code: 400,
		want:   "{\"error\":\"serve: invalid model name \\\"../x\\\"\"}\n",
		method: "POST", path: "/save?name=../x"},

	{name: "load binary", code: 200,
		keys: `$: classes feature_names hash importance num_class num_feature objective provenance ranges trees
$.provenance: data_hash params rows train_rows
$.provenance.params: EarlyStop Gamma Lambda LearningRate MaxBins MaxDepth MinChildWeight NumClass Objective Rounds Seed Subsample ValFraction
$.ranges[]: hi lo missing seen
`,
		method: "POST", path: "/load?name=tiny-binary"},
	{name: "predict binary", code: 200,
		keys: `$: classes hash labels probabilities status
`,
		method: "POST", path: "/predict",
		body: `{"features":[[0.25,1],[0.75,3],[null,1]],"assess":true}`},
	{name: "why", code: 200,
		keys: `$: hash rows
$.rows[]: class explanation flips issues label probabilities status
$.rows[].explanation: bias class contribs method raw
$.rows[].explanation.contribs[]: delta feature name value
$.rows[].flips[]: distance down feature fills missing missing_label name up value
$.rows[].flips[].down: hi label lo score to
$.rows[].flips[].fills[]: hi label lo score to
$.rows[].flips[].up: hi label lo score to
$.rows[].issues[]: feature name reason status value
`,
		method: "POST", path: "/why", body: `{"features":[[0.25,1],[0.75,3],[null,1]]}`},
	{name: "sweep", code: 200,
		keys: `$: current feature hash name regimes value
$.regimes[]: class hi label lo missing raw score
`,
		method: "POST", path: "/sweep", body: `{"row":[0.25,1],"feature":0}`},
	{name: "tune", code: 200,
		keys: `$: at_half best brier calibration hash overlap
$.at_half: accuracy f1 fn fp fpr precision recall tn tp
$.best: confusion cut cut_exact margin margin_hi margin_lo metric ties value
$.best.confusion: accuracy f1 fn fp fpr precision recall tn tp
$.calibration[]: hi lo mean_pred n observed
$.overlap: exact found fraction rows same_data sampled
`,
		method: "POST", path: "/tune", body: `{"features":` + wireFeatures16 + `,"labels":` + wireLabels16 + `}`},
	{name: "counterfactual", code: 200,
		keys: `$: class complete evaluated found hash label
$.found[]: changes class cost label score status
$.found[].changes[]: feature from hi lo name to
`,
		method: "POST", path: "/counterfactual", body: `{"row":[0.25,1],"target":1}`},
	{name: "calibrate", code: 200,
		keys: `$: calibration hash min_rows overlap previous_hash
$.calibration: alpha data_hash mode rows thresholds
$.calibration.thresholds[]: n q
$.overlap: exact found fraction rows same_data sampled
`,
		method: "POST", path: "/calibrate",
		body: `{"features":` + wireFeatures16 + `,"labels":` + wireLabels16 + `,"alpha":0.25}`},
	{name: "predict binary with set", code: 200,
		keys: `$: classes hash labels probabilities set_labels sets status
`,
		method: "POST", path: "/predict",
		body: `{"features":[[0.25,1],[0.75,3]],"assess":true,"set":true}`},
	{name: "coverage", code: 200,
		keys: `$: alpha calibration_rows coverage covered empty hash mean_size mode multi overlap per_class rows single single_correct
$.overlap: exact found fraction rows same_data sampled
$.per_class[]: alone class coverage covered label right rows
`,
		method: "POST", path: "/coverage", body: `{"features":` + wireFeatures16 + `,"labels":` + wireLabels16 + `}`},
	{name: "train", code: 200,
		keys: `$: classes hash importance num_class objective saved trees
`,
		method: "POST", path: "/train",
		body: `{"params":{"Objective":"binary","Rounds":2,"MaxDepth":2},"features":` + wireFeatures16 + `,"labels":` + wireLabels16 + `,"classes":["no","yes"],"save":"trained"}`},
}

// keySets lists, for each nesting level of a JSON reply, the sorted union of
// the object keys found there; the elements of an array share one level. The
// numbers are left out: they come from float arithmetic and differ by
// platform, the names do not.
func keySets(t *testing.T, body string) string {
	t.Helper()
	var v any
	if err := json.Unmarshal([]byte(body), &v); err != nil {
		t.Fatalf("reply is not JSON: %v\n%s", err, body)
	}
	sets := map[string]map[string]bool{}
	var walk func(v any, path string)
	walk = func(v any, path string) {
		switch v := v.(type) {
		case map[string]any:
			if sets[path] == nil {
				sets[path] = map[string]bool{}
			}
			for k, c := range v {
				sets[path][k] = true
				walk(c, path+"."+k)
			}
		case []any:
			for _, c := range v {
				walk(c, path+"[]")
			}
		}
	}
	walk(v, "$")
	var paths []string
	for p := range sets {
		paths = append(paths, p)
	}
	sort.Strings(paths)
	var b strings.Builder
	for _, p := range paths {
		var ks []string
		for k := range sets[p] {
			ks = append(ks, k)
		}
		slices.Sort(ks)
		fmt.Fprintf(&b, "%s: %s\n", p, strings.Join(ks, " "))
	}
	return b.String()
}

func wireServer(t *testing.T) http.Handler {
	t.Helper()
	dir := t.TempDir()
	for _, f := range []string{"tiny-regression.json", "tiny-binary.json"} {
		b, err := os.ReadFile(filepath.Join("testdata", f))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, f), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return New(dir).Handler()
}

// wireRun runs the cases in order and calls check with each reply.
func wireRun(t *testing.T, check func(c wireCase, code int, body string)) {
	h := wireServer(t)
	for _, c := range wireCases {
		r := httptest.NewRequest(c.method, c.path, strings.NewReader(c.body))
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		check(c, w.Code, w.Body.String())
	}
}

func TestWireGolden(t *testing.T) {
	wireRun(t, func(c wireCase, code int, body string) {
		if code != c.code {
			t.Errorf("%s: status %d, want %d (%s)\n%s", c.name, code, c.code, wireWhy, body)
		}
		if c.want != "" {
			if body != c.want {
				t.Errorf("%s: reply differs from the golden (%s):\n got: %s\nwant: %s", c.name, wireWhy, body, c.want)
			}
			return
		}
		if got := keySets(t, body); got != c.keys {
			t.Errorf("%s: the reply's keys differ from the golden (%s):\n got:\n%s\nwant:\n%s", c.name, wireWhy, got, c.keys)
		}
	})
}
