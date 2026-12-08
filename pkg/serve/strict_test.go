package serve

import (
	"encoding/json"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// reject posts raw to path and wants a 400 whose error contains want.
func reject(t *testing.T, h http.Handler, path, raw, want string) {
	t.Helper()
	w := sendHdr(t, h, "POST", path, "", nil, raw)
	var out struct{ Error string }
	_ = json.Unmarshal(w.Body.Bytes(), &out)
	if w.Code != http.StatusBadRequest || !strings.Contains(out.Error, want) {
		t.Errorf("POST %s %s: %d %s, want 400 containing %q", path, raw, w.Code, w.Body, want)
	}
}

// A body with a field the request does not have, or anything after the JSON
// value, is a 400: a misspelt field must not be silently dropped.
func TestStrictDecoding(t *testing.T) {
	X, y := trainData(100)
	h := New(t.TempDir()).Handler()
	if w, out := hreq(t, h, "POST", "/train", TrainRequest{Params: grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 3}, Features: X, Labels: y}); w.Code != 200 {
		t.Fatalf("train: %d %v", w.Code, out)
	}
	reject(t, h, "/predict", `{"features":[[1,2,3]],"asses":true}`, `unknown field "asses"`)
	reject(t, h, "/why", `{"features":[[1,2,3]],"metod":"saabas"}`, `unknown field "metod"`)
	reject(t, h, "/sweep", `{"row":[1,2,3],"feature":0,"feature_nam":"x"}`, `unknown field "feature_nam"`)
	reject(t, h, "/tune", `{"features":[[1,2,3]],"labels":[0],"metrics":"f1"}`, `unknown field "metrics"`)
	reject(t, h, "/counterfactual", `{"row":[1,2,3],"rules":{"f0":{"fixd":true}}}`, `unknown field "fixd"`)
	reject(t, h, "/train", `{"params":{"Rounnds":5},"features":[[1,2]],"labels":[0]}`, `unknown field "Rounnds"`)
	reject(t, h, "/predict", `{"features":[[1,2,3]]} {"features":[[1,2,3]]}`, "after the JSON")
	reject(t, h, "/predict", `{"features":[[1,2,3]]} x`, "after the JSON")
	reject(t, h, "/predict", `{"features":[[1,2,3]]}}`, "after the JSON")

	// white space after the value is not data
	if w := sendHdr(t, h, "POST", "/predict", "", nil, "{\"features\":[[1,2,3]]} \n\t\n"); w.Code != 200 {
		t.Errorf("trailing white space: %d %s, want 200", w.Code, w.Body)
	}
	// a field name matches ignoring case, as encoding/json does
	if w := sendHdr(t, h, "POST", "/train", "", nil, `{"params":{"rounds":2,"objective":"multiclass","numclass":3},"features":[[1,2,3],[3,2,1],[2,2,2]],"labels":[0,1,2]}`); w.Code != 200 {
		t.Errorf("case-insensitive params: %d %s, want 200", w.Code, w.Body)
	}
}

// The wire types still decode under strict decoding: null in Matrix, Row and
// the refusal of null in Labels, Weights, Groups and Constraints.
func TestStrictDecodingWireTypes(t *testing.T) {
	h := New(t.TempDir()).Handler()
	X, y := trainData(200)
	groups, weights := make([]int, len(X)), make([]float64, len(X))
	for i := range groups {
		groups[i], weights[i] = i/4, 1
	}
	X[3][1] = math.NaN() // a missing value, written null
	if code, b := send(t, h, "/train", map[string]any{
		"params":   grove.Params{Objective: grove.Regression, Rounds: 5, MaxDepth: 3, EarlyStop: 2, ValFraction: 0.2},
		"features": rows(X), "labels": y, "groups": groups, "weights": weights, "monotone": []int{1, 0, 0},
		"feature_names": []string{"a", "b", "c"},
	}); code != 200 {
		t.Fatalf("train: %d %s", code, b)
	}
	for _, raw := range []string{
		`{"features":[[1,null,3]],"set":false}`,
		`{"row":[null,2,3],"feature":1}`,
	} {
		path := "/predict"
		if strings.HasPrefix(raw, `{"row"`) {
			path = "/sweep"
		}
		if w := sendHdr(t, h, "POST", path, "", nil, raw); w.Code != 200 {
			t.Errorf("%s %s: %d %s, want 200", path, raw, w.Code, w.Body)
		}
	}
	for _, c := range []struct{ raw, want string }{
		{`{"features":[[1,2,3]],"labels":[null]}`, "null"}, // via /tune: Labels refuses null
		{`{"params":{"Rounds":2},"features":[[1,2],[3,4]],"labels":[0,1],"weights":[1,null]}`, "null"},
		{`{"params":{"Rounds":2},"features":[[1,2],[3,4]],"labels":[0,1],"groups":[1,null]}`, "null"},
		{`{"params":{"Rounds":2},"features":[[1,2],[3,4]],"labels":[0,1],"monotone":[1,null]}`, "null"},
	} {
		path := "/train"
		if strings.HasPrefix(c.raw, `{"features"`) {
			path = "/tune"
		}
		reject(t, h, path, c.raw, c.want)
	}
}

// The request bodies the docs show decode: every inline curl body in
// docs/howto.md and the README of each walkthrough, and the documented field
// names of every endpoint. A "..." the docs use to stand for more rows is
// trimmed, and the model need not exist: a body is fine if it gets past
// decoding, whatever the endpoint then says.
func TestDocumentedBodiesDecode(t *testing.T) {
	h := New(t.TempDir()).Handler()
	pass := func(src, path, body string) {
		t.Helper()
		w := sendHdr(t, h, "POST", path, "", nil, body)
		if msg := w.Body.String(); w.Code == 400 && (strings.Contains(msg, "unknown field") || strings.Contains(msg, "after the JSON") || strings.Contains(msg, "invalid character") || strings.Contains(msg, "cannot unmarshal")) {
			t.Errorf("%s: POST %s %s: %d %s", src, path, body, w.Code, msg)
		}
	}
	cmd := regexp.MustCompile(`(?s)curl[^\n']*?127\.0\.0\.1:8080(/[a-z]+)[^\n']*? -d '(.*?)'`)
	elided := regexp.MustCompile(`\[\.\.\.[^\]]*\]`)
	n := 0
	for _, f := range []string{"docs/howto.md", "example/data/phishing/README.md", "example/data/latency/README.md"} {
		b, err := os.ReadFile(filepath.Join("..", "..", f))
		if err != nil {
			t.Fatal(err)
		}
		for _, m := range cmd.FindAllStringSubmatch(string(b), -1) {
			body := elided.ReplaceAllString(m[2], `[]`)
			body = strings.ReplaceAll(body, ", ...", "")
			pass(f, m[1], body)
			n++
		}
	}
	if n < 15 {
		t.Errorf("found only %d curl bodies in the docs; the pattern no longer matches them", n)
	}
	// the /train body shown in example/data/README.md
	b, err := os.ReadFile(filepath.Join("..", "..", "example", "data", "README.md"))
	if err != nil {
		t.Fatal(err)
	}
	if m := regexp.MustCompile("(?s)```json\n(.*?)```").FindSubmatch(b); m == nil {
		t.Error("no JSON block in example/data/README.md")
	} else {
		pass("example/data/README.md", "/train", string(m[1]))
	}
	// the JSON file bodies of the latency walkthrough, and the ones it builds with jq
	lat := filepath.Join("..", "..", "example", "data", "latency")
	for file, path := range map[string]string{"train.json": "/train", "calib.json": "/calibrate", "test.json": "/coverage", "rows.json": "/predict"} {
		b, err := os.ReadFile(filepath.Join(lat, file))
		if err != nil {
			t.Fatal(err)
		}
		pass("latency/"+file, path, string(b))
	}
	// every documented field of each endpoint (docs/userguide.md)
	for path, body := range map[string]string{
		"/train":          `{"params":{"Objective":"binary","Rounds":2,"MaxDepth":2},"features":[[1,2]],"labels":[0],"groups":[1],"weights":[1],"monotone":[0,0],"feature_names":["a","b"],"classes":["x","y"],"save":"m"}`,
		"/predict":        `{"features":[[1,2]],"assess":true,"set":true}`,
		"/why":            `{"features":[[1,2]],"method":"shap","margin":0}`,
		"/sweep":          `{"row":[1,2],"feature":0,"feature_name":"a","cut":0.5}`,
		"/counterfactual": `{"row":[1,2],"target":1,"target_label":"y","max_features":2,"n":5,"rules":{"a":{"fixed":true,"dir":"up","min":0,"max":9,"weight":2}},"any_status":true,"max_eval":1000,"margin":0}`,
		"/tune":           `{"features":[[1,2]],"labels":[0],"metric":"f1","fp_cost":1,"fn_cost":1,"min_precision":0.5,"bins":10}`,
		"/calibrate":      `{"features":[[1,2]],"labels":[0],"alpha":0.1,"mode":"class","save":"m"}`,
		"/coverage":       `{"features":[[1,2]],"labels":[0]}`,
	} {
		pass("userguide", path, body)
	}
}
