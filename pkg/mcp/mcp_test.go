package mcp

import (
	"bytes"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
	"github.com/netstar-labs/grove/pkg/serve"
)

func req(id int, method string, params any) string {
	m := map[string]any{"jsonrpc": "2.0", "id": id, "method": method}
	if params != nil {
		m["params"] = params
	}
	b, _ := json.Marshal(m)
	return string(b)
}

func TestMCPFlow(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	const n = 800
	X := make([][]float64, n)
	y := make([]float64, n)
	for i := range X {
		x := []float64{rng.Float64(), rng.Float64()}
		lbl := 0.0
		if x[0] > 0.5 {
			lbl = 1
		}
		X[i], y[i] = x, lbl
	}

	stream := strings.Join([]string{
		req(1, "initialize", nil),
		req(2, "tools/list", nil),
		req(3, "tools/call", map[string]any{
			"name": "grove_train",
			"arguments": map[string]any{
				"params":   map[string]any{"Objective": "binary", "Rounds": 40, "MaxDepth": 3},
				"features": X, "labels": y, "save": "m",
			},
		}),
		req(4, "tools/call", map[string]any{
			"name":      "grove_predict",
			"arguments": map[string]any{"features": [][]float64{{0.9, 0.5}, {0.1, 0.5}}},
		}),
	}, "\n")

	var out bytes.Buffer
	if err := New(t.TempDir()).Serve(strings.NewReader(stream), &out); err != nil {
		t.Fatal(err)
	}

	dec := json.NewDecoder(&out)
	var resps []rpcResp
	for dec.More() {
		var r rpcResp
		if err := dec.Decode(&r); err != nil {
			t.Fatal(err)
		}
		resps = append(resps, r)
	}
	if len(resps) != 4 {
		t.Fatalf("got %d responses, want 4", len(resps))
	}

	// initialize
	if m, _ := resps[0].Result.(map[string]any); m["protocolVersion"] == nil {
		t.Errorf("initialize missing protocolVersion: %v", resps[0].Result)
	}
	// tools/list — 11 tools
	if m, _ := resps[1].Result.(map[string]any); len(m["tools"].([]any)) != 11 {
		t.Errorf("tools/list = %v", resps[1].Result)
	}
	// train — content text mentions trees
	if txt := toolResultText(t, resps[2]); !strings.Contains(txt, `"trees"`) {
		t.Errorf("train result: %s", txt)
	}
	// predict — high x0 → class 1, low x0 → class 0
	txt := toolResultText(t, resps[3])
	if !strings.Contains(txt, `"classes":[1,0]`) {
		t.Errorf("predict result: %s", txt)
	}
}

// grove_load's own advertised schema is an object {"name": "..."}, same shape
// as grove_save's — a well-formed call following that schema must succeed,
// not fail trying to unmarshal the object into whatever Go type Load's bare
// parameter happens to be.
func TestMCPLoadRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	const n = 200
	X := make([][]float64, n)
	y := make([]float64, n)
	for i := range X {
		x := []float64{rng.Float64()}
		lbl := 0.0
		if x[0] > 0.5 {
			lbl = 1
		}
		X[i], y[i] = x, lbl
	}

	stream := strings.Join([]string{
		req(1, "initialize", nil),
		req(2, "tools/call", map[string]any{
			"name": "grove_train",
			"arguments": map[string]any{
				"params":   map[string]any{"Objective": "binary", "Rounds": 10, "MaxDepth": 2},
				"features": X, "labels": y, "save": "m1",
			},
		}),
		req(3, "tools/call", map[string]any{
			"name":      "grove_load",
			"arguments": map[string]any{"name": "m1"},
		}),
	}, "\n")

	var out bytes.Buffer
	if err := New(t.TempDir()).Serve(strings.NewReader(stream), &out); err != nil {
		t.Fatal(err)
	}

	dec := json.NewDecoder(&out)
	var resps []rpcResp
	for dec.More() {
		var r rpcResp
		if err := dec.Decode(&r); err != nil {
			t.Fatal(err)
		}
		resps = append(resps, r)
	}
	if len(resps) != 3 {
		t.Fatalf("got %d responses, want 3", len(resps))
	}
	if txt := toolResultText(t, resps[2]); !strings.Contains(txt, `"objective"`) {
		t.Errorf("grove_load result missing model info: %s", txt)
	}
}

// withRecover is the only thing standing between a bug anywhere in the
// dispatch chain and the whole stdio session dying — verified directly with
// a synthetic panic (this session has no known live panic trigger left, so
// unlike the other regression tests here, this exercises the containment
// mechanism itself rather than reproducing a specific still-open bug).
func TestWithRecoverContainsAPanic(t *testing.T) {
	resp, notification := withRecover(json.RawMessage(`1`), func() (rpcResp, bool) {
		panic("boom")
	})
	if notification {
		t.Fatal("a recovered panic must still get a response, not be treated as a notification")
	}
	if resp.Error == nil || resp.Error.Code != -32603 {
		t.Fatalf("resp = %+v, want an internal-error (-32603) response", resp)
	}
}

// A message with no id is a notification and gets no reply, whatever its
// method; "id": null is a request, and does.
func TestNotificationsGetNoReply(t *testing.T) {
	in := strings.Join([]string{
		`{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":7}}`,
		`{"jsonrpc":"2.0","method":"tools/list"}`,
		`{"jsonrpc":"2.0","method":"notifications/initialized"}`,
		req(1, "ping", nil),
	}, "\n")
	var out bytes.Buffer
	if err := New(t.TempDir()).Serve(strings.NewReader(in), &out); err != nil {
		t.Fatal(err)
	}
	var replies []map[string]any
	for dec := json.NewDecoder(&out); dec.More(); {
		var r map[string]any
		if err := dec.Decode(&r); err != nil {
			t.Fatal(err)
		}
		replies = append(replies, r)
	}
	if len(replies) != 1 || replies[0]["id"] != float64(1) || replies[0]["error"] != nil {
		t.Fatalf("%d replies (%.300v), want only the ping reply", len(replies), replies)
	}

	out.Reset()
	if err := New(t.TempDir()).Serve(strings.NewReader(`{"jsonrpc":"2.0","id":null,"method":"ping"}`), &out); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), `"id":null`) {
		t.Errorf(`"id": null request got %q, want a reply carrying a null id`, out.String())
	}
}

func toolResultText(t *testing.T, r rpcResp) string {
	t.Helper()
	m, ok := r.Result.(map[string]any)
	if !ok {
		t.Fatalf("result not an object: %v", r.Result)
	}
	if m["isError"] == true {
		t.Fatalf("tool returned error: %v", m)
	}
	content := m["content"].([]any)
	return content[0].(map[string]any)["text"].(string)
}

// The why tools over MCP: a missing value goes in as null and comes back as
// null, open ends come back as "+Inf"/"-Inf", and a bad call is a tool error,
// not a protocol error.
func TestMCPWhyTools(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	const n = 600
	X := make([]any, n)
	y := make([]float64, n)
	for i := range X {
		a, b := rng.Float64(), rng.Float64()
		if a > 0.5 && b > 0.3 {
			y[i] = 1
		}
		if i%10 == 0 {
			X[i] = []any{a, nil}
		} else {
			X[i] = []any{a, b}
		}
	}
	tool := func(id int, name string, args map[string]any) string {
		return req(id, "tools/call", map[string]any{"name": name, "arguments": args})
	}
	stream := strings.Join([]string{
		tool(1, "grove_train", map[string]any{"params": map[string]any{"Objective": "binary", "Rounds": 30, "MaxDepth": 3}, "features": X, "labels": y, "feature_names": []string{"a", "b"}}),
		tool(2, "grove_why", map[string]any{"features": []any{[]any{0.9, nil}, []any{5.0, 0.9}}, "cut": 0.5}),
		tool(3, "grove_sweep", map[string]any{"row": []any{0.9, 0.9}, "feature_name": "a"}),
		tool(4, "grove_tune", map[string]any{"features": X[:300], "labels": y[:300], "metric": "youden"}),
		tool(5, "grove_predict", map[string]any{"features": []any{[]any{0.9, 0.9}}, "assess": true}),
		tool(6, "grove_sweep", map[string]any{"row": []any{0.9, 0.9}}),
		tool(7, "grove_model_info", map[string]any{}),
	}, "\n")
	var out bytes.Buffer
	if err := New(t.TempDir()).Serve(strings.NewReader(stream), &out); err != nil {
		t.Fatal(err)
	}
	dec := json.NewDecoder(&out)
	var resps []rpcResp
	for dec.More() {
		var r rpcResp
		if err := dec.Decode(&r); err != nil {
			t.Fatal(err)
		}
		resps = append(resps, r)
	}
	if len(resps) != 7 {
		t.Fatalf("got %d responses, want 7", len(resps))
	}
	parse := func(i int) map[string]any {
		var v map[string]any
		if err := json.Unmarshal([]byte(toolResultText(t, resps[i])), &v); err != nil {
			t.Fatalf("response %d is not JSON: %v", i+1, err)
		}
		return v
	}

	why := parse(1)["rows"].([]any)
	r0, r1 := why[0].(map[string]any), why[1].(map[string]any)
	if r1["status"] != "outsideScope" || r0["explanation"] == nil {
		t.Errorf("why rows: %v / %v", r0, r1)
	}
	for _, c := range r0["explanation"].(map[string]any)["contribs"].([]any) {
		if c := c.(map[string]any); c["name"] == "b" && c["value"] != nil {
			t.Errorf("missing b came back as %v, want null", c["value"])
		}
	}

	regs := parse(2)["regimes"].([]any)
	if regs[0].(map[string]any)["lo"] != "-Inf" {
		t.Errorf("sweep first regime %v", regs[0])
	}

	tune := parse(3)
	if best := tune["best"].(map[string]any); best["metric"] != "youden" || tune["overlap"] == nil {
		t.Errorf("tune: %v", tune)
	}

	if st := parse(4)["status"].([]any); len(st) != 1 || st[0] != "determined" {
		t.Errorf("predict assess: %v", st)
	}

	if m, _ := resps[5].Result.(map[string]any); m["isError"] != true || resps[5].Error != nil {
		t.Errorf("sweep with no feature should be a tool error: %+v", resps[5])
	}

	if info := parse(6); info["hash"] == "" || info["ranges"] == nil || info["provenance"] == nil {
		t.Errorf("model info: %v", info)
	}
}

func TestToolResultUnencodable(t *testing.T) {
	r := toolResult(json.RawMessage(`1`), map[string]float64{"v": math.NaN()})
	if m, _ := r.Result.(map[string]any); m["isError"] != true {
		t.Errorf("an unencodable payload should be a tool error: %+v", r)
	}
}

// Integer arguments are declared as integers, so a schema-driven client does
// not send 1.0 where the server decodes an int.
func TestMCPIntegerSchema(t *testing.T) {
	want := map[string][]string{"grove_sweep": {"feature"}, "grove_tune": {"bins"}}
	for _, tl := range tools {
		props, _ := tl["inputSchema"].(map[string]any)["properties"].(map[string]any)
		for _, name := range want[tl["name"].(string)] {
			if ty := props[name].(map[string]any)["type"]; ty != "integer" {
				t.Errorf("%s.%s type %v, want integer", tl["name"], name, ty)
			}
		}
	}
}

// Every tool's schema lists exactly the fields its request decodes, so an
// agent is never told about an argument that is ignored, or kept from one
// that exists.
func TestMCPSchemasMatchRequests(t *testing.T) {
	type named struct {
		Name string `json:"name"`
	}
	reqs := map[string]any{
		"grove_train": serve.TrainRequest{}, "grove_predict": serve.PredictRequest{}, "grove_save": named{},
		"grove_load": named{}, "grove_model_info": struct{}{}, "grove_why": serve.WhyRequest{},
		"grove_sweep": serve.SweepRequest{}, "grove_tune": serve.TuneRequest{},
		"grove_calibrate": serve.CalibrateRequest{}, "grove_coverage": serve.CoverageRequest{},
		"grove_counterfactual": serve.CounterfactualRequest{},
	}
	if len(tools) != len(reqs) {
		t.Errorf("%d tools, %d request types", len(tools), len(reqs))
	}
	var fields func(reflect.Type) []string
	fields = func(ty reflect.Type) (out []string) {
		for i := 0; i < ty.NumField(); i++ {
			f := ty.Field(i)
			if f.Anonymous {
				out = append(out, fields(f.Type)...)
				continue
			}
			out = append(out, strings.Split(f.Tag.Get("json"), ",")[0])
		}
		return out
	}
	for _, tl := range tools {
		name := tl["name"].(string)
		r, ok := reqs[name]
		if !ok {
			t.Errorf("tool %s has no request type in this test", name)
			continue
		}
		props, _ := tl["inputSchema"].(map[string]any)["properties"].(map[string]any)
		got := slices.Sorted(maps.Keys(props))
		want := fields(reflect.TypeOf(r))
		slices.Sort(want)
		if !slices.Equal(got, want) {
			t.Errorf("%s schema %v, request fields %v", name, got, want)
		}
	}
}

func TestMCPConformalTools(t *testing.T) {
	rng := rand.New(rand.NewSource(4))
	const n = 900
	X := make([]any, n)
	y := make([]float64, n)
	for i := range X {
		a, b := rng.Float64(), rng.Float64()
		if a+0.3*rng.NormFloat64() > 0.5 {
			y[i] = 1
		}
		X[i] = []any{a, b}
	}
	tool := func(id int, name string, args map[string]any) string {
		return req(id, "tools/call", map[string]any{"name": name, "arguments": args})
	}
	probe := []any{[]any{0.1, 0.5}, []any{0.5, 0.5}, []any{0.9, 0.5}}
	stream := strings.Join([]string{
		tool(1, "grove_train", map[string]any{"params": map[string]any{"Objective": "binary", "Rounds": 20, "MaxDepth": 3}, "features": X[:300], "labels": y[:300], "classes": []string{"no", "yes"}}),
		tool(2, "grove_predict", map[string]any{"features": probe, "set": true}),
		tool(3, "grove_calibrate", map[string]any{"features": X[300:600], "labels": y[300:600], "alpha": 0.2}),
		tool(4, "grove_predict", map[string]any{"features": probe, "set": true}),
		tool(5, "grove_coverage", map[string]any{"features": X[600:], "labels": y[600:]}),
		tool(6, "grove_model_info", map[string]any{}),
		tool(7, "grove_why", map[string]any{"features": probe}),
	}, "\n")
	var out bytes.Buffer
	if err := New(t.TempDir()).Serve(strings.NewReader(stream), &out); err != nil {
		t.Fatal(err)
	}
	dec := json.NewDecoder(&out)
	var resps []rpcResp
	for dec.More() {
		var r rpcResp
		if err := dec.Decode(&r); err != nil {
			t.Fatal(err)
		}
		resps = append(resps, r)
	}
	if len(resps) != 7 {
		t.Fatalf("got %d responses, want 7", len(resps))
	}
	parse := func(i int) map[string]any {
		var v map[string]any
		if err := json.Unmarshal([]byte(toolResultText(t, resps[i])), &v); err != nil {
			t.Fatalf("response %d is not JSON: %v", i+1, err)
		}
		return v
	}
	if b, _ := json.Marshal(resps[1].Result); !bytes.Contains(b, []byte(`"isError":true`)) || !bytes.Contains(b, []byte("not calibrated")) {
		t.Errorf("predict set before calibrate should be a tool error: %+v", resps[1])
	}
	cal := parse(2)["calibration"].(map[string]any)
	if cal["mode"] != "class" || cal["alpha"] != 0.2 || len(cal["thresholds"].([]any)) != 2 {
		t.Errorf("calibration: %v", cal)
	}
	pr := parse(3)
	sets, labels := pr["sets"].([]any), pr["set_labels"].([]any)
	if len(sets) != 3 || len(labels) != 3 {
		t.Fatalf("predict sets: %v", pr)
	}
	// the clear rows get their own class alone
	if s := labels[0].([]any); len(s) != 1 || s[0] != "no" {
		t.Errorf("row 0.1: set %v, want [no]", s)
	}
	if s := labels[2].([]any); len(s) != 1 || s[0] != "yes" {
		t.Errorf("row 0.9: set %v, want [yes]", s)
	}
	cov := parse(4)
	if cov["rows"] != 300.0 || len(cov["per_class"].([]any)) != 2 || cov["calibration_rows"] != false {
		t.Errorf("coverage: %v", cov)
	}
	if info := parse(5); info["conformal"] == nil || info["hash"] != parse(2)["hash"] {
		t.Errorf("model info after calibrate: %v", info)
	}
	for i, r := range parse(6)["rows"].([]any) {
		if r.(map[string]any)["set"] == nil {
			t.Errorf("why row %d has no set", i)
		}
	}
}

func TestMCPCounterfactual(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	X := make([]any, 800)
	y := make([]float64, 800)
	for i := range X {
		a, b := rng.Float64(), rng.Float64()
		if a > 0.6 && b > 0.5 {
			y[i] = 1
		}
		X[i] = []any{a, b}
	}
	tool := func(id int, name string, args map[string]any) string {
		return req(id, "tools/call", map[string]any{"name": name, "arguments": args})
	}
	stream := strings.Join([]string{
		tool(1, "grove_train", map[string]any{"params": map[string]any{"Objective": "binary", "Rounds": 30, "MaxDepth": 3}, "features": X, "labels": y, "feature_names": []string{"a", "b"}, "classes": []string{"no", "yes"}}),
		tool(2, "grove_counterfactual", map[string]any{"row": []any{0.2, 0.2}, "target_label": "yes"}),
		tool(3, "grove_counterfactual", map[string]any{"row": []any{0.2, 0.2}, "rules": map[string]any{"a": map[string]any{"fixed": true}}}),
	}, "\n")
	var out bytes.Buffer
	if err := New(t.TempDir()).Serve(strings.NewReader(stream), &out); err != nil {
		t.Fatal(err)
	}
	dec := json.NewDecoder(&out)
	var resps []rpcResp
	for dec.More() {
		var r rpcResp
		if err := dec.Decode(&r); err != nil {
			t.Fatal(err)
		}
		resps = append(resps, r)
	}
	var both, fixed CounterfactualReply
	if err := json.Unmarshal([]byte(toolResultText(t, resps[1])), &both); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal([]byte(toolResultText(t, resps[2])), &fixed); err != nil {
		t.Fatal(err)
	}
	// yes needs a and b both high: two changes, a and b both up
	if len(both.Found) == 0 || len(both.Found[0].Changes) != 2 || both.Found[0].Label != "yes" || !both.Complete {
		t.Errorf("counterfactual: %+v", both)
	}
	// with a fixed, nothing reaches yes
	if len(fixed.Found) != 0 || !fixed.Complete {
		t.Errorf("a fixed: %+v", fixed)
	}
}

// CounterfactualReply is the part of a grove_counterfactual reply the test reads.
type CounterfactualReply struct {
	Found []struct {
		Label   string `json:"label"`
		Changes []struct {
			Name string  `json:"name"`
			To   float64 `json:"to"`
		} `json:"changes"`
	} `json:"found"`
	Complete bool `json:"complete"`
}

// grove_train passes groups to grove.FitGrouped, and the trained model says
// how many groups its early-stopping hold-out took.
func TestMCPTrainGroups(t *testing.T) {
	X, y, groups := make([][]float64, 400), make([]float64, 400), make([]int, 400)
	for i := range X {
		X[i] = []float64{float64(i % 17), float64(i % 5)}
		y[i] = float64(i % 2)
		groups[i] = i / 4 // 100 groups
	}
	call := func(id int, args map[string]any) string {
		return req(id, "tools/call", map[string]any{"name": "grove_train", "arguments": args})
	}
	p := map[string]any{"Objective": "binary", "Rounds": 50, "EarlyStop": 5, "ValFraction": 0.2}
	dir := t.TempDir()
	stream := call(1, map[string]any{"params": p, "features": X, "labels": y, "groups": groups, "save": "g"}) + "\n" +
		call(2, map[string]any{"params": p, "features": X, "labels": y, "groups": groups[1:]})
	var out bytes.Buffer
	if err := New(dir).Serve(strings.NewReader(stream), &out); err != nil {
		t.Fatal(err)
	}
	dec := json.NewDecoder(&out)
	var ok, bad rpcResp
	if err := dec.Decode(&ok); err != nil {
		t.Fatal(err)
	}
	if err := dec.Decode(&bad); err != nil {
		t.Fatal(err)
	}
	toolResultText(t, ok)
	m, err := grove.LoadFile(filepath.Join(dir, "g.json"))
	if err != nil {
		t.Fatal(err)
	}
	if m.Provenance.ValGroups != 20 || m.Provenance.TrainRows != 320 {
		t.Errorf("provenance %+v", m.Provenance)
	}
	if b, _ := json.Marshal(bad); !strings.Contains(string(b), "399 groups for 400 rows") {
		t.Errorf("short groups: %s", b)
	}
}

// grove_train passes monotone through: the saved model keeps it.
func TestMCPTrainMonotone(t *testing.T) {
	X, y := make([][]float64, 200), make([]float64, 200)
	for i := range X {
		X[i] = []float64{float64(i % 17), float64(i % 5)}
		y[i] = float64(i % 2)
	}
	call := req(1, "tools/call", map[string]any{"name": "grove_train", "arguments": map[string]any{
		"params": map[string]any{"Objective": "binary", "Rounds": 10}, "features": X, "labels": y, "monotone": []int{0, -1}, "save": "m"}})
	dir := t.TempDir()
	var out bytes.Buffer
	if err := New(dir).Serve(strings.NewReader(call), &out); err != nil {
		t.Fatal(err)
	}
	var ok rpcResp
	if err := json.NewDecoder(&out).Decode(&ok); err != nil {
		t.Fatal(err)
	}
	toolResultText(t, ok)
	m, err := grove.LoadFile(filepath.Join(dir, "m.json"))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(m.Monotone, []int{0, -1}) {
		t.Errorf("saved model's monotone %v", m.Monotone)
	}
}

// grove_train passes weights through: the saved model is weighted, and a
// negative weight is a tool error.
func TestMCPTrainWeights(t *testing.T) {
	X, y, weights := make([][]float64, 400), make([]float64, 400), make([]float64, 400)
	for i := range X {
		X[i] = []float64{float64(i % 17), float64(i % 5)}
		y[i] = float64(i % 2)
		weights[i] = float64(i % 4) // a quarter weigh 0
	}
	call := func(id int, args map[string]any) string {
		return req(id, "tools/call", map[string]any{"name": "grove_train", "arguments": args})
	}
	p := map[string]any{"Objective": "binary", "Rounds": 20}
	neg := slices.Clone(weights)
	neg[7] = -1
	dir := t.TempDir()
	stream := call(1, map[string]any{"params": p, "features": X, "labels": y, "weights": weights, "save": "w"}) + "\n" +
		call(2, map[string]any{"params": p, "features": X, "labels": y, "weights": neg})
	var out bytes.Buffer
	if err := New(dir).Serve(strings.NewReader(stream), &out); err != nil {
		t.Fatal(err)
	}
	dec := json.NewDecoder(&out)
	var ok, bad rpcResp
	if err := dec.Decode(&ok); err != nil {
		t.Fatal(err)
	}
	if err := dec.Decode(&bad); err != nil {
		t.Fatal(err)
	}
	toolResultText(t, ok)
	m, err := grove.LoadFile(filepath.Join(dir, "w.json"))
	if err != nil {
		t.Fatal(err)
	}
	if pv := m.Provenance; !pv.Weighted || pv.ZeroWeightRows != 100 || pv.TrainRows != 300 {
		t.Errorf("provenance %+v", pv)
	}
	if b, _ := json.Marshal(bad); !strings.Contains(string(b), "weight 7 is -1") {
		t.Errorf("negative weight: %s", b)
	}
}

// callToolText runs one tools/call through Serve and returns the tool result's
// text and its isError flag.
func callToolText(t *testing.T, s *Server, name string, args any) (string, bool) {
	t.Helper()
	var out bytes.Buffer
	in := req(1, "tools/call", map[string]any{"name": name, "arguments": args})
	if err := s.Serve(strings.NewReader(in), &out); err != nil {
		t.Fatal(err)
	}
	var r struct {
		Result struct {
			Content []struct{ Text string }
			IsError bool
		}
		Error *rpcErr
	}
	if err := json.Unmarshal(out.Bytes(), &r); err != nil {
		t.Fatalf("reply %q: %v", out.Bytes(), err)
	}
	if r.Error != nil || len(r.Result.Content) == 0 {
		t.Fatalf("no tool result: %s", out.Bytes())
	}
	return r.Result.Content[0].Text, r.Result.IsError
}

// A tool argument the tool does not know is refused and named, and so is one
// inside params: grove.Params has no JSON tags, so a snake_case key is not
// MaxDepth and would be dropped silently.
func TestMCPRefusesUnknownArguments(t *testing.T) {
	s := New(t.TempDir())
	feats := [][]float64{{1}, {2}, {3}, {4}}
	labels := []float64{0, 0, 1, 1}
	for _, c := range []struct {
		name string
		args map[string]any
		want string
	}{
		{"grove_train", map[string]any{"features": feats, "labels": labels, "lables": labels}, `"lables"`},
		{"grove_train", map[string]any{"features": feats, "labels": labels, "params": map[string]any{"max_depth": 3}}, `"max_depth"`},
		{"grove_save", map[string]any{"name": "m", "nmae": "x"}, `"nmae"`},
	} {
		text, isErr := callToolText(t, s, c.name, c.args)
		if !isErr || !strings.Contains(text, c.want) {
			t.Errorf("%s %v: got isError=%v %q, want an error naming %s", c.name, c.args, isErr, text, c.want)
		}
	}
	// a valid call still works
	if text, isErr := callToolText(t, s, "grove_train", map[string]any{"features": feats, "labels": labels, "params": map[string]any{"MaxDepth": 2, "Rounds": 3}}); isErr {
		t.Fatalf("a valid train failed: %s", text)
	}
}

func TestBindRefusesTrailingData(t *testing.T) {
	fn := func(a struct{ N int }) (int, error) { return a.N, nil }
	if _, err := bind(json.RawMessage(`{"N":1} {"N":2}`), fn); err == nil {
		t.Error("trailing data after the arguments was accepted")
	}
	if v, err := bind(json.RawMessage(`{"N":1}`), fn); err != nil || v != 1 {
		t.Errorf("plain arguments: %v, %v", v, err)
	}
}

// The grove_train params schema lists every field of grove.Params, by Go
// field name, and nothing else, so the schema and the struct stay in step.
func TestMCPParamsSchemaMatchesParams(t *testing.T) {
	var props map[string]any
	for _, tl := range tools {
		if tl["name"] == "grove_train" {
			p := tl["inputSchema"].(map[string]any)["properties"].(map[string]any)["params"].(map[string]any)
			props, _ = p["properties"].(map[string]any)
		}
	}
	jsonType := map[reflect.Kind]string{
		reflect.String: "string", reflect.Int: "integer", reflect.Int64: "integer", reflect.Float64: "number", reflect.Bool: "boolean",
	}
	ty := reflect.TypeOf(grove.Params{})
	seen := map[string]bool{}
	for i := 0; i < ty.NumField(); i++ {
		f := ty.Field(i)
		seen[f.Name] = true
		p, ok := props[f.Name].(map[string]any)
		if !ok {
			t.Errorf("params schema lacks grove.Params.%s", f.Name)
			continue
		}
		if p["type"] != jsonType[f.Type.Kind()] {
			t.Errorf("params.%s type %v, want %s", f.Name, p["type"], jsonType[f.Type.Kind()])
		}
		if d, _ := p["description"].(string); d == "" {
			t.Errorf("params.%s has no description", f.Name)
		}
	}
	for name := range props {
		if !seen[name] {
			t.Errorf("params schema lists %s, which is not a grove.Params field", name)
		}
	}
}

// replies decodes every reply Serve wrote, in order.
func replies(t *testing.T, out []byte) []map[string]any {
	t.Helper()
	var rs []map[string]any
	for dec := json.NewDecoder(bytes.NewReader(out)); dec.More(); {
		var r map[string]any
		if err := dec.Decode(&r); err != nil {
			t.Fatalf("reply stream %q: %v", out, err)
		}
		rs = append(rs, r)
	}
	return rs
}

// errReply checks that r is a JSON-RPC error with the code and id, and returns
// its message.
func errReply(t *testing.T, r map[string]any, code int, id any) string {
	t.Helper()
	e, _ := r["error"].(map[string]any)
	if e == nil || e["code"] != float64(code) {
		t.Fatalf("reply %v, want error code %d", r, code)
	}
	if got, ok := r["id"]; !ok || got != id {
		t.Fatalf("reply %v, want id %v", r, id)
	}
	return e["message"].(string)
}

// A frame that is not a request does not end the session: it gets an error
// reply and the next line is served, with the trained model still there.
func TestServeKeepsSessionOnBadFrames(t *testing.T) {
	train := req(1, "tools/call", map[string]any{"name": "grove_train", "arguments": map[string]any{
		"params":   map[string]any{"Objective": "binary", "Rounds": 3, "MinChildWeight": 0.01},
		"features": [][]float64{{1}, {2}, {3}, {4}, {5}, {6}}, "labels": []float64{0, 0, 0, 1, 1, 1},
	}})
	in := strings.Join([]string{
		train,
		`{"jsonrpc":"2.0","id":2,"method":"tools/li`, // malformed
		``, // blank lines are skipped
		`[{"jsonrpc":"2.0","id":3,"method":"ping"}]`, // batch
		`{"jsonrpc":"2.0","id":4,"method":5}`,        // non-string method
		`{"jsonrpc":"2.0","method":5}`,               // the same, with no id
		`"just a string"`,
		`42`,
		`null`,
		req(5, "tools/call", map[string]any{"name": "grove_model_info"}),
	}, "\n") + "\n"
	var out bytes.Buffer
	if err := New(t.TempDir()).Serve(strings.NewReader(in), &out); err != nil {
		t.Fatalf("Serve ended on a bad frame: %v", err)
	}
	rs := replies(t, out.Bytes())
	if len(rs) != 9 {
		t.Fatalf("%d replies, want 9: %s", len(rs), out.Bytes())
	}
	if rs[0]["error"] != nil || rs[0]["id"] != float64(1) {
		t.Fatalf("train reply: %v", rs[0])
	}
	if m := errReply(t, rs[1], -32700, nil); m != "parse error" {
		t.Errorf("malformed line message %q", m)
	}
	if m := errReply(t, rs[2], -32600, nil); m != "batch requests are not supported" {
		t.Errorf("batch message %q", m)
	}
	if m := errReply(t, rs[3], -32600, float64(4)); m != "invalid request" {
		t.Errorf("non-string method message %q", m)
	}
	errReply(t, rs[4], -32600, nil)
	for _, r := range rs[5:8] {
		errReply(t, r, -32600, nil)
	}
	info := rs[8]
	if info["error"] != nil || info["id"] != float64(5) {
		t.Fatalf("grove_model_info reply: %v", info)
	}
	res := info["result"].(map[string]any)
	if res["isError"] == true {
		t.Fatalf("the model was lost: %v", res)
	}
	if text := res["content"].([]any)[0].(map[string]any)["text"].(string); !strings.Contains(text, `"trees":3`) {
		t.Errorf("model info %s, want the trained 3-tree model", text)
	}
}

// A line over the cap is answered with a parse error, the rest of it is
// dropped, and the next line is served.
func TestServeOverlongLine(t *testing.T) {
	old := maxLine
	maxLine = 256
	defer func() { maxLine = old }()

	pad := func(n int) string { // a valid ping, padded to n bytes
		p := `{"jsonrpc":"2.0","id":%d,"method":"ping","x":"`
		return fmt.Sprintf(p, 1) + strings.Repeat("a", n-len(fmt.Sprintf(p, 1))-2) + `"}`
	}
	ok := pad(maxLine)                                                // exactly at the cap: served
	long := pad(5 * maxLine)                                          // far over it (and over the reader's buffer)
	in := ok + "\n" + long + "\n" + req(7, "ping", nil) + "\n" + long // the last has no newline
	var out bytes.Buffer
	if err := New(t.TempDir()).Serve(strings.NewReader(in), &out); err != nil {
		t.Fatal(err)
	}
	rs := replies(t, out.Bytes())
	if len(rs) != 4 {
		t.Fatalf("%d replies, want 4: %s", len(rs), out.Bytes())
	}
	if rs[0]["error"] != nil || rs[0]["id"] != float64(1) {
		t.Errorf("a line at the cap: %v", rs[0])
	}
	errReply(t, rs[1], -32700, nil)
	if rs[2]["error"] != nil || rs[2]["id"] != float64(7) {
		t.Errorf("the line after an over-long one: %v", rs[2])
	}
	errReply(t, rs[3], -32700, nil)
}

// TestServeLineCapSize: the real cap is 32 MiB, the same as the HTTP body.
func TestServeLineCapSize(t *testing.T) {
	pad := func(id, n int) string { // a valid ping of exactly n bytes
		p := fmt.Sprintf(`{"jsonrpc":"2.0","id":%d,"method":"ping","x":"`, id)
		return p + strings.Repeat("a", n-len(p)-2) + `"}`
	}
	in := pad(1, 32<<20) + "\n" + pad(2, 32<<20+1) + "\n"
	var out bytes.Buffer
	if err := New(t.TempDir()).Serve(strings.NewReader(in), &out); err != nil {
		t.Fatal(err)
	}
	rs := replies(t, out.Bytes())
	if len(rs) != 2 {
		t.Fatalf("%d replies, want 2", len(rs))
	}
	if rs[0]["error"] != nil || rs[0]["id"] != float64(1) {
		t.Errorf("a line of 32 MiB: %v, want served", rs[0])
	}
	errReply(t, rs[1], -32700, nil)
}

// A row the current model scores as ±Inf is a tool error naming the model by
// its hash, the same error the HTTP routes give, not an encoding failure.
func TestMCPNonFiniteScore(t *testing.T) {
	dir := t.TempDir()
	model := `{"version":1,"objective":"regression","num_class":1,"num_feature":2,"base":[1.7e308],"learning_rate":0.1,` +
		`"rounds":[[{"nodes":[{"f":0,"t":0.5,"l":1,"r":2,"c":1},{"leaf":true,"v":1.7e308,"c":3},{"leaf":true,"v":1.7e308,"c":4}]}]]}`
	if err := os.WriteFile(filepath.Join(dir, "big.json"), []byte(model), 0o644); err != nil {
		t.Fatal(err)
	}
	stream := strings.Join([]string{
		req(1, "tools/call", map[string]any{"name": "grove_load", "arguments": map[string]any{"name": "big"}}),
		req(2, "tools/call", map[string]any{"name": "grove_predict", "arguments": map[string]any{"features": [][]float64{{0.25, 1}}}}),
		req(3, "tools/call", map[string]any{"name": "grove_why", "arguments": map[string]any{"features": [][]float64{{0.25, 1}}}}),
	}, "\n")
	var out bytes.Buffer
	if err := New(dir).Serve(strings.NewReader(stream), &out); err != nil {
		t.Fatal(err)
	}
	dec := json.NewDecoder(&out)
	var resps []rpcResp
	for dec.More() {
		var r rpcResp
		if err := dec.Decode(&r); err != nil {
			t.Fatal(err)
		}
		resps = append(resps, r)
	}
	if len(resps) != 3 {
		t.Fatalf("got %d responses, want 3", len(resps))
	}
	var info struct{ Hash string }
	if err := json.Unmarshal([]byte(toolResultText(t, resps[0])), &info); err != nil || info.Hash == "" {
		t.Fatalf("grove_load: %v %+v", err, info)
	}
	for _, r := range resps[1:] {
		m, _ := r.Result.(map[string]any)
		text := ""
		if c, ok := m["content"].([]any); ok && len(c) > 0 {
			text, _ = c[0].(map[string]any)["text"].(string)
		}
		if m["isError"] != true || !strings.Contains(text, "model "+info.Hash) || !strings.Contains(text, "not a finite number") {
			t.Errorf("reply %v: %v; want a tool error naming model %s, not a finite number", r.ID, m, info.Hash)
		}
	}
}

// A grove_train whose save fails leaves the new model current; the tool error
// gives its hash, and a later grove_predict reply carries the same hash (D10).
func TestMCPHashOnFailedSaveAndReplies(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root can write to a read-only directory")
	}
	dir := filepath.Join(t.TempDir(), "models")
	if err := os.Mkdir(dir, 0o555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.Chmod(dir, 0o755) })
	X := [][]float64{{0}, {1}, {0}, {1}, {0}, {1}, {0}, {1}}
	y := []float64{0, 1, 0, 1, 0, 1, 0, 1}
	stream := strings.Join([]string{
		req(1, "tools/call", map[string]any{"name": "grove_train", "arguments": map[string]any{
			"params": map[string]any{"Objective": "binary", "Rounds": 2}, "features": X, "labels": y, "save": "m"}}),
		req(2, "tools/call", map[string]any{"name": "grove_model_info", "arguments": map[string]any{}}),
		req(3, "tools/call", map[string]any{"name": "grove_predict", "arguments": map[string]any{"features": [][]float64{{1}}}}),
	}, "\n")
	var out bytes.Buffer
	if err := New(dir).Serve(strings.NewReader(stream), &out); err != nil {
		t.Fatal(err)
	}
	dec := json.NewDecoder(&out)
	var resps []rpcResp
	for dec.More() {
		var r rpcResp
		if err := dec.Decode(&r); err != nil {
			t.Fatal(err)
		}
		resps = append(resps, r)
	}
	if len(resps) != 3 {
		t.Fatalf("got %d responses, want 3", len(resps))
	}
	var info, pred struct{ Hash string }
	if err := json.Unmarshal([]byte(toolResultText(t, resps[1])), &info); err != nil || info.Hash == "" {
		t.Fatalf("grove_model_info: %v %+v", err, info)
	}
	m, _ := resps[0].Result.(map[string]any)
	text := ""
	if c, ok := m["content"].([]any); ok && len(c) > 0 {
		text, _ = c[0].(map[string]any)["text"].(string)
	}
	if m["isError"] != true || !strings.Contains(text, "the current model's hash is "+info.Hash) {
		t.Errorf("grove_train, save fails: %v; want a tool error giving hash %s", m, info.Hash)
	}
	if err := json.Unmarshal([]byte(toolResultText(t, resps[2])), &pred); err != nil || pred.Hash != info.Hash {
		t.Errorf("grove_predict hash %q (%v), want %s", pred.Hash, err, info.Hash)
	}
}
