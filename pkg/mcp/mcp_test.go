package mcp

import (
	"bytes"
	"encoding/json"
	"math"
	"math/rand"
	"strings"
	"testing"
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
	// tools/list — 8 tools
	if m, _ := resps[1].Result.(map[string]any); len(m["tools"].([]any)) != 8 {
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
