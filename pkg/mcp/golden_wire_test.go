package mcp

import (
	"bytes"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"
)

// These goldens pin the MCP wire format an agent's client parses: the
// initialize reply, the tool names in order with each input schema's property
// names and types, and the shape of a tool error. The bytes and lists were
// produced by running the server and pasted; none is written by hand.
//
// A failure means a client written against the old server breaks: a renamed
// tool or argument is a call the client still makes. Do NOT re-record a golden
// to make the test pass. A new tool or a new optional argument is added beside
// the old ones; a removed or renamed one needs a reason and a release note.
const mcpWhy = "the MCP wire format changed: a client written against the old server calls a tool or argument that is gone or means something else. Do not re-record this golden to make the test pass"

// goldenInitialize pins serverInfo.version. When this fails only on the
// version, a release has been tagged: bump the version in mcp.go with each
// release tag, and update this golden only then, in the same commit.
const goldenInitialize = "{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"capabilities\":{\"tools\":{}},\"protocolVersion\":\"2024-11-05\",\"serverInfo\":{\"name\":\"grove\",\"version\":\"0.8.0\"}}}\n"

const goldenToolError = "{\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"content\":[{\"text\":\"error: serve: no model loaded\",\"type\":\"text\"}],\"isError\":true}}\n"

// goldenTools is the tool list a client gets, produced by toolSummary.
const goldenTools = `grove_train type=object required=[features labels]
  classes array<string>
  feature_names array<string>
  features array<array<number|null>>
  groups array<integer>
  labels array<number>
  monotone array<integer>
  params object
    EarlyStop integer
    Gamma number
    Lambda number
    LearningRate number
    MaxBins integer
    MaxDepth integer
    MinChildWeight number
    NumClass integer
    Objective string
    Rounds integer
    Seed integer
    Subsample number
    ValFraction number
  save string
  weights array<number>
grove_predict type=object required=[features]
  assess boolean
  features array<array<number|null>>
  set boolean
grove_save type=object required=[name]
  name string
grove_load type=object required=[name]
  name string
grove_model_info type=object required=[]
grove_why type=object required=[features]
  cut number
  features array<array<number|null>>
  margin number
  method string
grove_sweep type=object required=[row]
  cut number
  feature integer
  feature_name string
  margin number
  row array<number|null>
grove_tune type=object required=[features labels]
  bins integer
  features array<array<number|null>>
  fn_cost number
  fp_cost number
  labels array<number>
  metric string
  min_precision number
grove_calibrate type=object required=[features labels]
  alpha number
  features array<array<number|null>>
  labels array<number>
  mode string
  save string
grove_coverage type=object required=[features labels]
  features array<array<number|null>>
  labels array<number>
grove_counterfactual type=object required=[row]
  any_status boolean
  cut number
  margin number
  max_eval integer
  max_features integer
  n integer
  row array<number|null>
  rules object
  target integer
  target_label string
`

func mcpLines(t *testing.T, lines ...string) []string {
	t.Helper()
	var out bytes.Buffer
	if err := New(t.TempDir()).Serve(strings.NewReader(strings.Join(lines, "\n")), &out); err != nil {
		t.Fatal(err)
	}
	replies := strings.SplitAfter(out.String(), "\n") // each keeps its newline
	return slices.DeleteFunc(replies, func(l string) bool { return l == "" })
}

func TestInitializeGolden(t *testing.T) {
	got := mcpLines(t, req(1, "initialize", nil))
	if len(got) != 1 || got[0] != goldenInitialize {
		t.Errorf("the initialize reply differs from the golden (%s). If only serverInfo.version differs, a release was tagged: bump the version in mcp.go with each release tag, and update this golden only then.\n got: %q\nwant: %q", mcpWhy, got, goldenInitialize)
	}
}

func TestToolErrorGolden(t *testing.T) {
	got := mcpLines(t, req(2, "tools/call", map[string]any{"name": "grove_predict", "arguments": map[string]any{"features": [][]float64{{1}}}}))
	if len(got) != 1 || got[0] != goldenToolError {
		t.Errorf("a tool error reply differs from the golden (%s):\n got: %q\nwant: %q", mcpWhy, got, goldenToolError)
	}
}

// toolSummary lists the tools in the order tools/list gives them, each with
// its required arguments and, indented, its argument names and types; an array
// shows its item type and an object its own properties. Descriptions are
// prose and left out.
func toolSummary(t *testing.T) string {
	t.Helper()
	var resp struct {
		Result struct {
			Tools []struct {
				Name        string         `json:"name"`
				InputSchema map[string]any `json:"inputSchema"`
			} `json:"tools"`
		} `json:"result"`
	}
	if err := json.Unmarshal([]byte(mcpLines(t, req(1, "tools/list", nil))[0]), &resp); err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	for _, tool := range resp.Result.Tools {
		var required []string
		if r, ok := tool.InputSchema["required"].([]any); ok {
			for _, n := range r {
				required = append(required, n.(string))
			}
		}
		fmt.Fprintf(&b, "%s type=%v required=[%s]\n", tool.Name, tool.InputSchema["type"], strings.Join(required, " "))
		writeProps(&b, tool.InputSchema, "  ")
	}
	return b.String()
}

func writeProps(b *strings.Builder, schema map[string]any, indent string) {
	props, _ := schema["properties"].(map[string]any)
	names := make([]string, 0, len(props))
	for n := range props {
		names = append(names, n)
	}
	slices.Sort(names)
	for _, n := range names {
		p := props[n].(map[string]any)
		fmt.Fprintf(b, "%s%s %s\n", indent, n, schemaType(p))
		if p["type"] == "object" {
			writeProps(b, p, indent+"  ")
		}
	}
}

// schemaType is a schema's "type", with an array's item type in angle brackets
// and a list of types joined by "|".
func schemaType(s map[string]any) string {
	var ty string
	switch v := s["type"].(type) {
	case string:
		ty = v
	case []any:
		var parts []string
		for _, p := range v {
			parts = append(parts, p.(string))
		}
		ty = strings.Join(parts, "|")
	default:
		ty = "?"
	}
	if ty == "array" {
		if items, ok := s["items"].(map[string]any); ok {
			ty += "<" + schemaType(items) + ">"
		}
	}
	return ty
}

func TestToolListGolden(t *testing.T) {
	if got := toolSummary(t); got != goldenTools {
		t.Errorf("the tool list differs from the golden (%s):\n got:\n%s\nwant:\n%s", mcpWhy, got, goldenTools)
	}
}
