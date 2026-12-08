package mcp

import (
	"bytes"
	"log"
	"strings"
	"testing"
)

// Log gets the serve core's line for a model change made through a tool, and
// a save; nothing is written to the protocol stream for it.
func TestMCPLogModelChanges(t *testing.T) {
	var buf bytes.Buffer
	s := New(t.TempDir())
	s.Log = log.New(&buf, "", 0)
	args := map[string]any{"params": map[string]any{"Objective": "binary", "Rounds": 3}, "features": [][]float64{{1}, {2}, {3}, {4}}, "labels": []float64{0, 0, 1, 1}, "save": "m"}
	if text, isErr := callToolText(t, s, "grove_train", args); isErr {
		t.Fatalf("grove_train: %s", text)
	}
	lines := strings.Split(strings.TrimSuffix(buf.String(), "\n"), "\n")
	if len(lines) != 2 || !strings.HasPrefix(lines[0], "train: current model ") || !strings.HasSuffix(lines[0], "(was none)") || !strings.HasPrefix(lines[1], `save "m": model `) {
		t.Errorf("log %q, want a train line and a save line", buf.String())
	}
}
