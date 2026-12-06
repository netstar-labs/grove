package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Go's flag parsing stops at the first word that is not a flag, so a stray word
// would drop every flag after it without a sound. Every subcommand refuses it.
func TestLeftoverArgumentsRefused(t *testing.T) {
	dir := t.TempDir()
	data := writeCSV(t, dir, "d.csv", "x0,label\n1,no\n2,yes\n3,no\n4,yes\n5,no\n6,yes\n")
	model := filepath.Join(dir, "m.json")
	run(t, train, "-in", data, "-target", "label", "-rounds", "3", "-out", model)

	// serve and mcp are given no listener or stdin to wait on, so a command
	// that missed the check returns instead of blocking
	for name, cmd := range map[string]func([]string) error{
		"train": train, "predict": predict, "eval": eval, "info": info,
		"why": why, "sweep": sweep, "tune": tune, "calibrate": calibrate,
		"coverage": coverage, "counterfactual": counterfactual,
		"serve": serveCmd, "mcp": mcpCmd,
	} {
		args := []string{"oops"}
		switch name {
		case "serve":
			args = []string{"-http", "", "-unix", "", "oops"}
		case "mcp":
			args = []string{"-dir", dir, "oops"}
		}
		if _, err := capture(t, func() error { return cmd(args) }); err == nil || !strings.Contains(err.Error(), `unexpected argument "oops"`) {
			t.Errorf("%s: error %v, want unexpected argument \"oops\"", name, err)
		}
	}

	// the stray word came before -out, so no model may be written
	out := filepath.Join(dir, "o.json")
	_, err := capture(t, func() error {
		return train([]string{"-in", data, "-target", "label", "-out", out, "oops", "-rounds", "3"})
	})
	if err == nil {
		t.Error("train with a stray word succeeded")
	}
	if _, serr := os.Stat(out); serr == nil {
		t.Error("train with a stray word wrote a model")
	}

	// a bool flag does not take a separate value: -assess false is -assess
	// plus a stray "false"
	_, err = capture(t, func() error {
		return predict([]string{"-model", model, "-in", data, "-assess", "false"})
	})
	if err == nil || !strings.Contains(err.Error(), `unexpected argument "false"`) || !strings.Contains(err.Error(), "-flag=false") {
		t.Errorf("predict -assess false: error %v, want the boolean hint", err)
	}
	run(t, predict, "-model", model, "-in", data, "-assess=false")
}
