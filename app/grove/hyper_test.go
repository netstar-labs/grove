package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The library swaps an out-of-range hyperparameter for its default without a
// word, so train checks the flags itself: a -lr of -1 must not report success
// after training at 0.1.
func TestTrainRejectsOutOfRangeHyperparameters(t *testing.T) {
	dir := t.TempDir()
	data := writeCSV(t, dir, "d.csv", "x0,label\n1,no\n2,yes\n3,no\n4,yes\n5,no\n6,yes\n7,no\n8,yes\n")
	model := filepath.Join(dir, "m.json")
	base := []string{"-in", data, "-target", "label", "-out", model}
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"-rounds", "0"}, "-rounds must be >= 1"},
		{[]string{"-rounds", "-5"}, "-rounds must be >= 1"},
		{[]string{"-depth", "0"}, "-depth must be >= 1"},
		{[]string{"-depth", "-2"}, "-depth must be >= 1"},
		{[]string{"-lr", "0"}, "-lr must be > 0"},
		{[]string{"-lr", "-1"}, "-lr must be > 0"},
		{[]string{"-lr", "NaN"}, "LearningRate must be finite"}, // still the library's message
		{[]string{"-subsample", "0"}, "-subsample must be > 0 and <= 1"},
		{[]string{"-subsample", "5"}, "-subsample must be > 0 and <= 1"},
		{[]string{"-subsample", "-0.5"}, "-subsample must be > 0 and <= 1"},
		{[]string{"-valfrac", "-0.1"}, "-valfrac must be from 0 to 0.5"},
		{[]string{"-valfrac", "0.6"}, "-valfrac must be from 0 to 0.5"},
	} {
		os.Remove(model)
		_, err := capture(t, func() error { return train(append(append([]string{}, base...), c.args...)) })
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%v: error %v, want %q", c.args, err, c.want)
		}
		if _, serr := os.Stat(model); serr == nil {
			t.Errorf("%v: wrote a model", c.args)
		}
	}
	// the ends of the ranges are fine
	for _, args := range [][]string{
		{"-rounds", "1", "-depth", "1", "-lr", "1"},
		{"-subsample", "1", "-valfrac", "0"},
		{"-subsample", "0.5", "-valfrac", "0.5", "-earlystop", "2"},
	} {
		run(t, train, append(append([]string{}, base...), args...)...)
	}
}
