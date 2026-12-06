package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"maps"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/netstar-labs/grove"
)

// distinctSorted returns the sorted set of distinct values in one CSV column.
func distinctSorted(rows [][]string, col int) []string {
	set := map[string]bool{}
	for _, r := range rows {
		set[r[col]] = true
	}
	return slices.Sorted(maps.Keys(set))
}

// trimLabels trims the target cells of rows in place, so "neg " and "neg" are
// one class, and refuses an empty label.
func trimLabels(rows [][]string, tCol int, target string) error {
	for i, r := range rows {
		if r[tCol] = strings.TrimSpace(r[tCol]); r[tCol] == "" {
			return fmt.Errorf("line %d: column %q: empty; every row needs a label", i+2, target)
		}
	}
	return nil
}

func flagset(name string) *flag.FlagSet { return flag.NewFlagSet(name, flag.ExitOnError) }

// parseFlags parses args and refuses any left over. Go stops reading flags at
// the first word that is not one, so a stray word would silently drop every
// flag after it.
func parseFlags(fs *flag.FlagSet, args []string) error {
	fs.Parse(args)
	if fs.NArg() == 0 {
		return nil
	}
	w := fs.Arg(0)
	if w == "true" || w == "false" {
		return fmt.Errorf("unexpected argument %q: boolean flags take -flag=%s", w, w)
	}
	return fmt.Errorf("unexpected argument %q", w)
}

// readCSV loads a CSV with a header row, returning the header and data rows.
func readCSV(path string) (header []string, rows [][]string, err error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	recs, err := csv.NewReader(f).ReadAll()
	if err != nil {
		return nil, nil, err
	}
	if len(recs) == 0 {
		return nil, nil, fmt.Errorf("%s: no header row", path)
	}
	// Excel's "CSV UTF-8" starts the file with a byte-order mark; it is not
	// part of the first column's name.
	recs[0][0] = strings.TrimPrefix(recs[0][0], "\uFEFF")
	seen := map[string]bool{}
	for _, h := range recs[0] {
		if seen[h] {
			return nil, nil, fmt.Errorf("duplicate column %q in header", h)
		}
		seen[h] = true
	}
	return recs[0], recs[1:], nil
}

// columns resolves the target column index and the feature columns (everything
// not the target and not ignored), preserving header order.
func columns(header []string, target string, ignore map[string]bool) (cols []int, names []string, tCol int, err error) {
	tCol = slices.Index(header, target)
	if tCol < 0 {
		return nil, nil, -1, fmt.Errorf("target column %q not in header", target)
	}
	for i, h := range header {
		if i == tCol || ignore[h] {
			continue
		}
		cols = append(cols, i)
		names = append(names, h)
	}
	if len(cols) == 0 {
		return nil, nil, -1, fmt.Errorf("no feature columns after dropping target/ignored")
	}
	return cols, names, tCol, nil
}

// alignFeatures maps a model's feature names onto an input header's columns, so
// predict/eval line up by name regardless of column order.
func alignFeatures(header, featNames []string) ([]int, error) {
	cols := make([]int, len(featNames))
	for j, name := range featNames {
		i := slices.Index(header, name)
		if i < 0 {
			return nil, fmt.Errorf("model feature %q missing from input header", name)
		}
		cols[j] = i
	}
	return cols, nil
}

// features extracts a numeric feature vector from a row at the given columns,
// rejecting non-numeric and non-finite cells (a NaN/Inf would route silently).
// Errors name the column by its header.
func features(header, row []string, cols []int) ([]float64, error) {
	x := make([]float64, len(cols))
	for j, c := range cols {
		v, err := strconv.ParseFloat(strings.TrimSpace(row[c]), 64)
		if err != nil {
			return nil, fmt.Errorf("column %q: %q is not numeric", header[c], row[c])
		}
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("column %q: %q is not finite", header[c], row[c])
		}
		x[j] = v
	}
	return x, nil
}

func loadModel(path string) (*grove.Model, error) {
	return grove.LoadFile(path)
}

// loadModelAndRows is the shared predict/eval prelude: open the model, read the
// input CSV, and align its columns to the model's feature names.
func loadModelAndRows(modelPath, in string) (m *grove.Model, header []string, rows [][]string, cols []int, err error) {
	if m, err = loadModel(modelPath); err != nil {
		return
	}
	if header, rows, err = readCSV(in); err != nil {
		return
	}
	cols, err = alignFeatures(header, m.FeatureNames)
	return
}

func className(m *grove.Model, cls int) string {
	if cls >= 0 && cls < len(m.Classes) {
		return m.Classes[cls]
	}
	return strconv.Itoa(cls)
}

func splitSet(csv string) map[string]bool {
	set := map[string]bool{}
	for _, s := range strings.Split(csv, ",") {
		if s = strings.TrimSpace(s); s != "" {
			set[s] = true
		}
	}
	return set
}
