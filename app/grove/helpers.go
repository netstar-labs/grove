package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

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
// one class, and refuses an empty label. lines[i] is the file line row i
// starts on.
func trimLabels(rows [][]string, lines []int, tCol int, target string) error {
	for i, r := range rows {
		if r[tCol] = strings.TrimSpace(r[tCol]); r[tCol] == "" {
			return fmt.Errorf("line %d: column %q: empty; every row needs a label", lines[i], target)
		}
	}
	return nil
}

func flagset(name string) *flag.FlagSet { return flag.NewFlagSet(name, flag.ExitOnError) }

// notInput refuses an output path that is the same file as one of the
// command's inputs (by os.SameFile, so a link to the input counts too):
// writing it would replace the input. ins alternates an input's flag and its
// path. An output that does not exist yet, or -, is never an input.
func notInput(outFlag, out string, ins ...string) error {
	if out == "" || out == "-" {
		return nil
	}
	o, err := os.Stat(out)
	if err != nil {
		return nil
	}
	for i := 0; i+1 < len(ins); i += 2 {
		if ins[i+1] == "" {
			continue
		}
		if fi, err := os.Stat(ins[i+1]); err == nil && os.SameFile(o, fi) {
			return fmt.Errorf("%s %q is the %s file: writing it would replace that input; give another path", outFlag, out, ins[i])
		}
	}
	return nil
}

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

// maxFields is the most fields one CSV record may have. The standard reader
// parses a whole record before it returns it, at about 48 bytes of memory per
// input byte for tiny fields, so one long line could take a gigabyte. Every
// example dataset has 13 columns or fewer; 65536 is far above any dataset the
// CLI trains in memory, and a record at the cap takes a few MB.
var maxFields = 1 << 16

// fieldCap passes r through and fails the read, with the line number, as soon
// as one line holds more than maxFields fields, which the reader would
// otherwise parse whole. It counts commas, quoted or not, so a quoted cell with
// tens of thousands of commas is refused too.
type fieldCap struct {
	r      io.Reader
	line   int // line of the next byte, from 1
	commas int // commas so far on this line
}

func (f *fieldCap) Read(p []byte) (int, error) {
	n, err := f.r.Read(p)
	for i, b := range p[:n] {
		switch b {
		case '\n':
			f.line++
			f.commas = 0
		case ',':
			if f.commas++; f.commas >= maxFields {
				return i, fmt.Errorf("line %d: more than %d fields in one record; split the file or drop columns", f.line, maxFields)
			}
		}
	}
	return n, err
}

// readCSV loads a CSV with a header row, returning the header and data rows.
// lines[i] is the line of the file that rows[i] starts on. It is not i+2: the
// reader skips blank lines, and a quoted cell can span several lines.
func readCSV(path string) (header []string, rows [][]string, lines []int, err error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, nil, err
	}
	defer f.Close()
	var recs [][]string
	var recLines []int
	r := csv.NewReader(&fieldCap{r: f, line: 1})
	for {
		rec, err := r.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, nil, nil, err
		}
		line, _ := r.FieldPos(0)
		recs, recLines = append(recs, rec), append(recLines, line)
	}
	if len(recs) == 0 {
		return nil, nil, nil, fmt.Errorf("%s: no header row", path)
	}
	// Excel's "CSV UTF-8" starts the file with a byte-order mark; it is not
	// part of the first column's name.
	recs[0][0] = strings.TrimPrefix(recs[0][0], "\uFEFF")
	seen := map[string]bool{}
	for _, h := range recs[0] {
		if seen[h] {
			return nil, nil, nil, fmt.Errorf("duplicate column %q in header", h)
		}
		seen[h] = true
	}
	return recs[0], recs[1:], recLines[1:], nil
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

// features extracts a numeric feature vector from a row at the given columns.
// An empty cell is a missing value (NaN), as null is over HTTP and MCP. A
// non-numeric cell is refused, and so is NaN or Inf written out: text that
// names a value the CSV would otherwise carry is more likely a bad export
// than a deliberate missing value. Errors name the column by its header.
func features(header, row []string, cols []int) ([]float64, error) {
	x := make([]float64, len(cols))
	for j, c := range cols {
		cell := strings.TrimSpace(row[c])
		if cell == "" {
			x[j] = math.NaN()
			continue
		}
		v, err := strconv.ParseFloat(cell, 64)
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

// loadModelAndRows is the shared predict/eval prelude: open the model, read the
// input CSV, and align its columns to the model's feature names.
func loadModelAndRows(modelPath, in string) (m *grove.Model, header []string, rows [][]string, lines []int, cols []int, err error) {
	if m, err = grove.LoadFile(modelPath); err != nil {
		return
	}
	if header, rows, lines, err = readCSV(in); err != nil {
		return
	}
	cols, err = alignFeatures(header, m.FeatureNames)
	return
}

// termSafe returns s with every control character (C0, DEL and C1, tab and
// newline included) and every invalid UTF-8 byte replaced by U+FFFD, so a name
// or cell from a model file or a CSV cannot write escape sequences (set the
// terminal title, move the cursor) when it is printed. Other Unicode stays.
func termSafe(s string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsControl(r) {
			return utf8.RuneError
		}
		return r
	}, s)
}

// termSafeAll is termSafe on each of names, for printing a list.
func termSafeAll(names []string) []string {
	out := make([]string, len(names))
	for i, s := range names {
		out[i] = termSafe(s)
	}
	return out
}

// sheetSafe returns the text cell s with a leading ' when a spreadsheet would
// read it as a formula: one starting with =, +, @, tab or CR, or with - unless
// the whole cell is a number. Only text cells go through it, never numbers.
func sheetSafe(s string) string {
	if s == "" {
		return s
	}
	switch s[0] {
	case '=', '+', '@', '\t', '\r':
		return "'" + s
	case '-':
		if _, err := strconv.ParseFloat(s, 64); err != nil {
			return "'" + s
		}
	}
	return s
}

// className names class cls for output, safe to print. Use rawClassName to
// compare it with a label.
func className(m *grove.Model, cls int) string { return termSafe(rawClassName(m, cls)) }

func rawClassName(m *grove.Model, cls int) string {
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
