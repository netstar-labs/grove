// Command grove trains and applies gradient-boosted-tree models over any CSV
// feature matrix (numeric columns + a categorical target). Subcommands:
//
//	grove train   -in data.csv -target type [-ignore source,rule_score] -out model.json [-rowweight col] [-earlystop N [-valgroup col]] [-increasing a,b] [-decreasing c]
//	grove predict -model model.json -in data.csv
//	grove eval    -model model.json -in data.csv -target type
//	grove info    -model model.json
//	grove why     -model model.json -in rows.csv [-row N | -source S] [-cut 0.5]
//	grove sweep   -model model.json -in rows.csv -row N -feature name [-cut 0.5]
//	grove viz     -model model.json -in rows.csv (-row N | -source S) -o row.html [-feature a,b] [-cut 0.5]
//	grove viz     -model model.json [-in rows.csv] -o model.html
//	grove tune    -model model.json -in heldout.csv -target type [-metric f1] [-bins 10]
//	grove calibrate -model model.json -in calib.csv -target type [-alpha 0.1] [-mode class]
//	grove coverage  -model model.json -in test.csv -target type
//	grove counterfactual -model model.json -in rows.csv -row N [-fixed a,b] [-target class]
//	grove serve   -http 127.0.0.1:8080 [-unix /run/grove.sock] -dir models
//	grove mcp     -dir models
//	grove version
//
// The CSV path (train/predict/eval) is classification: train auto-selects binary
// (2 classes) or multiclass (>2). Non-feature columns are dropped with -ignore;
// the remaining numeric columns are the features, and their names are stored in
// the model so predict/eval align columns by name. Regression is reached through
// the library or the serve/mcp connectors.
package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"log"
	"maps"
	"math"
	"net"
	"os"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/netstar-labs/grove"
	"github.com/netstar-labs/grove/pkg/mcp"
	"github.com/netstar-labs/grove/pkg/serve"
)

// stamped by build/grove via -ldflags -X.
var (
	version = "dev"
	build   = "none"
)

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	var err error
	switch os.Args[1] {
	case "train":
		err = train(os.Args[2:])
	case "predict":
		err = predict(os.Args[2:])
	case "eval":
		err = eval(os.Args[2:])
	case "info":
		err = info(os.Args[2:])
	case "why":
		err = why(os.Args[2:])
	case "sweep":
		err = sweep(os.Args[2:])
	case "viz":
		err = vizCmd(os.Args[2:])
	case "tune":
		err = tune(os.Args[2:])
	case "calibrate":
		err = calibrate(os.Args[2:])
	case "coverage":
		err = coverage(os.Args[2:])
	case "counterfactual":
		err = counterfactual(os.Args[2:])
	case "serve":
		err = serveCmd(os.Args[2:])
	case "mcp":
		err = mcpCmd(os.Args[2:])
	case "version", "-version", "--version":
		fmt.Printf("grove %s (%s)\n", version, build)
	default:
		usage()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, errLine(err))
		os.Exit(1)
	}
}

// errLine is what main prints for a failed command, safe to print: an error
// can carry a name from a model or a CSV.
func errLine(err error) string {
	return "grove: " + termSafe(strings.TrimPrefix(err.Error(), "grove: "))
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: grove <train|predict|eval|info|why|sweep|viz|counterfactual|tune|calibrate|coverage|serve|mcp|version> [flags]  (see -h on each)")
	os.Exit(2)
}

// serveCmd runs the HTTP and/or unix-socket connector: POST /train, /predict,
// /why, /sweep, /counterfactual, /tune, /calibrate, /coverage, /save, /load and
// GET /model over the shared serve core.
func serveCmd(args []string) error {
	fs := flagset("serve")
	httpAddr := fs.String("http", "127.0.0.1:8080", "HTTP listen address (loopback by default — it has no auth; use :8080 to expose)")
	unixPath := fs.String("unix", "", "unix socket path (empty to disable)")
	dir := fs.String("dir", "models", "model save/load directory")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *httpAddr == "" && *unixPath == "" {
		return fmt.Errorf("serve: enable at least one of -http / -unix")
	}

	srv := serve.New(*dir)
	srv.Log = opLog()
	h := srv.Handler()
	errc := make(chan error, 2)
	if *unixPath != "" {
		ln, err := listenUnix(*unixPath)
		if err != nil {
			return err
		}
		defer ln.Close()
		fmt.Fprintf(os.Stderr, "grove: serving on unix %s (models: %s)\n", *unixPath, *dir)
		go func() { errc <- newHTTPServer("", h).Serve(ln) }()
	}
	if *httpAddr != "" {
		fmt.Fprintf(os.Stderr, "grove: serving on http %s (models: %s)\n", *httpAddr, *dir)
		go func() { errc <- newHTTPServer(*httpAddr, guardHost(*httpAddr, h)).ListenAndServe() }()
	}
	return <-errc
}

// opLog is the operator's log for serve and mcp: model changes and saves, on
// stderr, timestamped.
func opLog() *log.Logger { return log.New(os.Stderr, "grove: ", log.LstdFlags|log.Lmsgprefix) }

// listenUnix listens on a unix socket at path. It clears away only a stale
// socket: a file that is not a socket, or a socket another server still
// answers on, is refused and left alone.
func listenUnix(path string) (net.Listener, error) {
	fi, err := os.Lstat(path)
	switch {
	case os.IsNotExist(err):
	case err != nil:
		return nil, err
	case fi.Mode()&os.ModeSocket == 0:
		return nil, fmt.Errorf("-unix %s exists and is not a socket", path)
	default:
		if c, err := net.Dial("unix", path); err == nil {
			c.Close()
			return nil, fmt.Errorf("another server is listening on %s", path)
		}
		if err := os.Remove(path); err != nil {
			return nil, err
		}
	}
	return net.Listen("unix", path)
}

// mcpCmd runs the MCP stdio connector for AI agents.
func mcpCmd(args []string) error {
	fs := flagset("mcp")
	dir := fs.String("dir", "models", "model save/load directory")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	m := mcp.New(*dir)
	m.Log = opLog() // stderr: stdout carries the protocol
	return m.Serve(os.Stdin, os.Stdout)
}

// ---- train -----------------------------------------------------------------

func train(args []string) error {
	fs := flagset("train")
	in := fs.String("in", "", "input CSV with header (required); an empty cell is a missing value")
	target := fs.String("target", "", "name of the label column (required)")
	ignore := fs.String("ignore", "source,rule_score", "comma list of columns to drop (a name you give that is not in the header is an error)")
	out := fs.String("out", "model.json", "output model path")
	rounds := fs.Int("rounds", 100, "boosting rounds")
	depth := fs.Int("depth", 6, "max tree depth")
	lr := fs.Float64("lr", 0.1, "learning rate")
	subsample := fs.Float64("subsample", 1.0, "row subsample fraction")
	earlyStop := fs.Int("earlystop", 0, "stop after N rounds without val-loss improvement (0=off, below 0 is an error)")
	valFrac := fs.Float64("valfrac", 0.1, "validation hold-out fraction (used with -earlystop)")
	valGroup := fs.String("valgroup", "", "column naming each row's group: the -earlystop hold-out takes whole groups (the column is not a feature)")
	rowWeight := fs.String("rowweight", "", "column giving each row's weight in the loss: finite, not negative, 0 leaves the row out (the column is not a feature); weights scale the hessian a split needs, so keep them near 1 or above")
	increasing := fs.String("increasing", "", "comma list of features P(the second class) may only rise with, all else held (two-class targets)")
	decreasing := fs.String("decreasing", "", "comma list of features P(the second class) may only fall with, all else held (two-class targets)")
	seed := fs.Int64("seed", 1, "RNG seed (0 takes the default, 1)")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *in == "" || *target == "" {
		return fmt.Errorf("train needs -in and -target")
	}
	if err := notInput("-out", *out, "-in", *in); err != nil {
		return err
	}
	// grove.Params swaps an out-of-range value for its default without an
	// error, so refuse them here. A NaN passes and is rejected by the library.
	switch {
	case *rounds < 1:
		return fmt.Errorf("-rounds must be >= 1")
	case *depth < 1:
		return fmt.Errorf("-depth must be >= 1")
	case *lr <= 0:
		return fmt.Errorf("-lr must be > 0")
	case *subsample <= 0 || *subsample > 1:
		return fmt.Errorf("-subsample must be > 0 and <= 1")
	case *earlyStop < 0:
		return fmt.Errorf("-earlystop must be >= 0 (0 is off)")
	case *valFrac < 0 || *valFrac > 0.5:
		return fmt.Errorf("-valfrac must be from 0 to 0.5")
	}

	header, rows, lines, err := readCSV(*in)
	if err != nil {
		return err
	}
	drop := splitSet(*ignore)
	ignoreGiven := false
	fs.Visit(func(f *flag.Flag) { ignoreGiven = ignoreGiven || f.Name == "ignore" })
	if ignoreGiven { // the default list names columns a file may not have
		for _, name := range slices.Sorted(maps.Keys(drop)) {
			if !slices.Contains(header, name) {
				return fmt.Errorf("-ignore column %q not in header", name)
			}
		}
	}
	gCol := -1
	if *valGroup != "" {
		if *earlyStop <= 0 {
			return fmt.Errorf("-valgroup needs -earlystop")
		}
		if *valGroup == *target {
			return fmt.Errorf("-valgroup %q is the target column", *valGroup)
		}
		if gCol = slices.Index(header, *valGroup); gCol < 0 {
			return fmt.Errorf("-valgroup column %q not in header", *valGroup)
		}
		drop[*valGroup] = true
	}
	wCol := -1
	if *rowWeight != "" {
		switch {
		case *rowWeight == *target:
			return fmt.Errorf("-rowweight %q is the target column", *rowWeight)
		case *rowWeight == *valGroup:
			return fmt.Errorf("-rowweight and -valgroup both name column %q", *rowWeight)
		}
		if wCol = slices.Index(header, *rowWeight); wCol < 0 {
			return fmt.Errorf("-rowweight column %q not in header", *rowWeight)
		}
		drop[*rowWeight] = true
	}
	featCols, featNames, tCol, err := columns(header, *target, drop)
	if err != nil {
		return err
	}

	if err := trimLabels(rows, lines, tCol, *target); err != nil {
		return err
	}
	// encode labels (sorted for determinism)
	classes := distinctSorted(rows, tCol)
	classIdx := map[string]int{}
	for i, c := range classes {
		classIdx[c] = i
	}
	if len(classes) < 2 {
		return fmt.Errorf("target %q has %d classes, need >= 2", *target, len(classes))
	}

	X := make([][]float64, len(rows))
	y := make([]float64, len(rows))
	for i, r := range rows {
		x, err := features(header, r, featCols)
		if err != nil {
			return fmt.Errorf("line %d: %w", lines[i], err)
		}
		X[i] = x
		y[i] = float64(classIdx[r[tCol]])
	}

	p := grove.Params{
		Rounds: *rounds, MaxDepth: *depth, LearningRate: *lr,
		Subsample: *subsample, Seed: *seed,
		EarlyStop: *earlyStop, ValFraction: *valFrac,
	}
	var groupIDs []int
	groups := map[string]int{}
	if gCol >= 0 {
		groupIDs = make([]int, len(rows))
		for i, r := range rows {
			name := strings.TrimSpace(r[gCol])
			if name == "" {
				return fmt.Errorf("line %d: column %q: empty; every row needs a group", lines[i], *valGroup)
			}
			g, ok := groups[name]
			if !ok {
				g = len(groups)
				groups[name] = g
			}
			groupIDs[i] = g
		}
		if len(groups) < 2 {
			return fmt.Errorf("-valgroup %q has one distinct value; it needs at least two groups", *valGroup)
		}
	}
	var weights []float64
	if wCol >= 0 {
		weights = make([]float64, len(rows))
		for i, r := range rows {
			s := strings.TrimSpace(r[wCol])
			if s == "" {
				return fmt.Errorf("line %d: column %q: empty; every row needs a weight", lines[i], *rowWeight)
			}
			v, err := strconv.ParseFloat(s, 64)
			if err != nil || !(v >= 0) || math.IsInf(v, 1) {
				return fmt.Errorf("line %d: column %q: %q is not a finite weight of 0 or more", lines[i], *rowWeight, s)
			}
			weights[i] = v
		}
	}
	if len(classes) == 2 {
		// sorted distinct classes map to {0,1}, so y is already 0/1
		p.Objective = grove.Binary
	} else {
		p.Objective, p.NumClass = grove.Multiclass, len(classes)
	}
	notFeature := map[string]string{*target: "is the target column"}
	for name := range splitSet(*ignore) {
		notFeature[name] = "is ignored (-ignore)"
	}
	for flag, name := range map[string]string{"-valgroup": *valGroup, "-rowweight": *rowWeight} {
		if name != "" {
			notFeature[name] = "is the " + flag + " column, not a feature"
		}
	}
	mono, err := monotone(featNames, *increasing, *decreasing, notFeature)
	if err != nil {
		return err
	}
	if mono != nil && len(classes) != 2 {
		return fmt.Errorf("-increasing and -decreasing need a two-class target; %q has %d classes", *target, len(classes))
	}

	m, err := grove.FitWith(X, y, grove.Options{Params: p, Groups: groupIDs, Weights: weights, Monotone: mono})
	if err != nil {
		return err
	}
	m.FeatureNames = featNames
	m.Classes = classes

	if err := m.SaveFile(*out); err != nil {
		return err
	}
	fmt.Printf("trained %s model: %d rows, %d features, %d classes %v, %d trees -> %s\n",
		p.Objective, len(X), len(featNames), len(classes), termSafeAll(classes), m.TreeCount(), *out)
	pv := m.Provenance
	if pv.ValGroups > 0 {
		fmt.Printf("early-stopping hold-out: %d of %d groups (%d rows)\n", pv.ValGroups, len(groups), pv.Rows-pv.TrainRows-pv.ZeroWeightRows)
	}
	if weights != nil {
		var sum float64
		for _, v := range weights {
			sum += v
		}
		fmt.Printf("row weights from %q: mean %.4g", *rowWeight, sum/float64(len(weights)))
		if pv.ZeroWeightRows > 0 {
			fmt.Printf("; %d training rows weigh 0 and grew nothing", pv.ZeroWeightRows)
		}
		fmt.Println()
		if !slices.ContainsFunc(m.Importance(), func(g float64) bool { return g > 0 }) {
			// MinChildWeight is 1 and counts weighted hessian
			fmt.Println("WARNING: no tree split; each side of a split needs a summed weighted hessian of at least 1, so weights far below 1 can stop every split: scale them up")
		}
	}
	for j, r := range m.Ranges {
		if r.Seen == 0 { // an empty column, likely a bad export: it can never split
			fmt.Printf("WARNING: column %q is empty in every training row, so the model cannot use it: fix the data or drop it with -ignore\n", termSafe(featNames[j]))
		}
	}
	printImportance(m)
	return nil
}

// monotone turns -increasing and -decreasing into one constraint per feature
// (+1, -1, 0), or nil when both are empty.
// monotone turns -increasing and -decreasing into one constraint per feature;
// notFeature says why a column that is not a feature is not one.
func monotone(featNames []string, increasing, decreasing string, notFeature map[string]string) ([]int, error) {
	if strings.TrimSpace(increasing) == "" && strings.TrimSpace(decreasing) == "" {
		return nil, nil
	}
	mono := make([]int, len(featNames))
	seen := map[string]string{}
	for _, l := range []struct {
		flag, list string
		c          int
	}{{"-increasing", increasing, 1}, {"-decreasing", decreasing, -1}} {
		names := splitSet(l.list)
		if strings.TrimSpace(l.list) != "" && len(names) == 0 {
			return nil, fmt.Errorf("%s %q names no feature", l.flag, l.list)
		}
		for _, name := range slices.Sorted(maps.Keys(names)) {
			if prev, ok := seen[name]; ok {
				return nil, fmt.Errorf("%q is in both %s and %s", name, prev, l.flag)
			}
			seen[name] = l.flag
			f := slices.Index(featNames, name)
			if f < 0 {
				if why, ok := notFeature[name]; ok {
					return nil, fmt.Errorf("%s %q %s", l.flag, name, why)
				}
				return nil, fmt.Errorf("%s %q is not a feature (features: %s)", l.flag, name, strings.Join(featNames, ","))
			}
			mono[f] = l.c
		}
	}
	return mono, nil
}

func printImportance(m *grove.Model) {
	imp := m.Importance()
	type fi struct {
		name string
		gain float64
	}
	fis := make([]fi, len(imp))
	for i, g := range imp {
		fis[i] = fi{featName(m, i), g}
	}
	sort.Slice(fis, func(i, j int) bool { return fis[i].gain > fis[j].gain })
	fmt.Println("top features by gain:")
	for i := 0; i < len(fis) && i < 10; i++ {
		if fis[i].gain == 0 {
			break
		}
		fmt.Printf("  %-28s %.1f\n", fis[i].name, fis[i].gain)
	}
}

// ---- predict ---------------------------------------------------------------

func predict(args []string) error {
	fs := flagset("predict")
	modelPath := fs.String("model", "model.json", "model path")
	in := fs.String("in", "", "input CSV with header (required); an empty cell is a missing value")
	assess := fs.Bool("assess", false, "add a status column: determined, unresolved or outsideScope, with reasons")
	set := fs.Bool("set", false, "add a set column: the conformal prediction set, {a|b}; {} is empty; a regression model's interval [lo, hi] (needs a calibrated model)")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *in == "" {
		return fmt.Errorf("predict needs -in")
	}
	m, header, rows, lines, cols, err := loadModelAndRows(*modelPath, *in)
	if err != nil {
		return err
	}
	srcCol := slices.Index(header, "source")
	if *set && m.Conformal == nil {
		return grove.ErrNoConformal
	}

	w := csv.NewWriter(os.Stdout)
	defer w.Flush()
	head := []string{"source", "predicted", "probability"}
	if *assess {
		head = append(head, "status")
	}
	if *set {
		head = append(head, "set")
	}
	if err := w.Write(head); err != nil {
		return err
	}
	for i, r := range rows {
		x, err := features(header, r, cols)
		if err != nil {
			return fmt.Errorf("line %d: %w", lines[i], err)
		}
		src := ""
		if srcCol >= 0 {
			src = sheetSafe(termSafe(r[srcCol]))
		}
		var rec []string
		if m.Objective == grove.Regression { // the value; no probability
			rec = []string{src, strconv.FormatFloat(m.PredictValue(x), 'g', -1, 64), ""}
		} else {
			cls, p := m.PredictClassProba(x) // one ensemble pass for class + probability
			rec = []string{src, sheetSafe(className(m, cls)), strconv.FormatFloat(p, 'f', 4, 64)}
		}
		if *assess {
			a, err := m.Assess(x)
			if err != nil {
				return err
			}
			st := a.Status.String()
			for _, is := range a.Issues {
				st += "; " + termSafe(is.Name) + ": " + termSafe(is.Reason)
			}
			rec = append(rec, st)
		}
		if *set && m.Objective == grove.Regression {
			lo, hi, err := m.PredictInterval(x)
			if err != nil {
				return err
			}
			rec = append(rec, "["+fmtNum(lo)+", "+fmtNum(hi)+"]")
		} else if *set {
			ps, err := m.PredictSet(x)
			if err != nil {
				return err
			}
			rec = append(rec, fmtSet(m, ps))
		}
		if err := w.Write(rec); err != nil {
			return err
		}
	}
	w.Flush()
	return w.Error()
}

// ---- eval ------------------------------------------------------------------

func eval(args []string) error {
	fs := flagset("eval")
	modelPath := fs.String("model", "model.json", "model path")
	in := fs.String("in", "", "input CSV with header (required); an empty cell is a missing value")
	target := fs.String("target", "", "label column to score against (required)")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *in == "" || *target == "" {
		return fmt.Errorf("eval needs -in and -target")
	}
	m, header, rows, lines, cols, err := loadModelAndRows(*modelPath, *in)
	if err != nil {
		return err
	}
	if m.Objective == grove.Regression {
		return fmt.Errorf("eval reads class labels; evaluate a regression model through the library or the connectors")
	}
	// eval matches a label to a class by name; a repeated name would credit
	// every row of the class to its first index.
	if seen := map[string]bool{}; len(m.Classes) > 0 {
		for _, c := range m.Classes {
			if seen[c] {
				return fmt.Errorf("model class name %q appears more than once (classes %v); eval cannot tell them apart", c, m.Classes)
			}
			seen[c] = true
		}
	}
	if len(rows) == 0 {
		return fmt.Errorf("no data rows in %s", *in)
	}
	tCol := slices.Index(header, *target)
	if tCol < 0 {
		return fmt.Errorf("target column %q not found", *target)
	}
	if err := trimLabels(rows, lines, tCol, *target); err != nil {
		return err
	}

	named := len(m.Classes) > 0
	classes := m.Classes
	var X [][]float64
	var y []float64
	if !named { // a model loaded without stored class names
		classes = distinctSorted(rows, tCol)
	} else if X, y, err = labelled(m, header, rows, lines, cols, *target); err != nil {
		return err // a label that is not a class would be scored in n only
	}

	nC := len(classes)
	tp, fp, fn, support := make([]int, nC), make([]int, nC), make([]int, nC), make([]int, nC)
	correct := 0
	var logloss float64
	confusion := map[string]int{}
	for i, r := range rows {
		x, err := features(header, r, cols)
		if err != nil {
			return fmt.Errorf("line %d: %w", lines[i], err)
		}
		predIdx := m.PredictClass(x)
		predName := rawClassName(m, predIdx)
		actual := r[tCol]
		aIdx := slices.Index(classes, actual)
		if predName == actual {
			correct++
		}
		confusion[actual+"→"+predName]++
		if aIdx >= 0 {
			support[aIdx]++
			logloss += -math.Log(clampProb(m.ProbOf(m.Predict(x), aIdx)))
			// When classes is m.Classes (the normal case) AND predIdx is
			// actually in range for it, predName was produced from
			// classes[predIdx], so the index is already in hand — re-deriving
			// it by searching for predName back in classes is a redundant
			// O(nC) search. Nothing enforces len(m.Classes) == m.NumClass
			// though (a model can be trained/loaded with fewer stored class
			// names than classes), so predIdx isn't always a valid index into
			// classes even when named — fall back to the search (which
			// correctly reports "not found" via -1) rather than index out of
			// bounds. The fallback branch (classes rebuilt from the data's
			// own label order) always needs the search regardless.
			pIdx := predIdx
			if !named || pIdx >= nC {
				pIdx = slices.Index(classes, predName)
			}
			if pIdx == aIdx {
				tp[aIdx]++
			} else {
				if pIdx >= 0 {
					fp[pIdx]++
				}
				fn[aIdx]++
			}
		}
	}

	n := len(rows)
	if !named {
		fmt.Println("in-sample check: not available (the model stores no class names to match labels against)")
	} else {
		printOverlap(m, X, y)
	}
	fmt.Printf("accuracy: %.4f (%d/%d)\n", float64(correct)/float64(n), correct, n)
	fmt.Printf("log loss: %.4f\n", logloss/float64(n))
	fmt.Printf("%-18s %9s %9s %9s %8s\n", "class", "precision", "recall", "f1", "support")
	var macroF1 float64
	for c := 0; c < nC; c++ {
		prec := ratio(tp[c], tp[c]+fp[c])
		rec := ratio(tp[c], tp[c]+fn[c])
		f1 := 0.0
		if prec+rec > 0 {
			f1 = 2 * prec * rec / (prec + rec)
		}
		macroF1 += f1
		fmt.Printf("%-18s %9.3f %9.3f %9.3f %8d\n", truncStr(classes[c], 18), prec, rec, f1, support[c])
	}
	if nC > 0 {
		fmt.Printf("macro-F1: %.4f\n", macroF1/float64(nC))
	}
	fmt.Println("actual→predicted:")
	for _, k := range slices.Sorted(maps.Keys(confusion)) {
		fmt.Printf("  %-28s %d\n", termSafe(k), confusion[k])
	}
	return nil
}

func clampProb(p float64) float64 { return max(1e-15, min(1, p)) }

func ratio(a, b int) float64 {
	if b == 0 {
		return 0
	}
	return float64(a) / float64(b)
}

// truncStr cuts s to w bytes and makes it safe to print.
func truncStr(s string, w int) string {
	if len(s) > w {
		s = s[:w]
	}
	return termSafe(s)
}
