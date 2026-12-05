package main

import (
	"encoding/csv"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// The walkthroughs in example/data quote this CLI's output. These tests rerun
// their key steps and check that each line below is both in the real output
// and quoted in the README, so a change to grove that moves one, or an edit to
// the README that changes one, fails here: rerun the walkthrough and update
// the README.

func datasetDir(name string) string { return filepath.Join("..", "..", "example", "data", name) }

// run calls a command with stdout captured and fails on an error.
func run(t *testing.T, cmd func([]string) error, args ...string) string {
	t.Helper()
	out, err := capture(t, func() error { return cmd(args) })
	if err != nil {
		t.Fatalf("%v: %v\n%s", args, err, out)
	}
	return out
}

// readme returns a walkthrough README's text.
func readme(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// wantLines checks that out holds each line, and that quoted (a README's text,
// or "" for a line it does not quote) quotes it. A line ending in "\n" must end
// there in out too.
func wantLines(t *testing.T, step, out, quoted string, lines ...string) {
	t.Helper()
	for _, l := range lines {
		if !strings.Contains(out, l) {
			t.Errorf("%s: output lacks %q (update the walkthrough README if grove changed):\n%s", step, l, out)
		}
		if quoted != "" && !strings.Contains(quoted, strings.TrimSuffix(l, "\n")) {
			t.Errorf("%s: the README does not quote %q", step, l)
		}
	}
}

// rowBlock is the part of why's output for one row.
func rowBlock(out, source string) string {
	i := strings.Index(out, "("+source+")")
	if i < 0 {
		return ""
	}
	rest := out[i:]
	if j := strings.Index(rest[1:], "\nrow "); j >= 0 {
		return rest[:j+1]
	}
	return rest
}

func TestPhishingWalkthrough(t *testing.T) {
	d := datasetDir("phishing")
	in := func(f string) string { return filepath.Join(d, f) }
	q := readme(t, in("README.md"))
	model := filepath.Join(t.TempDir(), "model.json")
	wantLines(t, "train", run(t, train, "-in", in("train.csv"), "-target", "label", "-ignore", "source,url", "-rounds", "200", "-depth", "4", "-out", model), q,
		"trained binary model: 3000 rows, 7 features, 2 classes [legit phish], 200 trees",
		"url_length                   1961.5", "has_https                    10.4")
	wantLines(t, "eval", run(t, eval, "-model", model, "-in", in("test.csv"), "-target", "label"), q,
		"accuracy: 0.9840 (1476/1500)", "phish→legit                  22")
	wantLines(t, "tune", run(t, tune, "-model", model, "-in", in("calib.csv"), "-target", "label", "-metric", "precision", "-min-precision", "0.98"), q,
		"predict phish when P(phish) >= 0.575037 (log-odds 0.302433)",
		"at the best cut          TP 175  FP 3  TN 1287  FN 35")
	wantLines(t, "calibrate", run(t, calibrate, "-model", model, "-in", in("calib.csv"), "-target", "label", "-alpha", "0.1"), q,
		"legit                    1290  0.946633", "phish                     210  0.0138539")
	wantLines(t, "coverage", run(t, coverage, "-model", model, "-in", in("test.csv"), "-target", "label"), q,
		"phish                     189      179    94.71%\n",
		"sets: 1114 with one class, 386 with two or more, 0 empty; mean size",
		"{legit} alone             815 rows, 805 truly legit (98.77%)",
		"{phish} alone             299 rows, 169 truly phish (56.52%)")
	wantLines(t, "predict", run(t, predict, "-model", model, "-in", in("test.csv"), "-assess", "-set"), q,
		"source,predicted,probability,status,set\n",
		"test-00002,legit,0.9861,determined,{legit|phish}\n",
		"test-00004,phish,0.9925,determined,{phish}\n")

	w := run(t, why, "-model", model, "-in", in("review.csv"), "-top", "3")
	wantLines(t, "why fastflux", rowBlock(w, "fastflux"), q, "predicted phish, P(phish) = 0.9906",
		"why (Shapley values, log-odds of phish: bias -1.9400, total +4.6534):",
		"    +4.2231  domain_age_days = 12\n", "    +2.3054  ip_count = 14\n",
		"domain_age_days      12: up past 58.5 -> legit", "ip_count             14: down to 5.5 -> legit")
	wantLines(t, "why lookalike", rowBlock(w, "lookalike"), "", "url_length           97: down to 89.5 -> legit", "num_subdomains       3: down to 2.5 -> legit")
	wantLines(t, "why both", rowBlock(w, "both"), q, "none: no single-feature change flips this row")
	wantLines(t, "why nearmiss", rowBlock(w, "nearmiss"), q, "none: no single-feature change flips this row")
	wantLines(t, "why oldsite", rowBlock(w, "oldsite"), q, "P(phish) = 0.0538", "set at 90%: {phish}")
	wantLines(t, "why ancient", rowBlock(w, "ancient"), q, "status: outsideScope", "domain_age_days = 12000: above training maximum 6993")
	wantLines(t, "why noips", rowBlock(w, "noips"), q, "status: unresolved", "ip_count             missing: filled in as (5.5, +inf) -> phish")

	wantLines(t, "sweep", run(t, sweep, "-model", model, "-in", in("review.csv"), "-source", "borderline", "-feature", "domain_age_days"), q,
		"(51.5, 58.5]                       phish                0.8760  <- this row",
		"(58.5, 64.5]                       legit                0.0236  * class changes")
	wantLines(t, "counterfactual both fixed", run(t, counterfactual, "-model", model, "-in", in("review.csv"), "-source", "both", "-fixed", "domain_age_days,cert_age_days", "-n", "2"), q,
		"1. cost 0.4421: ip_count 12 -> 5.5 (any of (4.5, 5.5]) and num_subdomains 3 -> 2.5 (any of (1.5, 2.5]) -> legit, P(phish) = 0.1385",
		"search complete: 6175 changed rows scored")
	wantLines(t, "counterfactual both", run(t, counterfactual, "-model", model, "-in", in("review.csv"), "-source", "both", "-n", "3"), q,
		"1. cost 0.1028: domain_age_days 20 -> just above 39.5 (any of (39.5, 51.5]) and num_subdomains 3 -> 2.5")
	wantLines(t, "counterfactual nearmiss", run(t, counterfactual, "-model", model, "-in", in("review.csv"), "-source", "nearmiss", "-target", "phish", "-n", "2"), q,
		"1. cost 0.08202: domain_age_days 80 -> 58.5 (any of (51.5, 58.5]) and ip_count 4 -> just above 5.5 (any of (5.5, 6.5]) -> phish, P(phish) = 0.7200")
}

func TestSensorsWalkthrough(t *testing.T) {
	d := datasetDir("sensors")
	in := func(f string) string { return filepath.Join(d, f) }
	q := readme(t, in("README.md"))
	model := filepath.Join(t.TempDir(), "model.json")
	wantLines(t, "train", run(t, train, "-in", in("train.csv"), "-target", "state", "-rounds", "150", "-depth", "4", "-out", model), q,
		"3 classes [bearing_wear normal overheat], 450 trees")
	wantLines(t, "eval", run(t, eval, "-model", model, "-in", in("test.csv"), "-target", "state"), q, "accuracy: 0.8027 (1204/1500)")
	run(t, calibrate, "-model", model, "-in", in("calib.csv"), "-target", "state", "-alpha", "0.1")
	wantLines(t, "coverage", run(t, coverage, "-model", model, "-in", in("test.csv"), "-target", "state"), q,
		"overheat                  143      119    83.22%\n",
		"sets: 972 with one class, 528 with two or more, 0 empty; mean size",
		"{normal} alone            712 rows, 678 truly normal (95.22%)")
	wantLines(t, "predict", run(t, predict, "-model", model, "-in", in("test.csv"), "-assess", "-set"), q,
		"test-00001,normal,0.6828,determined,{bearing_wear|normal}\n",
		"test-00003,normal,0.9051,determined,{bearing_wear|normal}\n")
	w := run(t, why, "-model", model, "-in", in("review.csv"), "-top", "3")
	wantLines(t, "why unclear", rowBlock(w, "unclear"), q, "P = 0.3812", "set at 90%: {bearing_wear|overheat}",
		"why (Shapley values, raw score of bearing_wear: bias -1.9471, total -1.1208):", "    +1.2316  vibration_rms = 4.7\n")
	wantLines(t, "why dropout", rowBlock(w, "dropout"), q, "P = 0.9998", "set at 90%: {normal}", "status: unresolved")
	wantLines(t, "why furnace", rowBlock(w, "furnace"), q, "status: outsideScope", "temperature_c = 140: above training maximum 99.8")
	wantLines(t, "sweep", run(t, sweep, "-model", model, "-in", in("review.csv"), "-source", "steady", "-feature", "temperature_c"), q,
		"(91.45, 93.15]                     overheat             0.6422  * class changes")
}

// csvRows reads a CSV file's rows after the header.
func csvRows(t *testing.T, path string) [][]string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	rows, err := csv.NewReader(strings.NewReader(string(b))).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	return rows[1:]
}

// outputRows parses a command's CSV output, after its header.
func outputRows(t *testing.T, out string) [][]string {
	t.Helper()
	rows, err := csv.NewReader(strings.NewReader(out)).ReadAll()
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	return rows[1:]
}

// countNames counts each feature named in predict -assess statuses, in the
// format of the README's `uniq -c` pipeline.
func countNames(t *testing.T, out string) map[string]string {
	t.Helper()
	n := map[string]int{}
	for _, r := range outputRows(t, out) {
		for _, part := range strings.Split(r[3], ";")[1:] {
			n[strings.SplitN(strings.TrimSpace(part), ":", 2)[0]]++
		}
	}
	lines := map[string]string{}
	for name, c := range n {
		lines[name] = fmt.Sprintf("%4d  %s:", c, name)
	}
	return lines
}

func TestTradingWalkthrough(t *testing.T) {
	d := datasetDir("trading")
	in := func(f string) string { return filepath.Join(d, f) }
	q := readme(t, in("README.md"))
	normalized := map[string]bool{} // the README's lines with runs of spaces squeezed
	for _, l := range strings.Split(q, "\n") {
		normalized[strings.Join(strings.Fields(l), " ")] = true
	}
	b, err := os.ReadFile(in("train.csv"))
	if err != nil {
		t.Fatal(err)
	}
	wantLines(t, "head", string(b), q, strings.SplitAfterN(string(b), "\n", 4)[:3]...)
	for _, f := range []string{"train", "calib", "recent", "test"} {
		n := map[string]int{}
		for _, r := range csvRows(t, in(f+".csv")) {
			n[r[9]]++
		}
		if l := fmt.Sprintf("%s %d buy %d hold %d sell", f, n["buy"], n["hold"], n["sell"]); !normalized[l] {
			t.Errorf("the README's label mix lacks %q", l)
		}
	}
	for f, dates := range map[string]string{"train": "2021 to 2023", "calib": "2024", "recent": "January to June 2025", "test": "July to December 2025"} {
		if l := fmt.Sprintf("| `%s.csv` | %s | %d |", f, dates, len(csvRows(t, in(f+".csv")))); !strings.Contains(q, l) {
			t.Errorf("the README's file table lacks %q", l)
		}
	}
	// Figures the prose derives from the files rather than from grove's output.
	flat := strings.Join(strings.Fields(q), " ")
	share := func(f string, keep func(r []string) bool) (n, of int) {
		rows := csvRows(t, in(f+".csv"))
		for _, r := range rows {
			if keep(r) {
				n++
			}
		}
		return n, len(rows)
	}
	pct := func(n, of int) float64 { return 100 * float64(n) / float64(of) }
	hold := func(r []string) bool { return r[9] == "hold" }
	shufHold, shufN := share("shuffled-test", hold)
	calibHold, calibN := share("calib", hold)
	trainHold, trainN := share("train", hold)
	recentHold, recentN := share("recent", hold)
	testHold, testN := share("test", hold)
	testSell, _ := share("test", func(r []string) bool { return r[9] == "sell" })
	volatile := func(r []string) bool { v, _ := strconv.ParseFloat(r[4], 64); return v > 1.605 }
	trainVol, _ := share("train", volatile)
	trainVolBuy, _ := share("train", func(r []string) bool { return volatile(r) && r[10] == "yes" })
	testVol, _ := share("test", volatile)
	testVolBuy, _ := share("test", func(r []string) bool { return volatile(r) && r[10] == "yes" })
	for _, p := range []string{
		fmt.Sprintf("%.2f%% (%d/%d)", pct(shufHold, shufN), shufHold, shufN),
		fmt.Sprintf("%.2f%% (%d/%d)", pct(calibHold, calibN), calibHold, calibN),
		fmt.Sprintf("`hold` falls from %.0f%% of training rows to %.0f%% in the first half of 2025", pct(trainHold, trainN), pct(recentHold, recentN)),
		fmt.Sprintf("against %.1f%% for always `hold`", pct(testHold, testN)),
		fmt.Sprintf("the %.1f%% of test rows that were sells (%d of %d)", pct(testSell, testN), testSell, testN),
		fmt.Sprintf("%d training rows have `volatility_20d` above 1.605, and none of them was a buy", trainVol),
		fmt.Sprintf("%d of the %d rows are that volatile, and %d of them were buys", testVol, testN, testVolBuy),
	} {
		if !strings.Contains(flat, p) {
			t.Errorf("the README does not say %q", p)
		}
	}
	if trainVolBuy != 0 {
		t.Errorf("%d volatile training rows were buys; the README says none", trainVolBuy)
	}

	tmp := t.TempDir()
	model := func(name string) string { return filepath.Join(tmp, name) }
	common := []string{"-rounds", "100", "-depth", "3"}
	trainOn := func(file, target, ignore, out string) string {
		return run(t, train, append([]string{"-in", in(file), "-target", target, "-ignore", ignore, "-out", model(out)}, common...)...)
	}

	// 1. the shuffled split against the split by date, both with close
	wantLines(t, "train shuffled", trainOn("shuffled-train.csv", "signal", "source,buy", "shuffled.json"), q,
		"trained multiclass model: 6132 rows, 8 features, 3 classes [buy hold sell], 300 trees")
	wantLines(t, "eval shuffled", run(t, eval, "-model", model("shuffled.json"), "-in", in("shuffled-test.csv"), "-target", "signal"), q,
		"accuracy: 0.7295 (1491/2044)", "log loss: 0.6676")
	trainOn("train.csv", "signal", "source,buy", "with-close.json")
	wantLines(t, "eval with close", run(t, eval, "-model", model("with-close.json"), "-in", in("calib.csv"), "-target", "signal"), q,
		"accuracy: 0.6220 (1254/2016)", "log loss: 0.8485")

	// 2. assess names close; without it the date split ties always-hold
	names := countNames(t, run(t, predict, "-model", model("with-close.json"), "-in", in("test.csv"), "-assess"))
	wantLines(t, "assess names", names["close"]+"\n"+names["volatility_20d"], q, " 473  close:", " 295  volatility_20d:")
	var outside int
	for _, r := range outputRows(t, run(t, predict, "-model", model("with-close.json"), "-in", in("calib.csv"), "-assess")) {
		if strings.HasPrefix(r[3], "outsideScope") && strings.Contains(r[3], "close:") {
			outside++
		}
	}
	if outside != 247 || !strings.Contains(q, "247 rows were outside its training price") {
		t.Errorf("2024 rows outside the close range: %d, want 247 as the README says", outside)
	}
	trainOn("shuffled-train.csv", "signal", "source,buy,close", "shuffled-noclose.json")
	wantLines(t, "eval shuffled without close", run(t, eval, "-model", model("shuffled-noclose.json"), "-in", in("shuffled-test.csv"), "-target", "signal"), "",
		"accuracy: 0.7319 (1496/2044)")
	if !strings.Contains(q, "without `close` its accuracy is 0.7319") {
		t.Error("the README does not quote the shuffled score without close")
	}
	wantLines(t, "train", trainOn("train.csv", "signal", "source,buy,close", "model.json"), q,
		"trained multiclass model: 6160 rows, 7 features, 3 classes [buy hold sell], 300 trees")
	wantLines(t, "eval", run(t, eval, "-model", model("model.json"), "-in", in("calib.csv"), "-target", "signal"), q,
		"accuracy: 0.6959 (1403/2016)", "buy                    0.473     0.108     0.175      325",
		"buy→buy                      35\n", "hold→buy                     38\n", "sell→buy                     1\n")

	// 3. the payoff cut, and what it does in each period
	wantLines(t, "train buy", trainOn("train.csv", "buy", "source,signal,close", "buy.json"), q,
		"trained binary model: 6160 rows, 7 features, 2 classes [no yes], 100 trees")
	wantLines(t, "tune", run(t, tune, "-model", model("buy.json"), "-in", in("calib.csv"), "-target", "buy", "-metric", "cost", "-fp-cost", "1", "-fn-cost", "3"), q,
		"best cut for cost: predict yes when P(yes) >= 0.241887 (log-odds -1.14236)",
		"at the best cut          TP 164  FP 268  TN 1423  FN 161",
		"at 0.5, for comparison   TP 33  FP 33  TN 1658  FN 292")
	for _, f := range []string{"calib", "recent", "test"} {
		labels := csvRows(t, in(f+".csv"))
		var rows, up, n, w int
		for i, r := range outputRows(t, run(t, predict, "-model", model("buy.json"), "-in", in(f+".csv"))) {
			p, err := strconv.ParseFloat(r[2], 64)
			if err != nil {
				t.Fatal(err)
			}
			if r[1] != "yes" {
				p = 1 - p
			}
			win := labels[i][10] == "yes"
			rows++
			if win {
				up++
			}
			if p >= 0.241887 {
				n++
				if win {
					w++
				}
			}
		}
		l := fmt.Sprintf("%-7s %4d rows, %4.1f%% winners; %3d buys, %3d winners (%4.1f%%), payoff %+d",
			f, rows, 100*float64(up)/float64(rows), n, w, 100*float64(w)/float64(n), 3*w-(n-w))
		wantLines(t, "payoff", l, q, l)
	}

	// 4. 2025: assess sees the new market
	wantLines(t, "eval test", run(t, eval, "-model", model("model.json"), "-in", in("test.csv"), "-target", "signal"), q,
		"accuracy: 0.5830 (569/976)", "buy→buy                      3\n")
	status := map[string]int{}
	pred := run(t, predict, "-model", model("model.json"), "-in", in("test.csv"), "-assess")
	for _, r := range outputRows(t, pred) {
		status[strings.SplitN(r[3], ";", 2)[0]]++
	}
	wantLines(t, "assess status", fmt.Sprintf("%4d determined\n%4d outsideScope", status["determined"], status["outsideScope"]), q,
		" 668 determined", " 308 outsideScope")
	wantLines(t, "assess names without close", countNames(t, pred)["volatility_20d"], q, " 295  volatility_20d:")

	// 5. calibrated on 2024, then on early 2025
	run(t, calibrate, "-model", model("model.json"), "-in", in("calib.csv"), "-target", "signal", "-alpha", "0.1")
	wantLines(t, "coverage 2024", run(t, coverage, "-model", model("model.json"), "-in", in("test.csv"), "-target", "signal"), q,
		"all rows                  976      715    73.26%\n",
		"buy                       256      125    48.83%  < below the promise by more than sampling explains",
		"sets: 284 with one class, 692 with two or more, 0 empty; mean size 1.870",
		"{sell} alone              158 rows, 47 truly sell (29.75%)")
	run(t, calibrate, "-model", model("model.json"), "-in", in("recent.csv"), "-target", "signal", "-alpha", "0.1")
	wantLines(t, "coverage 2025", run(t, coverage, "-model", model("model.json"), "-in", in("test.csv"), "-target", "signal"), q,
		"all rows                  976      857    87.81%\n",
		"hold                      595      511    85.88%  < below the promise by more than sampling explains",
		"sets: 90 with one class, 886 with two or more, 0 empty; mean size 2.418",
		"{sell} alone               83 rows, 28 truly sell (33.73%)")

	// 6. one call explained at the tuned cut
	wantLines(t, "why", run(t, why, "-model", model("buy.json"), "-in", in("test.csv"), "-source", "SYN-G/2025-10-23", "-margin", "-1.14236", "-top", "4"), q,
		"row 815 (SYN-G/2025-10-23): predicted yes, P(yes) = 0.5558, cut at log-odds -1.14236",
		"why (Shapley values, log-odds of yes: bias -1.8402, total +0.2243):",
		"    +0.7223  rsi_14 = 30.8\n", "    +0.3432  support_gap_pct = 0\n",
		"ret_5d               -1.83: up past 0.945 -> no (0.2312) for (0.945, 1.075]")
	wantLines(t, "sweep", run(t, sweep, "-model", model("buy.json"), "-in", in("test.csv"), "-source", "SYN-G/2025-10-23", "-feature", "support_gap_pct", "-margin", "-1.14236"), q,
		"(-inf, 0.465]                      yes                  0.5558  <- this row",
		"(2.535, 2.855]                     yes                  0.4380\n",
		"(2.855, 2.945]                     yes                  0.3919\n",
		"(3.265, 3.395]                     yes                  0.3587\n",
		"(8.485, 9.555]                     yes                  0.4694\n")
}

// Every command that refuses a bad cell says where it is the same way: the
// line of the file and the column's name, as example/data/README.md shows.
func TestBadCellMessages(t *testing.T) {
	dir := t.TempDir()
	d := datasetDir("phishing")
	model := filepath.Join(dir, "model.json")
	run(t, train, "-in", filepath.Join(d, "train.csv"), "-target", "label", "-ignore", "source,url", "-rounds", "5", "-out", model)
	b, err := os.ReadFile(filepath.Join(d, "test.csv"))
	if err != nil {
		t.Fatal(err)
	}
	guide := readme(t, filepath.Join("..", "..", "example", "data", "README.md"))
	lines := strings.Split(string(b), "\n")
	f := strings.Split(lines[4], ",") // file line 5
	for _, c := range []struct{ cell, want string }{
		{"", `line 5: column "ip_count": "" is not numeric`},
		{"NaN", `line 5: column "ip_count": "NaN" is not finite`},
	} {
		f[4] = c.cell
		lines[4] = strings.Join(f, ",")
		bad := filepath.Join(dir, "bad.csv")
		if err := os.WriteFile(bad, []byte(strings.Join(lines, "\n")), 0o644); err != nil {
			t.Fatal(err)
		}
		for name, cmd := range map[string]func() error{
			"train": func() error {
				return train([]string{"-in", bad, "-target", "label", "-ignore", "source,url", "-out", filepath.Join(dir, "x.json")})
			},
			"predict": func() error { return predict([]string{"-model", model, "-in", bad}) },
			"eval":    func() error { return eval([]string{"-model", model, "-in", bad, "-target", "label"}) },
			"tune":    func() error { return tune([]string{"-model", model, "-in", bad, "-target", "label"}) },
			"calibrate": func() error {
				return calibrate([]string{"-model", model, "-in", bad, "-target", "label", "-out", filepath.Join(dir, "c.json")})
			},
		} {
			if _, err := capture(t, cmd); err == nil || err.Error() != c.want {
				t.Errorf("%s with %q: error %v, want %q", name, c.cell, err, c.want)
			}
			if !strings.Contains(guide, "`grove: "+c.want+"`") {
				t.Errorf("example/data/README.md does not quote %q", c.want)
			}
		}
	}
	// why reads an empty cell as missing, and names a bad one by row and column
	if _, err := capture(t, func() error { return why([]string{"-model", model, "-in", filepath.Join(dir, "bad.csv"), "-row", "4"}) }); err == nil || err.Error() != `row 4: column "ip_count": "NaN" is not finite` || !strings.Contains(guide, err.Error()) {
		t.Errorf("why: %v", err)
	}
}
