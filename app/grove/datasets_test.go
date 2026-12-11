package main

import (
	"cmp"
	"encoding/csv"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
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
	// The two data hashes cover the input files, so they hold on every platform.
	// The model hash does not (float code differs on amd64), so it is not pinned:
	// the README must only quote the same one in step 5 and step 10.
	wantLines(t, "info", run(t, info, "-model", model), q,
		"data hash 683d819ea419a9ce8645723a3a7df29a67e4f835da50a7be5d67fc8367469002",
		"data hash 5c2419571b5bf01810cf550f2f269817a6b5c3c1c21b09c9f8013f973a28cc80")
	step5 := regexp.MustCompile(`wrote model\.json: hash ([0-9a-f]{64})`).FindStringSubmatch(q)
	step10 := regexp.MustCompile(`(?m)^hash: +([0-9a-f]{64}) \(verified\)`).FindStringSubmatch(q)
	if step5 == nil || step10 == nil {
		t.Errorf("README lacks the step 5 \"wrote model.json: hash\" line or the step 10 \"hash:\" line")
	} else if step5[1] != step10[1] {
		t.Errorf("README step 10 hash %s differs from step 5 hash %s", step10[1], step5[1])
	}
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
	withClose := run(t, eval, "-model", model("with-close.json"), "-in", in("calib.csv"), "-target", "signal")
	wantLines(t, "eval with close", withClose, q, "accuracy: 0.6220 (1254/2016)")
	// 0.8485 on arm64 and on amd64 without FMA; 0.8482 on amd64 with FMA,
	// where math.Exp takes a fused path (the CI runner)
	if !strings.Contains(withClose, "log loss: 0.8485") && !strings.Contains(withClose, "log loss: 0.8482") {
		t.Errorf("eval with close: log loss is neither 0.8485 nor 0.8482 (update the walkthrough README if grove changed):\n%s", withClose)
	}
	for _, s := range []string{"log loss: 0.8485", "log loss with\n`close` is 0.8482"} {
		if !strings.Contains(q, s) {
			t.Errorf("the README does not quote %q", s)
		}
	}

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

func TestFraudWalkthrough(t *testing.T) {
	d := datasetDir("fraud")
	in := func(f string) string { return filepath.Join(d, f) }
	q := readme(t, in("README.md"))
	flat := strings.Join(strings.Fields(q), " ")
	says := func(p string) {
		t.Helper()
		if !strings.Contains(flat, p) {
			t.Errorf("the README does not say %q", p)
		}
	}
	b, err := os.ReadFile(in("train.csv"))
	if err != nil {
		t.Fatal(err)
	}
	wantLines(t, "head", string(b), q, strings.SplitAfterN(string(b), "\n", 4)[:3]...)
	for _, f := range []string{"train", "calib", "test"} {
		rows := csvRows(t, in(f+".csv"))
		cards, fraud := map[string]bool{}, 0
		for _, r := range rows {
			cards[strings.SplitN(r[0], "/", 2)[0]] = true
			if r[12] == "yes" {
				fraud++
			}
		}
		says(fmt.Sprintf("| `%s.csv` | %d | %d | %d |", f, len(cards), len(rows), fraud))
		if f == "test" {
			says(fmt.Sprintf("%d of %d purchases are honest: answering `no` every time scores %.2f%% accuracy",
				len(rows)-fraud, len(rows), 100*float64(len(rows)-fraud)/float64(len(rows))))
		}
	}

	tmp := t.TempDir()
	model := func(name string) string { return filepath.Join(tmp, name) }
	file := func(name string) string { return filepath.Join(tmp, name) }
	write := func(name string, rows [][]string) {
		var sb strings.Builder
		for _, r := range rows {
			sb.WriteString(strings.Join(r, ",") + "\n")
		}
		if err := os.WriteFile(file(name), []byte(sb.String()), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	header := strings.Split(strings.SplitN(string(b), "\n", 2)[0], ",")
	clean := "source,chargeback_filed"
	fit := func(data, out string, extra ...string) string {
		return run(t, train, append([]string{"-in", data, "-target", "fraud", "-out", model(out)}, extra...)...)
	}

	// 2. the leaked column, and the same model at decision time
	wantLines(t, "train leak", fit(in("train.csv"), "leak.json", "-ignore", "source", "-rounds", "200", "-depth", "4"), q,
		"trained binary model: 10446 rows, 11 features, 2 classes [no yes], 200 trees", "chargeback_filed             5792.7")
	wantLines(t, "eval leak", run(t, eval, "-model", model("leak.json"), "-in", in("test.csv"), "-target", "fraud"), q,
		"accuracy: 0.9958 (5165/5187)", "log loss: 0.0194", "yes                    0.958     0.914     0.935      174")
	now := [][]string{header}
	for _, r := range csvRows(t, in("test.csv")) {
		r[11] = "0"
		now = append(now, r)
	}
	write("test-now.csv", now)
	wantLines(t, "eval leak now", run(t, eval, "-model", model("leak.json"), "-in", file("test-now.csv"), "-target", "fraud"), q,
		"accuracy: 0.9720 (5042/5187)", "log loss: 0.1511", "yes                    0.968     0.172     0.293      174")
	says("Recall falls from 91.4% to 17.2%.")

	// 3. every fourth purchase held out, against held-out cards
	rowsTrain, rowsTest := [][]string{header}, [][]string{header}
	for i, r := range csvRows(t, in("train.csv")) {
		if (i+2)%4 == 0 { // file line i+2, as awk's NR
			rowsTest = append(rowsTest, r)
		} else {
			rowsTrain = append(rowsTrain, r)
		}
	}
	write("rows-train.csv", rowsTrain)
	write("rows-test.csv", rowsTest)
	wantLines(t, "train rows", fit(file("rows-train.csv"), "rows.json", "-ignore", clean, "-rounds", "200", "-depth", "4"), q,
		"trained binary model: 7835 rows, 10 features, 2 classes [no yes], 200 trees")
	wantLines(t, "eval rows", run(t, eval, "-model", model("rows.json"), "-in", file("rows-test.csv"), "-target", "fraud"), q,
		"log loss: 0.0247", "yes                    0.902     0.775     0.833       71")
	wantLines(t, "eval rows on cards", run(t, eval, "-model", model("rows.json"), "-in", in("calib.csv"), "-target", "fraud"), q,
		"log loss: 0.0566", "yes                    0.879     0.460     0.604      126")
	says("Recall 77.5% on held-out purchases, 46.0% on held-out cards")
	fit(file("rows-train.csv"), "rows-nocard.json", "-ignore", clean+",card_age_days,credit_limit", "-rounds", "200", "-depth", "4")
	wantLines(t, "eval rows without card columns", run(t, eval, "-model", model("rows-nocard.json"), "-in", file("rows-test.csv"), "-target", "fraud"), "",
		"log loss: 0.0275", "yes                    0.869     0.746")
	wantLines(t, "eval rows without card columns on cards", run(t, eval, "-model", model("rows-nocard.json"), "-in", in("calib.csv"), "-target", "fraud"), "",
		"log loss: 0.0464", "yes                    0.841     0.548")
	says("Without those two columns the gap narrows but stays (log loss 0.0275 against 0.0464, recall 74.6% against 54.8%).")

	// 4. rounds, early stopping and the other knobs
	logLoss := func(m string) string {
		out := run(t, eval, "-model", m, "-in", in("calib.csv"), "-target", "fraud")
		for _, l := range strings.Split(out, "\n") {
			if strings.HasPrefix(l, "log loss") {
				return l
			}
		}
		t.Fatalf("no log loss in\n%s", out)
		return ""
	}
	for _, c := range []struct {
		label string
		args  []string
	}{
		{"25 rounds", []string{"-rounds", "25"}}, {"50 rounds", []string{"-rounds", "50"}},
		{"100 rounds", []string{"-rounds", "100"}}, {"200 rounds", []string{"-rounds", "200"}},
		{"400 rounds", []string{"-rounds", "400"}}, {"800 rounds", []string{"-rounds", "800"}},
		{"lr 0.03, 150 rounds", []string{"-rounds", "150", "-lr", "0.03"}}, {"lr 0.03, 300 rounds", []string{"-rounds", "300", "-lr", "0.03"}},
		{"subsample 0.7, 50 rounds", []string{"-rounds", "50", "-subsample", "0.7"}}, {"subsample 0.5, 50 rounds", []string{"-rounds", "50", "-subsample", "0.5"}},
	} {
		fit(in("train.csv"), "r.json", append([]string{"-ignore", clean, "-depth", "4"}, c.args...)...)
		l := c.label + ": " + logLoss(model("r.json"))
		wantLines(t, "knobs", l+"\n", q, l+"\n")
	}
	wantLines(t, "train earlystop", fit(in("train.csv"), "es.json", "-ignore", clean, "-rounds", "3000", "-depth", "4", "-earlystop", "30", "-valfrac", "0.2"), q,
		"2 classes [no yes], 279 trees")
	wantLines(t, "eval earlystop", logLoss(model("es.json")), q, "log loss: 0.0569")
	says("It kept 279 trees, worse on new cards than 50.")
	for _, c := range []struct{ flags, trees, quoted string }{
		{"-earlystop 10", "250", "`-earlystop 10` kept 250 trees"},
		{"-valfrac 0.1", "325", "`-valfrac 0.1` kept 325"},
		{"-earlystop 100", "517", "`-earlystop 100` kept 517"},
	} {
		args := map[string][]string{
			"-earlystop 10":  {"-earlystop", "10", "-valfrac", "0.2"},
			"-valfrac 0.1":   {"-earlystop", "30", "-valfrac", "0.1"},
			"-earlystop 100": {"-earlystop", "100", "-valfrac", "0.2"},
		}[c.flags]
		out := fit(in("train.csv"), "esx.json", append([]string{"-ignore", clean, "-rounds", "3000", "-depth", "4"}, args...)...)
		wantLines(t, "earlystop "+c.flags, out, "", ", "+c.trees+" trees")
		says(c.quoted)
		if l := logLoss(model("esx.json")); l <= "log loss: 0.0445" {
			t.Errorf("earlystop %s: %s, the README says worse than 50 rounds (0.0445)", c.flags, l)
		}
	}

	// 4. early stopping on whole cards
	carded := [][]string{append(append([]string(nil), header...), "card")}
	for _, r := range csvRows(t, in("train.csv")) {
		carded = append(carded, append(r, strings.SplitN(r[0], "/", 2)[0]))
	}
	write("train-card.csv", carded)
	wantLines(t, "train valgroup", fit(file("train-card.csv"), "esg.json", "-ignore", clean, "-rounds", "3000", "-depth", "4", "-earlystop", "30", "-valfrac", "0.2", "-valgroup", "card"), q,
		"trained binary model: 10446 rows, 10 features, 2 classes [no yes], 53 trees", "early-stopping hold-out: 247 of 1200 groups (2089 rows)\n")
	wantLines(t, "eval valgroup", logLoss(model("esg.json")), q, "log loss: 0.0483")
	wantLines(t, "info valgroup", run(t, info, "-model", model("esg.json")), "", "early stop 30 rounds on a 0.2 hold-out of 247 whole groups,")
	says(`"early stop 30 rounds on a 0.2 hold-out of 247 whole groups"`)
	says("It held out 247 whole cards, 2089 purchases (20% of them, skipping any card that would overshoot), and kept 53 trees.")
	for _, c := range []struct{ earlystop, valfrac, trees, loss string }{
		{"10", "0.2", "53", ""}, {"100", "0.2", "53", ""}, {"30", "0.1", "30", "0.0520"}, {"30", "0.3", "44", "0.0498"},
	} {
		out := fit(file("train-card.csv"), "esgx.json", "-ignore", clean, "-rounds", "3000", "-depth", "4", "-earlystop", c.earlystop, "-valfrac", c.valfrac, "-valgroup", "card")
		wantLines(t, "valgroup "+c.earlystop+" "+c.valfrac, out, "", ", "+c.trees+" trees")
		if c.loss != "" {
			wantLines(t, "valgroup "+c.valfrac+" loss", logLoss(model("esgx.json")), "", "log loss: "+c.loss)
		}
	}
	says("`-earlystop 10` and `-earlystop 100` stop at the same 53; `-valfrac 0.1` kept 30 trees (log loss 0.0520) and `-valfrac 0.3` kept 44 (0.0498).")
	// the seed moves the count; whole cards beat random purchases at every seed
	trees := func(out string) int {
		var n int
		if _, err := fmt.Sscanf(out[strings.Index(out, "], ")+3:], "%d trees", &n); err != nil {
			t.Fatalf("no tree count in %q", out)
		}
		return n
	}
	lossOf := func(m string) float64 {
		v, err := strconv.ParseFloat(strings.TrimPrefix(logLoss(m), "log loss: "), 64)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	gT, rT := []int{}, []int{}
	gL, rL := []float64{}, []float64{}
	for seed := 1; seed <= 10; seed++ {
		sd := strconv.Itoa(seed)
		gT = append(gT, trees(fit(file("train-card.csv"), "s.json", "-ignore", clean, "-rounds", "3000", "-depth", "4", "-earlystop", "30", "-valfrac", "0.2", "-valgroup", "card", "-seed", sd)))
		gL = append(gL, lossOf(model("s.json")))
		rT = append(rT, trees(fit(in("train.csv"), "s.json", "-ignore", clean, "-rounds", "3000", "-depth", "4", "-earlystop", "30", "-valfrac", "0.2", "-seed", sd)))
		rL = append(rL, lossOf(model("s.json")))
		if gL[seed-1] >= rL[seed-1] {
			t.Errorf("seed %d: whole cards %.4f, random purchases %.4f; the README says worse at every seed", seed, gL[seed-1], rL[seed-1])
		}
	}
	says(fmt.Sprintf("Over seeds 1 to 10, whole cards kept %d to %d trees, with log loss %.4f to %.4f on the calibration cards; random purchases kept %d to %d, at %.4f to %.4f, worse at every seed.",
		slices.Min(gT), slices.Max(gT), slices.Min(gL), slices.Max(gL), slices.Min(rT), slices.Max(rT), slices.Min(rL), slices.Max(rL)))

	// the model for steps 5 and 6
	wantLines(t, "train", fit(in("train.csv"), "model.json", "-ignore", clean, "-rounds", "50", "-depth", "4"), q,
		"trained binary model: 10446 rows, 10 features, 2 classes [no yes], 50 trees")
	wantLines(t, "eval", run(t, eval, "-model", model("model.json"), "-in", in("test.csv"), "-target", "fraud"), q,
		"accuracy: 0.9809 (5088/5187)", "log loss: 0.0535", "yes                    0.912     0.477     0.626      174")

	// 5. block: the precision floor, and the cut applied to the test cards
	wantLines(t, "tune", run(t, tune, "-model", model("model.json"), "-in", in("calib.csv"), "-target", "fraud", "-metric", "precision", "-min-precision", "0.9"), q,
		"best cut for precision: predict yes when P(yes) >= 0.536785 (log-odds 0.147408)",
		"at the best cut          TP 69  FP 6  TN 4979  FN 57   precision 0.9200  recall 0.5476",
		"at 0.5, for comparison   TP 71  FP 8  TN 4977  FN 55   precision 0.8987")
	says("The cut is barely above 0.5, where precision was 0.8987")
	labels := csvRows(t, in("test.csv"))
	var blocked, caught, fraud int
	for i, r := range outputRows(t, run(t, predict, "-model", model("model.json"), "-in", in("test.csv"))) {
		p, err := strconv.ParseFloat(r[2], 64)
		if err != nil {
			t.Fatal(err)
		}
		if r[1] != "yes" {
			p = 1 - p
		}
		yes := labels[i][12] == "yes"
		if yes {
			fraud++
		}
		if p >= 0.536785 {
			blocked++
			if yes {
				caught++
			}
		}
	}
	says(fmt.Sprintf("that cut blocks %d purchases, %d of them fraud: %.1f%% precision, %.0f%% of the fraud",
		blocked, caught, 100*float64(caught)/float64(blocked), 100*float64(caught)/float64(fraud)))

	// 5. review: marginal coverage misses the rare class, class coverage holds
	if err := os.WriteFile(model("marginal.json"), mustRead(t, model("model.json")), 0o644); err != nil {
		t.Fatal(err)
	}
	run(t, calibrate, "-model", model("marginal.json"), "-in", in("calib.csv"), "-target", "fraud", "-alpha", "0.1", "-mode", "marginal")
	wantLines(t, "coverage marginal", run(t, coverage, "-model", model("marginal.json"), "-in", in("test.csv"), "-target", "fraud"), q,
		"all rows                 5187     4676    90.15%\n",
		"yes                       174        6    3.448%  < marginal mode does not promise per-class coverage; use -mode class",
		"sets: 4685 with one class, 0 with two or more, 502 empty; mean size 0.903")
	wantLines(t, "calibrate class", run(t, calibrate, "-model", model("model.json"), "-in", in("calib.csv"), "-target", "fraud", "-alpha", "0.1"), q,
		"no                       4985  0.984856\n", "yes                       126  0.0140649\n")
	wantLines(t, "coverage class", run(t, coverage, "-model", model("model.json"), "-in", in("test.csv"), "-target", "fraud"), q,
		"yes                       174      169    97.13%\n",
		"sets: 5154 with one class, 33 with two or more, 0 empty; mean size 1.006",
		"{no} alone               4540 rows, 4535 truly no (99.89%)",
		"{yes} alone               614 rows, 167 truly yes (27.2%)")
	says("647 purchases (614 `{yes}` plus 33 with both) go to review: one in eight, to catch 169 of the 174 frauds")
	fraudCards := map[string]bool{}
	for _, r := range labels {
		if r[12] == "yes" {
			fraudCards[strings.SplitN(r[0], "/", 2)[0]] = true
		}
	}
	says(fmt.Sprintf("The %d test frauds come from only %d cards", fraud, len(fraudCards)))
	says("The `{no}` sets, 4540 purchases, are the ones safe to let through untouched, and 5 frauds slipped through among them.")

	// 6. the review rows
	wantLines(t, "predict review", run(t, predict, "-model", model("model.json"), "-in", in("review.csv"), "-assess", "-set"), q,
		"everyday,no,0.9980,determined,{no}\n", "traveler,no,0.9523,determined,{yes}\n",
		"burst,yes,0.9886,determined,{yes}\n", "tester,yes,0.9524,determined,{yes}\n")
	w := run(t, why, "-model", model("model.json"), "-in", in("review.csv"), "-top", "3")
	wantLines(t, "why traveler", rowBlock(w, "traveler"), q, "(traveler): predicted no, P(yes) = 0.0477, cut 0.5",
		"why (Shapley values, log-odds of yes: bias -3.7291, total -2.9936):", "    +1.6068  distance_km = 6200\n")
	says("at P(yes) = 0.048 it is above the 0.014 that review needs, and its P(no) of 0.952 is below the 0.985 that `no` needs")
	wantLines(t, "why tester", rowBlock(w, "tester"), q, "(tester): predicted yes, P(yes) = 0.9524, cut 0.5", "    +2.3929  amount_ratio = 0.06\n")

	// 7. weights: every fraud and one honest purchase in five, unweighted and
	// weighted by what each row stands for
	sample := [][]string{slices.Concat(header, []string{"share"})}
	var fraudAmount []float64
	for i, r := range csvRows(t, in("train.csv")) {
		switch {
		case r[12] == "yes":
			sample = append(sample, slices.Concat(r, []string{"1"}))
			v, err := strconv.ParseFloat(r[1], 64)
			if err != nil {
				t.Fatal(err)
			}
			fraudAmount = append(fraudAmount, v)
		case (i+2)%5 == 0: // file line i+2, as awk's NR
			sample = append(sample, slices.Concat(r, []string{"5"}))
		}
	}
	write("sample.csv", sample)
	wantLines(t, "train sample", fit(file("sample.csv"), "sample.json", "-ignore", clean+",share", "-rounds", "50", "-depth", "4"), q,
		"trained binary model: 2313 rows, 10 features, 2 classes [no yes], 50 trees")
	tuneSample := run(t, tune, "-model", model("sample.json"), "-in", in("calib.csv"), "-target", "fraud", "-bins", "5")
	wantLines(t, "tune sample", tuneSample, q, "calibration (Brier 0.0141; lower is better):\n",
		"  [0.00, 0.20)    4852     0.0214     0.0058\n", "  [0.20, 0.40)     105     0.2880     0.0667\n",
		"  [0.40, 0.60)      46     0.4956     0.3478\n", "  [0.60, 0.80)      46     0.6996     0.4565\n",
		"  [0.80, 1.00]      62     0.9169     0.8710\n")
	wantLines(t, "train weighted", fit(file("sample.csv"), "weighted.json", "-ignore", clean, "-rowweight", "share", "-rounds", "50", "-depth", "4"), q,
		"trained binary model: 2313 rows, 10 features, 2 classes [no yes], 50 trees",
		`row weights from "share": mean 4.509`+"\n")
	tuneWeighted := run(t, tune, "-model", model("weighted.json"), "-in", in("calib.csv"), "-target", "fraud", "-bins", "5")
	wantLines(t, "tune weighted", tuneWeighted, q, "calibration (Brier 0.0118; lower is better):\n",
		"  [0.00, 0.20)    4960     0.0077     0.0075\n", "  [0.20, 0.40)      42     0.2699     0.2619\n",
		"  [0.40, 0.60)      35     0.5041     0.4286\n", "  [0.60, 0.80)      26     0.7018     0.7308\n",
		"  [0.80, 1.00]      48     0.9146     0.9167\n")
	says(fmt.Sprintf("On the calibration cards the log loss is %s unweighted and %s weighted, against 0.0445 for `model.json`, which trained on all 10446 purchases; the sample is %.0f%% of them.",
		strings.TrimPrefix(logLoss(model("sample.json")), "log loss: "), strings.TrimPrefix(logLoss(model("weighted.json")), "log loss: "), 100*float64(len(sample)-1)/10446))
	best := func(out string) (cut, f1 string) {
		i := strings.Index(out, "P(yes) >= ")
		j := strings.Index(out, "at the best cut")
		k := strings.Index(out[j:], "F1 ")
		if i < 0 || j < 0 || k < 0 {
			t.Fatalf("no best cut in\n%s", out)
		}
		v, err := strconv.ParseFloat(strings.Fields(out[i+len("P(yes) >= "):])[0], 64)
		if err != nil {
			t.Fatal(err)
		}
		return fmt.Sprintf("%.2f", v), strings.Fields(out[j+k+3:])[0]
	}
	cs, fs := best(tuneSample)
	cw, fw := best(tuneWeighted)
	says(fmt.Sprintf("(best F1 %s unweighted, %s weighted, at cuts of %s and %s)", fs, fw, cs, cw))

	// a cost known at decision time: weights by amount against ordering the
	// queue by P(yes) × amount
	mean := 0.0
	for _, v := range fraudAmount {
		mean += v
	}
	mean = math.Round(mean/float64(len(fraudAmount))*100) / 100
	says(fmt.Sprintf("amount ÷ %.2f, the mean fraud amount in `train.csv`", mean))
	costed := [][]string{slices.Concat(header, []string{"cost"})}
	for _, r := range csvRows(t, in("train.csv")) {
		c := "1"
		if r[12] == "yes" {
			v, _ := strconv.ParseFloat(r[1], 64)
			c = fmt.Sprintf("%.4f", v/mean)
		}
		costed = append(costed, slices.Concat(r, []string{c}))
	}
	write("train-cost.csv", costed)
	wantLines(t, "train cost", fit(file("train-cost.csv"), "cost.json", "-ignore", clean, "-rowweight", "cost", "-rounds", "50", "-depth", "4"), q,
		"trained binary model: 10446 rows, 10 features, 2 classes [no yes], 50 trees", `row weights from "cost": mean 1`+"\n")
	queue := func(m string, data string, byAmount bool, top int) string {
		mod, err := grove.LoadFile(m)
		if err != nil {
			t.Fatal(err)
		}
		type item struct {
			key, amount float64
			fraud       bool
		}
		var items []item
		for _, r := range csvRows(t, data) {
			x := make([]float64, len(mod.FeatureNames))
			for f, name := range mod.FeatureNames {
				x[f], err = strconv.ParseFloat(r[slices.Index(header, name)], 64)
				if err != nil {
					t.Fatal(err)
				}
			}
			amount, _ := strconv.ParseFloat(r[1], 64)
			key := mod.Predict(x)[0]
			if byAmount {
				key *= amount
			}
			items = append(items, item{key, amount, r[12] == "yes"})
		}
		slices.SortStableFunc(items, func(a, b item) int { return cmp.Compare(b.key, a.key) })
		if items[top-1].key == items[top].key {
			t.Fatalf("%s: a tie at purchase %d", m, top)
		}
		var n int
		var dollars float64
		for _, it := range items[:top] {
			if it.fraud {
				n++
				dollars += it.amount
			}
		}
		return fmt.Sprintf("$%s in %d", commas(dollars), n)
	}
	dollars := func(s string) float64 {
		v, err := strconv.ParseFloat(strings.ReplaceAll(strings.Fields(s)[0][1:], ",", ""), 64)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	// "weighting as well does not reliably help ... the calibration cards
	// agree at all three sizes": ahead among 100, behind among 50 and 25
	for _, top := range []int{100, 50, 25} {
		for _, data := range []string{"test.csv", "calib.csv"} {
			plainPA, costPA := queue(model("model.json"), in(data), true, top), queue(model("cost.json"), in(data), true, top)
			if ahead := dollars(costPA) > dollars(plainPA); ahead != (top == 100) {
				t.Errorf("%s, top %d: P(yes) × amount catches %s unweighted, %s weighted", data, top, plainPA, costPA)
			}
			if data != "test.csv" {
				continue
			}
			switch top {
			case 100:
				plainP, costP := queue(model("model.json"), in(data), false, top), queue(model("cost.json"), in(data), false, top)
				says(fmt.Sprintf("it catches %s purchases, where `model.json` catches %s.", strings.Replace(costP, " in ", " of fraud in ", 1), plainP))
				says(fmt.Sprintf("order its queue by P(yes) × amount instead: %s.", plainPA))
				says(fmt.Sprintf("among the 100 it catches %s,", costPA))
			case 50:
				says(fmt.Sprintf("among the top 50 it catches %s against %s,", strings.Fields(costPA)[0], strings.Fields(plainPA)[0]))
			case 25:
				says(fmt.Sprintf("among the top 25 %s against %s;", strings.Fields(costPA)[0], strings.Fields(plainPA)[0]))
			}
		}
	}
}

// commas formats whole dollars with thousands separators.
func commas(v float64) string {
	s := strconv.FormatFloat(math.Round(v), 'f', 0, 64)
	for i := len(s) - 3; i > 0; i -= 3 {
		s = s[:i] + "," + s[i:]
	}
	return s
}

func TestLoanWalkthrough(t *testing.T) {
	d := datasetDir("loan")
	in := func(f string) string { return filepath.Join(d, f) }
	q := readme(t, in("README.md"))
	flat := strings.Join(strings.Fields(q), " ")
	says := func(p string) {
		t.Helper()
		if !strings.Contains(flat, p) {
			t.Errorf("the README does not say %q", p)
		}
	}
	b := mustRead(t, in("train.csv"))
	wantLines(t, "head", string(b), q, strings.SplitAfterN(string(b), "\n", 4)[:3]...)
	for _, f := range []string{"train", "calib", "test"} {
		rows := csvRows(t, in(f+".csv"))
		no := 0
		for _, r := range rows {
			if r[10] == "no" {
				no++
			}
		}
		says(fmt.Sprintf("| `%s.csv` | %d | %d | %d |", f, len(rows), no, len(rows)-no))
	}
	var big, emptyJob int
	lo, hi := map[int]float64{1: 1e9, 7: 1e9}, map[int]float64{}
	for _, f := range []string{"train", "calib", "test"} {
		for _, r := range csvRows(t, in(f+".csv")) {
			if r[2] == "" {
				emptyJob++
			}
			if f != "train" {
				continue
			}
			for _, c := range []int{1, 7} { // income_k, savings_k
				v, err := strconv.ParseFloat(r[c], 64)
				if err != nil {
					t.Fatal(err)
				}
				lo[c], hi[c] = min(lo[c], v), max(hi[c], v)
				if c == 7 && v > 200 {
					big++
				}
			}
		}
	}
	says(fmt.Sprintf("7 have more than 200, one has %g.", hi[7]))
	if big != 7 {
		t.Errorf("%d training applicants have savings above 200, the README says 7", big)
	}
	if emptyJob != 0 {
		t.Errorf("%d applicants left employment_years empty; the README says none did", emptyJob)
	}
	says("No training applicant left `employment_years` empty")
	// step 4's costs, as shares of the training ranges
	says(fmt.Sprintf("The income range is %g to %g, so earning 31.5 thousand more costs %.3f.", lo[1], hi[1], 31.5/(hi[1]-lo[1])))
	says(fmt.Sprintf("The savings range is %g to %g, so 18.85 thousand more costs only %.3f.", lo[7], hi[7], 18.85/(hi[7]-lo[7])))
	var emp, cred []float64
	for _, r := range csvRows(t, in("train.csv")) {
		e, _ := strconv.ParseFloat(r[2], 64)
		c, _ := strconv.ParseFloat(r[3], 64)
		emp, cred = append(emp, e), append(cred, c)
	}
	says(fmt.Sprintf("follows `employment_years` (correlation %.2f)", correlation(emp, cred)))

	tmp := t.TempDir()
	model := func(name string) string { return filepath.Join(tmp, name) }
	fit := func(out string, extra ...string) string {
		return run(t, train, append([]string{"-in", in("train.csv"), "-target", "repaid", "-out", model(out)}, extra...)...)
	}
	logLoss := func(m string) string {
		out := run(t, eval, "-model", m, "-in", in("calib.csv"), "-target", "repaid")
		for _, l := range strings.Split(out, "\n") {
			if strings.HasPrefix(l, "log loss") {
				return l
			}
		}
		t.Fatalf("no log loss in\n%s", out)
		return ""
	}

	// 1. depth and rounds, the model, and its test score
	for _, depth := range []string{"3", "4"} {
		for _, n := range []string{"50", "100", "200", "400"} {
			fit("r.json", "-rounds", n, "-depth", depth)
			l := "depth " + depth + ", " + n + " rounds: " + logLoss(model("r.json")) + "\n"
			wantLines(t, "rounds", l, q, l)
		}
	}
	wantLines(t, "train", fit("model.json", "-rounds", "100", "-depth", "3"), q,
		"trained binary model: 3000 rows, 9 features, 2 classes [no yes], 100 trees",
		"top features by gain:\n  debt_ratio                   1477.8\n  loan_k                       812.7\n  term_months                  661.1\n"+
			"  income_k                     620.7\n  utilization                  317.1\n  late_2y                      296.9\n"+
			"  savings_k                    261.1\n  employment_years             41.5\n  credit_years                 34.8\n")
	wantLines(t, "eval", run(t, eval, "-model", model("model.json"), "-in", in("test.csv"), "-target", "repaid"), q,
		"in-sample check: no training rows found (of 127 sampled rows)\naccuracy: 0.8260 (1239/1500)\nlog loss: 0.3811\n")

	// 2. the cut from costs, and what it declines on the test applicants
	wantLines(t, "tune", run(t, tune, "-model", model("model.json"), "-in", in("calib.csv"), "-target", "repaid", "-metric", "cost", "-fp-cost", "4", "-fn-cost", "1"), q,
		"in-sample check: no training rows found (of 139 sampled rows)\nbest cut for cost: predict yes when P(yes) >= 0.839659 (log-odds 1.65569)\n",
		"  every cut in (0.839507, 0.839811] gives the same counts; 0 other interval(s) tie\n",
		"  at the best cut          TP 785  FP 45  TN 364  FN 306   precision 0.9458  recall 0.7195  F1 0.8173  FPR 0.1100\n",
		"  at 0.5, for comparison   TP 1023  FP 174  TN 235  FN 68   precision 0.8546  recall 0.9377  F1 0.8942  FPR 0.4254\n")
	// just above the break-even, the model overstates: why the cut is above 0.8
	var nb, repaid int
	var sumP float64
	calib := csvRows(t, in("calib.csv"))
	for i, r := range outputRows(t, run(t, predict, "-model", model("model.json"), "-in", in("calib.csv"))) {
		p, _ := strconv.ParseFloat(r[2], 64)
		if r[1] != "yes" {
			p = 1 - p
		}
		if p >= 0.80 && p < 0.84 {
			nb++
			sumP += p
			if calib[i][10] == "yes" {
				repaid++
			}
		}
	}
	says(fmt.Sprintf("of the %d calibration applicants with P(yes) from 0.80 to 0.84, the mean P is %.3f and %.3f repaid.",
		nb, sumP/float64(nb), float64(repaid)/float64(nb)))
	// the calibration table is not quoted, only its widest gap between mean P
	// and the observed rate
	var gap float64
	for _, l := range strings.Split(run(t, tune, "-model", model("model.json"), "-in", in("calib.csv"), "-target", "repaid", "-metric", "cost", "-fp-cost", "4", "-fn-cost", "1"), "\n") {
		if f := strings.Fields(l); len(f) == 5 && strings.HasPrefix(l, "  [") {
			p, err1 := strconv.ParseFloat(f[3], 64)
			o, err2 := strconv.ParseFloat(f[4], 64)
			if err1 != nil || err2 != nil {
				t.Fatalf("band line %q", l)
			}
			gap = max(gap, math.Abs(p-o))
		}
	}
	if gap < 0.085 || gap > 0.095 {
		t.Errorf("widest calibration gap %.4f, the README says about 0.09", gap)
	}
	says("within about 0.09 of the observed rates in every band")
	labels := csvRows(t, in("test.csv"))
	var declined, defaulted, declinedDefault int
	for i, r := range outputRows(t, run(t, predict, "-model", model("model.json"), "-in", in("test.csv"))) {
		p, err := strconv.ParseFloat(r[2], 64)
		if err != nil {
			t.Fatal(err)
		}
		if r[1] != "yes" {
			p = 1 - p
		}
		no := labels[i][10] == "no"
		if no {
			defaulted++
		}
		if p < 0.839659 {
			declined++
			if no {
				declinedDefault++
			}
		}
	}
	says(fmt.Sprintf("this cut declines %d of %d. They are %d of the %d who defaulted, and %d of the %d who would have repaid.",
		declined, len(labels), declinedDefault, defaulted, declined-declinedDefault, len(labels)-defaulted))

	// 3. why the four applicants were declined
	const margin = "1.65569"
	w := run(t, why, "-model", model("model.json"), "-in", in("review.csv"), "-margin", margin, "-top", "3")
	wantLines(t, "why stretched", rowBlock(w, "stretched"), q, "(stretched): predicted no, P(yes) = 0.4075, cut at log-odds 1.65569\n"+
		"status: determined (every feature this row's paths read is inside the training data)\n"+
		"why (Shapley values, log-odds of yes: bias +1.0663, total -0.3743):\n    -0.8121  loan_k = 30\n    -0.7595  debt_ratio = 0.22\n    +0.3013  late_2y = 0\n")
	wantLines(t, "why strained", rowBlock(w, "strained"), q, "(strained): predicted no, P(yes) = 0.4314, cut at log-odds 1.65569\n",
		"    -0.8171  debt_ratio = 0.18\n    -0.5133  late_2y = 2\n    -0.4854  utilization = 0.72\n")
	wantLines(t, "why selfemployed", rowBlock(w, "selfemployed"), q, "(selfemployed): predicted no, P(yes) = 0.5786, cut at log-odds 1.65569\n"+
		"status: unresolved; the model has no evidence for this row:\n"+
		"  employment_years = missing: missing, and training never saw it missing where this path reads it\n")
	wantLines(t, "why nearcut", rowBlock(w, "nearcut"), q, "(nearcut): predicted no, P(yes) = 0.8341, cut at log-odds 1.65569\n")
	wantLines(t, "why nearcut flips", rowBlock(w, "nearcut"), "", "savings_k            1.3: down to 0.45 -> yes (0.8498) for (-inf, 0.45]; up past 3.95 -> yes")
	says(fmt.Sprintf("is %.3f below the cut", 0.839659-0.8341))
	// the savings reversal belongs to this fit
	for _, c := range []struct{ rounds, want string }{{"50", "(nearcut): predicted yes"}, {"200", "(nearcut): predicted no"}} {
		fit("r.json", "-rounds", c.rounds, "-depth", "3")
		out := run(t, counterfactual, "-model", model("r.json"), "-in", in("review.csv"), "-source", "nearcut", "-margin", margin,
			"-fixed", "income_k,employment_years,credit_years,late_2y", "-n", "3")
		if !strings.Contains(out, c.want) || strings.Contains(out, "savings_k 1.3 -> 0") {
			t.Errorf("%s rounds: the README says no answer lowers savings (and approval at 50):\n%s", c.rounds, out)
		}
	}
	says("with 50 rounds instead of 100, `nearcut` is approved outright, and with 200 no answer lowers savings.")

	// 4 to 11: counterfactuals, each answer line whole
	held := "income_k,employment_years,credit_years,late_2y"
	cf := func(step, source string, args []string, lines ...string) string {
		t.Helper()
		out := run(t, counterfactual, append([]string{"-model", model("model.json"), "-in", in("review.csv"), "-source", source}, args...)...)
		wantLines(t, step, out, q, lines...)
		return out
	}
	// slices.Concat copies, so no two argument lists share an array
	m := []string{"-margin", margin}
	fixed := slices.Concat(m, []string{"-fixed", held})
	capped := slices.Concat(fixed, []string{"-max", "savings_k=10"})
	weighted := slices.Concat(capped, []string{"-weight", "debt_ratio=3,term_months=0.25"})
	with := func(base []string, extra ...string) []string { return slices.Concat(base, extra) }
	plain := cf("plain", "stretched", with(m, "-n", "3"),
		"row 1 (stretched): predicted no, P(yes) = 0.4075, cut at log-odds 1.65569; status determined\n",
		"  1. cost 0.1717: income_k 48 -> just above 79.5 (any of (79.5, 81.5]) and savings_k 4 -> just above 22.85 (any of (22.85, 24.55]) -> yes, P(yes) = 0.8435\n",
		"  2. cost 0.253: income_k 48 -> just above 67.5 (any of (67.5, 68.5]) and debt_ratio 0.22 -> 0.135 (any of (0.115, 0.135]) -> yes, P(yes) = 0.8430\n",
		"  3. cost 0.2704: savings_k 4 -> just above 22.85 (any of (22.85, 24.55]) and loan_k 30 -> 16.5 (any of (14.5, 16.5]) -> yes, P(yes) = 0.8570\n",
		"search complete: ")
	// 7515 rows scored on arm64; 7516 on amd64 under Rosetta
	if !strings.Contains(plain, "search complete: 7515 changed rows scored\n") && !strings.Contains(plain, "search complete: 7516 changed rows scored\n") {
		t.Errorf("plain: rows scored is neither 7515 nor 7516:\n%s", plain)
	}
	says("search complete: 7515 changed rows scored")
	says("except step 4's count of changed rows scored, which can be 7516 there")
	cf("fixed", "stretched", with(fixed, "-n", "3"),
		"  1. cost 0.2704: savings_k 4 -> just above 22.85 (any of (22.85, 24.55]) and loan_k 30 -> 16.5 (any of (14.5, 16.5]) -> yes, P(yes) = 0.8570\n",
		"  2. cost 0.3557: debt_ratio 0.22 -> 0.055 (any of (0.005, 0.055]) and savings_k 4 -> just above 16.85 (any of (16.85, 17.05]) -> yes, P(yes) = 0.8472\n",
		"  3. cost 0.375: debt_ratio 0.22 -> 0.095 (any of (0.085, 0.095]) and term_months 24 -> just above 30 (any of (30, 42]) -> yes, P(yes) = 0.8823\n",
		"search complete: 5050 changed rows scored\n")
	cf("max", "stretched", with(capped, "-n", "3"),
		"  1. cost 0.375: debt_ratio 0.22 -> 0.095 (any of (0.085, 0.095]) and term_months 24 -> just above 30 (any of (30, 42]) -> yes, P(yes) = 0.8823\n",
		"  2. cost 0.3828: debt_ratio 0.22 -> 0.145 (any of (0.135, 0.145]) and loan_k 30 -> 16.5 (any of (14.5, 16.5]) -> yes, P(yes) = 0.8548\n",
		"  3. cost 0.3879: loan_k 30 -> 7.5 (any of (6.5, 7.5]) -> yes, P(yes) = 0.8623\n",
		"search complete: 3916 changed rows scored\n")
	cf("weight", "stretched", with(weighted, "-n", "3"),
		"  1. cost 0.3847: loan_k 30 -> 9.5 (any of (8.5, 9.5]) and term_months 24 -> just above 30 (any of (30, 42]) -> yes, P(yes) = 0.8536\n",
		"  2. cost 0.3879: loan_k 30 -> 7.5 (any of (6.5, 7.5]) -> yes, P(yes) = 0.8623\n",
		"  3. cost 0.6038: debt_ratio 0.22 -> 0.135 (any of (0.115, 0.135]) and term_months 24 -> just above 42 (any of (42, 54]) -> yes, P(yes) = 0.8593\n",
		"search complete: 3916 changed rows scored\n")
	cf("min", "stretched", with(weighted, "-min", "loan_k=20", "-n", "3"),
		"  1. cost 0.6038: debt_ratio 0.22 -> 0.135 (any of (0.115, 0.135]) and term_months 24 -> just above 42 (any of (42, 54]) -> yes, P(yes) = 0.8593\n",
		"  2. cost 1.015: debt_ratio 0.22 -> 0.095 (any of (0.085, 0.095]) and utilization 0.35 -> 0.085 (any of (0.065, 0.085]) -> yes, P(yes) = 0.8441\n",
		"  3. cost 1.05: debt_ratio 0.22 -> 0.055 (any of (0.005, 0.055]) and loan_k 30 -> 26.5 (any of (25.5, 26.5]) -> yes, P(yes) = 0.8684\n",
		"search complete: 1751 changed rows scored\n")
	cf("features 1", "stretched", with(weighted, "-features", "1"),
		"  1. cost 0.3879: loan_k 30 -> 7.5 (any of (6.5, 7.5]) -> yes, P(yes) = 0.8623\nsearch complete: 105 changed rows scored\n")
	cf("cut 0.5", "stretched", append([]string{"-fixed", held, "-max", "savings_k=10", "-weight", "debt_ratio=3,term_months=0.25"}, "-n", "3"),
		"row 1 (stretched): predicted no, P(yes) = 0.4075, cut 0.5; status determined\n",
		"  1. cost 0.03125: term_months 24 -> just above 30 (any of (30, 42]) -> yes, P(yes) = 0.5915\n",
		"  2. cost 0.1121: loan_k 30 -> 23.5 (any of (22.5, 23.5]) -> yes, P(yes) = 0.5111\n",
		"  3. cost 0.255: debt_ratio 0.22 -> 0.215 (any of (0.195, 0.215]) and utilization 0.35 -> 0.125 (any of (0.115, 0.125]) -> yes, P(yes) = 0.5158\n",
		"search complete: 3972 changed rows scored\n")
	review := csvRows(t, in("review.csv"))
	header := strings.Split(strings.SplitN(string(mustRead(t, in("review.csv"))), "\n", 2)[0], ",")
	advised := strings.Join(header, ",") + "\n"
	for _, r := range review {
		if r[0] == "stretched" {
			r[0], r[9] = "stretched36", "36"
			advised += strings.Join(r, ",") + "\n"
		}
	}
	if err := os.WriteFile(model("advised.csv"), []byte(advised), 0o644); err != nil {
		t.Fatal(err)
	}
	wantLines(t, "predict advised", run(t, predict, "-model", model("model.json"), "-in", model("advised.csv")), q,
		"source,predicted,probability\nstretched36,yes,0.5915\n")
	cf("nearcut", "nearcut", with(fixed, "-n", "3"),
		"row 4 (nearcut): predicted no, P(yes) = 0.8341, cut at log-odds 1.65569; status determined\n",
		"  1. cost 0.001698: savings_k 1.3 -> 0.45 (any of (0.25, 0.45]) -> yes, P(yes) = 0.8498\n",
		"  2. cost 0.005: utilization 0.07 -> 0.065 (any of (0.055, 0.065]) -> yes, P(yes) = 0.8451\n",
		"  3. cost 0.01: debt_ratio 0.14 -> 0.135 (any of (0.115, 0.135]) -> yes, P(yes) = 0.8703\n",
		"search complete: 8 changed rows scored\n")
	cf("nearcut directions", "nearcut", with(fixed, "-up", "savings_k,term_months", "-down", "debt_ratio,utilization,loan_k", "-n", "3"),
		"  1. cost 0.005: utilization 0.07 -> 0.065 (any of (0.055, 0.065]) -> yes, P(yes) = 0.8451\n"+
			"  2. cost 0.005294: savings_k 1.3 -> just above 3.95 (any of (3.95, 4.25]) -> yes, P(yes) = 0.8440\n"+
			"  3. cost 0.01: debt_ratio 0.14 -> 0.135 (any of (0.115, 0.135]) -> yes, P(yes) = 0.8703\n"+
			"search complete: 9 changed rows scored\n")
	cf("nearcut symptom held", "nearcut", with(m, "-fixed", held+",utilization", "-up", "savings_k,term_months", "-down", "debt_ratio,loan_k", "-n", "3"),
		"  1. cost 0.005294: savings_k 1.3 -> just above 3.95 (any of (3.95, 4.25]) -> yes, P(yes) = 0.8440\n",
		"  2. cost 0.01: debt_ratio 0.14 -> 0.135 (any of (0.115, 0.135]) -> yes, P(yes) = 0.8703\n",
		"  3. cost 0.02586: loan_k 25 -> 23.5 (any of (22.5, 23.5]) -> yes, P(yes) = 0.8417\nsearch complete: 9 changed rows scored\n")
	fit("noutil.json", "-ignore", "source,utilization", "-rounds", "100", "-depth", "3")
	wantLines(t, "without utilization", logLoss(model("noutil.json")), q, "log loss: 0.3647")
	wantLines(t, "with utilization", logLoss(model("model.json")), q, "log loss: 0.3597")
	says("calibration log loss rises from 0.3597 to 0.3647")
	wantLines(t, "without utilization, calib accuracy", run(t, eval, "-model", model("noutil.json"), "-in", in("calib.csv"), "-target", "repaid"), "", "accuracy: 0.8413")
	wantLines(t, "with utilization, calib accuracy", run(t, eval, "-model", model("model.json"), "-in", in("calib.csv"), "-target", "repaid"), "", "accuracy: 0.8387")
	wantLines(t, "without utilization, test", run(t, eval, "-model", model("noutil.json"), "-in", in("test.csv"), "-target", "repaid"), "", "log loss: 0.3849")
	says("On the test rows log loss rises from 0.3811 to 0.3849, though calibration accuracy is slightly higher without it (0.8413 against 0.8387).")
	cf("missing", "selfemployed", with(fixed, "-n", "3"),
		"row 3 (selfemployed): predicted no, P(yes) = 0.5786, cut at log-odds 1.65569; status unresolved\n",
		"no change to at most 2 feature(s) reaches any other class inside the training range and the rules (with evidence; -any-status relaxes that)\n",
		"search complete: 6226 changed rows scored\n")
	cf("any-status", "selfemployed", with(fixed, "-n", "3", "-any-status"),
		"  1. cost 0.1531: debt_ratio 0.15 -> 0.095 (any of (0.085, 0.095]) and loan_k 35 -> 32.5 (any of (30.5, 32.5]) -> yes, P(yes) = 0.8463; status unresolved\n",
		"  2. cost 0.1732: savings_k 6 -> just above 19.35 (any of (19.35, 20.05]) and loan_k 35 -> 26.5 (any of (25.5, 26.5]) -> yes, P(yes) = 0.8457; status unresolved\n",
		"  3. cost 0.2117: debt_ratio 0.15 -> 0.055 (any of (0.005, 0.055]) and savings_k 6 -> just above 16.85 (any of (16.85, 17.05]) -> yes, P(yes) = 0.8468; status unresolved\n",
		"search complete: 6081 changed rows scored\n")
	cf("budget", "stretched", with(capped, "-n", "3", "-max-eval", "500"),
		"  1. cost 0.3879: loan_k 30 -> 7.5 (any of (6.5, 7.5]) -> yes, P(yes) = 0.8623\nsearch stopped after 105 changed rows scored; cheaper changes may exist\n")

	// 12. a monotone model
	up, down := "savings_k,income_k,term_months,employment_years", "debt_ratio,loan_k,late_2y"
	wantLines(t, "train monotone", fit("mono.json", "-rounds", "100", "-depth", "3", "-increasing", up, "-decreasing", down), q,
		"trained binary model: 3000 rows, 9 features, 2 classes [no yes], 100 trees")
	wantLines(t, "info monotone", run(t, info, "-model", model("mono.json")), q,
		"monotone:  increasing income_k,employment_years,savings_k,term_months; decreasing late_2y,debt_ratio,loan_k (checked on load)\n")
	wantLines(t, "eval monotone", run(t, eval, "-model", model("mono.json"), "-in", in("test.csv"), "-target", "repaid"), q,
		"in-sample check: no training rows found (of 127 sampled rows)\naccuracy: 0.8293 (1244/1500)\nlog loss: 0.3798\n")
	says(fmt.Sprintf("log loss %s on the calibration rows and 0.3798 on the test rows, against 0.3597 and 0.3811 for `model.json`.",
		strings.TrimPrefix(logLoss(model("mono.json")), "log loss: ")))
	sw := run(t, sweep, "-model", model("mono.json"), "-in", in("review.csv"), "-row", "4", "-feature", "savings_k", "-margin", margin)
	wantLines(t, "sweep monotone", sw, q, "savings_k for row 4 (value 1.3), other features fixed, cut at log-odds 1.65569\n",
		"  (-inf, 1.95]                       no                   0.8353  <- this row\n",
		"  (1.95, 3.55]                       no                   0.8386\n",
		"  (3.55, 4.65]                       yes                  0.8413  * class changes\n",
		"  (4.65, 6.65]                       yes                  0.8466\n")
	// "savings now only raise P(yes)": every regime, not only those quoted
	var ps []float64
	for _, l := range strings.Split(sw, "\n") {
		if f := strings.Fields(l); len(f) >= 4 && strings.HasPrefix(f[0], "(") {
			v, err := strconv.ParseFloat(f[3], 64)
			if err != nil {
				t.Fatalf("sweep line %q", l)
			}
			ps = append(ps, v)
		}
	}
	if len(ps) < 10 || !slices.IsSorted(ps) {
		t.Errorf("the monotone sweep's P(yes) is not rising: %v", ps)
	}
	wantLines(t, "counterfactual monotone", run(t, counterfactual, "-model", model("mono.json"), "-in", in("review.csv"), "-source", "nearcut", "-margin", margin, "-fixed", held, "-n", "3"), q,
		"row 4 (nearcut): predicted no, P(yes) = 0.8353, cut at log-odds 1.65569; status determined\n",
		"  1. cost 0.004495: savings_k 1.3 -> just above 3.55 (any of (3.55, 3.75]) -> yes, P(yes) = 0.8413\n",
		"  2. cost 0.01: debt_ratio 0.14 -> 0.135 (any of (0.125, 0.135]) -> yes, P(yes) = 0.8670\n",
		"  3. cost 0.015: utilization 0.07 -> 0.055 (any of (-inf, 0.055]) -> yes, P(yes) = 0.8429\n",
		"search complete: 940 changed rows scored\n")
	wantLines(t, "tune monotone", run(t, tune, "-model", model("mono.json"), "-in", in("calib.csv"), "-target", "repaid", "-metric", "cost", "-fp-cost", "4", "-fn-cost", "1"), "",
		"best cut for cost: predict yes when P(yes) >= 0.809562 (log-odds 1.44717)")
	says("This model's own cut from costs, by step 2's `tune`, is 0.809562 (log-odds 1.44717), and at that cut `nearcut` is approved.")
	wantLines(t, "nearcut at its own cut", run(t, counterfactual, "-model", model("mono.json"), "-in", in("review.csv"), "-source", "nearcut", "-margin", "1.44717", "-n", "1"), "",
		"row 4 (nearcut): predicted yes, P(yes) = 0.8353, cut at log-odds 1.44717")
	// a constraint is a claim: wrong on debt_ratio it shows, wrong on savings it does not
	fit("wrongdebt.json", "-rounds", "100", "-depth", "3", "-increasing", up+",debt_ratio", "-decreasing", "loan_k,late_2y")
	fit("wrongsav.json", "-rounds", "100", "-depth", "3", "-increasing", "income_k,term_months,employment_years", "-decreasing", "savings_k,"+down)
	fit("nosav.json", "-ignore", "source,savings_k", "-rounds", "100", "-depth", "3")
	says(fmt.Sprintf("Constrain `debt_ratio` the wrong way (rising) and the calibration log loss jumps to %s. Constrain `savings_k` the wrong way and it improves, to %s:",
		strings.TrimPrefix(logLoss(model("wrongdebt.json")), "log loss: "), strings.TrimPrefix(logLoss(model("wrongsav.json")), "log loss: ")))
	says(fmt.Sprintf("dropping the column scores about the same, %s.", strings.TrimPrefix(logLoss(model("nosav.json")), "log loss: ")))
	// "right, wrong or dropped, the three scores are within 0.005"
	var three []float64
	for _, f := range []string{"mono.json", "wrongsav.json", "nosav.json"} {
		v, err := strconv.ParseFloat(strings.TrimPrefix(logLoss(model(f)), "log loss: "), 64)
		if err != nil {
			t.Fatal(err)
		}
		three = append(three, v)
	}
	if d := slices.Max(three) - slices.Min(three); d >= 0.005 {
		t.Errorf("log losses %v span %g; the README says within 0.005", three, d)
	}
	ws, err := grove.LoadFile(model("wrongsav.json"))
	if err != nil {
		t.Fatal(err)
	}
	if g := ws.Importance()[slices.Index(ws.FeatureNames, "savings_k")]; g != 0 {
		t.Errorf("savings constrained the wrong way: gain %g, the README says 0", g)
	}
}

// correlation is Pearson's r.
func correlation(a, b []float64) float64 {
	var sa, sb, saa, sbb, sab float64
	for i := range a {
		sa, sb, saa, sbb, sab = sa+a[i], sb+b[i], saa+a[i]*a[i], sbb+b[i]*b[i], sab+a[i]*b[i]
	}
	n := float64(len(a))
	return (n*sab - sa*sb) / math.Sqrt((n*saa-sa*sa)*(n*sbb-sb*sb))
}

// mustRead returns a file's bytes.
func mustRead(t *testing.T, path string) []byte {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// An empty cell is a missing value in every command: train learns where a
// missing ip_count goes, predict scores it as the library scores a NaN, and
// eval, tune, calibrate and coverage run. A model trained without one still
// scores it, and -assess flags the row.
func TestEmptyCellIsMissing(t *testing.T) {
	dir := t.TempDir()
	d := datasetDir("phishing")
	blanked := map[int]bool{} // data rows (from 0) of test.csv with ip_count empty
	blank := func(name string) string {
		lines := strings.Split(strings.TrimRight(string(mustRead(t, filepath.Join(d, name))), "\n"), "\n")
		for i := 1; i < len(lines); i += 7 {
			f := strings.Split(lines[i], ",")
			f[4] = ""
			lines[i] = strings.Join(f, ",")
			if name == "test.csv" {
				blanked[i-1] = true
			}
		}
		out := filepath.Join(dir, name)
		if err := os.WriteFile(out, []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		return out
	}
	trainF, calibF, testF := blank("train.csv"), blank("calib.csv"), blank("test.csv")
	model := filepath.Join(dir, "model.json")
	if out := run(t, train, "-in", trainF, "-target", "label", "-ignore", "source,url", "-rounds", "20", "-out", model); strings.Contains(out, "WARNING") {
		t.Errorf("train warned on a column only partly empty:\n%s", out)
	}
	plain := filepath.Join(dir, "plain.json")
	run(t, train, "-in", filepath.Join(d, "train.csv"), "-target", "label", "-ignore", "source,url", "-rounds", "20", "-out", plain)

	header, rows, _, err := readCSV(testF)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		model   string
		flagged bool // some blanked rows' status names ip_count (only when their path reads it)
	}{{model, false}, {plain, true}} {
		m, err := grove.LoadFile(c.model)
		if err != nil {
			t.Fatal(err)
		}
		cols, err := alignFeatures(header, m.FeatureNames)
		if err != nil {
			t.Fatal(err)
		}
		// training recorded the blanks as missing, not as some number
		if r := m.Ranges[slices.Index(m.FeatureNames, "ip_count")]; (r.Missing > 0) == c.flagged || r.Seen == 0 {
			t.Errorf("%s: ip_count range %+v", c.model, r)
		}
		recs, err := csv.NewReader(strings.NewReader(run(t, predict, "-model", c.model, "-in", testF, "-assess"))).ReadAll()
		if err != nil {
			t.Fatal(err)
		}
		nFlagged := 0
		if len(recs) != len(rows)+1 {
			t.Fatalf("%s: %d predict rows, want %d", c.model, len(recs)-1, len(rows))
		}
		for i, r := range rows {
			x := make([]float64, len(cols))
			for j, col := range cols {
				if x[j] = math.NaN(); r[col] != "" {
					if x[j], err = strconv.ParseFloat(r[col], 64); err != nil {
						t.Fatal(err)
					}
				}
			}
			_, p := m.PredictClassProba(x)
			if got, want := recs[i+1][2], strconv.FormatFloat(p, 'f', 4, 64); got != want {
				t.Errorf("%s row %d: P %s, want %s", c.model, i, got, want)
			}
			if strings.Contains(recs[i+1][3], "ip_count") {
				nFlagged++
				if !c.flagged || !blanked[i] {
					t.Errorf("%s row %d (ip_count %q): status %q", c.model, i, r[cols[slices.Index(m.FeatureNames, "ip_count")]], recs[i+1][3])
				}
			}
		}
		if c.flagged && nFlagged == 0 {
			t.Errorf("%s: no row with ip_count missing is flagged", c.model)
		}
		t.Logf("%s: %d of %d rows with ip_count missing flagged", filepath.Base(c.model), nFlagged, len(blanked))
	}
	run(t, eval, "-model", model, "-in", testF, "-target", "label")
	run(t, tune, "-model", model, "-in", testF, "-target", "label")
	calibrated := filepath.Join(dir, "calibrated.json")
	run(t, calibrate, "-model", model, "-in", calibF, "-target", "label", "-out", calibrated)
	run(t, coverage, "-model", calibrated, "-in", testF, "-target", "label")

	// a column empty in every row is more likely a bad export: train says so
	lines := strings.Split(strings.TrimRight(string(mustRead(t, filepath.Join(d, "train.csv"))), "\n"), "\n")
	for i := 1; i < len(lines); i++ {
		f := strings.Split(lines[i], ",")
		f[4] = ""
		lines[i] = strings.Join(f, ",")
	}
	empty := filepath.Join(dir, "empty.csv")
	if err := os.WriteFile(empty, []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	out := run(t, train, "-in", empty, "-target", "label", "-ignore", "source,url", "-rounds", "5", "-out", filepath.Join(dir, "empty.json"))
	if want := `WARNING: column "ip_count" is empty in every training row`; !strings.Contains(out, want) {
		t.Errorf("train on an empty column: no %q in\n%s", want, out)
	}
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
	// why names a bad cell by row and column
	if _, err := capture(t, func() error { return why([]string{"-model", model, "-in", filepath.Join(dir, "bad.csv"), "-row", "4"}) }); err == nil || err.Error() != `row 4: column "ip_count": "NaN" is not finite` || !strings.Contains(guide, err.Error()) {
		t.Errorf("why: %v", err)
	}
}
