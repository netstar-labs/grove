package main

import (
	"os"
	"path/filepath"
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
