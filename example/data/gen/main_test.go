package main

import (
	"bytes"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

// The committed datasets are exactly what gen writes: after changing a rule,
// rerun it (GOWORK=off go run ./example/data/gen) and commit the files.
func TestCommittedFilesMatch(t *testing.T) {
	dir := t.TempDir()
	if err := generate(dir); err != nil {
		t.Fatal(err)
	}
	n := 0
	err := filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, _ := filepath.Rel(dir, path)
		want, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		got, err := os.ReadFile(filepath.Join("..", rel))
		if err != nil {
			t.Errorf("%s: not committed (%v); run go run ./example/data/gen", rel, err)
			return nil
		}
		if !bytes.Equal(got, want) {
			t.Errorf("%s differs from what gen writes; run go run ./example/data/gen", rel)
		}
		n++
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if n != 26 {
		t.Errorf("checked %d files, want 26", n)
	}
}

// phishRule is the rule the README states, checked at its corners.
func TestPhishRule(t *testing.T) {
	for _, c := range []struct {
		age, ips, subs, length int
		want                   bool
	}{
		{59, 6, 0, 20, true},   // A at its corner
		{60, 6, 0, 20, false},  // A: age not below 60
		{59, 5, 0, 20, false},  // A: too few addresses
		{5000, 1, 3, 90, true}, // B at its corner
		{5000, 1, 2, 150, false},
		{5000, 1, 5, 89, false},
	} {
		if got := phishRule(c.age, c.ips, c.subs, c.length); got != c.want {
			t.Errorf("phishRule%+v = %v", c, got)
		}
	}
}

// Each trading split ends on the last day whose ten-day label window closes
// before the next split begins: the purge drops exactly the rows that would
// see the next split's prices, and no more.
func TestTradePurge(t *testing.T) {
	files := map[string]string{}
	trading(files)
	ends := map[string]string{"train": "2024-01-01", "calib": "2025-01-01", "recent": "2025-07-01", "test": "2026-01-01"}
	for name, end := range ends {
		to, _ := time.Parse("2006-01-02", end)
		last := map[string]time.Time{} // per instrument
		for _, line := range strings.Split(strings.TrimSpace(files["trading/"+name+".csv"]), "\n")[1:] {
			inst, date, _ := strings.Cut(strings.SplitN(line, ",", 2)[0], "/")
			d, err := time.Parse("2006-01-02", date)
			if err != nil {
				t.Fatal(err)
			}
			if d.After(last[inst]) {
				last[inst] = d
			}
		}
		if len(last) != 8 {
			t.Fatalf("%s: %d instruments, want 8", name, len(last))
		}
		for inst, d := range last {
			days := weekdays(d, to.AddDate(0, 0, 30))
			// days[0] is d; the label reads days[tradeHorizon]
			if !days[tradeHorizon].Before(to) || !days[tradeHorizon+1].After(to.AddDate(0, 0, -1)) {
				t.Errorf("%s %s: last row %s, label on %s, split ends %s", name, inst, d.Format("2006-01-02"), days[tradeHorizon].Format("2006-01-02"), end)
			}
		}
	}
}

// The trading README's label and planted rule, checked at their edges: a move
// of exactly 3% is hold, and the rule needs both of its conditions.
func TestTradeRules(t *testing.T) {
	for ret, want := range map[float64]string{0.03: "hold", 0.0301: "buy", -0.03: "hold", -0.0301: "sell", 0: "hold"} {
		if got := (tradeRow{fwdRet: ret}).signal(); got != want {
			t.Errorf("signal at %v = %s, want %s", ret, got, want)
		}
	}
	for _, c := range []struct{ rsi, sup, res, want float64 }{
		{34.9, 2.9, 50, 1}, {35, 2.9, 50, 0}, {34.9, 3, 50, 0},
		{65.1, 50, 2.9, -1}, {65, 50, 2.9, 0}, {65.1, 50, 3, 0},
	} {
		if got := tradeSignal(c.rsi, c.sup, c.res); got != c.want {
			t.Errorf("tradeSignal%+v = %v", c, got)
		}
	}
}

// Every card's purchases are in one fraud file, and about one purchase in 35
// is fraud, as the README says.
func TestFraudSplit(t *testing.T) {
	files := map[string]string{}
	fraud(files)
	seen := map[string]string{}
	var rows, frauds int
	for _, name := range []string{"train", "calib", "test"} {
		for _, line := range strings.Split(strings.TrimSpace(files["fraud/"+name+".csv"]), "\n")[1:] {
			card := strings.SplitN(line, "/", 2)[0]
			if f, ok := seen[card]; ok && f != name {
				t.Fatalf("card %s is in %s and %s", card, f, name)
			}
			seen[card] = name
			rows++
			if strings.HasSuffix(line, ",yes") {
				frauds++
			}
		}
	}
	if len(seen) != fraudCards {
		t.Errorf("%d cards, want %d", len(seen), fraudCards)
	}
	if ratio := float64(rows) / float64(frauds); ratio < 34.5 || ratio > 36.5 {
		t.Errorf("one purchase in %.1f is fraud; the README says one in 35", ratio)
	}
}

// The loan README scores advice by the rule: each row of its table, from the
// review applicants as gen writes them, and the claims that utilization does
// not move z and that strain only adds to it.
func TestLoanRule(t *testing.T) {
	b, err := os.ReadFile(filepath.Join("..", "loan", "README.md"))
	if err != nil {
		t.Fatal(err)
	}
	flat := strings.Join(strings.Fields(string(b)), " ")
	files := map[string]string{}
	loan(files)
	app := map[string]loanApp{}
	for _, line := range strings.Split(strings.TrimSpace(files["loan/review.csv"]), "\n")[1:] {
		f := strings.Split(line, ",")
		num := func(i int) float64 {
			v, err := strconv.ParseFloat(f[i], 64)
			if err != nil {
				t.Fatalf("review %s column %d: %v", f[0], i, err)
			}
			return v
		}
		if f[0] == "selfemployed" {
			continue // employment_years is empty
		}
		app[f[0]] = loanApp{income: num(1), employment: int(num(2)), credit: int(num(3)), late: int(num(4)),
			debt: num(5), util: num(6), savings: num(7), loan: num(8), term: int(num(9))}
	}
	sig := func(z float64) float64 { return 1 / (1 + math.Exp(-z)) }
	// given averages P(repaid) for the advised a over the strains the
	// applicant's own debt_ratio, utilization and late_2y (in seen, before any
	// advice: paying down debt does not lower strain) make likely: the
	// generator's normal prior, normal noise on the first two (their rounding
	// and clamps ignored) and a Poisson count for the third.
	given := func(a, seen loanApp) float64 {
		var w, p float64
		for s := -6.0; s <= 6; s += 0.001 {
			lam := math.Exp(-1.2 + 0.8*s)
			d, u := (seen.debt-0.12-0.08*s)/0.08, (seen.util-0.3-0.18*s)/0.15
			wt := math.Exp(-(s*s+d*d+u*u)/2) * math.Exp(-lam) * math.Pow(lam, float64(seen.late))
			b := a
			b.stress = s
			w += wt
			p += wt * sig(loanZ(b))
		}
		return p / w
	}
	signed := func(v float64) string { return strings.Replace(fmt.Sprintf("%+.3f", v), "-", "−", 1) }
	for _, c := range []struct {
		row    string
		change func(*loanApp)
	}{
		{"`stretched`, none | 0.4075 |", nil},
		{"`stretched`, term 36 (step 6, aimed at 0.5) | 0.5915", func(a *loanApp) { a.term = 36 }},
		{"`stretched`, loan 7 (`-features 1`) | 0.8623", func(a *loanApp) { a.loan = 7 }},
		{"`stretched`, loan 9, term 36 (weighted, answer 1) | 0.8536", func(a *loanApp) { a.loan, a.term = 9, 36 }},
		{"`stretched`, debt ratio 0.13, term 48 (`-min loan_k=20`) | 0.8593", func(a *loanApp) { a.debt, a.term = 0.13, 48 }},
		{"`nearcut`, none | 0.8341 |", nil},
		{"`nearcut`, savings 0.45 (step 7, answer 1) | 0.8498", func(a *loanApp) { a.savings = 0.45 }},
		{"`nearcut`, savings 4 (step 7, with directions) | 0.8440", func(a *loanApp) { a.savings = 4 }},
	} {
		name := strings.Trim(strings.SplitN(c.row, ",", 2)[0], "`")
		a0 := app[name]
		a := a0
		dz := ""
		if c.change != nil {
			c.change(&a)
			dz = " " + signed(loanZ(a)-loanZ(a0))
			s1, s2 := a, a0
			s1.stress, s2.stress = 1.7, 1.7 // strain adds to z: the change is the same at any strain
			if math.Abs((loanZ(s1)-loanZ(s2))-(loanZ(a)-loanZ(a0))) > 1e-12 {
				t.Errorf("%s: the change in z depends on strain", c.row)
			}
		}
		want := fmt.Sprintf("%s |%s | %.3f | %.3f |", c.row, dz, sig(loanZ(a)), given(a, a0))
		if c.change == nil {
			want = fmt.Sprintf("%s | %.3f | %.3f |", c.row, sig(loanZ(a)), given(a, a0))
		}
		if !strings.Contains(flat, want) {
			t.Errorf("the README lacks %q", want)
		}
	}
	n := app["nearcut"]
	a := n
	a.savings = 0.45
	if want := fmt.Sprintf("lowers `z` by %.3f", loanZ(n)-loanZ(a)); !strings.Contains(flat, want) {
		t.Errorf("the README lacks %q", want)
	}
	a = n
	a.util = 0.065
	if loanZ(a) != loanZ(n) {
		t.Error("utilization moves z; the README says it does not")
	}
	if want := fmt.Sprintf("0.834, against %.3f by the rule", given(n, n)); !strings.Contains(flat, want) {
		t.Errorf("the README lacks %q", want)
	}
}
