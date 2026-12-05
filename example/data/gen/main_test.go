package main

import (
	"bytes"
	"os"
	"path/filepath"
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
	if n != 22 {
		t.Errorf("checked %d files, want 22", n)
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
