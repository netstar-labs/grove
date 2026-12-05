package serve

import (
	"encoding/json"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// The latency walkthrough in example/data/latency quotes these replies. This
// test reruns its key requests from the committed files and checks the quoted
// numbers, so a change to grove that moves them fails here: rerun the
// walkthrough and update its README.
func TestLatencyWalkthrough(t *testing.T) {
	file := func(name string) json.RawMessage {
		b, err := os.ReadFile(filepath.Join("..", "..", "example", "data", "latency", name))
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	near := func(a, b float64) bool { return math.Abs(a-b) < 0.05 }
	h := New(t.TempDir()).Handler()

	var tr TrainResponse
	mustCall(t, h, "/train", file("train.json"), &tr)
	if tr.Objective != "regression" || tr.Trees != 200 {
		t.Fatalf("train: %+v", tr)
	}
	var cr CalibrateResponse
	mustCall(t, h, "/calibrate", file("calib.json"), &cr)
	if q := cr.Calibration.Thresholds[0].Q; !near(q, 51.69) {
		t.Errorf("calibrate: q %v, README says 51.69", q)
	}
	var cv CoverageResponse
	mustCall(t, h, "/coverage", file("test.json"), &cv)
	if cv.Rows != 1000 || cv.Covered != 900 {
		t.Errorf("coverage: %d of %d, README says 900 of 1000", cv.Covered, cv.Rows)
	}
	var pr PredictResponse
	mustCall(t, h, "/predict", file("rows.json"), &pr)
	wantV := []float64{20.9, 497.9, 180.1, 198.3}
	for i, v := range pr.Values {
		if !near(v, wantV[i]) || pr.Status[i] != "determined" {
			t.Errorf("predict row %d: %v %s, README says %v determined", i+1, v, pr.Status[i], wantV[i])
		}
	}
	if lo := float64(pr.Intervals[0][0]); !near(lo, -30.79) {
		t.Errorf("predict: row 1 interval starts at %v, README says -30.8", lo)
	}
	// coverage by band of true latency, as bands.jq computes it
	var test struct {
		Features json.RawMessage `json:"features"`
		Labels   []float64       `json:"labels"`
	}
	if err := json.Unmarshal(file("test.json"), &test); err != nil {
		t.Fatal(err)
	}
	readme, err := os.ReadFile(filepath.Join("..", "..", "example", "data", "latency", "README.md"))
	if err != nil {
		t.Fatal(err)
	}
	_, jqErr := exec.LookPath("jq")
	bands := func(toMs func(float64) float64) [3]int {
		var all PredictResponse
		mustCall(t, h, "/predict", map[string]any{"features": test.Features, "set": true}, &all)
		for i := range all.Intervals { // in ms, as the README converts them
			all.Intervals[i] = [2]Num{Num(toMs(float64(all.Intervals[i][0]))), Num(toMs(float64(all.Intervals[i][1])))}
		}
		if jqErr == nil { // bands.jq itself, as the README runs it
			dir := t.TempDir()
			pred, _ := json.Marshal(all)
			os.WriteFile(filepath.Join(dir, "pred.json"), pred, 0o644)
			cmd := exec.Command("jq", "-c", "-s", "-f", "bands.jq", filepath.Join(dir, "pred.json"), "test.json")
			cmd.Dir = filepath.Join("..", "..", "example", "data", "latency")
			out, err := cmd.Output()
			if err != nil {
				t.Fatalf("jq bands.jq: %v", err)
			}
			for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
				if !strings.Contains(string(readme), line) {
					t.Errorf("bands.jq printed %s, which the README does not quote", line)
				}
			}
		}
		var covered [3]int
		for i, y := range test.Labels {
			b := 0
			if y >= 200 {
				b = 2
			} else if y >= 60 {
				b = 1
			}
			if lo, hi := float64(all.Intervals[i][0]), float64(all.Intervals[i][1]); lo <= y && y <= hi {
				covered[b]++
			}
		}
		return covered
	}
	if jqErr != nil {
		t.Log("jq not installed: bands.jq not run")
	}
	if got := bands(func(v float64) float64 { return v }); got != [3]int{132, 558, 210} {
		t.Errorf("bands, ms model: covered %v, README says 132, 558, 210", got)
	}

	// decoded as plain JSON, so the field names the README's jq reads are checked too
	var wr struct {
		Rows []struct {
			Value       float64 `json:"value"`
			Status      string  `json:"status"`
			Explanation struct {
				Method   string           `json:"method"`
				Bias     float64          `json:"bias"`
				Contribs []map[string]any `json:"contribs"`
			} `json:"explanation"`
		} `json:"rows"`
	}
	mustCall(t, h, "/why", map[string]any{"features": []any{[]any{nil, 30, 0, 1, 14}}}, &wr)
	e := wr.Rows[0].Explanation
	if e.Method != "shap" || !near(e.Bias, 165.69) || e.Contribs[0]["name"] != "cache_hit" || !near(e.Contribs[0]["delta"].(float64), 25.10) {
		t.Errorf("why: %+v, README says shap, bias 165.69, cache_hit +25.10 first", e)
	}
	if last := e.Contribs[len(e.Contribs)-1]; last["name"] != "payload_kb" || last["value"] != nil {
		t.Errorf("why: last contribution %v, README says payload_kb with value null", last)
	}

	// the log-target fix: labels replaced by their logs, as jq '.labels |= map(log)' does
	logBody := func(name string) map[string]any {
		var b map[string]any
		if err := json.Unmarshal(file(name), &b); err != nil {
			t.Fatal(err)
		}
		for i, y := range b["labels"].([]any) {
			b["labels"].([]any)[i] = math.Log(y.(float64))
		}
		return b
	}
	mustCall(t, h, "/train", logBody("train.json"), nil)
	mustCall(t, h, "/calibrate", logBody("calib.json"), &cr)
	if q := cr.Calibration.Thresholds[0].Q; math.Abs(q-0.2864) > 0.0001 {
		t.Errorf("log calibrate: q %v, README says 0.2864", q)
	}
	mustCall(t, h, "/coverage", logBody("test.json"), &cv)
	if cv.Covered != 915 {
		t.Errorf("log coverage: %d, README says 915", cv.Covered)
	}
	if got := bands(math.Exp); got != [3]int{116, 538, 261} {
		t.Errorf("bands, log model: covered %v, README says 116, 538, 261", got)
	}
}
