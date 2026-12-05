package serve

import (
	"math"
	"testing"

	"github.com/netstar-labs/grove"
)

// checkCF compares a /counterfactual reply with the library, field by field.
func checkCF(t *testing.T, tag string, m *grove.Model, x []float64, o grove.CounterfactualOptions, cr CounterfactualResponse) int {
	t.Helper()
	want, err := m.Counterfactuals(x, o)
	if err != nil {
		t.Fatal(err)
	}
	if cr.Class != want.Class || cr.Label != className(m, want.Class) || cr.Complete != want.Complete || cr.Evaluated != want.Evaluated || len(cr.Found) != len(want.Found) || cr.Found == nil {
		t.Fatalf("%s: reply %+v, library %+v", tag, cr, want)
	}
	pairs := 0
	for i, w := range want.Found {
		g := cr.Found[i]
		if g.Class != w.Class || g.Label != className(m, w.Class) || g.Score != w.Score || g.Cost != w.Cost || g.Status != w.Status.String() || len(g.Changes) != len(w.Changes) {
			t.Fatalf("%s answer %d: %+v, library %+v", tag, i, g, w)
		}
		for j, wc := range w.Changes {
			gc := g.Changes[j]
			if gc.Feature != wc.Feature || gc.Name != wc.Name || gc.From != wc.From || gc.To != wc.To || !same(gc.Lo, wc.Lo) || !same(gc.Hi, wc.Hi) {
				t.Fatalf("%s answer %d change %d: %+v, library %+v", tag, i, j, gc, wc)
			}
		}
		if len(w.Changes) == 2 {
			pairs++
		}
	}
	return pairs
}

func TestCounterfactualMatchesLibrary(t *testing.T) {
	h, m, _, X, _ := whyServer(t)
	f64 := func(v float64) *float64 { return &v }
	probe := append(X[:30:30], []float64{50, 10, 0.5}, []float64{500, 40, 0.5}, []float64{50, math.NaN(), 0.5}, []float64{5000, 30, 0.5})
	pairs, found, short := 0, 0, 0
	for i, x := range probe {
		body := map[string]any{"row": rows([][]float64{x})[0]}
		o := grove.CounterfactualOptions{}
		switch i % 5 {
		case 1:
			body["rules"] = map[string]any{"age": map[string]any{"fixed": true}}
			o.Rules = map[int]grove.FeatureRule{0: {Fixed: true}}
		case 2:
			body["rules"] = map[string]any{"ips": map[string]any{"dir": "up", "max": 45}, "age": map[string]any{"dir": "down", "min": 20, "weight": 2}}
			o.Rules = map[int]grove.FeatureRule{1: {Dir: 1, Max: f64(45)}, 0: {Dir: -1, Min: f64(20), Weight: 2}}
		case 3:
			body["any_status"], body["n"], body["cut"] = true, 2, 0.3
			o.AllowUndetermined, o.N = true, 2
			if i == 3 {
				body["max_eval"], o.MaxEval = 40, 40
			}
			o.Margin, _ = grove.Margin(0.3)
		case 4:
			body["max_features"], body["target_label"] = 1, "bad"
			o.MaxFeatures = 1
			if cur, _ := m.Counterfactuals(x, grove.CounterfactualOptions{N: 1}); cur.Class == 1 {
				body["target_label"] = "benign"
				zero := 0
				o.Target = &zero
			} else {
				one := 1
				o.Target = &one
			}
		}
		var cr CounterfactualResponse
		mustCall(t, h, "/counterfactual", body, &cr)
		pairs += checkCF(t, "probe", m, x, o, cr)
		found += len(cr.Found)
		if !cr.Complete {
			short++ // max_eval 40 ran out
		}
	}
	if pairs == 0 || found < 20 || short == 0 { // an open end ("-Inf") is covered by TestWireNumbers
		t.Errorf("fixture: %d answers, %d with two features, %d stopped by max_eval", found, pairs, short)
	}
	// noise out of range: an answer that leaves it there is not determined,
	// and only any_status admits it
	x := []float64{50, 10, 9}
	loose := 0
	for _, loosen := range []bool{false, true} {
		var cr CounterfactualResponse
		mustCall(t, h, "/counterfactual", map[string]any{"row": x, "any_status": loosen}, &cr)
		checkCF(t, "out of range", m, x, grove.CounterfactualOptions{AllowUndetermined: loosen}, cr)
		for _, f := range cr.Found {
			if f.Status != "determined" {
				loose++
			}
		}
	}
	if loose == 0 {
		t.Error("fixture: no answer that is not determined")
	}
}

func TestCounterfactualErrors(t *testing.T) {
	h, _, _, _, _ := whyServer(t)
	row := []any{50, 10, 0.5}
	for _, tc := range []struct {
		name string
		body map[string]any
	}{
		{"short row", map[string]any{"row": []any{1}}},
		{"unknown rule feature", map[string]any{"row": row, "rules": map[string]any{"zz": map[string]any{"fixed": true}}}},
		{"bad dir", map[string]any{"row": row, "rules": map[string]any{"age": map[string]any{"dir": "sideways"}}}},
		{"negative weight", map[string]any{"row": row, "rules": map[string]any{"age": map[string]any{"weight": -1}}}},
		{"target and label", map[string]any{"row": row, "target": 1, "target_label": "bad"}},
		{"unknown label", map[string]any{"row": row, "target_label": "nope"}},
		{"target is current", map[string]any{"row": []any{500, 10, 0.5}, "target": 0}},
		{"target_label is current", map[string]any{"row": []any{500, 10, 0.5}, "target_label": "benign"}},
		{"max_features 3", map[string]any{"row": row, "max_features": 3}},
		{"n too big", map[string]any{"row": row, "n": 51}},
		{"max_eval negative", map[string]any{"row": row, "max_eval": -1}},
		{"max_eval too big", map[string]any{"row": row, "max_eval": 100_000_001}},
		{"margin and cut", map[string]any{"row": row, "margin": 0, "cut": 0.5}},
	} {
		if code, b := send(t, h, "/counterfactual", tc.body); code != 400 {
			t.Errorf("%s: %d %s, want 400", tc.name, code, b)
		}
	}
	if code, _ := send(t, New(t.TempDir()).Handler(), "/counterfactual", map[string]any{"row": row}); code != 409 {
		t.Errorf("no model: %d, want 409", code)
	}
}
