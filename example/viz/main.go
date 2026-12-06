// Viz demo: draw a row's explanation as an HTML page from the library, with no
// CLI and no CSV. It trains a binary model and a regression model in-process
// (the CLI trains classifiers only, so this is also how to draw a regression
// row) and writes one page for each into the directory given by -o.
//
//	GOWORK=off go run ./example/viz -o /tmp/grove-viz
//	open /tmp/grove-viz/binary.html
package main

import (
	"bytes"
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"

	"github.com/netstar-labs/grove"
	"github.com/netstar-labs/grove/pkg/viz"
)

func main() {
	out := flag.String("o", ".", "directory to write binary.html and regression.html to")
	flag.Parse()
	if err := run(*out); err != nil {
		fmt.Fprintln(os.Stderr, "viz example:", err)
		os.Exit(1)
	}
}

func run(dir string) error {
	rng := rand.New(rand.NewSource(1))
	const n = 2000
	X := make([][]float64, n)
	yb := make([]float64, n) // binary: risky when the domain is young and the IP count high
	yr := make([]float64, n) // regression: a smooth value with noise
	for i := range X {
		age, ips, noise := rng.Float64()*1000, rng.Float64()*50, rng.Float64()
		X[i] = []float64{age, ips, noise}
		if (age < 100 && ips > 20) || rng.Float64() < 0.03 {
			yb[i] = 1
		}
		yr[i] = 0.02*age - 0.5*ips + rng.NormFloat64()
	}
	names := []string{"domain_age_days", "ip_count", "noise"}
	row := []float64{40, 35, 0.5} // a young domain with many IPs

	bin, err := grove.Fit(X, yb, grove.Params{Objective: grove.Binary, Rounds: 60, MaxDepth: 3, Seed: 1})
	if err != nil {
		return err
	}
	bin.FeatureNames = names
	reg, err := grove.Fit(X, yr, grove.Params{Objective: grove.Regression, Rounds: 60, MaxDepth: 3, Seed: 1})
	if err != nil {
		return err
	}
	reg.FeatureNames = names

	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	for _, c := range []struct {
		file, title, subtitle, scale, score string
		m                                   *grove.Model
		unit                                bool
	}{
		{"binary.html", "grove viz: a binary row", fmt.Sprintf("P(1) = %.4f", bin.Predict(row)[0]), "log-odds of 1", "P(1)", bin, true},
		{"regression.html", "grove viz: a regression row", fmt.Sprintf("predicted value %.4f", reg.PredictValue(row)), "value", "value", reg, false},
	} {
		page, err := draw(c.m, row, c.title, c.subtitle, c.scale, c.score, c.unit)
		if err != nil {
			return fmt.Errorf("%s: %w", c.file, err)
		}
		if err := os.WriteFile(filepath.Join(dir, c.file), page, 0o644); err != nil {
			return err
		}
		fmt.Println("wrote", filepath.Join(dir, c.file))
	}
	return nil
}

// draw builds the four charts for one row of one model and wraps them in a page.
func draw(m *grove.Model, x []float64, title, subtitle, scale, score string, unit bool) ([]byte, error) {
	// 1. The waterfall: the Shapley values of the row's score.
	e, err := m.SHAP(x, 0)
	if err != nil {
		return nil, err
	}
	wf, err := viz.Waterfall(e, viz.WaterfallOptions{Scale: scale, Label: "this row"})
	if err != nil {
		return nil, err
	}
	doc := viz.Doc{Title: title, Subtitle: subtitle, Sections: []viz.Section{{Heading: "What moved this score", Body: wf}}}

	// 2. A sweep of the feature that moved the score most: the exact output
	// along it, with the other features held at the row's values.
	f := e.Contribs[0].Feature
	s, err := m.Sweep(x, f, 0)
	if err != nil {
		return nil, err
	}
	o := viz.SweepOptions{Score: score, Unit: unit, Label: "this row", Range: &m.Ranges[f]}
	if unit {
		cut := 0.5
		o.Cut = &cut
	}
	sw, err := viz.Sweep(s, o)
	if err != nil {
		return nil, err
	}
	doc.Sections = append(doc.Sections, viz.Section{Heading: "Sweep: " + e.Contribs[0].Name, Body: sw})

	// 3. The split map: where the model cuts each of its most used features.
	sm, err := viz.SplitMap(m, x, viz.SplitMapOptions{Top: 3})
	if err != nil {
		return nil, err
	}
	doc.Sections = append(doc.Sections, viz.Section{Heading: "Where the model cuts", Body: sm})

	// 4. The row's path through the tree that moved its score most.
	best, bestRound := -1.0, 0
	for r := 0; r < m.TreeCount()/m.NumClass; r++ {
		nodes, _ := m.TreeNodes(r, 0)
		path, _ := m.TreePath(r, 0, x)
		if v := math.Abs(nodes[path[len(path)-1]].Value); v > best {
			best, bestRound = v, r
		}
	}
	nodes, _ := m.TreeNodes(bestRound, 0)
	path, _ := m.TreePath(bestRound, 0, x)
	tp, err := viz.TreePath(nodes, path, viz.TreeOptions{Names: m.FeatureNames, X: x, Label: "this row"})
	if err != nil {
		return nil, err
	}
	doc.Sections = append(doc.Sections, viz.Section{Heading: fmt.Sprintf("Tree %d: the path this row took", bestRound+1), Body: tp})

	var page bytes.Buffer
	if err := viz.Page(&page, doc); err != nil {
		return nil, err
	}
	return page.Bytes(), nil
}
