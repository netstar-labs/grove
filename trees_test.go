package grove

import (
	"errors"
	"math"
	"math/rand"
	"testing"
)

func treeFixture(t *testing.T, obj string, classes int) (*Model, [][]float64) {
	t.Helper()
	rng := rand.New(rand.NewSource(11))
	X := make([][]float64, 500)
	y := make([]float64, 500)
	for i := range X {
		X[i] = []float64{rng.Float64() * 10, rng.Float64() * 10, rng.Float64()}
		switch obj {
		case Regression:
			y[i] = 2*X[i][0] - X[i][1]
		case Multiclass:
			y[i] = float64(int(X[i][0]/10*float64(classes)) % classes)
		default:
			if X[i][0] > 5 && X[i][1] < 6 {
				y[i] = 1
			}
		}
	}
	p := Params{Objective: obj, Rounds: 15, MaxDepth: 3, Seed: 2}
	if obj == Multiclass {
		p.NumClass = classes
	}
	m, err := Fit(X, y, p)
	if err != nil {
		t.Fatal(err)
	}
	return m, X
}

// TestTreePathMatchesPredict pins TreePath to the routing Predict uses, since
// they are separate code: for every kind of model, every tree, rows with
// missing values included, the leaf TreePath ends at has the value predict
// reads, and base plus those values is the raw score.
func TestTreePathMatchesPredict(t *testing.T) {
	cases := []struct {
		name string
		obj  string
		k    int
	}{{"binary", Binary, 2}, {"multiclass", Multiclass, 3}, {"regression", Regression, 1}}
	for _, c := range cases {
		m, X := treeFixture(t, c.obj, c.k)
		rng := rand.New(rand.NewSource(1))
		rounds := m.TreeCount() / m.NumClass
		if rounds != len(m.Rounds) {
			t.Fatalf("%s: TreeCount/NumClass = %d, %d rounds", c.name, rounds, len(m.Rounds))
		}
		for i := 0; i < len(X); i += 5 {
			x := append([]float64(nil), X[i]...)
			if i%2 == 0 { // blank a feature, as a missing cell does
				x[rng.Intn(len(x))] = math.NaN()
			}
			for class := 0; class < m.NumClass; class++ {
				raw := m.Base[class]
				for r := 0; r < rounds; r++ {
					path, err := m.TreePath(r, class, x)
					if err != nil {
						t.Fatal(err)
					}
					nodes, err := m.TreeNodes(r, class)
					if err != nil {
						t.Fatal(err)
					}
					leaf := nodes[path[len(path)-1]]
					if !leaf.Leaf || path[0] != 0 {
						t.Fatalf("%s: path %v does not run root to leaf", c.name, path)
					}
					for s := 0; s+1 < len(path); s++ { // each step is a child of the last
						if p := nodes[path[s]]; p.Leaf || (p.Left != path[s+1] && p.Right != path[s+1]) {
							t.Fatalf("%s: step %d of %v is not a child", c.name, s, path)
						}
					}
					if want := m.Rounds[r][class].predict(x); leaf.Value != want {
						t.Fatalf("%s: round %d class %d: leaf %g, predict %g", c.name, r, class, leaf.Value, want)
					}
					raw += leaf.Value
				}
				if want := m.RawScore(x, class); c.obj != Regression && math.Abs(raw-want) > 1e-9 {
					t.Fatalf("%s: base plus leaves %g, raw score %g", c.name, raw, want)
				}
			}
		}
	}
}

// TestTreePathOnThresholds puts a row exactly on every split threshold in the
// model, where "<=" and "<" disagree, for every kind of model and every class.
func TestTreePathOnThresholds(t *testing.T) {
	cases := []struct {
		name string
		obj  string
		k    int
	}{{"binary", Binary, 2}, {"multiclass", Multiclass, 3}, {"regression", Regression, 1}}
	for _, c := range cases {
		m, X := treeFixture(t, c.obj, c.k)
		for r := range m.Rounds {
			for class := 0; class < m.NumClass; class++ {
				nodes, err := m.TreeNodes(r, class)
				if err != nil {
					t.Fatal(err)
				}
				for _, n := range nodes {
					if n.Leaf {
						continue
					}
					x := append([]float64(nil), X[0]...)
					x[n.Feature] = n.Threshold
					path, err := m.TreePath(r, class, x)
					if err != nil {
						t.Fatal(err)
					}
					if got, want := nodes[path[len(path)-1]].Value, m.Rounds[r][class].predict(x); got != want {
						t.Fatalf("%s: round %d class %d, row on threshold %g of feature %d: path leaf %g, predict %g", c.name, r, class, n.Threshold, n.Feature, got, want)
					}
				}
			}
		}
	}
}

func TestTreeNodesIsACopyAndErrors(t *testing.T) {
	m, _ := treeFixture(t, Binary, 2)
	a, err := m.TreeNodes(0, 0)
	if err != nil {
		t.Fatal(err)
	}
	keep := a[0]
	a[0].Threshold += 1000
	a[0].Leaf = !a[0].Leaf
	b, _ := m.TreeNodes(0, 0)
	if b[0] != keep {
		t.Error("changing the returned nodes changed the model")
	}
	for _, rc := range [][2]int{{-1, 0}, {len(m.Rounds), 0}, {0, 1}, {0, -1}} {
		if _, err := m.TreeNodes(rc[0], rc[1]); !errors.Is(err, ErrTree) {
			t.Errorf("TreeNodes(%d,%d): %v, want ErrTree", rc[0], rc[1], err)
		}
		if _, err := m.TreePath(rc[0], rc[1], []float64{1, 2, 3}); !errors.Is(err, ErrTree) {
			t.Errorf("TreePath(%d,%d): %v, want ErrTree", rc[0], rc[1], err)
		}
	}
	if _, err := m.TreePath(0, 0, []float64{1}); err == nil {
		t.Error("a short row should be an error, not a panic")
	}
}
