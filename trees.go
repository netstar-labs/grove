package grove

import (
	"errors"
	"fmt"
	"slices"
)

// Node is a read-only view of one node of one tree, for drawing and auditing a
// model. Internal nodes route on "feature <= Threshold" to Left, otherwise to
// Right; a missing feature goes the way DefaultLeft says. A leaf carries Value,
// the amount it adds to the class's raw score (the learning rate is already in
// it), so a row's raw score is Base plus the Value of the leaf it reaches in
// every tree. Left and Right index the slice TreeNodes returns; node 0 is the
// root.
type Node struct {
	Leaf        bool
	Feature     int
	Threshold   float64
	Left, Right int
	Value       float64
	Gain        float64 // split gain: what the split bought on the training rows
	Cover       float64 // summed hessian of the training rows that reached the node; 0 in a model saved before it was recorded
	DefaultLeft bool
}

// maxWalkDepth is the deepest tree that SHAP, PartialDependence and
// Counterfactuals will walk. They recurse one call per level, and a crafted
// file (Load has no depth limit; Fit stops at 64) can name a tree so deep that
// the recursion overflows the goroutine stack, which cannot be recovered. At
// about 100 to 160 bytes a level the stack gives out near three million levels
// on the default 1 GB maximum, so this is far above any trained tree and far
// below the crash.
var maxWalkDepth = 100_000

// errTooDeep is what those methods return for a tree deeper than maxWalkDepth.
var errTooDeep = errors.New("grove: a tree is too deep to walk recursively; SHAP, partial dependence and counterfactuals refuse it (Predict has no such limit)")

// checkDepth returns errTooDeep when a tree of the class (every class when
// class < 0) is more than maxWalkDepth edges deep. A tree's children come after
// their parent (Load checks it), so one forward pass over the nodes gives every
// depth, and the pass stops at the first node too deep.
func (m *Model) checkDepth(class int) error {
	var d []int
	for _, round := range m.Rounds {
		for c := range round {
			if class >= 0 && c != class {
				continue
			}
			nodes := round[c].Nodes
			d = slices.Grow(d[:0], len(nodes))[:len(nodes)]
			clear(d)
			for i := range nodes {
				if d[i] > maxWalkDepth {
					return errTooDeep
				}
				if n := &nodes[i]; !n.Leaf {
					d[n.Left], d[n.Right] = d[i]+1, d[i]+1
				}
			}
		}
	}
	return nil
}

// ErrTree reports a round or class that names no tree.
var ErrTree = errors.New("grove: no such tree")

func (m *Model) treeAt(round, class int) (*tree, error) {
	if round < 0 || round >= len(m.Rounds) || class < 0 || class >= len(m.Rounds[round]) {
		return nil, fmt.Errorf("%w: round %d, class %d of %d trees (%d rounds × %d classes)", ErrTree, round, class, m.TreeCount(), len(m.Rounds), m.NumClass)
	}
	return &m.Rounds[round][class], nil
}

// TreeNodes returns a copy of the nodes of the tree grown in the given round
// (0-based) for the given class (0 for Binary and Regression). The round count
// is TreeCount()/NumClass. The copy is the caller's: changing it does not
// change the model.
func (m *Model) TreeNodes(round, class int) ([]Node, error) {
	t, err := m.treeAt(round, class)
	if err != nil {
		return nil, err
	}
	out := make([]Node, len(t.Nodes))
	for i, n := range t.Nodes {
		out[i] = Node{Leaf: n.Leaf, Feature: n.Feature, Threshold: n.Threshold, Left: n.Left, Right: n.Right,
			Value: n.Value, Gain: n.Gain, Cover: n.Cover, DefaultLeft: n.DefaultLeft}
	}
	return out, nil
}

// TreePath returns the indices, root first, of the nodes x passes through in
// one tree; the last is the leaf Predict reads. It routes exactly as Predict
// does, a missing (NaN) feature following the node's default direction.
func (m *Model) TreePath(round, class int, x []float64) ([]int, error) {
	t, err := m.treeAt(round, class)
	if err != nil {
		return nil, err
	}
	if len(x) < m.NumFeature {
		return nil, fmt.Errorf("grove: row has %d features, the model needs %d", len(x), m.NumFeature)
	}
	path := []int{0}
	for i := 0; !t.Nodes[i].Leaf; {
		n := &t.Nodes[i]
		v := x[n.Feature]
		goLeft := n.DefaultLeft
		if v == v {
			goLeft = v <= n.Threshold
		}
		if goLeft {
			i = n.Left
		} else {
			i = n.Right
		}
		path = append(path, i)
	}
	return path, nil
}
