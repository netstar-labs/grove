package serve

import (
	"math"

	"github.com/netstar-labs/grove"
)

// Work limits for one request, in the HTTP and MCP servers only: the library
// has none of them. Each is at least 100 times the largest use in the docs
// (docs/howto.md and the example walkthroughs):
//
//	/train    3000 rounds (fraud README, with early stopping), 1 class: 3000 trees;
//	          10446 rows (fraud) or 6160 rows x 3 classes (trading): 18480
//	/predict  5187 rows (fraud test set, scored with the CLI); 1000 over HTTP (latency)
//	/why      2 rows (phishing README) on the largest example model: 9706 nodes, depth 4
//
// They are variables only so tests can lower them.
var (
	maxTrainTrees  = 300_000    // Rounds x classes
	maxTrainRows   = 2_000_000  // rows x classes
	maxPredictRows = 600_000    // rows x classes
	maxWhyTreeWork = 10_000_000 // rows x nodes x depth
)

// mul multiplies two non-negative ints, stopping at MaxInt rather than wrapping.
func mul(a, b int) int {
	if a != 0 && b > math.MaxInt/a {
		return math.MaxInt
	}
	return a * b
}

// checkTrainSize refuses a /train whose total trees (Rounds x classes) or
// rows x classes pass the limits, before any fit. Only Multiclass has more
// than one class; the other objectives ignore NumClass.
func checkTrainSize(req TrainRequest) error {
	k := 1
	if req.Params.Objective == grove.Multiclass {
		k = max(1, req.Params.NumClass)
	}
	rounds := max(0, req.Params.Rounds)
	if trees := mul(rounds, k); trees > maxTrainTrees {
		if k > 1 {
			return badInput("Rounds %d x %d classes = %d trees; at most %d per request", rounds, k, trees, maxTrainTrees)
		}
		return badInput("Rounds %d = %d trees; at most %d per request", rounds, trees, maxTrainTrees)
	}
	return checkRowSize(len(req.Features), k, maxTrainRows)
}

// checkPredictSize refuses a /predict of more than maxPredictRows rows x classes.
func checkPredictSize(m *grove.Model, rows int) error {
	return checkRowSize(rows, max(1, m.NumClass), maxPredictRows)
}

func checkRowSize(rows, k, limit int) error {
	if n := mul(rows, k); n > limit {
		if k > 1 {
			return badInput("%d rows x %d classes = %d; at most %d per request", rows, k, n, limit)
		}
		return badInput("%d rows; at most %d per request", rows, limit)
	}
	return nil
}

// checkWhySize refuses a /why of more than maxWhyTreeWork rows x nodes x depth,
// which follows the cost of a row's explanation: it visits every node, and
// the work at each leaf grows with the depth squared. The older limit on
// rows x features, for the per-feature sweeps, is checked beside it.
func checkWhySize(m *grove.Model, rows int) error {
	nodes, depth := modelShape(m)
	depth = max(1, depth)
	if work := mul(mul(rows, nodes), depth); work > maxWhyTreeWork {
		return badInput("%d rows x %d nodes x depth %d = %d; at most %d per request (use /predict with assess for many rows)", rows, nodes, depth, work, maxWhyTreeWork)
	}
	return nil
}

// modelShape returns the model's total node count and its deepest tree, in
// edges from the root. A tree's children come after their parent (Load checks
// it), so one forward pass gives every depth.
func modelShape(m *grove.Model) (nodes, depth int) {
	var d []int
	for _, round := range m.Rounds {
		for _, t := range round {
			nodes += len(t.Nodes)
			d = append(d[:0], make([]int, len(t.Nodes))...)
			for i, n := range t.Nodes {
				depth = max(depth, d[i])
				if !n.Leaf {
					d[n.Left], d[n.Right] = d[i]+1, d[i]+1
				}
			}
		}
	}
	return nodes, depth
}
