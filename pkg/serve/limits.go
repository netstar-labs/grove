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
//	          10446 rows (fraud) or 6160 rows x 3 classes (trading): 18480;
//	          9706 nodes (the largest example model)
//	/predict  5187 rows (fraud test set, scored with the CLI); 1000 over HTTP (latency)
//	/why      2 rows (phishing README) on the largest example model: 9706 nodes, depth 4
//
// They are variables only so tests can lower them.
var (
	maxTrainTrees  = 300_000    // Rounds x classes
	maxTrainRows   = 2_000_000  // rows x classes
	maxPredictRows = 600_000    // rows x classes
	maxWhyTreeWork = 10_000_000 // rows x nodes x depth
	// A fit holds about 480 bytes a node at its peak (measured through Train:
	// 1.24 GB at 10000 trees of 245 nodes), so this is about 1 GB. The limits
	// above do not bound it: one feature, deep trees and a small MinChildWeight
	// grow a tree of hundreds of nodes from a few rows.
	maxTrainNodes = 2_000_000 // nodes, all trees of the fit
	// Run time follows the product, which the limits above do not bound
	// together. Scoring costs about 6 ns per row x tree x depth. A fit costs
	// 1.6 to 2 ns per row x feature x tree x depth on thousands of rows, up
	// to 13.4 ns on a few hundred rows of many features, where each node's scan
	// of every feature's bins outweighs the rows, and about 27 ns on deep trees
	// over one feature (measured on an arm64 laptop). The first limit allows about a minute of fitting in the many-
	// feature shape, and about 5 s of scoring. In the deep shape it would allow
	// nearly two minutes and some 35 GB, so maxTrainNodes bounds that. The
	// largest documented fit, 10446 rows x 11 features x 800 trees x depth 4
	// (fraud loop), is 9% of the limit; the largest HTTP /predict, 1000 rows x
	// 200 trees x depth 5 (latency), is 0.1%.
	maxTrainWork   = 4_000_000_000 // rows x features x trees x depth
	maxPredictWork = 800_000_000   // rows x trees x depth
	// /load refuses a model of more features than this. The reply to /load and
	// GET /model has one importance entry per feature, so a model file of a
	// few hundred bytes that declares 2^24 features (the library's bound)
	// would be a 33 MB reply and 130 MB of heap. At this bound a reply is
	// about 2 MB for a model that uses a few features, which is all a file
	// that small can describe. The widest model in the docs has well under
	// 100 features; a /predict row of this many is about 2 MB, inside maxBody.
	maxModelFeatures = 1 << 20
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
	if rounds == 0 {
		rounds = grove.Default(grove.Binary, 0).Rounds // what Fit fills in
	}
	if trees := mul(rounds, k); trees > maxTrainTrees {
		if k > 1 {
			return badInput("Rounds %d x %d classes = %d trees; at most %d per request", rounds, k, trees, maxTrainTrees)
		}
		return badInput("Rounds %d = %d trees; at most %d per request", rounds, trees, maxTrainTrees)
	}
	if err := checkRowSize(len(req.Features), k, maxTrainRows); err != nil {
		return err
	}
	features, depth := 0, req.Params.MaxDepth
	if len(req.Features) > 0 {
		features = len(req.Features[0])
	}
	if features > maxModelFeatures { // a model /load would refuse: Save would write a file this server cannot read back
		return badInput("%d features; at most %d per request", features, maxModelFeatures)
	}
	if depth <= 0 {
		depth = grove.Default(grove.Binary, 0).MaxDepth // what Fit fills in
	}
	trees := mul(rounds, k)
	if n := mul(mul(mul(len(req.Features), features), trees), depth); n > maxTrainWork {
		return badInput("%d rows x %d features x %d trees x depth %d = %d; at most %d per request", len(req.Features), features, trees, depth, n, maxTrainWork)
	}
	return nil
}

// checkPredictSize refuses a /predict of more than maxPredictRows rows x classes.
// It also refuses more than maxPredictWork rows x trees x depth, which is
// what a /predict costs.
func checkPredictSize(m *grove.Model, rows int) error {
	if err := checkRowSize(rows, max(1, m.NumClass), maxPredictRows); err != nil {
		return err
	}
	trees := 0
	for _, round := range m.Rounds {
		trees += len(round)
	}
	_, depth := modelShape(m)
	depth = max(1, depth)
	if n := mul(mul(rows, trees), depth); n > maxPredictWork {
		return badInput("%d rows x %d trees x depth %d = %d; at most %d per request", rows, trees, depth, n, maxPredictWork)
	}
	return nil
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

// A probe of /why's flips or of /sweep scores a row with one feature set to one
// value, and sums every tree's leaf: the cost is probes x trees, not the
// rows x nodes x depth of checkWhySize. A feature has one probe per distinct
// threshold and one more. It costs 5.5 ns per probe x tree when every tree
// splits on the feature, 8 on a loaded laptop (arm64, 5000 stumps). So 50000
// stumps on one feature, 150000 nodes, pass checkWhySize for 66 rows, yet one
// row costs 21 s. The limit allows about 4 s. The largest documented use,
// 2 rows on the largest example model (sensors: 969 distinct thresholds,
// 6 features, 450 trees, 438750 a row), is 0.18% of it.
var maxSweepWork = 500_000_000 // probes x trees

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

// sweepShape returns the number of distinct thresholds the trees compare
// feature only with (the sum over features if only is negative) and the number
// of trees: what the probes of a sweep are counted from. It counts the
// thresholds in one pass, as Sweep's sweepBase does, not sorted.
func sweepShape(m *grove.Model, only int) (thresholds, trees int) {
	type split struct {
		f int
		t float64
	}
	seen := map[split]struct{}{}
	for _, round := range m.Rounds {
		trees += len(round)
		for _, t := range round {
			for _, n := range t.Nodes {
				if !n.Leaf && (only < 0 || n.Feature == only) {
					seen[split{n.Feature, n.Threshold}] = struct{}{}
				}
			}
		}
	}
	return len(seen), trees
}

// checkFlipsSize refuses a /why whose flips would cost more than maxSweepWork:
// each row probes every feature at each of its distinct thresholds, and once
// more for the feature alone. A regression model has no flips.
func checkFlipsSize(m *grove.Model, rows int) error {
	if m.Objective == grove.Regression {
		return nil
	}
	thresholds, trees := sweepShape(m, -1)
	if work := mul(mul(rows, thresholds+m.NumFeature), trees); work > maxSweepWork {
		return badInput("%d rows x (%d distinct thresholds + %d features) x %d trees = %d; at most %d per request (use /predict with assess for many rows)", rows, thresholds, m.NumFeature, trees, work, maxSweepWork)
	}
	return nil
}

// checkSweepSize refuses a /sweep of feature f that would cost more than
// maxSweepWork: one probe per distinct threshold of f and one more. It also
// refuses a reply of more than maxPredictRows regimes x classes, each regime
// carrying a raw score per class.
func checkSweepSize(m *grove.Model, f int) error {
	thresholds, trees := sweepShape(m, f)
	if work := mul(thresholds+1, trees); work > maxSweepWork {
		return badInput("feature %d: (%d distinct thresholds + 1) x %d trees = %d; at most %d per request", f, thresholds, trees, work, maxSweepWork)
	}
	k := max(1, m.NumClass)
	if n := mul(thresholds+1, k); n > maxPredictRows {
		return badInput("feature %d: (%d distinct thresholds + 1) regimes x %d classes = %d; at most %d per request", f, thresholds, k, n, maxPredictRows)
	}
	return nil
}
