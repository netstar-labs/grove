// Package grove is a small, dependency-free gradient-boosted decision tree
// library: it grows an ensemble of shallow regression trees over histogram-
// binned features to model binary (logistic), multiclass (softmax), and
// regression (squared-error) targets,
// then scores new rows with a pure-Go Predict and reports which features drove
// the fit. Training and inference share one toolchain and zero third-party deps,
// so a model trains offline and scores inline anywhere Go runs — no Python
// runtime, no native library, a static binary on any host.
//
// The whole engine is standard library only. The design favours legibility and
// determinism over raw speed: a seeded fit is reproducible, and every tree is a
// plain slice of nodes you can serialize, inspect, and diff.
package grove

import (
	"errors"
	"fmt"
	"math"
	"math/rand"
)

// Objective names the loss the ensemble is trained against.
const (
	Binary     = "binary"     // logistic loss over {0,1} labels
	Multiclass = "multiclass" // softmax over class indices [0, NumClass)
	Regression = "regression" // squared-error loss over continuous targets
)

// maxNumClass, maxRounds and maxDepth cap fields that size allocations and loop
// bounds directly (NumClass drives several O(NumClass) and O(Rounds*NumClass)
// allocations in Fit; Rounds has no cancellation hook, so nothing else stops
// an absurd value from running to completion). All are generous ceilings for
// any real GBDT problem — chosen to guard the untrusted-input path (a served
// model's Train/grove_train request) without constraining legitimate use.
// MaxDepth is capped for another cost: trees over many distinct features can
// reach depth n-1, and TreeSHAP takes time cubic in depth.
const (
	maxNumClass = 10_000
	maxRounds   = 1_000_000
	maxDepth    = 64
)

// Params configures a fit. The zero value is usable: Fit fills unset (zero)
// fields with the defaults below, and an empty Objective means Binary.
// Multiclass needs NumClass of 2 or more. Default gives the same values
// explicitly.
type Params struct {
	Objective      string  // Binary, Multiclass, or Regression
	NumClass       int     // classes for Multiclass (ignored for Binary)
	Rounds         int     // boosting rounds (trees for Binary, Rounds×NumClass total)
	LearningRate   float64 // shrinkage applied to each tree's leaves
	MaxDepth       int     // maximum tree depth, at most 64
	MaxBins        int     // regular histogram bins per feature (2..255); one additional bin (beyond MaxBins) always holds missing values
	Lambda         float64 // L2 regularization on leaf weights (0 uses the default; negative = none)
	Gamma          float64 // minimum gain to make a split, 0 or more
	MinChildWeight float64 // minimum summed hessian in a child
	Subsample      float64 // row fraction sampled per tree (0..1]
	ValFraction    float64 // rows held out for early-stopping validation (0 = none, capped at 0.5)
	EarlyStop      int     // stop after this many rounds without val-loss improvement (0 = off; needs at least 4 rows)
	Seed           int64   // RNG seed for subsampling + the val split (reproducible)
}

// Default returns sensible starting parameters for the given objective.
func Default(objective string, numClass int) Params {
	return Params{
		Objective:      objective,
		NumClass:       numClass,
		Rounds:         100,
		LearningRate:   0.1,
		MaxDepth:       6,
		MaxBins:        255, // capped so +1 missing bin still fits a uint8 index
		Lambda:         1,
		Gamma:          0,
		MinChildWeight: 1,
		Subsample:      1,
		Seed:           1,
	}
}

// fill replaces zero-valued fields with defaults and validates the essentials.
func (p *Params) fill() error {
	if p.Objective == "" {
		p.Objective = Binary
	}
	if p.Objective != Binary && p.Objective != Multiclass && p.Objective != Regression {
		return errors.New("grove: unknown objective " + p.Objective)
	}
	if p.Objective == Multiclass && p.NumClass < 2 {
		return errors.New("grove: multiclass requires NumClass >= 2")
	}
	if p.Objective == Multiclass && p.NumClass > maxNumClass {
		return fmt.Errorf("grove: NumClass exceeds the maximum of %d", maxNumClass)
	}
	// A NaN or infinite knob gives a meaningless model, and one that cannot
	// be saved: its parameters are recorded in the model's JSON.
	for _, kv := range []struct {
		name string
		v    float64
	}{{"LearningRate", p.LearningRate}, {"Lambda", p.Lambda}, {"Gamma", p.Gamma},
		{"MinChildWeight", p.MinChildWeight}, {"Subsample", p.Subsample}, {"ValFraction", p.ValFraction}} {
		if math.IsNaN(kv.v) || math.IsInf(kv.v, 0) {
			return errors.New("grove: " + kv.name + " must be finite")
		}
	}
	// The best gain starts at Gamma, so a negative one lets a split with no
	// gain through. Zero already means no minimum.
	if p.Gamma < 0 {
		return errors.New("grove: Gamma must not be negative")
	}
	d := Default(p.Objective, p.NumClass)
	if p.Rounds <= 0 {
		p.Rounds = d.Rounds
	}
	if p.Rounds > maxRounds {
		return errors.New("grove: Rounds exceeds the maximum of 1000000")
	}
	if p.LearningRate <= 0 {
		p.LearningRate = d.LearningRate
	}
	if p.MaxDepth <= 0 {
		p.MaxDepth = d.MaxDepth
	}
	if p.MaxDepth > maxDepth {
		return errors.New("grove: MaxDepth exceeds the maximum of 64")
	}
	if p.MaxBins < 2 {
		p.MaxBins = d.MaxBins
	}
	if p.MaxBins > 255 {
		p.MaxBins = 255 // 255 regular + 1 missing bin = 256, the full uint8 index range
	}
	// A zero Lambda takes the default like the other knobs; pass a negative
	// value (clamped to 0) when you want literally no L2 regularization.
	if p.Lambda == 0 {
		p.Lambda = d.Lambda
	}
	if p.Lambda < 0 {
		p.Lambda = 0
	}
	if p.MinChildWeight <= 0 {
		p.MinChildWeight = d.MinChildWeight
	}
	if p.Subsample <= 0 || p.Subsample > 1 {
		p.Subsample = 1
	}
	if p.EarlyStop > 0 && p.ValFraction <= 0 {
		p.ValFraction = 0.1 // sensible default hold-out when early stopping is on
	}
	if p.ValFraction < 0 {
		p.ValFraction = 0
	}
	if p.ValFraction > 0.5 {
		p.ValFraction = 0.5
	}
	if p.Seed == 0 {
		p.Seed = d.Seed
	}
	return nil
}

// ---- small numeric helpers -------------------------------------------------

// sigmoid is 1/(1+e^-x) for every x: each step is one rounded monotone
// operation, so it never falls as x rises, and a model constrained to a rising
// raw score is rising in probability too. (The e^x/(1+e^x) form for x < 0 can
// fall by an ulp, its numerator and denominator rounding apart.) For large
// negative x, e^-x is +Inf and the result is 0.
func sigmoid(x float64) float64 {
	return 1 / (1 + math.Exp(-x))
}

// softmax fills out with the normalized exponentials of raw (stable).
func softmax(raw, out []float64) {
	m := raw[0]
	for _, v := range raw[1:] {
		if v > m {
			m = v
		}
	}
	var s float64
	for k, v := range raw {
		e := math.Exp(v - m)
		out[k] = e
		s += e
	}
	for k := range out {
		out[k] /= s
	}
}

func clamp[T int | float64](v, lo, hi T) T { return max(lo, min(hi, v)) }

func iota0(n int) []int {
	s := make([]int, n)
	for i := range s {
		s[i] = i
	}
	return s
}

// partialSample shuffles the first k entries of perm in place (partial
// Fisher–Yates) and returns that prefix — a without-replacement sample of size
// k drawn with no allocation. perm stays a permutation of its own elements, so
// it can be reused across rounds.
func partialSample(perm []int, k int, rng *rand.Rand) []int {
	n := len(perm)
	for i := 0; i < k; i++ {
		j := i + rng.Intn(n-i)
		perm[i], perm[j] = perm[j], perm[i]
	}
	return perm[:k]
}
