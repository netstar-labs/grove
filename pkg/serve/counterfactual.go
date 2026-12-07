package serve

import (
	"slices"

	"github.com/netstar-labs/grove"
)

// CounterfactualRequest asks for the cheapest changes to at most two features
// of one row that give it a different class (or target / target_label). The
// cost of a change is its distance as a share of the feature's training
// range, times its weight. Rules are keyed by feature name (or "f<index>" for
// a model without names). Values stay inside the training range; a missing
// value is never changed. By default an answer must be determined (the model
// has evidence for the changed row); any_status relaxes that.
type CounterfactualRequest struct {
	Row         Row               `json:"row"`
	Target      *int              `json:"target,omitempty"`
	TargetLabel string            `json:"target_label,omitempty"`
	MaxFeatures int               `json:"max_features,omitempty"` // 1 or 2, default 2
	N           int               `json:"n,omitempty"`            // answers, default 5, at most 50
	Rules       map[string]RuleIn `json:"rules,omitempty"`
	AnyStatus   bool              `json:"any_status,omitempty"`
	MaxEval     int               `json:"max_eval,omitempty"` // work budget in changed rows scored, default and most 100,000,000
	Decision
}

// RuleIn constrains one feature: fixed (never change it), dir "up" or "down"
// (only that way), min / max (allowed values), weight (cost per unit of
// scaled distance, default 1; larger is harder to change).
type RuleIn struct {
	Fixed  bool     `json:"fixed,omitempty"`
	Dir    string   `json:"dir,omitempty"`
	Min    *float64 `json:"min,omitempty"`
	Max    *float64 `json:"max,omitempty"`
	Weight float64  `json:"weight,omitempty"`
}

// CounterfactualResponse is the row's class and the answers, cheapest first,
// each over a different set of features. complete is false when the search
// ran out of work budget and cheaper answers may exist.
type CounterfactualResponse struct {
	Class     int                 `json:"class"`
	Label     string              `json:"label,omitempty"`
	Found     []CounterfactualOut `json:"found"`
	Complete  bool                `json:"complete"`
	Evaluated int                 `json:"evaluated"`
	Hash      string              `json:"hash"` // the content hash of the model that computed this reply (D10)
}

// CounterfactualOut is one answer: the changes, the class and score they
// reach (score as in /sweep), the cost and the changed row's status.
type CounterfactualOut struct {
	Changes []ChangeOut `json:"changes"`
	Class   int         `json:"class"`
	Label   string      `json:"label,omitempty"`
	Score   float64     `json:"score"`
	Cost    float64     `json:"cost"`
	Status  string      `json:"status"`
}

// ChangeOut moves one feature from its value to `to`; any value in (lo, hi]
// inside the training range does the same, the other change held.
type ChangeOut struct {
	Feature int     `json:"feature"`
	Name    string  `json:"name"`
	From    float64 `json:"from"`
	To      float64 `json:"to"`
	Lo      Num     `json:"lo"`
	Hi      Num     `json:"hi"`
}

// maxCFEval caps a request's work budget at the library's default.
const maxCFEval = 100_000_000

// Counterfactual finds the cheapest changes for one row with the current model.
func (s *Server) Counterfactual(req CounterfactualRequest) (CounterfactualResponse, error) {
	m, hash := s.snapshot()
	if m == nil {
		return CounterfactualResponse{}, errNoModel
	}
	margin, err := req.Decision.margin()
	if err != nil {
		return CounterfactualResponse{}, err
	}
	if err := checkRows(m, [][]float64{req.Row}); err != nil {
		return CounterfactualResponse{}, err
	}
	if req.N < 0 || req.N > 50 {
		return CounterfactualResponse{}, badInput("n %d not in [0,50]", req.N)
	}
	if req.MaxEval < 0 || req.MaxEval > maxCFEval {
		return CounterfactualResponse{}, badInput("max_eval %d not in [0,%d]", req.MaxEval, maxCFEval)
	}
	o := grove.CounterfactualOptions{Margin: margin, MaxFeatures: req.MaxFeatures, N: req.N, AllowUndetermined: req.AnyStatus, Target: req.Target, MaxEval: req.MaxEval}
	switch {
	case req.TargetLabel != "" && req.Target != nil:
		return CounterfactualResponse{}, badInput("give target or target_label, not both")
	case req.TargetLabel != "":
		t := slices.Index(m.Classes, req.TargetLabel)
		if t < 0 {
			return CounterfactualResponse{}, badInput("no class labelled %q", req.TargetLabel)
		}
		o.Target = &t
	}
	o.Rules = map[int]grove.FeatureRule{}
	for name, r := range req.Rules {
		f := featureIndex(m, name)
		if f < 0 {
			return CounterfactualResponse{}, badInput("rule for unknown feature %q", name)
		}
		fr := grove.FeatureRule{Fixed: r.Fixed, Min: r.Min, Max: r.Max, Weight: r.Weight}
		switch r.Dir {
		case "":
		case "up":
			fr.Dir = 1
		case "down":
			fr.Dir = -1
		default:
			return CounterfactualResponse{}, badInput("rule for %q: dir %q, want up or down", name, r.Dir)
		}
		o.Rules[f] = fr
	}
	res, err := m.Counterfactuals(req.Row, o)
	if err != nil {
		if err == grove.ErrNoSchema {
			return CounterfactualResponse{}, err
		}
		return CounterfactualResponse{}, badInput("%v", err)
	}
	resp := CounterfactualResponse{Hash: hash, Class: res.Class, Label: label(m, res.Class), Found: []CounterfactualOut{}, Complete: res.Complete, Evaluated: res.Evaluated}
	for _, cf := range res.Found {
		out := CounterfactualOut{Class: cf.Class, Label: label(m, cf.Class), Score: cf.Score, Cost: cf.Cost, Status: cf.Status.String()}
		for _, ch := range cf.Changes {
			out.Changes = append(out.Changes, ChangeOut{Feature: ch.Feature, Name: ch.Name, From: ch.From, To: ch.To, Lo: Num(ch.Lo), Hi: Num(ch.Hi)})
		}
		resp.Found = append(resp.Found, out)
	}
	return resp, nil
}
