package grove

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"math"
	"strings"
	"testing"
)

// goldenModel sets every field of the model file with values exact in binary,
// so its bytes depend on neither a fit nor the platform's floating point.
func goldenModel() *Model {
	return &Model{
		Version: 2, Objective: Binary, NumClass: 1, NumFeature: 2, Base: []float64{0.25}, LearningRate: 0.5,
		Rounds: [][]tree{{{Nodes: []node{
			{Feature: 0, Threshold: 0.5, Left: 1, Right: 2, Gain: 2, DefaultLeft: true, Cover: 8, MissLearned: true},
			{Leaf: true, Value: 0.125, Cover: 4},
			{Leaf: true, Value: 0.375, Cover: 4},
		}}}},
		FeatureNames: []string{"a", "b"}, Classes: []string{"no", "yes"}, Monotone: []int{1, 0},
		Ranges: []Range{{Lo: math.Inf(-1), Hi: 1234567, Seen: 8, Missing: 2}, {Lo: 1e-7, Hi: 4, Seen: 10}},
		Provenance: &Provenance{Rows: 10, TrainRows: 8, DataHash: "d1", Sketch: []string{"1", "ff"},
			Params:    Params{Objective: Binary, NumClass: 0, Rounds: 1, LearningRate: 0.5, MaxDepth: 1, MaxBins: 255, Lambda: 1, Gamma: 0.25, MinChildWeight: 1, Subsample: 1, ValFraction: 0.25, EarlyStop: 3, Seed: 7},
			ValGroups: 2, Weighted: true, ZeroWeightRows: 1},
		Conformal: &Conformal{Alpha: 0.25, Mode: ConformalMarginal, Thresholds: []ConformalThreshold{{N: 3, Q: 0.5, All: true}}, Rows: 3, DataHash: "c1"},
	}
}

// goldenMin is the smallest model Save writes: every optional field absent.
func goldenMin() *Model {
	return &Model{Version: 1, Objective: Regression, NumClass: 1, NumFeature: 1, Base: []float64{0.5}, LearningRate: 0.5,
		Rounds: [][]tree{{{Nodes: []node{{Leaf: true, Value: 0.25}}}}}}
}

func savedString(t *testing.T, m *Model) string {
	t.Helper()
	var b bytes.Buffer
	if err := m.Save(&b); err != nil {
		t.Fatal(err)
	}
	return b.String()
}

// The bytes below were produced by running Save and pasted; none is written by
// hand. goldenFull and goldenMinFile are Save on goldenModel and goldenMin.
//
// They are the on-disk format. A failure here means a change to what every
// saved model file says to a reader built before it, or to what its content
// hash covers. Do NOT re-record a golden to make the test pass: add a field
// only with a model version that older readers refuse, and keep reading every
// old file (see TestOlderReleaseFiles).
const goldenFull = `{
 "version": 2,
 "objective": "binary",
 "num_class": 1,
 "num_feature": 2,
 "base": [
  0.25
 ],
 "learning_rate": 0.5,
 "rounds": [
  [
   {
    "nodes": [
     {
      "t": 0.5,
      "l": 1,
      "r": 2,
      "g": 2,
      "dl": true,
      "c": 8,
      "ml": true
     },
     {
      "leaf": true,
      "v": 0.125,
      "c": 4
     },
     {
      "leaf": true,
      "v": 0.375,
      "c": 4
     }
    ]
   }
  ]
 ],
 "feature_names": [
  "a",
  "b"
 ],
 "classes": [
  "no",
  "yes"
 ],
 "monotone": [
  1,
  0
 ],
 "ranges": [
  {
   "lo": "-Inf",
   "hi": 1.234567e+06,
   "seen": 8,
   "missing": 2
  },
  {
   "lo": 1e-07,
   "hi": 4,
   "seen": 10,
   "missing": 0
  }
 ],
 "provenance": {
  "rows": 10,
  "train_rows": 8,
  "data_hash": "d1",
  "sketch": [
   "1",
   "ff"
  ],
  "params": {
   "Objective": "binary",
   "NumClass": 0,
   "Rounds": 1,
   "LearningRate": 0.5,
   "MaxDepth": 1,
   "MaxBins": 255,
   "Lambda": 1,
   "Gamma": 0.25,
   "MinChildWeight": 1,
   "Subsample": 1,
   "ValFraction": 0.25,
   "EarlyStop": 3,
   "Seed": 7
  },
  "val_groups": 2,
  "weighted": true,
  "zero_weight_rows": 1
 },
 "conformal": {
  "alpha": 0.25,
  "mode": "marginal",
  "thresholds": [
   {
    "n": 3,
    "q": 0.5,
    "all": true
   }
  ],
  "rows": 3,
  "data_hash": "c1"
 },
 "hash": "dd57a1f8bfc94ccfa3c5384696bff253305638b5cd4f44491bec69b84a83e28d"
}
`

const goldenFullSum = "dd57a1f8bfc94ccfa3c5384696bff253305638b5cd4f44491bec69b84a83e28d"

const goldenMinFile = `{
 "version": 1,
 "objective": "regression",
 "num_class": 1,
 "num_feature": 1,
 "base": [
  0.5
 ],
 "learning_rate": 0.5,
 "rounds": [
  [
   {
    "nodes": [
     {
      "leaf": true,
      "v": 0.25
     }
    ]
   }
  ]
 ],
 "hash": "e616c0b2c3c000247aa684f4fddae2c7e702d12f53e8c074ebb13aeee33647d0"
}
`

const goldenMinSum = "e616c0b2c3c000247aa684f4fddae2c7e702d12f53e8c074ebb13aeee33647d0"

// goldenMinCompact is the exact input of Sum for goldenMin: compact JSON, no
// hash field.
const goldenMinCompact = `{"version":1,"objective":"regression","num_class":1,"num_feature":1,"base":[0.5],"learning_rate":0.5,"rounds":[[{"nodes":[{"leaf":true,"v":0.25}]}]]}`

const goldenWhy = "the model file format changed: every saved model's bytes and content hash change with it, and a reader built before this change reads the new file as the old shape. Do not re-record this golden to make the test pass; add a model version that older readers refuse"

func TestModelFileGolden(t *testing.T) {
	if got := savedString(t, goldenModel()); got != goldenFull {
		t.Errorf("full model file differs from the golden (%s):\n got: %s\nwant: %s", goldenWhy, got, goldenFull)
	}
	if got := savedString(t, goldenMin()); got != goldenMinFile {
		t.Errorf("minimal model file differs from the golden (%s):\n got: %s\nwant: %s", goldenWhy, got, goldenMinFile)
	}
	for _, c := range []struct {
		name string
		m    *Model
		want string
	}{{"full", goldenModel(), goldenFullSum}, {"minimal", goldenMin(), goldenMinSum}} {
		if got, err := c.m.Sum(); err != nil || got != c.want {
			t.Errorf("%s model: Sum = %s (err %v), golden %s (%s)", c.name, got, err, c.want, goldenWhy)
		}
	}
}

// Sum hashes the compact encoding. The golden text of the minimal model, with
// its hash line gone, must be goldenMinCompact once the white space is dropped,
// and the SHA-256 of that is what Save stamps.
func TestSumInputGolden(t *testing.T) {
	sum := sha256.Sum256([]byte(goldenMinCompact))
	if got := hex.EncodeToString(sum[:]); got != goldenMinSum {
		t.Errorf("sha256 of the golden compact input = %s, want %s (%s)", got, goldenMinSum, goldenWhy)
	}
	for _, c := range []struct{ name, file, sum string }{{"minimal", goldenMinFile, goldenMinSum}, {"full", goldenFull, goldenFullSum}} {
		var compact bytes.Buffer
		if err := json.Compact(&compact, []byte(strings.Replace(c.file, `"hash": "`+c.sum+`"`, `"hash": ""`, 1))); err != nil {
			t.Fatal(err)
		}
		in := strings.Replace(compact.String(), `,"hash":""`, "", 1)
		if c.name == "minimal" && in != goldenMinCompact {
			t.Errorf("minimal model: the golden file without its hash is %s, not the golden compact input %s (%s)", in, goldenMinCompact, goldenWhy)
		}
		h := sha256.Sum256([]byte(in))
		if got := hex.EncodeToString(h[:]); got != c.sum {
			t.Errorf("%s model: sha256 of the compact golden text = %s, want its hash %s: Sum no longer hashes the compact form without the hash field (%s)", c.name, got, c.sum, goldenWhy)
		}
	}
}

// Load then Save must give the file back byte for byte, or opening and saving a
// model changes its hash.
func TestModelFileLoadSaveIdentity(t *testing.T) {
	for name, file := range map[string]string{"full": goldenFull, "minimal": goldenMinFile} {
		m, err := Load(strings.NewReader(file))
		if err != nil {
			t.Fatalf("%s golden does not load: %v (%s)", name, err, goldenWhy)
		}
		if got := savedString(t, m); got != file {
			t.Errorf("%s golden: load then save is not byte-identical (%s)\n got: %s\nwant: %s", name, goldenWhy, got, file)
		}
	}
}
