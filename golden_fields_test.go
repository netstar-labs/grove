package grove

import (
	"fmt"
	"reflect"
	"strings"
	"testing"
)

// fieldList is every field the model file is encoded from, with its JSON name
// and kind, one per line. Params has no tags: its names are the Go names.
// Range is encoded by rangeJSON (see provenance.go), so that is what is listed.
func fieldList() string {
	var b strings.Builder
	for _, v := range []any{Model{}, rangeJSON{}, Provenance{}, Params{}, tree{}, node{}, Conformal{}, ConformalThreshold{}} {
		t := reflect.TypeOf(v)
		for i := 0; i < t.NumField(); i++ {
			f := t.Field(i)
			tag, ok := f.Tag.Lookup("json")
			if !ok {
				tag = "(no tag)"
			}
			fmt.Fprintf(&b, "%s.%s %s %s\n", t.Name(), f.Name, f.Type.Kind(), tag)
		}
	}
	return b.String()
}

// goldenFields was produced by fieldList and pasted. It fails on any added,
// removed, renamed or retagged field of the file format, including an
// omitempty field that no golden model sets (so goldenModel cannot show it).
const goldenFields = `Model.Version int version
Model.Objective string objective
Model.NumClass int num_class
Model.NumFeature int num_feature
Model.Base slice base
Model.LearningRate float64 learning_rate
Model.Rounds slice rounds
Model.FeatureNames slice feature_names,omitempty
Model.Classes slice classes,omitempty
Model.Monotone slice monotone,omitempty
Model.Ranges slice ranges,omitempty
Model.Provenance ptr provenance,omitempty
Model.Conformal ptr conformal,omitempty
Model.Hash string hash,omitempty
rangeJSON.Lo slice lo
rangeJSON.Hi slice hi
rangeJSON.Seen int seen
rangeJSON.Missing int missing
Provenance.Rows int rows
Provenance.TrainRows int train_rows
Provenance.DataHash string data_hash
Provenance.Sketch slice sketch,omitempty
Provenance.Params struct params
Provenance.ValGroups int val_groups,omitempty
Provenance.Weighted bool weighted,omitempty
Provenance.ZeroWeightRows int zero_weight_rows,omitempty
Params.Objective string (no tag)
Params.NumClass int (no tag)
Params.Rounds int (no tag)
Params.LearningRate float64 (no tag)
Params.MaxDepth int (no tag)
Params.MaxBins int (no tag)
Params.Lambda float64 (no tag)
Params.Gamma float64 (no tag)
Params.MinChildWeight float64 (no tag)
Params.Subsample float64 (no tag)
Params.ValFraction float64 (no tag)
Params.EarlyStop int (no tag)
Params.Seed int64 (no tag)
tree.Nodes slice nodes
node.Leaf bool leaf,omitempty
node.Feature int f,omitempty
node.Threshold float64 t,omitempty
node.Left int l,omitempty
node.Right int r,omitempty
node.Value float64 v,omitempty
node.Gain float64 g,omitempty
node.DefaultLeft bool dl,omitempty
node.Cover float64 c,omitempty
node.MissLearned bool ml,omitempty
Conformal.Alpha float64 alpha
Conformal.Mode string mode
Conformal.Thresholds slice thresholds
Conformal.Rows int rows
Conformal.DataHash string data_hash
ConformalThreshold.N int n
ConformalThreshold.Q float64 q
ConformalThreshold.All bool all,omitempty
`

func TestModelFieldsPinned(t *testing.T) {
	if got := fieldList(); got != goldenFields {
		t.Errorf("the model file's fields changed. Every saved file's bytes and hash depend on them, and a reader built before this change would drop a new field and read the rest as the old shape (a file without a hash loads that way). A new field needs a new model version that older readers refuse; a rename or a tag change needs a reader of both. Do not re-record this golden to make the test pass.\ngot:\n%s\nwant:\n%s", got, goldenFields)
	}
}
