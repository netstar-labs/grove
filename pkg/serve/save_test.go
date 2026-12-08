package serve

import (
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// noPath fails the test if a reply body names the directory models live in.
func noPath(t *testing.T, what, body, dir string) {
	t.Helper()
	if strings.Contains(body, dir) {
		t.Errorf("%s: the reply names the models directory: %s", what, body)
	}
}

// When the new model is current but cannot be written, /train and /calibrate
// answer 500 and say "current": true; /save is a 500. No reply names the
// models directory, only the model's name.
func TestSaveFailureReplies(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root can write to a read-only directory")
	}
	root := t.TempDir()
	models := filepath.Join(root, "models")
	if err := os.Mkdir(models, 0o555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.Chmod(models, 0o755) })
	h := New(models).Handler()
	X, y := trainData(300)
	p := grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 3}

	// /save with no model is a 409, whatever the disk
	if w, _ := hreq(t, h, "POST", "/save?name=x", nil); w.Code != http.StatusConflict {
		t.Errorf("/save with no model: %d %s, want 409", w.Code, w.Body)
	}

	w, out := hreq(t, h, "POST", "/train", TrainRequest{Params: p, Features: X, Labels: y, Save: "x"})
	msg, _ := out["error"].(string)
	if w.Code != http.StatusInternalServerError || out["current"] != true ||
		!strings.Contains(msg, "the new model is current but was not saved") || !strings.Contains(msg, `model "x"`) || !strings.Contains(msg, "permission denied") {
		t.Errorf("/train, save fails: %d %s, want 500 with current true", w.Code, w.Body)
	}
	noPath(t, "/train", w.Body.String(), root)
	code, mi := getModel(t, h)
	if code != 200 || mi.Hash == "" {
		t.Errorf("the trained model is not current: GET /model %d", code)
	}
	if out["hash"] != mi.Hash {
		t.Errorf("/train, save fails: hash %v, want the current model's %q (D10)", out["hash"], mi.Hash)
	}

	cX, cy := trainData(200)
	w, out = hreq(t, h, "POST", "/calibrate", CalibrateRequest{Features: cX, Labels: cy, Save: "x"})
	msg, _ = out["error"].(string)
	if w.Code != http.StatusInternalServerError || out["current"] != true ||
		!strings.Contains(msg, "the calibrated model is current but was not saved") || !strings.Contains(msg, `model "x"`) {
		t.Errorf("/calibrate, save fails: %d %s, want 500 with current true", w.Code, w.Body)
	}
	noPath(t, "/calibrate", w.Body.String(), root)
	if _, after := getModel(t, h); after.Conformal == nil || after.Hash == mi.Hash {
		t.Error("the calibrated model is not current")
	}

	w, out = hreq(t, h, "POST", "/save?name=x", nil)
	msg, _ = out["error"].(string)
	if _, has := out["current"]; w.Code != http.StatusInternalServerError || has || !strings.Contains(msg, `model "x"`) || !strings.Contains(msg, "permission denied") {
		t.Errorf("/save, write fails: %d %s, want 500 without current", w.Code, w.Body)
	}
	noPath(t, "/save", w.Body.String(), root)

	// an invalid name is still the caller's mistake
	if w, _ := hreq(t, h, "POST", "/save?name=a%2Fb", nil); w.Code != http.StatusBadRequest {
		t.Errorf("/save invalid name: %d %s, want 400", w.Code, w.Body)
	}
	if w, _ := hreq(t, h, "POST", "/train", TrainRequest{Params: p, Features: X, Labels: y, Save: "a b"}); w.Code != http.StatusBadRequest {
		t.Errorf("/train invalid save name: %d %s, want 400", w.Code, w.Body)
	}
}

// A models directory that cannot be made fails the same way, without its path.
func TestSaveFailureNoDir(t *testing.T) {
	root := t.TempDir()
	file := filepath.Join(root, "afile")
	if err := os.WriteFile(file, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	h := New(filepath.Join(file, "models")).Handler() // a directory under a regular file
	X, y := trainData(100)
	w, out := hreq(t, h, "POST", "/train", TrainRequest{Params: grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 2}, Features: X, Labels: y, Save: "x"})
	if w.Code != http.StatusInternalServerError || out["current"] != true {
		t.Errorf("/train: %d %s, want 500 with current true", w.Code, w.Body)
	}
	noPath(t, "/train", w.Body.String(), root)
}

// /load: an invalid name is a 400 and a missing file a 404; a stored model
// that will not load (corrupt, a hash that does not match, unreadable) is the
// server's side, a 500. No reply names the directory.
func TestLoadFailureReplies(t *testing.T) {
	root := t.TempDir()
	models := filepath.Join(root, "models")
	if err := os.Mkdir(models, 0o755); err != nil {
		t.Fatal(err)
	}
	write := func(name, body string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(models, name+".json"), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("corrupt", `{"version":1,"objective":"bin`)
	write("badhash", `{"version":1,"objective":"binary","num_class":1,"num_feature":1,"base":[0],"learning_rate":0.1,"rounds":[],"hash":"00"}`)
	write("noaccess", `{}`)
	if os.Geteuid() != 0 {
		if err := os.Chmod(filepath.Join(models, "noaccess.json"), 0); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Mkdir(filepath.Join(models, "adir.json"), 0o755); err != nil {
		t.Fatal(err)
	}
	h := New(models).Handler()
	for _, c := range []struct {
		name string
		want int
		skip bool
	}{
		{"missing", http.StatusNotFound, false},
		{"a%2Fb", http.StatusBadRequest, false},
		{"corrupt", http.StatusInternalServerError, false},
		{"badhash", http.StatusInternalServerError, false},
		{"adir", http.StatusBadRequest, false}, // not a regular file: Load does not open it
		{"noaccess", http.StatusInternalServerError, os.Geteuid() == 0},
	} {
		if c.skip {
			continue
		}
		w, out := hreq(t, h, "POST", "/load?name="+c.name, nil)
		if w.Code != c.want {
			t.Errorf("/load %s: %d %s, want %d", c.name, w.Code, w.Body, c.want)
		}
		if _, has := out["current"]; has {
			t.Errorf("/load %s: has current: %s", c.name, w.Body)
		}
		noPath(t, "/load "+c.name, w.Body.String(), root)
		if c.want != http.StatusBadRequest && !strings.Contains(w.Body.String(), `model \"`+c.name+`\"`) {
			t.Errorf("/load %s: the reply does not name the model: %s", c.name, w.Body)
		}
	}
	if code, _ := getModel(t, h); code != http.StatusConflict {
		t.Errorf("a refused /load made a model current: GET /model %d", code)
	}
}

// On Windows a file named CON.json, or any name that starts with CON, PRN,
// AUX, NUL, COM1-9 or LPT1-9 before its first dot, is a device. Those names
// are refused in any case; a name that only starts with the same letters is
// not.
func TestModelNameRefusesWindowsDeviceNames(t *testing.T) {
	s := New(t.TempDir())
	for _, name := range []string{"CON", "con", "Prn", "AUX", "nul", "COM1", "com9", "LPT1", "lpt9", "Lpt5", "con.v2", "NUL.backup"} {
		if _, err := s.path(name); !errors.As(err, new(badName)) {
			t.Errorf("path(%q): error %v, want an invalid model name", name, err)
		}
	}
	for _, name := range []string{"console", "com10", "com0", "lpt0", "auxiliary", "nulls", "my.con", "a-con", "model"} {
		if _, err := s.path(name); err != nil {
			t.Errorf("path(%q): %v, want it accepted", name, err)
		}
	}
	h := s.Handler()
	if w, _ := hreq(t, h, "POST", "/load?name=CON", nil); w.Code != http.StatusBadRequest {
		t.Errorf("/load CON: %d %s, want 400", w.Code, w.Body)
	}
	X, y := trainData(300)
	p := grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 3}
	if w, _ := hreq(t, h, "POST", "/train", TrainRequest{Params: p, Features: X, Labels: y, Save: "aux"}); w.Code != http.StatusBadRequest {
		t.Errorf("/train save aux: %d %s, want 400", w.Code, w.Body)
	}
}

// On a case-insensitive filesystem (macOS by default, Windows) Model.json and
// model.json are one file, so saving "Model" overwrote "model". A save whose
// name differs only in case from a model file in the directory is refused and
// names the file. The test lists directory entries, so it holds on a
// case-sensitive filesystem too.
func TestSaveRefusesNameDifferingOnlyInCase(t *testing.T) {
	dir := t.TempDir()
	const old = "existing model file, not to be touched"
	if err := os.WriteFile(filepath.Join(dir, "model.json"), []byte(old), 0o644); err != nil {
		t.Fatal(err)
	}
	h := New(dir).Handler()
	X, y := trainData(300)
	p := grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 3}
	if w, _ := hreq(t, h, "POST", "/train", TrainRequest{Params: p, Features: X, Labels: y}); w.Code != 200 {
		t.Fatalf("/train: %d %s", w.Code, w.Body)
	}
	_, before := getModel(t, h)

	for _, name := range []string{"Model", "MODEL", "mOdEl"} {
		w, out := hreq(t, h, "POST", "/save?name="+name, nil)
		msg, _ := out["error"].(string)
		if w.Code != http.StatusBadRequest || !strings.Contains(msg, `"model"`) || !strings.Contains(msg, "case") {
			t.Errorf("/save %s: %d %s, want 400 naming the saved model \"model\"", name, w.Code, w.Body)
		}
		w, _ = hreq(t, h, "POST", "/train", TrainRequest{Params: p, Features: X, Labels: y, Save: name})
		if w.Code != http.StatusBadRequest {
			t.Errorf("/train save %s: %d %s, want 400", name, w.Code, w.Body)
		}
		w, _ = hreq(t, h, "POST", "/calibrate", CalibrateRequest{Features: X, Labels: y, Save: name})
		if w.Code != http.StatusBadRequest {
			t.Errorf("/calibrate save %s: %d %s, want 400", name, w.Code, w.Body)
		}
	}
	if b, err := os.ReadFile(filepath.Join(dir, "model.json")); err != nil || string(b) != old {
		t.Errorf("model.json after refused saves: %d bytes, %v; want it untouched", len(b), err)
	}
	if _, after := getModel(t, h); after.Hash != before.Hash {
		t.Error("a refused save changed the current model")
	}
	entries, err := os.ReadDir(dir)
	if err != nil || len(entries) != 1 {
		t.Errorf("directory after refused saves: %v, %v; want only model.json", entries, err)
	}

	// the exact name and a new name are fine
	for _, name := range []string{"model", "other"} {
		if w, _ := hreq(t, h, "POST", "/save?name="+name, nil); w.Code != 200 {
			t.Errorf("/save %s: %d %s, want 200", name, w.Code, w.Body)
		}
	}
}

// A model of more features than maxModelFeatures is not loaded: its info reply
// has one importance entry per feature, which a file of a few hundred bytes
// can make as large as it likes. The refusal is a 400 that names the cap, and
// leaves the current model in place.
func TestLoadRefusesTooManyFeatures(t *testing.T) {
	dir := t.TempDir()
	X, y := trainData(100)
	s := New(dir)
	tr, err := s.Train(TrainRequest{Params: grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 2}, Features: X, Labels: y, Save: "wide"})
	if err != nil {
		t.Fatal(err)
	}
	old := maxModelFeatures
	maxModelFeatures = 2 // the model has 3 features
	defer func() { maxModelFeatures = old }()

	other := New(dir)
	if _, err := other.Load("wide"); !errors.Is(err, errBadInput) || !strings.Contains(err.Error(), "at most 2") {
		t.Errorf("Load of a 3-feature model with the cap at 2: %v, want a bad-input error naming the cap", err)
	}
	if _, err := other.Info(); !errors.Is(err, errNoModel) {
		t.Errorf("the refused model became current: %v", err)
	}
	w, _ := hreq(t, s.Handler(), "POST", "/load?name=wide", nil)
	if w.Code != http.StatusBadRequest || !strings.Contains(w.Body.String(), "at most 2") {
		t.Errorf("/load: %d %s, want 400 naming the cap", w.Code, w.Body)
	}
	if mi, err := s.Info(); err != nil || mi.Hash != tr.Hash {
		t.Errorf("the current model changed after a refused load: %v %v", mi.Hash, err)
	}
	maxModelFeatures = old
	if _, err := other.Load("wide"); err != nil {
		t.Errorf("Load at the cap: %v", err)
	}
}
