package serve

import (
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
		{"adir", http.StatusInternalServerError, false},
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
