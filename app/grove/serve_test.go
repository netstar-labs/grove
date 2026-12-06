package main

import (
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// sockDir is a short directory: a unix socket path is limited to about 104
// bytes on macOS, which t.TempDir() can exceed.
func sockDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	if len(dir) > 60 {
		var err error
		if dir, err = os.MkdirTemp("", "g"); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { os.RemoveAll(dir) })
	}
	return dir
}

func TestListenUnix(t *testing.T) {
	dir := sockDir(t)

	// a regular file at the path is refused and left as it was
	file := filepath.Join(dir, "data.csv")
	if err := os.WriteFile(file, []byte("keep me"), 0o644); err != nil {
		t.Fatal(err)
	}
	if ln, err := listenUnix(file); err == nil || !strings.Contains(err.Error(), "exists and is not a socket") {
		if ln != nil {
			ln.Close()
		}
		t.Errorf("a regular file: err %v, want it refused as not a socket", err)
	}
	if b, err := os.ReadFile(file); err != nil || string(b) != "keep me" {
		t.Errorf("the regular file was changed: %q, %v", b, err)
	}

	// a live listener is refused and keeps serving
	sock := filepath.Join(dir, "s.sock")
	live, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	defer live.Close()
	if ln, err := listenUnix(sock); err == nil || !strings.Contains(err.Error(), "another server is listening on") {
		if ln != nil {
			ln.Close()
		}
		t.Errorf("a live socket: err %v, want it refused", err)
	}
	if c, err := net.Dial("unix", sock); err != nil {
		t.Errorf("the live listener was taken over: %v", err)
	} else {
		c.Close()
	}

	// a socket nobody listens on is replaced
	stale := filepath.Join(dir, "stale.sock")
	old, err := net.Listen("unix", stale)
	if err != nil {
		t.Fatal(err)
	}
	old.(*net.UnixListener).SetUnlinkOnClose(false) // leave the file behind, as a crash does
	old.Close()
	ln, err := listenUnix(stale)
	if err != nil {
		t.Fatalf("a stale socket: %v", err)
	}
	defer ln.Close()
	if c, err := net.Dial("unix", stale); err != nil {
		t.Errorf("nothing listens at the replaced socket: %v", err)
	} else {
		c.Close()
	}

	// no file at the path is the ordinary case
	fresh := filepath.Join(dir, "fresh.sock")
	ln2, err := listenUnix(fresh)
	if err != nil {
		t.Fatalf("a new path: %v", err)
	}
	ln2.Close()
}
