// Command gen writes the example datasets in example/data: synthetic data whose
// labels follow known rules, so what grove reports can be checked against the
// truth. The output is deterministic; rerun it after changing a rule and commit
// the files it writes.
//
//	GOWORK=off go run ./example/data/gen            # from the repository root
//	GOWORK=off go run ./example/data/gen -dir /tmp/d
package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
)

func main() {
	dir := flag.String("dir", filepath.Join("example", "data"), "directory to write the datasets into")
	flag.Parse()
	if err := generate(*dir); err != nil {
		fmt.Fprintln(os.Stderr, "gen:", err)
		os.Exit(1)
	}
}

// generate writes every file; the test compares its output with the committed
// files byte for byte.
func generate(dir string) error {
	files := map[string]string{}
	phishing(files)
	sensors(files)
	latency(files)
	trading(files)
	fraud(files)
	loan(files)
	for name, body := range files {
		path := filepath.Join(dir, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			return err
		}
	}
	return nil
}
