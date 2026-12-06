package mcp

import (
	"bytes"
	"testing"
)

// FuzzServe feeds arbitrary bytes into the JSON-RPC stdio loop end to end —
// framing, method dispatch, and every tool arm (including grove_train, the
// entry point for two of this pass's three confirmed bugs). The invariants: it
// must never panic (withRecover notwithstanding — a fuzz target should never
// rely on the recovery net to call itself passing), must never hang, and must
// return nil: a bad frame (malformed, a batch, not a request) gets an error
// reply and the session goes on, so with an input that always reads and an
// output that always writes, Serve has no error to return.
func FuzzServe(f *testing.F) {
	f.Add([]byte(`{"jsonrpc":"2.0","id":1,"method":"initialize"}`))
	f.Add([]byte(`{"jsonrpc":"2.0","id":1,"method":"tools/list"}`))
	f.Add([]byte(`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"grove_train","arguments":{"params":{"Objective":"binary","Rounds":2},"features":[[1],[2]],"labels":[0,1]}}}`))
	f.Add([]byte(`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"grove_load","arguments":{"name":"m1"}}}`))
	f.Add([]byte(`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"grove_predict","arguments":{"features":[[1]]}}}`))
	// MinChildWeight is low so these few rows grow real splits: the why tools
	// then have regimes, contributions and flips to work through.
	train := `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"grove_train","arguments":{"params":{"Objective":"binary","Rounds":3,"MinChildWeight":0.01},"features":[[1,null],[2,5],[3,1],[4,null],[5,7],[6,2],[7,9],[8,3]],"labels":[0,0,0,1,1,1,1,1]}}}` + "\n"
	f.Add([]byte(train + `{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"grove_why","arguments":{"features":[[1,null],[9e300,-1]],"cut":0.3}}}`))
	f.Add([]byte(train + `{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"grove_sweep","arguments":{"row":[null,2],"feature":1,"margin":-2}}}`))
	f.Add([]byte(train + `{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"grove_tune","arguments":{"features":[[1,null],[2,5]],"labels":[0,1],"metric":"precision","min_precision":0.5,"bins":3}}}`))
	f.Add([]byte(train + `{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"grove_predict","arguments":{"features":[[1]],"assess":true}}}`))
	calib := `{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"grove_calibrate","arguments":{"features":[[1,null],[2,5],[3,1],[6,2],[7,9]],"labels":[0,0,1,1,1],"alpha":0.4}}}` + "\n"
	f.Add([]byte(train + calib + `{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"grove_predict","arguments":{"features":[[1,null],[9,9]],"set":true}}}`))
	f.Add([]byte(train + calib + `{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"grove_coverage","arguments":{"features":[[1,null],[9,9]],"labels":[0,1]}}}`))
	f.Add([]byte(train + `{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"grove_counterfactual","arguments":{"row":[1,null],"rules":{"f0":{"dir":"up","max":7}},"n":3}}}`))
	f.Add([]byte(`{"jsonrpc":"2.0","method":"notifications/initialized"}`))
	f.Add([]byte(`not json at all`))
	f.Add([]byte(`[{"jsonrpc":"2.0","id":1,"method":"ping"}]` + "\n" + `{"jsonrpc":"2.0","id":2,"method":5}` + "\n" + `42` + "\n\n" + `{"jsonrpc":"2.0","id":3,"method":"ping"}`))
	f.Add([]byte(`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":`)) // truncated
	f.Fuzz(func(t *testing.T, data []byte) {
		var out bytes.Buffer
		if err := New(t.TempDir()).Serve(bytes.NewReader(data), &out); err != nil {
			t.Fatalf("Serve returned %v for a bad frame, want it to reply and go on", err)
		}
		// withRecover turns a panic into an internal error; that is a failure here
		if bytes.Contains(out.Bytes(), []byte(`"code":-32603`)) {
			t.Fatalf("a tool panicked: %s", out.Bytes())
		}
	})
}
