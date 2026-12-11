// Package mcp is a minimal Model Context Protocol stdio server exposing grove to
// AI agents: they can train a model from raw features, save/load it, score rows,
// and ask why a row scored as it did, through the tools grove_train /
// grove_predict / grove_save / grove_load / grove_model_info / grove_why /
// grove_sweep / grove_tune / grove_calibrate / grove_coverage /
// grove_counterfactual. It speaks newline-delimited JSON-RPC 2.0 over stdin/stdout
// and is backed by the same serve.Server core as the HTTP/unix transport.
package mcp

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"

	"github.com/netstar-labs/grove/pkg/serve"
)

// maxLine caps one input line, like the HTTP body cap in pkg/serve. A variable so
// a test can lower it.
var maxLine = 32 << 20

// Server wraps the shared serve core.
type Server struct {
	core *serve.Server

	// Log, when not nil, gets a line for every change of the current model
	// and every save, as serve.Server.Log does. Set it before Serve.
	Log *log.Logger
}

// New returns an MCP server saving/loading models under dir.
func New(dir string) *Server { return &Server{core: serve.New(dir)} }

type rpcReq struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type rpcResp struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Result  any             `json:"result,omitempty"`
	Error   *rpcErr         `json:"error,omitempty"`
}

type rpcErr struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

// Serve runs the JSON-RPC loop until in is exhausted, and returns nil then.
// Framing is one message per line, as MCP's stdio transport sends them (no
// embedded newlines). A frame that is not a usable request gets an error reply
// and the loop goes on, so one bad line never ends the session or drops the
// model held in memory: invalid JSON is -32700, a batch array or anything that
// is not a request object is -32600. A line over maxLine is answered as a parse
// error and its rest is discarded. Blank lines are skipped. Serve returns an
// error only when it cannot read in or write out.
func (s *Server) Serve(in io.Reader, out io.Writer) error {
	s.core.Log = s.Log
	rd := bufio.NewReaderSize(in, 64<<10)
	enc := json.NewEncoder(out)
	for {
		line, tooLong, err := readLine(rd, maxLine)
		if err != nil {
			if err == io.EOF {
				return nil
			}
			return err
		}
		var resp rpcResp
		var reply bool
		if tooLong {
			resp, reply = fail(json.RawMessage("null"), -32700, "parse error: line too long"), true
		} else {
			resp, reply = s.serveLine(line)
		}
		if !reply {
			continue
		}
		if err := enc.Encode(resp); err != nil {
			return err
		}
	}
}

// serveLine handles one input line and reports whether it gets a reply.
func (s *Server) serveLine(line []byte) (rpcResp, bool) {
	line = bytes.TrimSpace(line)
	null := json.RawMessage("null")
	if len(line) == 0 {
		return rpcResp{}, false
	}
	if !json.Valid(line) {
		return fail(null, -32700, "parse error"), true
	}
	switch line[0] {
	case '[':
		// JSON-RPC 2.0 allows batches; this server answers one message at a
		// time. I did not check the MCP spec text on whether MCP permits batches
		// (it has varied between revisions), so this is the server's own limit.
		return fail(null, -32600, "batch requests are not supported"), true
	case '{':
	default: // a string, number, boolean or null
		return fail(null, -32600, "invalid request"), true
	}
	// Every field is raw, so a wrongly typed member cannot fail this decode.
	var f struct {
		ID     json.RawMessage `json:"id"`
		Method json.RawMessage `json:"method"`
		Params json.RawMessage `json:"params"`
	}
	if err := json.Unmarshal(line, &f); err != nil {
		return fail(null, -32600, "invalid request"), true
	}
	req := rpcReq{ID: f.ID, Params: f.Params}
	if len(f.Method) > 0 {
		if err := json.Unmarshal(f.Method, &req.Method); err != nil || f.Method[0] != '"' {
			// a method that is not a string (null included); the id is echoed
			// only if it is one JSON-RPC allows, else the reply carries null
			id := null
			if len(f.ID) > 0 && (f.ID[0] == '"' || f.ID[0] == '-' || f.ID[0] >= '0' && f.ID[0] <= '9') {
				id = f.ID
			}
			return fail(id, -32600, "invalid request"), true
		}
	}
	resp, notification := withRecover(req.ID, func() (rpcResp, bool) { return s.handle(&req) })
	if notification || len(req.ID) == 0 {
		// A message with no id member is a notification, whatever its method,
		// and gets no response (not even an error for a method not found).
		// "id": null is a request: the raw message is then the four bytes null.
		return rpcResp{}, false
	}
	return resp, true
}

// readLine returns the next line of r without its newline. A line longer than
// limit bytes is read to its end and dropped: tooLong is then true and line
// nil, so memory stays bounded. A last line with no newline is returned as a
// line; io.EOF comes only when nothing is left.
func readLine(r *bufio.Reader, limit int) (line []byte, tooLong bool, err error) {
	for {
		frag, err := r.ReadSlice('\n')
		if err == nil || err == io.EOF {
			// the newline is not part of the line
			frag = bytes.TrimSuffix(frag, []byte("\n"))
		}
		if !tooLong {
			if len(line)+len(frag) > limit {
				line, tooLong = nil, true
			} else {
				line = append(line, frag...)
			}
		}
		switch err {
		case nil:
			return line, tooLong, nil
		case bufio.ErrBufferFull:
			continue
		case io.EOF:
			if len(line) == 0 && !tooLong {
				return nil, false, io.EOF
			}
			return line, tooLong, nil
		default:
			return nil, false, err
		}
	}
}

// withRecover turns a panic during fn into a JSON-RPC internal-error response
// instead of letting it unwind out of Serve's loop and kill the whole
// process. net/http gives the HTTP transport this containment for free
// (net/http.(*conn).serve recovers per-connection, so one bad request never
// takes down the others); this stdio server has no equivalent unless it does
// it itself — without it, the exact same triggering bug is strictly worse
// here than over HTTP: the whole session dies instead of one call failing.
func withRecover(id json.RawMessage, fn func() (rpcResp, bool)) (resp rpcResp, notification bool) {
	defer func() {
		if r := recover(); r != nil {
			resp, notification = fail(id, -32603, fmt.Sprintf("internal error: %v", r)), false
		}
	}()
	return fn()
}

func (s *Server) handle(req *rpcReq) (rpcResp, bool) {
	switch req.Method {
	case "initialize":
		return result(req.ID, map[string]any{
			"protocolVersion": "2024-11-05",
			"capabilities":    map[string]any{"tools": map[string]any{}},
			"serverInfo":      map[string]any{"name": "grove", "version": "0.8.0"},
		}), false
	case "notifications/initialized":
		return rpcResp{}, true
	case "ping":
		return result(req.ID, map[string]any{}), false
	case "tools/list":
		return result(req.ID, map[string]any{"tools": tools}), false
	case "tools/call":
		return s.callTool(req), false
	default:
		return fail(req.ID, -32601, "method not found: "+req.Method), false
	}
}

func (s *Server) callTool(req *rpcReq) rpcResp {
	var call struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := json.Unmarshal(req.Params, &call); err != nil {
		return fail(req.ID, -32602, "bad params: "+err.Error())
	}

	var payload any
	var err error
	switch call.Name {
	case "grove_train":
		payload, err = bind(call.Arguments, s.core.Train)
	case "grove_predict":
		payload, err = bind(call.Arguments, s.core.Predict)
	case "grove_load":
		// s.core.Load takes a bare string, but the tool's own schema (below)
		// advertises an object {"name": "..."} — bind unmarshals Arguments
		// straight into Req, so binding the method directly would try to
		// unmarshal that object into a string and fail on every call. Route
		// through the same object-shaped Req grove_save uses.
		payload, err = bind(call.Arguments, func(a struct {
			Name string `json:"name"`
		}) (serve.ModelInfo, error) {
			return s.core.Load(a.Name)
		})
	case "grove_save":
		payload, err = bind(call.Arguments, func(a struct {
			Name string `json:"name"`
		}) (map[string]string, error) {
			if err := s.core.Save(a.Name); err != nil {
				return nil, err
			}
			return map[string]string{"saved": a.Name}, nil
		})
	case "grove_model_info":
		payload, err = s.core.Info()
	case "grove_why":
		payload, err = bind(call.Arguments, s.core.Why)
	case "grove_sweep":
		payload, err = bind(call.Arguments, s.core.Sweep)
	case "grove_tune":
		payload, err = bind(call.Arguments, s.core.Tune)
	case "grove_calibrate":
		payload, err = bind(call.Arguments, s.core.Calibrate)
	case "grove_coverage":
		payload, err = bind(call.Arguments, s.core.Coverage)
	case "grove_counterfactual":
		payload, err = bind(call.Arguments, s.core.Counterfactual)
	default:
		return fail(req.ID, -32602, "unknown tool: "+call.Name)
	}

	if err != nil {
		text := fmt.Sprintf("error: %v", err)
		var ns interface{ CurrentHash() string } // a model made current but not saved
		if errors.As(err, &ns) {
			text += fmt.Sprintf(" (the current model's hash is %s)", ns.CurrentHash())
		}
		return result(req.ID, toolText(text, true))
	}
	return toolResult(req.ID, payload)
}

// toolResult wraps a payload as a tool result, or as a tool error if it
// cannot be encoded: an agent must never get an empty success.
func toolResult(id json.RawMessage, payload any) rpcResp {
	body, err := json.Marshal(payload)
	if err != nil {
		return result(id, toolText(fmt.Sprintf("error: encoding the result: %v", err), true))
	}
	return result(id, toolText(string(body), false))
}

// bind decodes a tool's arguments into Req and calls the core method — the
// shared shape of the request-taking tool arms. The decode is strict: a field
// Req does not have is an error that names it (so a misspelt argument, or a
// snake_case key inside params, is not dropped silently), and so is anything
// after the arguments.
func bind[Req, Resp any](raw json.RawMessage, fn func(Req) (Resp, error)) (any, error) {
	var req Req
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&req); err != nil {
		if err == io.EOF {
			err = io.ErrUnexpectedEOF // no arguments at all
		}
		return nil, err
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil, errors.New("unexpected data after the arguments")
	}
	return fn(req)
}

// toolText wraps a string as an MCP tool result content block.
func toolText(text string, isError bool) map[string]any {
	return map[string]any{
		"content": []map[string]any{{"type": "text", "text": text}},
		"isError": isError,
	}
}

func result(id json.RawMessage, r any) rpcResp {
	return rpcResp{JSONRPC: "2.0", ID: id, Result: r}
}

func fail(id json.RawMessage, code int, msg string) rpcResp {
	return rpcResp{JSONRPC: "2.0", ID: id, Error: &rpcErr{Code: code, Message: msg}}
}

// tools is the advertised tool set. Schemas are intentionally light: features is
// an array of numeric rows, with null for a missing value; params mirrors
// grove.Params. Results write a missing value as null and an open end of a
// range as "+Inf" or "-Inf".
var tools = []map[string]any{
	{
		"name":        "grove_train",
		"description": "Train a grove model from raw feature rows (null for a missing value) and labels (never null); makes it current and optionally saves it. With params.EarlyStop, groups (one integer id per row, such as a customer) makes the early-stopping hold-out take whole groups. weights (one number per row, finite and not negative) says how much each row counts in the loss; 0 leaves a row out. monotone (one integer per feature: 1, -1 or 0; Binary and Regression) makes the prediction only rise (1) or only fall (-1) with a feature, all else held. Limits per call: 300000 trees (Rounds x classes), 2000000 rows x classes, 2000000 tree nodes in all, and 4000000000 rows x features x trees x MaxDepth; over a limit the call fails and names it.",
		"inputSchema": obj(map[string]any{
			"params":        paramsSchema(),
			"features":      rows(),
			"labels":        arr(num()),
			"groups":        arr(integer()),
			"weights":       arr(num()),
			"monotone":      arr(integer()),
			"feature_names": arr(str()),
			"classes":       arr(str()),
			"save":          str(),
		}, "features", "labels"),
	},
	{
		"name": "grove_predict",
		"description": "Score feature rows with the current model; returns class labels/probabilities or regression values. With assess, also each row's status: determined, unresolved (a feature the model reads is missing where training never saw it missing) or outsideScope (a value past the training range); a model saved before grove recorded ranges cannot be assessed, and the call fails (retry without assess). " +
			"With set, also each row's conformal prediction set (class indices, [] when none is plausible; regression: an interval [lo, hi]); the model must be calibrated with grove_calibrate. Limits per call: 600000 rows x classes, and 800000000 rows x trees x depth (the deepest tree).",
		"inputSchema": obj(map[string]any{"features": rows(), "assess": boolean(), "set": boolean()}, "features"),
	},
	{
		"name":        "grove_save",
		"description": "Persist the current model under a name; replaces an existing file of that name.",
		"inputSchema": obj(map[string]any{"name": str()}, "name"),
	},
	{
		"name":        "grove_load",
		"description": "Load a saved model by name and make it current.",
		"inputSchema": obj(map[string]any{"name": str()}, "name"),
	},
	{
		"name":        "grove_model_info",
		"description": "Report the current model's objective, classes, tree count, feature importance, content hash, what it was trained on (each feature's range and missing count; rows, data fingerprint, parameters), its monotone constraints if any, and its conformal calibration if any.",
		"inputSchema": obj(map[string]any{}),
	},
	{
		"name": "grove_why",
		"description": "Explain the current model's verdict on each row, for a dispute or review: the prediction; status (determined, unresolved, outsideScope) with the reasons; which features moved the score (contributions that add up to the raw score, up to float rounding: method shap, the default, gives Shapley values, a fair division; method saabas is a faster path attribution that favours features split near the roots); and the nearest single-feature changes that change the class; with a calibrated model, the conformal set (or regression interval). " +
			"Binary decides class 1 when log-odds >= margin; give margin (exact, from grove_tune) or cut (a probability in (0,1)), default 0.5. At most 10000/num_feature rows per call, and at most 10000000 rows x nodes x depth (the model's total tree nodes and its deepest tree); a model too old for a part says so in notes.",
		"inputSchema": obj(map[string]any{"features": rows(), "method": str(), "margin": num(), "cut": num()}, "features"),
	},
	{
		"name":        "grove_sweep",
		"description": "Show exactly how the current model's output changes along one feature for one row, the other features fixed: every interval (lo, hi] with constant output, its class and score, and the missing-value regime. Name the feature by feature_name or by integer index feature, exactly one. margin/cut as for grove_why.",
		"inputSchema": obj(map[string]any{"row": arr(nullableNum()), "feature": integer(), "feature_name": str(), "margin": num(), "cut": num()}, "row"),
	},
	{
		"name": "grove_tune",
		"description": "Find the binary decision cut that maximizes a metric on labelled rows (labels 0/1, never null), exactly: metric f1 (default), youden, accuracy, cost (fp_cost, fn_cost) or precision (max recall with precision >= min_precision). " +
			"Returns the cut and its exact margin, counts at it and at 0.5, a calibration table (bins, 1 to 1000, default 10) with the Brier score, and whether the rows are training rows. Use rows the model was not trained on. Row limits as for grove_predict.",
		"inputSchema": obj(map[string]any{
			"features": rows(), "labels": arr(num()), "metric": str(),
			"fp_cost": num(), "fn_cost": num(), "min_precision": num(), "bins": integer(),
		}, "features", "labels"),
	},
	{
		"name": "grove_calibrate",
		"description": "Calibrate the current model for conformal prediction on labelled rows it was not trained on (labels as for grove_train, never null), and make the calibrated model current. Afterwards each prediction has a set of classes that holds the true class with probability at least 1-alpha (regression: an interval), on rows like the calibration rows. " +
			"alpha default 0.1. mode \"class\" (default) keeps the promise for every class, which a rare class needs; \"marginal\" only on average, and can miss a rare class almost always. The model hash changes; its scores do not. Keep test rows apart from these. Row limits as for grove_predict.",
		"inputSchema": obj(map[string]any{"features": rows(), "labels": arr(num()), "alpha": num(), "mode": str(), "save": str()}, "features", "labels"),
	},
	{
		"name": "grove_coverage",
		"description": "Check the current model's conformal calibration on labelled rows used for neither training nor calibration: coverage overall and per true class against 1-alpha, set sizes, and per class how many rows had that class alone and how many of those were right. " +
			"Coverage promises the true class is in the set, not that a one-class set is right. Row limits as for grove_predict.",
		"inputSchema": obj(map[string]any{"features": rows(), "labels": arr(num())}, "features", "labels"),
	},
	{
		"name": "grove_counterfactual",
		"description": "Find the cheapest changes to at most two features of one row (null for a missing value) that give it a different class, or target (index) / target_label: what would have to be different for another verdict. " +
			"Cost is each change's distance as a share of the feature's training range, times its weight. Values stay inside the training range; a missing value is never changed; answers must be determined unless any_status. " +
			"rules, keyed by feature name: {fixed, dir: up|down, min, max, weight}. n answers (default 5), max_features 1 or 2. margin/cut as for grove_why. complete false means the work budget (max_eval, changed rows scored, default and most 100000000) ran out.",
		"inputSchema": obj(map[string]any{
			"row": arr(nullableNum()), "target": integer(), "target_label": str(), "max_features": integer(), "n": integer(),
			"rules": obj(nil), "any_status": boolean(), "max_eval": integer(), "margin": num(), "cut": num(),
		}, "row"),
	},
}

// paramsSchema describes grove.Params. The struct has no JSON tags, so a key is
// the Go field name (matched without regard to case); any other key is refused.
// TestMCPParamsSchemaMatchesParams keeps this in step with the struct.
func paramsSchema() map[string]any {
	field := func(m map[string]any, desc string) map[string]any {
		m["description"] = desc
		return m
	}
	m := obj(map[string]any{
		"Objective":      field(str(), "binary (default), multiclass or regression"),
		"NumClass":       field(integer(), "number of classes, at least 2, for multiclass; ignored for binary"),
		"Rounds":         field(integer(), "boosting rounds; 0 or less takes the default, 100"),
		"LearningRate":   field(num(), "shrinkage applied to each tree's leaves; 0 or less takes the default, 0.1"),
		"MaxDepth":       field(integer(), "maximum tree depth; 0 or less takes the default, 6"),
		"MaxBins":        field(integer(), "histogram bins per feature, 2 to 255; outside that takes 255. Missing values get one more bin"),
		"Lambda":         field(num(), "L2 regularization on leaf weights; 0 takes the default, 1; negative means none"),
		"Gamma":          field(num(), "minimum gain to make a split, 0 or more"),
		"MinChildWeight": field(num(), "minimum summed hessian in a child; 0 or less takes the default, 1"),
		"Subsample":      field(num(), "row fraction sampled per tree, in (0, 1]; outside that takes 1"),
		"ValFraction":    field(num(), "fraction of rows held out for early stopping, at most 0.5; with EarlyStop set, 0 takes 0.1"),
		"EarlyStop":      field(integer(), "stop after this many rounds without validation-loss improvement; 0 is off"),
		"Seed":           field(integer(), "random seed for subsampling and the validation split; 0 takes the default, 1"),
	})
	m["description"] = "grove.Params. Keys are the Go field names, such as MaxDepth, not snake_case; a key that is not a field is refused."
	return m
}

func obj(props map[string]any, required ...string) map[string]any {
	m := map[string]any{"type": "object"}
	if props != nil {
		m["properties"] = props
	}
	if len(required) > 0 {
		m["required"] = required
	}
	return m
}
func arr(items any) map[string]any { return map[string]any{"type": "array", "items": items} }
func num() map[string]any          { return map[string]any{"type": "number"} }
func str() map[string]any          { return map[string]any{"type": "string"} }
func boolean() map[string]any      { return map[string]any{"type": "boolean"} }
func integer() map[string]any      { return map[string]any{"type": "integer"} }
func nullableNum() map[string]any  { return map[string]any{"type": []string{"number", "null"}} }
func rows() map[string]any         { return arr(arr(nullableNum())) }
