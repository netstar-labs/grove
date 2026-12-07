# A1 decisions: owner holds

These findings are confirmed but were not changed, because the fix changes a security boundary, a wire or file
format, the exported API, or documented behaviour. Each needs a yes or no from the owner. None of them blocks
the run.

| Hold | Findings | Question |
|---|---|---|
| D1 | A1-1, A1-2, A1-3, A1-4, A1-9 (size bound), A1-25, A1-26 | Connector hardening. See the advisory. |
| D2 | A1-8 | Which Binary class rule should win at a raw score just below 0, where `sigmoid` rounds to exactly 0.5: `raw >= 0` (PredictClass, Sweep, Flips, counterfactuals) or `P >= 0.5` (PredictClassProba, ClassOf, `/predict`)? One rule everywhere is a one-line change per site. The false comment is already fixed. |
| D3 | A1-22 | Should `/train` and `/calibrate` say "current but not saved" in a JSON field as well as in the error text? Should a failed save or load on disk be a 500, not a 400? Should error bodies stop including the models directory path? Each of these changes the HTTP replies. |
| D4 | A1-23 | Should the connectors refuse unknown JSON fields and trailing data? The user guide promises that an unknown field is ignored. Should the MCP `grove_train` schema list the `params` fields? |
| D5 | A1-24 | Should the MCP server answer a malformed or batch frame with a JSON-RPC error and keep the session? Today it exits, which a fuzz-test comment accepts. Doing this needs line framing instead of a stream decoder. |
| D6 | C1-11, C2-4 | Should `Load` be stricter? It would refuse trailing bytes after the JSON, a `version` below 1, and a non-finite or non-positive `cover`. Hand-built files that load today would be refused. |
| D7 | C2-5 | Should `TuneCut` report one-class labels, for example with a `Degenerate` field on `CutResult`? That is new exported API. Today it returns an extreme cut with no error. |

## Owner answers (2026-12-06)

All seven were approved as recommended, and wave 2 applies them on `audit/2026-12-06-w2`.

- **D1:**
  - Cross-site requests are blocked with the standard library's `http.CrossOriginProtection`. A Host
    allow-list applies when the server listens on loopback.
  - Header reads time out. An oversize body gets 413.
  - Work bounds sit in the server: `/train` total trees, rows × classes, and rows × features × trees ×
    depth; `/predict` rows × classes and rows × trees × depth; `/why` rows × nodes × depth. The two cost
    products came from timing: the size caps alone let a `/predict` run about 50 s and a `/train` over 3 min.
  - Fit refuses `MaxDepth` above 64.
  - The counterfactual budget is checked before pairs are built.
  - Charging pair work to the budget was tried and dropped on 2026-12-06. It multiplied every `Evaluated`
    count 19 to 160 times and could stop heavy searches that used to complete. The `MaxDepth` cap already
    bounds trained trees.
  - Moved to the A6 pass: the `num_feature` bound, and `Load` refusing trees deeper than 64 (matching `Fit`)
    to cover crafted files.
  - `FitContext` is deferred.
  - A skeptic on the wave-2 diff found four more gaps. Two are fixed in wave 2, half of a third (an idle
    timeout) in wave 2 and the other half (a body timeout) in wave 3; see the advisory.
  - The fourth was put to the owner on 2026-12-06: lower the body cap or write a streaming decoder. Approved:
    a request body and an MCP line are capped at 32 MiB, down from 256.
- **D2:** every Binary class decision uses `raw >= 0`. `ClassOf` stays a probability rule.
- **D3:** a disk failure is a 500. A swap whose save fails says `"current": true`. Error bodies name the
  model, not its path.
- **D4:** HTTP and MCP refuse unknown fields and trailing data. The MCP schema lists the `params` fields.
  `Params` gets no JSON tags, because they would change model bytes.
- **D5:** MCP reads one message per line, answers -32700 or -32600, and keeps the session.
- **D6:** moved to the A6 pass. It covers trailing bytes and a version below 1; non-finite SHAP output
  becomes an error rather than a stricter `Load` on covers.
- **D7:** `TuneCut` returns an error on one-class labels.
