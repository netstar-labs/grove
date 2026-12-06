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
