# A3 security review and threat model: grove

| | |
|---|---|
| Tree | 396433e, read as a clean export (scope: full; the server, MCP, CLI and viz code). The wave branch moved after the export only in `pkg/serve`'s reply shape: 55bc562 (D10) and 0aabf56 (A3F-9). |
| Tier · budget | L · the "any other pass" row: 4 lenses / 25 skeptics / 4.5 h allowed · 4 lenses (7 launches: 3 relaunched after an agent auth timeout) / 11 skeptics (9 single, 2 batches) / about 2 h 25 min used, including the D10 and D11 fixes made in the same window |
| Model | Opus 5.5 for orchestration · Sonnet for lenses and skeptics |
| Result | 22 candidates plus 1 found in this pass's own fix: 15 confirmed (1 HIGH, 6 MEDIUM, 8 LOW), 4 deliberate, 1 plausible (INFO), 1 refuted, 1 comment fix; A3F-9 fixed (0aabf56). The owner approved every fix (2026-12-08): 26 commits on `audit/2026-12-07-w1` fix all 15 confirmed findings, write the 4 deliberate ones' doc sentences and the comment fix; each behaviour fix ships a test that fails on the pre-fix tree, and the HIGH fix had a skeptic on its diff (holds). A3-16 was added on the owner's decision (541713b); the residuals below are open. Full gate green on 5fdb3ab (gofmt, vet, staticcheck 2026.2.2, deadcode, build, race, tidy, govulncheck v1.9.0: no vulnerabilities, 8 fuzz targets × 30 s, `./build/test`); byte oracle identical to the pre-fix tree. |

**Top line.**
- **What held.**
  - **Browser pages cannot drive a loopback server.** Every cross-site variant got 403: a foreign Origin, `null`,
    `Sec-Fetch-Site` cross-site or same-site no-cors, and the `text/plain`, urlencoded and multipart simple
    requests. No CORS headers are sent.
  - **The loopback Host guard refuses rebinding names.** It also refuses decimal, hex and short IP forms, a
    trailing dot and an empty Host.
  - **Names stay inside `-dir`.** Traversal, case clashes, Unicode tricks and device names are refused through
    both transports. Error text carries no paths.
  - **MCP framing holds.** A 32 MiB line works; one byte more gets -32700 and the session stays alive. Deep
    nesting and 500k notifications are handled. A 5700-call argument fuzz produced no panic.
  - **The per-request work limits hold at their boundaries** on the routes they cover. This includes the
    wave-2 skeptic's gap fixes e91d971, 32f30df and ec5dc31, and D4, D5 and D11.
- **What broke, now fixed on the branch.**
  - **`/train` did not bound tree nodes (A3-1, HIGH).** A small request within every limit could grow tens of
    millions of nodes (about 35 GB, extrapolated). The fit now stops at 2,000,000 nodes: the original shape is
    refused after 2.7 s at 367 MB.
  - **Six MEDIUM availability findings** reachable through B1 or B3: counterfactual cost and memory (A3-2, A3-5),
    `/why` and `/sweep` work outside their limits (A3-8, A3-3), unbounded concurrent bodies (A3-7), and a refused
    body that kept its connection (A3-4).
  - **The published advisory GHSA-96pg-j2gq-3j35 says 2eb1fea closes a refused body's connection; it did not**
    (A3-4). Corrected: GHSA-96pg-j2gq-3j35 now points to GHSA-wmjq-j2xv-rrf3, published with v0.7.0.
  - **Crafted model files** could crash the process (A3-6), amplify replies (A3-3, A3-13, A3-18), hang `/load`
    (A3-14) or leave an unencodable model current (A3-17); the CLI printed control characters and wrote formula
    cells (A3-21).
- **What is open.**
  - A fit still runs to the end, or to the node cap, after its client disconnects (`Fit` takes no context).
  - Several `/train` requests at once can each use about 1 GB: the in-flight budget counts body bytes, and a
    `/train` body is small.
  - The depth guard stops a stack overflow, not CPU: a library or CLI caller asking for SHAP on a crafted tree just
    under 100,000 levels deep still waits a long time. The server's `/why` limit bounds that path.
  - A real browser run for A1-26; L1 `type:test` issues for a resource-bound harness and an HTTP fuzz that reads
    each connection to EOF.

## The model

This is the standing artifact the next A3 run starts from.

**Assets.**
- **Availability** of a `grove serve` or `grove mcp` process: memory, CPU, goroutines, file descriptors. One
  process serves one shared current model to every client.
- **Integrity of the current model.** `/train`, `/load` and `/calibrate` swap it for every client. Every later
  `/predict` follows the swap.
- **The models directory** (`-dir`, default `models`): the files in it, written by `/save` and read by
  `/load`, and anything outside it that traversal or symlinks could reach.
- **Training data** sent in requests, and what of it persists in a model or a reply. The provenance sketch
  holds row fingerprints; `/model` returns model metadata.
- **The operator's terminal and logs**: stderr lines that echo request or file content.
- **A viz page** opened in the user's browser, showing values from a model file or CSV rendered into
  HTML and SVG.

**Boundaries.** Each is a point where input from a less-trusted party crosses in.

| | Boundary | Protection at this tree |
|---|---|---|
| B1 | HTTP listener `-http`, default `127.0.0.1:8080` | No auth, by design and documented. Loopback Host guard; CrossOriginProtection; 32 MiB body cap; body read deadline; per-request work limits (`pkg/serve/limits.go`). `-http :8080` exposes it and drops the Host guard. |
| B2 | Unix socket `-unix <path>` | Same handler. Protected by the socket file's mode and its directory. |
| B3 | MCP stdio | One JSON-RPC message per line, up to 32 MiB a line. The calling agent picks the tool arguments, and its context may hold injected text. Same core as B1 (`pkg/serve`). |
| B4 | Model files read by `Load` | CLI `-model`, `/load`, `grove_load` (names inside `-dir`), `grove viz`. A file may come from someone else. |
| B5 | CSV files read by the CLI | `train`, `predict`, `eval`, `why`, `viz`. |
| B6 | Files written | `/save` and `grove_save` names, CLI `-out`/`-o`, temp files beside them. |
| B7 | Rendered output | viz HTML pages; CLI and server error text. |

**Adversary positions.** Each position had its own lens.
1. **Web page and network client.** A page in the user's browser while the server listens on loopback, or any
   client once the operator binds `-http :8080`.
2. **Another local user** on the same host. Loopback TCP is open to every local user. This position also
   covers socket and file modes, temp files and check-then-use races.
3. **Hostile model-file or CSV author.** A file the victim loads with the CLI or `grove viz`, or places in
   `-dir` and `/load`s.
4. **Prompt-injected MCP agent.** Every tool argument is attacker-chosen, within the schema and outside it.

Supply chain belongs to A4 and is out of scope; the module is stdlib only. No cryptography is used beyond
SHA-256 content hashing.

## Findings

Severity is ranked for the position that reaches the finding. Every DoS verdict rests on a measured number
from a crafted input. Each fix's regression test is named in its commit.

| ID | Title | Severity | Verdict | Disposition | Anchor |
|---|---|---|---|---|---|
| A3-1 | `/train` limits do not bound tree nodes, so memory and fit time were unbounded | HIGH | CONFIRMED | fixed 22f5ff2 (`Options.MaxNodes`; `/train` 2,000,000 nodes); skeptic on the diff: holds | `boost.go`, `tree.go`, `pkg/serve/limits.go` |
| A3-2 | Counterfactual pair preparation recomputed every tree's score per pair (cubic in features), outside the budget | MEDIUM | CONFIRMED | fixed f022b16 (scores memoised; pair visits capped apart from `Evaluated`, D1 kept) | `counterfactual.go` |
| A3-3 | `/why` and `/sweep` did not count the class count; `Load` took any `num_class` (crafted file) | MEDIUM | CONFIRMED (crafted file); REFUTED via `/train` | fixed 766511e, 2dd63b9 | `pkg/serve/why.go`, `model.go` |
| A3-4 | A refused or timed-out body kept its connection; a body sent to a route that reads none got no reply | MEDIUM | CONFIRMED | fixed b429207 | `pkg/serve/serve.go` `decode`, `app/grove/httpserver.go` |
| A3-5 | Counterfactual grid memory grows with classes; the budget counts cells | MEDIUM | CONFIRMED | fixed 36d2f10 (grid cap; incomplete, not charged) | `counterfactual.go` |
| A3-7 | No limit on concurrent body-bearing requests (about 41 bytes of memory per body byte) | MEDIUM | CONFIRMED | fixed b3dc5bd, 5fdb3ab (128 MiB in-flight budget for bodies over 256 KiB; 503 + `Retry-After`) | `pkg/serve/serve.go` `post` |
| A3-8 | `/why`'s flips cost and `/sweep` were outside the work limit (crafted model; LOW via `/train`) | MEDIUM | CONFIRMED | fixed baf1e63 (perf), b2b0791 | `why.go`, `pkg/serve/limits.go` |
| A3-6 | A crafted deep tree overflowed the stack in SHAP, partial dependence and counterfactuals | LOW-MEDIUM | CONFIRMED | fixed 946786c (refused past 100,000 levels; `Load` unchanged, D9) | `trees.go` `checkDepth` |
| A3-9 | Docs used `localhost`, which another local user can take on `[::1]` | LOW | CONFIRMED | fixed 4e74f48 (docs) | `docs/howto.md`, examples |
| A3-13 | A tiny crafted model declaring 2^24 features made 33 MB `/model` replies and `grove info` output | LOW | CONFIRMED | fixed b4ad43d, b71bc25, b5663a6 (`/load` and `/train` at most 2^20 features) | `pkg/serve`, `app/grove` |
| A3-14 | A FIFO in `-dir` hung `/load` and the MCP session | LOW | CONFIRMED | fixed c44e70d (regular files only) | `pkg/serve/serve.go` `Load` |
| A3-17 | Gains that sum past the float range: `/load` swapped in a model whose replies cannot encode; `/calibrate` NaN was a 400 | LOW | CONFIRMED | fixed 5fea2cd (`Load` and `Fit` refuse; `/calibrate` is the D11 500) | `model.go`, `pkg/serve/conformal.go` |
| A3-18 | Feature and class names had no length cap (reply amplification) | LOW | CONFIRMED | fixed c27a11b (1024 bytes in `Load`, `Save`, `/train`) | `model.go`, `pkg/serve/serve.go` |
| A3-21 | The CLI printed control characters from names and wrote formula cells to CSV | LOW | CONFIRMED | fixed 786b790 | `app/grove` |
| A3-22 | The CLI's CSV reader used about 48 bytes per input byte on wide records | LOW | CONFIRMED | fixed e6a8225 (65536 fields a record) | `app/grove/helpers.go` |
| A3-19 | The `maxBody` comment said about 1 GB; measured about 1.3 GiB | LOW | CONFIRMED | fixed 03e6f5f (comment) | `pkg/serve/serve.go` |
| A3-12 | DNS rebinding reaches a wildcard bind; the user guide read as unconditional | LOW-MEDIUM | DELIBERATE | doc sentence 2f92bee | `docs/userguide.md` |
| A3-10 | The server does not limit what it writes to `-dir` | LOW | DELIBERATE | doc sentence 33cf92e | `docs/userguide.md` |
| A3-11 | Save replaces an existing file of that name | LOW | DELIBERATE | doc sentence 9645f5d (and the `grove_save` description) | `docs/userguide.md`, `pkg/mcp/mcp.go` |
| A3-15 | Saved files and the unix socket take their mode from the umask | LOW | DELIBERATE | doc sentence d534f64 | `docs/userguide.md` |
| A3-16 | No log line for a model swap or save (Repudiation) | INFO | PLAUSIBLE | owner decided 2026-12-08: added 541713b (one stderr line per change and save, with hash and name) | `pkg/serve`, `pkg/mcp` |
| A3F-9 | The D11 error re-hashed the whole model on every failing row | LOW | CONFIRMED | fixed 0aabf56 | `pkg/serve/serve.go` `checkFinite` |

Files that loaded before and are now refused, all crafted (no `Fit` output is among them): `num_class` above
10000, split gains that sum past the float range, a name over 1024 bytes; `/load` (not `Load`) also refuses
more than 2^20 features. `Fit` now refuses labels so large that importance overflows (about 1e154), where it
used to return a model nothing could encode. D11's "no file that loads today is refused" held for D11's own
change; these are A3's.

## A3-1: `/train` grew unbounded trees

- **Position:** any client of the listener (another local user on loopback, anyone on a `-http :8080` bind) or
  an MCP agent through `grove_train`. Browser pages are refused by the cross-site checks.
- **Steps:** one `/train` within every 0.6.0 limit: one feature, a thousand rows, depth 12, half-row
  subsampling, a tiny `MinChildWeight` and many rounds. Each tree grows hundreds of nodes; the limits counted
  rows × features × trees × depth, never nodes.
- **Impact:** about 480 bytes a node at peak: 1.24 GB at 10,000 trees, 2.33 GB at 20,000 (measured), about
  35 GB at the 300,000 trees the limits allowed (extrapolated); the fit kept running after the client left.
- **PoC path:** `TestTrainNodeLimit` (`pkg/serve/trainnodes_test.go`) and `TestFitWithMaxNodes`
  (`grove_test.go`), with the cap lowered; the full-size shape is refused after 2.7 s at 367 MB.

## Refuted

- **A3-20, no Content-Type check on JSON routes.** CrossOriginProtection refuses every cross-site variant
  whatever the Content-Type. A rebinding page is same-origin, so a Content-Type check would not stop it either.
- **A3-3 through `/train`.** A model the server trains (at most 10000 classes, within the row limits) keeps
  `/sweep` and `/why` replies within the existing limits' order; only a crafted file reached the cost.

## Re-verify of the 2026-12-06 connector findings

Each was checked through both transports where the route exists in both.

| Item | Result |
|---|---|
| A1-1 | Does not hold in every case (A3-1). |
| A1-2 | Holds. |
| A1-3 | Partial (A3-6, A3-8). |
| A1-4 | Partial (A3-2, A3-5). |
| A1-25 | Partial (A3-4). |
| A1-26 | Holds for loopback. Wildcard binds are documented (A3-12). |
| A1-72 / MF-10 | Confirmed again (A3-8). |
| Wave-2 gaps | e91d971, 32f30df, ec5dc31 hold. 3c219ee and 2eb1fea do not hold in every case (A3-1, A3-4). 32f30df and 2eb1fea do not apply over stdio. |
| D1 to D5, D11 | Hold as decided. The D11 check covers its three routes; A3-17 is the gap outside them. |

## Coverage

Each row is a position; each column is a boundary the position reaches. Every reached cell was examined for
each STRIDE-lite heading. Cells marked with a dash are boundaries the position cannot reach.

| Position | B1 | B2 | B3 | B4 | B5 | B6 | B7 |
|---|---|---|---|---|---|---|---|
| 1 web page / network client | examined | — | — | via `/load` names | — | via `/save` | error text |
| 2 other local user | examined (loopback) | examined (modes) | — | planted files in `-dir` | — | modes, symlinks, FIFOs | — |
| 3 hostile file author | via `/load` | — | via `grove_load` | examined | examined | — | examined (viz, stderr, CSV output) |
| 4 prompt-injected MCP agent | — | — | examined | via `grove_load` names | — | via `grove_save` | tool error text |

**Not covered.**
- No real browser was run. The cross-site checks sent the headers a browser sends (`Origin`,
  `Sec-Fetch-Site`, simple-request content types) from a scripted client; NEXT.md asked for a real browser for
  A1-26, and that is still owed.
- Linux behaviour was not run; the paths involved are stdlib.
- Exhausting file descriptors was not measured, so other runs on the same host were not disturbed.
- The largest sizes were extrapolated from measured curves, not run, because of host memory.
- Some routes were run over HTTP only. MCP shares `pkg/serve` with HTTP.
