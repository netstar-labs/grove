# A3 security review and threat model: grove

| | |
|---|---|
| Tree | 396433e, read as a clean export (scope: full; the server, MCP, CLI and viz code). The wave branch moved after the export only in `pkg/serve`'s reply shape: 55bc562 (D10) and 0aabf56 (A3F-9). |
| Tier · budget | L · the "any other pass" row: 4 lenses / 25 skeptics / 4.5 h allowed · 4 lenses (7 launches: 3 relaunched after an agent auth timeout) / 11 skeptics (9 single, 2 batches) / about 2 h 25 min used, including the D10 and D11 fixes made in the same window |
| Model | Opus 5.5 for orchestration · Sonnet for lenses and skeptics |
| Result | 22 candidates plus 1 found in this pass's own fix: 15 confirmed (1 HIGH, 6 MEDIUM, 8 LOW), 4 deliberate, 1 plausible (INFO), 1 refuted, 1 comment fix; A3F-9 fixed (0aabf56). Every confirmed finding is open and ask-first (A3 §3); none is fixed in this pass. Detail of the open findings is held for a private advisory (conventions §10). Full gate green on 0aabf56 (gofmt, vet, staticcheck 2026.2.2, deadcode, build, race, tidy, govulncheck v1.9.0: no vulnerabilities, 8 fuzz targets × 30 s, `./build/test`); byte oracle identical to the pre-fix tree. |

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
- **What broke.**
  - **One HIGH and six MEDIUM availability findings** reachable through B1 or B3. Two of them reopen fixes the
    2026-12-06 run recorded as done. Details: see advisory.
  - **The published advisory GHSA-96pg-j2gq-3j35 needs the owner's review:** one of the fixes it lists does not
    hold in every case (A3-4). Details: see advisory.
- **What is open.** All 15 confirmed findings, the doc sentences for the 4 deliberate ones, and the logging
  question (A3-16). Each has a proposed fix waiting for the owner's approval. A fuzz or resource-bound harness
  for the server goes to L1 once the fixes land.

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
from a crafted input. The numbers, PoCs and proposed fixes are held for the private advisory, not this file.

| ID | Title | Severity | Verdict | Disposition | Anchor |
|---|---|---|---|---|---|
| A3-1 | see advisory (B1, B3; position 1, 4) | HIGH | CONFIRMED | open, ask-first | advisory |
| A3-2 | see advisory (B4 then B1, B3; position 3, 1) | MEDIUM | CONFIRMED | open, ask-first | advisory |
| A3-3 | see advisory (B4 then B1, B3; position 3) | MEDIUM | CONFIRMED (one route; the other refuted) | open, ask-first | advisory |
| A3-4 | see advisory (B1; position 1); bears on GHSA-96pg-j2gq-3j35 | MEDIUM | CONFIRMED | open, ask-first | advisory |
| A3-5 | see advisory (B1, B3; position 1, 4) | MEDIUM | CONFIRMED | open, ask-first | advisory |
| A3-7 | see advisory (B1; position 1) | MEDIUM | CONFIRMED | open, ask-first | advisory |
| A3-8 | see advisory (B4 then B1, B3; position 3; LOW for position 1) | MEDIUM | CONFIRMED | open, ask-first | advisory |
| A3-6 | see advisory (B4; position 3) | LOW-MEDIUM | CONFIRMED | open, ask-first | advisory |
| A3-9 | see advisory (B1; position 2) | LOW | CONFIRMED | open, ask-first (doc fix) | advisory |
| A3-13 | see advisory (B4; position 3) | LOW | CONFIRMED | open, ask-first | advisory |
| A3-14 | see advisory (B4, B6; position 2) | LOW | CONFIRMED | open, ask-first | advisory |
| A3-17 | see advisory (B4; position 3) | LOW | CONFIRMED | open, ask-first | advisory |
| A3-18 | see advisory (B3, B4; position 3, 4) | LOW | CONFIRMED | open, ask-first | advisory |
| A3-21 | see advisory (B4, B5, B7; position 3) | LOW | CONFIRMED | open, ask-first | advisory |
| A3-22 | see advisory (B5; position 3) | LOW | CONFIRMED | open, ask-first | advisory |
| A3-19 | see advisory (a code comment understates a bound) | LOW | CONFIRMED | open, comment fix | advisory |
| A3-12 | DNS rebinding reaches a wildcard bind (`-http :8080`); the user guide's "a web page cannot drive the server" reads as unconditional | LOW-MEDIUM | DELIBERATE | doc sentence | `pkg/serve/hostguard.go`, `docs/userguide.md` |
| A3-10 | see advisory (B1, B3, B6) | LOW | DELIBERATE | doc sentence | advisory |
| A3-11 | see advisory (B3, B6) | LOW | DELIBERATE | doc sentence | advisory |
| A3-15 | see advisory (B2, B6) | LOW | DELIBERATE | doc sentence | advisory |
| A3-16 | No log line for a model swap or save (Repudiation) | INFO | PLAUSIBLE | owner's choice: one stderr line per swap or save | `pkg/serve`, `pkg/mcp` |
| A3F-9 | The D11 error re-hashed the whole model on every failing row | LOW | CONFIRMED | fixed in 0aabf56 | `pkg/serve/serve.go` `checkFinite` |

There is no prose section: the one HIGH (A3-1) is open, so its attack scenario and PoC path go in the
advisory. Its fix ships with the PoC turned into a regression test once the owner approves it.

## Refuted

- **A3-20, no Content-Type check on JSON routes.** CrossOriginProtection refuses every cross-site variant
  whatever the Content-Type. A rebinding page is same-origin, so a Content-Type check would not stop it either.
- **A3-3, one of its two routes.** The route through a model the server trains does not reach the cost; the
  crafted-file route stands (see advisory).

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
