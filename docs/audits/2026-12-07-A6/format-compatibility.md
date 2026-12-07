# A6 format compatibility and version skew: grove

| | |
|---|---|
| Tree | 9bb7be7 (the v0.6.0 code) · old releases v0.1.0 to v0.5.0 from their tags · fixes on `audit/2026-12-07-w1` |
| Tier · budget | L · the "any other pass" row: 4 lenses / 25 skeptics / 4.5 h allowed · 2 lenses / 6 skeptics / about 1 h 15 min used, with three fixers |
| Model | Opus 5.5 for orchestration · Sonnet for lenses, skeptics and fixers |
| Result | 20 candidates: 14 confirmed (1 HIGH, 2 MEDIUM, 11 LOW), 1 plausible, 3 deliberate, 1 refuted, plus A6-19, which is A1-74 (fixed there). 13 commits: 4 goldens, 5 behaviour fixes and 1 test, each failing first, 3 doc fixes. 22 mutations, each failing at least one golden. 3 owner holds (D9 to D11) and one release-notes question. Full gate green on 2689d3f (gofmt, vet, staticcheck 2026.2.2, deadcode, build, race, tidy, govulncheck v1.9.0: no vulnerabilities, 8 fuzz targets × 30 s, `./build/test`); byte oracle identical to the pre-fix tree. |

**Top line.**
- **What held.**
  - **Every released model file loads in HEAD.** Files written by v0.1.0, v0.1.1, v0.2.0, v0.3.1, v0.4.0,
    v0.5.0 and v0.6.0, with and without their hash line, all load and predict.
  - **Since v0.2.0, skew is loud.** An older reader refuses a newer file it cannot represent, by a hash
    mismatch or by "version 2 newer than supported 1". This was checked as a matrix of 8 readers (v0.1.0, v0.1.1,
    v0.1.4 and every later tag) by 7 writers, built from each tag's own code.
  - **The hash functions have not moved.** `RowHash` and `DataHash` are byte-identical in v0.2.0, v0.6.0 and
    HEAD, so every stored provenance sketch still answers `Overlap` correctly.
- **What broke.**
  - **A6-1 (HIGH): nothing pinned a format.** A renamed node tag, `Sum` over the indented form, or swapped
    model fields passed the whole gate green. Each such change orphans every saved model or every logged hash.
    There are now goldens for each, and each golden was shown to fail under its mutation.
  - **A6-3, A6-6 (MEDIUM):**
    - `Load` accepted junk after the model.
    - A file `Load` accepted could make `/why` answer 500 with `json: unsupported value: NaN`.
    Both are fixed.
  - **Smaller items:** a version-less file and a 300-byte file claiming 2^62 features loaded; the second then
    panicked (A6-4, A6-5). A README hash was stale, and nothing tested it (A6-11, A6-12). Fixed.
- **What is open.** Nothing. The owner decided the holds after the run: no depth cap in `Load` (D9); scoring
  replies carry the model's hash (D10, 55bc562); a non-finite score is an error naming the model (D11, f0722c5);
  the A6-9 sentence is in the v0.6.0 notes. See [decisions.md](decisions.md).

## Inventory

| Artifact | Version? | Safe changes | Silent-change consequence | Pinned by |
|---|---|---|---|---|
| Model file (`Save`/`Load`, JSON) | `version` 1 or 2, plus a SHA-256 content hash checked on `Load` since v0.2.0 | adding an optional `omitempty` field: a hashed file then fails an older reader's hash check, which is loud | a renamed, dropped or re-meant tag: a file with no hash line loads with the field at zero (A6-20: v0.1.0 drops `dl` and routes missing values the other way); a hashed file is refused | `TestModelFileGolden`, `TestModelFieldsPinned`, `TestOlderReleaseFiles`, `TestModelFileLoadSaveIdentity` |
| Content hash (`Sum`) | none | none: it is identity | every saved file fails `Load` ("hash mismatch"), and every hash a user logged with a decision no longer names its model | `TestSumInputGolden`, `TestModelFileGolden` |
| Row fingerprints (`RowHash`), the 256-entry provenance sketch, `DataHash` | none | none | `Overlap` on every existing model answers "rows not found", a wrong answer accepted; the `data hash` that `info` prints stops matching recorded values | `TestRowHashGolden`, `TestDataHashGolden`, `TestOlderReleaseOverlap` |
| Range bounds (`encodeBound`) | inside the model file | none | an old file's `±Inf` bound reads wrong, so `assess` misjudges scope | `TestModelFileGolden` |
| HTTP replies and requests (`pkg/serve`) | none | a new reply key, for a client that ignores unknown keys; a new request field is loud (unknown fields are refused, D4) | a renamed reply key reads as absent, i.e. zero, in a lenient client | `TestWireGolden`: 8 exact replies, key sets for 10 routes |
| MCP (`pkg/mcp`) | `serverInfo.version` | a new tool; a new optional argument | a renamed argument is refused (loud); a changed result shape reaches the agent unannounced | `TestInitializeGolden`, `TestToolListGolden`, `TestToolErrorGolden` |
| CLI text and CSV (`predict`, `info`, walkthrough output) | none | adding a column at the end (inferred: scripts that index by position) | a script reading the column moves silently | the walkthrough tests' line checks; README hash checks (A6-12); no byte goldens |

`grove viz` pages are output only and never read back, so they are not a format.

## Skew verdict

Mixed versions are normal for model files. A model trained on one host is scored by a library, CLI or
connector built from another release.

- **HEAD reads every released writer's file.** That is 26 files: 14 with a hash line and 12 without, from 7 writers. A
  v0.6.0 fit with Monotone or weights writes version 2, which every older release refuses by its version check.
- **Older readers since v0.2.0 refuse loudly.** A newer file whose fields they cannot represent fails their
  hash check: 12 such cases in the matrix, for example v0.3.1 reading a v0.5.0 grouped, monotone or weighted
  file.
- **Only v0.1.x readers are silent.** They have no hash check, so they load newer files and drop what they do
  not know (A6-20). That is historical and cannot be fixed at HEAD.

Over HTTP and MCP, client and server are upgraded independently, and HTTP has no version negotiation. D4's
refusal of unknown request fields makes request-side skew loud.

## Goldens and mutation checks

Every golden was produced by running the encoder, not written by hand. Older-release fixtures were written by
each tag's own `Save`. Each failure message says what the change breaks and ends "Do not re-record this golden
to make the test pass". The messages print the value the code produced, which serves the purpose of the
`TestPrintGoldens` that A6 §2 asks for.

| Commit | Golden |
|---|---|
| db1a408 | `Save` bytes and `Sum` of a model with every field set and of a minimal model; `Sum`'s compact input, checked against an independent SHA-256; load-then-save identity |
| 35a827a | six files in `testdata/` written by v0.1.0, v0.2.0, v0.3.1 (calibrated) and v0.5.0 (grouped, monotone, weighted): each loads, each hashed file saves back byte for byte, v0.1.0's gains only its hash line; `Overlap` on the v0.2.0 file gives `{SameData:true Rows:400 Sampled:256 Found:256}` |
| 784d630 | the JSON field list of `Model`, Range bounds, `Provenance`, `Params`, tree, node, `Conformal`; `RowHash` of empty, -0, NaN payloads, a high-bit value, ±Inf; `DataHash` of five rows (and reversed) and of nil |
| 2689d3f | HTTP: eight exact replies (409, 404, 400s, `/load`, `/model`, `/predict` with `assess`) on dyadic fixtures, key sets for the float-heavy routes; MCP: the `initialize` reply with `serverInfo.version` "0.6.0", the ordered tool list with argument types, one tool error |

| Mutation (in a scratch copy) | Fails |
|---|---|
| `Save` indent `" "` → `"  "` | TestModelFileGolden, TestModelFileLoadSaveIdentity, TestOlderReleaseFiles |
| `Sum` over `MarshalIndent` | the three above, TestOlderReleaseOverlap |
| node tag `dl` renamed | the four above, TestModelFieldsPinned |
| `Base` and `LearningRate` swapped | the same five |
| a new non-`omitempty` `Params` field | the same five |
| `omitempty` dropped from `dl` | TestModelFieldsPinned |
| `encodeBound` via `json.Marshal` | TestModelFileGolden, TestModelFileLoadSaveIdentity |
| `sketchSize` 256 → 512 | TestOlderReleaseFiles, TestOlderReleaseOverlap |
| `RowHash` final read big-endian | TestRowHashGolden, TestDataHashGolden |
| `RowHash` feature bytes big-endian | TestRowHashGolden, TestDataHashGolden |
| `RowHash` -0 not made +0 | TestRowHashGolden, TestDataHashGolden |
| `RowHash` NaN payload kept | TestRowHashGolden |
| `hash` tag on the train reply renamed | TestWireGolden |
| predict `values` tag renamed | TestWireGolden |
| predict `status` tag renamed | TestWireGolden |
| why `flips` tag renamed | TestWireGolden |
| no-conformal 409 → 400 | TestWireGolden |
| error body key `error` renamed | TestWireGolden |
| `serverInfo.version` "0.6.1" | TestInitializeGolden |
| `isError` renamed | TestToolErrorGolden |
| tool argument `fn_cost` renamed | TestToolListGolden |
| `groups` back to a number | TestTrainGroupsSchemaIsInteger, TestToolListGolden |

Before these goldens, a skeptic ran four of these mutations against the full `./build/test`: the `dl` rename,
`Sum` over the indented form, the field swap and the indent change. All four passed green.

**Golden caveats.**
- **Key sets may vary on amd64 (inferred).** The `/why`, `/sweep`, `/tune`, `/counterfactual`, `/calibrate`,
  `/coverage` and `/train` cases pin only key sets, but optional keys such as `flips` appear according to float
  scores. A rare amd64 difference could change a set. CI confirms on push. The eight exact-byte cases use a
  dyadic model and do not depend on float rounding.
- **Two replies pin standard-library wording:** `json: unknown field "bogus"` and `no such file or directory`.
- **`.gitignore` ignores `testdata/`.** It has since the first commit, which also keeps fuzz crash inputs
  local. The fixtures are force-added, and new files there need `git add -f`.

## Merge or pin

- **`encodeBound` vs `serve.Num`: keep apart.** Both write ±Inf as strings, but they differ on NaN: a bound is
  never NaN, while the wire writes `null`. One is a persisted format and the other a wire format, they sit in
  different packages, and merging them needs exported API. Each is pinned (`TestModelFileGolden`; `Num` by
  pkg/serve/why_test.go's exact-bytes check).
- **`Sum`, `RowHash` and `DataHash`: keep.** All are SHA-256 over different inputs under different names; no
  name collision.
- **`coverOf`: not a format for reading old files.** It rounds covers to 6 significant digits and only shapes
  new fits; old files keep their covers. Changing it moves new model hashes, as A6-8 records for the sigmoid.
- **Deferred to A6 by A1:**
  - The 2026-12-06 `num_feature` bound (A1-9) is A6-5, fixed.
  - D6 (A1-29, A1-30) is A6-3, A6-4 and A6-6, fixed.
  - The `Load` depth cap is held as D9.
  - From the 2026-12-07 A1: A1-74 is fixed (7977fad). A1-72, the cost of a crafted model's sweep, is a threat
    question and goes to this run's A3, as the hostile-file position.

## Findings

| ID | title | sev | verdict | disposition | anchor |
|---|---|---|---|---|---|
| A6-1 | no test pinned the model file, the hash input, the row fingerprints or the wire formats | HIGH | CONFIRMED (the `sketchSize` part as filed was wrong: one walkthrough line caught it by accident) | goldens db1a408, 35a827a, 784d630, 2689d3f | model.go, provenance.go, pkg/serve, pkg/mcp |
| A6-3 | `Load` ignored everything after the first JSON value | MEDIUM | CONFIRMED | fixed 948ce89 | model.go Load |
| A6-6 | `SHAP`/`Explain` returned NaN or Inf for a file `Load` accepts; `/why` answered 500 | MEDIUM | CONFIRMED | fixed f23ff40 (`ErrNonFinite`; `/why` now notes it, checked through the handler); a Regression model whose prediction is itself non-finite answered 500 `json: unsupported value`: owner decision D11, fixed f0722c5 (an error naming the model's hash and the row, on `/predict`, `/why`, `/sweep`) | shap.go, why.go |
| A6-2 | a `Load` depth cap of 64 would refuse deep trees v0.1.0 to v0.5.0 wrote | LOW | CONFIRMED (the premise: v0.5.0 writes them, HEAD loads them) | owner decision D9: no depth cap | model.go validate |
| A6-4 | a file with `version` missing, null, 0 or negative loaded | LOW | CONFIRMED | fixed a63b212 (`Load` refuses; `Save` refuses to write one), docs 730c9a9 | model.go |
| A6-5 | a 300-byte file with `num_feature` 2^62 loaded, then `Importance` panicked | LOW | CONFIRMED (MEDIUM as filed; no remote route plants a file) | fixed ca04744: bound 2^24, also in `Fit` | model.go, boost.go |
| A6-9 | MCP framing moved from a JSON value stream (0.5.0) to one message per line (0.6.0, D5); the release notes do not say so | LOW | CONFIRMED | owner decision: the sentence added to the published v0.6.0 notes | pkg/mcp |
| A6-10 | `/predict`, `/why`, `/tune`, `/sweep`, `/coverage` replies carry no model hash, and other requests can swap the model | LOW | CONFIRMED | fixed 55bc562 (D10) | pkg/serve |
| A6-11 | phishing README step 10 quoted the v0.5.0 model hash | LOW | CONFIRMED | fixed e5dc28f | example/data/phishing/README.md |
| A6-12 | no test checked any README hash | LOW | CONFIRMED | fixed 3337713 (data hashes pinned; step 10 must equal step 5) | app/grove/datasets_test.go |
| A6-15 | MCP `grove_train` typed `groups` as numbers; the server decodes integers | LOW | CONFIRMED | fixed 1a00796 | pkg/mcp/mcp.go |
| A6-16 | the userguide did not state `predict`'s CSV precision | LOW | CONFIRMED | fixed 594823f | docs/userguide.md |
| A6-18 | a `/train` or `/calibrate` whose save fails drops the new model's hash from the 500 body | LOW | CONFIRMED | fixed 55bc562 (D10) | pkg/serve |
| A6-19 | importance shares over 100% from negative gains a released `Fit` wrote | LOW | CONFIRMED | is A1-74, fixed 7977fad | pkg/viz/model.go |
| A6-20 | a v0.1.0 reader drops `dl` from a v0.1.1+ file and routes missing values the other way | LOW | CONFIRMED | historical; not fixable at HEAD | — |
| A6-14 | `tune` prints the margin to 6 significant digits; pasting it back can move a row | LOW | PLAUSIBLE | not applied: needs two scores of different classes within about 1e-6 relative, not reached from the CLI | app/grove/why.go |
| A6-7 | only Monotone and weights raise `version`; other new fields rely on the hash | LOW | DELIBERATE | the hash-covers-new-fields rule is written down; `TestModelFieldsPinned` now fails on any field change | model.go |
| A6-8 | a v0.6.0 Binary fit differs in bits and hash from v0.5.0 | LOW | DELIBERATE | the sigmoid fix c54f4e4, in the release notes | — |
| A6-17 | `"current"` is an index in a `/sweep` reply and a boolean in an error body | LOW | DELIBERATE | both shipped and documented; renaming either breaks the wire | pkg/serve |

**Fix notes.**
- **Every behaviour fix has a test that failed first.**
  - A6-3: ten refused tails loaded on the old code; whitespace, `\r\n` and a file without a final newline
    still load.
  - A6-4: the four version cases, plus a version-0 `Save` that wrote 216 bytes.
  - A6-5: the 2^62 file loaded and `Importance` panicked with `makeslice: len out of range`; the old `Fit` took
    11.6 s on 2^24 features.
  - A6-6: four crafted models, where `SHAP` returned NaN or Inf in all four and `Explain` in three.
  - A6-15: the schema test.
- **A6-5's bound is 2^24, not the 2^20 first proposed.** A `/train` body can carry about 4M features, so 2^20
  would refuse files a `Fit` wrote. At 2^24 a request needs at least 2^25 bytes, over the 32 MiB cap.
- **`ErrNoCover`'s text no longer says "saved by an older version".** A zero cover in a current file is not
  that.
- **The fuzz seeds in `FuzzLoadPredict` lacked `objective`.** `Load` had always refused them, so they were never
  valid seeds; they now carry `version` and `objective`.

## Refuted

- **A6-13:** 403, 404 and 405 replies are text/plain, not JSON. True, but no doc promises a JSON body for them.

## Coverage

| Artifact | Lens | Checks |
|---|---|---|
| model file, `Sum`, Range bounds, fields | MF | reader-by-writer matrix from the tags' own code; field list by reflection; mutation runs |
| `RowHash`, sketch, `DataHash`, `Overlap` | MF, FW | function bodies compared across tags; an old sketch's `Overlap` |
| HTTP and MCP wire | FW | v0.5.0 vs HEAD tool lists (identical); reply shapes; framing |
| CLI output | FW | `predict` CSV precision; README hash lines |

- **Unverified candidates:** none; 3 single skeptics and 3 batch skeptics covered all 20.
- **Not done:**
  - amd64. Rosetta is not CI amd64; CI confirms the goldens on push.
  - Old releases' HTTP clients against HEAD's server were not run; the wire comparison is by reading and by
    HEAD's replies.
- **Process notes:**
  - Orchestrated from the session that ran the 2026-12-07 A1, at the owner's request (conventions §9 asks for
    a fresh session per wave).
  - One fixer extracted old tag trees into the top of `/private/tmp` instead of its scratch folder. It removed
    every extracted path after checking that each was from the archive, and nothing else was found there.
