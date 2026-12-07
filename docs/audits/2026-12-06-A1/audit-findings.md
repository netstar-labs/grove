# A1 torture chamber: grove

| | |
|---|---|
| Tree | ce8b011 (scope: full) · fixes on `audit/2026-12-06-w1`; owner holds D1 to D7 applied on `audit/2026-12-06-w2` (see [Wave 2](#wave-2)) |
| Tier · budget | L · 8 lenses / 50 skeptics / 6 h allowed · 6 lenses / 27 skeptics / about 55 min used |
| Model | Opus 5.5 for orchestration · Sonnet for lenses, skeptics and fixers |
| Result | 67 findings: 51 confirmed, 4 plausible, 6 deliberate, 6 refuted. 37 commits: 14 doc fixes, 16 behaviour-fix commits for 15 findings (each with a test that failed first), 7 bit-identical simplifications. 7 owner holds (decisions.md), including one advisory. Full gate green on the wave-1 tip (gofmt, vet, staticcheck 2026.2.2, deadcode, build, race, tidy, govulncheck v1.9.0: no vulnerabilities, 8 fuzz targets × 30 s, `./build/test`). |

**Top line.**
- **What held.** No confirmed finding is HIGH or CRITICAL. The core algorithms survived direct attack:
  - SHAP matched brute force on 60k models, and counterfactuals matched exhaustive search on 350k.
  - Sweep and the hash grid were bit-stable under every simplification.
  - `-race` stress found no data race.
- **What broke.** Most of the damage was at the edges:
  - **The CLI** silently trained or scored the wrong thing on ordinary malformed input. A BOM, a repeated header, padded or blank labels, and stray arguments are all now refused or fixed.
  - **`SaveFile`** could destroy the previous model on a failed write. It is now atomic.
  - **A fit on huge labels** returned a constant model with no error. It now returns the documented overflow error.
  - **The docs** carried 13 drifts. All are fixed.
- **What is open.** At ce8b011 the HTTP and MCP connectors had no per-request work bounds and no request-origin checks: seven findings, held for the owner as D1 in [decisions.md](decisions.md). Wave 2 fixed them on `audit/2026-12-06-w2`; wave 2 and wave 3 fixed the four further gaps its skeptic found. The detail is in a private security advisory, not in this file.
- **Carry-forward.** The 2025 record refuted "MaxDepth uncapped → stack overflow" for a single feature. A1-3 shows that trees over many distinct features do reach depth n-1, and that the cost lands on SHAP and counterfactuals rather than the stack.

## Findings

Severity is the skeptic-checked value. Lens IDs (AB-n, Cn-n, D-n) are those named in the commit messages.

| ID | lens | title | sev | verdict | disposition | anchor |
|---|---|---|---|---|---|---|
| A1-1 | C1, C4 | connector resource bound | MEDIUM | CONFIRMED | held D1 · see advisory | pkg/serve |
| A1-2 | C4 | connector resource bound | MEDIUM | CONFIRMED | held D1 · see advisory | pkg/serve |
| A1-3 | C1, C2 | connector resource bound | MEDIUM | CONFIRMED | held D1 · see advisory | shap.go, counterfactual.go |
| A1-4 | C2 | connector resource bound | LOW | CONFIRMED | held D1 · see advisory | counterfactual.go |
| A1-5 | C1, C3, C4 | `SaveFile` truncated the old model before encoding; a failed save destroyed it | MEDIUM | CONFIRMED | fixed 3b17d4d, edb26e3 | model.go SaveFile |
| A1-6 | C1, C4 | `/predict` scores a short row as P = 0.5 with 200 | — | DELIBERATE | documented in userguide (400 row) and the Predict comment; `assess` flags it | pkg/serve/serve.go Predict |
| A1-7 | C3, C4 | `serve -unix` removed any file at the path, or took over a live socket | LOW | CONFIRMED | fixed 4791cec | app/grove/main.go listenUnix |
| A1-8 | AB, D | Binary class rules `raw >= 0` and `P >= 0.5` disagree within about 2e-16 below 0 | LOW | CONFIRMED | false comment fixed a7406ca · rule held D2 | model.go PredictClass |
| A1-9 | C1, C4 | `/why` divided by zero on a model with num_feature 0 · size bound | MEDIUM | CONFIRMED | zero fixed 4281653 · bound held D1 · see advisory | pkg/serve/why.go, model.go validate |
| A1-10 | C3 | a repeated CSV header name scored the wrong column, exit 0 | MEDIUM | CONFIRMED | fixed 54dc1f6 | app/grove/helpers.go readCSV |
| A1-11 | C3 | `predict` dropped the final flush error: lost output, exit 0 | MEDIUM | CONFIRMED | fixed 9f5b9f9 | app/grove/main.go predict |
| A1-12 | C3 | `eval` on a regression model printed classification metrics | LOW | CONFIRMED | fixed 63df9d7 | app/grove/main.go eval |
| A1-13 | C3 | `eval` counted labels outside the model's classes in n only | MEDIUM | CONFIRMED | fixed 94b727d | app/grove/main.go eval |
| A1-14 | D | userguide's serve example bound all interfaces with no auth note | MEDIUM | CONFIRMED | fixed 9cdd3ca | docs/userguide.md Connectors |
| A1-15 | C1 | regression labels ≥ about 1e180 gave a constant model and no error | LOW | CONFIRMED | fixed b8da174 | tree.go grow |
| A1-16 | C3 | a UTF-8 BOM renamed the first header cell (a `source` id became a feature) | MEDIUM | CONFIRMED | fixed 78ca496 | app/grove/helpers.go readCSV |
| A1-17 | C3 | a stray word ended flag parsing silently (`-assess false` stayed on) | MEDIUM | CONFIRMED | fixed d16df9a | app/grove/helpers.go parseFlags |
| A1-18 | C3 | `train` hyperparameters out of range were silently replaced by defaults | LOW | CONFIRMED | fixed 5c43e11 | app/grove/main.go train |
| A1-19 | C3 | label cells untrimmed: "neg " and "" became classes | MEDIUM | CONFIRMED | fixed de2eeb7 | app/grove/helpers.go trimLabels |
| A1-20 | C3 | `counterfactual -target` stopped the batch at a row already in that class | LOW | CONFIRMED | fixed 087394c | app/grove/counterfactual.go |
| A1-21 | C3 | `predict` takes no cut | — | DELIBERATE | documented in the phishing README; userguide gap fixed 6c97201 | app/grove/main.go predict |
| A1-22 | C4 | swap-then-save on `/train` · I/O errors are 400 · paths in error bodies | LOW | DELIBERATE (main) · CONFIRMED (rest) | "current but not saved" is documented; rest held D3 | pkg/serve/serve.go |
| A1-23 | C4 | unknown JSON fields and trailing data accepted; MCP `params` schema empty | LOW | CONFIRMED | unknown fields documented; held D4 | pkg/serve/serve.go decode |
| A1-24 | C4 | MCP session ends on a malformed or batch frame | LOW | CONFIRMED | held D5 | pkg/mcp/mcp.go Serve |
| A1-25 | C4 | connector hardening | LOW | CONFIRMED | held D1 · see advisory | app/grove/main.go serve |
| A1-26 | C4 | connector hardening | MEDIUM | CONFIRMED | held D1 · see advisory | pkg/serve |
| A1-27 | C1 (C1-8) | a negative `Gamma` admits zero-gain splits (10 → 610 nodes) | LOW | CONFIRMED | fixed wave 3 · 1cff409 | grove.go fill |
| A1-28 | C1 (C1-10) | n < 4 ignores `EarlyStop` and FitGrouped's group check | LOW | CONFIRMED | fixed wave 3 · f6b798e | boost.go |
| A1-29 | C1 (C1-11) | `Load` accepts trailing bytes and version ≤ 0 | LOW | CONFIRMED | held D6 | model.go Load |
| A1-30 | C2 (C2-4) | crafted covers make SHAP NaN with no error | LOW | CONFIRMED | held D6 | why.go expected |
| A1-31 | C2 (C2-5) | `TuneCut` on one-class labels returns an extreme cut | LOW | CONFIRMED | held D7 | tune.go |
| A1-32 | C2 (C2-6) | a counterfactual whose cost overflows is an error, not a skip | — | DELIBERATE | docs/why.md and a test | counterfactual.go |
| A1-33 | C2 (C2-7) | `Complete` is false when the budget equals the work exactly | LOW | CONFIRMED | fixed wave 3 · 1de05db | counterfactual.go reaches |
| A1-34 | C2 (C2-8) | Flips re-scores the whole ensemble per threshold | LOW | PLAUSIBLE | fixed wave 3 · 76323fe (bit-identical) | why.go Sweep |
| A1-35 | C2 (C2-9) | `TuneCut` top-interval margin for \|raw\| ≥ 2^53 | fixed wave 3 · 9673cc2 | CONFIRMED | issue drafted (unreachable from Fit) | tune.go |
| A1-36 | C3 (C3-13) | `calibrate` on training rows warns and continues | — | DELIBERATE | userguide says it warns | app/grove/conformal.go |
| A1-37 | C3 (C3-14) | CSV error line numbers are off after blank or multi-line records | LOW | CONFIRMED | fixed wave 3 · b4a8b9a | app/grove (i+2) |
| A1-38 | C3 (C3-15) | an `-ignore` name that matches nothing is not reported | LOW | PLAUSIBLE | fixed wave 3 · 89f41d2 | app/grove/helpers.go columns |
| A1-39 | C4 (C4-9) | MCP replied to notifications | LOW | CONFIRMED | fixed b4bf72a | pkg/mcp/mcp.go |
| A1-40 | C4 (C4-13) | `/train` accepted feature_names and classes that do not fit the model | LOW | CONFIRMED | fixed 0e773da | pkg/serve/serve.go checkNames |
| A1-41 | C4 (C4-15) | model names: Windows device names, case-folding filesystems | LOW | PLAUSIBLE | fixed wave 3 · d6e406b | pkg/serve/serve.go path |
| A1-42 | D (D-2) | `conformal` needs 0.3.0, docs said 0.2.0 | LOW | CONFIRMED | fixed ab95da9 | userguide, architecture |
| A1-43 | D (D-3) | bins are quantiles of distinct values, docs said of the data | LOW | CONFIRMED | fixed f1c9ef9 | architecture |
| A1-44 | D (D-4) | "the format version stays 1" contradicted version 2 | LOW | CONFIRMED | fixed 6f24f8d | userguide |
| A1-45 | D (D-5) | re-saving a 0.5.0 file keeps version 1 | — | REFUTED | see refuted list | |
| A1-46 | D (D-6) | conformal `Mode` "default everywhere" | LOW | CONFIRMED | fixed 949433f | why.md |
| A1-47 | D (D-7) | "a saved model predicts the same everywhere" | — | REFUTED | see refuted list | |
| A1-48 | D (D-8) | `Predict` comment said "calibrated" | LOW | CONFIRMED | fixed ddcfc65 | model.go |
| A1-49 | D (D-10) | `Params` comment said the zero value is not valid | LOW | CONFIRMED | fixed 10ff09a | grove.go |
| A1-50 | D (D-11) | Rounds, NumClass, bins and body-size limits undocumented | LOW | CONFIRMED | fixed 0aa2cf8 | userguide, mcp.go |
| A1-51 | D (D-12) | model-name rule stated as "no path separators" only | LOW | CONFIRMED | fixed 087fcfa | userguide, howto |
| A1-52 | D (D-13) | wire types that refuse a null element not all listed | LOW | CONFIRMED | fixed e3530f8 | architecture |
| A1-53 | D (D-14) | README diagram field names, partial finite check | LOW | CONFIRMED | fixed f75d48c | README, architecture |
| A1-54 | D (D-15) | "an infinite value gets its own bin" omitted the -Inf exception | LOW | CONFIRMED | fixed fa78d89 | architecture |
| A1-55 | AB (AB-2) | Sweep: dead `probe` (SA4006), `usesF`, duplicated block | LOW | CONFIRMED | fixed 37ba8c4 | why.go Sweep |
| A1-56 | AB (AB-3) | `node.left` helper | LOW | PLAUSIBLE | not applied: 2 lines saved, a fifth site stays | tree.go |
| A1-57 | AB (AB-4) | shared Explain/SHAP tail | — | REFUTED | see refuted list | |
| A1-58 | AB (AB-5) | merge `baseScores` / `weightedBaseScores` | LOW | CONFIRMED | fixed d865d80 | boost.go |
| A1-59 | AB (AB-6) | `leafValue` duplicated the clamped leaf expression | LOW | CONFIRMED | fixed 67b20ca | tree.go grow |
| A1-60 | AB (AB-7) | bestSplit accept-if-better step written three times | LOW | CONFIRMED | fixed be39e79 | tree.go bestSplit |
| A1-61 | AB (AB-8) | `post`'s error-code parameter was always 400 | LOW | CONFIRMED | fixed 8654eed | pkg/serve/serve.go |
| A1-62 | AB (AB-9) | one `ClassAt` for four class decisions | — | REFUTED | see refuted list | |
| A1-63 | AB (AB-10) | eval `pIdx` fast path | — | REFUTED | see refuted list (its bug fixed in wave 3 · 6c8c2f8) | |
| A1-64 | AB (AB-11) | CLI: unused argument, copy of featName, loadModel forward | LOW | CONFIRMED | fixed 9979f34 | app/grove |
| A1-65 | AB (AB-12) | three identical `ratio` helpers | — | REFUTED | see refuted list | |
| A1-66 | AB (AB-13) | impossible guards | LOW | CONFIRMED (one of three) | fixed 0705dac | tree.go |
| A1-67 | AB (AB-14) | exported API with no in-repo caller | — | DELIBERATE | documented public API (`PredictChecked`, `PredictBatch`, `FitGrouped`) | why.go, boost.go |

## CONFIRMED HIGH and CRITICAL

None. The connector findings held in D1 (A1-1, A1-2, A1-3, A1-26) were filed HIGH and confirmed at MEDIUM. The
defaults are loopback-only, and the docs say the server has no authentication. Their reproductions are in the
advisory.

## Fix notes

- **Every behaviour fix ships a regression test that failed on ce8b011.** The fixer ran the test first and
  recorded the failure.
- **Simplifications are bit-identical.** Each simplification commit was checked against two hash grids: 180
  training configs, and 138 configs covering weights, monotone constraints, SHAP, Explain and Sweep. Every hash
  was the same before and after.
- **The behaviour fixes do not move model bytes.** The A1-5 and A1-15 commits left the 180-config grid
  identical to ce8b011.
- **A1-5 needed a follow-up.** The fixer's atomic save created new files 0644 whatever the umask. edb26e3
  restores `os.Create`'s 0666 less the umask; for example, under umask 077 a new file is 0600 again.
- **A1-20 reads the row's class through public API.** It calls `Counterfactuals` a second time with no target
  and `MaxEval` 1, rather than through a new export.

## Wave 2

The owner approved all seven holds (answers in [decisions.md](decisions.md#owner-answers-2026-12-06)). Wave 2
applied them on `audit/2026-12-06-w2`, stacked on wave 1: 21 commits, 18 of them fixes, each behaviour fix with
a test that failed before it.

- **D1, connector hardening:** cross-site requests refused, a Host allow-list on a loopback bind, header and
  idle timeouts, 413 for an oversize body, `Fit` refuses `MaxDepth` above 64, counterfactual pairs built only
  as the search needs them, and per-request work limits.
  - The fixer's first limits capped size, not cost: a `/predict` at the caps ran about 50 s and a `/train`
    over 3 min. 2cf0ebc bounds rows × features × trees × depth for `/train` and rows × trees × depth for
    `/predict`, from measured run time.
  - One skeptic attacked the D1 diff. The cross-site and Host checks held. It found four gaps: two are fixed
    (e91d971: `/tune`, `/calibrate` and `/coverage` take the `/predict` limits; 3c219ee: the `/train` cost
    limit is sized for the slowest fit shape, re-measured at 13.4 ns per unit), one is fixed in part (32f30df:
    an idle timeout; its other half is open for A3), and the owner decided the fourth (ec5dc31: a request body
    and an MCP line are capped at 32 MiB, down from 256, which bounds one request's decode memory). See the
    advisory.
  - Charging counterfactual pair work to `MaxEval` was tried and dropped; see decisions.md.
- **D2:** every Binary class decision uses `raw >= 0`, including `/predict`.
- **D3:** a disk failure is a 500, a swap whose save fails says `"current": true`, and errors name the model,
  not its path.
- **D4:** HTTP and MCP refuse unknown fields and trailing data, and the MCP schema lists the `params` fields.
- **D5:** MCP reads one message per line, answers -32700 or -32600 for a bad one, and keeps the session.
- **D6:** moved to A6, with A1-9's `num_feature` bound and a `Load` depth cap.
- **D7:** `TuneCut` returns an error on one-class labels.
- **Merge of `main` (480bee2).** `main` gained viz (28 commits) after this audit's tree. The merge resolves
  `why.go` and two docs, fixes a build break (`loadModel` was removed in wave 1), gives `grove viz` the
  stray-argument check every other command has, and regenerates the viz example pages. The sigmoid fix from
  the follow-ups (c54f4e4) moves Binary fits by an ulp, so the phishing example's model hash changed. Every
  number printed in the six walkthroughs is unchanged.
- **Gate:** the full §7 gate and `./build/test` were green three times: on 480bee2 (the merge), on 32f30df
  (after the skeptic fixes) and on f250087 (after the 32 MiB cap; only this record changes after it). Every
  step exited 0, with Go 1.27.4 on darwin/arm64; amd64 floats are confirmed by CI on push.

## Wave 3

The owner asked for the advisory's last open item and the drafted issues to be fixed, and the audit merged.
Eleven commits on `audit/2026-12-06-w2`, each behaviour fix with a test that failed before it:

- **Advisory (2eb1fea).** A request body now has a minute to arrive (a 408 after that), and the deadline is
  lifted once it is read, so the work has none. A refused body closes the connection: net/http otherwise
  drained up to 256 KB of the rest before replying, with no deadline, which left the same hold open behind a
  bad first byte. Every gap the wave-2 skeptic found is now fixed. The draft advisory is on GitHub.
- **Drafted issues.** All eight open rows of [issues.md](issues.md) are fixed: A1-27 and A1-28 (`Fit` refuses
  a negative `Gamma`, and `EarlyStop` on fewer than 4 rows), A1-33 (`Complete` at a budget equal to the
  work, the cap kept), A1-34 (Sweep and Flips re-walk only the trees that split on the feature: about 2.5 to
  3 times faster, bit-identical), A1-35 (TuneCut's top margin at or above 2^53), A1-37 (CSV errors name the
  file line), A1-38 (an unknown `-ignore` name and a negative `-earlystop` are refused; `-seed 0` is
  documented as the default, as the library already treats it), the duplicate-class `eval` bug found under
  A1-63, and A1-41 (Windows device names and case-only clashes in a model name are refused).
- **Found while fixing (fe8aa3c).** TuneCut's middle-interval margin overflowed to +Inf when the interval is
  wider than MaxFloat64. It now halves first, as the binning midpoint does.
- **Left as they are.** The `row N` in why, sweep, counterfactual and viz errors counts data rows, as `-row`
  does, not file lines. `tune`, `calibrate` and `coverage` map a repeated class name to its first index; only
  `eval` refuses one, and `/train` refuses repeats.
- **Checks:** the 318-config hash grid is identical to the wave-2 tip after every commit, and the full gate ran
  on fe8aa3c.

## Deferred to A6 (formats)

- A1-9's `num_feature` bound and D6 (A1-29, A1-30). Each makes `Load` refuse files it accepts today.
- `Load` refusing trees deeper than 64, matching `Fit`, for crafted files.

## Deliberate non-changes

- A1-6, A1-21, A1-32 and A1-36 are documented behaviour; see the table.
- A1-22 (main claim): "the new model is current but was not saved" is documented in the userguide.
- A1-56: not applied, because the gain is two lines.
- A1-67: documented public API stays.

## Refuted

- A1-45 (D-5): the docs describe what a fit writes and already say a 0.5.0 version-1 file loads. Re-saving one is not a doc claim.
- A1-47 (D-7): no evidence that a saved model's predictions differ across CPUs. The raw score is an add-only sum, and the measured arm64/amd64 runs agreed.
- A1-57 (AB-4): behaviour-preserving, but not smaller (−2 lines, two new helpers).
- A1-62 (AB-9): the four decisions take different inputs. Merging needs new exported API, and could move multiclass tie-breaking.
- A1-63 (AB-10): not behaviour-preserving when `Classes` holds duplicate names. The current output is itself wrong there; an issue is drafted.
- A1-65 (AB-12): the helpers sit in three packages. Merging needs new exported API for five lines.
- Two parts of A1-66 (AB-13): the empty-slice guards are cheap insurance on unexported helpers.

## deadcode.txt

[deadcode.txt](deadcode.txt): `deadcode -test ./...` prints nothing. `deadcode ./...` lists one function,
`FitGrouped`, which is documented public API called only from tests; it is kept (A1-67). An empty `-test` run
does not prove there are no unused exported methods: deadcode treats exported methods of types that reach
`encoding/json` as live. `PredictChecked` has no in-repo caller and is documented API.

## Coverage

All four shards were read by every lens that applies to them:
- library train and format;
- library explain;
- CLI and examples;
- serve and MCP.

| shard | A+B least-code | C correctness | D docs |
|---|---|---|---|
| lib train/format | read | read (C1) | read |
| lib explain | read | read (C2) | read |
| CLI + examples | read | read (C3) | read |
| serve + mcp | read | read (C4) | read |

- **Unverified candidates:** none. Every candidate got a skeptic: 15 single skeptics for 26 merged findings, and
  6 batch skeptics for 41 items.
- **Gate:** see the result line. The gate ran on the wave branch tip, with Go 1.27.4 on darwin/arm64.
  - The fuzz total was within the 10-minute budget.
  - FuzzServe runs only a few thousand executions per 30 s, with long stalls. ce8b011 does the same: 4236 in
    15 s there, against 2102 on the tip on a shared machine. So this predates the run.
- **Not done:**
  - viz (f4ea8fb..51ab51f on `main`, about 3.4k lines of Go outside tests) postdates this tree and was not
    audited. Wave 2 merged it; NEXT.md puts a diff-scoped A1 on it first.
  - A real browser was not run against A1-26.
  - Neither A1-24 nor the A1-4 scale was run through the MCP transport.
  - amd64 float checks ran under Rosetta, which is not CI amd64. CI confirms them on push.
- **Process notes:**
  - This run was orchestrated from the session that built 0.5.0 and the follow-up fixes. Lenses, skeptics and
    fixers were fresh agents.
  - Partway through phase 1, the main checkout switched to another branch. The lens that read it re-ran every
    experiment on a clean export of ce8b011. All skeptics used that export.
