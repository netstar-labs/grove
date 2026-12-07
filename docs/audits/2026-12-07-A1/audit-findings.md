# A1 torture chamber (diff-scoped): grove

| | |
|---|---|
| Tree | 9bb7be7 (scope: diff f4ea8fb..51ab51f as merged at 9bb7be7: the 28 commits `main` gained after the [2026-12-06 A1](../2026-12-06-A1/audit-findings.md) snapshot ce8b011, released in v0.6.0) · fixes on `audit/2026-12-07-w1` |
| Tier · budget | L · diff-scoped A1 under the "any other pass" row: 4 lenses / 25 skeptics / 4.5 h allowed · 4 lenses / 7 skeptics / about 45 min used |
| Model | Opus 5.5 for orchestration · Sonnet for lenses, skeptics and fixers |
| Result | 28 candidates: 23 confirmed (all LOW), 1 plausible, 1 deliberate, 3 refuted. 25 commits: 4 behaviour fixes and 2 CLI fixes, each with a test that failed first (one granted exception, A1-68); 7 byte-identical simplifications; 12 doc and test commits. 1 owner hold (D8). Full gate green on d2aef00 (gofmt, vet, staticcheck 2026.2.2, deadcode, build, race, tidy, govulncheck v1.9.0: no vulnerabilities, 8 fuzz targets × 30 s, `./build/test`); byte oracle identical to the pre-fix tree. A1-74 (7977fad) came after: viz tests and the byte oracle pass on it; the A6 gate covers it. |

IDs continue from the 2026-12-06 record (A1-1 to A1-67), so they stay unique across the A1 records.

**Top line.**
- **What held.**
  - **HTML escaping.** Every value from a model file or a CSV reaches a page escaped. A model and CSV with
    script and markup payloads in every name and cell rendered pages whose only tags are the expected set.
  - **Partial dependence is exact.** It matched brute force on 600 random models and on trained Binary,
    Multiclass, Regression, weighted and monotone fits, at every threshold and one ulp either side. The one
    exception is the merge tolerance at very large output scale (A1-71).
  - **The merge points are bit-identical.** `thresholds()`, the merged `Sweep`/`Flips` and
    `rowLabel`/`verdict` were checked on about 248k probes against a brute-force re-walk.
  - **No viz code is reachable from `grove serve` or `grove mcp`.**
- **What broke.** All of it is local and LOW:
  - **A1-69:** an axis of distinct values a few ulps apart at 1e16 or above made `grove viz` loop and grow
    memory without bound. A model trained by `grove train` on such a column reached it.
  - **A1-73:** an axis near ±1e308 wrote `NaN` into SVG coordinates.
  - **A1-74:** a model file from grove 0.5.0 or earlier with negative split gains drew importance shares over
    100%. It was refuted at first as hand-built only; the A6 pass showed a released `Fit` wrote them.
  - **A1-68:** `-o` was the only non-atomic file write in the CLI.
  - **A1-75:** some flags were ignored without a word.
  - **A1-71, A1-77 to A1-84:** ten doc and comment drifts.
- **What is open.** D8 (should every CLI command refuse to write over its own input file?). The importance
  and Shapley bar axis (`rankedBars`) was not given A1-73's overflow refusal; no input reaching it was found.

## Findings

Severity is the skeptic-checked value. Lens IDs: CL (library), CV (viz), AB (least-code), D (docs).

| ID | lens | title | sev | verdict | disposition | anchor |
|---|---|---|---|---|---|---|
| A1-68 | CV-1 | `viz -o` wrote the page in place, not atomically; it also overwrites its own `-model`/`-in` | LOW | CONFIRMED | atomic write fixed 59f85b1 · same-file refusal held D8 | app/grove/viz.go writePage |
| A1-69 | CV-2 | `ticks` never ended on an axis at 1e16+ spanning a few ulps: unbounded memory | LOW | CONFIRMED | fixed 5287a3e | pkg/viz/viz.go ticks |
| A1-70 | D-1 | viz guide misquotes the url_length dependence | LOW | CONFIRMED (residue) | url_length numbers refuted (they are right); `ip_count` 0.11 → 0.10 fixed 8dae432 | docs/viz/README.md |
| A1-71 | CL-1, D-6 | `PartialDependence` merge tolerance is relative, documented as absolute | LOW | CONFIRMED | doc fixed ffc4ef4 (code kept: the relative form matches summation rounding) | pdp.go sameMeans |
| A1-72 | CL-2 | `Sweep`/`Flips` cost is thresholds × trees on a crafted model, outside the `/why` limit | — | REFUTED | see refuted list; crafted files go to A6 | why.go Sweep |
| A1-73 | CV-3 | an axis near ±1e308 wrote `NaN` coordinates | LOW | CONFIRMED | fixed bef8164 | pkg/viz domain padding |
| A1-74 | CV-4 | importance shares over 100% with a negative gain | LOW | CONFIRMED | refuted, then re-opened by A6: grove 0.1.0–0.5.0 accepted a negative `Gamma` and wrote negative gains; fixed 7977fad (also `SplitMap`, `ShapImportance`) | pkg/viz/model.go Importance |
| A1-75 | CV-5 | `-rows`/`-dependence` ignored on a row page; `-feature ","` drew no sweep; a tree-less model gave "round -1" | LOW | CONFIRMED | fixed 83c7163, doc d2aef00 | app/grove/viz.go |
| A1-76 | CV-6 | the model page can take 40 s on a large model | — | REFUTED | see refuted list | app/grove/viz.go vizModel |
| A1-77 | D-10 | `-row 0` draws the model page; the help did not say so | LOW | CONFIRMED | help fixed 3a4688e; behaviour kept (same convention as `why`) | app/grove/viz.go |
| A1-78 | D-2 | sensors example called "150 trees" (450) | LOW | CONFIRMED | fixed f6cb4b7 | docs/viz/README.md |
| A1-79 | D-3 | `-top` help and docs omit that it folds the Shapley chart | LOW | CONFIRMED | fixed c563731 | app/grove/viz.go, docs |
| A1-80 | D-4 | use-case comparison table stale after the model page | LOW | CONFIRMED | fixed 47fd8ad | docs/usecases.md |
| A1-81 | D-5 | page size figure names no model depth (46 KB is depth 6; the walkthrough's depth 3 is 39 KB) | LOW | CONFIRMED | fixed 429285b | docs/userguide.md |
| A1-82 | D-7 | architecture says the `TreePath` threshold test covers all objectives; it covered Binary | LOW | CONFIRMED | test extended 6024f89 (passes: no defect) | trees_test.go |
| A1-83 | D-8 | hover text claimed the mean over a column's span | LOW | CONFIRMED | fixed 4d34a8e | docs/viz/README.md |
| A1-84 | D-9 | stale `Section` comment; package usage line shows one viz form | LOW | CONFIRMED | fixed af6fb61, 1367de1 | pkg/viz/viz.go, app/grove/main.go |
| A1-85 | AB-1 | partition-and-rank written three times in pkg/viz | LOW | CONFIRMED | merged 12ee5bc (the fourth copy is in `package main`; merging it needs exported API) | pkg/viz |
| A1-86 | AB-2 | repeated SVG fragments | LOW | CONFIRMED (part) | `clamp` and `slotOf` merged 5645d33; grid and band helpers PLAUSIBLE, not applied (no net saving) | pkg/viz sweep.go, dependence.go |
| A1-87 | AB-3 | `num`/`exact`/`cellText` repeat their NaN case; `exact`'s ±Inf branches are dead | LOW | CONFIRMED | merged 034c7e3 | pkg/viz/viz.go |
| A1-88 | AB-4 | `signedPlus` printed "+-0.0000" and "++Inf" | LOW | CONFIRMED | fixed 21ac238 | pkg/viz/viz.go |
| A1-89 | AB-5 | `PartialDependence` copied into a buffer it did not need | LOW | CONFIRMED | 396de90 | pdp.go |
| A1-90 | AB-6 | `SplitMap` inlined `featureName` | LOW | CONFIRMED | 0fe6c63 | pkg/viz/splits.go |
| A1-91 | AB-7 | score-scale strings built three times in the CLI | — | REFUTED | see refuted list | app/grove |
| A1-92 | AB-8 | a dead range test in `TreePath` | LOW | CONFIRMED (first half) | 2664222; the second guard kept for its message | pkg/viz/tree.go |
| A1-93 | AB-9 | three split-walking loops | LOW | CONFIRMED | merged 461b526 | pkg/viz |
| A1-94 | AB-10 | "names, then and N more" and the fold written twice | LOW | PLAUSIBLE | not applied (about 2 lines; the geometry constants agree by coincidence) | pkg/viz model.go, shapimp.go |
| A1-95 | AB-11 | five style nits | — | DELIBERATE | each current form is defensible; no commit | pkg/viz, app/grove/viz.go |

No finding is HIGH or CRITICAL, so there is no prose section.

**Fix notes.**
- **A1-68** is the one fix without a test that failed first (granted: atomicity needs a mid-write failure). Its tests pin the replace, no temp file left behind on success or failure, and the umask. `writeFileAtomic` repeats `SaveFile`'s temp-and-rename because sharing it would need exported API.
- **Simplifications** (A1-85 to A1-93) were each checked against a byte oracle that trains three models and renders 13 pages (Binary, Multiclass, Regression; row and model pages; `-tables`, `-margin`, `-class`, `-tree`, `-feature`, `-rows`, `-dependence`; `example/viz`): identical before and after, per commit and again on the wave tip. The repo's own staleness tests compare section headings only, not bytes.

## Refuted

- **A1-70** as filed: 0.096 and 0.429 are the values either side of the one jump at url_length 89.5, and 0.43 is the curve's max − min; the proposed correction was itself wrong. Only the ip_count rounding survived.
- **A1-72**: no route can place a crafted model in the server's directory (`/train` fits, `/save` writes the current model, `/load` takes an existing name), and a `Fit` model has at most 254 thresholds per feature. Recorded for A6.
- **A1-76**: the cost law and the `-rows` cap are documented; a 150-tree depth-8 model at 400 rows took 0.48 s, and the 40 s figure did not reproduce.
- **A1-91**: a `scaleOf` merge preserves output but adds more lines than it removes.

[deadcode.txt](deadcode.txt): nothing in the diff is dead. `deadcode -test ./...` prints nothing; `deadcode ./...`
lists only `FitGrouped` (A1-67, kept). `staticcheck -checks U1000` is clean over the viz packages.

## Coverage

| shard | C correctness | A+B least-code | D docs |
|---|---|---|---|
| `pdp.go`, `trees.go`, `why.go` refactor, `app/grove/why.go`, `counterfactual.go` merge point | read (CL) | read | read (doc comments) |
| `pkg/viz`, `app/grove/viz.go`, `example/viz` | read (CV) | read | read |
| docs the diff added or changed (ten files) | — | — | read (D), commands run |

- **Unverified candidates:** none. 3 single skeptics and 4 batch skeptics covered all 28.
- **Not done:**
  - No fuzz target covers `pkg/viz` or `PartialDependence`. The lenses' probes stand in for this run; a fuzz
    target belongs to L1.
  - `rankedBars` (importance and Shapley bars) has no overflow refusal like A1-73's.
  - The example pages' PNG images were not compared pixel by pixel.
  - amd64 not run (Rosetta is not CI amd64; CI confirms on push).
- **Process notes:**
  - Orchestrated from the session that ran the 2026-12-06 waves and merged viz, at the owner's request
    (conventions §9 asks for a fresh session). Lenses, skeptics and fixers were fresh agents.
  - Three fixers worked in parallel on disjoint files in their own worktrees; their 23 commits were
    cherry-picked onto the wave branch without conflict.
  - One fixer killed processes by a command-line pattern (`pkill -f`), which could have hit a sibling's test
    run. The full gate on the wave tip covers it.
