# Next wave

**Status:** ready. `audit/2026-12-06-w2` (waves 1 to 3, D1 to D7 as answered in
[2026-12-06-A1/decisions.md](2026-12-06-A1/decisions.md), and viz from `main`) is merged into `main` and
released as v0.6.0. Security advisory
[GHSA-96pg-j2gq-3j35](https://github.com/netstar-labs/grove/security/advisories/GHSA-96pg-j2gq-3j35) is
published, with 0.6.0 as the patched version.

**Repo:** github.com/netstar-labs/grove. It is public, stdlib-only, and uses `GOWORK=off`. CI is ubuntu amd64.
Gate: the conventions §7 list plus `./build/test`.

**Prompt for the next session.**

Start a fresh session, not the one that ran A1 or wave 2. Branch from `main` after the merge. Then:

1. **Run a diff-scoped A1 on everything `main` gained after the A1 snapshot** (f4ea8fb..51ab51f, 28 commits,
   about 3.6k lines outside tests, released in v0.6.0). The 2026-12-06 A1 read ce8b011 and did not cover it.
   - **Code:** `pkg/viz`, `app/grove/viz.go`, `pdp.go`, `trees.go` and `example/viz`.
   - **Refactors:** `thresholds()` in `why.go`, and `rowLabel` and `verdict` in `app/grove/why.go`. A read
     found no change in behaviour; confirm it.
   - **Merge points:** the wave-3 `Sweep`/`Flips` speed-up on top of `thresholds()`, the removed duplicate
     `rowLabel` in `counterfactual.go`, and viz moved to `parseFlags` and `grove.LoadFile`.
   - **Docs:** `docs/viz/README.md`, and what viz added to the user guide, architecture, howto, why,
     use cases, introduction, executive summary and README. The A1 documentation pass did not read them.
   - **Start with:**
     - `pkg/viz` builds HTML in strings and converts them to `template.HTML`. Check that every value from a
       model file or a CSV (feature names, class names, the `source` cell) is escaped on the way in. A
       sampled read found every one through `esc`; make it exhaustive.
     - `PartialDependence`, `TreeNodes` and `TreePath` on bad input (NaN, an out-of-range feature, round or
       class) and their cost on large inputs. None of them is reachable from `serve` or `mcp`.
     - The partial-dependence "exact" claim.
     - `app/grove/why.go` has its own `sigmoidF`, now the same formula as the library's `sigmoid`. Check
       whether it can go.
2. **Run A6 on the persisted format.**
   - D6: `Load` refuses trailing bytes after the JSON and a `version` below 1. Non-finite SHAP output becomes
     an error rather than a stricter `Load` on covers.
   - A1-9's `num_feature` bound.
   - `Load` refuses trees deeper than 64, matching `Fit`, to cover crafted files.
   - Cover the goldens, the version-2 rule (a fit with Monotone or weights writes version 2, others write 1),
     and the atomic `SaveFile`.
3. **Run A3 on the connectors.** Re-verify A1-1, A1-2, A1-3, A1-4, A1-25 and A1-26 against the wave-2 fix,
   including through the MCP transport and with a real browser for A1-26. The wave-2 skeptic's gaps are all
   fixed; re-verify them. Consider a limit on concurrent body-bearing requests: the 32 MiB body cap bounds one
   request's memory, not several at once.

**Carry-forward.**
- These are already settled. Do not raise them again without new grounds:
  - Refuted: A1-45, A1-47, A1-57, A1-62, A1-63 (as a simplification), A1-65.
  - Deliberate: A1-6, A1-21, A1-32, A1-36, A1-67.
  - Charging counterfactual pair work to `MaxEval` was tried and dropped (decisions.md, D1).
- The 2025 "MaxDepth stack overflow" is refuted for one feature. Deep trees over many features are real; see
  A1-3. `Fit` now refuses `MaxDepth` above 64.
- The sigmoid fix (c54f4e4) moves Binary fits by an ulp. Model hashes from before it differ; printed numbers
  do not.
- Every drafted issue in [2026-12-06-A1/issues.md](2026-12-06-A1/issues.md) is fixed except D6 and the
  `num_feature` bound, which are A6 work above. Left as they are on purpose: `row N` in CLI errors counts
  data rows like `-row`; only `eval` refuses a repeated class name.
- amd64 floats are confirmed only by CI. Rosetta is not CI amd64.
