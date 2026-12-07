# Next wave

**Status:** blocked: the owner approves (or declines) the A3 fix set, reviews the published advisory
GHSA-96pg-j2gq-3j35 against A3-4, and answers D8.

Wave `audit/2026-12-07-w1` ran A1 (diff-scoped, viz), A6 and A3, in that order. Its records:
[2026-12-07-A1](2026-12-07-A1/audit-findings.md), [2026-12-07-A6](2026-12-07-A6/format-compatibility.md),
[2026-12-07-A3](2026-12-07-A3/threat-model.md). The A1 and A6 fixes and the owner's D9, D10 and D11 decisions
are on the branch. The branch is not merged or pushed.

**Repo:** github.com/netstar-labs/grove. It is public, stdlib-only, and uses `GOWORK=off`. CI is ubuntu amd64.
Gate: the conventions §7 list plus `./build/test`.

**Prompt for the next session.**

Start a fresh session. Branch from `main` after the wave merges. Then:

1. **Apply the A3 fixes the owner approved** (A3 §3). The finding detail and proposed fixes are in the private
   advisory draft, not in this repo (conventions §10). Each fix ships its PoC as a regression test. Re-run the
   PoC against the fixed tree, then the full gate.
2. **Write the doc sentences for the deliberate A3 findings** (A3-10, A3-11, A3-12, A3-15) and A3-19's comment
   fix. Decide A3-16, logging of model swaps and saves.
3. **File L1 `type:test` issues** for a resource-bound harness over the server routes and an HTTP-level fuzz
   that reads each connection to EOF.
4. **Run a real browser against a loopback server for A1-26.** A3 sent the browser's headers from a scripted
   client only.
5. **D8** ([2026-12-07-A1/decisions.md](2026-12-07-A1/decisions.md)): CLI refusal to write over its own input.

**Carry-forward.**
- These are already settled. Do not raise them again without new grounds:
  - Refuted: A1-45, A1-47, A1-57, A1-62, A1-63 (as a simplification), A1-65; A3-20.
  - Deliberate: A1-6, A1-21, A1-32, A1-36, A1-67; A3-10, A3-11, A3-12, A3-15 (each needs a doc sentence).
  - Charging counterfactual pair work to `MaxEval` was tried and dropped (2026-12-06 D1). A3's proposed
    fixes keep it.
  - `Load` has no depth cap (D9).
  - Left as they are on purpose: `row N` in CLI errors counts data rows like `-row`; only `eval` refuses a
    repeated class name.
- The sigmoid fix (c54f4e4) moves Binary fits by an ulp. Model hashes from before it differ; printed numbers
  do not.
- amd64 floats are confirmed only by CI. Rosetta is not CI amd64.
