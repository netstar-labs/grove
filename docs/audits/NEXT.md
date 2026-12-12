# Next wave

**Status:** ready. Wave `audit/2026-12-07-w1` (A1 on viz, A6, A3 and the A3 fixes) is merged into `main`
and released as v0.7.0. Security advisory
[GHSA-wmjq-j2xv-rrf3](https://github.com/netstar-labs/grove/security/advisories/GHSA-wmjq-j2xv-rrf3) is
published with 0.7.0 as the patched version, and
[GHSA-96pg-j2gq-3j35](https://github.com/netstar-labs/grove/security/advisories/GHSA-96pg-j2gq-3j35) carries an
update pointing to it. The owner holds are decided and released in v0.8.0: A3-16 (a log line, 541713b) and D8 (the CLI refuses to
write over its own input, 6e66b21). Build with Go 1.27.5 or later: govulncheck on 1.27.4 reports GO-2026-7038
and GO-2026-7052, both fixed in the toolchain. Released in v0.9.0: every CLI command reads an empty CSV
cell as a missing value, and `train` warns about a column empty in every training row (ef707c5). Records:
[2026-12-07-A1](2026-12-07-A1/audit-findings.md), [2026-12-07-A6](2026-12-07-A6/format-compatibility.md),
[2026-12-07-A3](2026-12-07-A3/threat-model.md).

**Repo:** github.com/netstar-labs/grove. It is public, stdlib-only, and uses `GOWORK=off`. CI is ubuntu amd64.
Gate: the conventions §7 list plus `./build/test`.

**Prompt for the next session.**

Start a fresh session. Branch from `main` after the wave merges. Then:

1. **File L1 `type:test` issues** for a resource-bound harness over the server routes and an HTTP-level fuzz
   that reads each connection to EOF.
2. **Run a real browser against a loopback server for A1-26.** A3 sent the browser's headers from a scripted
   client only.
3. **Consider the A3 residuals** (threat-model.md, "What is open"): a fit is not cancelled when its client
   disconnects; concurrent `/train` requests are bounded only by the node cap each.

**Carry-forward.**
- These are already settled. Do not raise them again without new grounds:
  - Refuted: A1-45, A1-47, A1-57, A1-62, A1-63 (as a simplification), A1-65; A3-20.
  - Deliberate: A1-6, A1-21, A1-32, A1-36, A1-67; A3-10, A3-11, A3-12, A3-15 (each has its doc sentence).
  - Charging counterfactual pair work to `MaxEval` was tried and dropped (2026-12-06 D1). A3's fixes keep
    it: pair visits and grid size have their own caps, and `Evaluated` is one per cell.
  - `Load` has no depth cap (D9).
  - Left as they are on purpose: `row N` in CLI errors counts data rows like `-row`; only `eval` refuses a
    repeated class name.
- The sigmoid fix (c54f4e4) moves Binary fits by an ulp. Model hashes from before it differ; printed numbers
  do not.
- amd64 floats are confirmed only by CI. Rosetta is not CI amd64.
