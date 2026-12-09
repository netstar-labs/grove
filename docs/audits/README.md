# Audits

One line per run, newest first.

| Date | Pass | Scope | Result | Record |
|---|---|---|---|---|
| 2026-12-07 | A3 security and threat model | full, 396433e (server, MCP, CLI, viz) | 22 candidates: 15 confirmed (1 HIGH, 6 MEDIUM, 8 LOW), 4 deliberate, 1 plausible, 1 refuted, 1 comment fix; all fixed on owner approval (26 commits), A3-16 open; advisory correction drafted | [2026-12-07-A3](2026-12-07-A3/threat-model.md) |
| 2026-12-07 | A6 format compatibility | 9bb7be7 (v0.6.0 code) against v0.1.0 to v0.5.0 | 20 candidates: 14 confirmed (1 HIGH, 2 MEDIUM), 1 plausible, 3 deliberate, 1 refuted, 1 = A1-74. 13 commits incl. 4 goldens, 22 mutations caught; 3 owner holds (D9 to D11) | [2026-12-07-A6](2026-12-07-A6/format-compatibility.md) |
| 2026-12-07 | A1 (diff-scoped, viz) | diff f4ea8fb..51ab51f as merged at 9bb7be7 | 28 candidates: 23 confirmed (all LOW), 1 plausible, 1 deliberate, 3 refuted. 25 commits; 1 owner hold (D8, decided: refusal added); byte oracle identical | [2026-12-07-A1](2026-12-07-A1/audit-findings.md) |
| 2026-12-06 | A1 wave 3 (issues) | the advisory's last item and the 8 drafted issues | 11 commits; every issue fixed except the A6 items; hash grid identical | [2026-12-06-A1](2026-12-06-A1/audit-findings.md#wave-3) |
| 2026-12-06 | A1 wave 2 (owner holds) | D1 to D7, `audit/2026-12-06-w2`, plus a merge of `main` at 51ab51f | 18 fix commits; D6 moved to A6; skeptic on the security diff: 4 gaps, 3 fixed (one by owner decision: 32 MiB body cap), 1 in part (advisory) | [2026-12-06-A1](2026-12-06-A1/audit-findings.md#wave-2) |
| 2026-12-06 | A1 torture chamber | full, ce8b011 | 67 findings: 51 confirmed, 4 plausible, 6 deliberate, 6 refuted. 37 commits; 7 owner holds | [2026-12-06-A1](2026-12-06-A1/audit-findings.md) |
