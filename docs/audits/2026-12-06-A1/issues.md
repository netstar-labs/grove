# A1 drafted issues

These issues are drafted, not filed. File each with the labels shown once the owner agrees. The body of each
issue is its row in [audit-findings.md](audit-findings.md) plus a link to this run.

None of these was filed. Wave 2 closed the D1, D2, D3, D4, D5 and D7 rows by fixing, and wave 3 closed the
last eight rows; do not file them. D1's `num_feature` bound and the D6 row moved to the A6 pass, so only those
stay open, under A6.

| Title | Labels | Findings |
|---|---|---|
| Connector hardening: see advisory | type:audit, sev:medium | A1-1, A1-2, A1-3, A1-4, A1-9 (bound), A1-25, A1-26 |
| Binary class rule: one rule for raw >= 0 and P >= 0.5 | type:audit, sev:low | A1-8 (decision D2) |
| Connectors: 5xx for disk failures, machine-readable "not saved", no paths in errors | type:audit, sev:low | A1-22 (D3) |
| Connectors: strict JSON decoding; list the params fields in the MCP schema | type:audit, sev:low | A1-23 (D4) |
| MCP: answer a malformed or batch frame and keep the session | type:audit, sev:low | A1-24 (D5) |
| Load: refuse trailing bytes, version below 1, and a non-finite cover | type:audit, sev:low | A1-29, A1-30 (D6) |
| TuneCut: report one-class labels | type:audit, sev:low | A1-31 (D7) |
| Fit: refuse a negative Gamma, and EarlyStop on fewer than 4 rows | type:audit, sev:low | A1-27, A1-28 |
| Counterfactuals: Complete at a budget equal to the work; check before counting | type:audit, sev:low | A1-33 |
| TuneCut: margin for a top interval at or above 2^53 | type:audit, sev:low | A1-35 |
| CLI: error line numbers after blank or multi-line CSV records | type:audit, sev:low | A1-37 |
| CLI: report -ignore names that match no column; -earlystop below 0 and -seed 0 are replaced silently | type:audit, sev:low | A1-38, plus two fixer notes |
| eval: duplicate class names count a correct prediction as fp and fn | type:audit, sev:low | from A1-63 |
| Serve: model names that are Windows device names or differ only in case | type:audit, sev:low | A1-41 |
| Sweep/Flips: re-score only the trees that split on the feature | type:audit, sev:low | A1-34 |
