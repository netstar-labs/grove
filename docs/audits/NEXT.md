# Next wave

**Status:** blocked. The owner must (1) merge `audit/2026-12-06-w1` and (2) answer D1 to D7 in
[2026-12-06-A1/decisions.md](2026-12-06-A1/decisions.md). D1 has a private security advisory.

**Repo:** github.com/netstar-labs/grove. It is public, stdlib-only, and uses `GOWORK=off`. CI is ubuntu amd64.
Gate: the conventions §7 list plus `./build/test`.

**Prompt for the next session.**

Start a fresh session, not the one that ran A1. Branch `audit/<date>-w2` from `main` after the merge. Then:

1. **Apply what the owner approved in D1 to D7.** Use one finding per commit, each with a test that fails
   first.
   - D1 (connector work bounds and request-origin checks) is a security boundary. The advisory names the
     suggested fixes.
   - D6 and the A1-9 `num_feature` bound change what `Load` accepts. Route them through A6.
2. **Run A6 on the persisted format.** Cover the goldens, the version-2 rule (a fit with Monotone or weights
   writes version 2, others write 1), `Load` strictness, and the atomic `SaveFile`.
3. **Run A3 on the connectors** once D1 lands. Re-verify A1-1, A1-2, A1-3, A1-4, A1-25 and A1-26 against the
   fix.

**Carry-forward.**
- These are already settled. Do not raise them again without new grounds:
  - Refuted: A1-45, A1-47, A1-57, A1-62, A1-63 (as a simplification), A1-65.
  - Deliberate: A1-6, A1-21, A1-32, A1-36, A1-67.
- The 2025 "MaxDepth stack overflow" is refuted for one feature. Deep trees over many features are real; see
  A1-3.
- The drafted issues are in [2026-12-06-A1/issues.md](2026-12-06-A1/issues.md). File them, or close them by
  fixing.
- amd64 floats are confirmed only by CI. Rosetta is not CI amd64.
