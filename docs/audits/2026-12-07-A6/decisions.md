# A6 decisions (2026-12-07): owner holds

Confirmed, not changed: each changes which files load or what the wire carries. None blocks the run.

| Hold | Findings | Question |
|---|---|---|
| D9 | A6-2 | Should `Load` refuse trees deeper than 64, as decided for crafted files? `Fit` refuses `MaxDepth` above 64 only since v0.6.0, so v0.1.0 to v0.5.0 wrote deeper trees when asked for them, and a cap would refuse those real files (a retrain fixes it). Recommendation: no depth cap in `Load`; bound cost in the connectors' work limits instead. A loose cap (e.g. 1024) is the alternative. |
| D10 | A6-10, A6-18 | Should scoring replies (`/predict`, `/why`, `/tune`, `/sweep`, `/coverage`) and the 500 body of a failed save carry the model's `hash`? Another client's `/train`, `/load` or `/calibrate` can swap the model between a client's `GET /model` and its request, and the docs say to log the hash with each decision. The field is additive, but a client that decodes strictly would refuse it. The alternative is a doc line: decision logging needs one owner of the server. |
| D11 | A6-6 | A model whose prediction itself is NaN or ±Inf (e.g. Regression leaves near 1.7e308 summing past the float range) loads, and `/predict` and `/why` answer 500 `json: unsupported value`. Options: `Load` refuses a model whose worst-case raw score (base plus the largest leaf of each tree) is not finite, which refuses files; or the connectors answer such a row with an error naming the model, which changes no file. Recommendation (inferred: no `Fit` was shown to write such leaves): the connector-side error. |
| — | A6-9 | Add to the published v0.6.0 release notes: "MCP messages must be one per line; pretty-printed or concatenated input that 0.5.0 accepted now gets -32700." The release text is public, so this is the owner's call. |

## Owner decisions (2026-12-07)

- **D9: no depth cap.** `Load` keeps accepting deep trees; cost is bounded by the connectors' work limits. The
  2026-12-06 plan item "`Load` refuses trees deeper than 64" is withdrawn.
- **D11: the connector-side error.** f0722c5: a row the model scores as NaN or ±Inf is a 500 over HTTP (a
  tool error over MCP) naming the model's hash and the row, on `/predict`, `/why` and `/sweep`. No file that
  loads today is refused.
- **A6-9: added.** The sentence is in the published v0.6.0 release notes, under the MCP bullet.
- **D10: added.** 55bc562: `/predict`, `/why`, `/sweep`, `/tune`, `/coverage` and `/counterfactual`
  replies carry `hash`, the model that answered (one snapshot per request). A failed save's 500 body carries
  the hash of the model now current; over MCP the tool error names it.
