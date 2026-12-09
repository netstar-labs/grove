# A1 decisions (2026-12-07): owner holds

Confirmed, not changed: the fix changes documented behaviour across the CLI. It does not block the run.

| Hold | Findings | Question |
|---|---|---|
| D8 | A1-68 | Should a CLI command refuse to write over its own input? `grove viz -o model.json` replaces the model it was given with HTML, exit 0, and `grove train -out train.csv` replaces the training CSV with the model the same way. `calibrate -out` overwrites `-model` by design (its documented default), so a rule would exempt that case. A refusal compares `-o`/`-out` against `-model`/`-in` with `os.SameFile`. The atomic write that A1-68 also asked for is fixed (59f85b1). **Owner decided 2026-12-08: refuse, per the rule above (6e66b21).** `calibrate -out` is also refused when it is the `-in` file. |
