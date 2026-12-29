# Historical measurement used by the cost model

[The hybrid cost model](../paper/checks/hybrid_costs.py) uses `FULL_STEP_COLS = 1_048_511`. This is the count of live columns in the `bits` workload measured on 2026-11-19 at rank 18, before the current lane layout. The circuit had 1,048,576 columns. The application packed 7,372 words of 64 private bits each and used 950,988 columns of its own. The `field` workload occupied 1,048,575 live columns.

The current [counter example](protogalattice/examples/full_step.rs) uses a different package. Rerunning it cannot reproduce those inputs. For the original workload definitions, alternating samples and machine details, read "A full step" in the saved revision.

```sh
git show 1176b310:crates/DESIGN-HISTORY.md
```

The same revision preserves the release assembly observations and timing experiments cited by [open question 8](DESIGN.md#open-questions-and-risks). Revisions before the import refer to `dcSpark/ProtogaLattice`. See the [original CPU kernel proposal](https://github.com/dcSpark/ProtogaLattice/pull/80) for the live-create implementation.
