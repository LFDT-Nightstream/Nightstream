# History extraction proofs

These modules prove what an extractor can recover about earlier steps from an accepted final file.
They are the largest part of the library, and most of the public claims do not use them.

| Used by | Modules | Lines |
| --- | ---: | ---: |
| The frozen v1 theorems, or the claims under `Fold`, `FPrime`, `IVC`, `Compression` or `Nebula` | 46 | 5,507 |
| Only the claims under `History` or `Security`, and the audits in `tests/` | 478 | 77,035 |

Counted at `923b4cd`. To count again, run this from `formal/`:

```sh
python3 scripts/import_closure.py ProtogaLattice.Proofs.History Trusted.V1 \
  ProtogaLattice.Claims.{Fold,FPrime,IVC,Compression,Nebula}
```

The last line of the output is the second row of the table.

## Where to start

Read [Recovery/Keyed.lean](Recovery/Keyed.lean) for the part that the frozen theorem
`history_recovery` uses. For the full extraction argument, start from the claims in
[Claims/History](../../Claims/History.lean) and follow their imports down.

## Boundary

- A claim about the fold, F′, the IVC verifier, compression or memory should not depend on the 478
  modules in the second row. None does today.
- Those modules can become a Lake library of their own, so that a change to the core claims does not
  rebuild them. The library would also take 15 modules outside this directory that import them, 10 in
  `Implementation/IVC`, 3 in `Proofs/IVC`, and one each in `Proofs/Compression` and `Proofs/Security`.
  It has to wait for the joint terminal recovery work, which adds modules to this directory.
