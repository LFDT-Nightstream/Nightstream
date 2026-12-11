# The H7 export of Starstream's runs

DR-030's unit H7a exported one Starstream transaction's segments as Nightstream proves them, as
plain files that `pgl-runs` reads. Unit F1 exported each transaction of the ledger test with its
statement, roots and commitment. Unit F2 exported every segment of every run and a transaction
whose runs are longer than one segment. Unit F3 exported a transaction at each of the Micro,
Medium and Large sizes. `FORMAT.md` describes the files.

The export is frozen. Two patches produced it, and neither is in this repository any more:

- `starstream-export.patch` on Starstream `5f5e305`, branch `enzo/nightstream-bump-e2e-proofs`.
  It adds the export hook to Starstream's prover and the test transactions `counter_loop`,
  `micro`, `medium` and `large`. It points Starstream's Nightstream dependencies at a local clone.
- `nightstream-export.patch` on Nightstream `e57744b`, cloned beside Starstream as `nightstream/`.
  It adds `nightstream::nebula::export::write_segment`. That Nightstream code base is now
  `LFDT-Nightstream/SuperNeo-deprecated`.

Both frozen patches are available in [the dcSpark development history](https://github.com/dcSpark/ProtogaLattice/tree/f7743762/crates/pgl-starstream/export).
The commands
that applied them are in `FORMAT.md`, "Reproduce".

A test writes `<dir>/tx<k>/<run>/segment<j>/` for every segment of every run and
`<dir>/tx<k>/transaction.json` for each transaction (DR-030's units F1, F2 and F3). The ledger
test writes `tx0`, the create, and `tx1`, the spend. The patch's
`counter_loop_transaction_prove_and_verify` writes its one transaction, whose runs are of three,
three and two segments. The patch's `micro_transaction_prove_and_verify`,
`medium_transaction_prove_and_verify` and `large_transaction_prove_and_verify` write theirs.

`transaction.json` is Starstream's. Starstream's proving runtime reads it in its transaction
fixtures and checks the rules across a transaction's runs. `pgl-runs` reads only the run and
segment directories. The converter reads a segment's directory as the hook writes it, so
"Reproduce" copies each transaction's directory to the name the tests read.

The measurements in `crates/DESIGN.md` read H7a's packaged export, whose files over 1 MB are
`xz`-compressed, which the converter reads too. The packaging is not in this repository. The
measurements' runs are the create transaction's three, `wasm1_coord1_small` (`Coord(1)`),
`wasm3_utxo0_small` (`Utxo(0)`) and `interleaving`, one segment each, the counter transaction's
three, and the Micro transaction's two, `wasm1_coord1_micro` and `interleaving`.
