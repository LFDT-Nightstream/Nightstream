# The H7 export of Starstream's runs

DR-030's unit H7a exported one Starstream transaction's segments as SuperNeo proves them, as
plain files that `pgl-starstream` reads, unit F1 each transaction of the ledger test with its
statement, roots and commitment, unit F2 every segment of every run and a transaction whose
runs are longer than one segment, and unit F3 a transaction at each of the Micro, Medium and Large
sizes. `FORMAT.md` describes the files.

- Starstream `5f5e305`, branch `enzo/nightstream-bump-e2e-proofs`, with `starstream-export.patch`.
- SuperNeo `e57744b`, beside it as `superneo/`, with `superneo-export.patch`. Starstream's
  patch points its SuperNeo dependencies at that clone.

The commands are in `FORMAT.md`, "Reproduce". A test writes `<dir>/tx<k>/<run>/segment<j>/` for
every segment of every run and `<dir>/tx<k>/transaction.json` for each transaction (DR-030's units
F1, F2 and F3): the ledger test `tx0` the create and `tx1` the spend, the patch's
`counter_loop_transaction_prove_and_verify` its one transaction, whose runs are of three, three
and two segments, and the patch's `micro_transaction_prove_and_verify`,
`medium_transaction_prove_and_verify` and `large_transaction_prove_and_verify` theirs.
`Run::read` reads a run's directories as the hook writes them, as one run, so "Reproduce" copies
each transaction's directory to the name the tests read. The measurements in `crates/DESIGN-HISTORY.md` read
H7a's packaged export, whose files over 1 MB are `xz`-compressed, which the converter reads too.
The packaging is not in this repository. The measurements' runs are the create
transaction's three, `wasm1_coord1_small` (`Coord(1)`), `wasm3_utxo0_small` (`Utxo(0)`) and
`interleaving`, one segment each, the counter transaction's three, and the Micro transaction's
two, `wasm1_coord1_micro` and `interleaving`.
