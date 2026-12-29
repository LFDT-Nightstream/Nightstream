# DR-039. Spend Starstream change in three consecutive IVC steps

**Retired by [DR-041](DR-041-ordered-executions.md).** This record describes
the transaction-specific history implemented on 2026-12-13. The current
[Coin regression](../../crates/pgl-starstream/live/README.md#prove-three-spends-of-change)
uses a separate ordered proof for each ledger submission.

The [original fixture](https://github.com/LFDT-Nightstream/Nightstream/tree/a12aa8d90b9ad1f263522ab091e585e5fc9fc83d571f537890d5419c408daaff/vectors/starstream/change/) starts with an issued
Coin holding 100. The issuance supplies the trusted starting output. Each
subsequent call to the same coordination script debits 10 from the loaded Coin
and creates a separate Coin holding 10. The loaded instance yields again with
its updated storage. Its continuation is change at output 0.

| Step | Consumed | Payment at index 1 | Change at index 0 | Recursive folds per lane so far |
| --- | --- | ---: | ---: | ---: |
| 1 | tx0, index 0 | 10 | 90 | 0 |
| 2 | tx1, index 0 | 10 | 80 | 1 |
| 3 | tx2, index 0 | 10 | 70 | 2 |

## Ledger identity

At Starstream `dd77197`, `Transaction::digest` in
`starstream-ledger/src/lib.rs` hashes the complete CBOR transaction with
SHA-256. `TransactionInput::new` uses the encoded digest and the output
index. A spend resolves that pair against the previous transaction, including
the contract, instance, methods, storage and module snapshot. Checking just
the amount would let a different coin with the same value take its place.

The proof field participates in that hash. We keep it empty in all four
records and store one detached proof beside them. Inserting it into a parent
would invalidate the next reference. This fixture requires a verifier that
knows the ordered group. It makes no change to Starstream's standalone
submission format.

## State carried by a lane

The spend has four roles. The coordinator, loaded Coin and new payment Coin
run WASM. The interleaving lane checks their interactions. Each transaction
fits one step in each role. Registration fixes 181 rows, 2,048 ROM words,
128 RAM words and 1,448 operation slots for WASM. The interleaving step
has 32 rows. All three spends use the same registered program
and geometry per role. The application and memory open fresh transaction-local
boundaries. DR-038's exact joint memory constraints still check the ports and
the start and end digests of that step.

Every role starts at four zero words. For each transaction it advances to

```
digest(0x50474c52414d04, previous ++ id ++ initial ++ terminal)
```

The domain and the length use the DR-038 sponge convention. The input has
20 field elements. The transaction ID contributes eight little-endian u32
words. Each of the other components contributes four field elements. The
verifier uses the same ordered IDs for every lane.

## Public verification

The ledger pins the issuance and authenticates the program by its SHA-256
digest. It checks the three outpoints, balances, methods and canonical Coin
snapshots against the storage fields. Static analysis of the registered
component supplies the start states for the spend coordinator and the new
Coin. Applying the authenticated input snapshot supplies the loaded Coin's
storage setter. Interleaving starts with the script and debit method IDs
in sorted order. No step requires WASM execution.

The prover supplies each terminal RAM image and application state, with a
step count of one. The verifier recomputes the boundary digests and the
ordered histories. It also checks the transaction commitment against the
WASM communication roots in the terminal states. Substituting a different
opening changes the history proved by the joint proof unless there is a
collision. Opening full terminal RAM adds 15,118 bytes across the twelve
invocations, including application states, counts and CBOR framing.

The first assignment stays fresh. Each later step folds the previous one.
After three steps the ordinary kind-15 compressor opens the four running
and four fresh claims together. The verifier requires three steps per lane
and rejects a different kind. This uses the v1 key, sampler and fold limit.

## Reproduce the retired fixture

For a byte-for-byte comparison with the original `joint.bin`, use Nightstream
`106959cf` and its adapter patch with Starstream `dd771974fe9b426eacb594e5179f4c36a6775d6d`.
Follow the instructions in `git show 106959cf:crates/pgl-starstream/live/README.md`.
Later provers can produce different proof bytes for the same public files.

## Claims and limits

The [historical Lean model](https://github.com/LFDT-Nightstream/Nightstream/blob/a12aa8d90b9ad1f263522ab091e585e5fc9fc83d571f537890d5419c408daaff/formal/tests/Exec/ExecChange.lean)
covered replay, conservation of value, outpoint linkage and the binding of
the three spends to their registered openings. Its public soundness result
assumed successful extraction and checks by the ledger. Its completeness
result assumed correct initialization and an accepted proof of the honest
endpoints. The [original statements](https://github.com/LFDT-Nightstream/Nightstream/blob/a12aa8d90b9ad1f263522ab091e585e5fc9fc83d571f537890d5419c408daaff/paper/decisions/DR-039-starstream-change.md#claims-and-limits)
record the assumptions for that fixture.

Under [DR-041](../../TRUST.md#ordered-executions-dr-041), the ledger
authenticates transaction identities and links outputs to inputs.
The generic ordered proof binds execution boundaries and counts.
