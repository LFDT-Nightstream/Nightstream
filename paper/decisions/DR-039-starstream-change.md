# DR-039. Spend Starstream change in three consecutive IVC steps

The [public fixture](../../vectors/starstream/change/) starts with an issued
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

## Claims and limits

[ExecChange.lean](../../formal/tests/Exec/ExecChange.lean) defines the checks.

- `v1ChangeReplay` characterizes successful replay by three positive,
  value-conserving spends of each entire preceding coin.
- `v1ChangeSound` requires successful replay, distinct parent transaction
  IDs, three frames per recovered lane and matching final history digests.
  The chain consumes different outpoints and conserves value. For each lane,
  `v1HistoryBinding` gives the registered frames or two different updates
  at a common position of the compared histories with equal output.
- `v1ChangeRun` links valid v1 runs to the history update when the block
  implements that update on valid witnesses. Under that hypothesis,
  `v1ChangeComplete` also needs a fitting block and spans and three valid
  witnesses. It yields acceptance by the v1 lane verifier.
- [`joint_change_ten`](../../formal/ProtogaLattice/Claims/Compression/Nightstream/JointChange.lean)
  proves recovery for the typed four-lane terminal experiment. With the
  [registered circuits, local fold and primitive bounds](../../TRUST.md#three-registered-change-spends)
  and at most 2²¹ queries, acceptance together with failure to recover
  the twelve invocations has probability at most 657/2²⁰. The verifier
  uses the public openings and one terminal packet. Only the extractor
  walks the eight predecessor positions.
- [`change_bytes_ten`](../../formal/ProtogaLattice/Claims/Compression/Nightstream/JointChange.lean)
  starts from the original proof and evidence bytes. With the same
  registration and computational assumptions, 2²⁰ challenge queries and
  2²⁰ digest queries, it charges another 2⁻²⁰⁰ in the classical random
  oracle model. [The receipt](../../formal/akita296/K30ChangeSubmittedRecovery.lean)
  binds the recovered invocations to the three registered transactions.
  [DR-043](DR-043-joint-terminal-recovery.md#three-registered-change-spends)
  describes which messages enter each challenge.
- `v1PublicChangeSound` assumes extraction of executions for the accepted
  history vector, successful ledger checks, distinct IDs and the public
  transaction checks. It binds the recovered invocations to the ledger
  starts, transaction IDs and terminal openings, or identifies a collision
  on the compared histories or endpoints. RAM words are 32 bits and
  endpoint lengths fit the field.
- `v1PublicChangeComplete` reconstructs the accepted public statement from
  honest terminal openings, given correct starts, IDs, valid handoffs,
  passing transaction checks and an accepted proof of those lane ends.

The [trust boundary](../../TRUST.md#starstream-change-dr-039) includes the
ledger decoder, static program mapping and Rust compiler. The
fixture does not maintain a global UTXO set or rule out a conflicting spend
in a different batch.
