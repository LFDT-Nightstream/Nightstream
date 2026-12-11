# ProtogaLattice v1 Rust workspace: the design

**Small live-create CPU kernels (2026-11-25).** The prover and verifier specialize the four-matrix gate when its public terms match the v1 row. The prover computes the signed witness’s first degree-two sum-check message while writing the column weights. Its accumulator covers the difference of any two signed bytes, including the endpoints −128 and 127. The later degree-two rounds fold groups of four entries in place. The CPU can share streamed key columns across mixed-length commitments while drawing independent witness masks and charging the scratch allocation against its memory limit.

**The compression's rows for 8 runs (PR #74's review, unit R74a, 2026-11-23).** DR-033's item 5
kept the rows of one to four runs of one claim each, two variables down: `(26, 27)`, `(27, 28)`,
`(27, 29)` and `(28, 29)`. Since item 6 a run of two steps or more is two claims of `2^25` cells,
so the largest row, `2^28` cells, held three such runs. Four runs of two steps, which compress on
`main` at `e74c124`, were refused with "no Akita schedule row holds the cells". Akita's planner at
`d50f700`, run as for item 5, three at once, wrote `key30_v29.aks` (key 30, `W` `28..=29`, `V` 29)
in 177 s, `key30_v30.aks` (30, `29..=30`, 30) in 393 s and a `key30_v31.aks` (30, `30..=31`, 31) in
258 s, at peak footprints of 3.2, 9.0 and 6.5 GB and 1-minute loads of 5.6 to 11.3 (measured).
`(27, 29)` is gone, since `V = 29` needs three or four tables and so `W ≥ 28` (computed). The
pinned rows are `(26, 27)`, `(27, 28)`, `(28, 29)`, `(29, 29)`, `(29, 30)` and `(30, 30)`, each the
first fit of some layout. Four runs of two steps take `(29, 29)`, five to seven `(29, 30)` and eight
`(30, 30)`. If all runs have one step, the rows hold up to 32 runs. If any run has two or more
steps, the rows hold up to 31 claims in total, with at most 8 such runs. For example, 8 two-step
runs and 15 one-step runs use all 31 claims (computed). Lean's `V1LaneFinalKnowledge` covers 64
runs and 128 claims, so the rows are the limit. `Layout::new` refuses more with that capacity in
its message (`layout::CAPACITY`), and `compress_lane_ivc` refuses it before any run's work
(`compress::place_runs`). `v1s_rows_hold_up_to_eight_runs_of_two_steps_at_the_packages_size_and_seed`
checks the rows and the refusals in `cargo test`. Akita's setup grows with the rows: the
commitments of the setup in `key30.vk` are 2,069 bytes against 1,562, the key's commitment the same
471, so `key30.vk` is 2,580 bytes. The transcript absorbs it, so `compressed_vectors` wrote
`vectors/compressed/` again, in 20.4 s at a peak footprint of 12.4 GB. The proof is 118,058 bytes
against 118,091 and Akita's opening 75,631 against 75,664, and every case keeps its reason
(measured). The
row `(31, 31)` of 16 runs is not pinned: eight runs already peak at 34.3 GB, about what the machine
has beside another user's virtual machine of up to 30 GB, and its `V` is `2^31` cells, 17.2 GB,
with Akita's setup at 31 variables (computed). The two ignored tests ran once each, one test a
process in release with `PGL_COMPRESS_PHASES=1`, on `inverse` runs of two steps that share one
assembly, and again in the gate's one process, eight runs before four, from a 1-minute load of 3.9
(measured):

| measured | 4 runs of two steps, `(29, 29)` | 8 runs of two steps, `(30, 30)` |
|---|---|---|
| claims | 8 | 16 |
| the runs' steps | 1.2 s | 1.5 s |
| the compression key, once a process | 3.1 s | 1.3 s |
| compression | 19.17 s, and 9.09 s in the gate's process | 27.94 s, and 28.87 s |
| its sum-check, `G`, `V`'s cells and two commitments, the opening | 3.96, 2.79, 5.17, 3.47 s | 7.09, 3.31, 10.08, 2.84 s |
| the proof | 234,157 bytes | 388,807 bytes |
| verification, first and second | 0.202, 0.248 s, and 0.119, 0.152 s | 0.227, 0.211 s, and 0.226, 0.221 s |
| the peak memory footprint, the maximum resident set | 22.75, 14.12 GB | 34.35, 21.15 GB |
| started at, 1-minute load and free and inactive | 7.6, 22.1 GB | 7.3, 25.3 GB |

During the eight runs' test, sampled every 2 s, free and inactive memory stayed at 13.4 GB or more,
the compressor grew from 24.0 to 38.2 GB and swap from 3.9 to 8.6 GB, beside the virtual machine's
21.2 GB (measured).

**Medium and Large at `n = 1` (DR-030's unit F3b, 2026-11-23).** `crates/pgl-starstream/` proves
Medium and Large runs and transactions on v1's `2^19` key, one Nebula step an IVC step, as the
interleaving proved before DR-033's item 7. A Medium segment is 2 Nebula steps and a Large one 4,
and the block of a segment took 768,702 and 1,475,330 elements (F3, computed). Lean's emitter now
takes the block's `n` apart from the geometry's `N` (`pgl-memory-package medium 47 DIR 1`), its
default still `n = N`. Lean needed no new statement. `MemoryBlockRefines`, `V1LaneMemoryJoined` and
`MemoryRunLink` hold for every `n ≥ 1`, `ClaimChecks` states `steps · n = segments · N`, and
`MemoryWasmBits` is of the geometry alone, its `S_max · N ≤ 64` the bound on a run's steps at
`n = 1`. Lean emitted Medium's block of one step in 222 s at a 7.75 GB peak and Large's in 256 s
at 7.79 GB (measured). With `F'` they take 260,752 and 261,507 elements (Lean's, computed), and
joined to a step's rows 416,900 and 417,655 at `ℓz = 22` (the assembly's, computed), so the
inferred 416,000 holds. Rust takes `n` wherever it took `N`: `block_words` and `block_word`
(Lean's `Words.chainCount` and `Words.chained`), `JoinedBlock::new`, `HonestRun::segment`, which
writes a segment's `N` steps in `N / n` blocks on the segment's one proposal, `Segment::memory_words`,
`Block::join`, `Block::private_inputs`, and `claim_checks`, which a `TransactionRun` now gives its
circuit's `n`. `tests/segments.rs::prove_run` is still the one flow, a step a block, and
`runs_of` reads `n` from Lean's block. Inside a segment, its blocks swapped, a carry changed between
them and, at Large, a block dropped are each refused by the memory block's state-in check, and a
claim whose steps are read at another `n` by its step count. `micro_transaction`,
`medium_transaction` and `large_transaction` share one flow. `vectors/memory_package/blocks.json`
records Micro, and Medium and Large at one step (`memory_blocks_check.py --write NAME WIDTH
[STEPS]`). Each transaction ran three times, one process a run in release with
`PGL_COMPRESS_PHASES=1`, beside another user's virtual machine of 11 to 21 GB. Runs 1 and 2 of
Medium reached 1-minute loads of 12.1 and 12.8 during their compression, and their fold and
compression took about twice run 3's, at a load of 5.0 or less (measured). Starstream's are F3's
of the same day.

| measured | ours, Medium | ours, Large | Starstream's, Medium | Starstream's, Large |
|---|---|---|---|---|
| proving | 1.55 s at loads up to 5.0 (`Coord(1)` 0.24, then 1.19 for its second step with its fold), 3.05 and 3.08 s at up to 12.8 | 4.10, 4.39, 4.56 s (`Coord(1)` 3.97 to 4.43, each later step with its fold 1.19 to 1.61) | 4.44, 4.67 s (`Coord(1)` 1.92, 1.96) | 7.05, 7.18 s (`Coord(1)` 4.34, 4.45) |
| compression | 5.2 s, and 12.4 and 9.9 s, one argument | 5.3, 6.4, 6.9 s, one argument | 6.70, 5.98 s, two | 6.73, 6.55 s, two |
| proving and compression | 6.7 s, and 15.5 and 13.0 s | 9.4, 10.8, 11.5 s | 11.1, 10.7 s | 13.8, 13.7 s |
| the proof | 135,544 bytes | 135,617 bytes | 232,901 bytes | 232,828 bytes |
| verification, first and second | 0.216 to 0.243 s, and 0.39 to 0.63 s | 0.219 to 0.243 s | 32.8, 34.0 ms | 34.0, 33.4 ms |
| the keys and their setups, once a process | 41.1 to 45.8 s, and the compression key 1.2 to 3.6 s | 40.4 to 41.6 s, and 1.2 to 2.7 s | 61.4, 60.9 s | 63.3, 61.0 s |
| the peak memory footprint | 23.37 to 23.84 GB | 23.43 to 23.96 GB | 38.3, 45.1 GB | 38.3, 39.7 GB |
| started at, 1-minute load and free and inactive | 2.5 to 5.1, 27.5 to 35.3 GB | 5.0 to 7.2, 24.8 to 35.3 GB | 3.7, 7.4, 42.4 and 47.6 GB | 4.9, 6.6, 43.4 and 47.5 GB |

**Micro, Medium and Large (DR-030's unit F3, 2026-11-23).** `crates/pgl-starstream/` proves a
Micro run and a Micro transaction, and Medium and Large do not fit v1's `2^19` ring elements.
Starstream gives a run the first of Micro, Small, Medium and Large whose limits hold the address
widths of its program and its run (`WasmSize::for_run`, read at SuperNeo `e57744b`). The export
hook now prints those widths for each WASM run. Every program of the ledger test needs 6 bits of
function references, 6 of host events and 3 of globals, where Micro has 5, 3 and 2 (measured). A
UTXO takes a program's host events to 6 bits and a second script to 4. So a Micro program is one
script that leaves no UTXO, and the empty script, 25 trace rows, is the smallest. The patch's
`micro_transaction_prove_and_verify` counts to 51 in a loop, 1,615 trace rows, the fewest
iterations whose run takes three Micro segments, so the flow's refusals of a segment swapped,
dropped or on a changed carry run at Micro too. `medium_transaction_prove_and_verify` runs the
empty script beside a script of 116 additions that it does not run, so the program has `2^8`
instructions or more, past Small's program counter. With 115 it is Small.
`large_transaction_prove_and_verify` has 244, past Medium's `2^9`, and with 243 it is Medium
(measured). Both runs are the empty script's 25 rows, one segment. Lean emitted each block with
47 state words (`pgl-memory-package <size> 47 DIR`), one at a time, and the assembly joined each to
its segment's rows, a copy a Nebula step. Medium's two copies and Large's four take it past
`2^19`, and Large's memory block alone too, so the unit stopped there and the key did not change.
`MemoryWasmBits` holds for every size, each at the 120-bit target of rule 6 with 147, 147, 145 and
143 bits (built, standard axioms). `tests/segments.rs::runs_of` is the one flow of a geometry's
runs, which `wasm_micro`, `wasm_small` and `interleaving` call, and `transaction_whole` takes the
transaction's WASM size. `wasm_medium` and `wasm_large` check the assembly's refusals with their
counts. `micro_transaction` proves the Micro transaction with the transaction API and refuses its
root changed.

| | Micro | Small (DR-033 item 5) | Medium | Large |
|---|---|---|---|---|
| a segment | 1 step of 800 rows | 1 of 672 | 2 of 664 | 4 of 664 |
| Lean's emitter, time and peak (measured) | 212 s, 6.57 GB | 242 s, 7.76 GB | 450 s, 15.1 GB | 886 s, 28.0 GB |
| the memory block with `F'`, of `2^19` (Lean's, computed) | 231,389 | 261,206 | 456,407 | 850,739 |
| joined to the segment's rows (the assembly's, computed) | 419,517 at `ℓz = 22` | 419,235 at `ℓz = 22` | 768,702 | 1,475,330 |

`micro_transaction` ran three times, one process a run in release with `PGL_COMPRESS_PHASES=1`,
each started with no `lake build` at a 1-minute load of 3.9 to 7.2 with 31.2 to 47.8 GB free and
inactive (measured). Starstream proved each of its three transactions twice the same day, between
ours, at loads of 2.0 to 7.4 with 32.1 to 47.6 GB free and inactive (measured at SuperNeo
`e57744b`). Its proving is its folds and its compression one argument a run. Our Micro steps took
0.25 s for the first and 1.20 to 1.35 s for each later one, a fold of 0.95 to 1.10 s (measured, a
step with its fold less one without), about Small's. `wasm_micro` compressed the run alone in
3.9 s to 118,177 bytes, verified in 0.15 s, and its uncompressed final proof of 214,823,253 bytes
verified in 0.79 s (measured once).

| measured | ours, the Micro transaction | Starstream's, Micro | Starstream's, Medium | Starstream's, Large |
|---|---|---|---|---|
| proving | 2.88 to 2.93 s (`Coord(1)` 2.75 to 2.81, interleaving 0.12) | 5.75, 5.70 s (`Coord(1)` 3.23, 3.05, interleaving 2.52, 2.65) | 4.44, 4.67 s (`Coord(1)` 1.92, 1.96) | 7.05, 7.18 s (`Coord(1)` 4.34, 4.45) |
| compression | 5.0 to 5.2 s, one argument | 7.51, 6.61 s, two | 6.70, 5.98 s, two | 6.73, 6.55 s, two |
| proving and compression | 7.9 to 8.1 s | 13.3, 12.3 s | 11.1, 10.7 s | 13.8, 13.7 s |
| the proof | 135,538 bytes | 232,821 bytes | 232,901 bytes | 232,828 bytes |
| verification | 0.206 to 0.217 s, first and second | 32.7, 33.9 ms | 32.8, 34.0 ms | 34.0, 33.4 ms |
| the keys and their setups, once a process | 39.9 to 41.3 s, and the compression key 1.2 s | 65.9, 64.1 s | 61.4, 60.9 s | 63.3, 61.0 s |
| the peak memory footprint | 22.97 to 23.42 GB | 31.9, 44.1 GB | 38.3, 45.1 GB | 38.3, 39.7 GB |

**Runs of several segments (DR-030's unit F2, 2026-11-23).** `crates/pgl-starstream/` proves a run
of `S` segments as `S` steps of its IVC, in order, and a transaction of such runs. Every run of
Starstream's own test transactions is one segment (F1, read from the exports), so the export patch
adds `counter_loop_transaction_prove_and_verify`, a script that creates a counter UTXO and calls its
`add` 36 times in a loop. Its `Coord(1)` runs 1,863 trace rows and its `Utxo(0)` 1,912, three Small
segments each, and its interleaving 160 packed rows, two segments (read from the export). The hook
writes every segment of every run, `<run>/segment<j>/`, each with its index and SuperNeo's carry
and state digest in and out (`export/FORMAT.md`, "Runs"). Its one-segment runs of the ledger test
are byte for byte F1's (67 files compared, measured). `Segment::read` reads any segment,
`Segment::follows` checks that a segment is the next of its run as SuperNeo passes them, and
`run_segments` and `Transaction::runs` give a run's directories. `HonestRun` takes a run's segments
in order, each from the carry the one before it closed, and `Segment::memory_words` writes a
segment's block words from the run it is given. `tests/segments.rs::prove_run` is the one flow of a
run of either kind. Each segment's `z_{k+1}` is the digest of its last `app_out` and the run's
carry, the next segment's `z_k`. The claim of `S` segments passes `claim_checks` with `steps = S`,
Lean's `ClaimChecks` at `n = N`. Lean needed no new statement. `ClaimChecks`,
`attests_or_collision` and `memory_failures_card` take a run's whole list of steps up to `S_max`
segments, and `MemoryBlockRefines` holds on every reachable carry. Three changes are refused at the
IVC's step, each by the memory block's state-in check. They are segments 0 and 1 swapped, segment 1
dropped, and a carry changed between segments (segment 1's timestamp in one more). A claim of a
segment fewer is refused at its segment index. With their last segments dropped, `Utxo(0)` of two
segments and the interleaving of one prove, and the argument accepts them with `Coord(1)`.
`verify_transaction` refuses them, `Utxo(0)` not terminal and the interleaving not a finished
transaction. The transaction API needed no change, since a run's `steps` and its claim's `segments`
were already its own.
`counter_transaction` ran three times, one process a run in release with `PGL_COMPRESS_PHASES=1`,
each started with no `lake build` at a 1-minute load of 6.3 to 8.0 with 20.6 to 31.9 GB free and
32.2 to 40.4 GB free and inactive, beside another user's virtual machine of 32 GB (measured).
Starstream proved the same transaction twice that day, at loads of 1.9 and 6.9 (measured at
SuperNeo `e57744b`). Its proving is its folds and its compression three arguments. Our 8 steps
fold 5 times. A Small fold took 0.93 to 1.16 s and the interleaving's 0.71 to 0.75 s (measured, a
step with its fold less one without). The compression grew from F1's 5.3 to 6.7 s, since a run of
two steps or more carries its accumulator's witness into the argument (`compress_lane_ivc`,
inferred).

| measured | ours, the counter transaction | Starstream's |
|---|---|---|
| proving | 6.55 to 6.90 s (`Coord(1)` 2.80 to 3.00, `Utxo(0)` 2.79 to 2.90, interleaving 0.96 to 0.99) | 11.85, 13.18 s (`Coord(1)` 3.33, 3.62, `Utxo(0)` 3.18, 3.54, interleaving 5.34, 6.02) |
| compression | 10.7 to 13.1 s, one argument | 12.15, 17.31 s, three |
| proving and compression | 17.6 to 19.9 s | 24.0, 30.5 s |
| the proof | 195,675 bytes | 349,229 bytes |
| verification, first and second | 0.47 to 0.61 s | 55.3, 58.0 ms |
| the keys and their setups, once a process | 42.5 to 47.0 s, and the compression key 1.3 to 1.4 s | 62.1, 65.9 s |
| the peak memory footprint | 32.3 to 34.7 GB | 32.1, 32.6 GB |

**The create transaction whole (DR-030's unit F1, 2026-11-23).** `crates/pgl-starstream/` proves
the three segments of the create transaction of Starstream's ledger test, `Coord(1)` and `Utxo(0)`
on one Small circuit (their rows are the same, as Starstream reuses its circuit) and the
interleaving, each by its kind's flow in `tests/segments.rs`, and `prove_transaction` compresses
the three runs in one argument (`compress_lane_ivc`, DR-033's item 6). Starstream links its runs
through one value (read, `starstream-proving-runtime/src/prove.rs` at `5f5e305`): each WASM run's
final `comm_chain` enters, by its coroutine, the transaction commitment of the ledger's statement,
which the interleaving's final IO words must equal. No state, memory root or timestamp passes
between runs. `verify_transaction` (`src/transaction.rs`) makes Starstream's checks: each run's
`claim_checks`, each WASM run terminal and untrapped, the interleaving's initial state the
verifier's and its final state a finished transaction, no coroutine twice, the commitment, and then
the argument. The checks across runs are the application's and stay in Rust. The proof system's
part is each run's `ClaimChecks` and the argument over several runs (`V1LaneFinalKnowledge`, up to
64), both proved in Lean already, so no Lean was added. `transaction_commitment` ports Starstream's
records and SuperNeo's width-12 Poseidon2 (`INSTANCE_12` at `e57744b`). It gives Starstream's
commitment on both transactions of the test and the interleaving's IO words. The export now writes
`transaction.json` and exports both transactions (`export/FORMAT.md`). Every run of both, and of
the first transaction of `coordination_script_transactions_prove_and_verify`, is one segment:
`Coord(1)` has 55, 162 and 81 trace rows, `Utxo(0)` 196, 196 and 173, and the interleaving 16, 32
and 16 packed rows, against segments of 672 and 128 (read from the exports). The spend's
interleaving in the create's place, a WASM run's root changed, the WASM runs' coroutines swapped,
two runs of one coroutine and the runs in another order are each refused with their reason. The
transaction test ran three times, one process a run in release with `PGL_COMPRESS_PHASES=1`, each
started with no `lake build` at a 1-minute load of 2.8 to 5.1 with 39.6 to 41.9 GB free and
inactive (measured). Starstream ran the same test twice that day, with and without H7a's export,
each run proving the create and then the spend, at loads of 7.2 and 7.8 at the start (measured at
SuperNeo `e57744b` on this machine). Its proving is its folds and ours the three steps, which do
not fold, since the compression takes each run before its last fold.

| measured | ours, the create transaction | Starstream's, the create | Starstream's, the spend |
|---|---|---|---|
| proving | 0.597 to 0.673 s (`Coord(1)` 0.234 to 0.252, `Utxo(0)` 0.240 to 0.280, interleaving 0.123 to 0.142) | 4.65, 4.67 s | 4.62, 4.67 s |
| compression | 5.3 to 6.7 s, one argument | 10.3, 16.8 s, three | 13.1, 16.0 s |
| proving and compression | 5.9 to 7.4 s | 15.0, 21.5 s | 17.8, 20.6 s |
| the proof | 132,114 bytes | 349,139 bytes | 349,116 bytes |
| verification, first and second | 0.226 to 0.243 s | 56.9, 58.7 ms | 55.6, 60.7 ms |
| the keys and their setups, once a process | 41.0 to 47.5 s, and the compression key 1.3 to 1.7 s | 67.5, 73.9 s | reused |
| the peak memory footprint | 24.00 to 24.03 GB | 41.9, 43.8 GB for both transactions | |

Compressed apart, the same runs took 2.8, 2.9 and 2.6 s for 97,170, 97,106 and 97,123 bytes
(measured, `wasm_small` and `interleaving` once each at loads of 2.9 to 7.4), 8.3 s and 291,399
bytes in all (computed). The verification's matrices' part takes 0.207 to 0.220 s of it (measured),
and grows with the three joined CCS (inferred).

**The key at `2^19`, SuperNeo's compression key (DR-033's item 5, 2026-11-23).** v1's lane cube
is `2^19` ring elements, `2^25` lanes and 25 rounds (Lean `Params.v1`, `ℓ₁ = 19`). `F'` takes 94,374
columns and 94,445 rows, and a block's first own column is 98,226 and its first row 94,453
(`laneFprimeOn_v1_sized`, `v1_laneFirstColumn`), so `lane/layout.rs`'s head and `assembly.rs`'s
cube bound (`V1_LOG_ELEMENTS = 19`) move with them. The proof is 5,952 bytes and the accumulator
1,978 elements. `compress::key::V1_BLOCKS` is `2^19`: the key polynomial has `6 + 19 + 5 = 30`
variables and its `17 · 2^25` cells take 4.6 GB (computed). Akita's planner at `d50f700` wrote
`key30_v27.aks` (key 30, `W` 26, `V` 27), `key30_v28.aks` (30, 27, 28) and `key30_v29.aks` (30,
`27..=28`, 29) in 329, 223 and 223 s, three at once (measured), the rows of one to four runs as
before, two variables down, and `key30.vk` (2,073 bytes) is the pin of the seed's key; `key32_*`
are gone. The step's error is `2^−120.12`, the binding threshold `2^−119.49`, κ = 17 gives 137.27
bits in ADPS16 quantum core-SVP and the compression's error 121.45 bits for a run of one step and
121.09 for a run of several (computed). On the H7a export with Lean's blocks re-emitted at `2^19`
with item 7, the joined Small block takes 419,235 elements at `ℓz = 22` and the joined interleaving
block of 8 Nebula steps 344,105 at `ℓz = 21` (computed by the assembly), the memory blocks alone
261,206 and 231,823 (computed by the emitter). Lean emitted them in 242 and 184 s at peak footprints
of 7.76 and 5.93 GB (measured, beside CI's regenerate step). The segment runs were timed three times
each, one test a process in release with `PGL_COMPRESS_PHASES=1`, each started with no `lake build`
at a 1-minute load of 5.9 to 7.9 with 22.8 to 26.6 GB free and inactive, beside a virtual machine of
14 to 22 GB (measured). This item's runs before item 7, at loads of 1.5 to 4.4 with 39.8 to 40.0 GB
free and inactive, gave Small's compression 2.4 to 2.5 s against 6.0 to 10.1 s at 263b323, the
compression key 1.1 to 1.2 s against 4.3 to 6.6, and a peak of 16.35 GB against 38.7 to 40.3
(measured). Small's block did not change with item 7, so the loads here cost its compression 1.3 to
3.2 s (inferred). `V`'s phases take 0.012 to 0.062 s of a compression (measured).
`compressed_vectors` took 26.5 s at a peak footprint of 12.3 GB and writes 118,091 bytes, and
`ivc_vectors` 16.2 s at 1.28 GB, both byte for byte the files before item 7 (measured, one run each,
`git diff`). The table gives the segment runs beside Starstream's, measured at SuperNeo `e57744b`
on this machine. Starstream's steps are its folds. Ours is step 0, which does not fold, since the
compression takes the run before its last fold.

| measured | Small | Starstream's Small | interleaving | Starstream's interleaving |
|---|---|---|---|---|
| steps | 0.245 to 0.314 s | 0.96 to 1.00 s | 0.121 to 0.154 s, one step | 2.89 to 3.06 s |
| compression | 3.8 to 5.6 s | 6.20 to 6.98 s | 3.3 to 4.6 s | 2.05 to 2.39 s |
| steps and compression | 4.0 to 5.9 s | 7.16 to 7.98 s | 3.4 to 4.8 s | 4.94 to 5.45 s |
| the compression key, once a process | 1.7 to 2.4 s | | 1.5 to 2.2 s | |
| the key and its prover setup | 25.6 to 27.9 s | | 15.7 to 16.0 s | |
| `finish`, the uncompressed fold | 1.01 to 1.48 s | | 0.74 to 0.90 s | |
| the compressed verification, first and second | 0.086 to 0.133 s | | 0.058 to 0.075 s | |
| `verify_lane_ivc` on the final proof | 0.80 to 1.30 s | | 0.66 to 0.78 s | |
| the compressed proof | 97,170 bytes | | 97,123 bytes | |
| the final proof | 214,678,869 bytes | | 176,212,309 bytes | |
| the peak memory footprint | 16.21 to 16.38 GB | | 12.76 to 12.87 GB | |
| the 1-minute load, at the start and the end | 6.25 to 7.70, 5.90 to 11.54 | | 5.90 to 7.88, 6.25 to 10.33 | |

**One fold for a segment's Nebula steps (DR-033's item 7, 2026-11-23).** Lean's memory block holds
a segment's `N` Nebula steps in turn (`MemoryApp.block p app n`, `n = N`), so one IVC step proves a
segment. Its words are the `N + 1` carries, each step's memory words past its carries, the `N + 1`
application states and each step's private words (`Words.chained`): step `k`'s input carry and state
are step `k − 1`'s output carry and state, on the same words, and only step `0`'s input and step
`N − 1`'s output enter a state digest, against `z_i` and `z_{i+1}`. Each step's chains, `η` and rows
read their own step's words, and with `n = 1` the words and the checks are one step's
(`Words.chained_one`). Lean proves
the block sound, complete and refining the model with `n` invocations a witness (`MemoryBlockSound`,
`MemoryBlockComplete`, `MemoryBlockRefines`, through `MemoryStep.chain_holds`), and `V1LaneMemory`,
`V1LaneMemoryBlock` and `V1LaneMemoryJoined` with `n`; `ClaimChecks` reads `steps · n = segments · N`,
so Rust's `claim_checks` takes one IVC step a segment. The joined block takes `N` copies of the
cells, copy `k` on step `k`'s view (`MemoryApp.copies`, `cellPlace`), and each copy's columns keep
their order (`cellPlace_lt`). The first plan's block of its two steps has 10,878 own columns and
10,898 rows (Lean `MemoryFirstPlan`), and Lean emitted it twice, in 75 and 65 s, the same files
(measured). The interleaving block of 8 steps with 32 state words has 1,084,866 own columns and
1,116,376 rows, the census's. On item 4's spans, 841,752 on one lane and 243,114 field values on
41, it takes with `F'`'s 231,823 of `2^19` ring elements at `ℓz = 21` on item 5's `F'`, 10,809,426
lanes past `F'`'s against 11,691,664 for 8 one-step blocks, whose 7 inner state digests it drops
(computed by the emitter); Lean emitted it in 163 s at a peak footprint of 5.93 GB (measured).
Small's block of one step is byte for byte its block before item 7, its metadata adding only `steps`
and `block_count` (measured). `HonestRun::segment` writes the block's words, `JoinedBlock::new`
takes the application's shape and joins a copy a step, and `tests/segments.rs::interleaving` proves
the segment as one IVC step: 1,624,794 own columns, 344,105 of `2^19` elements at `ℓz = 21`
(computed by the assembly), the claim of one segment of one step accepted, two Nebula steps swapped
refused at step 1's ops chain, a changed `app_out` at step 5 refused by an application row with
every memory row holding. With item 6 the run of one step compresses with no V and no lookup. At
`2^21`, before item 5, V's phases took 0.074 s and the sum-check 0.48 s, against 3.81 to 4.77 s and
2.15 to 2.47 s for 263b323's 8 steps, and the proof is 99,261 bytes against 120,541. Step 0 took
0.159 s and the compression 14.6 s, 14.8 s in all, against 263b323's 8 steps and compression of 15.8
to 19.2 s and Starstream's 4.94 to 5.45 s (measured, release, `PGL_COMPRESS_PHASES=1`, one run at
1-minute loads of 6.3 to 22.4 beside a CI runner's build, with 21.8 GB free plus inactive and no
Lean build running). Its fold (`finish`) took 1.09 s, the setup 18.5 s and the verification 1.01 s;
the final proof is 176,572,021 bytes, its witness 344,807 elements, at a peak footprint of 37.4 GB
(measured). On item 7's branch before items 4 and 6, the one fold took 0.92 to 1.10 s against 2.29
to 2.47 s for 8 (measured). DR-033 computed 1.12 to 1.15 s against 2.21 to 2.36 s.

**The memory check on three copies over `F` (DR-033's item 2, H9's C2, 2026-11-23).** A segment's
challenge is three elements of `F`, one a copy, three lane-0 reads of its transcript
(`etaChallenges`). A tuple is one word `v + 2^32·t + 2^(32+W_ts)·g` (Lean `Tuple.word`), injective
below `q` on every geometry (`Geometry.FitsWord`), and each factor is `η_c − word`, so a running
product's step is one row `next = prod·f` with no column. A pad slot's fields and its write stamp
`wt′ = (1 − pad)·wt` are zero, so both its factors are `η_c` and the pad tuple enters RS and WS
alike (`Multisets.withPads`). The carry is 42 words and the step's control words 112. A slot holds 6
running products, `cnt` and `wt′`; `K`, the second pair and the factor words are gone. A copy fails
on at most `m` challenges (Lean `badChallenges_card`), three copies on `m³` of `q³`
(`copiesBadChallenges_card`), and Micro, Small, Medium, Large and the interleaving step get 147,
147, 145, 143 and 149 bits for their `S_max` segments (Lean `MemoryWasmBits`; 147.83 to 149.93
computed). Two copies give 94.72 to 98.96 (computed, Lean `two_copies_short`). The first plan's
block is 6,661 own columns and 6,653 rows (Lean `MemoryFirstPlan`). Small with 47 state words is
1,391,725 own columns and 1,423,864 rows, 261,908 ring elements with `F'`'s at `ℓz = 21` against
407,782 at 5df69ae, and the interleaving step 86,463 against 101,414 (computed by the emitter). The
joined Small block takes 419,937 elements at `ℓz = 22` against 565,811, and the interleaving step
100,498 at `ℓz = 19` against 115,449 (computed by the assembly). Lean emitted Small in 218 s at
7.8 GB and the interleaving step in 24.5 s (measured). `memory.rs`'s `HonestRun` writes the new
words, and its tests match Lean's two golden steps word for word. The Small fold (`finish`) took
0.961 and 0.959 s against 1.19 s at 5df69ae, and the interleaving step's 8 folds 1.93 and 1.98 s
against 2.48 and 2.34 s (measured, release, two runs each, one process a run, no Lean build
running, at 1-minute loads of 1.8 to 9.4 with 7.9 to 38.7 GB free). Small's final proof is
215,038,581 bytes, 512 for each of its 419,937 elements (measured).

**Field values packed, SuperNeo's layout (DR-033's item 4, 2026-11-23).** Lean's span layout
(`spanLayoutC`, `Implementation/Folding/Lane/Computation/Layout.lean`) packs every column's digits in column order, as
SuperNeo's `SlotLayout.layout` packs coordinates (`bounded_depth/layout.rs` and
`Layout/LowNormSlot.lean` at `2e4818e`): `F'`'s columns `1` to `head − 1` on 41 lanes each, then
own column `j` by its `Span`, `Field` on 41 lanes and `Lane` on one, lane `λ` coefficient
`λ mod 64` of element `⌊λ/64⌋` (`spanPlace` gives a column's first lane and width). A field value
may straddle two elements, and a column whose lanes end past `64m` has width 0. `Span::Element`
went, and `Span::Field` takes its word in `pp/layout`, so every `pp` is the same and the witnesses
move. `spanElements` is `⌈(41(h − 1) + L + 41F)/64⌉`, so at v1 the spans take at most 130,145,567
lanes past `F'`'s 4,072,161 (`v1LaneFits_room`), and `V1FieldSpanStep` is the non-vacuity of a
field value from coefficient 33 of element 63,627 to coefficient 9 of element 63,628. In Rust
`Layout::from_spans` is the closed form, `LaneAssembly::new` counts lanes, `Application::fields`
is v1's reference spans, and the converter's and the memory block's spans are `field` in their
JSON. The prover reads an element by its pieces (`Owners::pieces`), one a column with lanes on it,
of pattern `P_{k,c} = Σ 3^i X^{−t}`, when it has at most 8 and their patterns are among the first
256: each pattern's pieces add `P · Σ μ(c) w_k`, a scaled sum a piece kept unreduced on its
thread, and the twisted reads take one dot product a piece. An element of more pieces, such as one
of 64 bits, keeps its block and its copies. On v1's reference layout every live element has two
or three pieces, of at most 104 patterns (`ivc_lane_base_case_is_leans`). Lean proves the
rewriting for any choice of pieces (`Pieces`, `blockC_eq_sum_pieceC`, `sum_blocks_pieces`,
`colDigC_pieces`, `LaneClaimsByElement`, `LaneTwistedReads`). The joined Small block takes 565,811
ring elements against 855,786 at 7ea693c, the memory block alone 407,782 against 626,816, the
interleaving step 115,449 against 178,883 and its memory block 101,414 against 157,384 (computed by
the assembly and the emitter). The reference block's final proof is 32,657,525 bytes against
50,960,501, the witness's 63,724 elements (measured, `vectors/ivc/`). Timed on Starstream's
segments at 1-minute loads of 3.0 to 15.1 (measured, two runs each, `tests/segments.rs`): the
Small fold took 1.303 and 1.288 s, against 1.553 s at 7ea693c, and the interleaving's 8 folds
2.48 and 2.34 s, against 2.72 and 2.70 s. With every element read by its block (pieces off, one
run each at loads of 6.8 to 13.4), the Small fold took 1.603 s, about what DR-033 computed for 41
lanes on the block's kernels (1.711 against 1.714 µs an aligned element), and the interleaving's
8 folds 4.20 s. So the pieces save 0.30 s on Small and 1.9 s on the interleaving (measured). The compression took 18.9 and 15.5 s for Small and 12.6 and 14.1 s for
interleaving at loads of 8.4 to 15.1, against 11.1 and 10.3 s at loads of 9.0 and 10.0. It commits
and opens the key's `2^21` blocks whatever the witness fills, so the layout does not change its
work (inferred), and the difference is the machine's (inferred). The key stays `2^21` until C2.

**SuperNeo's row `a·b − c + s^7` (DR-032, 2026-11-23).** The row of `F'` and of every IVC
application is SuperNeo's gate (`GatePolynomial.termData`, `bounded_depth/relation.rs`):
`ccs::row::terms` is `(1, [A, B])`, `(−1, [C])`, `(1, [S; 7])`, still 4 matrices and degree 7.
`StepBuilder<Row>`'s gates are `mul`, one row, `square = mul(a, a)` and `pow7`, with the
assertions `assert_mul` and `assert_pow7`; `mul_square` and `assert_mul_square` are gone, and so
are the two squares of a product. The lane prover reads the terms generically (`lin::prover::f_at`),
so no kernel changed; the term `a·b` costs one product less a point. Lean's `F'` is 95,434 columns
and 95,505 rows (Lean `laneFPrime_v1_sized`), a block's first own column 99,322 and first row
95,513: a product in `E` is 3 rows, one in `R_q` 127, and the sampler's digits, the one cubic
that did work, take 222 more rows a challenge. The memory block compiles a check with one product
into one row (`bilinearForm`, after SuperNeo's `directConstraint`): Small with 47 state words
is 1,619,431 own columns and 1,651,562 rows, 626,816 ring elements with `F'`'s at `ℓz = 21`, and
the interleaving step's 157,384 (computed by the emitter). The converter copies an R1CS row
`a·b = c` as it is, so the segments' general products lose their column `s`. The joined Small
block takes 855,786 elements at `ℓz = 22`, 4,549,838 rows and 48,510,753 cells, against 1,404,171,
5,086,714 and 55,224,483, and the interleaving step 178,883 at `ℓz = 19` against 240,756 (computed
by the assembly). The Small fold (`finish`) took 1.553 and 1.620 s against 2.726 and 2.818 s, and
an interleaving fold 0.303 to 0.321 s, its 8 folds 2.48 to 2.50 s against 3.45 to 3.55 s (measured,
release, one process each under `/usr/bin/time -l`, at 1-minute loads of 4.8 to 9.0 with 26.3 to
42.3 GB free, no Lean build running). The final proof of the reference run is 50,960,501 bytes and its compressed proof
117,523 (measured, `vectors/ivc/`, `vectors/compressed/`). Er, the binding threshold and MSIS do
not move (computed, `step_security.py`, `v1_security.py`).

**The span layout proved and in `pgl/pp` (DR-030's unit H7b2, U1 and U2, 2026-11-22).** Lean's
layout is DR-030's span layout (`spanLayoutC`, `Implementation/Folding/Lane/Computation/Layout.lean`): `F'`'s columns before the
block's first own column, 110,831, each on the element of its number in 41 digits, then own column
`j` by its `Span`, an `element` span on the next element and the `lane` spans packed 64 to an
element after every element span's (`spanPlace`), every later column on no lane. `v1LaneBase h8
seed B spans` takes it, with no `ℓz ≤ 21`; `V1LaneFits` adds one span an own column and
`110831 + E + ⌈L/64⌉ ≤ 2^21`; completeness takes that every lane column holds −1, 0 or 1 in every
valid witness (`Block.FitsSpans`, `spanLayout_laneEncodes`), and soundness nothing of the spans
(`laneFprime_v1_sound`). `v1Lane_knowledgeSound`, `v1Lane_complete`, the compressed theorems and
`V1LaneMemory`, `V1LaneMemoryBlock` hold for every spans and for `F'` at every `ℓz`, so `ℓz` may
exceed 21. Lean emits the package at `ℓz = 17`, and at a wider `ℓz` `F'` alone is that package
widened (`v1LaneAlone_eq_padCols`), so Rust's widening is inside Lean's theorems. The
knowledge error reads the 27 rounds and the degree, not `ℓz`, and stays 2^−120.01 (DR-030,
section 3, computed), and the key of `2^21` elements at κ = 17 keeps its 127.20 bits (section 4).
`V1LaneSpanStep` is the non-vacuity at `2^23` columns with a lane span. `pgl/pp` absorbs
`pp/layout` after `pp/ccs`: the head, then 0 a lane span and 1 an element span (`spanWords`,
`ppDigest`, `ppDigest_binds` with the words), golden's `[256]` included. In Rust
`Layout::from_spans` is Lean's closed form and `Layout::words` pp's words; `Layout::by_element` and
the stream-order `Layout::with_spans` went. `LaneAssembly::new(package, block, spans)` is the one
attachment, its CCS the least `2^ℓz` columns that hold the block's (`Application::elements` is v1's
reference spans), and `LaneAssembly::with_layout`, the feature `prototype` and its gates went. A
layout given lane by lane (`Layout::new`, the step's vectors) has no words, so its `pgl/pp`
absorbs none under `pp/layout`; `PpDigest::derive_lane` now takes the layout. Every pinned
`pp` moved: `golden/poseidon2/setup.json` (with `pp_layout`), `lane_golden/`, `lane_package/`
(with its `lanes` spans and a mixed layout that `tests::lane_ivc::ivc_lane_mixed_layout_is_leans`
matches cell for cell and in `pp`), `ivc/` and `compressed/`. The witness bytes did not change: a
column of no lane decodes to 0, as the padding is.

**The θ-only path deleted: v1 on the lane cube (DR-030's unit H6e, 2026-11-22).** v1's step is
DR-030's step on the lane cube and its IVC the lane IVC, at κ = 17 and `2^21` ring elements
(`Profile::V1`, read). The stacked step on the position cube is gone, with what only it used:
`stack/`'s keys, accumulators, bundle, verifier, prover and final checks (`StackKey`,
`StackAccumulator`, `StackAccInstance`, `Generators`, `StackBundle`, `StackSetup`,
`StackRunState`, `verify_stack`, `prove_stack`, `decide_stack`), `stack_ivc/` (`StackIvc`,
`StackIvcKey`, `StackFinalProof`, `verify_stack_ivc`), `StackAssembly`, `Setup`,
`PpDigest::derive`, the `StepKey` trait, `Profile::LANE_V1`, `ShapeError::NotSquare`,
`StepShape::{kl, row_bits, round_degree}`, the backend's stacked sessions (`open_stack_step` on a
`StackJob` of `StackInputs`, `open_decide` on a `DecideJob` of `DecideInputs`; `SPI_VERSION` stays
1, as at H6b, since no backend outside this crate exists), `lin::prover::Tables`,
`ccs::{claims, encode_entry, prover::tables}`, `par::Split`, `Secret::balanced_ternary_digits`,
wire kinds 1, 7, 8 and 9, and the families `stack_fs/`, `stack_run/`, `stack_golden/poseidon2/`
and `stack_package/` with their checkers. What the lane path shared moved into `lane/` and
`lane_ivc/`: DR-027's transcript, `StackTrace`, `StackTags` (now `StackTags::record`) and
`replay_proof` to `lane/schedule.rs` with `ROWS`, `T`, `reading_count` and `ell2`; the twist to
`lane/twist.rs`; the readings' stack, `Linear` and `v_acc` to `lane/reads.rs`; `equation_of` to
`lane/decide.rs`; the three checks and the fold to `lane/step.rs`; the prover body into
`lane/prove.rs::prove_on`, where the `Reads` trait, left with one implementor, became
`Readings::read_secret`; and the state hash, `slot_head`, the input slot, the block's run, the
pending assignment and the errors to `lane_ivc/`, where `StackIvcError` and `StackIvcReject` are
`IvcError` and `IvcReject`. `StepShape::new` is the lane cube's, every round has `kh` elements,
`Package::from_bytes` gives every package `Profile::V1`, `Commitment` takes a `LaneKey`, and the
public `Secret::lane_digits` is a column's encoding, which the timing probes and `ct_timing` time
(`lane::encode` on v1's layout there; dudect has not run on it again). `examples/full_step.rs`
and `examples/memory/` run the lane IVC, `full_step`'s fills sized to Lean's `v1LaneFits_room`,
20,241 own columns at `2^17` columns (read). The stacked tests went, except where they tested what
the lane path relies on too: the padding (`tests::padding`), the assembler's rules
(`tests::assembly`), an application that ignores a state value and the profile's refusal at v1
(`tests::lane_ivc`), golden's changed state and `w = 0` (`tests::state`), the golden circuit and
setup on the lane golden run (`tests::golden`), the builder's run (`tests/builder.rs`) and the
public API's bytes (`pgl-conformance/tests/wire.rs`), all moved to the lane path. In Lean, `Params.v1` is now κ = 17
and `m = 2^21` (`ℓn = 21`), the stacked step's `F'`, IVC, compression and vector emitters went with
their targets, and the memory block composes with the lane IVC (`V1LaneMemory`,
`V1LaneMemoryBlock`, `V1LaneFits`). Lean regenerated `params/v1.json`, `golden/poseidon2/setup.json`
and `lane_golden/poseidon2/` at κ = 17, `lane_fs/tags.json`'s two v1 cases, and the theorem names
of `memory_package/memory_v1.json` and `lane_package/fprime_v1.json`; `circuit/`'s stacked check
and fold went. Every byte of `ivc/`, `compressed/` and `lane_package/`'s binary files is the same.
The sections dated before this one, and the design sections after them, describe the stacked step
as it was then, and their numbers are as measured then.

**The prototype behind a feature, and dudect on the lane kernels (DR-030's unit H6f,
2026-11-22).** `LaneAssembly::with_layout`, `Span`, `Layout::with_spans` and the two errors only
they give (`AssemblyError::Spans`, `AssemblyError::Elements`) build only with protogalattice's
non-default feature `prototype`, which `crates/pgl-starstream/` turns on. Their docs say that a key
built on them is outside Lean's theorems. The default build and the wasm builds
(`--no-default-features`) do not have them: a crate that names them fails to build there. A
workspace build turns the feature on for every member, so CI also lints protogalattice alone. The
feature goes when H7b2's units U1 and U2 prove the span layout. The ignored test
`src/tests/ct_timing.rs::ct_timing_lane_prover` times, all zero against random, the kernels on
secret words added since H6b, beside `commit_blinded`: `Secret::lane_digits` at one lane and,
inside `lane::encode` on v1's layout, at 41, `Secret::<Scaled>::add` with `value`, `Secret::dot`,
and `lane::twisted_reads` on v1's layout, where every element is aligned. `range_bound` only moved
its reduction into `reduce_wraps`. On a layout with packed elements the claims and the twisted reads
also multiply the unblinded witness (`Products`), which no case times; v1's layout has none.
`timing/` reaches only the public `Secret::lane_digits` and the commitment's ring products. dudect
has not run in full on these kernels. Two smoke runs at a load of 2.7 to 3.0 ran every kernel
(measured). At `PGL_CT_ROUNDS=1000` the scaled sums gave max |t| 8.2 and failed, and at 10,000
every kernel gave at most 1.8. Neither means anything on a loaded machine. The full run takes about
6.2 minutes after its build (computed from the second smoke's times).

**The stacked step on one slot (DR-027, 2026-11-18).** v1's step is DR-027's stacked light step:
after DR-015's sum-check each instance sends 6 values and one stacked claim of 2 ring elements,
the fold runs on 2 rows with `t = 1`, and the accumulator carries its multipliers by their
generators, 1,412 elements of `F_q` at v1. v1 drops DR-020's refresh, so the IVC has one slot:
an accumulator takes at most 64 folds, and a run has at most 64 steps. v1 has one step size,
`2^20` (DR-028), and κ = 16 (DR-031, 2026-11-20). Rust's step is
`crates/protogalattice/src/stack/` and its IVC `crates/protogalattice/src/stack_ivc/`, over Lean's stacked `F'` (`vectors/stack_package/`). The
cutover's units F1 and F2 deleted Rust's refresh and today's step (`step/`, `run/`, `ivc/`,
`merged.rs`, `fold.rs`), and switched the conformance, hash and fuzz crates to the stacked
vectors. Sections dated before 2026-11-18 describe today's step, its refresh and the two slots,
and their numbers are as measured then. Every measurement below that names neither κ = 16 nor
DR-031 ran at κ = 18, DR-022's rank, which DR-031 lowered to 16 on 2026-11-20.

**The verifier on the lane cube (DR-030's unit H6a, 2026-11-22).** `crates/protogalattice/src/folding/`
is DR-030's step on the lane cube, its verifier and its final check on a public witness, beside
the stacked step, which stays v1's until unit H6d deletes it. `StepShape` carries where the CCS's
rows live: `StepShape::new` is the stacked step's square CCS, and `StepShape::lane` takes a
`CcsSummary::unpadded` of `2^(ℓ₀+ℓ₁)` rows, one a lane, and `2^ℓz` columns, with `kl = kh`,
`row_bits = ℓ₀ + ℓ₁` and κ up to 17. The parameter words stay one function, with `m = 2^ℓ₁`, and
the stacked shape refuses a summary that is not square. The lane step reuses the stacked step's
statement, rounds and schedule (`laneChallenges` is DR-027's transcript at `kl = kh`), the proof's
decoding, `stack_cf` for the readings' stack, the twist, the accumulator's equation, the three
checks with the public term at `ρ` (`laneFinalVC`) and the fold. Its own pieces are the layout
(`Layout`, `decodeLaneC`), the accumulator `(cm, r, λ⃗, μ_0, K, Ŷ, β, e, u)` and its digest
(`laneAccBytes`), the readings with `e_0` (`laneCfOfC`), `μ_0' = laneWt0C` and `K' = laneWtKC`
from the twisted read, two ring products a weight, and the claims on the lane cube from each
column's value `Σ_i 3^i X^{−t_i} w_{k_i}` (`laneValC`, `colDigC`). Its key, accumulator and bundle
are wire kinds 11, 12 and 13. `src/tests/lane.rs` passes on every case of `lane_fs/`, `lane_run/`
and `lane_golden/poseidon2/`. The prover (H6b) and the IVC and package (H6c) are not here.

**The prover on the lane cube (DR-030's unit H6b, 2026-11-22).** `prove_lane(&setup, &cpu, &mut
state, z)` is `laneHonestStep`, and `decide_lane` is `laneDecide` on the run's resident witness,
through the backend. `LaneSetup` is public. It takes the application at its own sizes and pads its
rows to the layout's `64 m` lanes (`FqCCS.padRows`). A seeded setup's `pgl/pp` is DR-011's digest
of the seed, κ, `2^ℓ₁` and the unpadded `ccsWords` (`pp_laneFprimeIVC`), which gives golden's pp.
The prover body is the stacked step's, `stack::prove_with`, made generic over the readings (`Reads`),
with the claims at the rows' point, `ρ_hi` or the whole `ρ`. `ProverRounds`, the schedule,
`prover::{padded, commitment, export_witness}` and the position rounds
(`lin::prover::position_evals`) are shared too. The stacked step's bytes are unchanged. The
backend gains `open_lane_step` and `open_lane_decide` on `LaneJob` and `LaneDecideJob`.
`SPI_VERSION` stays 1, as before, since no backend outside this crate exists. The CPU stores
`w₁ = encodeLaneC z`, since a lane takes one digit of a column. A column that does not fit its
span adds 1 to round 0's value at 0, so the step fails with `RoundSum`. On every assignment that
fits, `w₁` is Lean's. No table spans the whole cube in E. The 6 coefficient rounds act inside each
ring element's 64 lanes: `w₁`, `w₀` and the rows `M_l z` are one ring element a position, in F_q.
The accumulator's terms summed over the positions are 64-slot tables, the witness claim's from the
carried claims, and the matrix claims' from `e_a = Σ L_b(t) H_{b'}(p)`. After them every table has
`2^ℓ₁` entries, the secret ones kept to the live positions. The matrix claims' rows read each
column's 2s twisted reads `κ_i(c)`, from 4s twisted copies `tw(ê_b(β_lo)) ω · w_k` an element, by
`Products`. The claims at a point are `Σ_k B_k · w_k` with public blocks `B_k`, 2s products an
element, unreduced in tiles. Every case of `lane_fs/step.json` proves byte for byte, and every step
of `lane_run/` and `lane_golden/poseidon2/` proves byte for byte through `prove_lane`. At v1, κ = 17
and `2^21` elements, a step of golden's application takes 57 to 68 ms, with a peak of 1,311,817,728
bytes of resident memory (measured) against 1,543,664,640 (computed). A packed fill of `2^20` bit
columns on `2^14` elements takes 134 to 138 ms, with 1,653,243,904 bytes (measured) against
1,769,996,288 (computed). Both ran on the Apple M5 Pro at 18 threads, at a 1-minute load of 1.5
to 2.5 (`src/tests/lane.rs::lane_step_at_v1`, `…::lane_packed_step_at_v1`, ignored, in release,
under `/usr/bin/time -l`). `…::awkward_layout_proves` proves three steps on a layout with packed
bits, a column across two elements, sparse lanes and columns of width 0 that a row reads, on 1
and 3 threads, and checks the claims by element against the claims by column. The lane prover adds
one crossing, `LaneInputs::stage_assignment`'s `expose`: its `Claims` sites are the shared body's,
and its commitment, public state and export are `prover.rs`'s, where `StackRunState`'s export
moved (`tests/ct_boundary.rs`). No one has read the new kernels' release assembly or run dudect on
them. The IVC and the package (H6c) are not here.

**The IVC on the lane cube (DR-030's unit H6c, 2026-11-22).** `crates/protogalattice/src/lifecycle/`
is v1's one-slot IVC over DR-030's step, on Lean's `F'` on the lane cube (`vectors/lane_package/`),
beside the stacked IVC until unit H6d. `Ccs::from_bytes` keeps the words' rows and columns apart
(`Ccs::unpadded`, which is `Ccs::new` when they are equal), so `Package::from_bytes` loads a CCS of
`2^27` rows and `2^17` columns, and a package's profile is its CCS's: the square stacked `F'` is
`Profile::V1`, and `F'` on the lane cube `Profile::LANE_V1`, κ = 17. `LaneAssembly::new` attaches
an `Application`, a `StepCircuit` or a `LeanBlock`, as Lean's `assembleCells` with `M = 2^ℓz`
columns, the interface from the package (`laneInSlot`'s head is `stackInSlot`'s), and refuses a
block that does not fit (`V1LaneFits`). It shares the block's checks, the placement, the CCS and the
setup check with `StackAssembly` (`assembly.rs::Attached`), and each refuses the other's package
(`AssemblyError::Cube`). Its layout is v1's, `Layout::by_element(2^ℓz, 2^ℓ₁, 41)`
(`elemLayoutC ℓz (2^21) 64 41`): column `c > 0` on element `c`, its 41 digits on coefficients 0 to
40. `LaneIvcKey::new(assembly, seed)` is a seeded `LaneSetup` on it, whose pp is
`pp_laneFprimeIVC`'s, as `PpDigest::derive_lane` gives it from the CCS, `m` and the seed.
`LaneIvc::{start, step, finish}` and `verify_lane_ivc` are `LaneIVC.proveStep`, `prove` and
`verify`. They take the stacked IVC's errors (`StackIvcError`) and reasons in Lean's order
(`StackIvcReject`, which `LaneIVC.verify` returns as `StackIVC.IVCReject`), and share its state
hash (generic over `StepKey`, which now gives its pp), its input slot (`input_slot`), the block's
run (`run_block`, where `Reason::NextState` crosses for both) and the pending assignment. A run's
witness leaves the backend through `prover::into_rings` for both run states, one `Reason::Export`
site (`tests/ct_boundary.rs`). The final proof is wire kind 14: `U_n`'s 1,978 words, the input
state, the bundle's body and `U_{n+1}`'s witness up to `LaneSetup::live_elements`, the elements
the assembly's columns reach, 62,643 for the reference block (`vectors/ivc/ivc_v1.json`). `src/tests/lane_ivc.rs`
checks `F'` alone against `fprime_v1.json`, the reference block's assembly against Lean's (its
words, its block cells against `region.bin` cell for cell, `pp`), and the base case from the seed
and `z0` alone (`u_⊥`'s digest, `h_in`, `x` and the base step's assignment, word for word). On a
circuit of one row on `2^17` rows and `2^11` columns under κ = 2 it runs 64 steps and refuses the
65th, gives every malformed final proof its reason, and refuses every foreign setup, one on a
layout of 40 digits among them. `pgl-conformance` runs `lane_run/` and `lane_golden/` through the
public API on any backend, and `lane_fs/`'s verifier cases from public data. At v1, on the
reference application, a setup takes 4.03 to 4.15 s, a fold 0.516 to 0.563 s (steps 2 to 7, three
runs; the first fold, from `u_⊥`, 0.383 to 0.390 s), `finish` 0.50 s and the verification of a
3-step proof 0.212 to 0.213 s (measured). A fold's peak is 1,707,366,400 bytes (computed,
`lane_step_bytes`), and the process's peak footprint 2,303,559,792 to 2,305,034,376 bytes with one
setup (measured), 2,166,245,344 for the 64-step run with the key and the setup, which took 40.5 s
(measured). The 3-step final proof is 56,853,109 bytes, 56,822,272 of them the witness (measured,
and `110,981 · 512` computed). The stacked fold of the same application at `2^20` takes 0.224 to
0.231 s (measured, `stacked_step_time_at_v1`, one run). All ran on the Apple M5 Pro at 18 threads,
at a 1-minute load of 1.5 to 3.8 (`src/tests/lane_ivc.rs::{lane_recursive_step_time_at_v1,
ivc_lane_three_steps_at_v1, ivc_lane_cap_at_v1}`, ignored, in release, under `/usr/bin/time -l`).
The compression on the lane cube, the examples and `vectors/ivc/` moved in unit H6d (below).

**The lane fold's cost (DR-030's unit H6c, 2026-11-22).** The fold above took 2.3 times the
stacked one. Timed by phase (temporary timers, median of steps 2 to 7, measured), it took 481 ms
against the stacked fold's 197: the twisted reads 144, the commitment 141, the move to the position
tables 61, the coefficient rounds 55, the claims 39 and the position rounds 26. Five things were
waste, and are gone with every proof byte the same. (1) The twisted reads took an element's `4s`
copies, 16 ring products. An element whose lanes are all one column's is aligned, its part of the
column's value `P · w_k` for a public pattern `P` (`Owners::pattern`; v1's layout has one), so it
is read as `Σ_t tw(g_{i,b} P)_t cf(w_k)_t`, 8 products in E a coefficient (`Secret::dot`,
`ctAtC_mul_eq_sum`), and the claims add each pattern's `P · Σ_k μ(c_k) w_k`, 64 word products an
element (`Scaled`) and one ring product a pattern. An element of several columns keeps its copies
and blocks. (2) The position rounds' public tables, `eq(·, α_hi)`, `H_0`, `H_1`, `ẽ_0` and `ẽ_1`,
spanned the `2^21` positions, made on one thread and halved whole. The accumulator's term is now
`T_+ eq(r_hi, ·) + T_− eq(r̄_hi, ·)`, and each round makes its three eq tables on the kept positions
alone (`sumcheck::eq_prefix`), the bound coordinates a factor. (3) `w₁` covered the `2^17`
elements that hold a lane, not the 110,981 the assignment reaches (`LaneInputs::live_elements`).
(4) Every round summed the range term, of degree `2b = 4`, at `kh + 1 = 9` points: it is summed at
5 and extended (`lin::prover::extend`), and `F` on the rows' elements alone. (5) A slot's entry
reduced 64 products in E (`entry` is now `Secret::dot`), each row's reads were made twice, the
column weights took a product in E a cell, `laneWtKC` took 64 ring products a weight for one, and
the late rounds started 18 threads for a few entries (`par::threads_for`). The stacked step shares
(4)'s position kernel and (5)'s entries, eq tables and threads, its bytes unchanged. In the same
window the lane fold takes 179 ms and the stacked 193: the commitment 120, the coefficient rounds
27, the claims 8, the twisted and row reads 7 and the position rounds 7, at a 1-minute load of 5.7
to 6.9 (measured). Without the timers an IVC step takes 0.204 to 0.211 s on the lane cube and
0.221 to 0.225 s stacked, 23 and 25 ms of them `F'`'s witness program and row check, at a load of
9.9 to 11.5; `finish` takes 0.18 s, the 3-step final proof is the same 56,853,109 bytes, golden's
step at v1 6 to 7 ms (was 59 to 73) and the packed fill's 74 to 77 ms (was 132 to 137), at 8.6 to
9.2 (measured). A fold's peak is 1,402,144,832 bytes (computed, `lane_step_bytes`), and the
process's peak footprint 2,087,077,832 (measured). DR-030 prices this fold's 110,981 aligned
elements at 0.193 s (computed); the commitment is 1.08 µs of an element's 1.61 µs (measured). The
kernels' rewritings are linear identities and `ctAtC_mul_eq_sum`; no Lean theorem states them as
kernels, and no one has read their release assembly or run dudect on them.

**The compression on the lane cube (DR-030's unit H6d, 2026-11-22).** DR-028's compressed final
proof now covers runs of the lane IVC, and the stacked IVC keeps only its uncompressed final proof
until a later unit deletes it. `compress_lane_ivc(&prover_key, &[(&LaneIvcKey, &LaneFinalProof)])`
runs each run's last fold (`LaneLastFold`) for its `U_{n+1}` and proves one argument;
`verify_lane_ivc_compressed(&vk, &[RunStatement], bytes)` checks each run's widths and steps, the
decoding, each last fold, then the argument, in the order of `Implementation/IVC/Verifier/Final.lean`'s
`CompressSetup.game`. The bytes are wire kind 15, each run's last fold as kind 14 holds it, then
the argument as before; kind 10, the stacked runs', is retired. The claims are
`Implementation/Folding/Lane/Computation/Compress.lean`'s. A run's point is its accumulator's whole `r ∈ E^{27}`, so
`Evaluation` is `ω^κ · conjugate(eq(r_lo, ·))` and the closed part's prefix equality reads
`r_hi`. `Eval_K` is `conjugate(eq(r_lo, ·)) · X_0` in `E^64` (`ring::multiply`) and `Eval_A` the
lane cube's claims at `u = 0` (`lane::decide::claims`, which equals `secret_claims` at `u = 0`).
`ClaimCheck` puts `g = eq(λ⃗, bits(0)) + eq(λ⃗, bits(s + 1)) μ_0` on `Eval_K` in place of `G_0`
(`Run::scale`, `laneScale`), and adds `u · μ_m(0)` over the `2^27` rows to each `Eval_A`. The
prover's weights add each column's `Σ_m ω^{κ+1+m} μ_m(c)` times `3^i` at `X^{−t}` of each digit's
lane `(k, t)`, and the verifier's matrix part is one pass over each run's lanes for the digit
weights `Σ_i 3^i eq(β, k_i) conjugate(form)(t_i)` and one over its cells, with `eq(r, y)` from the
tables of `r_lo` and `r_hi`. At κ = 17 the key polynomial has `6 + 21 + 5 = 32` variables, the
17 rows padded to 32, and its `17 · 2^27` cells take 18.3 GB (computed). Akita's planner at
`d50f700`, built in release with `catalog-gen`, wrote `key32_v29.aks` (key 32, `W` 28, `V` 29),
`key32_v30.aks` (32, 29, 30), `key32_v31.aks` (32, `29..=30`, 31) and the tests' `key20.aks` (20,
16, 16) in 508, 278, 288 and 105 s, four at once on 18 cores at load averages of 10 to 13
(measured), and `key30_*.aks` and `key19.aks` are gone. The pins are `key32.vk`, 1,566 bytes, and
`key20.vk`, 552; committing v1's key takes 11 to 15 s at a peak footprint of 19.8 to 22.3 GB
(measured, `the_production_pinned_key_is_the_key_of_the_seed`). The error is 121.08, 121.06,
121.03 and 121.02 bits for one to four runs and 119.99 for 129, which the layout refuses
(computed, `the_error_is_leans`; Lean `v1_error_128`, `error_gt_v1`). The small tests prove toy
runs on the lane cube, `2^6` elements on a random layout whose columns cross elements, under the
tests' key of 512 blocks, and the compressed final proof's tests take the lane IVC's tiny runs
of κ = 2. `examples/ivc_vectors.rs` and `compressed_vectors.rs` run the lane IVC,
and `full_step.rs`, still stacked, has no compression phase. Measured 2026-11-22, once each, on
the Apple M5 Pro: `vectors/compressed/`'s run of 64 steps is 117,452 bytes, 30,832 of its last
fold and 77,321 of Akita's opening, and its emitter took 45.8 s at a peak footprint of 39.0 GB
(load 4 to 6).

**Starstream's segments on the lane IVC, a prototype (DR-030's unit H7b1, 2026-11-22).**
`crates/pgl-starstream/` reads one segment of a Starstream run as H7a exported it from
SuperNeo's prover (`export/FORMAT.md`; the patches on Starstream `5f5e305` and SuperNeo
`e57744b` are in `export/`) and makes its `Application rows` one block of our rows through
`StepBuilder<Row>`, which gains the assertions `assert_mul_square` and `assert_pow7` and a form
from its terms. A bit row is `Row.bit`, its repeats dropped; a linear row is `Row.output`;
`a·b = 0` is `Row.zeroProduct`; a product with a factor `α + βx` of a bit `x` is one
`Row.timesSquare`; an S-box chain whose `x2`, `x4` and `x6` no other row reads is one native
`e^7 = x7`; any other product is `Row.twoSquares`, 2 rows and a new column. The words no kept row
reads go. An interleaving segment's 8 Nebula steps are 8 copies of the rows in the one block, copy
`k + 1`'s `app_in` on copy `k`'s `app_out` columns. The layout puts each bit, each word whose
family the application declares `Boolean` and each operation-slot word on one lane, 64 to an
element, and every other column on an element of its own in 41 digits.
`LaneAssembly::with_layout(package, block, spans)` attaches it: `F'`'s columns on v1's rule, the
block's spans (`Span`) from the next element on, and the least `2^ℓz` columns that hold the
block's, at least the package's (`AssemblyError::{Spans, Elements}`). `LaneAssembly::new` is v1's rule, as
before. `F'` does not read the layout, so the IVC on the lane cube runs on it unchanged.
**Nothing here is proved.** Lean's assembly, its fit and the IVC's knowledge soundness are for
`elemLayoutC` with `ℓz ≤ ℓ₁` (`v1LaneBase`), and here `ℓz` is 22 (H7b2's units U1 and U2 have since
proved them on the span layout at every `ℓz`, with no change of the knowledge error, which reads the
27 rounds and the degree, not `ℓz`); `pgl/pp` holds no layout words
(DR-030, Open item 7); and the block has no memory: the slot words are free private inputs that
only the application's rows read, and the IVC's 4-word state passes through, `z_{i+1} = z_i`, so it
does not bind the application's state words. The Small WASM segment (`Utxo(0)` of the create
transaction, 2,962,956 R1CS rows) becomes 2,931,208 rows and 2,654,048 columns: 1,961,280 bits
with 34,944 repeated bit rows dropped, 59,136 words declared `Boolean`, 403,200 slot words, 9,912
native S-boxes whose 29,736 intermediates go, 32,928 general products, and 258,335 unreferenced
words dropped, H7a's counts. Its 2,423,616 lanes and 230,423 field values take 268,292 elements,
379,123 with `F'`'s, of `2^21`, at `ℓz = 22`. The interleaving segment becomes 657,028 rows and
819,265 columns, 8 copies of 46,722 bits, 34,576 slot words and 5,664 native S-boxes, with 224 state
words shared: 179,035 elements, 289,866 with `F'`'s, at `ℓz = 20` (computed by the converter and the
setup). For WASM a setup (the key and its prover setup) took 12.5 s, a step 0.166 s without a fold
and 0.976 s with one, `finish` 0.850 to 0.885 s, the verification 0.589 to 0.610 s, and the final
proof is 194,141,813 bytes, 194,110,976 of them the witness; the peak footprint was 6,566,892,944
bytes. For interleaving: 5.1 s, 0.055 s and 0.584 s, 0.548 to 0.552 s, 0.481 to 0.495 s,
148,442,229 bytes, and 4,224,929,320 bytes. All measured, on the Apple M5 Pro at 18 threads, at a
1-minute load of 3.2 to 5.0 (`tests/segments.rs`, ignored, in release, with
`PGL_STARSTREAM_EXPORT`, under `/usr/bin/time -l`). A second run at a load of 9.6 to 10.9 took 13 to
24% longer. Starstream's own proof of the same transaction took 0.96 s for `Utxo(0)`, 3.06 s for
interleaving and 5.28 s for its three segments, a setup of 87.7 s, 349,139 compressed bytes and
57 ms to verify, with SuperNeo's memory step, at a load of 14 (H7a, measured). Ours has no
memory, and these final proofs carry the witness, since the runs here were not compressed
(`compress_lane_ivc` landed beside this unit). With DR-029's block, a
Small segment takes 1,374,521 elements (DR-030, section 4, computed) against these 379,123. Unit
H7b2 adds that memory block at Small geometry, binding the slot words and the state, the layout's
words in `pp`, and the knowledge theorem for a per-circuit layout with `ℓz` above 21.

**The memory block's honest prover (DR-030's unit H7b2 U5, 2026-11-22).**
`crates/protogalattice/src/circuit/memory.rs` computes the words that DR-029's memory block reads, as
Lean's honest prover writes them (`Honest.witness`). Rust still builds no row of the block.
`HonestRun` runs one segment at a time from the start carry. Its inputs are the records Lean's
witness takes, each slot as the bits of its lane (`StepRecords::encode` from `OpSlot`s and
`ScanSlot`s, as `encodeOp` and `encodeScan` write them), and the application's words. From them
it computes the segment's proposal, `η`, the three chain links, the products over `K × K`, the
factor words, `cnt`, the start products and the difference and timestamp bits. It computes on
`Word`s, `Secret<Fq>` for a proof and `Fq` for a test, with the ring's arithmetic alone. Poseidon2
runs on the words, and ripple adders on bits give the differences and the timestamps. It branches
on the geometry, a slot's index and a step's place in its segment, never on a value. The
verifier's half builds without `prover`. It holds `MemoryPlan` with `D_init` and the start carry's
words, `state_digest` (`stateWords`) and `claim_checks` (`ClaimChecks` of `Link.lean`). From the
records that `vectors/memory_package/`'s two steps hold, the prover rebuilds both steps' words,
their states and the carries word for word, on public values and on secrets
(`src/tests/memory.rs`), and `ivc_lane_memory_segment` proves the golden segment on these words. A
changed write, its words rebuilt honestly, fails the close's product row. On H7a's Small export
every one of the Small block's 2,155,510 rows holds on the prover's 1,409,803 words, `z_{i+1}` is
the digest of the output state and the run's carry, and the claim passes `claim_checks` at the
export's final timestamp of 854. The prover took 0.015 s and the block's program with its row
check 0.13 s, at a peak footprint of 2.11 GB with the block loaded, at a 1-minute load of 2.1
(measured, `tests/memory_small.rs`, ignored, in release). The difference words of the 854 active
slots are the export's. No row reads a pad slot's difference, and there Lean's witness writes
`wt − 1` where the export has 0. So the drift that the plan's risk 2 names, Lean's port at
SuperNeo `4630ccf` against the export from `e57744b`, fails no row at Small. Two things stay
open. A claim's final carry words are secret on the prover's side, and making them public needs a
`Reason` of their own (unit U7 added `Reason::FinalCarry`). dudect has not run on the prover's
functions.

**The memory block joined to an application's cells (DR-030's unit H7b2 U3, 2026-11-22).**
`formal/ProtogaLattice/Implementation/Nebula/Circuit/Joined.lean` states the block that Starstream's segment needs,
DR-029's memory block and then cells that Rust attaches (a `CellBlock`) and Lean never sees.
`MemoryApp.joined` has the memory block's own columns, then the cells' own, and the memory block's
rows, then the cells'. The cells sit on the joined block's local columns. `CellBlock.ReadsView`
lets a cell read column 0, the column `9 + w` of a witness word `w` with a view variable
(`MemoryApp.viewVar`, the application's words from `Words.memoryCount` and every operation slot's
113 words from word 135), or one of the cells' own columns, from `9 + k` for the memory block's `k`
own columns. By `joined_valid_iff` the joined rows hold exactly when the memory block's rows hold
on its part of the witness and the cells hold, and by `joined_next` the forms of `next.bin` give
`z_{i+1}` on the joined block too. The joined model (`joinedModel`) is a step of the application's
model on the decoded view, its slots well formed, at which the cells hold with some values of their
own columns, or an idle step. `joined_refines` proves that the joined block refines it, and
`V1LaneMemoryJoined` is `V1LaneMemory` for the joined block of every valid plan, application and
cells that read the view, on spans on which it fits. Starstream's `app_in` and `app_out` are the
memory block's `appIn` and `appOut` words, so `checks[0]` and `checks[1]` bind them into `z`. The
memory block's spans (`MemoryApp.spans`) put the bit words, from the first operation slot to the
last segment bit, on lanes and every other own column on an element, and `spans_fit` proves each
lane column a bit in every valid witness. The joined block takes the memory's spans and then the
cells' (`joined_fitsSpans`, where the cells' fit is their hypothesis), and `v1LaneFits_spans` gives
both fits at v1 from the geometry's bit words and the blocks' sizes. `memory_v1.json` and
`memory_<name>.json` carry the spans as runs (`spans`), so Rust loads them and does not compute
them. `LeanBlock::from_bytes` reads only the binary files, so the added field changes nothing it
loads. On the first plan, no cells and one row `pad · pad · pad = pad` on slot 0's pad
(`MemoryApp.noCells`, `MemoryApp.padCells`) read the view and fit from `2^17` columns, and that row
holds on every valid memory witness (`FirstPlan.joined_nonvacuous`, Lean `MemoryFirstPlan`). At
Small with 47 state words the spans are 1,109,270 lane and 1,014,109 element columns, which with
`F'`'s take 1,142,273 of `2^21` ring elements at `ℓz = 22` (computed by the emitter). The plan's
1,137,653 counted `cnt` as nine lane digits, as the census does. The block has one `cnt` word a
slot, 4,620 elements more. Lean emitted Small again in 219 s at a peak memory footprint of 6.69 GB,
at a 1-minute load of 1.8 to 2.3 (measured, one run under `/usr/bin/time -l`). Its CCS, witness and
next files are byte-identical to U4's, and so are its span runs. The first plan's emission took
206 s and 200 s, and both runs wrote the same files (measured). Only `memory_v1.json` changed, by
its spans and two theorem names. Rust's joined attachment (U6) still has to place the cells' rows
after the memory block's used rows and their own columns after its own, refuse a cell outside the
view, and load the memory's spans from the metadata.

**Rust's cells of the memory block and the joined block, in Lean (DR-030's unit H7b2 U3b,
2026-11-22).** Rust attaches no rows, only cells, so
`formal/ProtogaLattice/Implementation/Nebula/Circuit/JoinedCells.lean` states the cells it attaches.
`MemoryApp.memoryCells` is the memory block's rows compiled on its own rows and local columns
(`compileCells`), each cell as its row, column and value. The emitter now writes `ccs.bin` from
those cells (`cellsCCS`), and `ccs_memoryCells` proves that Rust reads them back as `memoryCells`.
`MemoryApp.joinCells` is the memory block's cells and then an application's cells `C` on the joined
block's columns, their rows after the memory block's used rows. The blocks these cells define
(`Block.ofCells`) have the memory block's and the joined block's own columns, used rows, valid
witnesses and next state (`memoryCells_block`, `joinCells_joined`), through the lemmas behind
`compile_eq` (`rowSum_formRows`, `Lin.eval_toForm`). The memory block's cells meet the assembler's
invariants (`memoryCells_wellFormed`), and the joined cells do when `C`'s cells read the view and
are in order, nonzero and on `C`'s used rows (`joinCells_wellFormed`). `V1LaneMemoryBlock` and
`V1LaneMemoryJoined` now compose with `v1_laneAssembleCells`: the assembly on cells of `F'` alone
and these cells is the CCS of v1's IVC with the block they define, and `V1LaneMemory` holds for that
IVC. `V1LaneMemoryJoined` takes the joined cells' invariants as a hypothesis, the ones the assembler
checks, and `MemoryFirstPlan` adds that the joined cells of no cells and of the pad's row meet them.
`vectors/memory_package/joined_pad.bin.xz` holds the joined cells of the pad's row on the first
plan, 2,241, 6,478, 7,903 and 154,963 by matrix (computed by the emitter), for U6's join to match
cell for cell, and `memory_package_check.py` rebuilds them from `ccs.bin` and checks every joined
row on both golden steps. Lean emitted the first plan twice, in 200 s and 218 s at a peak footprint
of 114 MB, and both runs wrote the same files (measured, under `/usr/bin/time -l`). Every committed
file is byte-identical, `ccs.bin` included: the old CCS compiled the rows on 16,384 columns and the
new one on the block's 8,391 local columns, and no form has a term between them.
`tests/Exec/ExecMemory.lean` was split, and the model's targets moved to
`tests/Exec/ExecMemoryModel.lean`.

**The memory block joined to a Starstream segment's cells in Rust (DR-030's unit H7b2 U6,
2026-11-22).** `JoinedBlock::new(memory, geometry, cells)` (`assembly.rs`) builds Lean's
`MemoryApp.joinCells` from Lean's memory block, a `LeanBlock`, and a `StepBuilder<Row>` circuit of
state width 0 whose first private inputs are the memory block's words in Lean's order. Each matrix
holds the memory block's cells, then the circuit's on rows after the memory block's used rows. A
circuit column goes to 0 for the constant, to `9 + w` for word `w`, and after the memory block's
own columns for the circuit's own, an increasing map, so the cells keep the assembly's order. A
cell outside the view (`CellBlock.ReadsView`) is refused with `AssemblyError::View`, and so is a
circuit of another row kind or of a state. `Application::Joined` attaches it with
`LaneAssembly::new` on `JoinedBlock::spans`, the memory block's spans and then the circuit's. Its
`execute` runs the memory block's program on the words and the circuit on every private input, and
both check every row. `LeanBlock::from_bytes` now takes the metadata's span runs, and
`LeanBlock::spans` gives them. In `crates/pgl-starstream/`, `Segment::read` also reads the memory
trace, the program's images, the geometry and `run.statement`, and `Segment::memory_words` gives
each step's memory words from U5's `HonestRun` on those records. `Block::new` builds the
application's rows on the memory block's words. Slot `j`'s word `k` is word `135 + 113 j + k`,
`app_in` and `app_out` are `Words.appIn` and `Words.appOut`, and any other word of SuperNeo's
memory step is refused (`ConvertError::View`), after a check that the export's slots and their
fields are the geometry's. The application's private words follow the memory block's words, the
lanes first. H7b1's lane spans for the slot words, its copies chained in one block and its
pass-through `z_{i+1} = z_i` went, so the interleaving segment's 8 Nebula steps are 8 steps here.
`Block::join` checks the memory block's word count and joins. On the first plan a toy circuit holds
on the honest words of both golden steps, a wrong slot word or a cell that disagrees with one fails
a row, a cell on the carry, a scan word or the last factor word is refused, and the joined
assembly is the memory block's assembly and then the cells (`tests::assembly::joined_block_*`).
The join of Lean's pad row is Lean's cross-check `joined_pad.bin`, the `joinCells` of `padCells`
(unit U3b), cell for cell in all 171,585 cells (`joined_block_is_leans_join_cells`). On
H7a's Small export every one of the joined block's 5,086,714 rows holds on U5's words, 2,155,510
the memory block's and 2,931,204 the application's. Both programs and every row took 0.33 s on
secrets. The read took 4.9 s, the conversion 0.4 s, the join 0.3 s and the honest words 0.015 s,
at a peak memory footprint of 5.13 GB and a 1-minute load of 2.7 (measured,
`tests/segments.rs::wasm_small`, in release, under `/usr/bin/time -l`). No view word the
application reads differs from SuperNeo's witness, so the drift of the plan's risk 2 fails no
row. The joined block's 4,374,124 own columns, 3,129,686 on lanes, take 1,404,171 of `2^21` ring
elements with `F'`'s at `ℓz = 23`, the plan's figure, and the memory block alone takes Lean's
1,142,273 at `ℓz = 22` (computed by the assembly). The joined CCS has 55,224,483 cells,
36,469,587 of them the memory block's (measured). The application's rows also hold on the honest
words of each of the interleaving segment's 8 steps, at a geometry Lean has emitted no block for
(`interleaving`). Unit U7 proves the Small step.

**A Small WASM segment proved with DR-029's memory block (DR-030's unit H7b2 U7, 2026-11-22).**
`crates/pgl-starstream/tests/segments.rs::wasm_small` proves H7a's Small segment, `Utxo(0)` of the
create transaction, joined to Lean's Small block, as a run of one step of the lane IVC. Its `z_0`
is `state_digest` of `app_in` and the start carry's words (`MemoryPlan::start_words`). The step's
private inputs are `HonestRun`'s words on secrets, then the application's. A wrong slot word makes
the step refuse with `IvcError::Execute`, and the honest step's `z_1` is the digest of `app_out`
and the run's carry. `finish` folds the step, `verify_lane_ivc` accepts the final proof, and
`claim_checks` accepts the claim of one segment of one step, at the export's final timestamp of
854 and on our carry's root, not SuperNeo's, whose tags differ. The claim's final words are the
run's carry, secret on the prover's side. `HonestRun::final_words` makes them public under a new
`Reason::FinalCarry`, with its site in `tests/ct_boundary.rs`, which closes the need that U5 left
open, and `Segment::memory_words` now returns the run. Another `z_1` is refused with
`IvcReject::OutputHash`, a final timestamp of 855 with `ClaimReject::Ts`, and another `app_out`
with `ClaimReject::Final`. In two runs the setup took 31.1 and 34.9 s, the step without a fold
0.306 and 0.309 s, `finish`, which is the fold and the witness's export, 2.818 and 2.726 s, and the
verification 2.243 and 2.132 s, at a peak memory footprint of 14.51 and 13.90 GB. The 1-minute
load was 2.5 to 4.0 and 3.8 to 7.9 (measured, in release, one process each under
`/usr/bin/time -l`). Before them `vm_stat` gave 7.15 and 5.78 GB free and 13.58 and 12.38 GB
inactive, with the compressor holding 32.45 and 34.77 GB, and `memory_pressure` 45 and 42% free
(measured). A third run, a gate's, without `/usr/bin/time`, took 30.7, 0.311, 3.109 and 2.261 s
at a load of 3.7 (measured). The final proof is 718,966,389 bytes, 718,935,552 of them the
witness's 1,404,171 live elements (measured, and computed at 512 bytes each). The plan predicted
a fold of 2.72 to 2.90 s (computed from DR-030's rates), a setup of 25 to 40 s and a peak of 25 to
30 GB (both guesses). The verification took 3.5 to 3.9 times H7b1's 0.589 to 0.610 s on 3.7 times
its 379,123 live elements (computed). The joined assembly's `pp` at the seed `[0x48; 32]` is `54353634d551a4f3
a23e587b5128da76 a18d117e62236f7b b3a2b6cbdf070160`. The compression did not run, so the plan's
compressed proof of about 117 KB (inferred from `vectors/compressed/`) is not measured here.
Starstream proved the same segment in 0.958 s, and the transaction's other Small segment,
`Coord(1)`, in 1.266 s, with SuperNeo's memory step, at a 1-minute load of 13.7 (H7a, measured,
the first of two runs). `F'` at `ℓz = 23` is Lean's package widened (`v1LaneAlone_eq_padCols`,
unit U1b). Outside Lean's theorems stay the converter's rows (the crate's docs).

**The interleaving segment proved with DR-029's memory block (DR-030's unit H7c, 2026-11-22).**
Lean emitted its memory block at the interleaving geometry (`Geometry.ofCounts 8 12 496 8 8`)
with 32 state words, `pgl-memory-package interleaving 32 DIR`, in 27.4 s at a peak memory
footprint of 0.99 GB and a 1-minute load of 3.2 (measured, one run under `/usr/bin/time -l`). The
block has 211,696 own columns and 215,569 rows, and with `F'`'s it takes 218,953 of `2^21` ring
elements at `ℓz = 19` (computed by the emitter and by the assembly). That is 0.13 ms a row, against
Small's 219 s for 2,155,510 rows, 0.10 ms a row (computed), so the emitter's time grew about
linearly, not as the plan's risk 1 feared. `tests/segments.rs::interleaving` replaces U6's
rows-only test. It joins the segment's rows to that block with `JoinedBlock` and proves the
segment's 8 Nebula steps as one run of 8 steps of the lane IVC, one block of one Nebula step a
step. The joined block has 297,697 rows and 279,491 own columns, 151,941 of them on lanes, and
with `F'`'s it takes 240,756 elements at `ℓz = 19` (computed by the assembly). Each step's `z_i` is
the digest of its `app_in` and its carry in, and its `z_{i+1}`, the digest of its `app_out` and its
carry out, is the next step's `z_i`. Each step checks every joined row on `HonestRun`'s words, and
the run's state after it is that digest. `finish`, `verify_lane_ivc` with 8 steps and
`claim_checks` of one segment of 8 steps at the final timestamp of 164 accept. Steps 2 and 3
swapped are refused at step 2, where a row of the memory block's state-in check fails. Both are
padding steps with the same operation and scan records and the same states, so only their carries
in differ. An `app_out` word changed at step 5 is refused too, by an application row, while every
row of the memory block holds. Another `z_8` is refused with `IvcReject::OutputHash`. In four
runs the setup took 5.1 to 5.3 s, step 0 without a fold 0.042 to 0.044 s, steps 1 to 7, each the
fold of the step before and its own program, 0.470 to 0.497 s, `finish` 0.432 to 0.456 s and the
verification 0.418 to 0.441 s, at a peak memory footprint of 2.99 GB and 1-minute loads of 2.9 to
6.1 (measured, in release, one process each under `/usr/bin/time -l`). The first two swapped steps
3 and 4, whose scans differ, and the last two steps 2 and 3. Before them `vm_stat` gave
3.88 to 8.01 GB free and 11.26 to 13.52 GB inactive, with the compressor holding 34.78 to 36.17 GB,
and `memory_pressure` 40 to 41% free (measured). A fold is a step's time less step 0's, 0.428 to
0.456 s. The 8 folds took 3.45 to 3.55 s, and the run from step 0 to its final proof 3.78 to 3.91 s
(computed from the measured steps). The final proof is 123,297,909 bytes, 123,267,072 of them the
witness's 240,756 live elements (measured, and computed at 512 bytes each). The joined assembly's
`pp` at the seed `[0x48; 32]` is `635185a0673107dc acc80f4c3473f07e 31f5ca3c97ac1a62
b04b8c74632450f6`. Starstream proved the same segment in 3.06 s, and in 2.89 s with its circuits
reused, with SuperNeo's memory step (H7a, measured). **Merging the 8 steps, for the owner.**
Lean's block is one Nebula step, so the run folds 8 times. A block of the 8 steps chained would
hold `F'`'s 110,831 elements, the census's 8 × 107,016 for the memory and 8 × 21,803 for the
application, 1,141,383 of `2^21`, 54%, at `ℓz = 22` (computed). So it fits. Its one fold would
take 2.06 to 2.19 s, the measured fold and 7 more steps' own parts at DR-030's rates, 0.234 to
0.247 s each (computed), against the 8 folds' 3.45 to 3.55 s. On the one-step block the same rates
give 0.53 to 0.57 s against the measured 0.43 to 0.46 s, so they may run high here (inferred). Lean
has no such block, and none was built.

**The two segments compressed (DR-030, Open item 8, 2026-11-23).** `tests/segments.rs` now
compresses each run's final proof after its other checks. Each test first drops all but the run's
key and its final proof. `ProverKey::new` commits v1's Ajtai key of `2^21` blocks, whose
verification key must equal the pinned one, `compress_lane_ivc` proves the run's argument, and
`verify_lane_ivc_compressed` accepts the bytes under the pinned key twice, the first time also
deriving Akita's setup. Another `z_n` is refused with `CompressedReject::Run` and
`IvcReject::OutputHash`. The argument's verifier takes only runs of the pinned key's seed, so the
runs now take the seed of Lean's golden assembly in place of `[0x48; 32]`, and the joined
assemblies' `pp` are `594652cb575073d1 d853d78460104bfb 1bfd722d7051eb92 c4ab9cacb91e9e50` for Small
and `755d6d5e9f1dc7c9 d736960a8ec86592 984d7bb528d70ef6 bb9ff22c1ea079ac` for interleaving. Each
test ran three times in release on the Apple M5 Pro, twice one test a process under
`/usr/bin/time -l` and once in the gate with both in one process (measured). For Small the
compression key took 4.8 to 5.2 s at 1-minute loads of 5.4 to 8.1, the compression 14.2 to 15.1 s at
8.8 to 11.4, to 117,531 bytes, and the compressed verification 0.905 to 0.927 s at 8.2 to 11.6, the
same the second time. For interleaving the key took 5.0 to 8.9 s at 7.0 to 12.3, the compression
11.9 to 17.7 s at 8.6 to 13.1, to 117,466 bytes, and the compressed verification 0.117 to 0.131 s
the first time and 0.100 to 0.106 s the second, at 8.6 to 13.1. The peak memory footprint of the
runs one test a process was 41.03 GB for Small, both runs, and 38.29 and 39.28 GB for interleaving,
with a maximum resident set of 34.4 to 37.5 GB, against the same tests' 13.9 to 14.5 GB and 2.99 GB
without the compression (H7b2 U7, H7c). Before the first interleaving run `vm_stat` gave 4.73 GB
free, 18.49 GB inactive and 23.29 GB in the compressor, `memory_pressure` 59% free, and another
user's virtual machine had a resident set of 28 to 35 GB. During that run's compression `vm_stat`
counted 1,131,628 pages swapped out, 18.5 GB, the swap in use grew from 3,844 to 21,501 MiB, and the
virtual machine's resident set fell to 0.56 GB. That run took the key's 8.9 s and the compression's
17.7 s. Before the other three runs one test a process the machine had 37.3 to 37.6 GB free and 70
to 71% by `memory_pressure`, and no run after the first swapped out a page. The proving in the same
runs, step 0 and `finish` for Small and the 8 steps and `finish` for interleaving, took 2.77 to 2.92
s and 3.66 to 3.95 s. So a segment's proving and compression take 17.0 to 18.0 s for Small and 15.6
to 21.6 s for interleaving (computed from the measured phases). Starstream's take 0.96 to 1.00 s and
6.20 to 6.98 s for Small and 2.89 to 3.06 s and 2.05 to 2.39 s for interleaving, with proofs of
about 116 KB each (measured on this machine at SuperNeo `e57744b`). Our compression takes about
the same time for either segment and for H6d's toy runs' 15.0 to 16.2 s, since it commits and opens
a witness of `2^21` blocks whatever the segment fills (inferred). The compressed verification grows
with the joined CCS, 55,224,483 cells for Small against 4,175,733 for interleaving (inferred). The
plan's compressed proof of about 117 KB (H7b2 U7) is measured.

**The compression's prover and verifier, the first changes (DR-030's unit H10a, 2026-11-23).** Four
of H10's prover-side changes, none to the protocol, a proof's bytes or Lean. V1 lists each
matrix's private cells in column 0 in the setup with `compress` (`LaneSetup::constant_cells`),
4,509,854 for Small and 387,939 for interleaving, 72 MB and 6 MB at 16 bytes a cell (measured,
computed). `claim::constant_column` weighs them in parallel with `eq(r, y)` from the tables of
`r_lo` and `r_hi`, where it took a serial pass over every cell with `eq_at` of 27 coordinates. With
P2 `LaneIvc::finish` keeps in the `LaneFinalProof` the claims `X_l(u, w)` that the run carried to
`U_{n+1}`, secret, and in neither its bytes nor its equality. `compress_lane_ivc` names the values
from them, each matrix's claim without column 0's term `u · μ_m(0)`, made public at a third site of
`Reason::Claims`, `claim::carried`. A final proof read from its bytes has no claims, and its values
come from its witness by `lane::decide::claims`, as before. `compress::prove` takes each run's
`X_l(0, w)`. With P3 `G`'s column weights come column by column from the setup's index of the
cells by column, in parallel. Its digits stay one serial pass over the columns, since writing them
in parallel needs the layout's lanes by element (`Owners`), which only the prover's setup holds.
With P4 the fold of the key and the prover key's cells derive the key two blocks at a time, one
SHAKE128 state each (`setup::key_elements::<2>`), and a test checks them against one at a time over
a range of indices. Each test ran three times before and three times after, one test a process in
release with `PGL_COMPRESS_PHASES=1`. Each run started with no `lake build` at a 1-minute load of
1.2 to 9.9 and 43 to 46 GB free or inactive by `vm_stat`, 33 to 36 GB of it free, except the first
run before of Small at 18 GB free. Another user's virtual machine had a resident set of 18.7 GB at
the start and 0.7 GB from the first run on, and 22 to 24 GB of swap stayed in use. The phases
(measured) are these.

| phase | Small, before | Small, after | interleaving, before | interleaving, after |
|---|---|---|---|---|
| the named values (prover) | 0.77 to 0.87 s | 0.006 s | 0.15 s | 0.003 to 0.006 s |
| the key folded | 1.67 to 1.85 s | 1.13 to 1.21 s | 1.89 s | 1.16 to 1.42 s |
| `G` | 1.24 to 1.26 s | 0.59 to 0.62 s | 0.59 to 0.61 s | 0.47 to 0.58 s |
| the compression key, once a process | 4.9 to 5.0 s | 4.6 to 4.9 s | 5.2 to 5.4 s | 4.7 to 5.5 s |
| the compression | 14.9 to 17.8 s | 12.8 to 14.0 s | 12.5 to 12.7 s | 11.2 to 12.9 s |
| the named values checked (verifier) | 0.80 to 0.92 s | 0.004 to 0.005 s | 0.07 to 0.09 s | 0.002 to 0.003 s |
| the compressed verification, first and second | 0.91 to 1.04 s | 0.12 to 0.14 s | 0.11 to 0.13 s | 0.04 to 0.05 s |
| the peak memory footprint | 40.1 to 41.0 GB | 41.1 GB | 39.3 GB | 39.3 GB |

The named values after are the compressed final proof's new phase, the last folds and the claims,
since the argument's own phase now takes under a millisecond. The verifier's matrices' part,
0.11 to 0.12 s for Small and 0.03 s for interleaving, is now most of the verification (H10's V2).
The compressed proofs are 117,531 and 117,466 bytes, as before, and `vectors/ivc/` and
`vectors/compressed/` regenerate byte for byte (measured, `cmp`). Two more pairs of Small, each a
run before then a run after, came later with 48 GB free or inactive. The compression took 11.0 and
13.6 s against 12.8 and 13.8 s, the compressed verification 0.14 and 0.16 to 0.21 s against 0.91
to 0.93 s, and the peak footprint 43.0 GB against 42.9 GB. The second run after ran at a load of up
to 11.2, and its matrices' part took 0.18 s (measured). The phases that no change touches swing
with the machine's memory. `V`'s second commitment took 1.52 to 4.22 s in the seven runs of Small
before and 1.60 to 4.33 s in the five after. The extra 0.08 GB of the peak is the column 0 list
(computed).

P1, `V` committed once and its Akita handle held to the opening, was measured and is not kept. In
five runs of Small with it, two of them alternated with two of the baseline, its sum-check took
3.30 to 4.81 s against 1.41 to 1.93 s and its opening 4.03 to 6.13 s against 3.57 to 4.82 s. The
second commitment that it saves took 2.80 to 4.22 s in the same baseline runs. So the compression
took 15.4 to 17.6 s against 14.9 to 17.8 s, at a peak of 41.2 to 41.9 GB against 40.1 to 41.0 GB.
In the sum-check macOS compressed the process's resident set to 13 GB (measured). For
interleaving, whose process holds 8 GB less before the compression, it saved 2.0 to 2.6 s, 10.1 to
10.5 s against 12.5 to 12.7 s, at the same peak (three runs). Three or four runs would hold `V`'s
`2^31` cells, 17.2 GB, through the sum-checks (computed). So `V` is committed twice until the
sum-checks hold less (H10's P5, P6).

**The compression's claims after SuperNeo's (DR-033's item 6, H10's C4, 2026-11-23).** The
compressed final proof has no last fold, as SuperNeo's has none (read,
`crates/nightstream/src/lifecycle/bounded_depth/compression.rs` at `2e4818e`).
`compress_lane_ivc(&prover_key, &[(&LaneIvcKey, &LaneIvc)])` takes each run before its last fold
(`LaneIvc::last`) and leaves it as it was. Each run gives its running claim at `U_n`'s point with
its table after two steps or more, and its fresh claim, without one. `W` holds the running claims'
witnesses first, `U_n`'s read from its backend (`ResidentWitness::read`) with no copy, then each
last fresh instance's `w₁` from the kernels (`StepKernels::fresh_witness`). After `W`'s commitment
each run's fresh sum-check is the lane step's merged sum-check on the kernels opened from `u_⊥`
(`lane::LaneFresh`), whose accumulator term and claimed sum are zero, sent as `kh + 1`
coefficients a round. The verifier checks it from `0` and its final value against lane 0 of the
fresh claim's named values (`claim::fresh_value`, Lean's `FreshCheck`), then each running claim's
`ClaimCheck`, then the argument. A run of one step has no running claim, no table and `V`'s cells
zero. The witnesses and the claims cross at `compress/prover.rs` (`Reason::Export`) and
`claim::at_zero` (`Reason::Claims`). The wire bytes (kind 15) hold each run's `U_n` after two steps
or more, its last fresh instance's commitment and input state, each fresh sum-check, then each
claim's named values and the argument; `u_n`'s output state is the verifier's state hash. One run
of two steps or more takes the pinned row `(29, 30)`, `W` twice as large as before, and one run of
one step `(28, 29)` as before (computed, `layout.rs`). An argument takes at most 64 runs
(`MAX_RUNS`, Lean's `k ≤ 64`). On top of DR-032's row, DR-033's packing and its C2 (`863112a`),
the segment runs were timed three times each, one test a process in release with
`PGL_COMPRESS_PHASES=1`, each started with no `lake build` (measured). The first two of each
started at 1-minute loads of 4.3 to 14.2 with 48.1 to 54.6 GB free or inactive by `vm_stat`,
except interleaving's first at 28.2 GB. The third of each started at 1.6 to 2.7 with 34.4 to 35.0
GB. Swap in use was 9,712 to 32,569 MiB. Small, a run of one step, its fresh claim alone, took
0.222 to 0.257 s for its step and 6.0, 10.0 and 10.1 s for its compression, 6.2 to 10.3 s
together. At `863112a` its step, `finish` and compression took 14.3 to 16.5 s, from 0.23 s, 0.96 s
and 13.1 to 15.3 s, and Starstream's take 0.96 to 1.00 s and 6.20 to 6.98 s (computed from
measured). The compression now includes the last fresh instance, 0.61 to 1.88 s, and its
sum-check with the named values, 0.56 to 1.17 s, which `finish`'s fold did before. Interleaving,
8 steps, took 1.63 to 1.80 s for its steps and 14.1, 16.2 and 17.6 s for its compression, 15.8 to
19.2 s together. At `863112a` its steps, `finish` and compression took 12.9 to 14.4 s, with 10.9
to 12.4 s of compression, and Starstream's take 2.89 to 3.06 s and 2.05 to 2.39 s (computed from
measured). With `W` at 29 variables `G` took 0.96 to 1.82 s and the sum-check 2.15 to 2.47 s, and
`V` at 30 variables its two commitments 2.8 to 4.4 s. The proofs are 99,237 and 120,541 bytes, the
compressed verification 0.086 to 0.158 s and 0.052 to 0.074 s, and the peak footprint 38.7 to
40.3 and 42.9 GB (measured). `finish`, which the compressed route no longer runs, took 1.03 to
1.42 s and 0.23 to 0.26 s. A row `(29, 29)` would keep `V` at Small's size for one run of several
steps, and H10's P6, C1 and C2 would take `G` and the sum-check to the live prefix, 4.8% of
interleaving's elements (computed, 100,498 of `2^21`).

**The compression's argument (DR-028's unit C7b, 2026-11-19).** `compress::prove` takes the
runs, each a `Run` of its `StackIvcKey` and the accumulator its last fold gives, with their
witnesses, and returns one `Proof`. `compress::verify` takes v1's pinned key and the same runs.
Each run's final check is one claim of SuperNeo's argument as `Exec/Stack/Compress.lean` states
it: the prover names `Eval_K` and `Eval_A` at `0^6 ‖ r`, the verifier checks them against the
accumulator (`ClaimCheck`) and adds column 0's `u` term, a lookup bounds each witness by `128 n`,
and the verifier computes the matrices' part of the weights in one pass over each run's private
cells. The transcript is SuperNeo's order on DR-008's sponge (`compress/transcript.rs`), and its
tag takes each commitment's length from its Akita profile. The prover key folds the Ajtai key from
its seed when it needs `Σ_i ω^i A_i`, so the fold reads none of the key's 8.6 GB of cells. Akita's
commitment to the key keeps them for the opening. Its bytes
are the compressed final proof's (unit C8, below). At `2^20` and κ = 18, before DR-031, measured once each on an 18-core machine with 64 GB: one run's
argument is 85,682 bytes, 76,532 of them Akita's opening, proved in 5.6 s and verified in 53 ms;
three runs' is 96,209 bytes, proved in 12.7 s and verified in 150 ms.

**The compressed final proof (DR-028's unit C8, 2026-11-19).** `compress_stack_ivc` takes the
runs, each its `StackIvcKey` and `StackFinalProof`, runs each last fold for its `U_{n+1}` and
returns a `CompressedFinalProof`, the runs' last folds and one argument in place of their
witnesses, wire kind 10. `verify_stack_ivc_compressed` takes v1's pinned key, each run's
`RunStatement` and the bytes, and checks them in the order of Lean's `CompressSetup.game`
(`SPEC.md`, Algorithm 6). At `2^20`, measured once each on the same machine, one run of the
reference application is 113,023 bytes, 27,296 of its last fold and 76,532 of Akita's opening,
compressed in 6.2 s and verified in 53 ms with Akita's setup, at a maximum resident set of 22.4 GB
with the run and the prover key. Three runs of three applications are 178,142 bytes, compressed in
14.8 s and verified in 166 ms, at a 37.1 GB peak footprint of which 30.8 GB was resident. Three
proofs of one run each would be 339,069 bytes (computed). These figures are at κ = 18. At κ = 16
(DR-031), measured 2026-11-20 once each, one run is 110,136 bytes, compressed in 7.39 s and
verified in 69 ms with Akita's setup and 46 ms after it, at a maximum resident set of 17.2 GB.
Three runs are 172,001 bytes, compressed in 17.99 s and verified in 176 ms, 127 ms after the
setup, at a maximum resident set of 23.0 GB.

**The client's memory (2026-11-19).** A scratch build with allocator counters gives the live heap
of a client that proves three runs, compresses each alone and compresses the three together. Before the changes below, its peak was 46.0 GB, in the three runs' compression. The
first sum-check's six tables held 19.3 GB of it, Akita's commitment to the key 9.7 GB and Akita's
commitment to `V` 8.1 GB. Each change, measured alone in this order with every output byte the
same:

| change | live heap's peak |
|---|---|
| none | 46.0 GB |
| a final proof's witness keeps its length, not the capacity of `m` rings, and the client drops Lean's package after its runs | 44.2 GB |
| the opening commits `V` again rather than hold it through the sum-checks | 36.2 GB |
| the first round of the first sum-check reads `W` from its base cells and the lookup's tables from each cell's code (`sumcheck::First`), so only `G` is written out at its full length | 26.5 GB |
| `W`'s base cells are dropped after that round | 24.8 GB |

Two runs each give 46.0 GB before and 24.8 GB after. The peaks are now the three runs'
sum-check, 24.8 GB, and their opening, 23.0 GB, at which Akita's commitments hold the key's cells,
`V` and `W`, 19.3 GB. The peak footprint fell from 55.6 to 36.6 GB (`/usr/bin/time -l`, three runs
each, alternated). It is at the opening, 23.0 GB live and 13.6 GB of freed blocks, since macOS's
allocator keeps a freed block of up to about 4 GB resident until it trims its cache (measured in a
scratch program). The maximum resident set read 37.8 to 38.1 GB before, since macOS compressed
the rest, and reads 36.9 to 37.0 GB after. Holding `V` gives the same footprint, 36.6 GB, and a
32.9 GB live heap (one run). Each run's compression alone is 0.6 to 0.9 s slower, 0.65 s of it the
second commitment to `V`, and the three runs compress in 12.3 to 12.6 s, against 15.6 to 16.7 s.

**A full step (2026-11-19).** `examples/full_step.rs` runs 3 steps of a block that fills the room
`F'` leaves at `2^20`, 954,420 rows and 951,053 own columns (Lean's `v1StackFits_room`), then
compresses and verifies the run, against `circuits::counter`, which leaves the
room empty. `bits` packs 64 private bits into each of 7,372 words, each bit with its square and
the row `b² = b`, two rows through the builder, for 950,992 rows and 950,988 own columns. `field` runs
475,494 builder `mul`s of values that look random, in 4 running products from 64 private inputs,
for 950,992 rows and 951,052 own columns. The prover's kernels then span 1,048,511 and 1,048,575 of
the 1,048,576 columns, against 97,523 for `counter`. Since DR-031 Lean's room is 960,006 rows and
956,895 own columns, and the example sizes its blocks to it (read, `examples/full_step.rs`). The
counts above and the table below are at κ = 18's room. Measured three times each, alternated, on the same machine at κ = 18,
in seconds:

```text
cargo run --release -p protogalattice --example full_step -- toy|bits|field
```

| phase | `counter` | `bits` | `field` |
|---|---|---|---|
| setup | 2.9 to 3.0 | 4.4 to 4.5 | 5.4 to 5.7 |
| step 1, no fold | 0.03 | 0.07 | 0.09 |
| each fold: steps 2 and 3, `finish` | 1.4 to 1.7 | 9.3 to 11.6 | 9.4 to 10.9 |
| compression alone | 5.8 to 6.9 | 5.8 to 9.7 | 6.5 to 7.2 |
| verification | 0.04 | 0.11 | 0.16 to 0.20 |
| peak footprint | 22.4 GB | 22.6 GB | 22.6 GB |
| maximum resident set | 19.8 to 22.1 GB | 18.0 to 22.2 GB | 20.3 to 21.9 GB |

A full step's fold was about 7 times the toy's, for 10.75 times the columns: about 0.6 s fixed and
9.3 µs a column (computed from the medians). After the two changes below, the accumulator's term
from its claims and the key's SHAKE128 two states at a time, a fold takes 1.1 to 1.6 s for
`counter`, 7.6 to 8.3 s for `bits` and 7.6 to 8.1 s for `field` (measured three times each,
alternated, at load averages of 19 to 29). That is about 0.6 s fixed and 7.0 µs a column
(computed from the medians, 1.28 and 7.90 s; a least-squares line through all 27 folds gives
0.65 s and 7.0 µs). A first set of the same runs, at load averages of 28 to 39, spread too wide to
fit: `bits` took 7.7 to 13.1 s. The table is as measured before the changes. In a samply
profile of one `bits` run before the changes, not in the table, the folds' CPU samples are 50%
the commitment (three quarters ring products, a quarter SHAKE128 deriving the key's and the
blinding's elements), 42% the sum-check's coefficient rounds,
4% its other rounds, 2% the claims and 2% the next witness. The CCS products `M_l z` are under 1%,
and the digits' encoding is inlined into the two leaders. Both run over the live columns whatever
their values, so `bits` and `field` differ by less than their spread, since the kernels are constant
time. Setup and verification grow with the block's cells, 2.85 and 5.23 million. Compression and
the footprint stay as they were, since Akita's `W` holds `2^20` blocks of 64 lanes per run, and
the resident set moves with the Lima VM beside it. The final proof grows from 49,959,077 B to
536,864,933 and 536,897,701 B uncompressed, and stays at 112,960 to 113,018 B compressed.

**The accumulator's term from its claims (2026-11-19).** Every position is summed in the
coefficient rounds, so the accumulator's term there is `γ² Σ_y Σ_i X̃_i · K̃_i` over the slot
pairs alone, with `X_i` its claims at its point, computed once (`Tables::claims`, Lean's
`msgs_mergedHonestLC_coeff`). Each position then reads `w₁` alone. A `bits` fold takes 6.8 to
9.0 s, median 7.9, against 9.4 to 12.1 s, median 10.2, before (measured, five alternated pairs of
runs, three folds each, at load averages of 6 to 30 from the Lima VM). Within each pair the fold
is 2.3 to 2.7 s shorter, about 2.2 to 2.6 µs a column, where the profile's line shares gave
2.65 µs (computed). The proofs, `ivc/` and `compressed/` are
byte-identical.

**The key's SHAKE128 two states at a time (2026-11-19).** A fold derives 19 key elements a live
column with SHAKE128, the 18 rows' and the blinding mask's, 17 since DR-031's κ = 16. `pgl-hash`
now runs its own sponge on `keccak` 0.2.2, whose ARMv8 SHA3 permutation takes two states in one pass, and `commit_blinded`
takes its columns in pairs (`setup::key_elements`). On one core under DIT, at a load average of
6, a key element's SHAKE128, 85 bytes in and 672 out, takes 376 ns two at a time and 590 ns
alone, against 694 ns with `sha3` 0.10 (measured, 7 runs of 40,000 elements). A `bits` fold
takes 6.4 to 7.5 s, median 6.7, against 6.9 to 8.1 s, median 7.1, before (measured, five
alternated pairs of runs, three folds each, at load averages of 8 to 21 from the Lima VM). Within
each pair the fold is 0.23 to 0.63 s shorter, median 0.43 s, about 0.41 µs a column. The kernel
times predict 0.38 µs: 19 elements save 6.0 µs of CPU time a column, which the commitment spreads
over about 15.8 cores' worth (computed, the cores from one profile). Kernel times taken at load
averages of 16 to 20 gave 0.59 µs (computed), since `sha3` 0.10 took 943 ns there. The proofs,
`ivc/` and `compressed/` are byte-identical. The dudect test
passes on the new `commit_blinded`: max |t| 1.62 over the crops, uncropped −0.68, at 10.8 ms a
call, and 1.61 for the encoding (measured once, 593 s, at load averages falling from 28 to 6).

**The accumulator's claims carried from step to step (2026-11-19).** The coefficient rounds read
the accumulator's claims at its point, and each fold computed them with a pass over `w₀` and the
private cells (`ccs::claims` in `Tables::linear`). The claims are linear in the slack and the
witness, and the next accumulator is `(u₀ + c, w₀ + c·w₁)` at `ρ_hi`, so its claims are
`x₀ + c·x₁` of the step's own claims at `ρ_hi`, 10 ring products. `StackRunState` carries them:
zero at the start, `x₀ + c·x₁` after each step (Lean's `accClaimsC_stackHonestStep`), and the
final check's claims for a resumed state. An idle profile at 39a1784 put the pass at 0.105 s of
a `counter` fold and 0.154 s of a `bits` fold (computed from its samples). A `counter` fold
takes 1.07 to 1.14 s, median 1.11, against 1.18 to 1.27 s, median 1.24, before, 0.12 to 0.14 s
less in each of the five steady pairs of eight alternated pairs of runs, three folds each, at
load averages of 15 to 26 with the Lima VM at 2 to 6 cores (measured). A `bits` fold is 0.20 to
0.40 s shorter in the three steady pairs of eight (measured, folds of 6.26 to 6.93 s). In the
other pairs the VM's bursts of up to 17 cores spread a fold by up to 4.6 s. The proofs, `ivc/` and
`compressed/` are byte-identical.

**The claims at `ρ_hi` by column (2026-11-19).** Each fold's two claim passes at `ρ_hi`, the fresh
input's and the accumulator's, scaled a value once per cell, two ring scales a cell, and the fresh
pass encoded an entry of `w₁` at every cell. `ccs::claims` now sums by column (Lean's
`claimsOfVec_claimLC_succ`). For each column it adds up the public weights `μ_{l,a}(b)`, field
products of the column's cells with `eq(ρ_hi, ·)`, and scales the column's value once per
coordinate and matrix with a cell there, both instances in one pass. So each column is read and
encoded once, and `F'`, with 62.3 cells a column over 1.91 matrices (measured on Lean's package),
takes about 32 times fewer ring scales for its cells (computed). The setup groups the private cells by column once
(`ccs::Columns`, 4 bytes a cell and 4 a column, about 29 MB for `F'`, computed), and every use of
the claims reads it, the final check, a resumed run and the compression too. An idle profile at
39a1784 put the two passes at 0.249 s of a `counter` fold and 0.378 s of a `bits` fold (computed
from its samples). With the Lima VM under one core, a `counter` fold takes 0.81 to 0.86 s,
median 0.84, against 1.05 to 1.14 s, median 1.09, with the carried claims alone, 0.22 to 0.28 s
less in each of six alternated pairs of runs, three folds each (measured). A `bits` fold is 0.31
to 0.78 s shorter in four pairs, folds of 6.01 to 7.53 s (measured). That fill's spread between
pairs, about 0.3 s, covers the gain, so these pairs do not resolve it beyond the 0.38 s the passes
took. The setup stays within its spread, and the resident set grows by 40 MB (measured). In four
alternated rounds of 39a1784, the carried claims and both changes, at load averages of 21 to 81
from a login's background services, a `counter` fold takes 1.24, 1.11 and 0.83 s (medians,
measured), 0.38 to 0.42 s less than at 39a1784 in each round. The proofs, `ivc/` and `compressed/` are byte-identical.

**Round 0 in small integers (2026-11-19).** Round 0 of the coefficient rounds binds no
coefficient bit, so each slot pair of `w₁` is a line through two of its digits,
`d₀ + x(d₁ − d₀)` at the points `x = 0, …, 2b`, at most 7 in size. The prover took `NC` of it
in E, two E products a point, and a third against the `eq(·, α_lo)` line, for 160 range terms a
position. `Secret::range_round0` now takes `NC` in `i64`, `v³ − v` at `b = 2`, at most 336 in
size, multiplies it by the line's centred coordinates into `i128` sums over the 32 pairs, below
`2^77`, and reduces each sum once (Lean's `coord_roundZero` and `ofInt_split`). Rounds 1 to 5
stay in E. A timer around each coefficient round, in a scratch build of `full_step bits`, puts
round 0 at 0.061 s a fold, 0.054 to 0.068, against 0.344 s, 0.318 to 0.456, before (measured,
medians of 12 folds a side in four alternated pairs of runs, with the Lima VM at 4 to 11 cores),
0.28 s less (computed). Rounds 1 to 5 stay within their spread. A `counter` fold's round 0 takes
0.0054 s against 0.0325 s (measured, 9 folds a side), 0.027 s less (computed). A `bits` run of
three folds retires 156 to 178 billion fewer instructions, about 53 billion a fold, in each of 12
alternated pairs (measured). Whole folds do not resolve the 0.28 s. At the median of those 12
pairs a `bits` fold is 0.27 s shorter, but the pairs range from 1.97 s shorter to 1.02 s longer
with the VM at up to 9 cores, and the two pairs it left idle are 0.38 and 0.68 s shorter
(measured). Five pairs of `counter` folds show no measurable difference, as its 0.027 s
predicts. The proofs, `ivc/` and `compressed/` are
byte-identical.

**Rounds 1 to 5 in integers and lazy sums (2026-11-19).** After round 0, `j ≥ 1` coefficient bits
are bound at `ρ`, so a slot entry of `w₁` is `Σ_k eq(ρ, k) · d_k` over `2^j` digits. Each of rounds
1 to 5 took, at every position, 64 E products for the entries, two for `NC` and one against the
`eq(·, α_lo)` line at each pair and point, then `F` and three E products a point.
`Secret::range_bound` now sums each coordinate of an entry in `i128`, one signed product of a digit
by `eq(ρ, k)`'s centred coordinate, below `2^68`, and reduces it once (Lean's `coord_entry_int`). It
takes `NC(v) = v · (v · v − 1)` through a square, seven field products where three factors took
eight (`nc_square`), and sums `NC · e` lazily, four word products a pair and point into 128 bits and
a count of wraps, at most 32 of each, with one reduction a point and coordinate by `2^64 ≡ 59` and
`2^128 ≡ 59²` (`coord_sum_mul_words`, `lazy_residue`). The lines' words are computed once a round,
not stepped at each position. `F` and `eq(·, α_hi)` do not change along a coefficient bit, so
`Tables::linear` sums `Σ_p F_p · eq(p, α_hi)` once, and each of the six rounds adds `γ · Σ_y eq_lo`
times that sum (`sum_add_mul_factor`). Digits that select `eq(ρ, k)`'s words by masks give the same
entries, but LLVM turned those selects into branches on the digit's sign (read in the release
assembly), so the entries multiply. A timer around each coefficient round, in a scratch build of
`full_step bits`, puts rounds 1 to 5 at 0.260 s a fold, 0.255 to 0.435, against 0.437 s, 0.422 to
0.571, before (measured, medians of 18 folds a side in six alternated pairs of runs, at load
averages of 7 to 29 with the Lima VM at 0 to 9 cores). Each pair is 0.086 to 0.200 s shorter, median
0.172 s (measured). Round 0 takes 0.034 s against 0.051 s and the sum of `F` 0.010 s, once a fold,
so the six rounds take 0.304 s against 0.488 s (measured), 0.18 s less, 0.17 µs a live column
(computed). Of the 0.26 s left, encoding `w₁` takes 0.010 s a round, from a scratch pass that only
encodes every live position (measured, load 1.6, VM idle), and the rest grows by about 0.005 s a
slot pair, from round 5's one pair to round 1's 16 (computed from the medians). Storing the digits
once, 16.8 MB as two bit planes, would save at most 0.04 s a fold net of building them (computed),
so `w₁` is still encoded in every round. A `counter` fold's rounds 1 to 5 take 0.029 s against
0.048 s, 0.013 to 0.029 s less in each of six pairs (measured). A `bits` run of three folds retires
98 to 106 billion fewer instructions in each of 12 alternated pairs, about 34 billion a fold, and a
`counter` run 0.6 to 4.2 billion fewer in each of 12 (measured). Whole folds do not resolve the
0.18 s. In six pairs of plain `bits` runs a fold then took 6.14 s against 6.09 s at the median, and
the three pairs the VM left idle, at load averages of 16 to 21, range from 0.165 s shorter to
0.033 s longer (measured), inside the 0.56 s by which the base's own idle runs differ. Six pairs of
plain `counter` runs show no measurable difference, the three idle ones 0.006 s shorter to 0.017 s
longer (measured), as its 0.017 s predicts. The proofs, `ivc/` and `compressed/` are byte-identical.

**A fold's one-thread parts on every core (2026-11-19).** An idle profile at 4eaae28 put 0.23 s of a
`bits` fold and 0.12 s of a `counter` fold on the main thread while the other cores waited (computed
from its samples, one run each). They were each position bit's binds, 13 tables halved one after
another; `Tables::linear`'s counting sort of the private cells by row and `M_l z` scattered over
them; three eq tables of `2^20` entries; and the drop of the tables, whose `SecretVec`s wipe at
their first size. The prover's setup now groups the private cells by row once (`ccs::Rows`, which
`StackSetup` alone holds, with the last row that has a cell). `L_l(u₀, w₀)` reads its rows there
(Lean's `mulVecRing`), and `M_l z` sums each row's cells in F_q and lifts the sum (`mulVecVec`), the
rows split over the threads. `eq_table` multiplies entry `x mod 2^k` of the low half's table by
entry `⌊x / 2^k⌋` of the high half's, the product of `cubeGet_eqVec` grouped in two, one product an
entry, over the threads. A position bit halves each of its tables on a thread of its own, each by
`foldVec` as before, and the drop wipes them the same way. The public position tables still bind
whole, since a bound entry of the last rounds combines the entries past the live positions, which a
cut to the kept ones would drop. The index takes 4 bytes a private cell and 4 a row of each matrix,
at most 41.5 MB for `counter` and 52.9 MB for `bits` (computed), built in 0.031 and 0.036 s
(measured), and the fold no longer builds its own, of 8 bytes each. The setup stays within its
spread, and the peak footprint falls from 22.465 to 22.487 GB to 22.434 to 22.445 GB for `counter`
and from 22.650 to 22.666 GB to 22.589 to 22.605 GB for `bits` (measured, six runs each). Timers in
a scratch build of `full_step`, at load averages of 6 to 20 with the Lima VM under 4% (medians of
18 folds a side in six alternated pairs, measured), put `Tables::linear` at 0.025 s of a `bits` fold
against 0.107 s, its position binds at 0.009 s against 0.068 s and the claims' eq table at 0.0006 s
against 0.0053 s. For `counter` they are 0.013 against 0.096 s, 0.008 against 0.025 s and 0.0007
against 0.0070 s. The bind of the ring tables to E stays at 0.186 against 0.189 s for `bits`. For
`counter` it takes 0.062 against 0.058 s, which we read as the setup's index read from memory where
the fold's own was still in the cache (inferred, since `bits`'s bind reads it cold either way and
does not slow). The drop's wipe left the main thread, 0.043 s of a `bits` fold before (computed from
one profile each). Whole folds resolve the change. In six alternated pairs of plain runs, three
folds each, at load averages of 12 to 21 with the VM under 2%, a `bits` fold then took 5.73 s
against 5.93 s at the median, 0.14 to 0.60 s shorter in every pair, median 0.19 s, and a `counter`
fold then took 0.705 s against 0.805 s, 0.070 to 0.103 s shorter in every pair, median 0.098 s (measured). The
profile's shares predicted 0.20 and 0.10 s (computed). A `bits` run of three folds retires 3.1 to
4.6 billion fewer instructions in each of those pairs (measured). The proofs, `ivc/` and `compressed/` are byte-identical.

**The position rounds stepped and factored (2026-11-19).** After the coefficient rounds, each of a
fold's 20 position rounds (`ℓ₁ = 20`) summed `Q` over the pairs of kept positions at its 9 points by
evaluating every table's line with a product in E: 36 lines a point at v1's four matrices, then 11
products for `F` and two a claim for the accumulator's term. An idle profile at 0601b20 put them at
0.278 s of a `bits` fold, 4.0%, with 43% of their CPU in the lines (computed from its samples, one
run, load 13, the Lima VM at about one core). `Tables::position_round` now steps each line from
point to point by its slope, an addition a point (Lean's `lineStep_eq`). `F` reads each matrix's
line once a point, and a term's repeated matrix is raised by squaring along its count's bits, the
count taken from the term's own list: `Power` keeps each term's distinct matrices with their counts
and `pow` is the square chain (`foldl_mul_eq_prod_powSq`, `powSq_eq`), so `(S z)^7` takes four
products and `(A z)·(B z)·(B z)` two, and each term's coefficient is applied last. `Tables::f_hi`
uses the same evaluator. A claim's `Σ_y L̃_i · ẽ_i` has degree 2, so its sums at 0 and at 1 and the
sum of its slopes' products give it at every point, three products a pair (`sum_mul_lines`).
`eq_lo`, the `K_i` and `γ²`, each one value after the coefficient rounds, are applied once a round
(`sum_position_factor`). One path serves every `b` and every CCS, and a pair of v1's positions takes
about 12,100 word operations against 57,600 (computed). The loops run over public counts and read at
public indices. In the aarch64 release assembly the round's work closure and `f_at` hold 55
conditional branches, each on a loop counter, a length or bound, `b`, a term's count or one of its
bits, the matrices' count with LLVM's check that two slices do not overlap, or DIT's saved state. In
the x86_64 release assembly they hold 37 and 15 conditional jumps, and E's product, a function of
its own there, holds none. Each tests a loop counter, a length or a table index against its bound,
the matrices' or the claims' count, `b`, a term's count, its exponent against 0 or 1 or one of the
exponent's bits, or the zeroing and freeing of the sums buffer (read 2026-11-20).
`ct_boundary` passes; no `expose` or `declassify` was added. A timer around each round, in a scratch
build of `full_step`, puts the position rounds at 0.0855 s of a `bits` fold against 0.300 s, 0.201
to 0.244 s less in each of six alternated pairs of runs, median 0.215 s (measured, medians of 6 runs
a side, three folds each, at load averages of 14 to 24 with the Lima VM idle but for 6 to 9 cores in
two of the new runs), 0.21 µs a live column (computed). A `counter` fold's position rounds take
0.0118 s against 0.0341 s, 0.020 to 0.028 s less in each of six pairs (measured). The operation
count gave 0.21 of the base's time and the timer gives 0.29 for `bits` and 0.35 for `counter`. The
rest is loop and iterator work the count leaves out, and for `counter` the threads each of the 20
rounds starts (inferred, since an idle profile at 39a1784 put a fold's thread starts at about 0.03
s). A profile of the new code puts 36% of the rounds' CPU in `pow`, 12% in the rest of `f_at`, 10%
in `NC`, 15% in the products with `γ` and `eq_hi` and 14% in the claims' sums (measured, one run,
load 15), so `F`'s products at the 9 points are now the limit. A `bits` run of three folds retires
128 to 139 billion fewer instructions in each of 12 pairs, about 45 billion a fold, and a `counter`
run 11 to 21 billion fewer in each of the 10 pairs the VM left idle (measured). Whole folds resolve
the change for `bits`. In six alternated pairs of plain runs a fold then took 5.50 s against 5.74 s
at the median, shorter in every pair, and the four pairs the VM left idle, at load averages of 16 to
28, are 0.104 to 0.397 s shorter, median 0.238 s (measured). For `counter` the four idle pairs are
0.010 to 0.054 s shorter, median 0.021 s, as the timer's 0.022 s predicts, inside the 0.24 s by
which a pair under the VM's bursts moved, so its whole folds do not resolve it beyond the idle pairs
(measured). The setup and the peak footprint stay within their spread. The proofs, `ivc/` and
`compressed/` are byte-identical.

**The ring tables bound to E by linearity (2026-11-19).** When the coefficient rounds bind their
sixth bit, each of the `s + 2` whole-cube tables becomes one E entry a position, `entry` of the
position's ring element against `eq(ρ, ·)`. Each `L_{l+1}(u₀, w₀)` table summed its row's cells in
the ring, a ring scale and addition a cell, then took the entry, 64 products in E, and each table
had a pass over the positions of its own. An idle profile at 4a959b2 put the bind at 0.209 s of a
`bits` fold, 3.8%, and 0.061 s of a `counter` fold, 9.8%, on 8.7 and 10.6 cores, with 41% and 6% of
its CPU in `entry`, 32% and 58% in the ring sums and 9% and 14% in copies of ring elements (computed
from its samples, one run each, load 1.6 and 7.6, the Lima VM idle). `entry` is linear, so
`L_{l+1}`'s entry at `j` is `Σ v · entry(w′_b)` over the cells `(j, b, v)`, with `w′_0 = u₀` and
`w′_b = w₀[b]` (Lean's `entryC_claimLC_succ`). `Ring::bind` now binds `w₁` and `w₀` in one pass over
the positions, then every `L_{l+1}` in a second that reads `w₀`'s bound table at each cell's
column, column 0 the entry of `u₀`: an E scale and an addition a cell (`Secret<E>::scale`, Lean's
`ofBase_mul`). `fill` writes several tables in one pass, the positions split over the threads as
`chunks` splits one table. `w₀` is zero from the live positions on (`LinInputs::live`), so a cell
in a column past the kept positions reads zero, as it read `w₀`'s zero before. `Ring` now holds the
step's inputs instead of a variant a table, and the coefficient rounds read `w₁` from `z` alone. The
loops run over public counts and read at public indices. In the aarch64 release assembly the two
passes' work closures and `entry` hold 22, 19 and 3 conditional branches, each on a loop counter, a
length or bound, a position against 0 (`encode_entry`'s `w_0 = 0`), a cell's column against 0 or
against the bound `w₀`'s length, or DIT's saved state. In the x86_64 release assembly they hold 22,
18 and 3 conditional jumps, and E's product, which both passes call, none. Each is on a loop
counter, a length or bound, a position against 0 or against `z`'s length, a cell's column against 0
or against the bound `w₀`'s length, or a coefficient index against 64. The threads' wrapper adds 14
on its work queue's lock and the panic count (read 2026-11-20). `ct_boundary` passes; no `expose` or
`declassify` was added. A timer around the bind, in a scratch build of `full_step`, puts it at
0.0346 s of a `bits` fold against 0.1868 s, 0.151 to 0.176 s less in each of six alternated pairs of
runs, median 0.153 s (measured, medians of 6 runs a side, three folds each, at load averages of 11
to 17 with the Lima VM idle but for a quarter to a third of a core in one pair), and at 0.0049 s of
a `counter` fold against 0.0615 s, 0.050 to 0.058 s less in each of six pairs (measured, load
averages of 2 to 14). Over the two fills that is about 0.10 µs a live column and 0.047 s a fold
fixed (computed), where the profile's estimate was 0.087 µs and 0.026 s. A `bits` run of three
folds retires 105.6 to 110.2 billion fewer instructions in each of the six timer pairs and the four
undisturbed plain pairs, and a `counter` run 42.9 to 45.5 billion fewer in each of 12 pairs
(measured). The prediction, 40 to 60 and 20 to 28 billion, took 1,200 instructions a cell and 2,300
an entry; the two fills' counts give about 2,200 and 3,800 (computed). A profile of the new code
puts the bind at 0.048 s of a `bits` fold on 10.5 cores, with 71% of its CPU in the entries of `w₁`
and `w₀`, 27% in `w₁`'s digits and 2% in the cells (measured, one run, load 1.4), so those two
tables' entries are now the limit. Whole folds resolve the change for `counter`. In six alternated
pairs of plain runs, at load averages of 12 to 24, a fold then took 0.560 s against 0.607 s at the
median, 0.029 to 0.091 s shorter in every pair, and the three pairs the VM left idle are 0.029 to
0.086 s shorter, median 0.056 s, as the timer predicts (measured). They do not resolve it for
`bits`. Two of its six plain pairs ran disturbed, one beside the VM at 6 to 7 cores and one, just
before, whose folds rose from 6.3 to 8.2 s; the four others, at load averages of 20 to 35, are
0.068 to 0.305 s shorter, median 0.141 s, while their base runs spread 0.44 s (measured). The setup
and the peak footprint stay within their spread. The proofs, `ivc/` and `compressed/` are byte-identical.

**The key's SHAKE128 squeezed into words (2026-11-20).** A key element reads its stream as 84
little-endian words, four blocks of SHAKE128's 21 lanes (Lean's `keyStream`). The sponge wrote each
lane into a byte buffer with a call to `memmove`, `keep_words` read the bytes back as the same
words, and the absorb copied each 8-byte chunk of the 85-byte input the same way, 95 calls an
element. An idle profile at f49d4da put the commitment at 86.7% of a `bits` fold, with those
copies and the stub that calls `memmove` at about 4% of its CPU and the sponge's own code at 1.4%
(computed from its samples, one run, load 4.7, the Lima VM at 6%). `shake128` now squeezes bytes or
words (`shake::Output`), a block of words in one copy, and the absorb reads whole lanes as words
and copies only the input's last 5 bytes, 5 calls an element. `keep_words` rejects from the words,
by the same rule. A lane written as 8 little-endian bytes and read back is the lane, as Lean's
`rateBytes` writes it and `wordValue` reads it, so `keyElement` needs no new theorem. The squeeze
copies a public count of lanes, and the absorb reads at public offsets and copies a tail of public
length, so the blinding mask's secret stream sets no branch and no address there. The rejection
branches as before, as `key_elements` documents. `ct_boundary` passes; no `expose` or
`declassify` was added. A timer around `commit_blinded`, in a scratch build of `full_step`, puts
the commitment at 4.412 s of a `bits` fold against 4.621 s, 0.068 to 0.586 s less in each of six
alternated pairs of runs, median 0.185 s (measured, medians of 6 runs a side, three folds each, at
load averages of 11 to 19 with the Lima VM under 5%), and at 0.451 s of a `counter` fold against
0.467 s, 0.0015 to 0.031 s less in each of six pairs (measured, load averages of 5 to 14). That is
about 0.18 µs a live column for `bits` and 0.16 µs for `counter` (computed), where the profile's
estimate was 0.03 to 0.19 µs. A `bits` run of three folds retires 254 to 256 billion fewer
instructions in each of 12 pairs, and a `counter` run 112 to 114 billion fewer in each of 12
(measured). Over the key elements a run derives, the folds', the prover key's and the
compression's, 97.5 and 43.3 million (computed), that is about 2,610 an element, where the
prediction was 2,600 to 3,400. A profile of the new code puts `memmove` at 1.8% of the
commitment's CPU against 4.1%, most of it now the moves of each element's coefficients out of
`key_elements`, the sponge's own code at 0.4% and the SHA3 permutation at 7.8%, so the ring products,
87.8%, are the limit (measured, one run, load 7.5). Whole folds resolve the change for `bits`. In
six alternated pairs of plain runs, at load averages of 12 to 17, a fold then took 5.161 s against
5.361 s at the median, 0.061 to 0.636 s shorter in every pair, median 0.189 s (measured). They do
not resolve it for `counter`. Five of six pairs are shorter, median 0.019 s, inside the 0.10 s by
which its base runs differ (measured). The prover key, which derives 18.9 million key elements,
takes 0.03 to 0.22 s less in every plain pair of both fills (measured). The setup and the peak
footprint stay within their spread. The proofs, `ivc/`, `compressed/` and `golden/` are byte-identical.

**The next witness's product in small integers (2026-11-20).** A fold's next witness is `w₀ + c·w₁`,
one ring product a live column of the public challenge `c`, its coefficients in `[−2, 2]`, and the
column's digit element, its coefficients in `{−1, 0, 1}`. The product went through `Rq::mul_acc`. An
idle profile at 6cd3f6b put the next witness at 0.114 s of a `bits` fold, 2.2%, on 17.6 cores, with
87.9% of its CPU in `Rq::mul_acc` (computed from its samples, one run, load 2.1, the Lima VM idle).
Every coefficient of `c·d` is an integer of size at most `64 · 2 = 128`. `Secret::mul_challenge`
therefore takes the negacyclic convolution of the centred coefficients in `i16`, one row of the
challenge a digit, and reduces each coefficient once (Lean's `coeff_mul_negaConv`,
`negaConv_eq_rows` and `mul_rows_v1`). The rows, `ChallengeRows`, are built once a call. The loop
runs over all 64 digits. Stopping at the 41 that a value can need takes 64.6 ns a product on one
core against 82.2 ns (measured, medians of three rounds), about 1 to 2 ms of a `bits` fold over its
cores (computed), so the kernel takes every digit and needs no theorem about the encoding's top
digits. On one core of an Apple M5 Pro, `w + c·d` takes 82 ns against 1.11 µs through `Rq::mul_acc`,
and 2,200 instructions against 39,800 (measured in a scratch bench, three rounds of 819,200 calls
each, load 1.8 to 3.1). The constant-time reading is in the kernel's bullet below. `ct_boundary`
passes; no `expose` or `declassify` was added. A timer around `next_witness`, in a scratch build of
`full_step`, puts it at 0.0168 s of a `bits` fold against 0.1191 s, 0.100 to 0.119 s less in each of
six alternated pairs of runs, median 0.102 s (measured, medians of 6 runs a side, three folds each,
at load averages of 10 to 18 with the Lima VM under 4% of a core), and at 0.0019 s of a `counter`
fold against 0.0119 s, 0.0087 to 0.0103 s less in each of six pairs (measured, load averages of 2 to
13). That is about 0.098 µs a live column for `bits` and 0.103 µs for `counter` (computed), where
the profile's estimate was 0.073 µs and the prediction 0.08 to 0.09 µs. A `bits` run of three folds
retires 111.7 to 113.2 billion fewer instructions in each of 12 pairs, and a `counter` run 9.3 to
11.2 billion fewer in each of 12 (measured), about 36,000 a live column (computed). The prediction,
14,000 to 16,000, counted `Rq::mul_acc` at about 16,000 instructions, and the bench counts 39,800
for the product and its addition. A profile of the new code puts the next witness at 0.012 s of a
`bits` fold on 19.2 cores, 0.23 µs of CPU a live column against 1.90 µs, with about half of its CPU
in `balanced_ternary_digits` and a quarter in the convolution (measured, one run, load 11.5), so the
64 rounds of the digits are now the limit. Whole folds do not resolve the change. In six alternated
pairs of plain runs, at load averages of 13 to 16, a `bits` fold then took 5.073 s against 5.214 s
at the median, five of six pairs shorter, median 0.120 s, while the base runs of the five pairs
after the first differ by 0.17 s (measured). At load averages of 11 to 19 a `counter` fold then took
0.614 s against 0.618 s, five of six pairs shorter, median 0.011 s, inside the 0.09 s by which its
base runs differ (measured). The setup, the prover key and the compression stay within their spread.
The proofs, `ivc/`, `compressed/` and `golden/` are byte-identical.

**The commitment's products by Karatsuba, summed unreduced (2026-11-20).** An idle profile at
e5d1b96 put the commitment at 12.87 s of the 14.57 s of three `bits` folds (88.3%), on 17.1 cores,
with 87.5% of its CPU in `Rq::mul_acc` and no other caller of it in the run (computed from its
samples, one run, load 2.6, the Lima VM idle). That is 1.70 µs of CPU a product: two convolutions of
32 by 32 words, both operands halved and every slot reduced, folded and joined each time. `X^64 + 1`
splits only into `X^32 ∓ r` (`q − 1` has 2-adic valuation 2), so the lever is the halves'
convolutions. A product now goes through `Pieces` and `Products`. Each operand's halves
`a_i ± r·a_{i+32}` are split twice by Karatsuba into 9 pieces of 8 words, the parts' sums reduced,
so every word is below `q` and every word product below `2^128`; a piece product adds its 64 word
products into its 15 slots of 128 bits and a count of wraps. That is 1,152 word products a ring
product against 2,048. The commitment splits each column's `w + r` and `r` once and each key element
once for its two products, keeps its 2κ sums unreduced over a piece of columns (3,641 at `2^20` on
18 threads), and reduces each once at the piece's end: each slot once, Karatsuba's two joins, the
folds by `X^32 = ±r` and the CRT join. Lean proves that this is the sum of the ring products for any
number of columns (`crt_kara_v1`, `crt_kara_top_v1`). A slot takes at most 8 products a column, so
over at most `2^49` columns its count stays below `2^52`, which `Fq::reduce_wide` needs
(`slot_wraps_lt_v1`). A piece is at most the commitment's column count, and `commit_blinded` and
`setup::commit` assert that this is at most `2^49`. A thread's 36 sums are 233,280 bytes, past the
L1 data cache of both kinds of core (128 KiB on the 6 Super cores, 64 KiB on the 12 Performance
cores), so they live in L2, 4.2 MB for 18 threads against 16 MB and two of 8 MB, and a column reads
and writes each slot of them once a product (computed). `Rq::mul_acc` is one pair through the same
functions, so every product in the crates is one function. Alone it takes 1.48 µs against 1.13 µs,
since a single product reduces 270 slots where it reduced 126 (measured, one core, 9 rounds, load
14). Nothing in `full_step` spends measurable time there, and the IVC verifier's opening,
`setup::commit`, now sums unreduced as the prover does.

The forms compared, each checked equal to today's on random operands, zero, `q − 1` everywhere and
`q − 1` in the low half, are below. The bench took 18 rows of 256 columns, today's product copied
in, under DIT, medians of 7 rounds alternated, at load averages of 2.4 to 4.7 (one core) and 2 to 12
(18 threads, ranges of 3 rounds). Inside `commit_blinded` all five ran in one scratch build, chosen
by an environment variable, three alternated rounds of `bits` at load averages of 8 to 37 with the
Lima VM at 2 to 14 cores, and every form gave the same commitments (measured):

| Form | One core, a product | 18 threads, a product a thread | `commit_blinded`, a `bits` fold | Instructions, a run |
|---|---|---|---|---|
| Today | 1,185 ns | 1.69 to 2.04 µs | 5.26 to 7.44 s | 6,843 G |
| Halved once, lazy over columns, no Karatsuba | 791 ns | 1.31 to 1.52 µs | 4.12 to 5.99 s | 5,949 G |
| One level of Karatsuba, lazy | 511 ns | 0.70 to 0.79 µs | 2.42 to 3.45 s | 4,187 G |
| Two levels, lazy (kept) | 424 ns | 0.61 to 0.69 µs | 1.79 to 2.43 s | 3,955 G |
| Three levels, lazy | 0.32 of today's | | 2.06 to 3.09 s | 3,962 G |

Two levels won every round. Three levels retire as many instructions, with sums of 326,592 bytes a
thread. Halving once and reducing a product took 1,003 ns on one core. Product scanning, each slot
summed in registers, lost to today's order once Karatsuba was in, 588 ns at one level with the two
products of a key element together against 511 ns, so neither was built in.

A timer around `commit_blinded`, in a scratch build of `full_step`, puts the commitment at 1.923 s
of a `bits` fold against 4.499 s at the median, 2.21 to 3.35 s less in each of six alternated pairs
of runs, median 2.58 s (measured, medians of 6 runs a side, three folds each, at load averages of 17
to 30 with the Lima VM at 0 to 11 cores), and at 0.219 s of a `toy` fold against 0.520 s, 0.244 to
0.386 s less in each of six pairs (measured, load averages of 9 to 28, the VM at 2 to 11 cores). The
two `bits` pairs the VM left idle gave 1.858 against 4.193 s and 1.887 against 5.210 s. That is
about 2.46 µs a live column for `bits` and 3.05 µs for `toy` (computed), where the prediction was
2.3 to 2.7 µs. A `bits` run of three folds retires 3,004 to 3,012 billion fewer instructions in each
of 6 pairs, and a `toy` run 278 to 288 billion fewer in each of 6 (measured), about 26,600 a product
(computed), where the prediction was 2,700 to 3,000 and 250 to 290 billion. A profile of the new
code puts the commitment at 6.31 s of three `bits` folds' 8.06 s (78.2%), on 17.0 cores, with 64.8%
of its CPU in `Products::add`, 0.61 µs of CPU a product as in the bench on 18 threads, the SHA3
permutation at 17.8%, `memmove` at 6.0%, moving pieces, key elements and the sponge's words, and
`Rq::pieces` at 5.9% (measured, one run, load 13.6, the Lima VM idle). The pieces' word products are
now the limit. Whole folds resolve the change. In six alternated pairs of plain runs, at load
averages of 15 to 28 with the Lima VM at 0 to 8 cores, a `bits` fold then took 2.576 s against 5.322
s at the median, 2.47 to 4.30 s shorter in every pair, and 2.47 to 2.98 s shorter in the four pairs
the VM left idle; a `toy` fold then took 0.329 s against 0.594 s, 0.23 to 0.51 s shorter in every
pair, at load averages of 9 to 22 (measured). The setup, the prover key and the compression stay
within their spread. The proofs, `ivc/`, `compressed/` and `golden/` are byte-identical. The constant-time reading is in the product's bullet under load-bearing
decision 2. The ignored dudect test, run with its default settings on each side one after the other,
passes on both: `commit_blinded`'s max |t| over its crops is 0.70 against 1.90 at e5d1b96, its
median call 5.82 ms against 11.32 ms, and `encode_entry`'s, unchanged code, 2.20 against 1.89
(measured, one run each, load averages of 1.9 to 6.6, the Lima VM idle but for the last minute of
the new run at 2 cores).

**The commitment's elements and pieces written in place (2026-11-20).** An idle profile at 023db13
put the commitment at 5.44 s of three `bits` folds' 7.12 s (76.4%), on 17.2 cores, with `memmove` at
6.5% of its CPU and `memset` at 0.9% (computed from its samples, one run, load 2.1, the Lima VM
idle). Of the `memmove`, 39% came from `Rq::pieces`, which built each half's pieces in a `map`,
copied them twice and copied the whole once more on return; 36% from the key, whose
`outs.map(keep_words)` moved each 512-byte element five times through `try_map` and once more out of
`CommitKey::elements`; 9% from `add_columns`, which copied each operand's pieces four times through
`from_fn` and `map`, and `w + r` once; and 16% from the sponge, which keeps its copies.
`Rq::pieces`' own CPU is mostly arithmetic, the 32 products by `r` and the parts' sums.
`Rq::pieces`, `Secret<Rq>::pieces`, `key_elements` and `CommitKey::elements` now write into the
caller's buffer, and `keep_words` rejects straight into the element. `add_columns` keeps one buffer
of key elements and one of pieces for all κ rows of a pair of columns. So `keep_words` zeroes the
element before it keeps words, as its own array was zeroed before, and the rejection keeps its loop
and its branches. `setup::commit` reads through `elements` too, and `CommitKey::element`, which only
it called, is gone. In the aarch64 release assembly of `full_step`, `Rq::pieces` calls nothing,
against a `bzero` and three `memcpy`; the row loop is `key_elements`, `Rq::pieces` and two
`Secret<Products>::add`, with no copy; and the work closure makes 13 `memcpy` calls against 34
(read). That is about 4.6 KB copied a live column against 159 KB, and 17 KB zeroed against 36 KB
(computed from the calls). The values and the order of every operation are unchanged, so Lean's
`keyStream`, `keyElement` and `crt_kara_v1` name the same functions and need no new theorem. No
golden element keeps fewer than 64 words, so a test rejects a stream with 28 words below `q` into an
element that held 7 everywhere; dropping the zeroing fails it and no other test.

A timer around `commit_blinded`, in a scratch build of `full_step`, puts the commitment at 1.991 s
of a `bits` fold against 2.202 s at the median, 0.152 to 0.336 s less in five of six alternated
pairs of runs, median 0.25 s (measured, medians of 6 runs a side, three folds each, at load averages
of 14 to 21 with the Lima VM at 0 to 1.8 cores). The sixth pair was 0.019 s longer, the VM going
from 0.15 to 0.86 cores between its two runs. A `toy` fold's commitment then took 0.1706 s against
0.1846 s, 0.0103 to 0.0184 s less in every pair, median 0.0144 s (measured, load averages of 10 to
14). That is about 0.24 µs a live column for `bits` and 0.15 µs for `toy` (computed), where the
prediction was 0.09 to 0.14 µs and 0.008 to 0.015 s. A `bits` run retires 130 to 150 billion fewer
instructions in each of 12 pairs, and a `toy` run 16 to 22 billion fewer in each of 12 (measured),
about 42,800 a fold's live column (computed from the two fills' medians). The prediction, 55 to 70
and 13 to 16 billion, took a `memcpy` at about 0.1 instructions a byte. A scratch probe of the
system's `memcpy` measures 0.19, 111 instructions for 512 bytes and 231 for 1,152 (measured), which
brings the calls above to about 33,500 a column (computed); the rest is copies inlined as loads and
stores. A profile of the new code puts `memmove` at 0.3% of the commitment's CPU, the sponge's state
and `w + r`, and `memset` at 0.8%, with `Products::add` at 69.6% and the SHA3 permutation at 18.6%
(measured, one run, load 5.8, the VM at 0.3 cores), so the products are the limit. Whole folds
resolve the change for `bits`. In six alternated pairs of plain runs a fold then took 2.912 s
against 3.038 s at the median, 0.26 to 0.52 s shorter in five pairs and 0.22 s longer in one, at
load averages of 13 to 25 with the VM at 0 to 14 cores; the two pairs with the VM under a core were
0.37 and 0.26 s shorter (measured). They do not resolve it for `toy`. Five of six pairs are shorter,
median 0.012 s, inside the 0.05 s by which its base runs differ, at load averages of 13 to 19
(measured). The setup, the prover key, the compression and the peak footprint stay within their
spread. The proofs, `ivc/`, `compressed/` and `golden/` are
byte-identical. The constant-time reading is in the product's bullet under load-bearing decision 2.
The ignored dudect test, run with its default settings on each side one after the other, passes on
both: `commit_blinded`'s max |t| over its crops is 1.23 against 1.96 at 023db13, its median call
4.95 ms against 5.33 ms, and `encode_entry`'s, unchanged code, 1.31 against 1.46 (measured, one run
each, the base from a load average of 22 after the timed runs down to 1.8, the new from 1.8 to 5.8,
the VM at up to 1.2 cores).

**The commitment's word products in tiles (2026-11-20).** The profile after the in-place writes put
`Products::add` at 69.6% of the commitment's CPU (above). In the aarch64 release assembly at b1e5b00
a word product is `ldp`, `mul`, `umulh`, `adds`, `adcs`, `stp`, `ldur`, `cinc` and `stur`: it reads
its slot's 128 bits and count and writes them back, and the next word of `a` reads the slot again 7
products later (read). A scratch bench of one thread's rows, 36 sums over 64 pairs of columns under
DIT, names the limit. The loop takes 1.59 to 1.65 cycles and 9.75 instructions a word product. With
each product replaced by a sum of its operands, no multiply, it takes 1.64 to 1.69 cycles, and with
2 sums in place of 36, all in L1, 1.60 to 1.63. In inline assembly `mul`, `umulh`, `adds`, `adcs`
and `cinc` for 8 independent products, with no memory, take 0.855 cycles a product, and `mul` and
`umulh` alone issue 2.95 a cycle (measured, cycles from the process's counters, load averages of 6
to 19, the Lima VM at 1 to 14 cores). So on one core the slots' loads and stores limit the loop, not
the multiplier and not L2.

`Products::add` now takes each piece product in two tiles of 4 words of `a` by the 8 of `b`. A tile
sums each of its 11 slots' products in registers, 128 bits and a count of its own wraps, and adds
that sum to the slot once, so a piece reads and writes 22 slots against 64. The forms below were
each checked equal to today's, every slot's 128 bits and count, on random words, zero and `q − 1`
everywhere (measured, one core, 1.8 million ring products of 1,152 word products a form, and 18
threads in two rounds at load averages of 7 to 19 with the VM at 1.3 to 14 cores):

| Form | Cycles, a word product | Instructions, a word product | 18 threads, ns of wall a ring product |
|---|---|---|---|
| Today | 1.59 to 1.65 | 9.75 | 33.5 to 55.0 |
| Each slot scanned over a piece's 16 words | 2.18 to 2.44 | 17.6 | 58.0 to 83.2 |
| Two columns a pass, today's order | 0.93 to 1.08 | 7.53 | 26.1 to 37.9 |
| 2 × 8 tiles | 1.19 to 1.25 | 7.44 | 33.0 to 39.8 |
| 4 × 8 tiles (kept) | 0.88 to 1.11 | 6.99 to 7.07 | 25.7 to 38.2 |
| One 8 × 8 tile | 1.62 to 1.78 | 10.46 | 50.4 to 61.6 |
| Two columns into 2 × 8 tiles | 1.03 to 1.13 | 6.55 | 36.6 to 39.0 |
| Two columns into 4 × 8 tiles | 1.55 to 1.56 | 11.14 | 43.3 to 60.0 |

The 8 × 8 tile and the scanned forms spill their operands (inferred from their instruction counts).
The kept form's 5 integer instructions a product (64 `mul`, 64 `umulh`, 64 `adds`, 64 `adcs`, 28
`cset`, 28 `adc` and 8 `cinc` a piece, read) run at 0.88 to 0.90 cycles on a quiet VM against the
0.855 that the same 5 take without memory, so on one core the integer pipes are now the loop's limit
(inferred). NEON, bounded and not built: 64-bit lanes with no carry take limbs of at most 22 bits
for `umlal`'s sums, 9 limb products a word product, 4.5 two-lane `umlal` a word product, at least
1.1 cycles if all four vector pipes take them (not measured), against the scalar 0.88, before the
limbs' splits and a carry plan for a thread's columns (computed). Inside `commit_blinded` the kept
form and the two columns in 2 × 8 tiles ran in one scratch build, chosen by an environment variable,
each in six alternated timed `bits` pairs against BASE's binary. The tiles' commitment then took
1.432 s against 1.893 s at the median, 0.25 to 0.93 s less in every pair, at load averages of 16 to
29 with the VM at 1 to 9 cores, and the pairs' 1.447 s against 1.954 s, 0.48 to 0.59 s less in every
pair, at 13 to 16 with the VM at 1 core. Runs retired 369 to 374 and 427 to 432 billion fewer
instructions (measured). The pairs
need an entry point beside `add` that `Rq::mul_acc` and `setup::commit` cannot use, since they take
one product at a time, so the tiles are kept, one product path for every caller.

Lean's `lazy_tile` proves that a tile's sum added once, its low part with a carry and its count with
that carry, leaves the slot as the tile's products added one at a time do, so `lazy_sum`,
`lazy_residue` and `slot_wraps_lt_v1` read the slot unchanged (`RqCCrtProduct`). R3's test of
unreduced sums fails on each of three mutations of the tile: the tile's own wraps dropped, the
slot's carry dropped, and the last word of `b` dropped from a tile.

A timer around `commit_blinded`, in a scratch build of `full_step`, puts the commitment at 1.452 s
of a `bits` fold against 1.876 s at the median, 0.41 to 0.95 s less in each of six alternated pairs
of runs, median 25.1% less and 21.5% in the closest pair (measured, three folds a run, at load
averages of 16 to 23 with the Lima VM at 1 to 3.3 cores but for the first base run, at 10.5). A run
retires 357 to 364 billion fewer instructions and 74 to 96 billion fewer cycles in each pair
(measured). That is about 0.45 µs a live column (computed). The prediction from the bench, before
the prototypes ran, was 20 to 26% of the commitment and 350 to 360 billion instructions for the
three folds' commitments, from 2.7 to 2.8 fewer instructions a word product (computed). A `toy`
fold's commitment then took 0.128 s against 0.192 s, 0.041 to 0.119 s less in every pair, at load
averages of 12 to 20 with the VM at 1 to 7.9 cores, and a `toy` run retires 33 to 35 billion fewer
instructions (measured). Whole folds resolve the change for `bits`. In six alternated pairs of plain
runs a fold then took 2.039 s against 2.531 s at the median, 0.39 to 0.54 s shorter in every pair,
at load averages of 17 to 20 with the VM at 1 core (measured). They do not resolve it for `toy`:
four of six pairs are shorter, median 0.061 s, and two are 0.009 and 0.012 s longer, at load
averages of 14 to 17 with the VM at 1 to 7.5 cores (measured). The setup, the prover key, the
compression and the peak footprint, 22.6 GB, stay within their spread. The proofs, `ivc/`,
`compressed/` and `golden/` are byte-identical. A profile of the
new code puts the commitment at 4.64 s of three `bits` folds' 7.08 s (65.5%), on 15.7 cores, with
`Products::add` at 61.3% of its CPU, the SHA3 permutation at 24.1% and `Rq::pieces` at 7.9%
(measured, one run, load 3.4, the VM at 0.3 cores). That is 44.7 s of CPU in the add against 65.8 s
in the profile above, 1.47 times faster on 16 cores where one core gives 1.8 (computed), and the
products are still the commitment's limit. The constant-time reading is in the product's bullet
under load-bearing decision 2. The ignored dudect test, run with its default settings on each side
one after the other, passes on both: `commit_blinded`'s max |t| over its crops is 2.44 against 0.10
at b1e5b00, its median call 2.67 ms against 5.35 ms, and `encode_entry`'s, unchanged code, 2.16
against 2.13 (measured, one run each, the base from a load average of 14 down to 2.9 with the VM at
1.2 cores, the new from 2.9 to 3.4 with the VM at 1 to 0.3 cores).

**κ = 16 (DR-031, 2026-11-20).** `Profile::V1` has κ = 16, so a fold derives 17 key elements a live
column against 19 and takes 32 ring products against 36, and Akita's key polynomial has 16 rows
in 4 variables, 30 variables in all, against 18 rows padded to 32. `examples/full_step.rs` ran
BASE `7cf9457` against the κ = 16 tree in five alternated pairs a block, with BASE's room on both
sides, three folds a run, at load averages of 3.2 to 17.7 with the Lima VM at about one core
(measured). A `bits` fold took 1.990 s against 2.104 s at the median, 0.060 to 0.186 s shorter in
four pairs, and a run retired 261 to 262 billion fewer instructions in every pair. The fifth
pair's κ = 16 run took 2.681 s a fold with nothing seen to explain it. A `toy` fold took 0.240 s
against 0.264 s, 0.021 to 0.030 s shorter in the four pairs the VM left at one core. The
commitment's 11% fewer products and key elements predicted 0.14 to 0.17 s for `bits`, and F′'s 6%
fewer columns add about as much again for `toy` (inferred). The prover key took 2.62 s against
2.86 s, compression alone 5.26 s against 5.62 s for `toy`, and the peak footprint 21.0 GB against
22.6 GB for `bits`. Verification is unchanged. `bits`'s compressed proof is 110,163 bytes against
112,960, and its uncompressed one 2,993,152 bytes smaller, F′'s 5,842 fewer live columns (all
measured). DR-031 lists every instance's Module-SIS bits and every size before and after.

**Field and ring (DR-022, 2026-11-13).** v1 is `q = 2^64 − 59` with `R_q = F_q[X]/(X^64 + 1)`,
κ = 16 (DR-031, down from DR-022's 18), challenges in `[−2, 2]^64`, `T = B_C·N = 128`,
`E = F_q[u]/(u² − 2)` and Poseidon2 with `x^7` and 8 + 22 rounds, SuperNeo's instance (DR-026). A ring element is 64
coefficients, 512 bytes. A ring product splits
`X^64 + 1 = (X^32 − r)(X^32 + r)`, `r² = −1`, multiplies modulo each factor and joins the halves
by CRT (`Rq::mul_acc`, 1.15 µs a product on an Apple M5 Pro, measured). The commitment, public
and blinded, takes every product through it. `ℓ₀ = 6` bits index all 64 coefficients, so the
merged sum-check has no padding slots. Goldilocks, `Φ_43`
and the 128-point transform (`Spectrum`) are deleted. Sections dated before 2026-11-13 describe
Goldilocks and `Φ_43` at κ = 29, and their numbers are as measured then.

This design came out of three competing sketches, called candidates A, B and C below. The base
is candidate B, with grafts from A and C. The candidates themselves were throwaway and are not
kept. The workspace is `Cargo.toml` at the repository root and 5 crates under `crates/`: 57 `.rs`
files, about 7,500 lines. Status on 2026-10-28, after DR-014's public state, run object, run
verifier and step builder, DR-010's one-element witness layout, v1's ring `F_q[X]/(Φ_43)` at
κ = 29 (DR-012), and DR-015's merged step, which replaced Π_CCS, Π_NC and the fold at degree
`ℓ₁ + 1` with one sum-check and the fold at degree 1. DR-018's Phase 8 deleted the run object and
the run verifier, and DR-018's IVC (`protogalattice/src/ivc/`) took their place, until DR-027's
cutover replaced it with `stack_ivc/`. The items below are as measured then:

- `cargo check --offline --workspace --all-targets` passes with no warnings, and so does
  `cargo clippy`.
- The verifier-only build, `cargo check -p protogalattice --no-default-features`, passes for
  `wasm32-unknown-unknown` and for `wasm32v1-none` (which has no `std` at all), `verify_run`, the
  decider key and the step builder included (`verify_run`, deleted in DR-018's Phase 8). Its
  dependency graph contains `sha3`, but neither `subtle` nor `zeroize`.
- One body is still `todo!()`, the Grain generator. The dudect loop was filled on 2026-10-31. The
  golden circuit is built through the step builder and matches Lean's cell for cell.
- `cargo test --offline --workspace`, run from the repository root against `vectors/`, gives
  **55 passed, 0 failed, 6 ignored** (measured 2026-10-31; 54 before the test of the verifier
  key's κ and b bound). The step's tests read DR-015's families, `fs/`,
  `run/` and `golden/poseidon2/`, named once in `pgl_testvec` (`FS`, `RUN`,
  `GOLDEN`). That includes the honest runs and the golden Poseidon2 run, a linked chain at state
  width 16, reproduced byte for byte through the run object on the CPU backend, package included;
  every `run_reject.json` case given its reason by `verify_run`; every `fs/` step proved
  byte for byte and verified, and every rejection given its reason; and a step of rows `a·b·b + s^7 = c`
  built through the step builder, 4 rows and 6 columns padded to a square of 8, proved and verified on
  the linked run's states. DR-018's Phase 8 deleted the run object, the package, both
  `run_reject.json` files and `verify_run`. Seven planted mistakes each fail tests: `σ` dropped
  (9 tests), `Y'_0` left out of the final check (10), `ẽ_1`'s sign (10), the running claim from 0
  (10), the words with `n = 8` (17), `v_acc` without `e` (1, `e_nonzero`) and `P_l` dropped (12)
  (measured 2026-10-28).
- `verify_run` (deleted in DR-018's Phase 8) on the golden package (134,984 bytes, κ = 29, m = 256,
  3 steps) takes 19.8 ms in a release build on one core of an Apple M5 Pro, against 25.8 ms for the
  step before DR-015 on its 138,536-byte package, measured alternately with it (medians of 7
  processes of 9 calls each, ranges 19.4 to 20.3 and 25.6 to 26.7 ms, load near 6). A `sample`
  profile splits the merged side: the final check is 87%, almost all its opening (deriving 7,424 key
  elements 54% of the run, multiplying them 31%); its claim rows at `r` are about 1%, scalar times
  ring products where the old rows took ring products, which is the 6 ms saved; the three step
  verifiers are 11%, most of it the output accumulator's digest. One proving step of the golden
  circuit, from the starting accumulator, its self-verification included, takes 48.7 ms against 50.5
  ms (ranges 47.7 to 49.1 and 49.7 to 50.9 ms; an earlier set at load 5 gave 46.6 against 49.9): the
  merged sum-check's products in E are 59% of it and the commitment 35% (measured 2026-10-28).

## Usage (caller's view)

**Call site 1: a node that proves its application's steps recursively (prover side).** This is
compiled as `crates/protogalattice/tests/usage.rs`.
- The application's step is a `StepBuilder<Row>` circuit on a state of 4 elements, built in
  Rust. The node never runs Lean.
- Lean's package for the one step circuit, `F'` on the lane cube (DR-018, DR-027, DR-030), is
  loaded once, at node start: its CCS, the witness program that fills it and the width of its
  input slot, as `lake exe pgl-lane-package` writes them. It is the same for every application,
  and `LaneAssembly::new` attaches the application to it, on v1's layout.
- Each recursive step takes the step's private inputs. The application's `execute` gives the next
  state and its own columns, and the step proves `F'`, which checks the previous fold, with the
  application attached.
- A run of `n` steps from `z0` ends in one final proof, or in none when `n = 0`. A run has at
  most `L = 64` steps (DR-027, "Dropping the refresh"): a run of `n` steps takes `n` folds into
  one accumulator, the last in `finish`, and an accumulator takes at most 64.

```rust
use protogalattice::{Cpu, Fq, KeySpec, LaneAssembly, LaneIvc, LaneIvcKey, LaneSetup, Package, Row, Secret, StepBuilder, StepCircuit, verify_lane_ivc};

fn application() -> Result<StepCircuit, BuildError> {
    let mut b = StepBuilder::new(Row, 4, 2);
    let (z, amount) = (b.input_state(), b.private_inputs());
    let one = b.mul(amount[0], amount[1]);                           // the amount times its inverse, 2 rows
    b.assert_eq(one, Fq::ONE);                                       // so the amount is not 0
    b.finish(&[z[0] + amount[0], z[1].into(), z[2].into(), z[3] + Fq::ONE])
}

struct Prover { assembly: LaneAssembly, setup: LaneSetup, cpu: Cpu }

impl Prover {
    fn new(fprime: &Published, seed: [u8; 32]) -> Result<Prover, NodeError> {
        let assembly = LaneAssembly::new(fprime.load()?, application()?)?; // F' with the application attached, in Rust
        let setup = LaneSetup::new(assembly.to_ccs(), assembly.layout().clone(), assembly.profile(), KeySpec::Seed(seed))?;
        Ok(Prover { assembly, setup, cpu: Cpu::default() })
    }

    fn prove_trace(&self, z0: &[Fq], steps: &[[Secret<Fq>; 2]]) -> Result<(Vec<Fq>, Option<Vec<u8>>), NodeError> {
        let mut ivc = LaneIvc::start(&self.assembly, &self.setup, &self.cpu, z0)?; // StateWidth unless z0 has 4 elements
        for inputs in steps {
            ivc.step(inputs)?;                                          // Execute(Unsatisfied) for an amount of 0, Full after 64 steps
        }
        let zn = ivc.state().to_vec();
        Ok((zn, ivc.finish()?.map(|proof| proof.to_bytes())))               // U_n ‖ the last input state ‖ the bundle ‖ U_{n+1}'s witness
    }
}
```

Every library error converts into the node's own `NodeError`: `PackageError`, `BuildError`,
`AssemblyError`, `SetupError`, `IvcError`, `BackendError` and `IvcReject` are all
`#[non_exhaustive]` and typed.

`prove_lane`, the step prover that `LaneIvc::step` and `LaneIvc::finish` call, is
transactional and deterministic:
- The state advances only after the finished proof passes the verifier.
- On any error the state is unchanged.
- A retry gives the same bytes.

A run of `n` steps folds `n` times, the last in `finish`, each fold into the one accumulator at
fold index `i − 1` for step `i`. So a run takes at most `L = 64` steps, and `LaneIvc::step`
refuses the 65th before the application runs (`IvcError::Full`). The run is then as it was,
and `finish` proves its 64 steps. `LaneIvc::step` runs the application first, and only then
proves. On an error the run is as it was, so a node may try other inputs, or `finish`. The
exception is `IvcError::Package`, where `F'`'s witness program gave values its own rows
reject, so the package is broken and the run cannot go on. `LaneIvc::finish` consumes the run.

**Call site 2: the IVC verifier.** It holds public data only, and it builds with
`--no-default-features` for `wasm32-unknown-unknown` and `wasm32v1-none` (checked 2026-11-22 with
`cargo check`, after DR-030's unit H6e, `lifecycle`, the assembler and `LaneIvcKey` included). It
attaches its own copy of the application to Lean's package, so the key derives
`pgl/pp`, the tags and the public cells from a CCS the verifier built itself. It reads the
witness program only for `F'`'s column count, where the application's own columns begin. The key
is a `LaneIvcKey`, which only `LaneIvcKey::new` builds, from a `LaneAssembly`, and
`verify_lane_ivc` takes no other type. `F'` alone is a complete CCS in which `z_{i+1}` is free,
so a key on it would accept state chains that follow no application. `Package` gives out no CCS.
The key takes its profile from the package, v1's for every package Lean emits, since `F'` checks
folds of that profile alone and Lean's theorems cover no other. `LaneIvcKey::new` takes no
profile, and `LaneIvc::start` refuses a setup under another (`IvcError::Profile`).
`LaneIvcKey::new` consumes the assembly, so a verifier that builds its key before it reads the
proof does not hold the two together.

```rust
fn check_trace(fprime: &Published, seed: [u8; 32], n: u32, z0: &[Fq], zn: &[Fq], proof: Option<&[u8]>) -> Result<(), NodeError> {
    let key = LaneIvcKey::new(LaneAssembly::new(fprime.load()?, application()?)?, seed);
    verify_lane_ivc(&key, n, z0, zn, proof)?;   // Err(IvcReject::OutputHash), Err(IvcReject::Step(Reject::IndexAtCap)) past 64 steps, …
    Ok(())
}
```

`proof` is `None` exactly when `n = 0`. The verifier checks the output hash, runs the step
verifier once, on the last fold, from `U_n` at fold index `n − 1`, and runs the final check on its
output with the proof's witness. `F'` ran the fold verifier on every fold before that one
(`SPEC.md`, Algorithm 5). Past 64 steps the last fold's index is 64 or more, which the
step verifier refuses (`Reject::IndexAtCap`), so the verifier needs no check of the cap of its
own.

**Call site 3: a GPU crate, plugged in at run time and held to the vectors.**

```rust
let gpu: Box<dyn protogalattice::backend::Backend> = pgl_cuda::open(device)?;  // SPI_VERSION = 1
let mut state = LaneRunState::initial(&setup, gpu.as_ref())?;    // the witness lives on the device
let bundle = prove_lane(&setup, gpu.as_ref(), &mut state, z)?;   // same bytes as Cpu
pgl_conformance::all(gpu.as_ref());                              // the lane run and golden families, byte for byte
```

**Call site 4: a contributor changing the transcript.** There is one place to edit,
`crates/protogalattice/src/folding/transcript/schedule.rs`, and `folding/transcript/rounds.rs` for the statement and the rounds.
Each line there names its label and its count from the shape. The tag, the proof layout, the
proof length, the prover and the verifier all follow from that line:

```rust
self.tr.f = self.r.send::<Rq>("fold/F", T, f);
self.tr.alpha_f = self.r.squeeze_one::<Challenge>("fold/alpha");
```

## Problem

The goal is to port Lean's executable reference in `formal/ProtogaLattice/` to a Rust prover,
verifier and final check that reproduce every v1 vector byte for byte. Six things make the shape
non-obvious:

- **Sizes are runtime data.** ℓ₁, s, the CCS degree and the state width come from the
  application, and with them come m, ℓ, kl, kh, the readings `s + 2`, `ℓ₂`, `stackProofLen` and
  both tags. Starstream picks its batch size at run time.
- **Lean writes the step's order five times:** `stackStepPattern`, `stackChallenges`,
  `stackFsProof`, `encodeStackProof`/`decodeStackProof` and `stackProofLen`.
- **Shared arithmetic, one-sided secrecy.** The same ring arithmetic touches public and secret
  data, and only the prover's side must be constant-time. The prover runs on the user's machine
  over private data.
- **A runtime-pluggable GPU seam.** The heavy loops must sit behind it, with the host checking
  every result.
- **Sizes nothing can materialize.** At v1's size (`2^20`) the key would be 9 GiB, the witness
  is 512 MiB, and one sum-check table over the `2^26` cube is 1 GiB (computed), so the prover builds none
  (open question 6).
- **Constraints carried in:**
  - no `unsafe` in our crates;
  - a `no_std` verifier for wasm32;
  - only well-known dependencies;
  - Starstream's circuits are R1CS over Goldilocks, which was v1's field from DR-012 until
    DR-022 moved v1 to `2^64 − 59`.

## Shape

### Crate map (downward-only)

| Crate | Lean layer | Holds | Deps |
|---|---|---|---|
| `pgl-arith` | `Rq/Native`, `Rq/Basic`, `Rq/Crt`, `Fq2/Basic`, `Codec/Bytes` | `Fq`, `E` (with its conjugate), `Rq` (newtype; products through the two factors of `X^64 + 1`, three levels of Karatsuba on each half and CRT, as `Pieces` and the unreduced sums `Products`, Lean's `crt_kara_v1`), `Challenge`, the codec, `Wire`, and the generic `Ring` | none |
| `pgl-hash` | `Implementation/Transcript/Hash/`, `Spec/Transcript/FiatShamir/Transcript.lean`, `Implementation/Transcript/FiatShamir/Duplex.lean`, `Spec/Transcript/Duplex/Model.lean` | SHAKE (its sponge on `keccak`'s permutation), Poseidon2 (generic over `Ring`; the constants once), `Duplex`, frames and tags, `Sample`, **the roles `Record`/`Hash`/`Check`** | `pgl-arith`, `keccak` |
| `protogalattice` | everything above the duplex | the public API, the schedules, the protocol modules (all private), and the backend SPI with `Secret`. The `prover` feature is on by default. | `pgl-hash`; `subtle` and `zeroize` with `prover` |
| `pgl-testvec` (test-only) | the JSON vectors and `F'`'s package | raw words, `RawApp`, the step's families (`lane_fs/`, `lane_run/`, `lane_golden/poseidon2/`, one line each), and a `MANIFEST.sha256` check on every load; the lane package's metadata, its decompressed files and its golden words (`lane_package_meta`, `package_file`, `golden_words`), and the memory package's metadata (`memory_package_meta`) | `serde_json`, `sha2`, `lzma-rs` |
| `pgl-conformance` (test-only) | the lane run and golden families' runs and decide rejects, and `lane_fs/`'s verifier cases | `all(&dyn Backend)`, `lane_setup_of`, `lane_ccs_of`, `ccs_of`, through the public API only | `protogalattice` |

Future homes:
- GPU backends: `pgl-cuda` and `pgl-metal`, each implementing `backend::Backend`;

### Data structures first

- **`StepShape`** is the one validated size record: 4 numbers from the CCS (ℓ₁, s, the degree and
  DR-014's state width `w`) and 3 from the `Profile` (κ, b, L). The CCS is square, `2^ℓ₁` rows and
  columns: `Ccs::new` pads the smaller side with zero rows or columns (DR-015, section 2).
  - Every derived size is a method: m, ℓ₀ = 6, ℓ, `kl = 2b`, `kh = max(2b, deg + 1)` and each
    round's degree.
  - The stacked step's sizes are derived in `stack/mod.rs`, as in `Spec/Parameters/Profile.lean`: the
    `J = s + 2` readings each instance sends (`reading_count`, `stackReads`), the `ℓ₂ = ⌈log₂ J⌉`
    coordinates of `λ⃗` (`ell2`, `stackLam`), the fold's `ν = 2` rows (`ROWS`) and
    **`t = ⌈log₂ ν⌉ = 1`** (`T`, `stackT`). At v1 they are 6, 3, 2 and 1. None is a profile field.
  - So are the **12 parameter words** (`param_words`, `Params.words`), which DR-027 keeps.
    `n = sν = 2s` counts the matrices' claim rows and `d = 1` is their degree (DR-015, section 4);
    the rest come from the profile.
  - `StepShape::new` is crate-private and checks every invariant once.
  - There is no fold degree to choose: the fold has degree 1, so `Profile` has no `fold_degree`
    and `prove_stack` no `FoldDegreeTooSmall`.
- **`StackTags`** holds `{step, proof_words, acc}`: the stacked step's tag and proof words, and
  the stacked accumulator's tag. It is recorded once per application by walking the step's
  schedule and the digest schedule under `Record`, with today's domains and parameter words, so
  only the patterns tell the tags from DR-015's. No pattern and no proof-length formula is written
  by hand.
- **`StackTrace`** holds every challenge and message of a step from α on, in schedule order. It
  is crate-private. Only the last phase of the schedule hands one out, and then it is complete.
- **One step kind (DR-027).** The stacked light step folds a fresh instance into an accumulator
  below `L` folds. Rust's refresh went with F1, since v1 has none.
  - `StackBundle` is its one bundle type, over `folding/transcript/bundle.rs`'s private body (`s_out`, the fresh
    commitment, the proof), with its own wire kind and proof length.
  - After the API's size and key checks, the verifier's reasons are `Reject`'s `IndexAtCap`,
    `ProofLength`, `NonCanonicalWord` and `FinalCheck`, in Lean's order (`stackFsCheck`).
- **The proof is the `Hash` role's tape:** the sent words in order, encoded LE8, 5,696 bytes at
  `2^20` (`stackProofLen`, `StackKey::proof_len`). Decoding checks the length
  and canonicity, then the `Check` role reads the tape. There is no proof struct and no proof
  codec.
- **The public state (DR-014).** A CCS declares its state width `w`, and `Ccs::new` refuses
  `2w ≥ cols`. Columns `1..=w` hold the input state and `w+1..=2w` the output state. The cells in
  those columns are the *public cells*; `Ccs::into_parts` splits them off:
  - `CcsSummary` keeps `w` and each matrix's public cells, so the step verifier computes
    `P_l(ρ_hi) = Σ eq(ρ_hi, row) · v · x_col` itself (`stack::step`'s checks through
    `circuit::ccs::public_term`, one `eq` per cell);
  - `Setup` keeps the rest, `M^priv` (`privCCS`), which the claims and the final check's rows
    read. The sum-check's CCS term reads both halves, the whole matrix.
  - The statement absorbs `pgl/state`, `s_in` then `s_out`, after `fresh/cm`, only when `w > 0`,
    so the pattern, and with it the tag, binds `w`, and `w = 0` keeps DR-008's pattern.
    `ccsWords` ends with `w` when `w > 0`.
- **Public objects, all with canonical bytes but the key:**
  - `StackKey { shape, summary, pp, tags }`, the summary with the public cells, built from
    public data by `StackKey::new(summary, profile, pp)`;
  - `StackAccumulator { instance, index, digest, tag }`, immutable, with its digest computed once.
    Its instance (`StackAccInstance`, Lean's `StackAccC`) is DR-027's `(cm, r, r'_lo, λ⃗, μ, Ŷ, β,
    e, u)`: the carried point `r`, the generators of the multipliers (`Generators`: `r'_lo ∈
    E^{ℓ₀}`, `λ⃗ ∈ E^{ℓ₂}`, `μ ∈ E^{s+1}`), the one stacked claim `Ŷ` by its two coordinates,
    `β ∈ R_q^t` at `t = 1`, `e` and the slack `u`. That is 1,412 elements of `F_q` at `2^20`, the
    words its digest absorbs (`stackAccBytes`). Every verifier rebuilds the
    multipliers `G` from the generators and never takes them from a prover (DR-027's review,
    risk 1);
  - `Commitment`;
  - `StackBundle { state, fresh, proof }`: the output state `s_out`, the fresh commitment and the
    proof. `verify_stack` takes the input state from its caller, never from the same bundle. In
    the IVC the final proof carries it beside the bundle.
- **The run state.** `StackRunState { acc, w: Box<dyn ResidentWitness>, claims }`: the witness is
  backend-owned between steps, and `claims` are its claims at the accumulator's point, secret,
  which each step carries to the next as `x₀ + c·x₁` (Lean's `accClaimsC_stackHonestStep`).
- **Lean's package for the step circuit (DR-018, Phase 7a; DR-027).** `Package::from_bytes(ccs,
  witness, inputs)` reads `F'`'s CCS (`Ccs::from_bytes`) and its witness program, and checks once
  what running the program relies on, and that every cell reads the circuit's own columns.
  `Package::assignment` runs the program on the input slot's values and checks every row of the
  CCS before it returns. It holds no secret type and builds without `prover`. Rust builds no row
  of `F'`. Its CCS stays in the crate (`Package::ccs` is `pub(crate)`). `F'` alone is a complete
  CCS in which `z_{i+1}` is free, so a setup or a key on it would accept state chains that follow
  no application. `Package::state_width` gives the width every application's state has, and
  `Package::profile` the profile Lean emitted the circuit for, v1's for every package. The stacked
  `F'` is one package, `vectors/stack_package/`: at `2^20` its CCS is 17,881,925 words and its
  witness program 14,953,719, and its input slot 3,181 columns in `stackInSlot`'s order (read,
  `fprime_v1.json`). Copies of a package share its CCS and its program (`Arc`).
- **The assembly (DR-018, Phase 9c; DR-027).** `StackAssembly::new(package, block)` attaches one
  application to Lean's stacked `F'` as Lean's `assemble` does. An `Application` is a
  `StepBuilder<Row>` circuit or a `LeanBlock`, a block Lean emits whole with its program and the
  forms of its next state, such as DR-029's memory block (`vectors/memory_package/`). Each is
  attached at an interface the assembly derives from the package, after checking every invariant
  of `StepBuilder`'s cells, the row kind, the state width and the fit (`AssemblyError`, which names the light circuit, the kind of fold
  `F'` checks). Its input slot's head is two state hashes, one key and `i`, 13 columns at `w = 4`,
  so `z_i` starts at column 26 (`stackZiColumn`). `F'` at v1 takes 88,491 own columns and 88,562
  rows at `2^20` (Lean `StackFPrimeSized`, `StackFPrimeV1`), so a block starts at row 88,570 and
  column 91,681 (`v1StackFirstRow`, `v1StackFirstColumn`), and fits with at most 956,895 own
  columns and 960,006 rows (`v1StackFits_room`). `StackAssembly::to_ccs` builds
  the assembled CCS, an application's only public CCS, which the setup takes. The verifier's key
  takes the assembly itself (`StackIvcKey::new`). It builds without `prover`.
- **The IVC (DR-018, Phases 7b and 9c; DR-027, "Dropping the refresh").** `StackIvc { assembly,
  setup, backend, z0, zi, i, run: StackRunState, last }`, with `start(z0)`, `step(private_inputs)`
  and `finish()`, Lean's `StackIVC`. One slot: the running instance is the accumulator itself,
  in generator form, and its fold index is the step's `i − 1`. `last` holds `w_i`.
  - `start` checks first that the setup's profile is the package's (`StackIvcError::Profile`),
    then that it is the assembled CCS's (`StackIvcError::ForeignSetup`). It compares the setup's
    summary and private cells with `F'`'s cells and the block's placed ones as they come, so the
    run holds no third copy of the CCS. It then checks that the input slot holds its fields
    (`StackIvcError::Slot`), and that `z0` has the application's width
    (`StackIvcError::StateWidth`).
  - `step` refuses step `L + 1` first (`StackIvcError::Full`). It then runs the application's
    `execute` on `z_i` and the private inputs, which gives `z_{i+1}` and the block's own columns
    (`StackIvcError::Execute`). From step 1 on it folds `w_i` into the accumulator with
    `prove_stack` at fold index `i − 1`. Step 0 folds nothing: `U_1 = u_⊥`, and the fresh
    instance and the proof in `F'`'s slot are zeros, since `F'` turns its verifier off at `i = 0`.
    `step` fills the input slot in `stackInputVals`'s order (`h_in`, `x`, the key, `i`, `z0`,
    `z_i`, `z_{i+1}`, `U_i`, `u_i` and the stacked proof), runs the witness program
    (`StackIvcError::Package` on a failing row) and keeps its columns with the block's own,
    secret, for the next fold.
  - `finish` folds the last assignment at index `n − 1` and returns the final proof, or `None`
    after no step.
  - `step` leaves the run as it was on an error other than `StackIvcError::Package`. `finish`
    consumes the run.
- **The IVC key and the final proof (DR-014, decision 7; DR-018; DR-027).**
  - `StackIvcKey { setup, key }` is the IVC verifier's key: the assembly's seeded setup
    (`Setup::seeded`), so `pgl/pp`, the tags, the public cells, the private cells and the key
    are all derived, and the stacked step's key on it. Only `StackIvcKey::new(assembly, seed)`
    builds one, under the package's profile. It takes the `StackAssembly` by value and keeps only
    what `StackAssembly::to_ccs` gives. The prover side borrows its assembly (`StackIvc::start`),
    and a process that proves and verifies builds the key after its run or from a copy of the
    assembly. `verify_stack_ivc` and `StackFinalProof::from_bytes` take a `StackIvcKey` and no
    other key, so a key on a CCS that is not an assembly does not compile there.
  - `StackFinalProof { running, input_state, bundle, witness }`: `U_n`, the last fresh
    instance's input state, the last fold's `StackBundle` and `U_{n+1}`'s witness, which stops at
    the assembly's live columns (`Setup::assignment_len`), which the decoder takes from the key's
    setup. Its bytes are wire kind 9 (`support/wire.rs` has the table): the header, `U_n`'s words without
    the index, the input state, the bundle's body and the witness. `n` is not stored;
    `U_n`'s fold index is `n − 1`. `StackFinalProof::from_bytes(key, n, bytes)`. After 64 steps of
    the reference application at `2^20` it is 47,042,725 bytes, 47,017,472 of them the 91,831
    witness entries (measured, `vectors/ivc/ivc_v1.json`), the same after any number of steps
    (computed, `SPEC.md` section 4.6). At κ = 18 it was 50,035,877 bytes after 3 steps (measured,
    `c061bb5`).
  - `verify_stack_ivc(key, n, z0, zn, proof) -> Result<(), StackIvcReject>`, with
    `StackIvcReject` mirroring Lean's `StackIVC.IVCReject` and the decoding: `StateWidth`, `Steps`,
    `Encoding`, `OutputHash`, `Step(Reject)`, `FinalCheck`, checked in that order. `StateWidth`
    refuses a `z0` and a `zn` of two widths, which Lean's types rule out. Past `L` steps the last
    fold's index is `L` or more, so the cap is `Step(IndexAtCap)`. The final check opens `U_{n+1}`
    at `n · T · (b − 1)` (`StackIVC.finalCheck`, `SPEC.md`, Algorithm 5).
  - `StackIvcKey::state_hash(i, z0, zi, running)` is Lean's `StackIVC.stateHash`, one sponge pass
    under its own tag over `pp`'s 4 words, `i`, `z0`, `zi` and the accumulator's digest, 17
    elements at v1. It lets a caller rehash a changed running instance, as
    `src/tests/stack_ivc.rs` does for its proof of 65 steps.
- **The compressed final proof (DR-028, unit C8; `compress` feature).**
  - `StackFinalProof` holds a `LastFold` (`U_n`, the input state, the bundle) and the witness.
    `LastFold::verify` is `verify_stack_ivc`'s output hash and last fold, so both verifiers run one
    copy of them.
  - `compress_stack_ivc(prover_key, &[(key, final_proof)])` runs each run's last fold for its
    `U_{n+1}`, proves one `compress::Proof` for all the runs, and returns a `CompressedFinalProof`
    of the runs' last folds and the argument. Its bytes are wire kind 10 (`SPEC.md` section 4.7).
  - `CompressedFinalProof::from_bytes(runs, bytes)` takes each run's `RunStatement { key, steps,
    z0, zn }` for its sizes, so the run count, the steps and the matrices are not stored. The round
    counts and Akita's lengths are, since the decoder holds no verification key. Each commitment
    must decode as Akita's canonical encoding, and the opening is Akita's verifier's to read.
  - `verify_stack_ivc_compressed(verification_key, runs, bytes) -> Result<(), CompressedReject>`
    checks each run's widths and steps, decodes, runs each `LastFold::verify`, then
    `compress::verify` on the outputs, Lean's `CompressSetup.game` in its order (`SPEC.md`,
    Algorithm 6). `CompressedReject` is `Run { run, reject }` with `verify_stack_ivc`'s reason,
    `Encoding(FormatError)` or `Argument(CompressError)`.
- **Secrets.** `Secret<T>` is `Copy`, has arithmetic, and has no `PartialEq` or value `Debug`.
  `SecretVec<T>` is wiped on drop. The aliases are `Assignment = SecretVec<Fq>` and
  `Witness = SecretVec<Rq>`.

### Load-bearing decision 1: one schedule, three roles (from A, with runtime sizes)

`stack::schedule` is a phase chain, on `folding/transcript/rounds.rs`'s statement and rounds:

```text
start ─────────► Rounds ─► Values ─► Claims ─► FoldF ─► StackTrace
  α, β_lo, γ        ρ         λ⃗        σ, δ     α_F, c
```

The values come after `ρ` and before `λ⃗`, which weighs them, and the claims before `σ`
(DR-027's review, risk 1), so no walk can change that order.

Each phase consumes the previous one, so skipping or reordering a phase is a type error. Each
operation names its label and its count from the shape:
`r.send::<E>("sum/round", shape.round_degree(i), msg)`.
The same chain is walked three ways:

- **`Record`** reads no data. It records the I/O pattern, which gives the tag, and the tape
  length, which gives `proofLen`.
- **`Hash`** is the prover. Each sent message is appended to the tape, and the tape is the proof.
  `stack::prove::prove_with` is a linear function that calls the kernels between phases.
- **`Check`** is the verifier. It reads each message from the decoded proof.

The accumulator digest (`stack::digest_schedule`) and the pp digest (`support::commitment::pp_schedule`) are
schedules too, so every pattern has a single source. Labels appear once each, in the schedules.

`Hash` and `Check` compare every operation with its named count. A mismatch never desynchronizes
the tape (short messages are padded, long ones cut), and `finish()` reports it.

The fold's `F` comes in as a parameter: `prove_with(key, stmt, acc, lin, kernels, f)`. At `d = 1`
the fold sends no `g`, so C's two-stage hook (`FoldProver`, `FoldG`) went with it.
- `prove_stack` passes `t = 1` zero, the honest `F` (`stackHonestClaimsC`): both stacked rows
  of an honest input vanish at the sum-check's point.
- `tests::stack` passes the `F` each `stack_fs/step.json` case sends, and reproduces its proofs
  byte for byte, but for `Y_coefficient_changed`'s one changed byte, which the honest prover does
  not send. Product code has no test variant.

**Proof:** `tests::stack::stack_tags_json` passes. The schedule, recorded at v1's tag shape, gives
`stack_fs/tags.json`'s `v1_stack_step`: 67 ops, the 1,767 framed bytes, and the tag. It also gives
`v1_stack_acc` and the step and accumulator tags at every step file's sizes, and at v1 a proof of
5,696 bytes and a digest of 1,412 elements.

### Load-bearing decision 2: secrecy typed down into the kernels (A's `Secret`, B's rules)

- **Where `Secret` lives.** It is defined in `protogalattice::backend::secret`, with A's arithmetic
  (secret∘secret, secret∘public, public∘secret) delegating to `pgl-arith`. It also implements
  `Ring`; the orphan rules allow this because `Secret` is local.
- **Who can expose.** `expose` is `pub(in crate::support::backend)`. Its only callers are the two
  device-upload staging points, `StackInputs::stage_assignment` and `Upload::stage`.
- **Declassification.** `declassify(Reason)` is crate-private. `Reason` is B's complete list, as
  DR-015 left it: `Commitment`, `RoundMessage`, `Claims` (DR-027's stacked step sends less of
  the claims at the sum-check's point, at two sites: each instance's `s + 2` readings `v_k`, then
  its stacked claim `Ŷ`, all linear in its claims, which stay secret), `Verdict`, `Export` (also
  the final proof's witness, which v1 reveals, DR-002), and DR-014's `PublicState`: the
  assignment's columns `1..=2w`, public by definition, read in one place,
  `support::prover::public_columns`, for the statement and the bundle. `Satisfied` is the step
  builder's one bit: whether `StepCircuit::execute`'s assignment satisfies every row, revealed to
  the caller who supplied the inputs.
- **The kernels.** All the prover math takes `&[Secret<…>]`, a function of an index returning
  secret entries, or a generic ring: `folding::claims::merged::prover`, `ccs::prover`, `ccs::claims` and
  `ccs::encode_entry`. It lives outside `crate::support::backend`, so it cannot read a raw word. The
  commitment, `support::backend::cpu::commit_blinded`, reads each column as a `Secret<Rq>`, which has no
  comparison, so the ternary-commit shortcut cannot be written without an `expose` that
  `ct_boundary` would flag. `support::commitment::commit` is the IVC verifier's opening, on a public witness.
- **The value-shaped operations are branchless, written once.** They are
  `balanced_ternary_digits` (`centre`, `balDigits 3 1 64`, `ofInt`), `inf_norm_le` (each
  coefficient's `|centre|` compared by `subtle`), `ct_eq` (`subtle`), `range_round0`,
  `range_bound`, `mul_challenge` and the ring product (`Rq::pieces`, `Products`). DR-020's split, `Secret<Rq>::binary_digit`, went with Rust's
  refresh (F1).
  `range_round0` (2026-11-19) sums round 0's range term on `w₁`'s digits in integers (Lean's
  `coord_roundZero`).
  A digit is a coefficient's `centre`, a mask and a subtraction. `NC` of a slot pair's line is
  `i64` multiplications, each term one signed product of 64 by 64 bits into an `i128` sum, and
  each sum reduces once through `Fq::reduce` and `Fq::from_i64`, both masked. Its loops run over
  public counts (the points, the 32 pairs, the `2b − 1` roots), and it reads the digits and the
  public lines at public indices, so no time or address depends on a digit. It runs inside
  `Tables::coefficient_round`'s split, under DIT. In the aarch64 release assembly of `full_step`
  it is inlined into the round's work closure: `centre` is NEON compares and masks, each term
  `mul`, `smulh`, `adds` and `adc`, the reduction NEON compares, masks and selects, and each
  branch tests a loop counter (read 2026-11-19). In the x86_64 release assembly it is inlined into
  the same closure: `centre`'s mask goes through the stack, each term is a one-operand `imul` with
  `add` and `adc`, and the reduction's masks come from `sbb` (read 2026-11-20).
  `range_bound` (2026-11-19) sums rounds 1 to 5's range term on the same digits (Lean's
  `coord_entry_int`, `nc_square`, `coord_sum_mul_words` and `lazy_residue`). An entry's coordinate
  is one signed product of a digit by a public centred word a slot, `mul` and `smulh` into an `i128`
  sum. `NC` is field arithmetic in E, and each product with the public line is `mul` and `umulh`
  into a 128-bit sum, with `adds`, `adcs` and a carry into the wrap count. Both kernels reduce
  through one `reduce_i128`. Its loops run over public counts (the pairs, the points, the `2^j`
  slots, the `b − 1` factors), and it reads at public indices. Digits that select the public words
  by masks give the same sums, but LLVM turned those selects into branches on the digit's sign
  (`cmp`, `b.mi` and `tbnz` on the loaded digit), so the entries multiply. In the aarch64 release
  assembly of `full_step` both kernels are inlined into the round's work closure, and each of its 39
  conditional branches tests a loop counter, a bound, `b`, the slot count, the round's kind or DIT's
  saved state (read 2026-11-19). In the x86_64 release assembly the work closure inlines both
  kernels except `range_bound`'s entry, a function of its own, and it calls `encode_entry` and E's
  product. An entry's term is a one-operand `imul`, a product with the line is `mul`, and the sums
  are `add` and `adc`, with an `adc` into the wrap count. The closure's 36 conditional jumps and the
  entry's 3 test the positions', points' and pairs' loop counters, the round's kind, `lo`'s length
  before the division, the pair count against the slot arrays, `b`, or the zeroing and freeing of
  the round's buffer, and its 2 `cmov` take a zip's length (read 2026-11-20).
  `mul_challenge` (2026-11-20) takes the next witness's `c · d` on a digit element in `i16`
  (Lean's `coeff_mul_negaConv`, `negaConv_eq_rows` and `mul_rows_v1`). Each digit is a
  coefficient's `centre`, and coefficient `k` is `Σ_j d_j · r_{k+64−j}` over all 64 digits, with
  `r` the public `ChallengeRows`, the challenge's centred coefficients extended negacyclically and
  built once a call. Every partial sum is at most `64 · 2 = 128` in size, so the sums do not wrap,
  and each reduces once through `Fq::from_i64`. In the aarch64 release assembly of `full_step` it
  is inlined, with `encode_entry`, into `next_witness`'s work closure: `centre` is NEON adds,
  compares and masks, a digit's row is `ld1r` of the digit and eight `mla.8h`, the reduction and
  the addition into `w₀` NEON compares, masks, `uqsub` and `bsl`, and each of its 9 conditional
  branches tests a piece's length, the column against 0 (`encode_entry`'s `w_0 = 0`) or against
  `z`'s length, the digits', rows' or coefficients' loop counter, the piece's end or DIT's saved
  state (read 2026-11-20). In the x86_64 release assembly the closure is inlined twice: into
  `next_witness`, for one thread, which calls `encode_entry`, and into the threads' body, which
  inlines it. A digit's row is eight `pmullw` and eight `paddw`, and the reduction and the addition
  into `w₀` are masks through the stack. In `next_witness` the kernel's 6 conditional jumps test a
  piece's length and end and the rows' or coefficients' loop counter. The threads' body has those 6
  and `encode_entry`'s 3, the column against 0 and against `z`'s length and the digits' loop
  counter. `ChallengeRows::new` adds 4 on the public challenge and `w₀[..fresh]` 1. The other 70
  in `next_witness` and 13 in the threads' body are `support::par::chunks`, the lock of its work queue and
  the standard library's thread start (read 2026-11-20).
  With three Karatsuba levels (2026-11-24), each half has 27 pieces of 4 words. Each piece's
  16 products accumulate into 7 slots. In the AArch64 release build of the isolated
  `Products::add` kernel, the two conditional branches each test a fixed 27-piece loop counter.
  The carry flags enter the slot sums as data. `slot_wraps_lt_v1` bounds the count below `2^51`
  over at most `2^49` columns.
  The ring product (2026-11-20) forms each operand's halves `a_i ± r a_{i+32}` and their
  Karatsuba pieces with field operations (`Rq::pieces`), and adds each piece product's 64 word
  products into its 15 slots in two tiles of 4 by 8 words (2026-11-20). In a tile each product is
  `mul`, `umulh`, `adds` and `adcs` into the slot's sum in registers, its wraps counted by `cset`
  and `adc` or by `cinc` on the carry, and each slot takes the tile's sum by `adds`, `adcs` and
  `adc` (`Products::add`, `add_tiles`). `cset` and `cinc` are conditional selects and `adc` reads
  the carry as data, which DIT keeps constant time. The tile's conditions test indices only and
  unroll away. The reduction,
  Karatsuba's joins, the folds and the CRT join are field operations (`Products::value`). Every
  index is a loop counter or a public half and piece. In the aarch64 release assembly of
  `full_step`, the add is `Secret<Products>::add`, called from the commitment's work closure, its
  tiles unrolled, and its 2 conditional branches test the piece loop's counter and the loop over
  the two halves, where before the tiles it had 4, the word loop's counter among them (read
  2026-11-20). `Rq::mul_acc` has those 2 and the sum's coefficient loop. `Rq::pieces` has 3, its loop
  counters and the loop over the two halves. `Products::value` has 8 in its three functions, loop
  counters and a half's index against its bound. Since the elements and pieces are written in
  place (2026-11-20), the step's work closure has 43 against 37 and the decider's 40 against 31:
  the sums buffer's size, allocation and zeroing, κ's split of it, the piece of columns' count and
  end, whether a column has a partner, each column against 0 and against `z`'s length
  (`encode_entry`) or, for the decider, against the witness's length, the digit and coefficient
  loops, the loop over a pair's columns, κ against 0 and the row loop, the key's source and an
  explicit key's bounds, the sums' loops, the zeroize loops on drop and DIT's saved state. A
  piece's last column, taken alone, has the mask's rejection inlined with the 4 branches
  `key_elements` has for each element: the word loop, the count against 64 twice and a word
  against `q`. None compares a value of the witness, the mask's kept coefficients or the sums; the
  key's and the mask's rejection branches are `key_elements`', as before (read 2026-11-20). The
  x86_64 counts below were read on 023db13's code, before the in-place writes and the tiles, and
  not since. In
  the x86_64 release assembly `Secret<Products>::add` is a function of its own. A word product is
  `mul`, its sum `add` and `adc`, and the wrap count an `adc` of 0 into memory where aarch64 has
  `cinc`. Its 3 conditional jumps test the word and piece loop counters and the loop over the two
  halves. `Rq::pieces` has 6, its loop counters and the loop over the two halves, and
  `Products::value` 7 in its four functions, loop counters and a half's and a piece's index against
  their bounds. The work closure has 22 for the step's commitment and 25 for the decider's opening,
  which also checks each column against the witness's length: κ's split of the sums buffer, the
  piece of columns' count and end, the coefficient loops of `w + r`, κ against 0 and the row loop,
  the sums' loop, and the zeroing and freeing of the buffer. Each closure's 4 `cmov` take the
  piece's step count and a zip's length. None compares a value of the witness, the mask or the sums.
  `key_elements` and `CommitKey::elements` reject a stream word of `q` or more by a jump, as on
  aarch64. The sponge runs keccak's portable code there: the permutation's one jump is its round
  counter, and the absorb's and the squeeze's compare lengths and positions in a block (read
  2026-11-20).
  `balanced_ternary_digits`, `inf_norm_le` and `fq::mask` in the x86_64 release assembly (read
  2026-11-20): `encode_entry` is a function of its own ("The encoding"). `inf_norm_le` is inlined
  into the decider's `norm_within`: `abs_centre` is a `neg` and a `cmovs` on the coefficient's
  sign, `subtle`'s comparison shifts and ORs, and its 3 conditional jumps test the witness's length
  and the coefficient and column loop counters. Every field mask in these kernels is an `sbb` of a
  register from itself or a shift of a sign, stored to the stack and read back (`black_box`), and
  no conditional jump or `cmov` reads one. x86_64 has no DIT, so these kernels depend on `mul` and
  `adc` taking the same time for any operands: the ring product, E's product and with it the
  position rounds, `entry` and the bind, and the range kernels' 128-bit sums. The kernels also
  apply `imul`, `sbb`, `setg`, `cmovs` and SSE2's `pmullw` and `pmuludq` to secret words. Intel's
  data operand independent timing guidance lists instructions whose latency does not depend on
  their data, and on Core cores from Ice Lake and Atom cores from Gracemont it holds only while
  the DOITM control bit is set, which the prover does not set and user code cannot. This reading
  did not check which of the kernels' instructions that list holds, nor AMD's documentation, so
  it says nothing about their timing. The reading took the release `full_step`, built for
  `x86_64-apple-darwin` with the workspace's release profile, and listed every conditional jump
  with the instruction that sets its flags. A build with `debug = "line-tables-only"`, whose kernel
  functions match the release build's instruction for instruction, gave each jump its source line.
- **The encoding (DR-010).** A value `z_b`, `b ≥ 1`, is one ring element `w_b`, the balanced
  ternary digits of `centre(z_b)`, so `θ(w_b) = Σ_t (w_b)_t 3^t = z_b`; `w_0 = 0`, and the witness
  has `m = M` ring elements. `|centre| ≤ (q − 1)/2 ≤ (3^41 − 1)/2`, so coefficients 41 to 63
  are 0. Balanced ternary is unique there, so any correct algorithm gives Lean's digits. Each of
  the 64 rounds tests which of `c`, `c − 1`, `c + 1` is a multiple of 3 by multiplying with 3's
  inverse modulo 2^64, takes that offset as the digit, and divides the rest exactly by the same
  multiplication. In the release assembly of `ccs::encode_c` the round is multiplies, compares
  and conditional sets (`cset`/`csel` on aarch64, `setg`/`sbb`/`cmov` on x86_64), and the one
  branch is the loop counter (read 2026-10-27). Since 2026-10-29 the prover calls
  `ccs::encode_entry`, one entry at a time, which adds a branch on its public index `b = 0`. In
  `next_witness`'s closure, read 2026-11-20, the rounds are `mul`, `add`, `cmp`, `cset` and
  `sub`, with the branch on `b = 0` and the loop counter. In the x86_64 release `full_step`, read
  the same day, `encode_entry` is a function of its own: a round is `imul`, `cmp`, `setg`, `sbb` and
  `add`, the digit's mask goes through the stack, and its 3 conditional jumps test `b = 0`, `b`
  against `z`'s length and the loop counter. `src/tests/encoding.rs` checks the digits
  at 0, ±1, ±(q − 1)/2 and every carry `(3^k ± 1)/2`.
- **Secret on entry.** `Assignment::new(Vec<Fq>)` takes the caller's buffer by value and classifies
  it in place. Rust reuses the buffer without promising to, and `tests/secret.rs` fails if it
  stops. `Witness::from_bytes` decodes a word at a time straight into a `SecretVec` of its final
  size (`codec::decode_rq_vec_into`), so a malformed input's partial witness is wiped on drop
  too. `StepCircuit::execute` takes the private inputs already secret, classifies the
  public input state, and computes every other column with `Secret<Fq>` arithmetic.
- **Zeroization.** `SecretVec` is wiped on drop by `zeroize`, spare capacity included. Secret
  buffers are allocated at their final size, by `zeros` or by an exact-size `collect`.
- **Machine-checked.** `crates/protogalattice/tests/ct_boundary.rs` (A's allowlist, keyed to
  `Reason`) reads the sources. It fails on any `declassify(Reason::…)` site, `.expose()` site or
  `bool::from(` site that is not in its (reason, file, function) list. It also fails when a
  `Reason` variant has no reviewed site.

### Load-bearing decision 3: a coarse dynamic SPI with a resident witness (B's seam, A's residency)

- **Sessions.** `prove_stack(setup, &dyn Backend, &mut StackRunState, Assignment)` opens a step
  session, `Box<dyn StepKernels>`, on a `StackJob` (`Backend::open_stack_step`), which reads the
  input accumulator through its linear equation, its carried point, slack and weights, and its
  claims at that point, which the run carries. Its methods
  are `commit`, `sumcheck` (a `Box<dyn RoundOracle>` with `evals(degree)` and `bind`, the degree
  named by the schedule, which may borrow the session and is dropped before `claims`), `claims`
  and `next_witness`. `claims` gives the claims at `ρ_hi` once, both instances' in one pass over
  the columns, secret, and the step computes the values and the stacked claims from them with
  secret arithmetic (`stack::prove`).
- **A refresh's session (DR-020)** went with Rust's refresh (F1), with `Backend::open_refresh`,
  `RefreshKernels` and the children's blinded commitment.
- **Residency.** The run's witness is `Box<dyn ResidentWitness>`, held by `StackRunState`. The
  backend downcasts it to its own type through `Any`, and refuses a foreign one.
  - `next_witness(c)` updates it in place, to `w₀ + c·w₁`.
  - `download`, a whole copy, is for the conformance tests.
  - `StackIvc::finish` ends the run and takes it with `ResidentWitness::into_host`. The CPU hands
    over its buffer, which becomes the final proof's witness, so the run never holds the witness
    twice.
  - The assignment, 64 times smaller than `w₁`, is the one per-step upload. The CPU never stores
    `w₁`: each kernel computes the entries it reads from the assignment.
- **The host checks everything:**
  - every round's sum (`support::sumcheck::ProverRounds`);
  - every part's length (`Hash::finish`, and the length checks on kernel outputs);
  - the whole finished proof, which goes through `verify_stack` like any received proof. The
    verifier's output *is* the next accumulator.
- **The fold algebra stays in the protocol.** The honest `F` is zero, so no kernel computes it, and
  the verifier's fold is public ring arithmetic (`stack::step`, Lean's `stackOut`).
- **The matrices, split by DR-014's public columns.** `StackInputs::private_matrices` is `M^priv`,
  which `claims` and the sum-check's `L_l(u₀, w₀)` read; `StackInputs::public_cells` are the rest,
  and the sum-check's `M_l z` reads both. The accumulator term reads the job's `weights`, `point`
  and `slack`, the input accumulator's linear equation (Lean's `toLinC`, `AccLin`), and in the
  coefficient rounds the job's `claims`, the equation's `X_i` themselves. `DecideInputs::private_matrices` feeds the final check's
  claims. This replaced `matrices()` in both inputs, a breaking change to the SPI. DR-015 made
  another: `sumcheck` and `claims` replaced `ccs_sumcheck`, `ccs_claims`, `nc_sumcheck`,
  `eval_fresh` and `row_lines`, and `evals(degree)` replaced `RoundOracle::degree`. On 2026-10-29
  `sumcheck`'s oracle came to borrow the session (`+ '_`, so it reads the witnesses in place and is
  dropped before `claims`), and `ResidentWitness` gained `read`, a provided method. On 2026-11-18
  (DR-027's switchover, unit A6) `DecideInputs` came to carry the accumulator's carried point and
  slack in place of the accumulator, and `DecideKernels::claims`, the claims there, replaced
  `row_values`, the claim rows, so one final-check job serves today's accumulator and the stacked
  one; and `Backend::open_stack_step` lost its refusing default and became required. F1 and F2
  removed the refresh's and today's light step's sessions with their steps. On 2026-11-19
  `StackInputs` gained `claims`, the accumulator's claims at its point, an additive accessor, and
  both inputs a crate-private `columns`, the private cells by column, for the CPU's claims.
  Later that day `StackInputs` gained a crate-private `rows`, the private cells by row, which
  `StackSetup` builds once, for the CPU's sum-check tables, and `open_stack_step` came to take the
  `StackSetup`. `SPI_VERSION` stays 1 for all of them, since no backend outside this crate exists
  yet.
- **The merged sum-check's tables** (`lin::prover::Tables`, on any linear accumulator equation) each live over the part of the cube
  they read: `cf(w₁)` and the `s + 1` coefficient tables of `L_l(u₀, w₀)` over all `ℓ₀ + ℓ₁`
  variables; `eq(·, α_lo)` and the `n` vectors `K_i` over the 6 coefficient bits; `eq(·, α_hi)`,
  the `s` rows `M_l z` and `e_0`, `e_1` over the positions. A coefficient-bit table binds in the
  first ℓ₀ rounds and a position table after them. The whole-cube tables are not stored while
  coefficient bits remain: each is one ring element per position, `w₁` computed from `z`, `w₀`
  read in place, or a row of `L_l(u₀, w₀)` computed from the private cells, which the prover's setup
  holds by row (`circuit::ccs::Rows`), read through the bound bits' `eq` weights (`Cubes`). At the sixth bind
  each becomes one E entry per position: `w₁` and `w₀` from their ring elements in one pass over
  the positions, and each `L_{l+1}` in a second as matrix `l` applied in E to `w₀`'s entries, column
  0 read as the entry of `u₀`, since the entry is linear (`Ring::bind`, Lean's
  `entryC_claimLC_succ`). The coefficient rounds read only `w₁` of them: every
  position is summed there, so the accumulator's term comes from its claims at its point
  (`Tables::claims`, Lean's `msgs_mergedHonestLC_coeff`). The run carries those claims, so no step
  reads `w₀` for them (`StackInputs::claims`). Round 0 binds no coefficient bit, so `w₁`'s slot
  entries are its digits, and each slot pair's line and its `NC` are small integers, summed against
  `eq(·, α_lo)`'s lines in `i128` and reduced once a point and coordinate (`Secret::range_round0`).
  After it the entries are integer sums of the digits times `eq(ρ, ·)`'s centred coordinates, and
  the products of `NC` with the lines sum lazily (`Secret::range_bound`). `F` and `eq(·, α_hi)` are
  constant along the coefficient bits, so `Σ_p F_p · eq(p, α_hi)` is summed once when the tables are
  made (`Tables::f_hi`) and read by all six rounds. In the position rounds each line steps from
  point to point by its slope, `F` reads each matrix's line once a point and takes a term's
  repeated matrix by squaring (`Power`), and each claim's term is three sums a pair, combined with
  `eq_lo`, `K_i` and `γ²` once a round (`Tables::position_round`). Lean spreads the part tables
  over the whole cube (`liftLo`, `liftHi`); the values are the same and the memory is not.

### One generic ring for secrets, public data and the permutation (from C)

`Ring` (in `pgl-arith`) is `Clone` plus by-value operators, plus `zero`, `one`, `from_fq` and
`times`. With it:

- **One claims function.** `ccs::claims<T: Ring, K>` gives `Σ_j coord_a(eq(x, j)) · L_l(u, w)_j` for
  every claim of `K` instances at once, with no `L_l` stored. It sums by column (Lean's
  `claimsOfVec_claimLC_succ`): a column's values are read once, and each is scaled once per
  coordinate and matrix with a cell in the column, by the public weight of the column's cells,
  through `circuit::ccs::Columns`, the private cells grouped by column with the setup. With
  `T = Secret<Rq>` and `K = 2` it is the fresh input's and the accumulator's claims at `ρ_hi`, in
  one pass, which the stacked step reads and stacks; at the
  carried point `r` it gives the final check's claims, on `Secret<Rq>` for the prover
  (`DecideKernels::claims`, which also gives a resumed run its carried claims) and, through
  `stack_decide`, on `Rq` for the IVC verifier. It splits each
  claim's sum over the threads by the ring's `par::Split`, which sets DIT on each thread for
  `Secret<Rq>` and not for `Rq`.
- **One table fold.** `support::sumcheck::fold_table<T: Ring>` binds both the public eq tables and the
  secret tables.
- **One permutation.** `pgl_hash::poseidon2::permute_with` takes its S-box as a parameter and
  runs on any `Lane` (addition, a public multiple, public constants: Lean's `externalG` over a
  scalar action). On `Fq` with `x^7` it is the transcript's permutation; on the builder's `Affine`
  with the `pow7` gate it is DR-009's circuit.

- **One final check, two witnesses.** The prover's `decide_stack` (`Secret<Rq>`, through a
  backend, constant time) and the IVC verifier's `stack_decide` (plain `Rq`, on the final proof's
  public witness, no backend, no `prover`) share the opening `support::commitment::commit`, the claims
  `ccs::claims`, and the equation `stack::decide::equation`: the two stacked rows under the
  multipliers rebuilt from the generators, less `Ŷ`, weighted by `folding::claims::merged::row_powers` and summed by
  `folding::claims::merged::weighted_sum` (Lean's `stackRowsC`, `stackDecide`). The norm has two forms: `Rq::inf_norm` on the public witness, and
  `Secret<Rq>::inf_norm_le`, which compares each coefficient by `subtle` and never produces the
  norm. The comparisons differ, `==` against `ct_eq`.

### The step builder (DR-014, decision 10)

A caller describes one step of its application once, as SuperNeo's `ApplicationBuilder` lets
it, and gets the `Ccs` and an `execute` that fills the assignment. It lives in
`protogalattice/src/circuit/ccs/builder.rs`; the golden circuit (`circuit/apps/poseidon2.rs`) is built through it.

```rust
let mut b = StepBuilder::new(Row, 1, 0);                // w = 1, no private input
let x = b.input_state()[0];                                // column 1
let t = b.square(x);                                       // row 0, column 3: t = x²
let u = b.mul(t, x + t);                                   // rows 1 and 2, columns 4 and 5: u = x³ + x⁴
let step = b.finish(&[u + x])?;                            // row 3 defines column 2, the output
let z: Assignment = step.execute(&s_in, &[])?;             // private inputs: &[Secret<Fq>]
```

- **The data.** `Var` is a column the builder handed out (input state, private input, gate
  output); output state columns are never handed out, so no form reads one. `Affine` is a sparse
  form `Σ v·z_col`, the constant on column 0, sorted by column with no zero coefficient (Lean's
  `Form`), so a row's cells come out in `formCells`' order without a sort. Rows are appended as
  the caller calls, so each matrix is sorted by row: Lean's `formRows` order, which the pp digest
  hashes.
- **Columns and rows (DR-014).** Column 0 is the constant, `1..=w` the input state, `w+1..=2w` the
  output state, then the private inputs, then one column per gate. One row per gate or
  assertion, then one per output coordinate. `mul` is one gate, so 1 row and 1 column. `finish` pads both to one power of two (at least 2),
  the larger, as `Ccs::from_r1cs` does: golden's 166 rows and 183 columns become 256 and 256.
- **One builder, two CCS shapes.** `StepBuilder<K: RowKind>` is generic over a sealed row kind
  that fixes the terms and the matrix of its degree-1 term. `Row` is Lean's `Row`, the row `a·b + s^7 = c` (DR-032),
  SuperNeo's gate, `[A, B, C, S]`, `(1, [0, 1])`, `(−1, [2])`, `(1, [3; 7])`, the row of `F'`
  and of every IVC application. `ccs::row` states its matrices and terms once. Its
  gates are `mul(a, b)`, one row with `a` in `A` and `b` in `B`, `square(a)`, `mul(a, a)`, and
  `pow7(a)`, one row with `a` in `S` and nothing in `A` and `B`, Poseidon2's S-box, with the
  assertions `assert_mul(a, b, c)` and `assert_pow7(a, c)`. `Pow7` is `[M₀, M₁]`, `(1, [1])`,
  `(−1, [0; 7])`, with the gate `pow7(a)`. A gate puts its inputs in the nonlinear matrices and its
  new column in the degree-1 term's matrix; `assert_eq` and the output rows put one form there and
  nothing elsewhere. So golden's output row `z_{17+i} − O_i` in `M₁` and `Row`'s
  `0·0 − (y − O)` in `C` are the same code. A gate the kind cannot express is not a method of its
  builder. Until DR-019's unit 4, 2026-11-10, the first kind was `R1cs`, with one row a product. From then until 2026-11-15 it was named `Cubic`, for the row `a·b·b = c` that DR-026 gave its seventh power. DR-032, 2026-11-23, made its row SuperNeo's `a·b − c + s^7 = 0`, so a product is one row again.
- **`execute` reads the cells.** Every row defines at most one column, linearly with coefficient 1
  in the degree-1 term's matrix, and reads no later column. `StepCircuit` keeps the `Ccs`, the
  column each row defines and `−1/c` for that term's coefficient `c`; `execute` computes each
  column from its row's own cells (`circuit::ccs::combine` on `Secret<Fq>`), then checks every row on the
  finished assignment and reveals one bit, `Reason::Satisfied`. So it computes and checks the
  matrices `prove_stack` proves, with no second copy of the forms.
- **Refusals.** `finish` refuses a wrong number of outputs and a form that read a column outside
  the ones handed out so far (a later column, or an output column). It accepts a state column
  that no cell reads, as SuperNeo's `ApplicationBuilder::finish` does, since in an IVC run
  `F'`'s state hash binds `z_i` whatever the block reads (DR-018, Phase 9, 2026-11-09, amending
  DR-014's decision 2). A read that cancels leaves no cell. A `Var` from another builder that lands
  inside this builder's handed-out range is not caught; it aliases that column, and `execute`
  still computes and checks a consistent assignment. `execute` refuses wrong-length inputs and an
  assignment that misses a row.
- **Verifier-only build.** Everything but `execute` and `ExecuteError` compiles without `prover`,
  so a light client takes `circuits::poseidon2::circuit().ccs().summary()`.
- **Adapted from SuperNeo** (`crates/nightstream/src/application/{mod.rs,builder.rs}`,
  Apache-2.0; `NOTICE`): the shape of the API (handed-out
  variables, sorted affine forms with their merge, gates that each define a column,
  `finish(outputs)`, `execute` then `check`). Not adapted: its fixed state width of 4, its recipe
  expressions, its per-call `Result`s, and its R1CS-only rows.

**Alternatives considered.**
- **The terms as runtime data**, with one generic `define(factors, plus)` derived from them. Its
  `execute` solved each row from the `Ccs`'s cells, which was kept. Its caller surface was not:
  arbitrary terms need their own validation errors, and a slice of factors can have the wrong
  length, where a named gate on a typed builder cannot.
- **Replaying recorded gates in `execute`.** Each form would exist twice, as cells and as a gate,
  with two owners that can drift.
- **A `Lane` trait with its own `zero`, `from_fq` and `times`**, or splitting `Ring` into a module
  trait and a ring. The first collides with `Ring`'s method names wherever both are in scope; the
  second touches five `Ring` impls. A blanket over std operators needs neither.
- **Reusing `Reason::Verdict`** for `execute`'s bit. It would keep the allowlist unchanged but
  hide a new crossing under the final check's name.
- **A symbolic Poseidon2 in `circuit/apps/`**, as Lean's `symRun` is written. It would be a second
  copy of the round loop.

### Size limits and the key

- **The key.** `KeySource::Seed` is the only derived form. `support::commitment::commit` derives element
  `(i, j)` as it reads it, and `commit_blinded` derives `(i, j)` and `(i, j + 1)` together, so no
  key is ever materialized. Explicit keys exist only for the
  vectors.
- **The CPU's budget.** `Cpu::with_memory_limit` takes a budget (default 8 GiB, capped at the
  address space). `zero_witness` and `open_stack_step` refuse a job above it with
  `BackendError::TooLarge` before allocating.
- **The profile.** `StepShape::new` refuses a κ or b above `Profile::V1`'s, 16 and 2, the largest
  any profile in use has (the vectors use κ = 2 or 16 and b = 2). Until F1 it also refused an
  `L` for which `(K + 1 + L)·T(b − 1) ≥ 2^K`, past which the refresh's 14 children could not
  hold a witness (`L ≤ 112` at b = 2). v1's `L = 64` caps the one accumulator, and a run, at 64
  folds (DR-027). Every key records an
  accumulator of κ ring elements and round messages of 2b elements of `E`, so before this bound
  an 85-byte key with κ = 2^32 − 1 made the key's decoder, `VerifierKey::from_bytes` then and
  `StackKey::from_bytes` on the same bytes since DR-027, request 1,443,109,011,120 bytes and abort
  (measured 2026-10-31). A key with a larger κ is a new profile, and raising the bound
  is part of choosing it.
- **Tested.** `tests/cpu.rs::refuses_sizes_it_cannot_run` checks that v1's `2^20` shape, whose
  witness is 512 MiB, is refused under a 256 MiB budget. `pgl-conformance/tests/wire.rs::a_key_beyond_v1s_kappa_or_b_is_refused`
  checks the profile bound, and `fuzz/regressions/verifier_key/` holds the three keys the fuzzer
  found.

### Shape-free edges

- **Π_NC.** Its pieces (`derived_claim`, `range_poly`, `prover::coefficients`) take their own
  sizes, never a `StepShape`. Π_NC runs only inside DR-015's merged sum-check, so no vector runs
  it alone.
- **Ajtai.** `CommitKey::new(κ, m, …)` takes any κ and m; `rq/ajtai.json` passes at m = 3.
- **A non-square CCS.** `Ccs::new` pads `n ≠ m` to a square, as the port decided
  (`tests::state::a_non_square_ccs_is_padded_to_a_square`), and the builder's quartic step, 3 rows
  and 5 columns, proves and verifies at 8 (`tests/builder.rs`). No vector has one: Lean's merged
  executable takes a square CCS only.

### Interface depth

**The verifier surface.** Callers see:
- five verbs: `prove_stack`, `verify_stack`, `decide_stack`, `verify_stack_ivc` and the IVC
  key's `state_hash`;
- six setup values: `Setup`, the stacked step's `StackSetup` and `StackKey`, Lean's `Package`,
  the `StackAssembly` and the IVC verifier's `StackIvcKey`;
- three states: `StackIvc`, `StackRunState` and `StackAccumulator`, which is also the IVC's
  running instance;
- one bundle, `StackBundle`, and one final proof, `StackFinalProof`, each with canonical bytes;
- one step builder: `StepBuilder` with its kinds `Row` and `Pow7`, giving a `StepCircuit`.

With the data types, errors and secret aliases, the crate root exports them through the
`pub use` lines in `src/lib.rs`, besides the modules `backend` and `circuits`. A verifier-only
build has `Setup`, `KeySpec` and `SetupError` too, since the IVC key holds a seeded setup, and
`Package` and `StackAssembly`, since the loader and the assembler hold no secret. Hidden behind
them:
- the shape algebra, the tags and the schedules;
- the codec and the transcript;
- the merged sum-check, the readings, the ring twist and the interpolation;
- the fold and the stacked claim rows;
- DR-011's key and pp digest;
- the constant-time final check, and the IVC verifier's public one;
- `F'`'s input slot, which `StackIvc::step` fills in Lean's `stackInputVals` order, the
  witness program's interpreter and where the assembly puts a block;
- the final proof's codec;
- a step's column layout, cell order, padding and witness computation.

Callers never see a transcript, a label, a challenge, a proof part, a table or a matrix cell they
did not choose to write.

**The backend SPI** is versioned. Its names are:
- the traits `Backend`, `ResidentWitness`, `StepKernels`, `RoundOracle` and `DecideKernels`;
- the job and input types `StackJob`, `StackInputs`, `DecideJob`, `DecideInputs` and `Upload`;
- `BackendError`, `CommitKey`, `KeySource` and `SPI_VERSION` (1).

`RefreshKernels` went with Rust's refresh (F1), and today's light step's `StepJob` and
`StepInputs` with today's step (F2).

**What the design deliberately does not do:**
- no const generics in public types;
- no `Statement` on the public API (the verifier composes the statement from its own pp and
  accumulator);
- no `serde` in product crates;
- no global state;
- no thread pool or dependency for parallelism: `support::par::split` runs a sum over scoped threads when
  the `std` feature is on (`prover` and `compress` turn it on, so the fuzz crate has it), and on
  the calling thread without it, as on `wasm32v1-none`. `Cpu` splits the commitment's columns, the sum-check's
  positions and the claims' cells with it (`support::backend::cpu::split`, which sets DIT around each piece
  of work, since the bit is per thread), and `support::par::chunks` writes tables in pieces on the same
  threads, the `eq` tables, `M_l z`, the sum-check's position tables and the next witness, and
  halves and wipes the position tables one a thread (`support::backend::cpu::chunks`). It uses every core
  by default, and `Cpu::with_threads(1)` runs on the calling thread. The IVC verifier's opening
  (`support::commitment::commit`) and its claims (`ccs::claims`, in `stack_decide`) split over every core;
- no silent backend fallback.

### Stability, dependencies, constant-time verification, WASM

- **Stability.**
  - Every public enum and error is `#[non_exhaustive]`.
  - `Profile` is too, so it is built with `Profile::V1.with_*`.
  - The backend module is a versioned public SPI. A breaking change bumps `SPI_VERSION` and the
    major version.
  - Each decision that can still change lives in one file (open question 9):
    - DR-008's constants: `pgl-hash/src/poseidon2.rs`;
    - DR-009: `circuit/apps/poseidon2.rs`;
    - DR-010's layout and DR-027's transcript: `stack/schedule.rs`;
    - DR-011 and DR-014's seeded setup: `support/commitment.rs`;
    - the final proof's layout, a Rust wire format (`SPEC.md` section 4.6): `stack_ivc/mod.rs`;
    - the canonical bytes, which no DR covers yet: `support/wire.rs`;
    - DR-028's schedules: `compress/akita.rs`, and the key polynomial's layout, the verification
      key's bytes and the seed of its pins: `compress/key.rs`;
    - DR-028's transcript: `compress/transcript.rs`, and the runs' slices of `W` and `V` and the
      120-bit target: `compress/layout.rs`.
- **Dependencies (decided).**
  - `#![forbid(unsafe_code)]` is in every crate and in the workspace lints. It is a local
    guarantee only.
  - The verifier alone (`--no-default-features`) depends on RustCrypto's `keccak` 0.2.2, with
    its `parallel` feature, for Keccak-f[1600]. The `prover` feature adds `subtle`, `zeroize`,
    `getrandom` for the prover's blinding seed and, on aarch64, `aarch64-dit`. Each contains
    reviewed `unsafe`, and Starstream already depends on crates of this kind.
  - One Keccak (2026-11-19). `keccak` 0.2.2 replaced `sha3` 0.10 and its `keccak` 0.1.6, and
    Akita's `sha3` 0.12 builds the same `keccak`. It runs Keccak-f[1600] on the ARMv8 SHA3
    instructions through `core::arch` intrinsics, after a run-time check through `cpufeatures`
    0.3 (`sysctlbyname` on Apple, `getauxval` on Linux), and in software on every other CPU and
    on wasm32. Its `unsafe` is the intrinsics, the call into the `#[target_feature]` function and
    that check (read, its source). Its `parallel` feature permutes two states in one pass, which
    `sha3` does not offer. Two states at a time need a sponge of ours on that permutation, so
    `pgl-hash` writes the sponge once, Lean's `Keccak.shake` (`shake.rs`), and runs every SHAKE on
    it. Keeping `sha3` for the tags would build two Keccak permutations and two sponges. The ARMv8
    and the software permutations are data-independent, XORs, rotations and bit-clears with no
    branch and no address that depends on the state, and the prover keeps DIT on around them, so
    the blinding mask's secret seed may go through them. The verifier now builds 6 crates outside
    the workspace, against 10 before, and the prover 11, against 15 (measured with `cargo tree`).
  - The `compress` feature uses upstream Akita at `d50f700` for verification and
    `nicarq/akita` at `bee78ecd` for proving. The prover batches the recursive openings and
    uses signed witness digits. Both revisions use Jolt's field at `25d87ba`.
  - On Apple Silicon, the `metal` feature builds `pgl-metal` with wgpu 30.0.2. The live
    M5 Ultra preset enables it for batched commitments. The prover sends each masked operand
    and its mask to the same local device, subtracts the products on the host, and clears
    the device buffers after each batch. Use the CPU preset on hosts without Metal.
  - The first list, the verifier's and the prover's, was not a limit. Claude sessions wrote it as
    a rule during the hardening of 2026-10-31 and 2026-11-01; the handoff's design asked only for
    well-known dependencies. The owner allowed more on 2026-11-18 ("we definitely can do more than
    5 outside lib"), and DR-028's unit C7a added the compression's.
  - The test-only dependencies are `serde_json`, `sha2` and `lzma-rs`, which decompresses the
    package's files (DR-018, Phase 7a).
  - The verifier and the prover build no proc macro. The compression builds four:
    `serde_derive`, `thiserror-impl`, `tracing-attributes` and `zeroize_derive`, with `syn` 2 and
    3, `quote`, `proc-macro2` and `unicode-ident`. Jolt's field also assembles its kernels in a
    build script, through `cc`.
  - `deny.toml` pins every built crate outside the workspace to its locked version. It allows
    crates.io and three pinned git repositories as sources, and Apache-2.0, MIT and BSD-3-Clause as
    licenses, with crate-specific exceptions for `unicode-ident` (Unicode-3.0), `foldhash` (Zlib) and
    `libloading` (ISC). A second version is allowed
    only for `digest`, `block-buffer` and `crypto-common`, since Akita builds RustCrypto's next
    releases beside the tests' `sha2`, for `cpufeatures`, 0.3 under `keccak` and 0.2 under
    `aarch64-dit` and `sha2`, and for `syn`. Both Akita revisions supply some of the same 0.1.0
    crates. Their duplicate-source exceptions are listed in `deny.toml`. It fails on a
    RustSec advisory or a yanked version, and a new crate, a proc macro included, fails it.
    cargo-deny matches a git source by its URL alone, so the workspace's `Cargo.toml` pins the git
    revisions and `Cargo.lock` holds them (`--locked`).
  - CI's `dependencies` job runs `cargo deny check` (cargo-deny 0.20.2) on every push, nightly and
    by manual dispatch, then `cargo geiger` (0.13.0; 0.14 needs rustc 1.97) in
    `crates/protogalattice` as a report, ignoring its status: it exits 1 on a warning that it
    never scanned `zeroize`'s `README.md`, which `zeroize` includes as its docs. On 2026-10-31 it
    counted `unsafe` in `generic-array`, `block-buffer`, `subtle`, `zeroize`, `keccak`,
    `cpufeatures` and `libc`, and none in our crates.
- **Constant-time verification plan.**
  - `src/tests/ct_timing.rs` is an ignored dudect test on `commit_blinded` (κ = 16, m = 256, an
    explicit random key) and `ccs::encode_entry` (256 entries): all-zero against random inputs in
    a random order, cropped Welch t-tests, |t| < 4.5, in release. Per class it takes 2·10^4
    commit calls (5.9 ms each, so dudect's 10^6 would take 3.6 hours) and 10^6 encodes (21 to
    29 µs each), about 5.5 minutes in all (computed from those times). `PGL_CT_ROUNDS` overrides
    both counts. CI's `ct-timing` job runs it nightly and by manual dispatch, not on a push, when
    the self-hosted runner is busiest.
  - On DR-022's ring (measured 2026-11-13, Apple M5 Pro, release, no other job): a commit call
    takes 11.2 ms and an encode 37.4 µs (medians), and the test takes 9 min 39 s. It passes:
    commit's t is +0.22 uncropped and at most 1.00 over the crops, encode's +1.42 and at most
    2.38. `timing/`'s `all 20000` gives max |t| at most 2.02 for every DIT-on line. With DIT off,
    encoding all-zero entries against random ones gives max |t| 27.04 (uncropped −4.29), as open
    question 8 records for Goldilocks, and two commit crops are inconclusive, so the probe exits 1.
  - Alongside it, a `cargo asm` inspection of `Fq::{mul, add}`, `centre`,
    `balanced_ternary_digits` and `Rq::mul_acc` on x86_64 and aarch64, confirming that no jump
    depends on a secret (open question 8). Open PR #8 adds `crates/jumps/jumps.py`, which would turn
    that reading into a CI gate over every conditional jump in the release assembly.
- **WASM threat model.** Only the verifier runs on wasm, and only on public data, so `u128`
  lowering to `__multi3` there is irrelevant to secrecy. The prover does compile for wasm32 too
  (checked), but no consumer needs it today.

## Synthesis decision

**Base: candidate B.** The judge scored the candidates on its six criteria (parity, interface,
secrecy, seam, layering, reader load):

| Candidate | Parity | Interface | Secrecy | Seam | Layering | Reader load | Total |
|---|---|---|---|---|---|---|---|
| A | 5 | 3 | 4 | 4 | 3 | 2 | 21 |
| B | 4 | 4 | 3 | 5 | 4 | 3 | 23 |
| C | 3 | 3 | 3 | 3 | 2 | 4 | 18 |

B had runtime shapes, private protocol modules, a lazy key, a dyn session SPI with host
re-checks, derived parameter words, and the smallest API. Its one weak criterion, secrecy in the
kernels, was a module-local refactor.

**The grafts, with their sources:**

| # | Graft | Source | Where it landed |
|---|---|---|---|
| 1 | One schedule, three roles, re-expressed with runtime sizes. The step prover becomes a linear function. The accumulator and pp digests become schedules. Labels appear once. | A: `pgl-transcript/src/role.rs`, `pgl-protocol/src/step/{schedule,prove}.rs`, `fold.rs::digest_schedule`, `setup.rs::pp_schedule` | `pgl-hash/src/role.rs`, `protogalattice/src/step/{schedule,prove}.rs` and `fold/mod.rs::digest_schedule` until DR-027's cutover, `stack/{schedule,prove}.rs` and `stack/mod.rs::digest_schedule` since, `support/commitment.rs::pp_schedule` |
| 1b | The fold-message hook, `prove_with(…, fold: impl FoldProver)` | C: `pgl-prove/src/step.rs::prove_with` | `stack/prove.rs`; since DR-015 `F` alone, a parameter, which `tests/stack.rs` fixes |
| 2 | `Secret` arithmetic and operations; secret on entry; kernels on `Secret` slices; zeroize on drop | A: `pgl-field/src/secret.rs` | `protogalattice/src/support/backend/secret.rs`, keeping B's `Reason` and `expose` visible only in `crate::support::backend` |
| 2b | The declassify allowlist, keyed to `Reason`, by file and function | A: `pgl-vectors/tests/ct_boundary.rs` (its body was `todo!()`) | `protogalattice/tests/ct_boundary.rs`: implemented, and it passes |
| 3 | A backend-resident witness | A: `RingVec`, `upload`/`download`/`axpy` | `backend::ResidentWitness`, `Upload`, `StepKernels::next_witness` (in place), `StackRunState.w` |
| 4 | One generic `Ring`/`QPair`/`UPoly`/`eq_sum` | C: `pgl-algebra/src/{ring,qpair,upoly}.rs`, `pgl-prove/src/cpu/eqsum.rs` | `pgl-arith/src/ring.rs`; `QPair`, `UPoly` and `eq_sum` went with DR-001's rows at degree `ℓ₁ + 1` (DR-015) |
| 5 | The boot stubs, the Grain regeneration test, `unreachable_pub` | C: `pgl-{prove,verify}/src/boot.rs`, `pgl-hash/src/grain.rs`, `crates/Cargo.toml` | `src/tests/boot.rs`, `pgl-hash/src/grain.rs` (`#[cfg(test)]`), the workspace lints; DR-020's unit 9 deleted the stub `protogalattice/src/boot.rs`, since the refresh superseded DR-004's boot, and DR-004's amendment of 2026-11-10 deleted `src/tests/boot.rs`; DR-022 deleted `grain.rs`, unfinished |
| 6 | The README that compiles | A: `pgl-vectors/tests/usage.rs` | `protogalattice/tests/usage.rs`, the IVC over Lean's package since DR-018's Phase 8 |

**The judge's required fixes, and where each is met:**

| Fix | Where |
|---|---|
| A verifier from public data, and canonical bytes | `StackKey::new(CcsSummary::new(..), &Profile, PpDigest)`. `to_bytes`/`from_bytes` exist for `StackAccumulator`, `Commitment`, `StackBundle`, `StackFinalProof` and `CompressedFinalProof` (`support/wire.rs`, marked as not covered by any DR). `src/tests/stack.rs::stack_bytes_round_trip_and_are_exact` round-trips the accumulator and the bundle, and `src/tests/stack_ivc.rs` the final proof. |
| Size limits and a lazy key | `Cpu` budget, `BackendError::TooLarge`, `KeySource::Seed` derived per element |
| `t` derived | `stack::T`, from the fold's rows (`ROWS`) |
| One parameter-words function | `StepShape::param_words`, tested against every vector's `params` |
| Shape-free edges | the "Shape-free edges" section above, all tested |
| Host re-checks | `ProverRounds::round` checks each round sum; `prove_stack` runs `verify_traced` on its own bundle |
| Vector loading | `pgl_testvec::load` checks `MANIFEST.sha256` and returns raw words |
| Stability | `#[non_exhaustive]` throughout; the SPI documented and versioned |
| A constant-time verification plan and a WASM threat model | `tests/ct_timing.rs` and the asm note; the "WASM threat model" bullet above |
| A dependency policy | the workspace `Cargo.toml` header and the "Dependencies" bullet above |

**What was rejected, and why:**

- **From B:**
  - `STEP`, `walk`, `Parts`, `StepProver` and `ProofView`, with their hand-synced
    `ProofPart::COUNT`. The prover's `Option` fields were "always set in practice", and the
    inversion of control cost reader load.
  - The hand-written `acc_pattern`/`pp_pattern`, and `Profile.t`.
  - `FoldMessages::Fixed`, a `cfg(test)` variant in product code.
  - The host-resident `RunState.w`.
  - Raw-slice kernels.
  - The duplicated pair and line types.
  - The plain-array `Rq = [Fq; D]`. Its zero-copy proof views cannot carry the operators that
    `Ring` and `Secret` arithmetic need.
- **From A:**
  - Compile-time shapes (`shape!`, GATs, registries). Starstream picks its batch size at run time.
  - Static `B: Backend` generics.
  - The `__protocol` re-export and the wide `pub mod` spec layer.
  - The 1 GiB key-materialization threshold.
  - `pub` `declassify`.
- **From C:**
  - The five copies of the transcript order (`StepTranscript` wrappers, `PatternedDuplex`).
  - Public modules and public fields.
  - The materialized `Key`.
  - The static per-call-upload `Engine`.
  - `pub reveal`.
  - The `pgl-verify`/`pgl-prove` crate split. A `prover` feature replaces it, because module-scoped
    `expose` needs `Secret` in the same crate as the backend.

**Where the judge and the orchestrator agreed:**
- B as the base;
- A's `Secret` arithmetic with the allowlist;
- a resident witness;
- schedule-recorded digest patterns;
- C's generic ring containers, boot stubs, Grain test and `unreachable_pub`;
- the compiling usage;
- every fix in the table above.

**Where they differed:**
- **The transcript mechanism.** The judge named B's `STEP` table as B's strongest idea and offered
  A's schedules only for the two digests. The orchestrator took A's phase chain for the step as
  well, to remove `StepProver`'s `Option` state and to make the prover linear.
- **The verify/prove split.** The judge suggested a crate split later. The orchestrator chose a
  feature.
- **Policy the orchestrator decided:** `zeroize`, the dependency list, the parameter words, and
  `t`.

**What the grafted sketch demonstrated.** These passed against the Lean vectors, on the CPU
backend and through the public API, on DR-015's step, until DR-027's unit F2 deleted it. The
stacked step passes the same on `stack_fs/`, `stack_run/` and `stack_golden/poseidon2/` (the
mapping of vector files to Rust tests below):
- the honest runs of `run/run.json` (m2 over three steps, m4 over two steps, and m4 with a
  state over three steps) and the golden Poseidon2 run (κ = 16, m = 256, degree 7, the key
  derived from the seed, three steps). Every fresh commitment, proof, output state, next
  accumulator, next witness and final check matches byte for byte;
- every decide-reject case;
- `fs/step.json`, verified and proved, folded inputs and degree 5 included;
- `fs/step_reject.json`, each case for its stated reason;
- `fs/tags.json`, `rq/`, and `fs/transcript.json`'s permutation, duplex, hash and challenge
  cases;
- the golden setup under the merged parameter words.

## Tradeoffs accepted

- **A newtype `Rq` for a generic ring.** We accept copying ring parts out of the proof (a few KB
  per step). In exchange, `Rq` carries the operators that `Ring` and `Secret` need, and one
  generic implementation serves public values and secrets.
- **Counts checked at run time.** The schedule names its counts from the shape, so the `Hash` and
  `Check` roles check them at run time instead of the compiler. In exchange, there is one binary
  for every application, and the tag, proof length and both sides come from one function.
- **A partly built trace inside the chain.** The phase chain fills a `Default` `Trace` as it goes
  (A's pattern). In exchange, there are no `Option` fields anywhere. Only a complete trace leaves
  the chain.
- **A transactional `&mut StackRunState`.** This replaces B's pure `(state) → next`. We accept it so that
  one resident witness buffer suffices; the alternative needs two, 5.25 GiB at v1. Errors leave the
  state unchanged.
- **The prover re-runs the whole verifier on every step.** That costs the `Check` walk's Poseidon2
  permutations, the decode and the final check; the output's digest is needed anyway. In
  exchange, the prover's next state is the verifier's output by construction.
- **A boundary only a test enforces.** `support/backend/cpu.rs` sits inside `crate::support::backend`, where
  `expose` is visible, so for that one file the boundary is enforced by `ct_boundary.rs`, not by
  the type system. The protocol modules and all the prover math are type-enforced.
- **Zeroization of owned buffers only.** `zeroize` covers every `SecretVec`. It does not cover
  register and stack temporaries.
- **The verifier-only build is a feature, not a crate.** Cargo unifies features across a build
  graph, so a dependency that enables `prover` brings prover code into a browser build.
- **The merged sum-check in forms of its own.** The coefficient rounds and the position rounds no
  longer evaluate `Q` on every table's line at each point. Each kind of round sums it in its own
  form: integer kernels, lines stepped by their slopes, `F` by its distinct matrices and squaring,
  the accumulator's term in three products a pair. In exchange for the E products they save, the
  round is not one loop over `Q`, so each form has a Lean lemma that it equals the lines' values
  (`RoundZero.lean`, `RangeBound.lean`, `PositionRound.lean`), and a test that compares it with the
  sums of `Q`'s lines. The sixth bind likewise takes `L_{l+1}`'s table from `w₀`'s bound entries,
  not from the entries of ring sums, with its lemma (`BindLinear.lean`) and a test that compares it
  with those entries.
- **Stricter than Lean.** We require ℓ₁ ≥ 1 and `L ≤ 2^16`. No vector uses anything else.
- **The IVC verifier's final check is variable time.** Its witness is the final proof's, which v1
  reveals (DR-002), so `stack_decide` compares with `==`. The prover's `decide_stack` stays
  constant time and declassifies one bit.
- **The key types compile without `prover`.** A decider key opens the witness, so `CommitKey` and
  `KeySource` are in the verifier-only build, exported only with the backend SPI; their lint
  `allow`s in that build say so.

## Alternatives considered

- **B's step table with a shared walk and `Parts` callbacks.** It is a single source too, but the
  prover's state becomes `Option` fields filled out of order, and tracing a step takes four files.
  The phase chain keeps the prover linear and makes skipping a phase a type error.
- **C's pattern as data, with a cursor that checks each op at run time.** The order is still
  written by the prover, the verifier and the codec, so drift is found only when a test runs.
- **Compile-time shapes (A).** They hide nothing more, and they force a compiled shape registry on
  Starstream, whose batch sizes are chosen at run time.
- **A `pgl-verify`/`pgl-prove` crate split (C).** It is a stronger browser boundary, but
  module-scoped `expose` requires `Secret` to be defined next to the backend. A split would push
  `Secret` into a shared lower crate, where cross-crate visibility cannot restrict `expose`.
- **Stateless per-kernel calls (C's `Engine`).** A simpler SPI, but a GPU would re-upload the 2.625 GiB
  witness for every kernel.
- **Plonky3's Goldilocks (`p3-goldilocks` 0.8.0) for `Fq`.** The owner kept our field on
  2026-10-27, after this comparison in a scratch build, with no dependency added. Its values are
  the same: each variant below passed every test on both macOS targets, every vector byte for
  byte. The `verify_run` column timed the run verifier, deleted in DR-018's Phase 8. Timed
  against ours in the same run, release, one core, aarch64 natively and x86_64 under Rosetta 2,
  which is the same chip, not an x86 CPU (measured; ours took 28.6 ms and 156 ms on
  aarch64, 54 ms and 290 ms under Rosetta 2):

  | Variant | `verify_run`, aarch64 / x86_64 | Golden prover, aarch64 / x86_64 | Secret-dependent jumps in `mul_acc` |
  |---|---|---|---|
  | Plonky3's `+`, `−`, `×`, our ring product | 0.94× / 0.86× | 1.00× / 0.91× | 1 on every target |
  | Plonky3's field and a plain ring product | 1.28× / 0.94× | 1.54× / 1.05× | not listed |
  | Plonky3's field and its `dot_product` per slot | 1.04× / 0.99× | 1.19× / 1.12× | 4 on x86_64, 1 on aarch64 |

  Its single operations are faster (0.85× on aarch64, 0.47× under Rosetta 2, where ours pays
  `black_box`'s stack round trip), but our lazy ring product is faster than either of its ring
  products. It branches on values on purpose (`if borrow` and `if over` with `branch_hint`, read),
  so it brings back a secret-dependent jump in `mul_acc` even on aarch64, and on x86_64 the jumps
  fed by register arithmetic go from 24 in 18 functions to 127 in 53 (read). It would also add 11
  crates and its `unsafe` code. Its SIMD packings were not tried: our code is scalar, and using
  them means rewriting the commitment loops over packed vectors.

## Extraction readiness

DR-002 keeps verifying the Rust verifier in Lean as an option (a Rust-to-Lean translator such as
Aeneas). Plonky3-lean (`external/Plonky3-lean`, read 2026-10-23) does this for Plonky3 with hax's
Lean backend, on Lean 4.35, the toolchain `formal/` now uses. Its `docs/extractor-issues.md` lists
what the extractor cannot translate yet; these hit our verifier path:

| Issue (Plonky3-lean numbering) | Where we use it on the verifier path |
|---|---|
| 14: no mutable slice iterator (`iter_mut()`, `for x in &mut s`), no `as_chunks_mut` | `Rq::mul_acc`, `Duplex::squeeze`, `poseidon2::{permute_with, external, internal}`, `codec::to_words` (`chunks_exact_mut`), `codec::decode_rq_vec_into` (`iter_mut`, and `Rq::coeffs_mut` through `flat_map`) |
| 30: iterator adapters (`map`, `fold`, `all`, `sum`, `zip`, …) | throughout `pgl-arith`, `pgl-hash` and `verify_stack` |
| 60: closures that capture mutable state | `poseidon2::permute_with`'s `&mut dyn FnMut` S-box (the verifier passes the plain function `sbox`) |

The prover side is out of scope: trait objects (`dyn StepKernels`, `Box<dyn RoundOracle>`) are
what the extractor handles worst, and only the verifier needs a model.

If extraction starts, scope it as Plonky3-lean does (`start_from` roots in a `crate.toml`): `Fq`'s
word arithmetic, `Rq::mul_acc`, `poseidon2::permute`, `Duplex`, and `verify_stack`. Each listed body then
gets indexed loops, in a reviewed change that the vectors check, and the claims compare the
extracted functions with the executable reference in `formal/ProtogaLattice/`.

## Open questions and risks

1. **Parameter words `n` and `d`.** Settled by DR-015 (section 4, accepted 2026-10-28 with "tag
   words n = 6 and d = 1"): `n = sν = 2s` counts the matrices' claim rows, 8 at v1's four matrices since DR-026, and `d = 1` is their
   degree, `Params.words`, as `StepShape::param_words` computes them. The CCS is square, so
   rows ≠ columns no longer splits the words: a non-square application is padded to a square
   first (the port's decision 8), and its words and `ccsWords` are the square's.
2. **A new DR for the canonical bytes.** Should one pin `support/wire.rs`'s formats (header, field order,
   versioning), the final proof's layout (kind 9, `SPEC.md` section 4.6) and the framing around
   the IVC key, before Starstream persists any of them? DR-017, proposed, sets out each format
   and the choices the owner has to make. It was written for the run package, which DR-018's
   Phase 8 deleted, and it gives kind 5 to that package, the kind today's two-slot final proof
   then took. DR-020 and DR-027 amend it. v1's bytes are DR-027's: the stacked accumulator is
   kind 7, the stacked bundle kind 8 and the one-slot final proof kind 9, each at version 1.
   Kinds 5 and 6, the two-slot final proof and the refresh bundle, went with F1 and F2.
3. **The field.** DR-022 moved v1 from Goldilocks to `2^64 − 59`, so Akita can replace WHIR.
   Starstream's circuits are over Goldilocks: its constraints, `commitment.rs`'s "hi maximal ⇒
   lo zero" check and `POSEIDON2_GOLDILOCKS_BITS` included, have to move to the new field, and
   its Poseidon2 to v1's instance, DR-026's since 2026-11-14 (`x^7`, 8 + 22 rounds, SuperNeo's
   diagonal), which is SuperNeo's own. Before it the target was DR-025's instance, `x^3` with
   8 + 43 rounds, and before that DR-022's, `x^3` with 8 + 42 rounds and the reference's diagonal
   (history).
4. **Column 0.** `Ccs::from_r1cs` requires column 0 to be the constant 1, as Lean does. Does
   Starstream's `SparseR1cs` layout already put it there, or does it need a column permutation?
5. **Privacy.** v1 is not zero-knowledge (DR-002): the values `v_k` and the stacked claims `Ŷ_1`
   and `Ŷ_0` are linear functions of the witnesses, the round messages are functions of them,
   and the final proof reveals `U_{n+1}`'s witness. Constant-time code
   stops side channels, but not this leakage through the proof itself. Is that acceptable for
   Starstream's private-data claims at v1?
6. **Full size.** Each figure in this item names the date or commit it was measured at. The
   present build's figures are the bullet "The stacked IVC on one slot at `2^20`",
   measured at `c061bb5` and after the flip. The bullets before it measured today's step, its
   refresh and the two slots, which F1 and F2 deleted; "The IVC at `2^20` with DR-026's Poseidon2 and row", at
   `fe93152`, is the last of them. Every other figure was measured before DR-026, when v1's
   largest size was `2^23` and its Poseidon2 was another instance. Since DR-028 only `2^20` is
   v1's. Measured on 2026-10-29 with `crates/protogalattice/examples/memory/`, an R1CS
   chain at `s = 3` run for two linked steps, the final check and the run package, which
   `measure.py` samples, on an Apple M5 Pro.
   `profile.py` records the same run with samply, in the `profiling` build profile (the release
   build with symbols), and prints where the time goes. DR-018's Phase 8 deleted that run, its run
   package and `verify_run`. The example now proves the IVC over `F'`, v1's package or one Lean
   emits at another size, with an application built in Rust attached
   (`memory <steps> [--package <dir>] [--chain <links>] [--write|--verify <proof>]`), so the
   figures below are the R1CS chain's, except the bullet on `F'`.
   - At v1's `m = 2^23` the run's peak RSS is 7.0 GiB, 897 bytes per witness element. At `2^16`
     and `2^20` it is 1,139 and 1,016 bytes. Before, it was 7,351 and 7,312 bytes, about 57 GiB at
     full size (inferred, linear in `m`).
   - The peak comes once `finish` has written the package: `w₀` and the package, 2.625 GiB each,
     setup's data, about 1.3 GiB, and about 0.45 GiB of blocks the steps freed and the allocator
     kept (inferred from the phase footprints). The allocator keeps less, per element, at full
     size than at `2^20`, so full size is below the 7.9 GiB that a linear fit of the smaller runs
     gives.
   - The verifier: `verify_run` on a full-size one-step package (2,818,590,288 bytes) peaks at
     6.76 GiB of RSS, 9.14 GiB before `codec::decode_rq_vec` stopped building a vector of words
     (measured 2026-10-31 with the example's `--verify` mode, 6 runs per side, spread under
     0.1 MiB). The peak holds the package, its decoded ring elements, 2.625 GiB each, and about
     1.3 GiB of decider key data (inferred). It took 650 to 677 seconds, three at a time.
   - A step is `step_bytes`, 600 bytes per element for an R1CS (inferred). It reads the
     whole-cube tables from ring elements through the coefficient rounds, never stores `w₁`
     (each kernel computes it from `z`), and computes `L_l(u₀, w₀)` a position at a time.
   - At full size a step takes 24.2 and 24.6 minutes and the final check 8.9 minutes, on one
     core, so a run of 64 steps would take about 26 hours (inferred, linear in the steps). Each
     commitment costs about 1.9·10⁹ Keccak-f to derive the key; since DR-011's amendment of
     2026-11-02, 4.9·10⁸.
   - Since 2026-11-02 the sum-check's coefficient rounds sum each position's slot pairs before
     multiplying, and `Cpu` runs on every core. On this Mac's 18 cores (6 performance, 12
     efficiency) a step takes 7.68 s at `2^19` and 32.15 s at `2^21`, against 104.2 and 420.6 s on
     one core before, and the final check 4.75 and 18.19 s, against 47.2 and 190.6 s, with the
     same package bytes (measured, one run each). The peak grew from 507.7 to 556.6 MiB at `2^19`.
   - The blinded commitment then takes its products through `Spectrum`: each key element and each
     column's two operands transformed once, the sums pointwise. A step takes 6.65 s at `2^19` and
     27.22 s at `2^21`, and the final check 3.54 and 17.1 s, with the same package bytes (measured,
     one run each).
   - DR-011's amendment of 2026-11-02 derives a key element from 2 Keccak-f blocks instead of 8.
     A step takes 5.46 s at `2^19` (median of 3 runs, against 6.51) and 22.01 s at `2^21`, and the
     final check 2.21 and 8.94 s (measured). The key and so the package bytes differ from before.
   - The run verifier's opening then takes its products through `Spectrum` and splits its columns
     over every core: `verify_run` on a one-step package at `2^19` takes 1.69 to 1.79 s, against
     18.66 to 18.80 s on one core with schoolbook products (measured, two runs each, alternating),
     and 8.15 s at `2^21`, against 84.55 s (one run each).
   - The extra proving time grows with the private cells per row, because each coefficient round
     computes the `L_l(u₀, w₀)` rows again from their cells, and the fresh claims encode `z` once
     per cell (a profile puts the extra time in those two places). Against the code before, at
     `m = 2^10` with identical packages, a step takes 4% longer for one cell per row, 27% at 64
     and 71% at 256 cells per row in each of three matrices (measured). For the chain at `2^16`
     it is 4%, 27.1 against 26.1 s.
   - **`F'` from `2^19` to `2^23` with an application built in Rust (DR-018, 9d, measured
     2026-11-08 at commit `04a1b04`).** The compiled `pgl-package <ℓ₁> <dir>` writes the generic
     `F'` at `2^ℓ₁`, and `memory --package <dir> --chain <k>` attaches `k` links of the reference
     chain to it, built with `StepBuilder<R1cs>` as a user builds an application. A link is
     `circuits::chain`'s circuit, 600 rows, 600 columns and 10,749 cells (10,241 for the first),
     and the reference application is one link. At each size `k` is the largest that
     `Assembly::new` accepts. The application's own columns run out before its rows, and `k + 1`
     links fail with `Columns` at every size. The packages keep κ = 29, L = 64 and T = 336, which
     DR-012 sized for key widths up to `2^23`. Each column is three runs of three steps by
     `measure.py` with one proof digest, a `--write` run with the same digest, and three
     `--verify` runs of its proof, all accepted. The cases ran one after another on the Mac mini
     (Apple M5 Pro, 18 cores), with the 1-minute load at 7 to 14 from the runs' own threads. The
     reference's `2^19` column runs on `pgl-package 19`'s package, which is v1's byte for byte.
     Its step times come from the three runs that checked the example's digest against
     `169e9a9`'s before the series, through v1's compressed copy, since its later runs overlapped
     another session's Lean jobs.

     | | `2^19` | `2^20` | `2^21` | `2^22` | `2^23` | Reference, `2^19` | Reference, `2^23` |
     |---|---|---|---|---|---|---|---|
     | Links per step `k` | 308 | 1,181 | 2,928 | 6,422 | 13,411 | 1 | 1 |
     | The application's cells | 3,310,184 | 12,694,061 | 31,472,564 | 69,029,570 | 144,154,331 | 10,241 | 10,241 |
     | `F'`'s own cells | 7,711,941 | 7,724,514 | 7,737,087 | 7,749,660 | 7,762,233 | 7,711,941 | 7,762,233 |
     | Columns used | 99.91% | 99.97% | 100.00% | 100.00% | 100.00% | 64.78% | 4.08% |
     | A step that folds, median (range) | 8.4 s (8.3 to 8.7) | 16.8 s (16.5 to 17.0) | 32.9 s (32.4 to 33.2) | 62.9 s (62.5 to 64.7) | 124.0 s (121.1 to 125.9) | 7.1 s (6.9 to 7.4) | 74.0 s (73.2 to 79.3) |
     | The final fold, median (range) | 8.6 s (8.4 to 8.7) | 16.9 s (16.9 to 17.0) | 33.1 s (32.8 to 33.1) | 63.0 s (62.4 to 63.3) | 122.2 s (120.9 to 125.1) | 7.2 s (6.9 to 7.5) | 73.8 s (73.1 to 75.6) |
     | `Setup::new` | 4.7 s | 8.7 s | 16.8 s | 33.3 s | 62.2 s | 3.3 s | 3.1 s |
     | Peak RSS of the run | 1,214 MiB | 2,197 MiB | 4,148 MiB | 7,343 MiB | 14,640 MiB | 833 MiB | 9,826 MiB |
     | `verify_ivc`, median (range) | 2.73 s (2.71 to 2.73) | 5.35 s (5.31 to 5.35) | 10.3 s (10.2 to 10.3) | 19.7 s (19.4 to 19.8) | 38.2 s (37.7 to 38.5) | 2.43 s (2.32 to 2.46) | 25.5 s (25.3 to 25.8) |
     | `DeciderKey::new` | 4.8 s | 8.7 s | 16.8 s | 32.4 s | 62.4 s | 3.4 s | 3.1 s |
     | Peak RSS of `--verify` | 777 MiB | 1,470 MiB | 2,866 MiB | 5,429 MiB | 10,419 MiB | 689 MiB | 5,996 MiB |
     | Final proof | 176,192,981 B | 352,353,829 B | 704,675,445 B | 1,409,318,597 B | 2,818,604,821 B | 176,192,981 B | 2,818,604,821 B |

     The peaks of one column differ by less than 0.2 MiB, except the reference's at `2^19`, whose
     six runs on the raw package span 832.8 to 836.5 MiB (v1's compressed copy adds 10 MiB).
     - **A step costs about 8.5 µs per element of `m` and 0.35 µs per cell.** At `2^23` the
       reference application's step takes 74.0 s and the filled one's 124.0 s, so the
       application's 144 million cells cost 50.1 s, 40% of the step. The two terms, fitted on
       those two columns, give every other column within 5% (computed). The size's part runs on
       about 12 cores, in the limiters 7e found: multiplication in `E`, the ring's spectral
       transform and Keccak for the key. The cells' part ran mostly on one core. `ccs::claims`
       added every private cell's encoded value into the fresh claims in one loop on the main
       thread, until 2026-11-09 (below). A samply profile of two steps at `2^21` (`profile.py`,
       not timed) puts 23,682 samples in it with 2,928 links and 5,542 with one, all on the main
       thread, about 0.29 µs per added cell and fold. So a filled run kept 7.6 of the 18 cores
       busy and the reference's at `2^23` 12.4 (CPU time over wall time). A filled size has 18 to 21 cells per
       element, so its step costs 14.8 to 16.1 µs per element. A run of 64 steps at `2^23` would
       take about 2.2 hours (inferred, 64 × 124.0 s).
     - **The setup and the decider key cost 0.40 to 0.43 µs per cell.** `Setup::new` and
       `DeciderKey::new` take 3.1 s at `2^23` with the reference application and 62 s with the
       filled one. Both hash `ccsWords`, three words per cell, into the pp digest on the main
       thread (the profile's 16,826 samples of `poseidon2::permute` are all there). `verify_ivc`
       costs about 3.0 µs per element and 0.09 µs per cell, fitted as the step is, within 9% at
       every size.
     - **The peak comes at the end of the run.** At `2^23` the footprint holds 10,763 MiB through
       the steps. The final fold's witness and the final proof's bytes, 2,688 MiB each, then take
       new pages, to 14,640 MiB. Those two do not add up to the peak. The footprint fell to
       9,258 MiB before the export, and since 2026-11-09 the witness is moved, not copied (both
       below). A counting allocator on the same run (two steps) puts the live
       heap's peak at 12,226 MiB, in a step that folds, and 1,768 MiB of it is capacity that
       `StepBuilder`'s cell vectors grew into and never touch. The rest of the RSS is blocks the
       steps freed and macOS's allocator keeps, too small for the end's 2.6 GiB requests
       (inferred). The filled run peaks 4,815 MiB above the reference's, 35 bytes per cell, most
       of it the `StepCircuit`'s cells and the setup's, 16 bytes each (inferred).
     - **Against 7e.** 7e's applications were Poseidon2 inside Lean's `F'`, filling about 90% of
       the rows. The setup costs the same per cell in both, so 7e's setup times put its
       applications at about 18.8, 36.3, 69.1 and 135.4 million cells at `2^20` to `2^23`
       (inferred), and 9d's chains have 8 to 12% more. At 0.35 µs a cell they are 0.55, 1.0, 2.7
       and 5.7 s of the 1.2, 1.8, 2.4 and 7.6 s by which a step is slower than 7e's 15.6, 31.1,
       60.5 and 116.4 s (computed). The rest is at most 4% of a step, near the spread of one
       size's runs. The code did not get slower. Run the same day, alternating, 7e's binary
       (`da10e62`) folds its v1 package in 7.8 s (7.5 to 8.6) and 9d's binary today's v1 package
       in 8.1 s (7.9 to 9.7), and `verify_ivc` takes 2.5 s in both (three runs each, with another
       session's Lean jobs running). The peak at `2^23` rose from 11,825 to 14,640 MiB. The extra
       cells are about 550 MiB of it. The rest is where the allocator puts the run's 2.6 GiB
       vectors. 7e read its 3.1 GB CCS file whole and freed it, and 7e's footprint did not grow
       at `Ivc::start` or at `to_bytes` (7e's records), so its zero accumulator's witness and then
       its final proof's bytes took that block (inferred). 9d's CCS file is `F'` alone, 186 MB,
       and the footprint grows by about 2.5 GiB at each. With a 3.1 GB block touched and freed
       first, the counting allocator's run at `2^23` peaks at 12,179 MiB against 14,600 MiB
       without (measured, one run each). The verify process peaks at 10,419 MiB against
       8,172 MiB. It held the application's cells twice, in the `StepCircuit` and in the decider
       key's assembled CCS, 2.1 and 2.3 GiB at `2^23`, and the witness that `verify_ivc` decodes
       takes new pages, where 7e's took the freed block of its CCS file. Since then `IvcKey::new`
       consumes the assembly, and the example builds its key before it reads the proof. At v1
       with the reference application, on a proof of three steps, its verify path's maximum
       resident set size is 712.0 MiB (712.0 to 714.0) against 727.1 MiB (727.1 to 727.2) at
       `7bd7264`. Its footprint now peaks in `IvcKey::new`, at 711.4 MiB, where the assembly and
       the assembled CCS live together, and in `verify_ivc` at 482.6 MiB against 726.5 MiB
       (measured 2026-11-08 with `measure.py --verify`, three runs of each binary, alternating,
       medians). Those runs read v1's pinned package. On the raw `pgl-package 19` package of the
       table's reference column, the maximum resident set size at `d6e7a7c` is 532.7 MiB against
       688.8 MiB at `7bd7264`, where the table's 689 MiB is `04a1b04`'s (`/usr/bin/time -l`,
       three runs each, on a proof that `d6e7a7c`'s memory example wrote, measured by the review
       of Phase 9). The table's other columns were not measured again.
     - **The memory fix (2026-11-06).** Before it, the run's peak at `2^23` was 16,540 MiB, 2,068
       bytes per element, past 16 GiB. A counting allocator on the proving path at `2^21` showed
       where the bytes went, and macOS's allocator keeps a block it frees and hands it to the next
       request no larger, so the RSS follows the large blocks a run ever holds (measured with a C
       probe). Five changes, none to a proof's bytes or to a public signature:
       - `Ccs::from_bytes` reserves each matrix's stated cell count. A collect through `Result`
         doubled its way there, 53% more at `2^21`.
       - The pp digest absorbs `ccsWords` as they come (`Role::absorb_words`), with no buffer of
         them all, 3.1 GiB for 7e's `2^23`.
       - The row check walks each matrix where it lies when its cells are in row order, as Lean
         writes them, instead of copying every cell, 2.0 GiB for 7e's `2^23`.
       - `Ivc::finish` reads `U_{n+1}`'s witness straight into the final proof. Through
         `export_witness`'s bytes it held the witness three times at once. Since 2026-11-09 it
         moves the witness and holds it once (below).
       - `FinalProof::to_bytes` reserves the witness's bytes, which doubled their way to 2.6 GiB.

       7e's run then peaked at 11,825 MiB at `2^23`, 1,478 bytes per element. Since Phase 9 the
       package holds `F'` alone, 176 MiB live at `2^23` with its witness program. The
       application's cells are held twice instead, by its `StepCircuit`, which `execute` reads,
       and by the setup, which takes `Assembly::to_ccs`'s copy.
     - **The wasm32 verifier at `2^22`.** Counting the heap as a wasm32 build allocates it (no
       default features, each vector's capacity included, 7e's probe adapted to Phase 9's API),
       the example's order at `04a1b04` peaks at 6,147 MiB. It read the proof first and kept the
       assembly, whose cell vectors hold 1,984 MiB of capacity for 1,053 MiB of cells. A verifier
       that builds the assembled CCS, drops the assembly and then reads the proof peaks at
       3,956 MiB, accepted, 140 MiB under 4 GiB before the allocator's own overhead (measured,
       one run each). `IvcKey::new` now takes the assembly by value and drops it, so a verifier
       that builds its key before it reads the proof is in the second order without dropping
       anything itself, as the example is (inferred; the wasm32 count was not run again).
     - Lean's emitter writes each package in 53 to 56 s with a maximum resident set size of 2.4 to
       2.6 GB, at every size (one run each under `/usr/bin/time -l`). 7e's took 128 to 1,022 s and
       4.2 to 35.8 GB, since its `F'` held the application.
   - **Every core in a step, and the witness moved into the final proof (measured 2026-11-09,
     `ca3e60a` against `591293f`).** After a benchmark against SuperNeo the owner said "yes" to
     spreading the serial part of a step over the cores and to link-time optimization. A samply
     profile of `ca3e60a` at v1 put 3.4 s of a 7.0 s folding step on the main thread alone, in
     `ccs::claims`, the sum-check's `bind` and `next_witness`. Five commits change that, and none
     changes a proof's bytes:
     - `ccs::claims` splits each claim's sum over the threads (`par::Split`).
     - The sum-check fills its position tables on every core when its coefficient rounds end
       (`support::par::chunks`).
     - `next_witness` updates `w₀` on every core.
     - The release profile turns on fat LTO.
     - `Ivc::finish` moves the run's witness into the final proof (`ResidentWitness::into_host`).

     The two binaries ran one after the other, in turns, on the Mac mini, with 9d's arguments at
     the filled sizes. At each size every run of both gave one proof digest. Two system
     processes, `audiomxd` and `configd`, were using about 1.1 cores at the start of every run.

     | | `ca3e60a` | `591293f` |
     |---|---|---|
     | A step that folds at `2^19`, 5 links, 3 runs of 64 steps | 7.74 s (7.65 to 7.87) | 3.77 s (3.77 to 3.85) |
     | A step that folds at `2^21`, filled, 3 runs of 3 steps | 30.4 s (29.7 to 30.8) | 15.4 s (14.3 to 15.5) |
     | A step that folds at `2^23`, filled | 120.5 s (one run) | 57.7 s (57.6 and 57.7, two runs) |
     | The final fold at `2^23`, filled | 122.1 s | 57.3 s (57.2 and 57.3) |
     | Cores busy in a folding step | 8.4 to 9.4 | 16.7 to 16.9 |
     | `verify_ivc` at `2^19`, a proof of 64 steps, 5 runs | 2.22 s (2.21 to 2.32) | 1.57 s (1.56 to 1.59) |
     | `verify_ivc` at `2^21`, filled, 3 runs | 9.54 s (9.50 to 9.58) | 6.45 s (6.39 to 6.53) |
     | Peak RSS of the run at `2^19`, `2^21` and `2^23` | 844, 4,199 and 14,640 MiB | 844, 3,527 and 13,409 MiB |

     The table of 9d above is `04a1b04`'s. Its other sizes and its `--verify` peaks were not
     measured again.
     - **Each change.** On `memory 4 --chain 5` at v1, six runs each in turns, a folding step
       takes 7.35 s (6.79 to 7.56) at `ca3e60a`, 4.34 s (3.97 to 4.44) with the three regions on
       every core (`9456c79`) and 3.71 s (3.47 to 3.76) with fat LTO as well (`631fc36`). Samply
       profiles of the first two put `ccs::claims` at 2.07 and 0.16 s of a step, `bind` at 0.90
       and 0.12 s, and `next_witness` at 0.47 and 0.04 s. `verify_ivc` is faster because its
       final check takes its claim rows through `ccs::claims` too (`fold::rows`; read in the
       code, not profiled). Fat LTO inlines
       `pgl-arith`'s operations on `E` into the kernels. One codegen unit and `panic = "abort"`
       added nothing to it (3.76 and 3.77 s against 3.75 s, five runs each), and `#[inline]` on
       `E`'s operations without LTO gave fat LTO's time (3.82 against 3.85 s, four runs each). A
       clean build of the memory example takes 5.3 s against 1.9 s.
     - **What limits a step now.** Its two largest kernels, which ran on every core before. A
       samply profile of `591293f`'s release binary at v1 (one run of four steps, not timed)
       puts 51% of a folding step's wall time in the commitment and 39% in the sum-check's round
       evaluations, each with 17 of the 18 cores busy. The claims take 4%, on 14 cores, `bind`
       3%, the sum-check's table setup on the main thread 2% and `next_witness` 1%. 88% of the
       step has 12 cores or more busy, and 2% has fewer than 1.5. By CPU time the step is the
       kernels' own loops with `E`'s and the spectra's arithmetic inlined, 47%, the ring's
       spectral transform, 24%, and Keccak for the key, 14%. So a faster step now needs less
       work in those three, not more threads (inferred from the profile).
     - **A cell now costs about 0.02 µs.** With the reference application a step at `2^23` takes
       55.3 s (one run of three steps, peak 7,662 MiB) and with the filled one 57.7 s. So the
       application's 144 million cells cost about 2.4 s, 4% of the step, against 50.1 s and 40%
       in 9d, and the size's part is 6.6 µs per element (computed from the two). The difference
       is within a step's spread between runs, 55.0 to 57.7 s for the filled application at
       `631fc36`. A run of 64 steps at `2^23` would take about 62 minutes (inferred, 64 × 57.7 s),
       against 2.2 hours.
     - **The peak at `2^23`.** With the first four changes and the witness still copied
       (`631fc36`), the filled run peaked at 16,097 MiB (four runs, 16,097.1 to 16,097.5), 287 MiB
       under 16 GiB, against 14,640 MiB. The parallel code allocates nothing more. `vmmap` of
       both binaries, stopped after the final fold's `next_witness`, shows one live heap, 485,159
       allocations in 9.2 GiB (measured). They differ in the blocks the steps freed and the
       allocator still held, 3.0 GiB against 1.6 GiB. At `ca3e60a` the footprint fell by about
       1.4 GiB four times in three folds, the last time just before the export, which started
       from 9,258 MiB. At `631fc36` it never fell, and the export started from 10,726 MiB. Idle
       time does not explain the falls. A build of `631fc36` that sleeps 40 s after each fold's
       claims saw one fall and peaked at 16,314 MiB (measured, one run). So the old peak depended
       on when the system took freed pages back, which the program does not control (inferred).
       `Ivc::finish` copied the witness while the run still held it. Now the run gives its
       buffer to the final proof, the footprint stays at 10,726 MiB through `finish`, and the
       proof's bytes then take 2,689 MiB of new pages, to 13,409 MiB in both runs. The owner's
       limit holds by 2,975 MiB. About 3.0 GiB of that peak is still blocks the steps freed
       (inferred from the `vmmap` at `631fc36`).
     - **One kernel's time moves with the build (open).** At v1 `591293f`'s binary folds a step
       in 3.97 s (3.80 to 3.99) against `631fc36`'s 3.69 s (3.62 to 3.76), over six and five
       runs of four steps in turns, and in 3.80 s (3.68 to 3.90) against 3.66 s (3.26 to 3.70)
       over four more. Over 64 steps `631fc36`'s took 3.67 s (3.66 to 3.73), in runs taken four
       hours before the table's. So the table's `2^19` row is 3 to 7% slower than that commit's.
       The two commits differ only in `finish`. The hot kernels' machine code is
       the same in both binaries, instruction for instruction, at other addresses (read with
       `llvm-objdump`). A profile of each puts the whole difference in the sum-check's round
       evaluations, 1.50 against 1.31 s of a step. Builds of `591293f` with every loop or every
       function aligned to 64 bytes took 3.80 and 3.78 s, no better. The cause is not found.
       At `2^21` and `2^23` the two binaries' steps differ by less than their spread.
   - **The prover passes over the witness's public padding (measured 2026-11-09, `d334d85`
     against `baf59f8`).** The owner wants a step no slower than SuperNeo's 1.70 s. An
     estimate read in the profile above that the commitment and the sum-check ran over all
     `2^19` positions while about 35% of them were public zeros, and the owner said "lets go
     with your recommendation". No proof's bytes change.
     - **The premise, tested before anything was built.** With 5 links the assembly fills
       342,008 columns and 338,484 rows of 524,288, so 65.2% of the positions (measured on a run
       of five steps with a probe, and `Assembly::columns` in
       `crates/protogalattice/src/circuit/fprime/assembly.rs` gives the columns). The estimate's 342,028 was
       Phase 7's `F'`, which held its own application. In every step the fresh witness `w₁` and
       the run's witness `w₀` were zero from position 342,008 on. So the zeros are a tail.
       Before it, 7,000 to 20,000 values of an assignment are zero as well, and those depend on
       the witness. One part of the premise was false. The step prover could not tell where the
       tail began, since `Assembly::to_ccs` declared an assignment of the square size and the
       IVC wrote the zeros itself.
     - **What changed, in six commits.** An assembly's CCS now declares the columns it fills
       as its assignment's length, and the step prover pads the rest, as it does for
       `Ccs::from_r1cs`. `support::backend::cpu::commit_blinded` and `StepKernels::next_witness` stop at
       that length (`StepInputs::assignment_len`). The CPU's resident witness counts how far it
       can be nonzero. That is 0 for the zero witness, then the longest assignment folded in,
       and its whole length when it was uploaded. `lin::prover::Tables` sums its coefficient
       rounds over the live positions, which end at the larger of the two counts and the last
       row with a cell, and keeps each secret position table that long. A bind halves the live
       part, so the zeros stay a tail in every round. The public tables `eq(·, α_hi)` and `e_a`
       stay whole, since a bound entry of theirs depends on every entry before the bind.
       `support::commitment::commit`, the IVC verifier's opening, passes over the entries that are zero.
       `ccs::claims` is unchanged. Its sums run over the 7.7 million cells, and the positions
       are 524,288 of its terms (computed), and its time did not move (0.15 s in both
       profiles).
     - **Why each skip is right.** Where every secret table is zero, `Q` is zero, because
       `NC(0) = 0` and every term of `F` is a product of at least one row. So the sums are the
       dense ones, term for term. The prover's bounds are lengths. The assignment's length is
       `Setup::assignment_len`, the rows come from the cells, and the witness's count follows
       which witnesses were folded. None reads a value, and inside the live part every column is still
       masked and multiplied, so this is not the skip of zero columns that open question 8
       times apart. `crates/protogalattice/tests/ct_boundary.rs` is unchanged and no
       declassification was added. The verifier does not trust the witness, so it skips by value
       and not by position. Its witness is public, and an entry that is not zero is multiplied
       wherever it is. `crates/protogalattice/src/tests/padding.rs` puts a value in the padding. The prover folds it
       and opens it, and the verifier opens it under the commitment to it and refuses it under
       any other. Six wrong skips each fail a test there (run one at a time, measured).

     The binaries ran in turns on the Mac mini, and every run of both gave one proof digest at
     each size. `audiomxd` and `configd` used about 1.1 cores at the start of every run.

     | | `d334d85` | the branch |
     |---|---|---|
     | A step that folds at `2^19`, 5 links, 3 runs of 64 steps | 3.45 s (3.39 to 3.52) | 2.37 s (2.33 to 2.43) |
     | The final fold there | 3.39 s (3.36 to 3.43) | 2.34 s (2.30 to 2.35) |
     | A step that folds at `2^19`, filled (308 links), 3 runs of 8 steps | 3.71 s (3.68 to 3.94) | 3.73 s (3.61 to 3.73) |
     | A step that folds at `2^20`, the reference application, 3 runs of 4 steps | 7.09 s (6.79 to 7.20) | 2.44 s (2.36 to 2.48) |
     | Cores busy in a folding step at `2^19`, 5 links | 16.8 | 16.6 |
     | `ivc::verify_ivc` at `2^19`, a proof of 64 steps, 5 runs | 1.51 s (1.50 to 1.52) | 1.02 s (1.01 to 1.03) |
     | `ivc::verify_ivc` at `2^20`, the reference application, 3 runs | 3.26 s (3.25 to 3.36) | 1.19 s (1.17 to 1.20) |
     | Peak RSS of the run at `2^19`, 5 links and filled | 844 and 1,057 MiB | 828 and 1,057 MiB |
     | Peak RSS of the run at `2^20`, the reference application, 12 steps | 1,280 MiB (one run) | 1,200 MiB (one run) |

     The 64-step rows and the `2^19` verifier are `ad13b83`'s binary, and the others the tip's.
     The two differ in one copy of the assignment, and fold a step in 2.47 s (2.44 to 2.48) and
     2.43 s (2.42 to 2.46), three runs of 8 steps each in turns.
     - **Each change.** On `memory 8 --chain 5` at v1, three runs each in turns, a folding step
       takes 3.77 s (3.43 to 3.80) at `d334d85`, 3.11 s (3.00 to 3.13) with the commitment and
       the next witness stopping at the live columns (`8e55c00`), and 2.50 s (2.45 to 2.53) with
       the sum-check as well (`db6bd0e`). The verifier's change does not touch a step, 2.55 s
       (2.47 to 2.58). Samply profiles of `d334d85`'s sources and the tip (one run of five steps
       each, not timed) put the commitment at 1.89 and 1.28 s of a step, the round evaluations at
       1.40 and 0.94 s, `Tables::bind` at 0.10 and 0.08 s, `StepKernels::next_witness` at 0.04
       and 0.03 s, the claims at 0.15 s in both and the table setup at 0.07 s in both.
     - **Against the estimate.** It predicted 2.55 s, 67.7% of the 3.77 s measured that day.
       The step is 68.5% of `d334d85`'s in the 64-step runs and 65 to 68% in the 8-step ones, so
       the model holds. The seconds are lower because `d334d85` itself ran faster here. This
       session's build of it folds in 3.45 to 3.77 s from one batch to another, and the earlier
       session's build of the same sources took 3.92 s (3.80 to 3.93) beside it at 3.73 s (3.70
       to 3.77), three runs of 8 steps each in turns. That is the open item above on a kernel
       whose time moves with the build, still not explained.
     - **What limits a step now.** The same two kernels on the live positions. The profile puts
       49% of a folding step's wall time in the commitment and 36% in the round evaluations,
       each on 17 of the 18 cores, 6% in the claims, 3% in `Tables::bind` and 3% in the table
       setup on the main thread. By CPU time it is the kernels' own loops, 43%, the ring's spectral
       transform, 24%, Keccak for the key, 14%, and `Rq::scale` on the cells of the `L_l` rows,
       6%. So a faster step needs fewer live positions or less work in each. A step costs
       about 6.9 µs per live position (computed, 2.37 s over 342,008).
     - **A package's size no longer sets a step's time.** The reference application fills
       339,608 columns. In the package of `2^20` its step takes 2.44 s, and with 5 links at
       `2^19`, 342,008 columns, 2.37 to 2.43 s. Before, it took 7.09 s at `2^20`. A larger
       package still costs the witness's 336 bytes per position, the final proof's size, the
       public tables and the setup.
     - **The peak at `2^20` depends on the run's length.** A run of 4 steps of the reference
       application at `2^20` peaks at 1,377 MiB against `d334d85`'s 1,280 MiB (three runs each).
       Through the steps its footprint is lower, 1,040 against 1,120 MiB. Between 20 and 30 s
       into a run the system takes 180 to 210 MiB of freed pages back from either binary, and
       the faster run ends before that, so its proof's bytes land on top of them. With 12 steps the
       peaks are the table's (measured, one run each). The blocks are the ones each step frees,
       as in the bullet above.
     - **Open.** `Tables::new` builds the row index of the private cells and scans the cells
       for the last row in every step, on the main thread. Both are public and could be built
       once in the setup (not built). Built on 2026-11-19: `StackSetup` holds both
       (`circuit::ccs::Rows`). A device backend gets `StepInputs::assignment_len` and
       nothing else, so it must count its own witness's live part as the CPU does.
   - **`F'` on the row `a·b·b = c`, at `2^18` (DR-019's units 5 and 6, measured 2026-11-10 at
     `1349743`).** The owner wants a step no slower than SuperNeo's 1.70 s. DR-019 moved
     `F'` and every application's block from R1CS rows to the row `a·b·b = c`, and its unit 6
     moved v1's package to `2^18`, the smallest size that holds `F'`. Rust reads the size from
     the package, so unit 6 changed no Rust source outside the tests.

     ```
                         R1CS, 2^19           a·b·b = c, 2^19      a·b·b = c, 2^18
     a block's first     335,480 rows         189,984 rows         188,974 rows       (Lean)
                         339,008 columns      193,512 columns      192,492 columns    (Lean)
     live, 5 links       342,008              195,012              193,992            (computed)
     a step, 5 links     2.37 s               1.455 s              1.435 s            (measured)
     final proof         176,192,981 B        176,192,981 B        88,112,517 B       (measured)
     ```

     The R1CS column's time is the bullet's above, three runs of 64 steps on 2026-11-09. It
     did not run in turns with the others. DR-019's unit P timed the same `F'` at 2.461 s on
     2026-11-10, in three runs of 8 steps. A live position is a column that the assembly
     fills. A link fills 300 on the row `a·b·b = c` and filled 600 on R1CS.

     | | `2^18` | `2^19` |
     |---|---|---|
     | A step that folds, 5 links, 5 runs of 64 steps in turns | 1.435 s (1.423 to 1.566) | 1.455 s (1.448 to 1.465) |
     | Its 5 per-run medians | 1.566, 1.436, 1.423, 1.433, 1.435 s | 1.465, 1.451, 1.464, 1.455, 1.448 s |
     | Every folding step of the 5 runs, 315 steps | 1.375 to 1.616 s | 1.399 to 1.487 s |
     | The final fold | 1.416 s (1.405 to 1.514) | 1.439 s (1.433 to 1.449) |
     | Cores busy in a folding step | 16.3 | 16.2 |
     | Peak RSS of the proving process | 692.0 MiB (692.0 to 692.1) | 804.4 MiB (804.3 to 804.5) |
     | The final proof | 88,112,517 B | 176,192,981 B |

     The next table is `2^18` with more links, in 6 runs of 9 steps each, so 8 folding steps
     a run. The three cases ran in turns, in two batches of three rounds.

     | Links | Live positions (computed) | Cells (computed) | A step that folds | µs per live position |
     |---|---|---|---|---|
     | 5 | 193,992 | 7,454,831 | 1.432 s (1.381 to 1.525) | 7.38 |
     | 100 | 222,492 | 8,390,486 | 1.680 s (1.579 to 1.774) | 7.55 |
     | 232, the most that fit | 262,092 | 9,690,554 | 1.992 s (1.875 to 2.126) | 7.60 |

     Each time is the median of the runs' own medians, with the range of those medians in
     brackets. Every run is `memory <steps> --package <dir> --chain <links>` on the raw
     packages that `lake exe pgl-package 18` and `19` wrote, under the head-to-head's `ab.py`,
     which records as `measure.py` does. Step 1 does not fold and is left out. All runs of one
     case gave one proof digest, and the raw `2^18` package and v1's pinned one give the same
     proof (measured on a run of 3 steps). The peak follows the run's length, as in the bullet
     above. The runs of 9 steps peak at 776 MiB with 5 links, 811 MiB with 100 and 778 MiB with
     232 (measured, 6 runs each).
     - **Against 1.70 s.** With 5 links a step at `2^18` takes 1.435 s, 0.265 s and 16% under
       SuperNeo's 1.70 s. The slowest of the 5 runs, 1.566 s, is under it too. SuperNeo's
       figure is the one measured on this machine on 2026-11-09, and it did not run again
       beside these runs. A link adds 2.5 ms (measured, the median over the 6 rounds of each
       round's difference between 100 links and 5, and the same from 232 links). So a step
       crosses 1.70 s at about 110 links (inferred, 1.435 s and 2.5 ms a link). The 6 runs at
       100 links span 1.579 to 1.774 s. With the machine's state the crossing lies between about
       60 and 130 links (inferred from the slowest and the fastest run at 5 links, 1.566 and
       1.381 s).
     - **`2^18` against `2^19`.** The step is 0.01 to 0.04 s faster at `2^18` in four of the
       five pairs, and 0.10 s slower in the first. The medians differ by 1.4%, less than the
       range of the `2^18` runs. So a package's size still does not set a step's time. `2^18` halves the
       final proof, and the run peaks 112 MiB lower.
     - **The verifier and the one-time costs at `2^18`, 5 links.** `ivc::verify_ivc` on a proof
       of 64 steps takes 0.588 s (0.586 to 0.592, 5 runs, each accepted) on 16.9 cores, and the
       verifying process peaks at 522.7 MiB. It rejects the proof with one byte changed and
       the right proof for 63 steps (one run each). Loading the raw package takes 0.078 s, and
       0.98 s from v1's xz copy (one run). `Assembly::new` takes 0.001 s. `Setup::new` takes
       2.74 s (2.73 to 2.87) on one core, 3.24 s with 100 links and 3.81 s with 232, and
       `IvcKey::new` 2.75 s (2.73 to 2.79). Lean's emitter writes the package in 56 to 62 s
       (four runs).
     - **What limits a step.** The same two kernels on the live positions. A scratch build
       with a timer around each region, three runs of 8 folding steps, puts 45% of a step's
       wall time in the commitment, 35% in the coefficient rounds, 9% in the claims, 4% in the
       table setup, 3% in `Tables::bind`, 1.3% in the position rounds and 1.1% in the next
       witness. With 232 links the shares are the same within 1 point (two runs). The shares are
       of the scratch build's own step, 1.59 s (1.44 to 1.62). A samply profile of
       four folding steps (one run, not timed) has 12 or more cores busy for 81% of the wall
       time and under 1.5 cores for 2%, so no serial part is left to spread. By CPU time it
       is the kernels' own loops, 38%, the ring's spectral transform, 23%, Keccak for the key,
       14%, `Rq::scale` on the claims' cells, 9%, and copies and additions of ring elements,
       9%. A step costs 7.4 µs per live position (computed, 1.435 s over 193,992), against
       6.9 µs on R1CS rows (2.37 s over 342,008), because a cubic row holds about 39 cells where an R1CS row held
       23 (computed, 7,406,094 cells over 188,974 rows against 7,711,941 over 335,480).
     - **A refresh at `2^18` (DR-020's unit 4, measured 2026-11-10).** One `prove_refresh` of
       an honest accumulator at depth 64, on v1's package with the reference application (one
       link), 192,792 live columns of 262,144, against one light step `prove` on the same state
       and assignment, interleaved, three rounds, Apple M5 Pro (18 cores, 64 GiB), release,
       `cargo test --release -p protogalattice --lib refresh_step_time -- --ignored --nocapture`:

       ```
                       round 1     round 2     round 3     median
       light step      1.534 s     1.468 s     1.476 s     1.476 s     (measured)
       refresh         8.032 s     7.915 s     7.737 s     7.915 s     (measured)
       ```

       So a refresh costs 5.4 light steps (computed), and once in 65 folds it adds about 8% to
       a slot's proving time (computed: `7.915 / (64 · 1.476 + 7.915)`). A scratch build with a
       timer around each part, three more rounds (refresh 7.52 to 7.57 s), puts the children's
       15 commitments at 3.54 to 3.59 s (47%), the sum-check with 16 range witnesses at 2.11 to
       2.13 s (28%), the claims of 16 instances at 0.92 to 0.93 s (12%), the fresh commitment at
       0.69 to 0.71 s (9%), the next witness at 0.23 to 0.24 s, and the self-check by
       `verify_refresh` at 0.006 s. The children's commitments are 5.1 fresh ones for 15
       witnesses, since every column's key elements are derived once for all of them; each child
       keeps its own mask, which doubles their products.
     - **The IVC on two slots at `2^20` (DR-020's unit 8, measured 2026-11-10).** v1's packages,
       both circuits at `2^20`, with the reference application (one link), Apple M5 Pro (18
       cores, 64 GiB), release. Another agent's Lean `pgl-package` ran on one core (75 to 100%)
       in every 10-second sample of the step timing and of the proving runs, and a Python
       process on one core in 3 samples of the verifying runs; the 1-minute load average ranged
       from 3.2 to 20.4 with the runs' own 18 cores (sampled every 10 s).
       - **A light step and a refresh step.** Five interleaved rounds from copies of one honest
         run of 64 steps, slot 0 at depth 63, `cargo test --release -p protogalattice --lib
         refresh_step_time -- --ignored --nocapture`. A light step is `Ivc::step` with the light
         fold to depth 64 and the light circuit's program and row check; a refresh step is the
         next one, the refresh to depth 0 and the refresh circuit's. Each round also times the
         two folds alone (`prove`, `prove_refresh`) on copies of the same slots:

         ```
                         median     range               (5 rounds, measured)
         light step      1.577 s    1.548 to 1.659 s
         refresh step    8.280 s    8.092 to 8.640 s
         light fold      1.534 s    1.526 to 1.583 s
         refresh fold    8.177 s    8.005 to 8.364 s
         ```

         So a refresh step costs 5.25 light steps (computed). The fold is 97% of a light step
         and 98.8% of a refresh step (computed from the medians): the refresh circuit's program
         and row check over 923,890 own columns and 927,521 rows take about 0.1 s of the step
         (computed, the step less its fold). The limiter is the fold, which ran on 11 to 15
         cores (the sampler's 1,100 to 1,500% CPU for the test process). The refresh fold at
         `2^20` is within 3% of unit 4's 7.915 s at `2^18` (above), since both fold the light
         circuit's 195,465 and 192,792 live columns, so unit 4's phase timers, the children's 15
         commitments 47% and the sum-check 28%, are its inside (inferred).
       - **A run that refreshes.** `measure.py --steps 66 --runs 2` on `memory 66`: 146.25 and
         145.99 s, a maximum resident set size of 4,776.2 MiB in both runs, reached in `setup`
         (both assemblies' CCSs and setups; the lifetime peak footprint is 4,777.7 MiB), under
         the owner's 16 GiB. The steps after the first take 1.601 and 1.605 s (medians of
         steps 2 to 64), the refresh, step 66 of the example's count, 7.86 and 7.65 s, and
         `finish`, which folds the refresh circuit's instance into slot 1, 7.63 and 7.39 s,
         since a fold follows the folded assignment's live columns, 951,248 for the refresh
         circuit. So 66 steps cost about 12% more than 66 light steps (computed: 64 light steps,
         one refresh and one fold into slot 1 against 66 light steps).
       - **The final proof.** 385,342,373 bytes after 66 steps, both slots' witnesses at
         195,465 and 951,248 entries of 336 bytes and 46,805 bytes of the rest; 65,708,609
         bytes after 2 steps, slot 1 at its start carrying none (measured, `memory 2` and
         `memory 66`; the sizes are the layout's, computed). `verify_ivc` on the 66-step proof
         takes 3.395 s (3.359 to 3.570, 5 runs of `measure.py --verify`, each accepted). The
         verifying process peaks at 4,776.2 MiB, in `IvcKey::new` (19.3 to 20.6 s, with 6.5 to
         7.0 s to load the packages), and `verify_ivc` itself at a 1,656.8 MiB footprint.
         `vectors/ivc_check.py` checks the same run in 702 s and 3.1 GB (one run).
     - **The IVC at `2^20` on DR-022's field and ring (measured 2026-11-13).** The same runs as
       DR-020's unit 8 above, on `2^64 − 59`, `X^64 + 1` and κ = 18: `measure.py --steps 2
       --runs 2`, `--steps 66 --runs 2` and `--verify` on the 66-step proof, 3 runs, Apple M5
       Pro (18 cores, 64 GiB), release, at `9b24617`. No other job ran; the 1-minute load
       average was 2.5 before and up to 21.8 with the runs' own cores.

       ```
                               DR-020 (unit 8)    DR-022           (measured)
       light step              1.601, 1.605 s     2.153, 2.220 s   median of steps 2 to 64
       refresh step            7.86, 7.65 s       15.97, 15.96 s   step 66 of the count
       finish                  7.63, 7.39 s       10.25, 10.21 s
       66 steps, whole run     146.25, 145.99 s   204.69, 200.82 s
       2 steps, whole run      not recorded       41.15, 40.78 s
       max RSS (prover)        4,776.2 MiB        5,496.2 MiB      in setup, both counts
       final proof, 2 steps    65,708,609 B       78,493,265 B
       final proof, 66 steps   385,342,373 B      443,995,541 B
       verify_ivc, 66 steps    3.395 s            3.391 s          median; 3.139 to 3.498
       max RSS (verifier)      4,776.2 MiB        5,496.2 MiB      in IvcKey::new
       ```

       The light step proof is 11,584 bytes at `2^23` and the refresh proof 207,168, against
       8,240 and 192,032 (computed by `StepTags`). A ring element is 512 bytes against 336, so
       the final proof grows by 15% where its witness entries grow by 52%: `F'` has fewer live
       columns (computed from Lean's sizes). A light step is 1.36 times as slow and a refresh
       step 2.1 times (computed from the medians). Each product of the commitment now costs a
       full `Rq::mul_acc` where the transform paid one transform per operand and a pointwise
       product, and every ring element has 64 coefficients against 42 (inferred, not profiled).
       The refresh then committed 15 children (14 since DR-024), so it pays the product most.
       A profile is the next
       step before choosing a faster product (a split form kept per key element, as `Spectrum`
       was, or Karatsuba on each half).
     - **The IVC at `2^20` with DR-023's challenge decoder (measured 2026-11-14).** The same runs
       as DR-022's above, with SuperNeo's decoder on 5 squeezed elements per challenge of `C`
       and Lean's smaller packages: `measure.py --steps 2 --runs 2`, `--steps 66 --runs 2` and
       `--verify` on the 66-step proof, 3 runs, Apple M5 Pro (Mac17,16, 18 cores, 64 GiB),
       release, at `9d63f86`. No other job ran; the 1-minute load average was 2.84 before the
       runs.

       ```
                               DR-022             DR-023           (measured)
       light step              2.153, 2.220 s     2.103, 1.967 s   median of steps 2 to 64
       refresh step            15.97, 15.96 s     14.52, 13.94 s   step 66 of the count
       finish                  10.25, 10.21 s     9.47, 9.28 s
       66 steps, whole run     204.69, 200.82 s   196.19, 185.51 s
       2 steps, whole run      41.15, 40.78 s     41.24, 40.81 s   setup 28 s and load 8.6 s dominate
       max RSS (prover)        5,496.2 MiB        5,564.2 MiB      2 steps; 5,499.9 MiB at 66
       final proof, 2 steps    78,493,265 B       68,052,561 B
       final proof, 66 steps   443,995,541 B      384,135,573 B
       verify_ivc, 66 steps    3.391 s            2.880 s          median of 3; 2.851 to 2.911
       max RSS (verifier)      5,496.2 MiB        5,403.8 MiB      in IvcKey::new
       ```

       The two 66-step runs differ by 5.6% and the two light-step medians by 6.7% (computed).
       The refresh step (−11%), `finish` (−8%) and `verify_ivc` (−15%) move by more than that
       spread, and the light step (−7%) and the whole 66-step run (−6%) by about the spread
       (computed from the means of the runs). The refresh circuit has 14.5% fewer rows and
       13.5% fewer live columns (Lean `refreshOn_v1_sized`; `vectors/ivc/ivc_v1.json`), so the
       refresh step's drop is in line with its size (inferred). The final proof shrinks by 13%,
       since the live columns are 132,843 and 617,318 against 153,235 and 713,840 (computed).
       The light package's files total 4,942,747 bytes against 5,677,206. The refresh package's
       files total 26,830,705 bytes against 23,595,265, because `refresh_ccs.bin.xz` grew from 15,459,880 to
       19,459,180 bytes although its raw size fell from 1,218,040,376 to 1,187,771,120 (measured
       with `ls -l`). At xz's preset 9e the old file is 15,459,880 bytes with a 64 MiB dictionary
       and 19,063,096 with 256 MiB, and the new one 19,459,180 and 15,102,152 (measured). So the
       compressed size depends on the dictionary, not on the decoder.
     - **The IVC at `2^20` with DR-024's 14 children and DR-025's Poseidon2 (measured
       2026-11-14).** The same runs as DR-023's above, with a refresh of 14 children and the
       Poseidon2 instance shared with SuperNeo: `measure.py --steps 2 --runs 2`, `--steps 66
       --runs 2` and `--verify` on the 66-step proof, 3 runs, Apple M5 Pro (Mac17,16, 18 cores,
       64 GiB), release, at `0a7a7a7`. No other process used the CPU (checked with `ps`); the
       1-minute load average was 7.27 before the runs, falling from the previous unit's jobs.

       ```
                               DR-023             DR-024 + DR-025  (measured)
       light step              2.103, 1.967 s     2.056, 1.986 s   median of steps 2 to 64
       refresh step            14.52, 13.94 s     13.51, 13.22 s   step 66 of the count
       finish                  9.47, 9.28 s       8.93, 8.82 s
       66 steps, whole run     196.19, 185.51 s   188.22, 183.80 s
       2 steps, whole run      41.24, 40.81 s     38.92, 37.19 s
       max RSS (prover)        5,564.2 MiB        5,402.2 MiB      2 steps; 5,337.5 MiB at 66
       final proof, 2 steps    68,052,561 B       68,348,497 B
       final proof, 66 steps   384,135,573 B      368,762,261 B
       verify_ivc, 66 steps    2.880 s            2.766 s          median of 3; 2.734 to 2.769
       max RSS (verifier)      5,403.8 MiB        5,195.4 MiB
       ```

       The refresh step moves by −6% (means 14.23 and 13.37 s), more than its 2% run-to-run
       spread, and one child fewer is one commitment fewer of 15 (inferred). `finish` moves by
       −5%, in line with the refresh circuit's 5.0% fewer live columns, which the fold into
       slot 1 follows (inferred). `verify_ivc` moves by −4%, as the 66-step proof does
       (inferred). The light step (−1%) and the whole 66-step run (−3%) move by less than their
       spread. The 2-step run moves by −7%, and these runs do not show why (computed from the
       means). The 2-step proof grows by 295,936 bytes, 512 · 578, since the light circuit has
       578 more live columns, 133,421 against 132,843, one more S-box column for each Poseidon2
       call (inferred). The 66-step proof shrinks by 15,373,312 bytes, 512 · 30,026, since the
       refresh circuit has 586,714 live columns against 617,318 (computed;
       `vectors/ivc/ivc_v1.json`). Natively DR-025's permutation takes a median of 1,822 ns
       against 1,795 ns (1,719 to 1,830) for DR-022's, no measurable difference (measured by
       DR-025's unit 2, 7 alternating runs of 2 M permutations, release, fat LTO). A signed
       small-integer multiply in the internal layer took 2,535 ns, 37% slower, since the layer
       stopped unrolling, and was not kept (measured).
     - **The IVC at `2^20` with DR-026's Poseidon2 and row (measured 2026-11-15).** The same runs
       as DR-024's above, with Poseidon2 at `x^7` and 8 + 22 rounds and the row
       `a·b·b + s^7 = c`. They are `measure.py --steps 2 --runs 2`, `--steps 66 --runs 2` and
       `--verify` on the 66-step proof, 3 runs, on the Apple M5 Pro (Mac17,16, 18 cores,
       64 GiB), release, at `fe93152`. No build ran beside them, and the 1-minute load average
       was 2.50 before the runs. These are the present build's figures (DR-026, Measured).

       ```
                               DR-024 + DR-025    DR-026           (measured)
       light step              2.056, 1.986 s     2.029, 1.902 s   median of steps 2 to 64
       refresh step            13.51, 13.22 s     13.52, 13.23 s   step 66 of the count
       finish                  8.93, 8.82 s       8.18, 7.84 s
       setup                   not recorded       18.52, 18.62 s   66 steps; 18.10, 18.53 s at 2
       66 steps, whole run     188.22, 183.80 s   177.75, 168.26 s
       2 steps, whole run      38.92, 37.19 s     28.69, 29.15 s
       max RSS (prover)        5,402.2 MiB        4,812.8 MiB      2 steps; 4,746.2 MiB at 66
       final proof, 2 steps    68,348,497 B       72,116,049 B
       final proof, 66 steps   368,762,261 B      370,891,925 B
       verify_ivc, 66 steps    2.766 s            2.604 s          median of 3; 2.602 to 2.618
       max RSS (verifier)      5,195.4 MiB        4,407.2 MiB      in IvcKey::new
       ```

       The left column is the bullet above, measured in another session. This record's two
       light-step medians differ by 6.7% and its two 66-step runs by 5.6% (computed). The light
       step and the refresh step do not move. `finish` moves by −10%, the 66-step run by −7%
       and `verify_ivc` by −6% (computed from the means and the medians). The 2-step run moves
       by −24%, about 9 s. DR-026's prototype put it in the setup, 25.66 against 18.54 s
       (measured on the prototype, 5 alternating runs against the `x^3` build; DR-026,
       Measured). The prover's maximum resident set size moves by −11% and the verifier's by
       −15% (computed). The verifying process's footprint peaks at 4,408.5 MiB in `IvcKey::new`
       (18.3 to 18.6 s, with 6.4 to 6.5 s to load the packages), and in `verify_ivc` itself at
       1,988.9 MiB (measured, the same 3 runs). The 2-step proof grows by 3,767,552 bytes. The
       light circuit has 140,769 live columns against 133,421, and those 7,348 columns at 512
       bytes each are 3,762,176 of them (computed; `vectors/ivc/ivc_v1.json`). The 66-step
       proof grows by 2,129,664 bytes, with the refresh circuit at 583,512 live columns against
       586,714 (computed).
     - **`execute`'s share.** The package's witness program fills `F'`'s 192,483 columns, its
       4,041 inputs and its own 188,442, in 0.026 s, 1.6% of a step, on the main thread. The application's own `execute` takes
       0.2 ms with 5 links and 10 ms with 232. The program grew by 40% in DR-019's unit 3, to
       5,388,723 words, and has 5,398,724 at `2^18`. It is still under 2% of a step.
     - **Against the stand-in.** DR-019's unit P timed a stand-in for `F'` before any Lean
       was written, 1.544 s (1.474 to 1.598) with 5 links at `2^18`, 1.746 s with 100 and
       2.092 s filled with 229. Lean's `F'` takes 1.432 s, 1.680 s and 1.992 s in runs of the
       same length, 0.07 to 0.11 s less. The stand-in held 8,489,080 cells with 5 links and
       Lean's `F'` holds 7,454,831, since each coefficient of a sampled challenge is now a
       column. DR-019's fit gives 0.04 s for those cells and the 852 columns the stand-in had
       more (inferred). The other 0.02 to 0.07 s is inside the runs' spread.
     - **The machine's state moves a step by 0.1 s.** In each batch of three rounds the three
       cases got slower from round to round, by 0.07 to 0.16 s over a batch. After four minutes
       in which only the verifier's five short runs ran, the next round was faster again. The first 64-step run, from a quiet
       machine, was the slowest of its five. `pmset -g therm` recorded no warning.
       `audiomxd` and `configd` used about 1.1 cores at the start of every run, and no build,
       Lean job or other benchmark ran. The cause is not found.
     - **Not built.** The profile shows one gain larger than the spread. Every step derives
       the commitment key again from SHAKE128, 15% of a step's CPU time, inside the
       commitment (`key_element` in `crates/protogalattice/src/support/commitment.rs`). Keeping the key's live part would hold 29 ring
       elements for each live position, 1.8 GiB at 5 links (computed). It could save at most
       about 0.2 s of a step (inferred, 15% of 1.435 s, since the commitment runs on every
       core). `Tables::new` still builds the private cells' row index in every step, inside the
       table setup's 0.06 s. The two product forms that DR-019 counted and did not take are worth 12 and
       5 ms by its fit, far inside the spread, so these runs cannot see them.
   - **The stacked IVC on one slot at `2^20` (DR-027's units B3a, A7 and the flip, measured
     2026-11-17 and 18).** Lean's stacked `F'` at `2^20` with the reference application, Apple M5
     Pro, release. The IVC's figures are at `c061bb5`, with Lean builds sharing the machine.

     ```
                             today's step, two slots   stacked, one slot     (measured)
     a step that folds       2.029, 1.902 s            1.58 to 1.71 s        medians; today's of steps 2 to 64
     a run of 64 steps       not run                   120 s                 the 65th refused
     final proof, 2 steps    72,116,049 B
     final proof, 3 steps                              50,035,877 B          97,673 witness entries
     ```

     Today's column is the bullet "The IVC at `2^20` with DR-026's Poseidon2 and row" above,
     measured in another session. The stacked step is three runs of 7 steps
     (`stacked_step_time_at_v1`), and the 64-step run is as `c061bb5`'s message records it. After
     the flip, on 2026-11-18, the same test gives 1.50 s, the median of three runs of steps 1 to
     7, with another process holding one core, and `examples/ivc_vectors.rs` proves its 64 steps
     and gives its 27 cases their reasons in 102 s at a peak resident set of 1.56 GB (measured,
     one run under `/usr/bin/time -l`). The
     final proof is the header's 5 bytes, `U_n`'s 1,540 words, the input state's 4, the bundle's
     14,944 bytes (the output state, the fresh commitment and a proof of 5,696) and the witness's
     50,008,576 (computed from the layout). The witness is the assembly's live columns, 97,673
     against today's light circuit's 140,769: the stacked `F'` has 41,214 fewer own columns and
     41,215 fewer rows (Lean `StackFPrimeSized`). A run of 64 steps is the most v1 takes. On the
     vectors' small instances one stacked step takes 2.5 to 2.9 ms against
     today's 2.9 to 3.3 ms (measured, B3a, median of 21, `stack_step_time_at_the_vectors_size`).
     No profile of the stacked step at `2^20` has been taken.
   - Open: whether full size is a CPU target, and whether to spend some of the room left under
     16 GiB on partly bound tables that spare dense rows the recomputation. Keeping the `L_l`
     rows whole would add 1,344 bytes per element for an R1CS, 10.5 GiB at full size, past
     16 GiB (computed).
7. **Feature unification.** Should CI also run `cargo tree -e features` for the browser target,
   to catch a crate that turns `prover` on?
8. **Constant time after compilation.** Fixed for the ring product on 2026-10-27, with two
   questions left. Before the fix, on x86_64 (Linux and macOS, default CPU) LLVM turned the
   field's mask selects in `Rq::mul_acc`'s convolution loop into data-dependent jumps, 9 per
   target (read in the release assembly; the trinomial ring's build did the same). aarch64 kept
   them as `csel`. Two changes fix it:
   - `Rq::mul_acc` reduces lazily. It sums each slot's exact 128-bit products with a carry count
     and reduces each slot once, so its inner loop is a multiply and three adds with carry, with
     no select (read).
   - On x86_64 only, `fq::mask` passes the mask through `core::hint::black_box`, so the other
     selects stay arithmetic. There each mask goes through the stack and back (read).

   Now `Rq::mul_acc`, `Challenge::from_words` and the encoder `ccs::encode_c`, which `open_step`
   called then, branch only on loop
   counters and public sizes on `x86_64-unknown-linux-gnu`, `x86_64-apple-darwin` and
   `aarch64-apple-darwin` (read: every conditional jump in the release assembly, one codegen unit,
   with the instruction that sets its flags). Across both crates the x86_64 jumps fed by register
   arithmetic fell from 99 in 35 functions to 24 in 18, and the 24 left check lengths in parsing,
   the sponge's buffer and loop indices, or format errors (read). On aarch64 the only function in
   `pgl-arith` whose instructions changed is `Rq::mul_acc`. Every vector still matches byte for
   byte, on aarch64 and on the x86_64 build under Rosetta 2.

   The candidates, each through the full test suite, timed in release on one core of this Mac
   (aarch64 natively, x86_64 under Rosetta 2, which translates x86_64 code to run on the same
   chip, so it is not an x86 CPU's timing). Medians of three alternating rounds, load near 5, and
   ratios to the first row (measured). The last column timed the run verifier, `verify_run`,
   which DR-018's Phase 8 deleted:

   | Fix | x86_64 jumps in `mul_acc` | Ring product, aarch64 / x86_64 | Golden `verify_run`, aarch64 / x86_64 |
   |---|---|---|---|
   | None | 9 | 1.49 / 2.61 µs | 37 / 100 ms |
   | `black_box` on x86_64 only | 0 | 1.00× / 1.37× | 0.98× / 0.82× |
   | Masks from a 128-bit borrow | 0 | 1.49× / 1.06× | 1.25× / 0.67× |
   | `subtle`'s `conditional_select` | 0 | 2.31× / 1.45× | 1.90× / 0.87× |
   | Lazy reduction only | 7 | 0.58× / 0.57× | 0.79× / 0.54× |
   | Lazy reduction and `black_box` on x86_64 (applied) | 0 | 0.59× / 0.59× | 0.80× / 0.56× |

   Proving the golden run's three steps went from 230 to 162 ms on aarch64 and from 498 to 312 ms
   under Rosetta 2. A field multiply, add and subtract is 1.50× slower under Rosetta 2, by the
   stack round trip, and unchanged on aarch64 (measured). Branch-free code beats the old branches
   in `verify_run` even with that cost, probably because the old branches did not predict on
   random data (inferred).

   Open:
   - The read above was of the default release profile's assembly. Since 2026-11-09 the
     workspace's release profile turns on fat LTO, which inlines `pgl-arith`'s operations into
     the prover's kernels. Only the kernels that the speed changes of 2026-11-19 and 2026-11-20
     touched have been read in that assembly since, on aarch64 and on x86_64 ("The value-shaped
     operations are branchless"). A crate that depends on these crates builds them under its own
     profile.
   - `black_box` is best effort by Rust's documentation, so a compiler update can bring the jumps
     back. Open PR #8 would list every jump on each push (`crates/jumps/jumps.py`), and the
     dudect test now runs nightly on the self-hosted runner, which also runs other work. Should it
     get a quiet machine of its own, and one on x86_64?
   - The dudect test fails. Its all-zero class runs faster than a random one, and so do some other
     inputs that are almost all zero (below). Full runs on 2026-10-31,
     release, Apple M5 Pro, load average 2 to 3, one run per configuration (measured):

     | Classes | `commit` max \|t\| | `encode_entry` max \|t\| |
     |---|---|---|
     | all zero against random (the test) | 34.6 (uncropped −28.4) | 139.8 (uncropped −22.5) |
     | random against random (control) | 2.2 | 0.8 |
     | one fixed nonzero input against random (control) | 3.0 | 1.9 |

     `timing/` (outside the workspace, since it sets Apple's DIT bit with inline assembly) locates
     the gap: from `timing/`, `cargo run --release -- all` takes 10 minutes, and `all 1000000 1`
     and `all 1000000 16` time calls of 1 and 16 entries. Its `commit` is one row of the
     commitment over ternary ring elements and its `encode` is `balanced_ternary_digits`, each
     with `k` zero entries at random positions against none (measured, same conditions):

     | Zero entries per call | `commit` max \|t\|, DIT off / on | `encode` max \|t\|, DIT off / on |
     |---|---|---|
     | 0 of 256 (control) | 1.1 / 1.2 | 1.6 / 1.1 |
     | 1, 26 and 128 of 256 | at most 2.3 / 2.2 | at most 1.5 / 2.6 |
     | 256 of 256 | 190.8 / 2.2 | 208.5 / 1.5 |
     | 1 and 8 of 16 | at most 0.6 / 1.6 | at most 1.9 / 1.8 |
     | 16 of 16 | 24.3 / 1.5 | 0.8 / 1.6 |
     | 1 of 1 | 1.9 / 2.1 | 1.2 / 2.1 |

     These rows suggested that only an input entirely zero shows the gap. Two later measurements
     show that is wrong (same conditions, one run each):
     - With every entry ONE in place of zero (found by an adversarial review of PR #9), max |t| is
       144.5 for `encode` and 13.7 for `commit` with DIT off, and 2.6 and 0.9 with DIT on.
     - `cargo run --release -- density` varies how sparse and how small the values are:

     | Class 0, against random | max \|t\|, DIT off / on |
     |---|---|
     | `commit`, coefficients ±1 with probability 67% (uniform ternary), 40, 20, 10, 5 or 2% | at most 2.5 / 2.6 |
     | `commit`, coefficients +1 with probability 50% | 2.2 / 2.2 |
     | `commit`, coefficients +1 with probability 2% | 44.9 / 1.2 |
     | `commit`, every coefficient 0 | 130.7 / 1.2 |
     | `encode`, values below 2^32, 2^16, 2^8, 2^2 or 2^1 (random booleans) | at most 2.3 / 2.2 |
     | `encode`, every value 0 | 96.3 / 1.9 |

     So the gap shows for inputs that are almost all zero and whose other values are +1: all
     zero, all ONE, and a `commit` witness 98% zero with +1 elsewhere. It does not show for sparse
     witnesses whose nonzero values include −1 (q − 1 in the field), for random booleans, or for
     inputs half zero. In these probes, setting DIT removes the gap in every configuration.
     - `cargo run --release -- witness` runs real assignments through both kernels: `encode` on
       the values, and one row of the commitment to their digits, computed on `Secret` values as
       `support::commitment::commit` computes it (2026-11-01, load 1.8 to 3.1, one run):

     | Class 0, against class 1 | `encode` max \|t\|, DIT off / on | `commit` max \|t\|, DIT off / on |
     |---|---|---|
     | random against random (control) | 0.6 / 1.0 | 0.8 / 1.7 |
     | boolean, 50% ones, against random | 2.4 / 1.8 | 3.8 / 1.2 |
     | boolean, 2% ones, against random | 6.9 / 1.1 | 29.5 / 0.8 |
     | one-hot against random | 26.7 / 2.4 | 52.4 / 1.2 |
     | one-hot against boolean, 50% ones | 30.9 / 1.4 | 0.6 / 1.3 |
     | boolean, 2% ones, against boolean, 50% ones | 6.7 / 1.0 | 0.8 / 1.5 |
     | one-hot at position 1 against one-hot at a random position | 54.3 / 2.5 | 0.7 / 0.5 |
     | zero against random | 36.5 / 0.7 | 29.0 / 1.0 |

     So a real sparse boolean assignment, such as a one-hot vector or 2% flags, takes a different
     time from a random one in both kernels. `encode` also tells a one-hot from a dense boolean
     assignment, a sparse boolean assignment from a dense one, and a one-hot at a fixed position
     from one at random positions. The uncropped differences are 3 to 36 ns per 256-entry `encode`
     call and 59 to 80 ns per 256-entry commitment row. In the probe, setting DIT removes every
     one of them. The mechanism is not known. x86_64 is not measured: Rosetta 2 runs on this same
     core, and the `ct-timing` job will run on the self-hosted runner, whose CPU this document does
     not record.
   - Decided 2026-11-01: the step prover and the prover's final check, `prove_stack` and
     `decide_stack` since DR-027, run under `with_dit` (`support/backend/secret.rs`), through
     RustCrypto's `aarch64-dit`, on aarch64 CPUs that have DIT. It costs 4.8% of a proving step:
     the golden run's three steps take 136.3 ms without DIT and 142.8 ms with it (medians of 30
     alternating pairs, ranges under 1 ms, measured). DIT shrinks the gap but does not remove it
     reliably:
     - `cargo run --release -- full` runs the whole commitment at κ = 29, a row at a time and an
       entry at a time as `support::commitment::commit` does. With DIT off, one-hot, 2% ones and zero against
       random give max |t| 21.9 to 38.7. With DIT on they give at most 2.9, and random against
       random at most 2.2 (one run each).
     - The dudect test, run under `with_dit` as the prover runs the kernels, gave max |t| 17.9
       for `commit` and 1.8 for `encode_entry` in one full run, 1.5 and 1.4 in a second, and 3.3
       and 14.4 in a third (load 2.3 to 2.9). Without DIT every run failed. With both classes
       random it passes (1.2), and an assertion inside the timed commitment confirmed DIT was on.

     So an intermittent gap remains, in one kernel or the other from run to run. Two follow-up
     measurements hold the thread on one kind of core with `PGL_QOS` (2026-11-01, load 1.7 to
     2.7, one run each):
     - Core type does not explain it. On performance cores with DIT on, the full commitment in
       entry order gave max |t| 14.3 for one-hot and 15.1 for zero against random, and 0.8 for
       random against random. On efficiency cores, 3.2 times slower, it gave at most 2.5, but there
       5,000 rounds cannot resolve a gap of that size (standard error 5 µs, against 0.3 to 0.9 µs
       on performance cores). The encoding stayed at most 2.2 on both kinds.
     - Blinding removes the commitment's gap without DIT. `full 10000 256 blinded` commits `w + r`
       and subtracts the commitment to a fresh random `r`. With DIT off, on performance cores,
       one-hot and zero against random gave max |t| 2.3 and 1.7, and random against random 1.5,
       while the plain commitment in the same run gave 35.8 and 24.7. It costs 2.07 times the
       commitment (11.78 against 5.69 ms, medians), about 35% more per proving step if the
       commitment is 35% of one (inferred).

     The encoding cannot be blinded this way, since balanced-ternary digits do not add.
   - Decided 2026-11-01: both commitments to secrets, the fresh one in `prove_stack` and the
     opening in `decide_stack` since DR-027, go through `commit_blinded` (`support/backend/cpu.rs`), with
     `r` derived by DR-011's key
     layout from a fresh seed that `getrandom` takes from the operating system. Each key element
     is derived once for both sums. It costs 12.6% of a proving run: the golden run's three steps
     take 143.1 ms without it and 161.2 ms with it (medians of 30 runs, three alternating rounds,
     ranges 0.5 to 1.7 ms and one at 5.0 ms, measured). Under DIT the dudect test, now timing
     `commit_blinded`, gave max |t| 1.3, 4.7 and 5.8 for the commitment and 2.6, 2.8 and 3.6 for
     the encoding over three full runs (load 2.0 to 2.9); one passed. That is small next to the
     17.9 to 34.6 before, but not gone. The witness's own loads and the addition `w + r` still
     touch sparse data, which may be the rest (guess).
   - Timing on a real x86 CPU is not measured. The 128-bit borrow's masks cost less there per
     field operation under Rosetta 2 (0.97×), but without a barrier nothing stops LLVM from
     turning them into jumps.
9. **Decisions that can still change.** Each lives in one file, listed under "Stability" above.
   The records say why each is not settled:
   - DR-008's constants: a cryptanalyst's view of the round margin is open (DR-008, Open).
   - DR-009 is Proposed.
   - DR-010's layout: its status line lets the defaults change until Rust implements them, and Rust
     now does. The owner should confirm the layout or reopen it.
   - DR-011: how a deployment chooses the seed is open (DR-011, Open).
   - DR-014: the framing of the verifier key and the decider key is open (DR-014, Open, which
     still names the run package that DR-018's Phase 8 deleted; question 2).
   - DR-027 is Proposed. It supersedes DR-020 for v1, so v1 has no refresh, and v1's largest
     Module-SIS bound is the stacked chain's 16,777,216 (DR-027, "Dropping the refresh").
     `paper/checks/v1_security.py` derives κ = 16 from that bound on v1's key of `2^20` (DR-031).
10. **The builder's unsatisfied row.** `execute` reveals one bit, not which row failed. Naming the
    first failing row would help a circuit author debug an assertion, at the cost of a row index
    revealed on failure. Should it?
11. **A linear gate.** The builder has no `affine(e) -> Var` (SuperNeo's `affine`): linear
    values stay forms, which can grow (golden's S-box inputs reach 39 cells, measured on
    `circuit.json`). Does Starstream need a column for a linear value?

## Next implementation step

Settle the dudect finding (open question 8). DR-022 deleted the unfinished Grain generator,
`pgl-hash/src/grain.rs`, the last `todo!()` body. The step builder already feeds the step prover
(`tests/builder.rs`), and the Usage section compiles as `tests/usage.rs`.

## Lean implementations and their Rust counterparts

| Lean (`formal/ProtogaLattice/…`) | Definitions | Rust home (`crates/…`) |
|---|---|---|
| `Foundations/Ring/Rq/Native.lean` | `mulWide`, `mulmod`, `addmod`, `submod`, `cycCoeffW`, `topCoeffW` | `pgl-arith/src/fq.rs` (`mul_words`, `add_words`, `sub_words`, branchless) |
| `Foundations/Ring/Rq/Crt.lean` | `halveN`, `convN`, `foldBack`, `crtJoin`, `karaPart`, `karaLeaf`, `karaJoin`, `karaUp`, `crtR`, `crtHalf`, `crtHalfOverR`, `leafWords`, `convNat`; the slots' `lazyStep` (`Proofs/Folding/Merged/Computation/RangeBound.lean`) | `pgl-arith/src/rq.rs` (`Rq::pieces`, `Pieces`, `parts`, `Products::{add, value}`, `join`, `R`, `HALF`, `HALF_OVER_R`; `Rq::mul_acc` is one pair), `protogalattice/src/support/backend/cpu.rs::commit_blinded`, `support/commitment.rs::commit` |
| `Foundations/Ring/Rq/Basic.lean` | `RqC` ops, `centre`, `ofInt`, `infNorm`, `oneNorm`, `isChallenge` | `pgl-arith/src/{fq,rq}.rs`; secret forms `Secret<Rq>::inf_norm_le`, `ct_eq` (`protogalattice/src/support/backend/secret.rs`) |
| `Foundations/Ring/Rq/Digits.lean` | `balDigits 3 1` (DR-010's encoding) | `Secret<Fq>::lane_digits`, a column's digits on its lanes |
| `Foundations/Ring/Rq/Basic.lean`, `Foundations/Ring/Rq/Ajtai.lean` | `commit`, `ofRowMajor` | `protogalattice/src/support/commitment.rs::commit`, `KeySource::Explicit` |
| `Foundations/Ring/Rq/Setup.lean` | `setupId`, `keyInput`, `keyStream`, `keyElement`, `deriveKey`, `seedWords`, `ppPattern`, `ppDigest` | `support/commitment.rs` (`SETUP_ID`, `key_elements` and `key_element`, which squeeze `keyStream`'s words with `shake128` into `u64`, `KeySource::Seed`, `setup_words`, `pp_schedule` with `pp/layout`, `pp_tag`, `pp_digest`, `PpDigest::derive_lane` on a layout); `ccsWords` (ending with `w` when `w > 0`) → `circuit/ccs/mod.rs::Ccs::words` |
| `Implementation/Transcript/Encoding/Bytes.lean` | `wordBytes`, `decodeCoeff`, `encode`/`decode`, `encodeVec`/`decodeVec`, `challengeOfDraw` | `pgl-arith/src/codec.rs`; `challengeOfDraw` → `rq.rs::Challenge::from_draw` |
| `Foundations/Field/Fq2/Basic.lean` | `Fq2` ops, `ofBase`, `conj` | `pgl-arith/src/e.rs` (`E::conj`) |
| `Foundations/Polynomials/Computation/UPoly.lean` | `UPoly`, `eval` | `support/sumcheck.rs`: a round polynomial is a `Vec<E>`, constant first (`eval`) |
| `Implementation/Transcript/Hash/Keccak.lean` | `shake128`, `shake256`, `Keccak.shake`; `keccakF` | `pgl-hash/src/shake.rs` (`shake128` on `N` inputs at once, into bytes or little-endian words (`Output`), `shake256`, the sponge `Shake`, checked on `tests/Exec/ExecHash.lean`'s known answers by `pgl-hash/tests/shake.rs`); `keccakF` → RustCrypto `keccak`'s Keccak-f[1600], which no Lean theorem relates to `keccakF` |
| `Implementation/Transcript/Hash/Poseidon2.lean` | `permute`, `external`, `internal`, `v1RoundConstants`, `v1Diagonal`, `grainConstants` | `pgl-hash/src/poseidon2.rs` (`permute`, `permute_with` over any `Lane` with its S-box supplied, as `externalG`/`internalG` over a scalar action; constants once); `grainConstants` → none in Rust, `paper/checks/poseidon2_params.py` regenerates the constants |
| `Spec/Transcript/FiatShamir/Transcript.lean` | `Op`, `frame`, `frames`, `kindC/E/F`, `sampleE`, `sampleChallenge` | `pgl-hash/src/pattern.rs`, `sample.rs` (`Sample` for `E`, `Challenge`, `Fq`) |
| `Spec/Transcript/Duplex/Model.lean`, `Implementation/Transcript/FiatShamir/Duplex.lean` | `absorb`, `squeeze` (the first); `init`, `tag`, `hash`, `oracle`, `run` | `pgl-hash/src/duplex.rs`, `pattern.rs::tag`; `oracle`/`run` → `role.rs` (`Hash`, `Check`: one running sponge, `sSqueeze_track`) |
| `Implementation/Folding/Stack/Computation/Step.lean`: the order | `stackStepPattern`, `stackStatementAbsorbs`, `stackChallenges`, `stackChallengesS`, `encodeStackProof`/`decodeStackProof`, `stackProofLen`, `StackChallenges`, `StackProof`; `scRounds(S)` (`Implementation/Transcript/FiatShamir/Rounds.lean`), `mergedKh` (`Implementation/Transcript/FiatShamir/StepParts.lean`) | `protogalattice/src/folding/transcript/schedule.rs` (the phase chain after `folding/transcript/rounds.rs`'s statement and rounds, `replay`, `replay_proof`, `StackTags`, `StackTrace`, `record_step`) under `pgl-hash/src/role.rs` (`Record`: pattern and tape length; `Hash`: the tape is the proof; `Check`: reads it), at `kl = kh` (`StepShape::kh`) |
| `Implementation/Folding/Merged/Computation/Verifier.lean`, `Implementation/Transcript/FiatShamir/Rounds.lean`, `Implementation/Transcript/FiatShamir/StepParts.lean`: rounds | `roundPoly`, `roundClaim`, `compress`, `scRoundsProve` | `support/sumcheck.rs` (`round_poly`, `compress`, `replay` from the claimed sum, `ProverRounds` with a degree per round and the host round-sum check) |
| `Implementation/Folding/Stack/Computation/Step.lean`: step | `StackStatement` (with `state`), `RejectReason` | `StackStatement` → `folding/transcript/rounds.rs::StatementInput`; `RejectReason` → `folding/transcript/bundle.rs::Reject`; `pgl/state` → `folding/transcript/rounds.rs::statement` |
| `Implementation/Folding/Stack/Computation/Reads.lean`: the readings | `readCfC`, `stackCfC`, `stackClaimC` | `folding/claims/reads.rs` (`Readings::read_secret` and, in the tests, `Readings::read` for `readCfC`, `stack_cf` and `Readings::multipliers` for `stackCfC`, `stack` for `stackClaimC`) |
| `Implementation/Folding/Stack/Computation/Twist.lean` | `negaTwRC`, `twRC`, `mulCoordC`, `ctRC` | `folding/claims/twist.rs` (`twist`, `Multiplier::{of, act, coeff}`) |
| `Implementation/Folding/Stack/Computation/Acc.lean`, `Implementation/Folding/Merged/Computation/Verifier.lean`: the accumulator | `mulCoordCoeffC`, `vAccLC`, `eqLoEltC`, `eTildeC` | `folding/claims/twist.rs::Multiplier::coeff` for `mulCoordCoeffC`, read by `folding/claims/reads.rs::linear`; `folding/claims/reads.rs::v_acc`; `folding/claims/merged.rs` (`eq_lo_elements`, `e_tilde`); `ctAtC` → `folding::claims::range::derived_claim` with a zero second part |
| `Implementation/Folding/Merged/Computation/Prover.lean` | `kVecP` | `folding/claims/merged.rs::prover::k_table`, which `folding/sumcheck/tables/mod.rs` reads; DR-030's tables are `laneTabs` (below) |
| `Implementation/Folding/Merged/Computation/Columns.lean` | `colWeightC`, `toZ_foldr_col` | `circuit/ccs/mod.rs::Columns`, the private cells by column, built with the setup (`LaneSetup::columns`), which `folding/decide.rs::claims` and `folding/claims/prover.rs::secret_claims` read |
| `Implementation/Folding/Merged/Computation/CoeffRounds.lean` | `accClaimsC`, `accClaimsC_fold` | the run's carried claims at the accumulator's point, `LaneInputs::claims`, which `folding/sumcheck/tables/coefficients.rs` reads with `folding::claims::merged::prover::entry`; `accClaimsC_fold` → `folding/prove.rs::prove_step`'s `x₀ + c·x₁` |
| `Implementation/Folding/Merged/Computation/RoundZero.lean` | `ncInt`, `ofInt_centre`, `coord_roundZero`, `ofInt_split` | `support/backend/secret.rs::Secret::range_round0` (round 0's range term on `w₁`'s digits in `i64` and `i128`, one reduction a coordinate), called by `folding/claims/merged.rs::prover::range_front` with `eq(·, α_lo)`'s lines, centred, from `folding/sumcheck/tables/coefficients.rs`'s coefficient rounds |
| `Proofs/Folding/Merged/Computation/RangeBound.lean` | `coord_entry_int`, `nc_square`, `coord_sum_mul_words`, `lazyStep`, `lazyStep_wrap`, `lazy_sum`, `two_pow_128_v1`, `lazy_residue`, `sum_add_mul_factor` | `support/backend/secret.rs::Secret::range_bound` (rounds 1 to 5's range term: the entries in `i128`, `NC` through a square, the products with the lines in 128 bits and a wrap count, one reduction a coordinate through `reduce_i128`, which `range_round0` shares), called by `folding/claims/merged.rs::prover::range_front` with `eq(ρ, ·)` centred and the lines' words, from `folding/sumcheck/tables/coefficients.rs`'s coefficient rounds |
| `Implementation/Folding/Merged/Computation/PositionRound.lean` | `lineStep`, `lineStep_eq`, `powSq`, `powSq_foldl`, `powSq_eq`, `foldl_mul_eq_prod_powSq`, `sum_mul_lines`, `sum_position_factor` | `folding/claims/merged.rs::prover::position_evals` (each line stepped by its slope; claim `i`'s term from three sums a pair; `eq_lo`, `K_i` and `γ²` applied once a round), which `folding/sumcheck/tables/positions.rs`'s position rounds call; `powSq` → `pow`, `foldl_mul_eq_prod_powSq` → `Power` and `f_at` |
| `Implementation/Folding/Merged/Computation/BindLinear.lean` | `entryC`, `ofBase_mul` | `entryC` → `folding/claims/merged.rs::prover::entry`; `ofBase_mul` → `Secret<E>::scale` and `E::scale` |
| `Implementation/Folding/Merged/Computation/NextWitness.lean` | `negaConv`, `negaRows`, `rowAt`, `coeff_mul_negaConv`, `negaConv_eq_rows`, `abs_sum_rows_le`, `mul_rows_v1` | `support/backend/secret.rs::Secret::mul_challenge` (the next witness's `c · d` on a digit element in `i16`, one reduction a coefficient); `negaRows` → `ChallengeRows`; called by `support/backend/cpu.rs::CpuLane::next_witness` |
| `Foundations/Sumcheck/Computation/SumCheck.lean`, `Foundations/Sumcheck/Computation/SumCheckTab.lean` | `binEquiv`, `eqVec`, `foldVec`, `eqVal`, `roundChecksC`, `TExpr.prover` | `support/sumcheck.rs` (`eq_table`, `cubeGet_eqVec`'s product from the two halves' tables, over the threads; generic `fold_table`, `eq_val`, `eval`); `TExpr.prover` on `laneTExpr` → `folding/sumcheck/tables/mod.rs::LaneTables::{evals, bind}`; `roundChecksC`, Π_NC alone's uncompressed rounds (`Implementation/Folding/Range/Computation/NC.lean`), has none, since v1 sends compressed rounds |
| `Foundations/Polynomials/Computation/Tabulate.lean` | `withTab*` | none needed (Rust is strict) |
| `Implementation/Folding/Range/Computation/NC.lean`, `Implementation/Folding/Range/Computation/Rq.lean` | `ncTheta`, `cfTabVec`, `derivedClaim`, `scale` | `folding/claims/range.rs` (`range_poly`, `derived_claim`); `cfTabVec` → `folding::claims::merged::prover::entry`, read from the ring elements; `Rq::scale` |
| `Implementation/CCS/Computation/Field.lean` | `FqCell`, `FqCCS` (with `w`), `degree`, `thetaC`, `isPub`, `pubOf`, `privCCS` | `circuit/ccs/mod.rs` (`Cell`, `Term`, `Ccs`, `CcsSummary::new`, `Ccs::from_r1cs`, `is_public`, `Ccs::into_parts` for `privCCS`); `thetaC` → `Rq::theta`; `pubOf` → `support::prover::padded`; DR-030's encoding is `encodeLaneC` (below) |
| `Implementation/CCS/Computation/Prover.lean` | `mulVecVec`, `combineC`, `claimValC`, `pubValC` | `mulVecVec` → `folding/sumcheck/tables/mod.rs`, a row at a time from `Rows`, the prover's setup's; `circuit/ccs/mod.rs` (`combine`, `public_term`); `claimValC` → `Rq::theta_pair` |
| `Implementation/CCS/Computation/Poseidon2.lean` | `Form`, `symRun`, `formCells`, `formRows`, `lhsForms`, `circuit`, `honest` | `circuit/ccs/builder.rs` (`Affine` for `Form`; `StepBuilder<Pow7>`'s rows for `formRows`/`lhsForms`; `StepCircuit::execute` for `honest`); `circuit/apps/poseidon2.rs::circuit` (`symRun`: `permute_with` on `Affine` with `pow7` as its S-box: the input state at 1–16, the output state at 17–32, the S-boxes from 33) |
| `Implementation/CCS/Computation/Field.lean` | `satC`, `rowValC` | `circuit/ccs/builder.rs` (`StepCircuit::execute`'s row check, `circuit::ccs::combine` on `Secret<Fq>`) |
| `Proofs/Folding/Merged/Fold.lean`, `Implementation/Folding/SlackFold/Computation/Basic.lean` | `pointFoldInput`, `sigmaVec`, `execVerifier` at `d = 1` and `t = 1`, `pow` | `folding/verify.rs::fold`; `pow` → `folding/claims/merged.rs` (`row_powers`, `weighted_sum`) |
| `Exec/Stack/Decide.lean` | `stackRowsC` | `folding/decide.rs::equation_of`, which `laneRowsC` and the compression's `ClaimCheck` run at their multipliers |
| `Implementation/IVC/Verifier/Key/DeciderKey.lean` | `DeciderKey`, `DeciderKey.{pp, key}` | a seeded `LaneSetup` (`folding/setup.rs`), held by `LaneIvcKey` |
| `Spec/Parameters/Profile.lean` | `stackReads`, `stackLam`, `stackT` | `folding/transcript/schedule.rs` (`reading_count`, `ell2`, `T`) |
| `Spec/Parameters/V1.lean` | `words`, the 12 parameter words | `StepShape::param_words` (one derived function) |
| `Implementation/Circuits/Rows/Basic.lean`, `Implementation/Export/Circuits/LanePackageVectors.lean` | `Recipe`, `Recipe.values`, `fill`, the package's files | `circuit/fprime/package/mod.rs` (`Package::from_bytes`, which checks the batches once, its profile v1's; `Package::assignment`, which runs them and checks every row); `ccsWords` read back → `circuit/ccs/mod.rs::Ccs::from_bytes`, with the rows and the columns apart |
| `Spec/IVC/Scheme/StackV1.lean` | `StackIVC.IVCReject` | `lifecycle/final_proof.rs::IvcReject`, which `LaneIVC.verify` returns |
| `Implementation/Circuits/Assembly/Block.lean`, `Proofs/Circuits/Assembly/ChainApp.lean` | `assemble`, `blockColumn`, `chainApp` | `circuit/fprime/assembly.rs` (`Interface::place`, `LaneAssembly::{new, to_ccs}`); `circuit/apps/chain.rs` (the reference block, built with `StepBuilder`) |
| `Implementation/Folding/Lane/Computation/Compress.lean` | `params`, `keyOf`, `colWeight`, `laneForm`, `honestValues`, `namedClaims`, `namedMult`, `ClaimCheck`, `laneScale` | `compress/` (units C7b and H6d): `Run` and `layout` for `params`, `weights::table` and `matrix_part` for `laneForm` and `colWeight`, `claim::named` for `honestValues`, `claim::check` for `namedClaims`, `namedMult` and `ClaimCheck`, `Run::scale` for `laneScale`, `key::fold` for `folded` on `keyOf` |
| `Implementation/Folding/Lane/Computation/CompressError.lean` | `error_params`, `error_le_v1`, `v1_error_128`, `error_gt_v1` | `compress/layout.rs` (`error_bits`, `TARGET_BITS`, which `compress::layout` checks) |
| `Implementation/Folding/Lane/Computation/Fresh.lean` | `freshGame`, `freshTables`, `freshComb`, `FreshCheck` | `folding/prove.rs` (`LaneFresh`, the step's kernels from `u_⊥`, its rounds as `ProverRounds::coefficients`); `compress/claim.rs` (`fresh_value` for `FreshCheck`); `compress/verifier.rs` (each fresh sum-check from `0`); `compress/layout.rs` (`fresh_bits`) |
| `Implementation/IVC/Verifier/Final.lean` | `RunProof`, `RunProof.Pre`, `claimList`, `Checks`, `CompressSetup.game` | `lifecycle/compressed/` (`RunPart`, whose decoding gives `Pre`, `RunStatement`, `CompressedFinalProof`, `compress_lane_ivc`, `verify_lane_ivc_compressed` in the game's order, `CompressedReject`); `compress::claims` for `claimList`; `compress/verifier.rs` for `Checks` |
| `Proofs/Compression/Verifier/*.lean`, `Proofs/Compression/Algebra/*.lean` | `Params`, `Statement`, `Challenges`, `claimWeights`, `claimedSum`, `Accepts`, `game`, `laneForm`, `uses`, `closedPart`, `keyPart`, `weightTable`, `weightAt`, `rowPoint`, `rowScale` | `compress/` as SuperNeo's `ns-compress` ports them: `weights.rs`, `key.rs`, `sumcheck.rs`, `ring.rs`, `prover.rs`, `verifier.rs` (`checks` for `Accepts`), `transcript.rs` for `game`'s order |
| `Implementation/Export/*.lean` | the emitters | not ported: `pgl-testvec` reads their output |
| `Implementation/Folding/Lane/Computation/Layout.lean` | `LaneLayoutC`, `decodeLaneC`, `colDigC`, `colDigC_eq`, `encodeLaneC`, `Span`, `spanLayoutC`, `spanPlace`, `spanWords`, `FqCCS.padRows` | `folding/claims/layout.rs` (`Layout`, `LayoutError`, `Layout::decode`; `Span` → `Span`; `spanLayoutC` → `Layout::from_spans`; `spanWords` → `Layout::words`; `LaneLayoutC.owner` → `Owners`); `colDigC` → `folding/decide.rs::column_value`; `encodeLaneC` → `folding/claims/prover.rs::encode` on `Secret<Fq>::lane_digits`, Lean's on every column that fits; `FqCCS.padRows` → `CcsSummary::pad_rows` in `LaneSetup::new` |
| `Implementation/Folding/Lane/Computation/Verifier.lean` | `LaneAccC`, `laneCfOfC`, `laneToLinC`, `kCoeffLC`, `twReadC`, `kCoeffLC_eq_twRead`, `laneWt0C`, `laneWtKC`, `laneFinalVC`, `laneHolds` | `folding/accumulator.rs` (`LaneAccInstance`, `LaneGenerators`, `LaneAccInstance::multipliers`); `folding/claims/reads.rs` (`Readings`, `linear`, `weight0`, `weights_k`; `twReadC` → `folding/claims/twist.rs::twist`); `laneFinalVC` and `laneHolds` → `folding/verify.rs::checks`, the public term at `ρ` |
| `Implementation/Folding/Lane/Computation/Step.lean` | `LaneHash`, `LaneStatement`, `laneChallenges`, `laneOut`, `laneFsCheck`, `laneFsVerify`, `laneAccBytes`, `laneAccPattern`, `laneHash` | `folding/verify.rs` (`verify_lane`, `verify_traced`, `output`, `fold`); the transcript → `folding/transcript/schedule.rs::replay_proof`; `folding/accumulator.rs` (`digest_schedule`, `record_acc`); `folding/mod.rs` (`LaneKey`, whose tags are `StackTags::record`) |
| `Implementation/Folding/Lane/Computation/Prover.lean`, `Implementation/Folding/Lane/Computation/Decide.lean` | `laneValC`, `laneRowsC`, `laneDecide`, `laneInitAcc` | `folding/decide.rs` (`claims`, `equation` on `equation_of`, `lane_decide`); `folding/setup.rs` (`LaneSetup`); `LaneAccInstance::zero`; `laneDecide` through a backend → `folding/prove.rs::decide_lane` |
| `Implementation/Folding/Lane/Computation/Prover.lean` | `pubZC`, `laneVPoly`, `laneVK`, `laneVTab`, `laneTabs`, `laneTExpr`, `laneScC`, `laneCfC`, `laneHonestC` | `folding/sumcheck/tables/` (`LaneTables`: the coefficient rounds by ring element, the position rounds on `folding::claims::merged::prover::position_evals`; `laneVTab` summed over `l` as `U_a`); `pubZC` → `folding/claims/prover.rs::pub_z`; `laneVK` and `laneVTab` → `folding/claims/prover.rs::twisted_reads`, `row_reads`; `laneValC` on secret witnesses → `folding/claims/prover.rs::secret_claims`; `laneCfC` → `folding/claims/reads.rs::Readings` at the output's generators, in `folding/prove.rs::prove_on` |
| `Implementation/Folding/Lane/Computation/Step.lean`, `Implementation/Folding/Lane/Computation/Run.lean` | `StackClaimsProverC.toLaneC`, `laneHonestClaimsC`, `laneFsProof`, `laneFsProve`, `LaneRunState`, `laneHonestStep`, `laneInitState` | `folding/prove.rs` (`prove_on`, DR-027's prover body, `prove_lane`, `LaneRunState`); the kernels → `support/backend/cpu.rs` (`CpuLane`, `CpuLaneDecide`) |
| `Implementation/Circuits/Lane/Package.lean` | `pp_laneFprimeIVC`, `laneFprimeAlone`, `v1LaneAlone`, `assembleCells_laneFprimeCCS`, `v1_laneAssembleCells` | `LaneSetup::new` with `KeySpec::Seed` and `PpDigest::derive_lane`, both `support::commitment::pp_digest` at the lane shape on the unpadded CCS (`folding::lane_shape`) with the layout's words; `v1LaneAlone` → `circuit/fprime/package/mod.rs::Package` loaded from `vectors/lane_package/`, whose profile is `Profile::V1`; `assembleCells` with `M = 2^ℓz` → `circuit/fprime/assembly.rs::LaneAssembly::to_ccs`, on `Attached` |
| `Implementation/Circuits/Assembly/Assembly.lean` | `assembleCells` (the CCS's rows and its `M` columns apart), `CellBlock.WellFormed` | `circuit/fprime/assembly.rs` (`Attached::{new, to_ccs, is_split_into}`, `Interface::place`, `broken_rule`), which `LaneAssembly` holds |
| `Implementation/FPrime/CCS.lean`, `Proofs/FPrime/V1.lean` | `laneAccSlot`, `laneInSlot`, `laneInputVals`, `laneZiColumn`, `laneFprimeEnd`, `laneFprimeCCS`, `laneFprimeIVC`, `laneFprimeLayout`, `v1LaneBase`, `laneInSlot_width_v1`, `v1LaneFirstRow`, `v1LaneFirstColumn`, `V1LaneFits`, `elemLayout_laneEncodes` | `circuit/fprime/assembly.rs` (`LaneAssembly::new`: the interface from the package as `Interface::of`, the fit as `V1LaneFits`, v1's layout `Layout::by_element(2^ℓz, 2^ℓ₁, 41)`); `laneInputVals` → `lifecycle/run.rs::input_slot` with `LaneAccInstance::words`, `laneAccBytes`'s order; `laneInSlot`'s width → `lifecycle/run.rs::slot_width` |
| `Spec/IVC/Scheme/V1.lean`, `Proofs/IVC/Scheme/Complete.lean`, `Proofs/IVC/Scheme/Knowledge.lean` | `LaneIVC`, `LaneIVC.stateElems`, `LaneIVC.stateHash`, `LaneIVC.finalCheck`, `LaneIVC.verify`, `LaneIVC.fold`, `LaneIVC.proveStep`, `LaneIVC.prove`, `verifyAccepts`, `v1Lane_complete`, `v1Lane_knowledgeSound` | `lifecycle/setup.rs` and `lifecycle/final_proof.rs` (`LaneIvcKey`, `LaneLastFold`, `LaneFinalProof`, `verify_lane_ivc`, whose reasons are `IvcReject`, `StackIVC.IVCReject`, `state_hash`, `slot_head`); `lifecycle/run.rs` (`LaneIvc::{start, step, finish}`, `IvcError`, `run_block`, `input_slot`, `Pending`, `slot_width`); `finalCheck`'s `laneDecide` → `folding/decide.rs::lane_decide` |
| `Implementation/Folding/Merged/Computation/Verifier.lean` (`mergedHolds`) | DR-015's step's final check, whose step, refresh and two-slot IVC DR-027's unit F4 deleted from Lean's executable layer | none since F1 and F2 |
| `Implementation/Folding/SlackFold/Computation/CCS.lean`, `Implementation/Folding/SlackFold/Computation/Transcript.lean`, `Foundations/Polynomials/Computation/MPoly.lean`, `Implementation/Folding/Boot/Computation/` | not on the v1 path | none: DR-020 superseded DR-004's boot, and DR-027 dropped the refresh |

## Mapping: vector file to Rust test

Status is measured with `cargo test --offline --workspace` (2026-10-28 for the `rq/` rows; the
lane rows on 2026-11-22, after DR-030's unit H6e, with the ignored IVC tests in release). Every
load first checks the file against `MANIFEST.sha256`. The step's families are read through
`pgl_testvec`'s `LANE_FS`, `LANE_RUN` and `LANE_GOLDEN`, one line each, and its package through
`lane_package_meta`. DR-027's unit F4 deleted DR-015's step's, its refresh's and the two-slot IVC's
families, which no Rust test read since F2, and DR-030's unit H6e the stacked step's, `stack_fs/`,
`stack_run/`, `stack_golden/poseidon2/` and `stack_package/`, with their Rust tests.

| Vector | Cases | Rust test | Status |
|---|---|---|---|
| `lane_fs/tags.json` | 8 | `src/tests/lane.rs::lane_tags_json` (each tag recorded from the schedules at its lane shape, its frames and its op count; at v1, `2^19` and κ = 17, 65 ops, 25 rounds of 8, a proof of 5,952 bytes and a digest of 1,978 elements); `pgl-hash/tests/transcript_vectors.rs::tag_frames_and_value` | passes |
| `lane_fs/transcript.json` | 4 | `src/tests/lane.rs::lane_transcript_json` | passes |
| `lane_fs/step.json` | 10 | `src/tests/lane.rs::lane_step_json_verifies` (Lean's sizes, tags, digest, challenges and outputs, `F_changed` and `Y_coefficient_changed` accepted, each witness decoded through the layout, and the equations at `acc_w` and `acc_w + c w`); `…::lane_step_json_proves_byte_exact` (each case's `w` is `encodeLaneC z`, and its statement, `z`, `acc_w` and `F` give its proof byte for byte on 1 and 3 threads, but for `Y_coefficient_changed`'s one changed byte); `pgl-conformance/tests/cpu.rs::lane_fs_step_json` (each case through `verify_lane` from public data, with Lean's digest, proof length, output index and accumulator) | passes |
| `lane_fs/step_reject.json` | 23 | `src/tests/lane.rs::lane_step_reject_json_rejects_for_the_stated_reason`; `pgl-conformance/tests/cpu.rs::lane_fs_step_reject_json` (each reason through `verify_lane` from public data) | passes |
| `lane_run/run.json`, `lane_golden/poseidon2/run.json` | 3, 1 | `src/tests/lane.rs::lane_run_json` (11 steps proved through `prove_lane` from the starting state, each bundle Lean's byte for byte, verified, the prover's state the verifier's output and its witness `w + c w′`, each fresh witness decoded and committed, the golden run's seeded setup giving its pp, also through `PpDigest::derive_lane`, and the final check through the backend and on the public witness); `…::lane_bytes_round_trip_and_are_exact` (on `lane_run/`); `pgl-conformance/tests/cpu.rs::{lane_run_json, lane_golden_run_json, one_thread}` (every step byte for byte through the public API's `prove_lane`, `verify_lane` under the light client's `LaneKey`, the export, a resumed state and `decide_lane`, on every core and on one thread) | passes |
| `lane_run/decide_reject.json`, `lane_golden/poseidon2/decide_reject.json` | 11, 11 | `src/tests/lane.rs::lane_decide_reject_json` (each clause, on a public witness, and `decide_lane` on a state resumed from the case); `pgl-conformance/tests/cpu.rs::{lane_run_decide_reject_json, lane_golden_decide_reject_json}` | passes |
| `lane_package/fprime_v1.json`, `ccs.bin.xz`, `witness.bin.xz`, `app.bin.xz`, `assignment.bin.xz`, `region.bin.xz` | 1 | `src/tests/lane_ivc.rs::ivc_lane_package_is_leans` (`F'` alone against its metadata at `2^25` rows and `2^17` columns, its CCS read back to its file, the program's assignment of its golden step word for word, every row holding, its profile `Profile::V1`, and `app.bin` the reference block that `circuits::chain` builds, cell for cell); `…::ivc_lane_base_case_is_leans` (the interface derived from the package, v1's reference layout span for span against the metadata's rule, head and spans, the assembly's `ccsWords`, used rows and columns, its words read back, its block cells against `region.bin` cell for cell, `pp` and the key, through the setup and `PpDigest::derive_lane`, `u_⊥`'s digest, `h_in` and `x` from `state_hash`, and the base step's assembled assignment from the seed and `z0` alone, word for word); `…::ivc_lane_mixed_layout_is_leans` (the mixed layout's spans, each own column's lanes cell for cell, its elements, words and `pp`) | passes |
| `rq/ring.json` | 200 | `pgl-arith/tests/rq_vectors.rs::ring_json` | passes |
| `rq/norms.json` | 153 | `…::norms_json` | passes |
| `rq/encode.json` | 63 | `pgl-arith/tests/rq_vectors.rs::encode_json` | passes |
| `rq/encode_vec.json` | 21 | `…::encode_vec_json` | passes |
| `rq/decode_reject.json` | 57 | `…::decode_reject_json` (raw words ≥ q) | passes |
| `rq/challenge.json` | 166 | `…::challenge_json` | passes |
| `rq/ajtai.json` | 20 | `protogalattice/src/tests/ajtai.rs::ajtai_json` (m = 3; `Secret` witness) | passes |
| `golden/poseidon2/circuit.json` | 1 | `src/tests/golden.rs::circuit_json` (the CCS cell for cell through the builder, 10684 words, `execute` on `example_inputs`); `…::setup_json` (`ccs_words`). `lane_golden/poseidon2/` runs on this circuit | passes |
| `golden/poseidon2/setup.json` | 7 | `src/tests/golden.rs::{setup_json, setup_json_pp_digest}` (the key elements, and the pp tag and digest under the parameter words at the golden run's lane shape, which DR-027 and DR-030 keep, with the layout's words `pp_layout`). `lane_golden/poseidon2/` runs on this setup | passes, at κ = 17 once Lean writes it again |
| `memory_package/memory_v1.json`, `ccs.bin.xz`, `witness.bin.xz`, `next.bin.xz`, `step0.bin.xz`, `step1.bin.xz` | 4 | `src/tests/memory.rs`: `memory_package_is_leans` (DR-029's memory block loads as a `LeanBlock`, its states, words, columns, rows and size the metadata's, and its program and its forms of `z_{i+1}` give both golden steps' local assignments word for word, every row holding, on public values and on secrets; a changed carry word fails a row), `memory_block_loader_rules` (forms that are not four, have a word after them, read `z_i` or read past the block are refused), and `memory_block_attaches_to_v1`; `src/tests/lane_ivc.rs::ivc_lane_memory_segment` (ignored, run in release: v1's IVC with the block attached proves the golden segment, its states the golden ones, a changed carry word refused with the run as it was, and the final proof verifies) | passes |
| `ivc/ivc_v1.json` | 27 | written by `protogalattice/examples/ivc_vectors.rs` after `verify_lane_ivc` gives every case its reason, with the final proof's length and SHA-256: a run of 64 steps of the reference application on `F'` on the lane cube in one slot, a 65th refused by the prover (`IvcError::Full`), its final proof of 56,853,109 bytes, and the IVC verifier on edits of the proof or of `(n, z_0, z_n)`. The proof itself goes to `ivc/final_v1.bin`, which git ignores. CI regenerates them unchanged, and `vectors/ivc_check.py` checks the proof's length and digest, then checks every case against a second IVC verifier | passes |
| `compressed/compressed_v1.json`, `final_v1.bin` | 51 | written by `protogalattice/examples/compressed_vectors.rs`: the reference run of 64 steps compressed alone before its last fold (`final_v1.bin`, pinned by its length and SHA-256) and 51 edits with their reasons; `src/tests/compress_final.rs::the_compressed_vectors_have_their_reasons` (the verifier on every case of the committed files, each with its reason and the argument's message); `vectors/compressed_check.py` decodes the framing strictly and checks the 30 reasons that need no transcript, treating Akita's commitments and opening as opaque; CI runs the test and the checker, not the writer, whose peak `vectors/README.md` gives | passes |
| (no vector) | none | `src/tests/lane_ivc.rs::{ivc_lane_run_takes_at_most_l_steps, ivc_lane_every_malformed_final_proof_has_its_reason, ivc_lane_start_refuses_a_foreign_setup, an_application_may_ignore_a_state_value, the_lane_final_proof_takes_the_runs_own_witness}` (on a circuit of one row on the lane cube, `2^17` rows and `2^11` columns on `2^11` elements under κ = 2: 64 honest steps verified, the 65th refused with `Full`, one step and no steps; every malformed final proof with its reason in `IVCReject`'s order; a setup under another profile, of `F'` alone, of another circuit or application or on a layout of 40 digits refused, a wider slot, a slot without `z_{i+1}`, and a square CCS refused with `Cube`; an application that ignores `z_3`, whose proof does not verify from another `z_3`; the final proof takes the run's own buffer), `…::{ivc_lane_three_steps_at_v1, ivc_lane_cap_at_v1, ivc_lane_small_application, ivc_start_refuses_another_profile_at_v1, lane_recursive_step_time_at_v1}` (ignored, run in release), `src/tests/lane.rs::layout_and_lane_shape_rules` (`Layout::by_element` against `Layout::new` on its rule's spans), `src/tests/padding.rs` (an uploaded witness nonzero past the assignment's elements opened and folded, rows past them read by the sum-check, and a final proof one entry longer refused, on the lane cube), `src/tests/assembly.rs` (each assembler rule against `F'` and on small lane circuits), `src/tests/package.rs::{loader_rules, of_nat_follows_lean, cells_read_the_circuits_columns, row_check_reads_only_rows_with_cells, row_check_sums_a_rows_cells_out_of_order}` (a value reading its own batch, a batch that starts elsewhere, a tag, a trace's size, the nesting bound, a cut or non-canonical word, too many columns; Lean's `n / 0` and `n % 0`; a cell past the circuit's columns; a row check at `2^30` rows whose memory follows the cells; a matrix out of row order checked row by row), `protogalattice/tests/ct_boundary.rs` (4 tests), `pgl-conformance/tests/wire.rs` (on the lane bytes), `pgl-conformance/tests/cpu.rs::refuses_sizes_it_cannot_run`, `src/tests/state.rs` (`2w ≥ cols` refused, the summary's public cells, a non-square CCS padded to a square, and golden's step on the lane cube with a changed state), `src/tests/encoding.rs` (a column's digits at 0, ±1, ±(q − 1)/2, every carry `(3^k ± 1)/2` and 1000 spread values, the range and challenge kernels on them, and the row index), `protogalattice/tests/builder.rs` (4 refusal tests: an output that would cancel its column, the output count, wrong lengths, an unsatisfied row), `protogalattice/tests/usage.rs` (compiles; ignored), `src/tests/ct_timing.rs` (ignored) | pass, or ignored as noted |

## Red-flag screen

- **Shallow module.** No. Three verbs hide the whole protocol, and the SPI hides residency behind
  sessions.
- **Information leakage.** Each decision has one owner:
  - the transcript order: `stack/schedule.rs`, from the statement's and the rounds' in
    `folding/transcript/rounds.rs`;
  - the digest patterns: `digest_schedule`, `pp_schedule`;
  - the claims' layout, claim `l` at `2l + a`: `ccs::claims`;
  - the readings and the multipliers rebuilt from the generators: `stack::reads`;
  - which part of the cube each sum-check table reads: `lin::prover::Tables`;
  - the parameter words: `param_words`;
  - the Poseidon2 constants: `pgl_hash::poseidon2`;
  - the leakage list: `Reason`;
  - the byte formats: `support/wire.rs`.

  Wire types stay private. `StackBundle::proof` is opaque bytes.
- **Temporal decomposition.** Modules follow knowledge: `circuit::ccs`, `folding::claims::range` and `stack` each hold their
  prover and verifier. `StepKernels`' method order (B's) is accepted, because the session is one
  upload.
- **Pass-through.** `backend::open_stack_step`/`open_decide` add policy: size checks and job
  assembly. `ProverRounds` adds the round checks. None is a pure forward.
- **Split ownership.**
  - The run's witness has one owner, the backend, behind `StackRunState`.
  - `CcsSummary` lives only in `StackKey`, with the public cells; `Setup` keeps the other cells.
    Each cell lives in one place.
  - `StackAccumulator` is immutable. Its multipliers are not stored: every reader rebuilds them
    from the generators.
- **Two ways to do one task.**
  - There is one word-op implementation, one schedule per transcript, and one claims function for
    the claims at the sum-check's point and the final check's rows.
  - Lean's closed-form `stackProofLen` appears only in tests.
  - `KeySource` is two representations read through one `element`.
  - `StackIvc::step` and `StackIvc::finish` call `prove_stack`, the one step prover, and
    `verify_stack_ivc` calls `verify_stack`, the one step verifier. The prover's final check and
    the IVC verifier's share the opening's and the equation's formulas.
  - `F'` exists once, in Lean. Rust reads its CCS and runs its witness program (`circuit/fprime/package/`), and
    builds no row of it. An application exists once, in Rust: Lean never sees a user's block.
  - One builder makes both CCS shapes, and `execute` is the only witness path for a built
    circuit (`poseidon2::honest` and `outputs` are gone). `Ccs::from_r1cs` stays for an R1CS
    whose matrices already exist (Starstream's `SparseR1cs`, the hand-written vectors), with
    `circuit::ccs::r1cs_terms`. Such a CCS proves a step without recursion and attaches to no package,
    since `F'`'s rows are `ccs::row`'s (DR-019, DR-026).
- **Importable internals.**
  - Protocol modules are private, and `unreachable_pub` warns on stray `pub`.
  - Job constructors are crate-private, and `Upload` is crate-constructed.
  - `RowKind` is sealed, `Var` and `StepCircuit` are builder-constructed, and `Affine`'s terms are
    private.
  - `expose` is module-scoped, and its call sites are pinned by `ct_boundary`.
  - `pgl-arith` and `pgl-hash` are public by design.
- **Hand-synced list.**
  - The schedule is the list; the tags, proof length, prover and verifier are derived from it.
  - `Reason` and its allowlist are tied by `every_reason_has_a_reviewed_site`.
  - The vectors' manifest is checked on every load.
  - The one residual duplicate is the vector-to-`Ccs` conversion. It exists once in-crate and once
    in `pgl-conformance`, both over `pgl_testvec::RawApp`, because a dev-dependency cycle forbids
    sharing it.

**`F'` alone the same at every `ℓz` (DR-030's unit H7b2 U1b, 2026-11-22).** `Attached::new` widens
the package's `2^17` columns to the least `2^ℓz` that holds the block's and keeps every cell. Lean
defines that widening once, `FqCCS.padCols` (`Implementation/Circuits/Rows/Cells.lean`): the same rows, the same
cells (row, column, value) in each matrix in order, the same terms and state width.
`v1LaneAlone_eq_padCols` proves that `F'` alone on `2^ℓz ≥ 2^17` columns is the package widened.
Two facts give it. `F'` reads its CCS's cells by their columns' numbers (`laneVerifierFC_padCols`),
so its rows are the same at every `ℓz` (`laneFprimeRowsOf_v1_padCols`). Each of `F'`'s rows reads
only `F'`'s columns, which end at 110,831, below `2^17` = 131,072 (`laneFprimeRowsOf_dependsBelow`).
For the second, a formal circuit now carries that each of its rows depends only on the columns below
its end (`FormalCircuit.rows_depend`), and `local_rows` is a theorem from it. `v1_laneAssembleCells`
and `V1LaneAssembly` start from the package widened, as Rust does, with the same hypotheses: the
block's own columns give `2^ℓz ≥ 2^17` (`v1_lane17_le`). `V1LaneAssembly22` is the non-vacuity at
`2^22` columns, a block of `2^21` own columns that end at 2,207,983. `pp` is
`ppDigest` of that assembled CCS (`v1_lanePp`): `ccsWords` holds `M = 2^ℓz` and the cells, as
Rust's `Ccs::words` does. `ccs.bin` and `fprime_v1.json` did not change, and no Rust code did.

**Direct-assignment final proofs (DR-034).** The prover emits wire kind 17 for a single-group proof over the packed private assignments. Kind 16 reads previously issued direct proofs with full round coefficients. The decoder dispatches on the kind before reading the run parts, checks one-step eligibility for every direct run and derives the Akita row from the registered layouts. Kind 15 still requires a full fresh commitment for every run, including previously issued one-step proofs.

The direct prover declassifies the evaluations of the scaled quotient at `batched_sumcheck`. The prior public claim and the transmitted tail recover its constant term. Multiplication by the public equality polynomial is injective over the field, including when its slope vanishes. The quotient evaluations therefore reveal the same round polynomial that the verifier absorbs. [DR-034](../paper/decisions/DR-034-direct-fresh-compression.md)

**Automatic WASM memory packages.** The Starstream adapter uses one specialized WASM application for all coroutines in a transaction. It takes the maximum observed width of each address dimension across their preloads and active ports, then packs the regions with SuperNeo's `WasmLimits::regions`. The disk cache keys the Lean memory block by state width and memory geometry. The in-memory circuit cache also distinguishes region widths, which determine the application constraints even when the two memory images have the same lengths. Provers publish complete packages by renaming a temporary directory. The verifier authenticates each source and canonical entry from the ledger before constructing the specialized program.

For the registered seed and schedule, the live prover loads the pinned verification key and checks the Akita setup prefixes for general openings. A direct argument binds the pinned key bytes in its statement and opens only `W`. The prover retains the seed until an operation needs the Ajtai key words. Before a general opening, it commits the derived words under the registered schedule and checks that commitment against the pin. Lane provers share those words and can request an NTT prefix up to a byte budget. Eager preparation remains available to applications that prewarm their general prover.

**Required Metal compression.** On Apple Silicon macOS, `ProverKey::require_metal` initializes the Metal sum-check pipeline. The live prover exposes the same option through `CreateContext::require_metal`. The selected kernels return an error if Metal initialization or execution fails. Akita openings, lane commitments, and the public key fold use their CPU implementations in this mode. The verifier uses the same proof format and verification key for both modes.

**Concurrent final checks in the compression verifier.** After replaying the transcript, the verifier evaluates the matrices' part and checks the Akita opening at the same time. The direct-fresh verifier checks each fresh round while it replays the transcript, since a factored round is expanded from the running claim, and evaluates the batched fresh values alongside them. Each result is then examined in the original order, so a rejected proof reports the same reason as before. On the live Small create this takes first verification from 21 ms to 15 ms on a 30-core M5 Ultra (two warm samples each).

## Compact lane packages (DR-035)

Use `Package::from_protocol_bytes` with `LaneProtocol::CompactV2` and the trusted v2 CCS and witness program. The ordinary constructor selects v1. The prover, verifier, state hash and wire decoder derive their protocol from the package or verifier key. Version 2 encodes c₀ once and recovers the canonical representative for Akita. The live Starstream package loader identifies the compact package by its versioned manifest (`fprime_v2.json`). Each package's public-parameter digest binds the regenerated circuit and layout.

The compact witness recipe and sparse CCS use the Karatsuba basis emitted by Lean. Applications verifying an earlier compact proof load its original trusted package.

## The Starstream front end without the old Nightstream crates

Status: accepted by the owner, 2026-12-09.

Starstream's adapter (`crates/pgl-starstream/live/starstream-live.patch`, last present at `f7743762`) built the WASM and interleaving circuits and their witnesses with crates from `LFDT-Nightstream/SuperNeo-deprecated` at `730c07e9`. This section moves that code here and removes the old prover from the adapter. The circuits do not change. They are application circuits outside the Lean specification, as they are today (`pgl-runs`'s crate documentation, "The rows are not proved").

### What moves and what replaces it

| Old item | Replacement |
|---|---|
| `neo_math::{F, Fq}` | `pgl_arith::Fq`, the same field `q = 2^64 − 59` |
| `neo_math::K` | `pgl_arith::E`, the same field `F_q[u]/(u² − 2)` |
| p3's `PrimeCharacteristicRing`, `PrimeField64` and `Field` methods (`from_u64`, `from_bool`, `as_canonical_u64`, `try_inverse`, `NEG_ONE`, `ORDER_U64`) | one trait, `pgl_application::FieldOps`, implemented for `pgl_arith::Fq` |
| `neo-params` (`Q`, the geometry's security error) | `pgl_arith::Q` and a local error |
| `neo_ccs`: sparse R1CS, `check_ccs_rowwise_zero`, `CcsError` | ported to `pgl_application::ccs` |
| `neo_ccs::crypto::poseidon2`, width 12 | ported, the one copy. Starstream's `transaction_commitment` hashes with it, and Starstream's tests check that commitment against the create and spend commitments exported at Nightstream `e57744b`. |
| `neo_application`: `R1csBuilder`, `TaggedR1csBuilder`, the column registry, memory catalog, memory check, continuity, range checks, `event_commitment`, `MemoryPreload`, `MemoryPortActivation` | ported to `pgl_application` |
| `nightstream::nebula` without its prover: `Geometry`, `Program`, `Layout`, `Application`, `R1csApplication`, `Run`, `live::{circuit, Run, Step, Statement}`, `batched_slots`, `RangeCheck`, `SharedColumns` | ported to `pgl_application::nebula` |
| `nightstream::application::{Affine, private_variables}` | ported to `pgl_application`, without the F′ recipe writer that only the old prover reads |
| `neo_wasm`, all of it except the Rocq exporter `bin/export_wasm_rocq.rs` | ported to `pgl_wasm` |
| `nightstream::{Engine, CpuProverPool, CompressionSetup, CompressionKey}`, `nebula::proving`, folding, lifecycle, `ns-compress`, `neo-ajtai`, `neo-reductions`, `neo-transcript`, `nightstream-fprime` | deleted with the old prover backend |

The old sources hold about 36,000 lines in these modules, counted with `wc -l` on the crates at `730c07e9`. The port keeps roughly 33,000 of them (inferred). This repository has no Rust counterpart for the WASM circuit, the R1CS builder or the Nebula witness runner, so they are ported, not rewritten. The live path keeps Nightstream's memory-check witness words because the template's variable layout (`Layout`) includes them. Removing them is a follow-up that changes the layout.

### Where the code lives

The two crates form a second Cargo workspace in `frontend/`, beside `crates/`.

- `frontend/pgl-application` depends on `pgl-arith`, `thiserror` and `rayon`.
- `frontend/pgl-wasm` depends on `pgl-application`, `wasmtime` 51 and `wasmparser`.

They stay out of the main workspace because `wasmtime` brings hundreds of crates, proc macros and licenses that `deny.toml` rejects. The main workspace's dependency policy does not change. `frontend/` has its own `Cargo.lock`. The ported code keeps `#![forbid(unsafe_code)]`. Using `pgl_arith::Fq` avoids p3's `QuotientMap`, whose `from_canonical_unchecked` is an `unsafe fn`. Where the old code needs a trait that `pgl_arith::Fq` lacks, such as `Ord`, `Display` or `Div`, the port changes the call site and leaves `pgl-arith` unchanged.

Each ported file names its source file and revision in its module docstring, and `NOTICE` lists the two crates.

### How Starstream changes

Starstream imports this repository. This repository holds no Starstream code and imports no Starstream type (decided by the owner, 2026-12-09). `starstream-live.patch` is deleted. The adapter is a branch of `LFDT-Nightstream/Starstream`, based on `dd771974` and opened as a draft pull request. The branch:

1. Replaces the five `SuperNeo-deprecated` git dependencies with path dependencies on `frontend/pgl-application`, `frontend/pgl-wasm` and the prover.
2. Rewrites the imports with a script: `neo_wasm` becomes `pgl_wasm`. `neo_application`, `neo_ccs`, `neo_math` and `nightstream::nebula` become `pgl_application` paths. `p3_field` imports become `FieldOps`.
3. Deletes the old prover backend, including the `metal` features, the old proof wire format and verification, and the tests that run it. The ledger then proves and verifies ProtogaLattice proofs only.
4. Makes `proving` the ProtogaLattice backend and removes the `pgl-proving` feature.
5. Takes Starstream's transaction rules from this repository's `pgl-starstream` crate, now `crates/pgl-runs`: `Coroutine`, `TransactionStatement`, the checks across runs, the transaction commitment, the coordinator and UTXO roles of the piecewise proof, and the reader of `transaction.json`. The tests of those rules move with them.

What stays here is generic. A captured segment becomes a block of the lane IVC, each run proves on its own, and one argument compresses several runs. The crate is now `pgl-runs`. The width-12 Poseidon2 has one copy, in `pgl-application`.

`crates/pgl-runs/live/compare.py` fetches Starstream at a pinned commit into `target/live-starstream/`, beside a `ProtogaLattice` link to this checkout, and builds it there. It loses `--compare` and `--nightstream-engine`. The "Live Starstream benchmark" section of `AGENTS.md` times ProtogaLattice only.

### Units

Each unit ends in a check.

1. **Record the reference.** Before any change, an ignored Starstream test records SHA-256 digests of each circuit template (rows, layout and declared booleans) for Small, Automatic and the interleaving. It also records the captured segments of one create, the run claims and the transaction statement, commitment and roots.
2. **`pgl-application`.** The ported unit tests pass. Clippy passes with `-D warnings`.
3. **`pgl-wasm`.** The same checks pass.
4. **The Starstream branch.** Starstream builds. Its `Cargo.lock` has no `SuperNeo-deprecated` or `Nightstream.git` source. The test from unit 1 reproduces every digest.
5. **The runner and documents.** `compare.py`, the README and `AGENTS.md` change, and the patch is deleted.
6. **The transaction rules.** They move to the Starstream branch. This repository's tests pass without them, and the test from unit 1 reproduces every digest.
7. **The live create.** The `AGENTS.md` command runs. A fresh ledger process verifies the exported transaction. Both workspaces pass `cargo test --locked` and clippy, and a CI job runs `frontend/`.
