# H7 export format: Nebula segments as plain files

Each segment directory holds one segment of one Starstream run as SuperNeo proves it:
the memory step's circuit (the one R1CS that SuperNeo folds once per step), the full
witness of every step of the segment, the memory trace, the run's terminal checks, and the
application's metadata. A run is a directory of its segments, a transaction a directory of its
runs ("Runs"):

| `export/` | the transaction | its runs, their segments |
|---|---|---|
| `create/` | the create of Starstream's ledger test `authorized_amount_transactions_prove_and_verify` | `wasm1_coord1_small/` (`Coord(1)`) and `wasm3_utxo0_small/` (`Utxo(0)`), one Small segment each (1 step of 672 trace rows); `interleaving/`, one segment (8 steps of 16 rows) |
| `spend/` | that test's spend | `wasm1_coord1_small/` (`Coord(1)`, 162 trace rows) and `wasm3_utxo0_small/` (`Utxo(0)`, 196), one Small segment each, and `interleaving/`, 32 packed rows in one segment (read from the export, F1) |
| `counter/` | the create of `counter_loop_transaction_prove_and_verify`, which `starstream-export.patch` adds: a script that calls a counter UTXO's `add` 36 times in a loop | `wasm1_coord1_small/`, 1,863 trace rows in 3 segments; `wasm3_utxo0_small/`, 1,912 rows in 3; `interleaving/`, 160 packed rows in 2 |
| `micro/` | `micro_transaction_prove_and_verify`, which the patch adds: one script that counts to 51 in a loop and leaves no UTXO | `wasm1_coord1_micro/`, 1,615 trace rows in 3 Micro segments (1 step of 800 rows each); `interleaving/`, 16 packed rows in 1 |
| `medium/` | `medium_transaction_prove_and_verify`, which the patch adds: the empty script, run, beside a script of 116 additions that it does not run, so the program has 2^8 instructions or more | `wasm1_coord1_medium/`, 25 trace rows in 1 Medium segment (2 steps of 664 rows); `interleaving/`, 16 packed rows in 1 |
| `large/` | `large_transaction_prove_and_verify`, the same with 244 additions, 2^9 instructions or more | `wasm1_coord1_large/`, 25 trace rows in 1 Large segment (4 steps of 664 rows); `interleaving/`, 16 packed rows in 1 |

Written by `nightstream::nebula::export::write_segment` (`superneo-export.patch`), called
from Starstream's prover for each segment of each run (`starstream-export.patch`), which also
writes `transaction.json`. `README.md` says where the two patches are. For each WASM run the hook also
prints to stderr the address widths of its program alone and with its run (`WasmLimits`), which
`WasmSize::for_run` reads to pick the run's size, the first of Micro, Small, Medium and Large
whose limits hold them.

## Runs

A transaction's directory holds `transaction.json` ("The transaction") and a directory a run,
named as `transaction.json`'s `runs` name it, `wasm<instance>_<coroutine>_<size>` or
`interleaving`. A run's directory holds one directory a segment, `segment0/` to `segment<S-1>/`,
each a whole export of the run's circuit with that segment's witness and memory trace. Every
segment of a run repeats its circuit, its program images, `run.segments`, `run.start_carry`,
`run.final_carry`, `run.statement` and `run.terminal`, which SuperNeo computes on the whole run.
`run.exported_segment` is the segment's index, and its steps' `carry_in` and `carry_out` and
`state_in` and `state_out` ("Steps") are SuperNeo's as its run passes them: segment `j`'s first
step's `carry_in` and `state_in` are segment `j − 1`'s last step's `carry_out` and `state_out`,
segment 0's `carry_in` is `run.start_carry`, and the last segment's last `carry_out` is
`run.final_carry`.

## Encoding

- Field: F_q, q = 2^64 − 59. Every value is the canonical integer in [0, q).
- `*.bin`: little-endian u64, no header, unless the entry says `u8`.
- `*.jsonl`: one JSON object a line.
- `meta.json` lists every file under `files`, each with `dtype`, `len` (entries) and
  `description`. The exporter writes each file plain. H7a's packaging, which is not in this
  repository, stored each file over 1 MB xz-compressed, named on disk by its entry's `stored_as`,
  and added its checker's outputs under `checker_outputs`. The converter reads both forms and no
  checker output.
- `meta.json` is the only description. Every count below is in it.

## The circuit

Variables (`circuit.variable_layout`):

| range | content |
|---|---|
| `[0, 4)` | the 4 state words in (a state digest) |
| `[4, 4 + W)` | the W private inputs: private word k is variable 4 + k (see "Private words") |
| `[4 + W, 8 + W)` | the 4 state words out |
| `[8 + W, V)` | locals: one per row that generates a variable, in row order |

Row r holds `(A_r·z + a0_r) · (B_r·z + b0_r) = C_r·z + c0_r` over F_q, z the V variables.

| file | content |
|---|---|
| `a_ptr.bin`, `b_ptr.bin`, `c_ptr.bin` | CSR row pointers, rows + 1 entries |
| `a_col.bin`, `b_col.bin`, `c_col.bin` | variable indices |
| `a_val.bin`, `b_val.bin`, `c_val.bin` | coefficients |
| `const.bin` | rows × 3: a0, b0, c0 |

There is no constant-one variable; constants sit in `const.bin`. A variable may repeat in
one row's form; sum its coefficients.

`circuit.phases`: consecutive row ranges, each with the range of locals it generates, in circuit
order: the state-digest sponges (in, out), the operation, initial-scan and final-scan record-chain
sponges, the η sponge and squeezes, the sponge output bindings, the memory rows (bit, arm,
operation-slot, scan-slot, close), then `Application rows`. Only `Application rows` is
Starstream's application; every other phase is SuperNeo's memory step, which DR-029's memory
block replaces. `circuit.output_rows` are the rows that bind the 4 state words out.

`native_blocks.jsonl`: each width-16 Poseidon2 permutation of the memory sponges, as
SuperNeo's F′ reads it natively: `first_local` (its first of 1,096 locals) and its 16 input
lanes as affine forms (`constant`, `terms` of `[variable, coefficient]`). Its locals follow
`permutation` in `crates/nightstream/src/application/poseidon2.rs`: 16 for the first external
layer; then for each of 4 full rounds, 4 locals an S-box for 16 lanes and 16 for the external
layer; for each of 22 partial rounds, 4 for lane 0's S-box and 16 for the internal layer; then
4 more full rounds.

## Private words

`words.regions` gives each region's `{start, len}` in private words (add 4 for the variable).

- SuperNeo's memory words: `carry_in` (39), `carry_out` (39), `proposal` (8), `is_open`,
  `open_inverse`, `is_close`, `close_inverse`, `eta_fresh` (4), `seen_prev` (12), `idx_eff`,
  `op_slots` (b_ops × `op_words`), `scan_initial` and `scan_final` (b_scan × `scan_width`),
  `ts_bits`, `seg_bits`, `ops_products`, `scan_products`, `cnt`, `start`, `ops_factor`,
  `scan_factor`.
- An operation slot's words, from its start (`words.op_fields`): `pad`, `is_write`, `is_ram`,
  then `addr_width` address bits, 32 read-value bits, 32 write-value bits, `w_ts` read-stamp bits,
  `w_ts` difference bits, least significant first. A scan slot: 32 value bits, `w_ts` stamp bits.
- The application's words: `app_in` and `app_out` (its state, `application.width` words each,
  the continuity words) and `app_aux` (its private words, `application.aux`).

## Steps

`run.steps[k]`: `values` names `step<k>_values.bin`, the full witness z of the segment's step k
(V words: state in, private inputs, state out, locals). It also gives `state_in`, `state_out`
(the 4 words of SuperNeo's state digest), `carry_in`, `carry_out` (39 words each), `app_in`,
`app_out` and `active_ports`. Step k's `state_out` is step k + 1's `state_in`, and its
`carry_out` step k + 1's `carry_in`. The interleaving segment's 8 steps are one step of ours, on
DR-029's memory block of the segment's 8 Nebula steps (DR-030, units H7b2 U6 and H7c; DR-033,
item 7), and a run's segments are our IVC's steps in order (unit F2). A Medium or Large
segment's 2 or 4 steps are each one step of ours, on the memory block of one Nebula step, since
the block of the segment's steps does not fit `2^19` (unit F3b).

## The memory trace (what Nebula's memory check consumes)

| file / key | content |
|---|---|
| `mem_ports.bin` | steps × b_ops × 8: pad, is_write, is_ram, addr, vr, vw, rt, diff. `pad = 1` is an inactive slot. `rt` is the cell's stamp before the access; the write stamp is `carry_in.ts + (active slots up to this one)`; `diff = wt − rt − 1` (row O4) |
| `mem_scan.bin` | steps × b_scan × 4: the initial value and stamp, then the final value and stamp, of cell `idx · b_scan + j` |
| `program_images.bin` | the ROM image (2^r words) then the RAM image (2^μ words): the memory before the run |
| `run.d_init` | SuperNeo's IS root of the images (its v3 tags) |
| `run.start_carry`, `run.final_carry` | the 39-word carry before the run and after its last segment |
| `run.segments`, `run.exported_segment` | the run's segments and this segment's index ("Runs") |
| `run.statement` | steps, segments, final_ts, final_root, from the final carry |
| `run.terminal` | SuperNeo's Algorithm 8 on the whole run: `ok`, `z0`, `z_final`, and whether they equal the run's first state in and last state out |

The carry's 39 words: seg_idx, idx, ts, η₀ (2), η₁ (2), the read, write, initial and final
products (2 each), the proposed ops and memory roots (4 each), the three seen chains (4 each),
the memory root (4).

Terminal checks (read, `crates/nightstream/src/nebula/mod.rs`, `terminal_states`): both states'
words below q and of the application's width; the final carry closed (`idx = N`); 1 ≤ segments
≤ S_max; steps = segments · N; the final carry's seg_idx, ts and mem_root equal the statement's;
then `z0 = digest(initial words, Carry::start(N, D_init))` and
`z_final = digest(final words, final carry)`, the Poseidon2 sponge under `STATE_TAG`.

## The application

`application` in `meta.json`: `width` (state words), `aux` (private words), `trace_rows` (rows a
step), `relation_rows`, `app_row_start` and `app_rows` (the `Application rows` phase),
`binding_rows`, `links` (the continuity links, `[previous_step_column, next_step_column]` in
one-row columns, in state order), `column_families` (the one-row relation's columns: region,
name, role, declared width, start, len), `labels`, `gadget_occurrences` (counts) and
`memories` (each checked memory's id, space, base and widths).

| file | content |
|---|---|
| `app_aux_sources.bin` | aux × 2: the first (trace row, one-row column) of each application private word. A shared column (the WASM host-commitment lanes, shared by 8 rows) names its group's first row. Columns at or past the families' end are the 12 shared host-commitment input lanes |
| `app_rows.bin` | app_rows × 4: kind, trace row, source row (or link), label id. Kinds: 0 a row of the one-row relation at a trace row, 1 a continuity link inside the step, 2 `z[one] = 1`, 3 a state-in link, 4 a state-out link, 5 a catalog binding row (application columns to operation-slot words) |
| `app_gadgets.jsonl` | each gadget occurrence of the one-row relation at each trace row, in compiled rows and variables: `kind`, `trace_row`, `label`, `source_rows`, `rows` (the compiled rows present), and its columns as variables (`"one"` for the constant). Kinds: RangeCheck (`column`, `bits` least significant first), ZeroTest, ConditionalSelect, EventCommitment (`previous`, `block`, `output`, `auxiliary`: a width-12 Poseidon2 permutation) |
| `app_slots.jsonl` | each operation slot: the ports the slot plan puts on it, each with its memory, activation column, address columns, value column, prior-value column, widths and base, as private-word index (`aux`) and variable (`var`) |

The application's own rows read only `app_in`, `app_out`, `app_aux` and the operation-slot words
(SuperNeo's `View`). Compiled row `app_row_start + i` is application row i: one SuperNeo
`Expr` a row (the phase generates no locals).

## The transaction

`transaction.json`, one a transaction, beside its runs' directories ("Runs"). Starstream's
proving runtime reads it in its transaction fixtures, and `pgl-runs` reads only the runs'
directories:

| key | content |
|---|---|
| `statement` | the ledger's `TransactionStatement`: `entry` (`script`, 8 method-hash words, `arguments`, 4 words), `inputs` (each `storage`, 4 words, and `methods`) and `outputs` (each `utxo`, `storage` and `methods`) |
| `roots` | each WASM run's trace commitment, its final `comm_chain` (4 words), by packed coroutine id (`Coord(i)` is `2i`, `Utxo(i)` is `2i + 1`) |
| `commitment` | Starstream's `transaction_commitment` of the statement and the roots (4 words), which the interleaving's final IO words must equal |
| `runs` | each run in proof order: `name` (its directory), `packed` (a WASM run's coroutine), `segments` (its segment directories), and `extra` (its segments' `meta.json`'s) |

A state word's column is its continuity link's (`application.links`) by its family
(`column_families`): a WASM run's `COL_COMM_CHAIN_BEFORE` words are its root, and the
interleaving's `COL_IO_BEFORE` words its commitment.

## Reproduce

These are the commands that produced H7a's frozen export. They need the two patches, which last
exist in [the dcSpark development history](https://github.com/dcSpark/ProtogaLattice/tree/f7743762/crates/pgl-starstream/export), and the old Nightstream code base, now
`LFDT-Nightstream/SuperNeo-deprecated`. Apply `starstream-export.patch` to Starstream `5f5e305`.
Clone Nightstream `e57744b` beside it as `nightstream/` and apply `nightstream-export.patch`. Then
run, from `starstream/starstream-ledger`:

```
CARGO_TARGET_DIR=<h7>/target cargo test --release -p starstream-ledger --test proving --no-run
H7_EXPORT_DIR=<h7>/export_raw <test binary> \
  authorized_amount_transactions_prove_and_verify --ignored --nocapture
H7_EXPORT_DIR=<h7>/export_raw_counter H7_EXPORT_ONLY=1 <test binary> \
  counter_loop_transaction_prove_and_verify --ignored --nocapture
H7_EXPORT_DIR=<h7>/export_raw_<size> H7_EXPORT_ONLY=1 <test binary> \
  <size>_transaction_prove_and_verify --ignored --nocapture
```

with `<size>` each of `micro`, `medium` and `large`,

then copy each transaction's directory whole, its `transaction.json` and every run and segment
directory, to the name the tests read (`crates/pgl-runs/tests/segments.rs`):

```
mkdir <h7>/export
cp -R <h7>/export_raw/tx0 <h7>/export/create
cp -R <h7>/export_raw/tx1 <h7>/export/spend
cp -R <h7>/export_raw_counter/tx0 <h7>/export/counter
cp -R <h7>/export_raw_<size>/tx0 <h7>/export/<size>
```

and set `PGL_STARSTREAM_EXPORT=<h7>/export` for the tests.

The ledger test proves and verifies both its transactions as usual and exports each, `tx0` the
create and `tx1` the spend. With `H7_EXPORT_ONLY` set a test stops with an error after its first
transaction's exports, before any proof; it compiles no circuit. The counter test and the
three size tests have one transaction each. Unit F1's raw export of the create and the spend came
before the hook wrote a directory a segment. There a run's directory is its one segment, and it
goes to the run's `segment0/`.
