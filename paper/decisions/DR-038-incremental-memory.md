# DR-038. Fold computation and memory together

**Decided 2026-12-11.** Check computation, ROM reads and RAM accesses
in one v1 lane. A four-field digest carries the joint state. The prover
can compress any prefix and keep stepping without knowing future
operations. The cap remains 64 steps or 65 boundaries including the
initial state. Step 65 returns `IvcError::Full`.

This replaced DR-037 in Rust. [DR-041](DR-041-ordered-executions.md)
retains the memory check, uses [DR-040's committed boundary](DR-040-committed-boundary.md)
and replaces the original scheduler.

## Why the check runs at every step

DR-037 required the whole trace before the first challenge. A segment
chain using HyperNova's non-uniform IVC (ePrint 2023/573 §6) could
extend only at closes and would need fresh timestamp domains.
Nebula's second layer (ePrint 2024/1605 §4.3) also needed a second
accumulator. The [early architecture sketch](../figures/architecture.png) proposed a
challenge-free multiset hash. That design (draft Definition 4.2) had no construction that fit the estimated budget.
The [original comparison](README.md#decision-history)
concerned unbounded execution. The chosen bounded design pays for
an exact permutation at every step.

## What a step proves

The verifier fixes the circuit, key, count and initial image. A step opens the incoming
digest, then applies the application relation and the memory rules to the **same ordered
ports**. An address can depend on an earlier read. Reads preserve the value. Stores
target RAM. Padding contributes a zero record on each side and consumes no timestamp.

Each cell starts the step at local stamp zero. Number active accesses from one. An
access consumes a record with a strictly earlier stamp and produces a record stamped
with its ordinal. A Waksman network permutes the initial cells and produced records
and checks all consumed records and all final RAM cells. The remaining outputs
are unconstrained. At a switch with inputs `a,b`, the first
output `x` satisfies `(x−a)(x−b) = 0` and the other is `a+b−x`. This preserves the
exact multiplicity of every field element, including zero. With injective packing,
every read must consume an available version of its own cell. The next digest binds the new
application state and all memory values. Timestamps have served their purpose and
start over on the next step.

With `C` cells and `P` ports this costs `O((C+P) log(C+P))` switches.
Each program, geometry and span layout must fit the v1 key. The live
create compresses three joint lanes for the coordinator, UTXO and
interleaving. There is no separate close.

## Immutable ROM

Register every 32-bit ROM word including padding. A different image
needs a new circuit and matching verifier key. Reusing the registered
words for both boundaries saves `32R` bit checks and `⌈R/12⌉` Poseidon2
permutations for `R` ROM words. At 8,192 words that removes 364,594
logical rows before routing savings.

In Lean, `Layout.compactRows_iff` equates the compact constraints with the
pruned equations on the expanded witness. `Layout.expand_opens` derives the
digest from the same words. `Layout.expand_project` recovers a witness with
valid bits, matching ROM and digest, and zeroed terminal ROM stamp columns.
For a successful execution, `Unified.rom_unchanged` preserves the initial ROM
values across steps.

## Omit terminal ROM outputs

The next step needs ROM values, which registration already fixes. It never
needs the previous step's ROM stamps. Keep all initial ROM records and all
produced records, including those from repeated ROM reads. Check the P consumed
records followed, after a gap of R outputs, by every terminal RAM record.
Remove the R terminal ROM stamp witnesses, their bit checks, the R output
equalities and switches whose outputs cannot reach a checked position.

- For equal source and target lengths, `prunedRows_sound` turns satisfying
  rows into multiset inclusion of the checked targets in the sources.
  `Waksman.select_sound` preserves a single permutation under the switch
  constraints. Omitted switches can act as identities.
- `Unified.covered_step_sound` needs `Unified.Covered`, matching initial
  values and packing that fits the field. Cancel one zero per pad on each side.
  With valid accesses and increasing write stamps, `Unified.partial_run` shows
  that the earliest remaining read cannot consume any remaining write. Consume
  its version from the current snapshot, insert its successor and repeat.
  The remaining RAM targets must therefore agree with the final snapshot.
- For completeness, a sequential execution supplies a full routing via
  `Unified.step_complete` under its range and length conditions. Given that
  network, `prunedRows_complete` constructs choices for just the retained
  switches, with the same sources and required targets. The dropped stamps
  can be set to zero in the expanded assignment.

For the automatic WASM shape with 4,096 ROM words, 128 RAM words and
1,632 slots, pruning reduced the switch count from 67,937 to 47,457.
For Small it fell from 169,985 to 121,857.

## Scope of the results

The [current trust model](../../TRUST.md#joint-application-and-memory-steps-dr-038)
states the geometry, packing and registration conditions behind the memory
checks. The original [block and scheduler proofs](https://github.com/LFDT-Nightstream/Nightstream/blob/a12aa8d90b9ad1f263522ab091e585e5fc9fc83d571f537890d5419c408daaff/formal/tests/Exec/ExecJointBlock.lean)
used the earlier boundary. See the [original record](README.md#decision-history)
for the eight-UTXO scheduling and key-fit measurements.

## Other proposals

Two unmerged RV64 drafts both used DR-036. Twist and Shout was on
`rv64-twist-shout-lean` and recursive composition of bounded runs on
`nico/rv64-execution-soundness`. Both verified child proofs for a
different machine.
