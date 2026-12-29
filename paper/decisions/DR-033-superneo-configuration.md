# DR-033: v1's configuration against SuperNeo's

**Accepted 2026-11-23.** The comparison used SuperNeo `2e4818e`.
This amends DR-029's memory relation, DR-030's layout and key size,
and DR-028's compressed claims.

The 120-bit comparisons guide parameter selection. The deployed
protocol's 100-bit minimum also depends on Fiat-Shamir, recursive
extraction and final verification. See the [v1 specification](../../SPEC.md).

## 1. The row

Keep [DR-032's gate](DR-032-superneo-gate.md). One bilinear term
removes the two-square cost without changing the degree.

## 2. The memory check's challenges

Use three independent base-field copies (C2). Pack a tuple into
`v + 2^32·t + 2^(32+W_ts)·g` below `q`. Each copy uses factor
`η − word`. A pad slot contributes the pad tuple on both sides.
DR-029's two extension-field pairs cost more. SuperNeo's single
pair missed the selection target, as did two base-field copies.

For unequal, bounded multisets of at most `m` tuples that fit the
geometry, [`copiesBadChallenges_frequency`](../../formal/ProtogaLattice/Proofs/Nebula/Fingerprint/Fingerprint.lean)
bounds agreement under independent uniform challenges. The original
segment budget was `S_max·m³/q³`. DR-037 carried the copies into the
whole-run check. DR-038 later changed the live memory relation.

## 3. Rank

Keep `κ = 17`. DR-030 selected it at `2^21` ring elements and
a chain bound of `2^24`. After item 5, rank 16 also cleared the
selection target. The decision retained 17. The [historical
comparison](README.md#decision-history) records both estimates.

## 4. Field spans

Adopt SuperNeo's `Layout/BalancedTernary.lean` and `Layout/LowNormSlot.lean`
packing. A ternary value takes one lane and a field value takes 41
balanced-ternary digits. Pack in column order across 64-coefficient
boundaries. The digits and norm bound stay the same. The DR-030 model
priced 41 packed lanes and one aligned element within 0.003 µs.
Packing freed the space needed for the smaller key.

## 5. Key size

Use `2^19` ring elements, `2^25` lanes and 25 rounds. Compression
pays for the full key even when a fold visits only live elements.
The joined Small block occupied 419,235 elements, leaving 105,053.
The merged interleaving block used 344,105. The original full circuit
at this size took 94,374 columns and 94,445 rows. DR-035 records
later package changes.

The modeled step at this size used 236 units over `E`. Its knowledge
error was about `2^−120.12`, with a separate binding threshold of
`2^−119.49` under the uniform challenge assumptions. Keep DR-022's
symmetric challenge box. See [TRUST.md](../../TRUST.md) for the
scope of these numbers.

In three release runs on 2026-11-23 the Small step and compression
together took 4.0 to 5.9 s. Peak footprint was 16.21 to 16.38 GB.
Interleaving took 3.4 to 4.8 s with compression. These were separate
runs by application. The `2^20` comparison was an estimate.

## 6. Compressed claims

Omit the final fold. Bind `W` before drawing challenges for the fresh
instance. Prove its CCS and digit ranges with the fresh sum-check.
Compress the running claim at `U_n` with its lookup table and the last
fresh claim at `u_n` without one. At one step the initial accumulator
needs no running claim, so no lookup table is needed. This follows
SuperNeo's bounded-depth compression. [DR-028 §7](DR-028-akita-compression.md)
gives the assumptions and query bound. DR-034 adds the direct variant.

## 7. Steps per segment and the light-fold cap

Combine the eight Nebula interleaving steps in one block. Before items
4 and 6 this took 0.92 to 1.10 s against 2.29 to 2.47 s for eight
folds. Keep the 64-step limit used by the chain bound. Larger WASM
segments can still require several steps (DR-030 F3b).

## Automatic WASM geometry

The live adapter can specialize the WASM geometry per transaction. An optional field on the proof carries eleven memory-region address widths, the number of trace rows per step and the segment bound. The existing source profile identifies the trusted program image. For specialized proofs the verifier derives that profile from the program preload. Named-profile proofs keep their original encoding.

The local emitter accepts a geometry only if `ProtogaLattice.Export.MemoryPackage.automaticGeometry` returns it. Under that acceptance hypothesis, `automaticGeometry_valid` supplies `FieldValid`, `FitsWord Q`, `Secure Q` and the 64-step cap. The prover and verifier derive the application circuit from the descriptor and trusted WASM definitions. The verifier reconstructs the initial memory from authenticated ledger inputs. A verifier operator controls which local emitter and packages it accepts.
