# DR-033: v1's configuration against SuperNeo's

Status: **Accepted** by the owner, 2026-11-23 ("yes to whatever u recommend"), as proposed the same day. The owner had said that everything is on the table and that a choice being in a decision record is no reason to keep it ("so bc something is in a DR-XXX dont treat it as sacred"), and asked to reuse as much of SuperNeo's code as possible. This record compares v1's choices with SuperNeo's at origin/main `2e4818e` and recommends one configuration. It builds on DR-032's row, which the owner accepted. It amends DR-029 (the memory check's challenges, and one fold per Nebula step for the interleaving segment), DR-030 (the field values' layout and the key's size) and DR-028 (the compressed claims). Two things stay fixed. Every security choice comes from DR-012's 120-bit target, and everything implemented gets a Lean proof.

The 120-bit comparisons below guide parameter selection. Establishing the deployed protocol’s 100-bit minimum also requires accounting for Fiat–Shamir, recursive extraction and final verification. [v1 specification](../../SPEC.md#1-status-and-authority)

The labels are DR-032's. "Read" for SuperNeo means its Rust and Lean, read through `git show`. The fold times use DR-030's model, checked in DR-032 against the measured Small fold. "Measured less the model's saving" takes the measured runs and subtracts the model's difference.

## The recommendation in one picture

```
                     v1 today              SuperNeo            proposed
row                  a·b·b + s⁷ = c        a·b − c + s⁷ = 0       SuperNeo's (DR-032)
memory challenges    2 pairs in K          1 pair in K            3 copies over F (H9's C2)
                     222.7 to 227.0 bits   109 bits               143.4 to 149.9 bits
κ                    17                    18                     17
key                  2^21 elements         2^20 blocks, 2^19      2^19 elements
                                           for the compression
field value          1 aligned element     41 coordinates,        41 lanes, packed
                                           packed
compressed claims    the last fold's two   each slot and the      SuperNeo's (H10's C4)
                     combined first        fresh claim
interleaving         8 folds               8 folds                1 fold of 8 Nebula steps
light-fold cap       64                    64                     64
Small fold           2.726, 2.818 s (m)    0.958 s (m, Starstream) 1.34 to 1.46 s (c)
interleaving fold    3.45 to 3.55 s (m)    3.06 s (m, Starstream)  1.12 to 1.15 s (c)
Small compression    14.8, 16.0 s (m)      6.20 to 6.98 s (m)     4.5 to 4.9 s, about 2 with C4 (i, g)
```

(m) measured, (c) computed, (i) inferred, (g) guess. Starstream's times are H7a's and H10's, at loads of 13.7 and of their own runs.

## The choices

### 1. The row

Accepted in DR-032. SuperNeo's row is simply better by the numbers. The joined Small block falls from 1,404,171 to 855,762 elements, the Small fold by 0.96 to 0.99 s and an interleaving fold by 0.11 s (computed). Nothing in the step's security moves (computed, `step_security.py`, `v1_security.py`).

### 2. The memory check's challenges

| | elements, Small block | interleaving step | Small fold | bits | Source |
|---|---|---|---|---|---|
| Two pairs in `K`, ours (DR-029 S3) | 527,470 | 58,038 | 1.73 to 1.86 s | 222.7 to 227.0 | Lean, computed (H9) |
| One pair in `K`, SuperNeo's | about 379,024 | | | 114.9 at Micro, below 120. SuperNeo gates at 109 | Lean `WasmSize.one_pair_short`; read, `nebula/geometry.rs` |
| Three copies over `F`, H9's C2 | 299,879 | 34,815 | 1.34 to 1.46 s | 147.8, 147.3, 145.4, 143.4 and 149.9 | computed |

- **SuperNeo's one pair misses the target.** Its bad pairs are at most `2m·|K|`, so a segment's error is `S_max·2m/q²`, 109.91 bits at its own geometries (read, `SegmentGate.lean`). Our bound for one pair is `m/q²`, and Lean still finds 114.9 bits at Micro. Both are below 120, so one pair is not open to v1.
- **Two pairs spend 100 bits that the target does not ask for.** They cost 227,591 elements more than C2 at Small, 0.39 s a fold (computed).
- **C2 meets the target with the fewest elements.** Each copy hashes the tuple as one word `v + 2^32·t + 2^(32+W_ts)·g`, injective below `q` on every geometry (computed, H9). On DR-032's row a step is `next = prod·f`, so a copy fails on at most `m − 1` values, and three copies give `S_max·m³/q³`. Two copies give 94.7 to 99.0 bits, so three is the fewest (computed). C2 needs no factor words and no `K`.
- **C2 departs from SuperNeo's relation**, which DR-029 chose to port as it is. That is the one place this record recommends against reuse, because the target forbids SuperNeo's choice.
- **Fold.** Small 1.34 to 1.46 s against 1.73 to 1.86 s, the interleaving 0.27 to 0.31 s a fold against 0.31 to 0.35 s (computed, measured less the saving).
- **Lean.** H9's units 1 and 2, 4,000 to 6,500 lines in `Spec/Nebula/` and `Implementation/Nebula/Circuit/` (guess, H9).

### 3. κ

| κ | Module-SIS, ADPS16 quantum, `m = 2^21`, bound `2^24` | fold cost against κ = 17 | Source |
|---|---|---|---|
| 16 | 116.60 bits, below 120 | | computed, `v1_security.py` |
| **17, ours** | **127.20 bits** | | computed |
| 18, SuperNeo's | 137.80 bits | 67 ns more an element, 0.04 s at Small, and the key's phases of the compression 1/17 longer | computed, DR-030 |

SuperNeo states no Module-SIS level in its code or Lean. Its Lean says that Module-SIS hardness is not a claim (read, `Claims/Foundations.lean`). Its norm bound is `2^24`, ours too (read). **Keep κ = 17.** It is the smallest κ that meets 120 bits, and 18 costs time for bits the target does not ask for. A solution on a prefix of the key pads to a solution on the whole key (Lean `isMSISSolution_padZero`). This transfers an assumed hardness bound from the wider key to the prefix. The 127.20-bit figure estimates the modeled attack cost on the wider key.

### 4. The field values' layout

- **Ours** (DR-030). A bit sits on one lane, and a field value on an aligned element of its own, 41 digits of 64.
- **SuperNeo's** (read, `bounded_depth/layout.rs`, `Layout/BalancedTernary.lean`, `Layout/LowNormSlot.lean`). A bit or a value in `{−1, 0, 1}` is one coordinate, and a field value is 41 balanced-ternary coordinates. Coordinates pack 64 to a ring element.
- **The fold costs the same.** With the tiles 41 lanes cost 1.711 µs against 1.714 µs for an aligned element (computed, DR-030).
- **The witness takes 36% fewer elements for its field values.** On DR-032's row with C2 the Small block's 628,171 elements become 419,937 at `2^21` and 419,235 at `2^19` (computed by the assembly). The interleaving block of 8 Nebula steps takes 344,105 at `2^19` (computed by the assembly).
- **The digits and the norm bound do not change**, so neither does any error (inferred).
- **Lean.** A span of 41 lanes beside the lane and the element (`Implementation/Folding/Lane/Computation/Layout.lean`'s `Span` has only the two, read), its decoding and its fit. 500 to 1,500 lines (guess).
- **Recommendation.** SuperNeo's layout. It costs no fold time and is what lets the key shrink to `2^19` (item 5).

### 5. The key's size

| key | the largest block it holds | step error | Module-SIS | Small compression | Source |
|---|---|---|---|---|---|
| `2^21`, ours | everything today | `2^−120.01` | 127.20 bits | 14.8, 16.0 s | computed; measured, H10 |
| `2^20` | Small on DR-032's row, 855,762 | `2^−120.06` | at least 127.20 | 7.9 to 8.5 s | computed; inferred |
| **`2^19`, SuperNeo's compression key** | Small with C2 and item 4, 419,235; the interleaving's 8 steps, 344,105 | about `2^−120.1` | at least 127.20 | 3.8 to 5.6 s with item 6 | computed; measured |

- **SuperNeo's.** Its setup covers `2^20` blocks of 64 coordinates, and its compression key `2^19` blocks (read, `ns-compress/src/akita.rs`, `RandomOracleSetup.lean`).
- **The fold does not move.** It follows the live elements, not the key (measured, DR-019 item 4).
- **The compression's fixed part halves with each halving of the key.** H10 found that the key, the slice of `2^27` cells and V's `2^29` cells fix 13.4 to 14.7 s of Small's compression (measured phases). The figures above halve those phases and keep the CCS cells' share (inferred). At `2^19` with item 6 Small's compression measured 3.8 to 5.6 s. The prover key's cells go from 18.3 GB to 4.6 GB at `2^19` (computed).
- **The room.** At `2^19` a Small segment leaves 105,053 elements for a larger application (computed by the assembly). Medium and Large have Small's slots per step (read, `neo-wasm/src/nebula.rs`), so each of their steps fits too (inferred).
- **Recommendation.** `2^19`, after items 2 and 4. Until then `2^20`.
- **Landed** on 2026-11-23, after items 2, 4 and 6. v1's key is `2^19` ring elements, so `2^25` lanes and 25 rounds. F′ takes 94,374 columns and 94,445 rows, and a block's first own column is 98,226 (Lean).
- **Security at `2^19`** (computed). The step spends 236 units over E, and its knowledge error is `2^−120.12`. The binding route's threshold is `2^−119.49`, with 346.09 expected prover calls. The chain's bound stays 16,777,216 at 64 steps. Module-SIS at κ = 17 gives 137.27 bits in ADPS16 quantum core-SVP, 151.26 classical and 177.40 by the estimator's default, at the chain's bound. The compression's error is 121.45 bits for a run of one step, 121.09 for a run of several and 120.02 at 64 runs. A 65th run would still meet the target, at 120.006, and a 66th would not. v1 keeps its cap of 64 runs.
- **κ = 16 at `2^19`** (computed). It gives 126.14 bits at the chain's bound in ADPS16 quantum core-SVP, 138.99 classical and 165.63 by default, and at least 130.38 at each smaller bound. The step's error does not depend on κ, and the compression's is slightly better. So κ = 16 meets 120 bits on every bound at this key. v1 keeps κ = 17. The choice is the owner's.
- **The challenge box at `2^19`** (computed). `[−1, 2]^64` now clears the target too, at `2^−120.09` with the same T = 128. v1 keeps DR-022's symmetric box `[−2, 2]^64`.
- **Measured** on 2026-11-23 with items 2 to 7, in release, three runs each, one process a run, no Lean build running. Each run started at a 1-minute load of 5.9 to 7.9 with 22.8 to 26.6 GB free and inactive, beside a virtual machine of 14 to 22 GB. Small's step takes 0.245 to 0.314 s and its compression 3.8 to 5.6 s, 4.0 to 5.9 s in all. Starstream's take 0.96 to 1.00 s and 6.20 to 6.98 s, 7.16 to 7.98 s in all. The interleaving's one step takes 0.121 to 0.154 s and its compression 3.3 to 4.6 s, 3.4 to 4.8 s in all. Starstream's take 2.89 to 3.06 s and 2.05 to 2.39 s, 4.94 to 5.45 s in all (measured at SuperNeo `e57744b` on this machine). The uncompressed fold takes 1.01 to 1.48 s for Small and 0.74 to 0.90 s for the interleaving. The compressed proofs are 97,170 and 97,123 bytes and verify in 0.058 to 0.133 s. Committing the key takes 1.5 to 2.4 s once a process. A Small run peaks at 16.21 to 16.38 GB and an interleaving run at 12.76 to 12.87 GB. The key's cells take 4.6 GB (computed). The joined Small block takes 419,235 of the `2^19` elements, so 105,053 are left, and the joined interleaving block 344,105 (computed by the assembly). This item's runs before item 7, at loads of 1.5 to 4.4, gave Small's compression 2.4 to 2.5 s against 6.0 to 10.1 s at `2^21`, the key's commitment 1.1 to 1.2 s against 4.3 to 6.6 s, and a peak of 16.35 GB against 38.7 to 40.3 GB (measured).

### 6. The compression's claims

- **Ours** (DR-028, H6d). The last fold's running and fresh claims are combined, and the one claim is compressed with its lookup table.
- **SuperNeo's** (read, `bounded_depth/compression.rs`). A Π_CCS on the last fresh instance first, then each slot's accumulator with a lookup table and the fresh claim without one. Its norm comes from the fold's own check.
- **Effect** (H10's C4). A run of one step needs no V and no lookup. At `2^21` Small's step and compression took 6.2 to 10.3 s with it, against 14.3 to 16.5 s for its step, last fold and compression before (measured, at loads up to 14). A run of 8 steps keeps its table and its W doubles, so the interleaving's took 15.8 to 19.2 s against 12.9 to 14.4 s (measured). With item 7 every segment is one step. At `2^19` V's phases take 0.012 to 0.062 s of a compression (measured, item 5).
- **Security.** SuperNeo asserts at least 119 bits for its compression's error (read, `ns-compress/src/lib.rs`), one below our target. Ours keeps `2^−120`, with the fresh claim's norm from the merged sum-check's Π_NC on its digits (inferred, H10). Lean restates `LaneFinal.lean` and `LaneFinalKnowledge`.
- **Recommendation.** SuperNeo's structure. It is simply better for a one-step run.

### 7. Steps per segment and the light-fold cap

- **Both projects** fold once per Nebula step and cap a run at 64 light folds (read, our v1 profile and SuperNeo's light-fold cap, `crates/nightstream/src/lifecycle/bounded_depth/mod.rs`). SuperNeo never reaches its refresh at the WASM sizes (read). v1 has none (DR-027).
- **One fold for the interleaving's 8 Nebula steps.** On DR-032's row with C2 the merged block holds 549,834 elements (computed). Before items 4 and 6 its one fold took 0.92 to 1.10 s against 2.29 to 2.47 s for the 8 folds (measured). Lean's memory block now holds a segment's `N` steps, with the carry and the state chained inside it and one state digest at each end (`MemoryBlockRefines`, `V1LaneMemoryJoined`, about 1,980 lines added and 1,160 removed, counted). At `2^19` the joined interleaving block takes 344,105 of the elements with `F′`'s at `ℓz = 21` (computed by the assembly), and the memory block alone 231,823 (computed by the emitter). So it fits. Small's block is one step and does not change (measured). A Medium segment is 2 Nebula steps and a Large one 4, and their blocks of a segment take 768,702 and 1,475,330 elements joined (computed by the assembly, unit F3). So Medium and Large prove at `n = 1`, one Nebula step an IVC step, as the interleaving did before this item. Their joined blocks take 416,900 and 417,655 elements at `ℓz = 22` (computed by the assembly, unit F3b). A run's claim counts `steps · n = segments · N` (`ClaimChecks`), and a run takes at most `S_max · N = 24` steps, under the cap of 64 (computed). The interleaving's run is one step, so with item 6 it compresses with no V and no lookup. At `2^21` V's phases took 0.074 s against 3.81 to 4.77 s for 8 steps (measured). At `2^19` its step and compression take 3.4 to 4.8 s, against Starstream's 4.94 to 5.45 s, and its uncompressed fold 0.74 to 0.90 s (measured, item 5).
- **Keep the cap at 64.** It is SuperNeo's, and the chain's bound `2^24` at 64 steps is what κ = 17 is sized for (DR-026, computed).

## What the proposal gives

| | today | proposed | Starstream on SuperNeo |
|---|---|---|---|
| Small block | 1,404,171 elements of `2^21` | 419,235 of `2^19` (computed by the assembly) | |
| Small fold | 2.726, 2.818 s | 1.01 to 1.48 s (m) | 0.96 to 1.00 s |
| interleaving | 3.45 to 3.55 s in 8 folds | 0.74 to 0.90 s in one (m) | 2.89 to 3.06 s |
| Small compression | 14.8, 16.0 s | 3.8 to 5.6 s with item 6 (m) | 6.20 to 6.98 s |
| interleaving compression | | 3.3 to 4.6 s (m) | 2.05 to 2.39 s |
| the create transaction, proving and compression | | 5.9 to 7.4 s, one argument of 132,114 bytes (m, F1) | 15.0 and 21.5 s, 349,139 bytes |
| bits, memory check | 222.7 to 227.0 | 143.4 to 149.9 | 109 |
| bits, step | `2^−120.01` | about `2^−120.1` | |

Labels as in the picture. The proposed column's measured figures are item 5's runs at `2^19` with items 2 to 7, three each at 1-minute loads of 5.9 to 7.9. The folds there are the uncompressed route's. On the compressed route step and compression take 4.0 to 5.9 s for Small and 3.4 to 4.8 s for the interleaving, against Starstream's 7.16 to 7.98 s and 4.94 to 5.45 s. H10's prover-side units P1 to P6 come on top and change no protocol. The transaction's row is DR-030's unit F1, three runs at loads of 2.8 to 5.1 against Starstream's two the same day at 7.2 and 7.8. Its proving is the three steps, 0.60 to 0.67 s, against Starstream's 4.65 and 4.67 s, and the one argument compresses the three runs in 5.3 to 6.7 s. It verifies in 0.23 to 0.24 s, against Starstream's 57 to 59 ms.

## The order

1. DR-032's row (accepted, in progress).
2. C2, H9's units 1 to 5.
3. The 41-lane span.
4. The key at `2^19`, with every v1 target that states `2^21` restated, and the emitters.
5. SuperNeo's compressed claims.
6. The merged interleaving block.

Each ends in its check, as DR-032's units do, and is timed against this record's figures.

## Open

- **The compression's figures at `2^20` are inferred** from H10's phases, halved where H10 says a phase scales with the key. At `2^19` they are measured (item 5), and so is the merged interleaving fold (item 7).
- **C2 departs from DR-029's reuse of SuperNeo's relation.** The owner accepted it with the rest. The target rules out SuperNeo's one pair, and two pairs cost 0.39 s a Small fold.

## Automatic WASM geometry

The live adapter can specialize the WASM geometry per transaction. An optional field on the proof carries eleven memory-region address widths, the number of trace rows per step and the segment bound. The existing source profile identifies the trusted program image. For specialized proofs the verifier derives that profile from the program preload. Named-profile proofs keep their original encoding.

The local emitter accepts a geometry only if `ProtogaLattice.Export.MemoryPackage.automaticGeometry` returns it. Under that acceptance hypothesis, `automaticGeometry_valid` supplies `FieldValid`, `FitsWord Q`, `Secure Q` and the 64-step cap. The prover and verifier derive the application circuit from the descriptor and trusted WASM definitions. The verifier reconstructs the initial memory from authenticated ledger inputs. A verifier operator controls which local emitter and packages it accepts.

## Sources

- `dr032/plan.md` and `dr032/model.py`, H9's and H10's plans, `98bcf7b:crates/DESIGN.md` U6, U7 and H7c.
- SuperNeo at `2e4818e`, `crates/neo-params/src/lib.rs`, `crates/nightstream/src/lifecycle/bounded_depth/`, `crates/nightstream/src/nebula/`, `crates/ns-compress/src/`, and `formal/nightstream-fprime/NightstreamFPrime/`.
- DR-012, DR-026 to DR-032.

