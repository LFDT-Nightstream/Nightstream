# DR-030: The hybrid witness encoding

Status: **Accepted** by the owner, 2026-11-21 ("yes accept DR-030, start H2 through H7"). Proposed 2026-11-20, amended 2026-11-21. Unit H8 landed on 2026-11-21. The owner asked for it on 2026-11-20, after asking whether a hybrid encoding is sound and what it costs, and opened every choice ("we are open to change anything and everything"). On 2026-11-21 the owner asked how many WASM rows a step holds against SuperNeo's 800 and chose steps of 2^21 ("lets use 2^21 then"). So this record prices one WASM segment a step at 2^21 positions and κ = 17, with DR-029's memory block as Lean writes it in place of SuperNeo's memory step. The goal is DR-029's, Starstream's transactions on our prover close to SuperNeo's speed. The design and the plan are Claude's. The owner asked for H8 on 2026-11-21 ("ok commit and start H8"). It amends DR-010 (item 2, the encoding), DR-015 (section 2, the merged sum-check's cube, degree and accumulator term, and section 5's count), DR-027 (the readings, the carried point and the accumulator's length), DR-028 (v1's one size, 2^21 in place of 2^20), DR-029 (one step a segment, and its Open items 4 and 5) and DR-031 (κ = 17 in place of 16), and each of them carries an "Amended by DR-030" note. Lean, the vectors and Rust kept DR-010's encoding at 2^20 and κ = 16 until units H2 to H6 replaced it. Those units landed on 2026-11-22, so Lean, the vectors and Rust are on the lane cube now, at 2^21 and κ = 17, and H6e deleted DR-010's encoding. Units H7a, H7b1, H7b2 and H7c landed the same day. **Amended by DR-033**, 2026-11-23 (items 4 and 5). A field value is 41 lanes packed in column order, SuperNeo's layout, and no longer an aligned element of its own (section 1). F′'s columns and the block's field spans take 41 lanes each after the columns before them, 64 lanes to an element, so a value may straddle two elements. The prover reads an element by its pieces, one for each column with lanes on it. The digits and the norm bound do not change, so neither does any error (inferred). The joined Small block falls from 855,786 to 565,811 elements and the interleaving step's from 178,883 to 115,449 (computed). v1's key is now `2^19` ring elements, SuperNeo's compression key, in place of `2^21` (section 4, DR-033 item 5). The step has 25 rounds and a knowledge error of `2^−120.12`, κ = 17 gives 137.27 bits in ADPS16 quantum core-SVP, and F′ takes 94,374 columns and 94,445 rows (computed).

The record marks where its claims come from. "Read" means code, ours at 56ecb8e, SuperNeo's at `e57744b` unless it names `2e4818e`, and Starstream's at `5f5e305`, and never their documents. "Lean" means a definition or theorem in `formal/` at 56ecb8e. "Lean census" means `formal/scripts/memory_census.lean`, which counts DR-029's memory block by kind of column from Lean's own row and word lists. Its counts of the block before H8 are its run at af3097d, on the block of c4285b9. "Computed" means `paper/checks/hybrid_costs.py` prints and asserts it. "Measured" means a timed run, H0's kernel bench of 2026-11-20 (Cost) or a run the cited record names. "Reported" means Enzo's run (DR-029). "Inferred" means this record derives it and nothing checks it. "Guess" is an estimate.

## The decision in one picture

```text
                        today (DR-010)          hybrid (this record)              SuperNeo
column of −1, 0, 1      1 ring element          1 lane, 64 lanes an element       1 lane
column of w ≤ 36        1 ring element          w lanes, M = L·G                  41 lanes
  digits
field value             1 ring element          1 ring element, aligned           41 lanes
claims read by          θ                       ct                                ct
CCS rows live on        positions, l_hi vars    lanes, 6 + l_hi vars              lanes, 28 vars
coefficient rounds      degree 4                degree 8                          degree 8
a step                  2^20 positions, κ = 16  2^21 positions, κ = 17            ≤ 3,972,822 elements, κ = 18
a WASM segment          8 steps                 1 step                            1 step
Enzo-like transaction   34.25 s                 7.49 to 8.01 s                    9.4 to 12.3 s, no fold
                        computed                computed                          reported
```

The transaction times are folds with the commitment's tiles. The tiles are DR-029's change of 2026-11-20 that sums the commitment's word products in tiles, merged at 7cf9457. "Today" is the tree at c4285b9, with DR-029's memory block before H8. The hybrid uses the block since H8, which writes the products a bit gates in one row each (section 5).

## Problem

- **Starstream's witness is mostly bits.** 81.3% of a WASM Micro step's live columns are bits or small values (computed). They are flags, range-check bits, bitwise-operation bits and memory-tuple bits, from the census of S4's transliterations and the Lean census of DR-029's block. DR-010 commits each column as one ring element, so a bit costs as much as a field value.
- **No circuit splits a value only to commit it.** SuperNeo's package splits field values into lanes after the circuit is built (read, `crates/nightstream-fprime/src/bounded_depth/layout.rs`). So changing Starstream's circuits saves nothing, and only the encoding can make the bits cheap.
- **A WASM segment is 8 of our steps.** Its rows and columns exceed one step of 2^20 positions, so it splits into 8 steps (computed, as S4 splits it), and F′ is verified 8 times a segment. An Enzo-like transaction then takes 34.25 s of folding at κ = 16 with the tiles (computed). SuperNeo's 9.4 to 12.3 s holds no fold (reported).
- **A segment does not fit 2^20 even in lanes.** DR-029's memory block alone holds 852,707 field values at Micro since H8 (Lean census), each a whole ring element in either encoding. With F′ and the application a Micro segment is 1,265,777 ring elements in the hybrid (computed), above the 1,048,576 of a step of 2^20.

## What SuperNeo does

All read at `e57744b` unless it names `2e4818e`.
- **Lanes.** Logical column c sits at coefficient c mod 64 of ring element c / 64 (`crates/nightstream/src/lifecycle/bounded_depth/relation.rs`, line 268). A witness with a coefficient outside {−1, 0, 1} is refused (line 280).
- **Kinds.** A column is a bit or a centred value of 1 lane, or a field value of 41 balanced-ternary lanes (`crates/nightstream-fprime/src/bounded_depth/layout.rs`, lines 14 to 41). A column that a row forces to a bit becomes a bit slot (lines 161 to 192).
- **Factored matrices.** A matrix is M = L·G. L has one entry per column, and G expands a column to its lanes with ratio 3 (`crates/neo-reductions/src/superneo_eval/factored.rs`).
- **The twist.** ct(a·bar(b)) = ⟨a, b⟩, with bar(v)_0 = v_0 and bar(v)_j = −v_{64−j} (`crates/neo-math/src/ring.rs`, lines 141 to 145).
- **One cube.** Rows and lanes share bits(max(rows, lanes)) variables (`crates/neo-reductions/src/superneo_eval/openings.rs`, line 31). The sum-check runs 28 rounds of 9 coefficients, degree 8 (`crates/nightstream-fprime/src/package/v1_2.rs`, lines 18 and 19).
- **Size.** At `2e4818e` the cube still has 28 variables for every step, and the key takes at most 3,972,822 ring elements at κ = 18 (`crates/neo-ajtai/src/nightstream_fprime_setup.rs`, line 46). Our largest segment is 5,623,969 rows (computed, section 3), so its rows pad to 2^23, inside either cube.

The hybrid is that layout with each field value aligned to its own ring element.

## Decision

### 1. The layout

A lane is one coefficient of one ring element. Lane λ is coefficient λ mod 64 of element λ / 64, as in SuperNeo, and cf(w)_λ is its value. The layout gives each logical column a span of lanes.

| column | span | z_c |
|---|---|---|
| honest values always −1, 0 or 1 | 1 lane λ | cf(w)_λ |
| at most w* = 36 balanced-ternary digits | w lanes from lane λ | Σ_{i<w} 3^i cf(w)_{λ+i} |
| any other, a field value | all of element j, for itself | θ(w_j) = Σ_{t<64} 3^t cf(w)_{64j+t} |

- **Packing.** Lanes from different columns pack 64 to an element. An aligned element holds one column, with 41 digits in an honest witness, as today (DR-022).
- **Matrices are factored**, M = L·G, as SuperNeo's are. L has one entry per logical column, and G expands it to its lanes with weights 3^i. A 1-lane column's G is the identity.
- **Bits keep their rows.** Π_NC allows −1, so a bit still needs its row x·x = x. A column that holds −1, 0 or 1 by meaning needs no row (inferred).
- **The circuit decides, statically.** The layout is part of the CCS and the keys, fixed before proving. SuperNeo infers a bit slot from the row that forces it (read, above). Our step builder writes that row, and the range check that bounds a column's width, so it knows the same (inferred). A wrong layout breaks completeness, never soundness, since Π_NC checks every lane (inferred).

**w\* = 36.** A column of w digits costs w lanes, which is w/64 of a packed block, or one aligned element. Lanes cost less while w is below the break-even width, 64 times the aligned element's cost over the block's. The table gives it at κ = 17 (computed from H0's measured kernels).

| kernels | aligned element | packed block | break-even width |
|---|---|---|---|
| b1e5b00's products | 2.14 µs | 3.25 µs | 42.2 |
| the tiles, today's tree | 1.71 µs | 2.67 µs | 41.1 |
| the tiles, unblinded | 1.35 µs | 2.31 µs | 37.5 |

- **36 is below all three**, so the layout does not move if the owner drops the blinding.
- **A field value stays aligned.** It needs 41 digits. With the tiles, 41 lanes cost 1.711 µs against 1.714 µs aligned (computed), so the two cost the same.
- **Why the earlier estimate was lower.** The hybrid analysis before H0 estimated a packed block at 3.82 to 4.31 µs from whole ring products at 1.13 to 1.48 µs on one core, spread over 17 cores, which gives a break-even of 32.6 to 36.9 digits at κ = 18 (computed). H0 then timed the block's own kernels, the claims as CRT products in tiles and the twisted copies as limb convolutions, and the machine gave 12 to 14 effective cores (measured). The block came to 3.33 µs at b1e5b00, so the break-even rose to 41.6 to 42.8 digits at κ = 18 (computed from measured kernels). κ = 17 saves the same 67 ns on both sides with the tiles (computed), a larger share of an aligned element than of a block, so the break-even drops by half a digit.

### 2. The relation

**The decoding** is z = G·cf(w), with G fixed by the layout. It is F_q-linear. Lean already states θ as the sum of each coefficient times 3^t (`thetaCoeff_eq_sum`). Today's decoding is the case where every column is aligned.

**The committed relation.** A fresh input (cm, x) holds for w ∈ R_q^m when
- A·w = cm;
- every coefficient of every w_j is −1, 0 or 1;
- z = G·cf(w), with its public columns set to x, satisfies the CCS over F_q.

This is `CCSFreshRelCoeff` with G in place of `decodeCoeff`.

**How a matrix reads a lane** (inferred). The lane-level matrix is M_l·G. For the ring, each entry becomes a public ring element, through the twist (`RingTwist`, `negaRingTwist`).

```text
entry v on lane t of element j      ring entry v·X^(−t)          ct(X^(−t)·p) = cf(p)_t
entry v on aligned element j        ring entry v·tw((3^t)_t)     ct(tw((3^t)_t)·p) = θ(p)
row value                           (M_l z)_row = ct( Σ_j M̂_l[row, j]·w_j )
```

So every claim is read through ct, and θ's reading is one case of it.

**The ring multiplies a witness value only by public elements** (inferred).

```text
commitment          A·w             A public
claims              M̂_l·w           M̂_l public, monomials and tw((3^t)_t)
accumulator term    ρ_{l,a}·w₀      ρ_{l,a} = ê(β_lo)·ω_{l,a}, public (section 3)
fold                c·w             c a public challenge
CCS                 over F_q, on z = G·cf(w)
```

So DR-010's problem stays solved, and `NaiveEmbeddingUnsound` stays the reason it matters (inferred).

**What the extractor gives** (inferred, DR-015's argument with rows on the lane cube).
1. The α tree's zero-check gives NC = 0 at every lane. So every coefficient, lane or digit, is −1, 0 or 1. The norm bound and b = 2 are unchanged, and κ is section 4's.
2. The same zero-check gives F = 0 at every row, so the decoding z̄ = G·cf(w̄₁) satisfies the CCS.
3. The β_lo tree gives the accumulator's equation coefficient by coefficient, through the twist of section 3.
4. The fold, the collisions and the chain are DR-027's. A break is an MSIS solution of norm at most 6Tγ, and the chain's bound stays 16·L·T²·B = 16,777,216 (Lean `V1StackFoldChain`).

### 3. The merged sum-check on the lane cube

Today the rows live on the l_hi position variables, and the 6 coefficient variables index a row's 64 slots. In the hybrid the rows live on all 6 + l_hi variables, as the lanes do.

```text
                X_lo, 6 vars     X_hi, l_hi vars
NC              lane             ring element       unchanged
F               row bits         row bits           was X_hi only
Acc, l ≥ 1      row bits         row bits           was coefficient times row
Acc, l = 0      coefficient      ring element       unchanged
```

Q(X) = eq(X, α)·(NC(w̃₁(X)) + γ·F(X)) + γ²·Acc(X), with
- F(X) = Σ_j c_j ∏_{l ∈ S_j} (M_l G cf(w₁))~(X);
- Acc(X) = Σ_{l ≥ 1, a} ẽ_a(X)·(M_l G cf(ρ_{l,a}·w₀))~(X), plus today's term for the witness claim l = 0;
- ρ_{l,a} = ê(β_lo)·ω_{l,a} ∈ R ⊗ E, where ω is the accumulator's one linear equation (`AccLin`, DR-027 section 5);
- ẽ_a is DR-015's, over the whole carried point r.

**The accumulator's term needs the twist.** A row's value no longer has a coefficient axis, so the accumulator's 64 coefficients are batched inside ct instead of on X_lo. Since ct(ρ·(M̂_l w)_row) = (M_l G cf(ρ·w))_row, the cube sum of Acc is ct(ê(β_lo)·Σ_i ω_i X_i(w₀)), the batched equation (inferred). At r' the verifier reads ẽ_a(r')·ct(ρ_{l,a}·Y'_{0,l}) from the accumulator's new claims.

**What changes** (inferred, unless marked computed).

| item | today, 2^20, κ = 16 | hybrid, 2^21, κ = 17 |
|---|---|---|
| rounds | 26 | 27 |
| a coefficient round | degree 4, sends 4 elements of E | degree 8, sends 8 |
| a position round | degree 8, sends 8 | unchanged |
| carried point r | r'_hi, 20 elements of E | r', 27 |
| matrix readings | θ(Y_l) | ct(Y_l) |
| accumulator reading | K̃_{l,a}(r'_lo)·ẽ_a(r'_hi)·ct(ê(r'_lo)·Y_l) | ẽ_a(r')·ct(ê(β_lo)·ω_{l,a}·Y_l) |
| values and claims, an instance | 6 values, 1 claim of 2 ring elements (DR-027) | unchanged |
| proof, a fold | 5,696 B (computed) | 6,208 B (computed) |
| accumulator | 1,412 field elements (computed) | 1,982 (computed, below) |

DR-027's stacked claim still carries every reading, since a reading through ct is a coefficient functional as θ's is (inferred, from DR-027's section 3).

**The accumulator's multipliers are dense.** Lean's protocol of H2 makes this exact. The accumulator reads matrix claim l + 1 through the whole functional Y ↦ Σ_a ẽ_a(r')·ct(ê(β_lo)·ω_{l+1,a}·Y), whose vector K_l has 64 entries in E (Lean `laneWtK`, `readCf_laneCf_last`). Today's reading is a scalar times ê(r'_lo), since the sum-check runs over the coefficient variables and collapses the functional at r'_lo. So the stacked multiplier G_l of each matrix claim is a full vector in E^64 (Lean `laneCf`, `laneMult`). It depends on the previous multipliers through ω, so it has no shorter form (inferred).
- **The accumulator** holds cm, Ŷ, β, e and u in 1,408 field elements at κ = 17, the point r' in 54, and the multipliers in 520. The multipliers are λ⃗ and μ_0 in 8 and the four vectors K_l in 512. That is 1,982 field elements (computed), not the 1,490 this record first gave (computed then from today's compact multipliers).
- **F′ computes K_l**, four vectors of 64 elements of E from the old multipliers, β and β_lo. H4 sizes those rows (Open, item 3).
- **F′ hashes them.** Each of F′'s two accumulator digests takes 166 permutations in place of 125 (computed). That adds 82 permutations, about 12,800 rows and columns with the accumulator's scaling (inferred, 150 rows a permutation). So section 6's F′ and section 4's segments are low by about 13,800 ring elements (inferred, 12,792 plus F′'s two input accumulators of 492 more each). Every segment still fits 2^21, and a fold takes about 24 ms more at the aligned rate with the tiles (inferred). H4 restates these numbers from Lean's sizes.
- **The proof** does not carry the multipliers, so its 6,208 B stand (computed).

**The square rule** becomes 2^(6 + l_hi) ≥ max(64·elements, rows), in place of rows = positions. While a step has at most 64 rows an element, its elements set l_hi. A segment has at most 5,623,969 rows (computed), far below the 2^27 lanes of a step of 2^21, so every segment's l_hi is 21, set by its elements (computed).

**The knowledge error.** F now depends on X_lo, so the 6 coefficient rounds go from degree 4 to degree 8. The units over E become 65 + 9·l_hi, against 41 + 9·l_hi today (computed). They count γ's 2, α's 6 + l_hi, β_lo's 6, each round's degree and λ⃗'s 3. The units over C stay 4 (DR-027).

| positions | today | hybrid |
|---|---|---|
| 2^18 | 203 units, 2^−120.33 | 227 units, 2^−120.17 |
| 2^20 | 221, 2^−120.21 | 245, 2^−120.06 |
| 2^21 | 230, 2^−120.15 | 254, 2^−120.01 |
| 2^22 | 239, 2^−120.10 | 263, 2^−119.96 |

All computed. The 120-bit target and the binding route's budget of 255 units (Lean `v1_bindThreshold_le`) both hold up to 2^21 positions, and both fail at 2^22.

### 4. The step

One WASM segment is one step, and so is one interleaving segment, Starstream's 8 steps merged. Each step has 2^21 positions, v1's one size in place of DR-028's 2^20.

- **2^21 is the largest size at 120 bits.** The knowledge error is 2^−120.01 at 2^21 and 2^−119.96 at 2^22 (computed, section 3). 2^21 spends 254 of the binding route's 255 units.
- **Module-SIS sets κ = 17.** The key has one ring element a position (inferred). The chain's bound 16,777,216, v1's largest, gives 116.60 bits in ADPS16 quantum on a key of 2^21 ring elements at κ = 16, and 127.20 at κ = 17 (computed, by `msis_cost.py`'s model, which matches the lattice estimator to 0.01 bits on every instance it records, DR-022). At κ = 17 and 2^21 ADPS16 classical gives 140.16 and the default model 166.79 (computed). DR-031's other instances have smaller bounds than the chain's, so the chain's bound sets κ. κ = 16 gives 121.37 bits on today's key of 2^20 (computed). κ = 17 still gives 122.43 bits at 2^22 (computed), so the knowledge error, not Module-SIS, caps the size.
- **A segment fits.** With F′ at κ = 17 and 2^21 included, each segment's ring elements are below (computed).

| segment | DR-029's block at c4285b9 | DR-029's block since H8 (section 5) |
|---|---|---|
| WASM Micro | 1,413,408 | 1,265,777 |
| WASM Small | 1,507,748 | 1,374,521 |
| interleaving, 8 steps merged | 1,224,916 | 1,125,273 |

Each is above 2^20 and below 2^21 (computed). A segment is three parts.
- **The application** is the census's step less its memory step, which is SuperNeo's. At Micro it has 265,494 field values and 2,405,184 bits, at Small 223,030 and 2,020,416 (computed).
- **The memory** is DR-029's block at SuperNeo's shapes (`WasmSize.geometry`). At Micro it holds 967,937 field values at c4285b9 and 852,707 since H8 (Lean census).
- **F′** has 97,077 live columns with its inputs (computed, section 6).

**The 64-step cap holds 64 segments a run** (DR-027), against 8 today (computed). That is above SuperNeo's 30 (computed, DR-029), so DR-029's Open item 4 closes once this record is accepted.

### 5. Products a bit gates, in one row

DR-029's block wrote every product as two squares, which takes 2 columns and 2 rows (Lean `Row.twoSquares`). v1's row already writes a product of two linear forms that is zero, and a row z = x·y·y, in one row with no column (Lean `Row.zeroProduct`, `Row.timesSquare`). Since H8 Lean's compile does both (`zeroCircuit`).
- **A zero product.** A row a·b = 0 with linear a and b is the row a·b·b = 0, which holds over a prime exactly when a·b = 0 (Lean `zeroCircuit_sound`, `zeroCircuit_pre`). The block's bit checks and its rows O3 to O7 are such rows.
- **The gates of O8 and O9.** Each gate a₂ = (1 − pad)·a₀ + pad is written a₂ − pad = a₀·(1 − pad)², one row x·y·y = z. It means the same while pad is a bit, which row O1 checks (Lean `gate_sq`, `gatedRows_iff`).

| DR-029's block at Micro | at c4285b9 | since H8 |
|---|---|---|
| field values | 967,937 | 852,707 |
| ring elements in the hybrid | 1,016,239 | 868,608 |
| columns today | 3,931,210 | 1,819,130 |
| rows | 3,975,979 | 1,863,899 |

All Lean census. H8 removes 1,056,040 products at Micro (computed). The first test plan's block falls from 9,390 columns and 9,374 rows to 8,382 and 8,366 (Lean `MemoryFirstPlan`). In the hybrid H8 takes the Enzo-like transaction from 8.40 to 9.02 s down to 7.49 to 8.01 s with the tiles (computed).

### 6. F′

F′ verifies the step and reads claims only. The layout reaches it only through the public columns. F′ verifies one shape, so Lean regenerates it for the new final check, the new rounds and κ = 17. Each count below is computed from Lean's size formulas at κ = 17 and 2^21, except the last two rows.

| change in F′ | rows |
|---|---|
| the 6 coefficient rounds absorb 8 elements of E, not 4, so 6 more permutations | +900 |
| the round chain over those 24 more elements | +144 |
| the e_a tables over the full point | +144 |
| the public term over the full point, at F′'s 8 public cells | +288 |
| the carried point, 6 coordinates longer, so 1 more permutation in each of 2 digests | +300 |
| the accumulator's scaling over those 12 field elements | +12 |
| matrix readings through ct in place of θ, both linear forms | 0 (inferred) |
| the accumulator's reading from ê(β_lo)·ω in place of K̃(r'_lo) | ±3,000 (guess) |

So F′ gains 1,788 columns and as many rows (computed) ±3,000 (guess), and 8 Poseidon2 permutations a fold (computed). At κ = 17 and 2^21 F′ then has 93,731 columns by 93,802 rows, against 91,943 by 92,014 without the hybrid (computed). Its live columns with its inputs, two accumulators and 366 more, are 97,077 (computed). That form of the inputs gives Lean's columns at κ = 18 and at κ = 16 (inferred). The script reimplements Lean's size formulas. They give `StackFPrimeSized`'s 94,077 by 94,148 at κ = 18, and DR-031's 88,491 by 88,562 at κ = 16.

**Lean's sizes since H4.** F′ has 106,943 columns by 107,014 rows at κ = 17 and 2^21 (Lean `laneFPrime_v1_sized`), and its inputs 3,879 columns (Lean `laneInSlot_width_v1`). A block's first own column is 110,831 (Lean `v1_laneFirstColumn`), 13,754 above the 97,077 live columns below (computed), close to section 3's 13,800 (inferred). The step takes 182 Poseidon2 calls (Lean `laneStepCalls_v1`), each accumulator digest 166 (Lean `laneDigestSize`, 24,900 rows), and the verifier 54,552 columns by 54,606 rows (Lean `laneVerifierCols`). The multipliers K′ take 7,772 rows (Lean `laneWtKFC_v1_sized`), two products in R_q for each of the 8 matrix weights, ẽ over the 27 coordinates and 256 sums of two products in E. Section 6's 93,731 columns and section 3's 12,792 for the larger digests make 106,523 (computed). Lean's 106,943 is 420 more, inside the table's ±3,000 (guess). With F′'s 110,831 columns each segment of section 4 holds 13,754 more ring elements, still below 2^21 (computed).

### 7. What does not change

The fold (DR-001 at degree 1 on DR-027's 2 stacked rows), DR-027's stacked claims, the challenge set [−2, 2]^64, q = 2^64 − 59, the ring X^64 + 1, b = 2, T = 128 and the chain's bound. The commitment's kernel does not change either, since a packed block and an aligned element are both 64 ternary coefficients.

## Cost

**H0.** H0 timed the hybrid's new kernels on 2026-11-20 in a scratch crate on b1e5b00's arithmetic, not committed. Each kernel's output was asserted equal to a slow reference. It ran on the owner's Mac mini, an Apple M5 Pro, at 18 threads, in three sets of 7 reps. Set c, at a 1-minute load of 2.5 to 4.1 with the Lima VM at 1 to 2 cores, gives the rates below (measured). A packed block came to 3.33 µs at b1e5b00, under H0's bar of 6 µs (computed from measured kernels).

**H6's kernels** (read, `crates/protogalattice/src/lane/claims.rs` and `crates/pgl-arith/src/rq.rs`, at 6037734). H6 computes the twisted copies as CRT products, not as the limb convolutions H0 timed. A copy of a packed element is one product of a public ring element with the witness element, modulo the two factors X^32 ± r of X^64 + 1, each half by two levels of Karatsuba. That is the commitment's kernel. An aligned element takes no copy. Its reading is one dot product in E against a public vector, the twist of the public factor times the element's digit pattern. On v1's layout every element is aligned, so a fold of v1 computes no twisted copy (`crates/DESIGN.md`, H6c and H6f). The block claims are CRT products summed unreduced in tiles, as planned. The model below keeps H0's rates for a packed block.

**The model.** A fold costs

```text
T = 0.10 s + c_aligned·aligned elements + c_block·packed blocks + 25.2 ns·rows + e·entries
```

- **The fixed part** is 0.10 s a fold (DR-029, computed from the medians of two folds).
- **An aligned element** is today's 2.2 µs a live column (computed from profiles at b1e5b00) plus 0.031 µs for its 8 twisted readings (measured).
- **A packed block** is the same ring work less the per-column claim scales, plus 16 claim products and 16 twisted copies (computed from measured kernels).
- **A row** costs 25.2 ns in the coefficient rounds and their binds, on every row (measured). **An entry** costs 0.74 ns when its columns are local and 3.98 ns when they are uniform (measured).
- **κ scales the commitment's measured parts**, the key by (κ + 1)/19 and the products by 2κ/36, as H0 split them. Unblinded, both scale by κ/18. Against κ = 18, κ = 16 saves 177 ns a ring element at b1e5b00, 134 with the tiles and 94 unblinded, and κ = 17 saves 89, 67 and 47 (computed).
- **The counts** are section 4's three parts. The low bound takes every memory slot read-only with local entries, and the high bound none with uniform entries. Lean's block has no read-only slots, so only the application's rows and entries move between the bounds.
- **At κ = 18** the model gives H0's own figures on the census's whole steps, for example 5.07 to 5.54 s for the Enzo-like transaction with the tiles (computed).

**A fold, in seconds** (computed). The hybrid rows are at κ = 17 and 2^21 with the block since H8. "Today" is DR-010's encoding at κ = 16 and 2^20 with DR-029's block at c4285b9, the interleaving as 8 folds, at the same kernels.

| | b1e5b00's kernels | the tiles, today's tree | the tiles, unblinded, the owner's open decision |
|---|---|---|---|
| WASM Micro segment | 3.05 to 3.25 | 2.50 to 2.70 | 2.04 to 2.24 |
| WASM Small segment | 3.27 to 3.47 | 2.68 to 2.88 | 2.18 to 2.38 |
| interleaving segment, 8 steps merged | 2.62 to 2.75 | 2.14 to 2.26 | 1.73 to 1.86 |
| end-to-end test, 2 Micro and the interleaving | 8.72 to 9.24 | 7.13 to 7.66 | 5.82 to 6.34 |
| Enzo-like, 2 Small and the interleaving | 9.17 to 9.69 | 7.49 to 8.01 | 6.10 to 6.62 |
| Enzo-like, with the block at c4285b9 | 10.25 to 10.87 | 8.40 to 9.02 | 6.88 to 7.49 |
| today, a Micro segment in 8 steps | 15.64 | 12.65 | 10.16 |
| today, the end-to-end test | 41.74 | 33.82 | 27.22 |
| today, Enzo-like | 42.28 | 34.25 | 27.56 |

Enzo's run on SuperNeo took 9.4 to 12.3 s of proving with no fold inside it (reported). With the tiles the hybrid folds the Enzo-like transaction 4.3 to 4.6 times faster than today (computed).

**Where a Micro segment's fold goes**, with the tiles at the low bound (computed).

```text
aligned elements    1,212,247 × 1.71 µs     2.078 s    83%
packed blocks          53,530 × 2.67 µs     0.143 s
rows                5,409,569 × 25.2 ns     0.137 s
fixed                                       0.100 s
entries                55.7 M × 0.74 ns     0.041 s
```

The field values are the fold. DR-029's memory block holds 852,707 of them, 1.462 s of the fold (computed).

**How far to trust the model.**
- **Whole folds.** With the same rates, today's model gives a full step's fold 2.41 s at b1e5b00 and 1.93 s with the tiles, against 2.53 s and 2.04 s measured (DR-029). The model runs 0.95 of the measured time in both (computed).
- **Rows.** H0's sum-check code took 0.086 s for today's position rounds, against 0.055 s in our profile (measured), so its row rate is likely high (inferred).
- **κ scaling against DR-031's runs.** DR-031 timed κ = 18 against κ = 16 with the tiles, the same block on both sides, in five alternated pairs at loads of 3.2 to 17.7 (measured). The scaling predicts a bits fold 0.150 s shorter and a toy fold 0.023 s shorter, with F′'s 5,842 fewer columns, 91,681 live columns against 97,523 (Lean). DR-031's medians fell by 0.114 s and 0.024 s, and the four pairs DR-031 keeps by 0.060 to 0.186 s and 0.021 to 0.030 s (measured). Both predictions lie inside those ranges, so the scaling and the runs agree. The bits fold's median alone implies 100 ns saved a ring element at κ = 16, not 134. At that share of κ = 17's saving the Enzo-like transaction folds 0.07 s slower than the table says (computed).
- **The memory block's entries.** The Lean census counts each product's terms with repeats, and gives the permutation 63 entries a column as for F′ (inferred). So its entries are an upper bound.
- **The application.** Its counts are S4's transliterations of SuperNeo's circuits. None of it is in Lean yet.
- **F′'s accumulator.** Its ±3,000 rows (guess) are not in the counts. At the aligned rate they cost about 5 ms a fold (inferred).
- **Not in the model.** Witness building, and anything outside a fold.

## The plan

Each unit ends in a check. DR-010's one-element encoding is replaced, not kept beside the new one (the owner's rule).

| unit | content | check at the end |
|---|---|---|
| H0 | Done on 2026-11-20. The new kernels, prototyped and timed | a packed block at or under 6 µs. It is 3.33 µs (computed) |
| H1 | Done on 2026-11-21. This record, `hybrid_costs.py` and the Lean census | the script passes, and the owner accepts. Accepted on 2026-11-21 |
| H2 | Done on 2026-11-22, in `formal/ProtogaLattice/Spec/Folding/Lane/` and the targets of `tests/V1/LaneStep.lean` and `tests/V1/LaneRun.lean`. Lean's protocol, with the decoding by a layout, claims with ring entries, the merged front end on the lane cube, the twist's identity, the stacked step, the chain and the knowledge errors, at 2^21 and κ = 17. DR-027's step stays until H3 and H4 move the executable layer and F′, then it is deleted | the targets build on the three standard axioms, with non-vacuity examples at v1 |
| H3 | Done on 2026-11-22, in `formal/ProtogaLattice/Implementation/Folding/Lane/Computation/`, the emitters `Implementation/Export/Vectors/LaneFsVectors.lean`, `LaneRunVectors.lean` and `LaneGoldenVectors.lean`, and the targets of `tests/Exec/ExecLane.lean`. Lean's executable layer, with the layout, its encoding and decoding, the claims, the prover's tables, the verifier, the final check, Fiat–Shamir and the run. A row is its cells applied to one ring value a column, which a theorem proves equal to the row of ring entries. The vectors are `vectors/lane_fs/`, `lane_run/` and `lane_golden/poseidon2/`. The stacked families stay until H6 | the Exec agreement theorems pass, and the vectors are identical over two runs |
| H4 | Done on 2026-11-22, in `formal/ProtogaLattice/Exec/Circuit/Lane*.lean`, `Exec/IVC/Lane*.lean`, the emitter `Implementation/Export/Circuits/LanePackageVectors.lean` and the targets of `tests/Exec/ExecLaneCircuit.lean` and `tests/Exec/ExecLaneFPrime.lean`. F′ regenerated in Lean for the new final check, shape and rank, with the verifier on the lane cube, the IVC over the lane step, knowledge soundness and completeness at v1, and its package `vectors/lane_package/`. The CCS has 2^27 rows and 2^17 columns there, and every column but the constant one sits on its own ring element in 41 digits | size theorems in the form of `StackFPrimeSized`, and the golden run |
| H5 | Done on 2026-11-22. The independent checkers of H3's families, `vectors/lane_fs_check.py`, `vectors/lane_run_check.py` and `vectors/lane_golden_check.py`. Each takes `--mutate` and `--self-test`. Every run in `lane_run/` has degree 2, so its rounds already have 2b = 4 elements, and there the sizes at 2^21 catch the degree-4 mutation (computed: a proof of 5,824 bytes against 6,208) | they pass, and each fails on four planted mutations, θ in place of ct, a lane off by one, the twist dropped and the coefficient rounds at degree 4 |
| H6 | Done on 2026-11-22, in `crates/protogalattice/src/lane/` and `crates/protogalattice/src/lane_ivc/`. Rust, with the layout and encoding, block claims as CRT products in tiles, twisted copies as CRT products too (Cost, H6's kernels), the sum-check on the lane cube, the verifier and the new package, and the θ-only path deleted. H6a is the verifier (ab8e32b). H6b is the prover (be45863). H6c is the IVC (e6fd7ee) and the fold's cost (ddbdb36). H6d is the compressed final proof in Lean (2135f80) and in Rust (3ea73e7), the documents (d3e3426) and the fuzz targets (48aaa59). The kernels' Lean identities are aef98f0. H6e made v1 the lane cube and deleted the θ-only path (0e51b56), then moved the paper's checks and errata (6037734). H6f put the per-circuit layout behind a feature and moved dudect to the lane kernels (00b523b) | vectors byte-identical, dudect on the new kernels, a full step with a packed fill. The vectors are byte-identical and the packed fill proves. dudect ran only as a smoke check (Open, item 1) |
| H7 | Starstream's glue. The converter emits the layout from its bit rows, makes one step per WASM segment and per interleaving segment, and keeps the S-boxes native. H7a and H7b1 are done, on 2026-11-22. H7a exported Starstream's segments from SuperNeo's prover, with the patches in `crates/pgl-starstream/export/`. H7b1 is a prototype converter. It proves a Small WASM segment and an interleaving segment on the lane IVC, with no memory and outside Lean's theorems (8325b1e, cf79cb5). H7b2 is done, on 2026-11-22. It adds the layout's words in `pgl/pp` and the theorems for a per-circuit layout (dfbdb5c), and DR-029's memory block at Small geometry joined to the segment's rows, in Lean and in Rust (2161e56, 7e49f7b, 31a9573, 05d5300, 82fbc19, 016cc88), and F′ alone the same at every ℓz, so blocks at ℓz 19 to 23 are inside Lean's theorems (4a19cdb). With that block the Small WASM segment proves as one step. H7c is done, on 2026-11-22. Lean emitted DR-029's block at the interleaving geometry, one Nebula step, and the interleaving segment's 8 Nebula steps prove as one run of 8 steps on it. DR-033's item 7 later merged the 8 steps into one block, one fold. F1 is done, on 2026-11-23. It proves the create transaction's three segments, Coord(1) and Utxo(0) on one Small circuit and the interleaving, and compresses the three runs in one argument. Its verifier makes Starstream's checks across the runs. The runs link through one value. Each WASM run's final trace commitment enters the commitment of the ledger's statement, which the interleaving's final state carries. These checks are the application's and stay in Rust. Every run of the ledger test's two transactions is one segment. F2 is done, on 2026-11-23. A run of several segments proves as that many steps of its IVC, in order. Each segment's output state is the next one's input state, and the run's claim counts its segments. The export hook writes every segment of every run. No run of Starstream's own test transactions is longer than a segment, so the hook's patch adds one. Its script calls a counter UTXO 36 times in a loop. Coord(1) and Utxo(0) then run three Small segments each and the interleaving two. A segment swapped, a segment dropped and a carry changed between segments are each refused by the memory block's check of the step's input state. A run with its last segment dropped proves, and the argument accepts it. Starstream's checks refuse it, since its final state is not terminal or not a finished transaction. Lean needed no new statement. F3 is done, on 2026-11-23. Starstream gives a run the first of its four WASM sizes whose limits hold its program and its run. A UTXO or a second script takes a program past Micro's 8 host events, so a Micro program is one script that leaves no UTXO. The hook's patch adds three programs. A script that counts in a loop runs three Micro segments. Two programs hold code that does not run, past Small's and then Medium's program counter, so they are Medium and Large. The Micro run proves as the Small runs do, on Lean's Micro block, and its transaction proves whole. Lean's blocks of a Medium segment, 2 Nebula steps, and of a Large one, 4, take 768,702 and 1,475,330 ring elements with F′ and the rows, past v1's 2^19, and Large's memory block alone takes 850,739 (computed). So neither proves, and the key did not change. Lean's 120-bit bounds hold for all four sizes. F3b is done, on 2026-11-23. Medium and Large prove on the same key, one Nebula step an IVC step, as the interleaving did before DR-033's item 7. Lean's block of one step takes 416,900 ring elements at Medium and 417,655 at Large with F′ and the rows (computed). Lean needed no new statement, since its theorems hold for a block of any number of steps and the run's claim counts the steps against the segments. Inside a segment, its steps swapped, a carry changed between them and a step dropped are each refused by the memory block's check of the step's input state. Both transactions prove whole | a Micro segment proves, verifies and is timed. H7b1 timed a Small segment instead (`crates/DESIGN.md`, H7b1). H7b2 proved, verified and timed the Small segment with DR-029's memory block (`crates/DESIGN.md`, H7b2 U7). H7c proved, verified and timed the interleaving segment with it in 8 steps (`crates/DESIGN.md`, H7c). Its 8 folds took 3.45 to 3.55 s and the run 3.78 to 3.91 s, against Starstream's 3.06 s (measured). F1 proved, compressed and verified the create transaction three times (`crates/DESIGN.md`, F1). Its three steps took 0.60 to 0.67 s and the compression 5.3 to 6.7 s, for a proof of 132,114 bytes that verifies in 0.23 to 0.24 s. Starstream's proving took 4.65 and 4.67 s and its compression 10.3 and 16.8 s, for 349,139 bytes verified in 57 to 59 ms (measured the same day). F2 proved, compressed and verified the counter transaction three times (`crates/DESIGN.md`, F2). Its 8 steps took 6.55 to 6.90 s and the compression 10.7 to 13.1 s, for a proof of 195,675 bytes that verifies in 0.47 to 0.61 s. Starstream's proving took 11.85 and 13.18 s and its compression 12.15 and 17.31 s, for 349,229 bytes verified in 55 and 58 ms (measured the same day). F3 proved, compressed and verified the Micro transaction three times (`crates/DESIGN.md`, F3). Its 4 steps took 2.88 to 2.93 s and the compression 5.0 to 5.2 s, for a proof of 135,538 bytes that verifies in 0.21 to 0.22 s. Starstream's proving took 5.75 and 5.70 s and its compression 7.51 and 6.61 s, for 232,821 bytes verified in 33 and 34 ms (measured the same day). F3b proved, compressed and verified the Medium and Large transactions three times each (`crates/DESIGN.md`, F3b). Medium's 3 steps took 1.55 s and the compression 5.2 s at loads up to 5.0, and 3.05 to 3.08 s and 9.9 to 12.4 s in two runs that reached loads of 12.1 and 12.8. Its proof of 135,544 bytes verifies in 0.22 to 0.63 s. Large's 5 steps took 4.10 to 4.56 s and the compression 5.3 to 6.9 s, for 135,617 bytes verified in 0.22 to 0.24 s. Starstream's proving took 4.44 and 4.67 s at Medium and 7.05 and 7.18 s at Large, its compression 5.98 to 6.73 s, for 232,901 and 232,828 bytes verified in 33 and 34 ms (measured by F3 the same day) |
| H8 | Done on 2026-11-21. Section 5 in Lean. DR-029's block writes the products a bit gates in one row, with its refinement and package. It needs none of H2 to H7 | the block's size theorems, `memory_package_check.py` and the golden steps. The census agrees with Lean's sizes on the first plan |

**The Lean to restate and reprove** (read for names, guess for sizes).

| piece | names | lines, guess |
|---|---|---|
| decoding and fresh relation | `decodeCoeff`, `ringValCoeff`, `exists_encodeCoeff`, `CCSFreshRelCoeff`, `exists_ccsFreshCoeff`, `claimValCoeff` | 300 |
| claims and the accumulator | `claimLVal`, `accPolyL`, `cubeSum_accPolyL_sub_vAccL`, `PointAccInst`, `PointAccRel`, `AccLin`, `StackAccInst`, `stackRow` | 700 to 900 |
| merged front end | `mergedQL`, `mergedDeg`, `mergedFinalL`, `eval_mergedQL_of_exact`, `cubeSum_mergedQL_of_valid`, `merged_completeL`, `merged_sound_treeL`, `mergedValidL_of_identities`, `merged_sound_tree_freshL` | 800 to 1,200 |
| stacked step | `mergedRead`, `mergedCf`, `accWt`, `finalV`, `mergedFinalL_eq_finalV`, `stack_sound_tree`, `stack_step_tree_extract`, `stack_step_complete`, `StackPathIndependence` | 500 to 800 |
| v1's numbers, at 2^21 and κ = 17 | `V1StackKnowledgeErrors`, `V1StackBindArithmetic`, `V1StackSizes`, `V1StackProofLen`, `V1StackAccDigest`, `StackChainExtraction`, `V1StackStepNonVacuous` | 300 |
| executable layer | `thetaC`, `encodeC`, `claimValC`, `SatCIff`, `EncodeDecode`, `StackDecideIff`, `MergedCoeffRounds`, `MergedClaimsByColumn`, `MergedBindLinear`, `MergedPositionRound`, `MergedRangeBound`, `StackRunClaims` | 2,000 to 3,000 |
| F′ | `ExecStackVerifier`, `ExecStackFinal`, `ExecStackWeights`, `StackFPrimeSized`, `StackFPrimeV1`, the package | 1,500 to 2,500 |
| new | the twist's batching identity on the lane cube, the block claims equal to the specification, a well-formed layout | 800 |
| H8 | `Row.bit`, `Row.zeroProduct` and `Row.timesSquare` in the memory block's compile, `Implementation.Nebula.Circuit.MemorySize`, the block's refinement | 300 to 600 |

That is about 7,300 to 10,600 lines (guess). The rest holds as it is (inferred, read by name). It includes `sumcheck_sound_tree_at`, `eq_zero_of_zeroCheck_tree`, `eq_zero_of_batch`, `NCSound`, `freshNC_iff`, `RingTwist`, `negaRingTwist`, `readCf`, `ctR_stackClaim`, `card_stack_zeros_le`, `eq_of_stack_tree`, `rowFold_sound_tree`, `HFoldSound`, `eq_zero_of_pow_seed`, `rewindCollision`, `aff_collision_spec`, `stackCollision_spec`, `StackChainNodes`, `V1StackFoldChain`, `Spec.CCS.Linearization.Linearize`, `Int.exists_balancedDigits`, `RqCCrtProduct` and `MergedNextWitness`.

## Open

1. **Constant time of the new kernels.** Each is branch-free on secrets by construction, with DIT on (read, H0's crate). No one read the release assembly or ran dudect. SuperNeo's form loops over a witness's nonzero lanes, so its time depends on the witness (read, `crates/neo-reductions/src/superneo_eval/digit.rs`, lines 32 to 45). Since H6f an ignored dudect test times the lane prover's kernels on secret words (`crates/DESIGN.md`, H6f). It has run only as two smoke checks on a loaded machine, at a 1-minute load of 2.7 to 3.0 (measured). Neither result means anything there. The full run, about 6.2 minutes after its build (computed), is pending on a quiet machine. No one has read the lane kernels' release assembly.
2. **Prover memory, witness building and compression at the new shape.** A step's tables cover 2^27 lanes, and its key 2^21 ring elements at κ = 17. DR-031's transaction example at 2^20 and κ = 16 held 20.3 GB on the client (measured). None of the three had been measured at the new shape when this record was written. H6d measured them on 2026-11-22, once, on the Apple M5 Pro (`crates/DESIGN.md`, H6d). The transaction example's client took 99.8 s at a peak footprint of 57.4 GB and a maximum resident set of 40.4 GB, at a 1-minute load of 5.9 to 14.5. Compression alone took 15.0 to 16.2 s a run. At DR-031's shape the client's maximum resident set was 20.3 GB, and one run's compression took 7.39 s in the compressed final proof's test (measured 2026-11-20, DR-031 and the root README at 56ecb8e).
3. **F′'s accumulator rows.** Closed by H4. F′ computes the next K_l in 7,772 rows (Lean `laneWtKFC_v1_sized`), and F′ has 106,943 columns by 107,014 rows (Lean `laneFPrime_v1_sized`, section 6).
4. **Merging Nebula's steps.** One step a segment assumes that Nebula's steps concatenate into one of ours as they are (inferred).
5. **How SuperNeo checks an accumulator's claims.** It weights the matrix rows by a vector in K^64 (read, `crates/neo-reductions/src/superneo_eval.rs`, line 1159). This record read that only in outline.
6. **Range-checked words.** A 32-bit word fits 21 digits, so the layout's rule puts it in 21 lanes. The census does not separate such words from other field values, so the cost table keeps every field value aligned.
7. **`pgl/pp` and the layout.** Closed by H7b2 (dfbdb5c). The decoding depends on the layout. H4 keeps DR-011's digest over the seed, κ, the key's 2^21 ring elements and the CCS (Lean `pp_laneFprimeIVC`). v1's layout is one rule of the CCS's column count, every column but the constant one on its own ring element in 41 digits, and the CCS's words hold that count, so the digest fixes v1's layout. H7's layout from the converter's bit rows is chosen per circuit. Since H7b2 the digest absorbs the layout's words after the CCS, its head and then one word a column, 0 on a lane and 1 on an element (Lean `spanWords`, `ppDigest_binds`). So it fixes a per-circuit layout too.
8. **The speed against Starstream on this machine, for the owner.** Starstream's own proof of the create transaction ran on the Apple M5 Pro on 2026-11-22, at a 1-minute load of 13.7, with SuperNeo's memory step (H7a, measured, the first of two runs). Proving took 5.28 s, 1.27 s and 0.96 s for the two WASM segments and 3.06 s for the interleaving. Compression took 17.2 s, the proof is 349,139 bytes and it verifies in 57 ms. The second run, with its circuits reused, proved them in 1.05 s, 1.00 s and 2.89 s and verified in 57 ms (measured, H7a's baseline.log). This record's model gives 7.49 to 8.01 s of folding for the Enzo-like transaction, 2 Small WASM segments and the interleaving, with the tiles (computed, Cost). H7b2's plan gives 2.72 to 2.90 s for one fold of a Small WASM segment with DR-029's memory block (computed from this record's rates). The same rates give H7b1's Small segment without memory 0.88 s. Its fold took 0.81 s, a step of 0.976 s with a fold less one of 0.166 s without (measured, `crates/DESIGN.md`, H7b1). H7b2 proved that Small segment, Utxo(0), with DR-029's memory block as one step, twice on 2026-11-22, at 1-minute loads of 2.5 to 4.0 and 3.8 to 7.9 (measured, `crates/DESIGN.md`, H7b2 U7). The fold took 2.82 and 2.73 s, with the witness's export, against the plan's 2.72 to 2.90 s (computed). A third run at a load of 3.7 took 3.11 s. The step without its fold took 0.31 s. The setup took 31.1 and 34.9 s and the verification 2.24 and 2.13 s. The peak memory footprint was 14.5 and 13.9 GB. The final proof is 718,966,389 bytes uncompressed. Starstream proved the same segment in 0.96 s and the other Small segment, Coord(1), in 1.27 s, at a load of 13.7. H7c proved the interleaving segment with DR-029's memory block as a run of 8 steps, one for each Nebula step, four times on 2026-11-22, at 1-minute loads of 2.9 to 6.1 (measured, `crates/DESIGN.md`, H7c). Its 8 folds took 3.45 to 3.55 s, each 0.43 to 0.46 s. The run took 3.78 to 3.91 s from its first step to its final proof, against Starstream's 3.06 s for the same segment and 2.89 s with its circuits reused. The setup took 5.1 to 5.3 s and the verification 0.42 to 0.44 s. The peak memory footprint was 2.99 GB. The final proof is 123,297,909 bytes uncompressed. Lean's block is one Nebula step, so the run folds 8 times. A block of the 8 steps merged would hold F′'s 110,831 ring elements, the census's 8 × 107,016 for the memory and 8 × 21,803 for the application, 1,141,383 of 2^21 (computed). So it fits. Its one fold would take 2.06 to 2.19 s, the measured fold and 7 more steps at this record's rates (computed). On the one-step block those rates give 0.53 to 0.57 s against the measured 0.43 to 0.46 s, so they may run high (inferred). Lean has no such block yet, and whether to build it is the owner's call. On 2026-11-23 both runs' final proofs were compressed under v1's prover key and verified under v1's pinned key, as a node verifies them, three times each (measured, crates/DESIGN.md, the two segments compressed). The runs now take the pinned key's seed. For Small the compression took 14.2 to 15.1 s at 1-minute loads of 8.8 to 11.4, the compressed proof is 117,531 bytes, and it verifies in 0.91 to 0.93 s. For interleaving the compression took 11.9 to 17.7 s at loads of 8.6 to 13.1, the compressed proof is 117,466 bytes, and it verifies in 0.10 to 0.13 s. The run of 17.7 s swapped 18.5 GB of the machine's pages out, while another user's virtual machine held 28 to 35 GB. The other runs swapped nothing. The compression key took 4.8 to 8.9 s, once a process. The peak memory footprint was 41.0 GB for Small and 38.3 to 39.3 GB for interleaving. So our proving and compression take 2.77 to 2.92 s and 14.2 to 15.1 s for Small, 17.0 to 18.0 s in all, and 3.66 to 3.95 s and 11.9 to 17.7 s for interleaving, 15.6 to 21.6 s in all (computed from the measured phases). Starstream's take 0.96 to 1.00 s and 6.20 to 6.98 s for Small, 7.16 to 7.98 s in all, and 2.89 to 3.06 s and 2.05 to 2.39 s for interleaving, 4.94 to 5.45 s in all, with proofs of about 116 KB each (measured on this machine at SuperNeo e57744b, the sums computed). Our compression took about the same time for both segments, since it commits and opens a witness of 2^21 blocks whatever the segment fills (inferred). Our compressed verification grows with the joined CCS, 55.2 million cells for Small against 4.2 million for interleaving (inferred). This record compared against SuperNeo's 9.4 to 12.3 s for Enzo's run, reported from another machine (DR-029). Later on 2026-11-23 unit H10a made the compression's prover and verifier faster without changing a proof byte, three runs each at 1-minute loads of 2.3 to 9.9 (measured, crates/DESIGN.md, H10a). For Small the compression took 12.8 to 14.0 s against 14.9 to 17.8 s the same day before it, and the compressed proof verifies in 0.12 to 0.14 s against 0.91 to 1.04 s. For interleaving the compression took 11.2 to 12.9 s against 12.5 to 12.7 s, and the proof verifies in 0.04 to 0.05 s against 0.11 to 0.13 s. Starstream's compression takes 6.20 to 6.98 s for Small and 2.05 to 2.39 s for interleaving, and it verifies the whole transaction in 57 ms (measured). So our compression takes 1.8 to 2.3 times Starstream's for Small and 4.7 to 6.3 times for interleaving (computed). H10's plan holds further changes, some of them to the compressed protocol. The owner decides what these numbers mean for the goal.

## What the owner decides

1. Accepted on 2026-11-21. It sets the layout with w* = 36, the relation, the lane cube, one step a segment, steps of 2^21 positions and κ = 17.
2. The blinding, separately. The third column of the cost table prices the step without it.
3. The speed against Starstream (Open, item 8).
