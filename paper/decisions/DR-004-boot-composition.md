# DR-004: a range proof on PGL-Boot's digits, so that extraction composes across boots

Status: **Superseded by DR-020**, 2026-11-10, as the way to lift the 64-fold cap. DR-020's refresh fold, SuperNeo's, meets DR-012's 120-bit target with an error of `2^−120.60` at `2^23`, where this record's sub-digit range proofs give `2^−117.78`, and its chain needs MSIS at 145,880,448 ≈ `2^27.12`, against this record's `2^30.60`. The Lean results below stay, at the boot's profile `Params.v1Boot`, and v1 does not use them. DR-020's unit 9 deleted the boot's Rust stub, `crates/protogalattice/src/boot.rs`. Before that: **Deferred**, 2026-10-21, by the user: v1 has no boot (DR-002), so this repair waits until the boot is added back. **Parked** 2026-10-24: the boot's test vectors (`vectors/boot/`) and their emitter are removed, since its parameters are to be chosen again (see Consequences) and vectors at rejected parameters would only be regenerated. The Lean proofs stay; they are parametric. Accepted for v1 earlier on 2026-10-21, proposed 2026-10-20. Its Lean results stay, at the boot's profile `Params.v1Boot`, which follows v1's ring (DR-012), with `T = 336`, `κ = 29` and `N = 42` since 2026-10-27. **Amended** 2026-10-27: at `T = 336` the old base fails the checks, so this record's rule gives the base 736 (was 712). At that profile the boot's MSIS meets DR-012's 120-bit target, and its sub-digit range proofs miss it (see Consequences). **Amended by DR-015**, 2026-10-28: v1's accumulator carries its point `r` and the claims `Y` at it, so the boot's interface changes when it comes back (see Consequences). `Params.v1Boot` keeps DR-010's step, with the fold's degree 24 and its size formulas, so every figure below is unchanged. Not confirmed with the paper's authors. Lean proves both directions: extraction across any number of repaired boots (`formal/tests/V1/Chain.lean`) and completeness of every repaired schedule (`formal/tests/V1/Repaired.lean`). **Amended by DR-022**, 2026-11-13: `Params.v1Boot` follows DR-022's ring, with `q = 2^64 − 59`, `T = 128`, κ = 18 and `N = 64`, and this record's rule gives it the base 304 with `B_s = 25` and `B_d = 12` (`V1BootProfile`, `V1RepairedProfile`, `V1BaseChoice`). The figures below are at DR-012's profile. At DR-022's, the repaired chain needs MSIS at 112,123,904 ≈ `2^26.74` (`V1ChainInstance`), against DR-020's 41,942,016 ≈ `2^25.32` (`V1BoundedChain`). Without the repair one boot needs about `2^52.56`, and two or more need `q/2` (`V1ChainThreshold`). The repair grows the 64-fold cycle from 1,328,128 to 1,469,568 bytes (`V1RepairedSizes`). A sub-digit's Π_NC has an error between `2^−119` and `2^−118` (`V1DigitKnowledge`), against the refresh's `2^−120.61` at `2^23` (computed, `refresh_security.py`). **Amended by DR-024**, 2026-11-14: with 14 refresh children DR-020's chain needs MSIS at 25,164,800 ≈ `2^24.58` (Lean `V1BoundedChain`), and the refresh's error is `2^−120.62` at `2^23` (computed, `refresh_security.py`). **Amended by DR-026**, 2026-11-14: v1's largest size is `2^22`, where the refresh's error is `2^−120.03` (computed, `refresh_security.py`). At `2^23` its 259 units are above `2^−120` (Lean `V1RefreshErrors`). The deferred boot's profile takes v1's 8 claim rows of the matrices and `m = 2^22`, so its sizes move and its bounds do not: the fold sends 28 ring elements (Lean `V1BootNumbers`), and the repair grows the 64-fold cycle from 1,531,904 to 1,673,728 bytes (Lean `V1RepairedSizes`). A sub-digit's Π_NC error stays between `2^−119` and `2^−118` (Lean `V1DigitKnowledge`).

**Amended by DR-020**, 2026-11-10. The boot's last vectors, `vectors/rq/digits.json` and `vectors/range/nc_digit.json`, are deleted with their emitter, their checker and the ignored Rust test `crates/protogalattice/src/tests/boot.rs`. The boot's Lean analysis stays, since the errata cite it (`formal/tests/V1/Chain.lean`, `formal/tests/V1/Repaired.lean`, `formal/ProtogaLattice/Implementation/Folding/Boot/Computation/` and `formal/ProtogaLattice/Proofs/Folding/Boot/`).

The record marks where its claims come from. "Read" means the paper or a cited work says it. "Lean" means a target in `formal/tests/V1/Chain.lean` proves it. "Computed" means a number that a Lean target proves as a natural-number fact. "Inferred" means this record derives it and Lean does not check it.

## Problem

The paper claims that PGL-Boot makes folding composable to unbounded depth for IVC (lines 20, 94, 106–107, 142 and 515, and Table 2 at line 130). It states no IVC theorem and gives no argument for the claim (read).

Knowledge soundness of a run is argued backwards from the final accumulator. The extractor of a step needs an accepted output witness at every challenge of its grid, and on each branch that witness is what the extraction of the later steps returned. So the relation a step's extractor returns must be the relation the previous step's extractor accepts. Nova and HyperNova use one relation on both sides, and Kothapalli and Parno's composition theorem for reductions of knowledge needs the middle relations to match (read, through S1's literature check). HyperNova's IVC proof assumes a constant number of steps (line 1884 of `docs/HyperNova.pdf.md`, read).

The paper's relations do not match (read):

- Theorem 2 (lines 509–511) and Corollary 1 (lines 366–374) extract from outputs in `Ξ^acc_{γ',1}`, with slack 1.
- Section 5.3 (lines 517–521) and Theorem 3 (lines 719–725) return PGL-Boot's input only in `Ξ^acc_{γ_ext,(2T)^{k'}}`. Its slack is a product of challenge differences, and `γ_ext = (k'−1) γ (2T)^{k'} (2γ')` is far above `γ'`.

Lean measures the gap:

- From relaxed outputs, the v1 step keeps the slack of its main branch and adds `kTϱB` to the bound (`RelStepSound`). PGL-Boot's input slack is `σ(y) ∏_i (y_i − y'_i) σ(y[i ↦ y'_i])`, a product of the slacks of the rewound branches, of operator norm up to `Z^k ϱ^{k+1}` (`RelHBootExtraction`). Lean.
- Over a schedule with `n_b` boots and `n_f` folds the slack bound is `Z^{(k+1)^{n_b} − 1}`, doubly exponential in the number of boots, and `γ Z^{n_b} ≤ ϱ M^{n_b} (γ_max + n_f T B)` with `M = Z + 2(kT + ∑_{l ≤ k} D_l)` (`ChainExtraction`, `ChainBoundClosed`). Lean.
- At the boot's profile before this decision (`Params.v1NoRepair`: `T = 336`, `k' = 2`, `b = 703`, `L = 64`, the Goldilocks prime `q`), with a boot after every 64 folds, the largest MSIS bound the extraction needs is `1384637184 ≈ 2^30.37` with no boot, `1739159975931936768 ≈ 2^60.59` after one boot, and at least `q/2` from two boots on (`V1ChainThreshold`). Computed.

The analysis takes the rewinding gaps `z = c − c'` from any pair of distinct challenges, so `‖z‖_op ≤ 2T`. A knowledge extractor gets its sibling challenges at random and cannot do better. The deterministic grid model would let an extractor pick gaps of operator norm 1, because Section 6.1's challenge set contains `c` and `c + 1`. Then the slack stays 1, but the bound still grows by the factor `1 + 2(T + 1 + b) = 2081` per boot, and the needed MSIS bound reaches `q/2` from four boots on (`V1ChainThresholdChosenGaps`, computed). That threshold is an artifact of the model and does not apply to a real extractor. It does show that the failure is not only the slack. Without a range check, PGL-Boot bounds the combination `∑_j L_j(1, y) w̄_j` of its digits but not the digits themselves.

There is a second, smaller gap. Even with no boot, extraction backwards over 64 folds meets output bounds up to `γ_max + 63 T B`, so it needs `1384637184`, above that profile's per-fold MSIS bound `1327737600` (`V1ChainThreshold`, computed).

## What the paper fixes and what it leaves open

The paper fixes:

- PGL-Boot (Figure 3), with ERR-PGL-001, ERR-PGL-004 and ERR-PGL-011 applied;
- the architecture of Section 4.2: a folding range proof on each fresh input (Definition 7), and the accumulator reconstructed rather than extracted (Corollary 1);
- Π_NC as the range proof (Appendix C), embedded as in DR-003.

The paper leaves open how to extract across a boot.

## Decision

Treat PGL-Boot's digits as Corollary 1 treats fresh inputs: give them a range proof, extract them tight, and reconstruct the boot's input instead of extracting it.

1. **Sub-digits.** Split each of PGL-Boot's `k'` digit commitments `t_j` into `s` sub-digit commitments `t_{j,i}` of base `B_s`. The verifier checks `∑_{i < s} B_s^i t_{j,i} = t_j`. With `s = 1` the sub-digits are the digits.
2. **Range proofs.** Run Π_NC (DR-003) on each sub-digit, for coefficients of absolute value at most `B_d`.
3. **Folds.** Right after the boot, fold each sub-digit's range claim into the accumulator as a fresh instance, one DR-001 fold with `k = 1` per sub-digit. The constraint system gates the rows of `f` with a selector in `x_RP`. Fresh inputs carry `sel = 1` and sub-digit claims `sel = 0`. The fold degree stays `max(deg f + 1, log m + 1)`, which is 25 at the boot's profile.
4. **Extraction.** The sub-digit folds extract tight sub-digit openings, as for fresh inputs. These recombine into digit openings `ŵ_j` of norm at most `B_d ∑_{i < s} B_s^i`. The boot's input is `(∑_j b^j ŵ_j, 1)`, and no challenge of the boot is rewound. Binding is the collision `σ(y)(w(y) − ∑_j L_j(1, y) ŵ_j)` at each boot challenge `y` (`BootRPReconstruction`).
5. **The boot's parameters.** `s = 2`, `B_s = 39`, `B_d = 19` and `b = 736`. A digit of norm at most `735` has two balanced base-39 sub-digits, since `19 · 40 = 760`. The base 736 is the smallest for which a repaired segment of 64 folds stays decomposable: `(2T + 1)(b − 1) + k' s T B_d + L T B + 1 = 494655 + 25536 + 21504 + 1 = 541696 ≤ 736^2 = 541696` (`V1RepairedChain`, computed).

With this decision the slack stays 1 along the whole extraction. Every node's MSIS bound is at most `max(2(Z + 2T) Γ, Γ + (2Tk + 1) B_dig)`, with `Γ = max(γ_max, B_dig ∑_{i ≤ k} b^i) + L T B + k' s T B_d`, whatever the schedule's length (`RepairedChainBounded`, Lean). At the boot's profile the bound is `1632046080 ≈ 2^30.60` (`V1RepairedChain`, computed).

## Options

| Option | Depth | Extra bytes per boot at v1 | Largest MSIS bound at v1 | Evidence |
|---|---|---|---|---|
| A. Keep PGL-Boot and bound the number of boots | One boot needs `2^60.59`, and two or more need `q/2`. In practice no boot, so 64 folds | 0 | `2^30.37` without a boot | Lean, computed |
| B. Range proofs on the digits themselves (`s = 1`) | Unbounded | 2,543,648 | `2^32.80`, with `b = 1360` | Lean, computed |
| C. Sub-digits, `s = 2`, `B_s = 39` (this decision) | Unbounded | 152,192 | `2^30.60`, with `b = 736` | Lean, computed |
| D. A range check on the whole accumulator, as SuperNeo checks all witnesses, or a norm refresh by another scheme, as Cyclo proposes | Unbounded | not costed | not computed | read, inferred |

Option C is the one this record recommends. It is the only option that restores the paper's claim at an MSIS bound close to v1's, for a proof about 14.5% larger per 64-fold cycle (936704 to 1072096 bytes), plus 38976 bytes of sub-digit commitments per boot. Option A gives up the claim: one boot needs MSIS at `2^60.59`, which κ = 29 was not sized for and which is probably easy so close to `q` (inferred, no estimator run). Option B is proved in the same theorem with `s = 1`, but Π_NC's sumcheck sends `2 b_NC` field elements per round, so a range of 1359 costs about 1.26 MB per digit. Option D changes the architecture. A range proof on an accumulator of norm about `2^19` (`541695` at the boot's profile) costs Π_NC at that range, and handing the norm to another scheme brings in that scheme's relations and soundness argument.

SuperNeo keeps folding with bounded norms because its range check covers the accumulator's witnesses too ("continually fold CCS claims without increasing the norms", `docs/SuperNeo.pdf.md` line 906, read). This decision gets the same effect for ProtogaLattice by range-checking only the boot's digits, which are small.

## Cost

`V1RepairCost` computes these numbers with the size functions of `formal/ProtogaLattice/Spec/Parameters/Profile.lean`:

- One sub-digit costs one Π_NC transcript at `B_d = 19` (153,856 bits), one fold's messages (27 ring elements, 72,576 bits) and one commitment (29 ring elements, 77,952 bits).
- One boot adds four sub-digits: 1,217,536 bits, or 152,192 bytes, of which 113,216 are proof and 38,976 are commitments. The proof per cycle of 64 folds and a boot grows from 936,704 to 1,072,096 bytes, about 14.5% (`V1RepairedSizes`): the sub-digits' proof, and one ring element more per fold and per quotient of the boot, since the selector raises the fold's degree from 24 to 25 (`V1RepairCost`). Before DR-010's one-element layout the range rows already set the degree at 25 and the selector cost nothing. With the commitments the sub-digits add between 16% and 17% of the cycle's proof before the repair (`V1RepairCost`). Both cycles count Π_CCS's 3120 bytes per fold (DR-010); the sub-digit folds run no Π_CCS.
- One batched Π_NC for the four sub-digits would bring that to 96,512 bytes (inferred: three of the four runs' 148,480 bits of rounds go). The Lean chain runs one range proof per digit fold.
- Each boot adds four fold steps, each with DR-001's three rounds and Π_NC's 29 sumcheck rounds.
- The base rises from 703 to 736. The largest MSIS bound rises from the per-fold `2^30.31` of the profile before the repair to the repaired chain's `2^30.60`.
- These sizes are `Params`' size functions for the boot's profile, which count each fold of the cycle as DR-010's step: Π_CCS's 3,120 bytes, Π_NC and the fold's messages (`V1BootSizes`). A sub-digit fold runs no Π_CCS, since it has no application.

## Consequences

- Without this decision, v1's soundness results cover extraction only back to the last boot (inferred from `V1ChainThreshold`). A schedule with boots is complete (`ScheduleComplete`) but not known to be knowledge-sound.
- `Params` changes: the base, the budget (`Budget` gains `k' s T B_d`) and the MSIS instance, which should use the chain's largest bound rather than the per-fold bound at `foldOut`.
- **The boot's digit range proofs miss DR-012's 120-bit target at v1's ν.** Both parts are computed with `paper/checks/v1_security.py`'s models:
  - MSIS at the repaired chain's `2^30.60` gives 127.31 bits at v1's κ = 29 and key width `2^23` in DR-012's convention, and 120 bits needs κ = 28 (κ = 27 gives 117.80) (computed by `msis_cost.py`). The `k' = 3` profile with base 45 and `B_s = 11`, `B_d = 5` needs only `418908672 ≈ 2^28.64` (`V1BaseChoice`), 140.40 bits at κ = 29, and reaches 120 bits at κ = 26 (124.44; κ = 25 gives 119.40) (computed). The lattice estimator has not run on these instances of v1's ring (DR-012). On the earlier ring, at κ = 22, this part missed the target too.
  - A sub-digit's Π_NC runs at range `B_d + 1 = 20`, so its rounds have degree 40, and its knowledge error is between `2^−118` and `2^−117` (`V1DigitKnowledge`; 117.78 bits). With `ν = 2` and 29 rounds, Π_NC meets 120 bits only up to range 3 (120.33 bits at range 3, 119.44 at range 6, computed). So the boot needs `B_d ≤ 2`, more sub-digits, or `ν = 3` for its digit range proofs.
  - The boot's `B_d` or `ν` therefore has to be chosen again, from DR-012's target, when it comes back.
- **The boot's interface after DR-015** (2026-10-28). v1's accumulator is `(cm, r, Y, β, e, u)`: it carries its point `r` and the claims `Y` at it, and folds no point (DR-015, section 1). This record's design takes the accumulator of DR-010's step, whose `x_RP` holds folded points, so it needs restating when the boot comes back (inferred):
  - each decomposition part, the sub-digits included, would carry claims at `r` instead of a folded point (DR-015, section 7);
  - DR-001's item 8 needs a polynomial map with no constant term, and `ω ↦ Σ_i pow_i(β) row^r_i(u, ω)` is not one for a fixed `u`, since `L_l(u, w)` contains `u · M_l^priv[j, 0]`, the CCS's constants, so the ghost zero witness has to treat `u` as a variable (DR-015, section 7);
  - the figures above stay at `Params.v1Boot`, which keeps DR-010's step: its fold degree 24, 25 with the selector, and its proof formulas (`V1BootNumbers`, `V1RepairedSizes`).
- The schedule model and the Rust driver gain the sub-digit commitments, their range proofs and folds, and the selector in `x_RP`.
- PGL-Boot's soundness proof no longer rewinds the boot's challenges.

## Verification

`formal/tests/V1/Chain.lean` proves the following, with every theorem's axioms audited:

- `RelStepSound` and `RelHBootExtraction` are `StepSound` and `BootExtraction` (on the homogenized accumulator) from relaxed outputs with any distinct rewinding pairs of gap norm at most `Z`. The collisions are vectors computed from the transcripts, with explicit norm bounds.
- `BootRPReconstruction` is decision item 4: PGL-Boot's input from tight digit openings, with slack 1 and bound `B_d ∑_{j ≤ k} b^j`, or an explicit collision.
- `ChainExtraction` is extraction backwards over a deterministic prover's tree of transcripts, for any schedule of folds, boots, repaired boots and digit folds. At every node whose subtrees have only zero collisions, each collision is zero or an MSIS solution with the node's bound. If all collisions are zero, the extracted input witness lies in the homogenized relation with the bounds of `chainBound`, every pending sub-digit has a tight opening, and every fresh input has a tight opening that satisfies the constraints. `ChainSteps`, `ChainExt`, `ChainCollisions`, `ChainAccepts` and `ChainBoundEqs` pin the model to explicit formulas.
- `ChainBoundClosed` gives the closed forms in the numbers of folds and boots. `RepairedChainBounded` gives the bound independent of the schedule's length.
- `V1ChainThreshold`, `V1ChainThresholdChosenGaps`, `V1RepairedChain` and `V1RepairCost` give v1's numbers.

Not proved:

- the completeness of the repaired run and the honest tree's acceptance, listed here when this record was proposed, are now proved (`RepairedScheduleComplete`, `HonestChainAccepts`, `RepairedChainNonVacuous` in `formal/tests/V1/Repaired.lean`);
- the probabilistic extractor. The tree of transcripts has size exponential in the depth. HyperNova's IVC proof fixes the depth as a constant. Rewinding arguments for polynomial depth need extra assumptions (read, through S1's literature check). The deterministic grid model leaves running time aside, as the rest of this project does.

## Open

- Batching the sub-digits' Π_NC runs, and range proofs whose cost grows less than linearly in the range, such as LatticeFold+'s.
- The boot's `B_d` and `ν` from DR-012's target (see Consequences), and the lattice estimator's verdict at the chosen instance.
- The repaired schedule model takes the fresh inputs' range proof as given, as the unrepaired one does; Π_NC on fresh inputs under the selector is proved separately (`GatedNC`).
- The concrete non-vacuity instance of the repaired chain uses one witness entry and one constraint row, not v1's full sizes (`RepairedChainNonVacuous`); the honest run's acceptance is proved for every schedule (`HonestChainAccepts`).
- Whether the authors had another argument for composition in mind.
