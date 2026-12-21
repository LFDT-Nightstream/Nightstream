# DR-020: A refresh fold lifts the 64-fold cap

Status: **Superseded by DR-027** for v1, 2026-11-18: the owner dropped the refresh from v1 on 2026-11-17, "no, 65 steps is enough, drop the refresh" (DR-027, "Dropping the refresh"). v1 is DR-027's stacked light step on one slot: an accumulator takes at most 64 folds, and a run has at most 64 steps. The refresh fold, the refresh circuit, the second slot and DR-024's 14 children no longer apply to v1, and DR-018's cap (its item 6) is back. Rust's refresh is deleted (DR-027, F1). F4 and F5 deleted its Lean on 2026-11-18, with `vectors/refresh/`, `refresh_check.py`, `V1RefreshErrors` and `V1BoundedChain` (DR-027, "The plan"). v1's largest Module-SIS bound is the light chain's 16,777,216, against this record's 25,164,800 (Lean `V1StackFoldChain`). SuperNeo keeps its own refresh. Before that: **Proposed**, 2026-11-10, with every unit of "The plan" done the same day on the integration branch `claude/refresh-slots`. Unit 1 landed first: Lean proves the refresh step complete and special sound on trees at v1, and did not refute the design ("What Lean must prove"). The owner asked for it the same day: "we need the refresh so we dont have a 64 fold cap limit. so you need to update Lean and then also Rust. copy or port as much as required from Nightstream". It reverses DR-018 item 6 and the owner's choice of 2026-10-26 that DR-018 records ("we dont need over 64 step limit"). It supersedes DR-004 as the way to lift the cap. It amends DR-002 (the scope), DR-008 (a second step pattern), DR-017 (the final proof) and DR-018 (the state, the circuits and the IVC), and unit 9 recorded each amendment there. The record itself, unit 0, changed no Lean, no Rust and no vector. Not confirmed with the paper's authors, since the paper's boot is not used. **Amended by DR-022**, 2026-11-13: `T = 128` and κ = 18 change this record's numbers. A slot at depth `d` holds `accBound d = 2048 + 128 d`, at most 10,240 at depth 64 (`V1RefreshNumbers`). Extraction at any depth stays within 40,959, and the largest MSIS bound is `8T · 40,959 = 41,942,016 ≈ 2^25.32` at a refresh node and 31,358,208 at a light node (`V1BoundedChain`). At κ = 18 it gives 155.40 bits by the default model, 128.19 in ADPS16 classical and 116.34 in its quantum one, and a post-quantum 120 bits needs κ = 19 (computed, `refresh_security.py`). The refresh step's error is `168/q² + 33/5^64`, `2^−120.61` at `2^23` and `2^−120.84` at `2^18`, with the binding threshold `2^−119.79` at `2^23` (`V1RefreshErrors`; computed). A refresh proof is 206,848 bytes at `2^18` and 207,168 at `2^23`, 138,240 of them the children's commitments (`V1RefreshSizes`, `SPEC.md` section 4.7). The final proof is 78,493,265 bytes after 2 steps and 443,995,541 after 66 (`SPEC.md` section 4.6, `vectors/ivc/ivc_v1.json`). **The children.** At `T = 128`, 14 children are the fewest with `(K + 1 + 64)·T ≤ 2^K − 1`. `(14 + 1 + 64)·128 = 10,112 ≤ 16,383`, while 13 give `9,984 > 8,191` (Lean `V1RefreshNumbers`). Section 3's claim that 15 is the fewest held at `T = 336`. v1 keeps 15 children until ProtogaLattice and SuperNeo agree on a shared count, since the owner made the count a decision for both projects (DR-023). **Amended by DR-023**, 2026-11-14: each challenge `c` is SuperNeo's decoder on 5 squeezed elements (DR-008), so the 16 values of `c` read 80 elements instead of 1,024 (computed). The refresh circuit at `2^20` has 589,443 rows and 588,044 own columns (Lean `refreshOn_v1_sized`), and 617,318 live columns with the reference application (`vectors/ivc/ivc_v1.json`). The final proof is 68,052,561 bytes after 2 steps and 384,135,573 after 66 (`SPEC.md` section 4.6, `vectors/ivc/ivc_v1.json`). The refresh step's error, stated for uniform challenges, and its proof size do not change. **Amended by DR-024**, 2026-11-14: a refresh splits a slot's witness into 14 children, the count SuperNeo shares as `k_rho`. A slot at depth `d` holds `accBound d = 1920 + 128 d`, at most 10,112 at depth 64, within `2^14 − 1 = 16,383`, and 13 children would not hold it (Lean `V1RefreshNumbers`). Extraction at any depth stays within 24,575, and the largest MSIS bound is `8T · 24,575 = 25,164,800 ≈ 2^24.58` at a refresh node and 18,775,296 at a light node (Lean `V1BoundedChain`). At κ = 18 it gives 162.10 bits by the default model, 135.20 in ADPS16 classical and 122.70 in its quantum one, so κ = 18 meets 120 bits in all three (computed, the lattice estimator at `3e48ef4`). The refresh step's error is `167/q² + 32/5^64`, `2^−120.62` at `2^23` and `2^−120.85` at `2^18`, with the binding threshold `2^−119.80` at `2^23` (Lean `V1RefreshErrors`; computed, `refresh_security.py`). A refresh proof is 193,536 bytes at `2^18` and 193,856 at `2^23`, 129,024 of them the children's commitments (Lean `V1RefreshSizes`). The 15 values of `c` read 75 elements (`SPEC.md` section 5.7). **Amended by DR-025**, 2026-11-14: Poseidon2 has 43 partial rounds and SuperNeo's diagonal (DR-008), one row more per permutation. With DR-024's children the refresh circuit at `2^20` has 560,490 rows and 559,103 own columns (Lean `refreshOn_v1_sized`), and 586,714 live columns with the reference application (read, `vectors/ivc/ivc_v1.json`). The final proof is 68,348,497 bytes after 2 steps (computed, `SPEC.md` section 4.6) and 368,762,261 after 66 (read, `vectors/ivc/ivc_v1.json`). **Amended by DR-026**, 2026-11-14: v1's CCS has degree 7 and 4 matrices, so a position round sends 8 elements of `E`. The refresh step's ACK21 sum is `(52 + 9ℓ₁)/q² + 37/5^64`. It has 250 units over `E` at `2^22`, `2^−120.03`, and 259 at `2^23`, above `2^−120`, so v1's largest size is `2^22` (Lean `V1RefreshErrors`; computed, `refresh_security.py`). Its binding threshold is `2^−119.44` at `2^22` (computed). The light step's error is at most `236/q² + 23/5^64`, about `2^−120.12` at `2^22` (Lean `V1KnowledgeErrors`). A refresh proof is 210,560 bytes at `2^18`, 210,816 at `2^20` and 211,072 at `2^22` (Lean `V1RefreshSizes`). A refresh step makes 2,321 Poseidon2 calls at `2^20` (Lean `refreshStepCalls_v1`). The refresh circuit at `2^20` has 554,973 rows and 553,586 own columns (Lean `refreshOn_v1_sized`), and 583,512 live columns with the reference application (read, `vectors/ivc/ivc_v1.json`). Lean covers the refresh circuit from `2^18` to `2^22` and the IVC from `2^20` to `2^22`. The final proof is 72,116,049 bytes after 2 steps (computed, `SPEC.md` section 4.6) and 370,891,925 after 66 (read, `vectors/ivc/ivc_v1.json`). No norm bound moves.

The record marks where its claims come from. "Read" means the cited file says it. "Computed" means `paper/checks/refresh_security.py` asserted it, or, for a finding on a toy instance, `refresh_toys.py`. Paper CI reran both until DR-027's unit F6 deleted them on 2026-11-18, and commit `9425161` has them. "Lean" means a target proves it, at the unit that names it. "Inferred" means this record derives it and nothing checks it. "Guess" means an estimate with no derivation.

## The decision in one picture

```
slot s = (accumulator, depth)          one slot per circuit, as SuperNeo's NIVC
step i folds the fresh instance of circuit pc into slot pc:

  depth < 64   light fold    = v1's step today (DR-015), unchanged     depth + 1
  depth = 64   refresh fold  = split the accumulator into 15 children   depth = 0
                               (sign-magnitude base 2, digits in {-1,0,1})
                               one merged sum-check: 16 ranges (θ-batched),
                               fresh CCS, parent's claims
                               fold fresh + 15 children onto the zero accumulator

honest norm at depth d  = 16·336 + 336·d  ≤ 26,880 < 2^15            (computed)
extraction at any depth ≤ 54,271, MSIS ≤ 145,880,448 ≈ 2^27.12        (computed, any run length)
refresh step error      = 2^−120.60 at 2^23 rows, 2^−120.83 at 2^18   (computed)
```

## Problem

- **An accumulator takes at most 64 folds.** A fold adds up to `T(b − 1) = 336` to its norm, and an IVC step folds once, so a run is at most 64 steps (DR-002, DR-018 item 1, read).
- **The paper's boot does not compose.** Extraction across PGL-Boot as printed needs MSIS at about `2^60.59` after one boot (ERR-PGL-016, `V1ChainThreshold`, Lean). DR-004's repair range-checks sub-digits of base 39 at `B_d = 19`. Π_NC's rounds then have degree 40, and its knowledge error is `2^−117.78`, below DR-012's 120 bits (DR-004, computed there).
- **SuperNeo lifts the same cap.** Its light fold runs while a slot's depth is below 64, and its refresh fold splits the accumulator with Π_DEC into 16 children of base 2, checks their range inside Π_CCS with the fresh input, and folds all 17 (`SPEC.md` sections 2.5, 3 and 8 of SuperNeo at `577ca95`, read). Its children are range-checked at the fresh input's bound `b = 2`, so the range check costs no more degree than the fresh input's.

## Decision

### 1. Two slots, one for each circuit

Port SuperNeo's bounded-depth state (`Lifecycle.BoundedDepth.SlotData`, `State.lean`, read):

- A **slot** is an accumulator and its **depth**, the number of light folds since its last refresh. The initial slot is DR-015's initial accumulator at depth 0.
- There are two **step circuits**, light (`0`) and refresh (`1`), both generated by Lean, each with the application's block attached in Rust (DR-018 Phase 9). The state has one slot for each. Slot `s` accumulates the fresh instances that circuit `s` made, because a fold needs the fresh instance and the accumulator under one CCS.
- The state is `(i, z_0, z_i, pc, slot_0, slot_1)`. `pc` names the circuit that made the fresh instance `u_i`. At `i = 0` nothing is folded (DR-018 item 1).
- **Step `i ≥ 1`** folds `u_i` into slot `pc`. If that slot's depth is below 64, the step runs the light circuit, whose fold is the light fold, and the depth goes up by 1. If it is 64, the step runs the refresh circuit, whose fold is the refresh fold, and the depth becomes 0. The other slot does not change. The step's own fresh instance is under the circuit that ran, so the next `pc` is that circuit.
- The light circuit rejects a slot at depth 64 or more. Since 64 is `2^6`, a 6-bit range check is exact, 7 rows, where SuperNeo's `DepthGuard.lean` uses its 64-bit canonical decomposition (unit 5a, Lean). The refresh circuit accepts any depth, and Rust runs it only at 64 (SuperNeo's lifecycle rule 4, read).
- The state hash binds both slots' digests and depths. A slot's digest has its own domain, as SuperNeo's `slotDigest`, and includes the depth. The IVC's running instance is the pair of digests with `pc`; the folded slot, its accumulator and depth, is advice that a step checks against the digest of slot `pc`, so the other slot passes through as its digest alone, and a collision of slot digests is a break of the extraction like a state-hash collision (unit 5a, Lean).
- **Both circuits share `F'`'s link rows, public width and degree.** The light circuit verifies light folds into either slot against one CCS layout, so the refresh circuit's CCS must have the light one's form at the same size (unit 5a, Lean).

So slot 0 refreshes every 65th fold into it, and slot 1, which takes one fold each time a refresh runs, every 65th of those (inferred).

### 2. The light fold is v1's step

The light fold is DR-015's step with no change to its sum-check, its fold, its proof or its error: `153/q² + 18/9^42`, about `2^−120.74` at `2^23` rows (DR-002, Lean `V1KnowledgeErrors`). Two things move, both outside the step:

- the cap `L = 64` bounds the slot's depth, not the run's index (`fsCheck`'s `indexAtCap` today, `Exec/FiatShamir/Step.lean:255`, read);
- the final check of a slot at depth `d` takes a witness of norm at most `accBound d = 16 · 336 + 336 d`, as SuperNeo's terminal verifier holds a slot to the bound of its depth (`decisions/terminal-verifier-depth-bound.md`, read). Today it is `336 d` (`V1RunDecide`, Lean). A slot that never refreshed stays within `336 d`.

### 3. The refresh fold

Input: a slot's accumulator `U = (cm, r, Y, β, e, u)` with witness `w`, and the fresh instance `(cm_f, x)` with witness `w_f`.

1. **Split (Π_DEC).** Each coefficient `v` of `w`, read in `(−q/2, q/2)`, with `|v| < 2^15`, gives the digits `d_j = sign(v) · bit_j(|v|)` for `j < 15`, so `v = Σ_j 2^j d_j` and `d_j ∈ {−1, 0, 1}`. This is SuperNeo's sign-magnitude split (`signed_divrem_base2`, `Radix.lean`, read). The children are `w_j`, `j < 15`, and the prover sends `cm_j = A w_j`. The verifier checks `Σ_j 2^j cm_j = cm`. Child 0 carries the slack `u` and every other child the slack 0, so the parent's claim rows are the sum of the children's with the weights `2^j`, since each row is linear in `(u, Y, w)` (DR-015 section 1).
2. **The merged sum-check** runs DR-015's front end with Π_NC's batched range term on 16 witnesses in place of the fresh input's alone:

   `Q_R(X) = eq(X, α) · ( Σ_{i<16} θ^i NC(w̃_i(X)) + γ F(X_hi) ) + γ² Acc(X)`,

   where `w_0 = w_f`, `w_{1+j}` is child `j`, `θ ∈ E` is squeezed after `β_lo` and before `γ`, and `Acc` is DR-015's term on the parent, `L_l(u, w) = Σ_j 2^j L_l(u_j, w_j)`, so the claimed sum is still `γ² v_acc`. The batched term is Π_NC's equation (6) (Lean `ncPoly`, which the light step uses with one witness). The rounds and their degrees do not change: `NC` is Π_NC's polynomial at `b = 2` on every child, as on the fresh input. `γ` keeps DR-015's three identities, whose coefficients are fixed before `γ` is drawn, and `θ` adds one of degree 15.
3. **Claims.** At `r' = (r'_lo, r'_hi)` the prover sends the fresh input's claims `Y'_f` and each child's `Y'_j`, 16 instances of 8 ring elements. The verifier forms the parent's claims `Σ_j 2^j Y'_j` for the `Acc` term of the final check, and each child's `ỹ_j = ct(ê(r'_lo) · Y'_{j,0})` for its `NC` term.
4. **The fold** is DR-001's fold at `d = 1` with `k = 16` fresh inputs, the fresh instance first and then the children, onto the zero accumulator (`cm = 0`, `Y = 0`, `u = 0`, `β_in = σ⃗`, `e_in = 0`). Each input has its own `c_i ∈ C`. The output is `cm* = Σ_i c_i cm_i`, `r* = r'_hi`, `Y* = Σ_i c_i Y'_i`, `β* = σ⃗ + α_f δ⃗`, `e* = Σ_i F_i α_f^i` and `u* = Σ_i c_i u_i`, with the witness `w* = Σ_i c_i w_i` of norm at most `16 · 336 = 5376` (computed). DR-001's fresh inputs have the slack 1. Here each input carries its own, 1 for the fresh instance, `u` for child 0 and 0 for the rest. The fold takes the slack as a public coordinate beside the claims, `x_i = (Y'_i, u_i)`, so its rows `row^{r'}(u, Y, w)` are homogeneous of degree 1 in `(x, w)` and DR-001's fold applies unchanged, with `u*` the folded coordinate (Lean `HFoldInput`, `hfoldVerifier`, read: a fresh input's `x` is any public vector).

**Why the zero accumulator.** If child 0 took DR-015's place of the accumulator, with coefficient 1, extraction would rebuild its opening as `w* − Σ_i c_i w̄_i` before the sum-check shows any `w̄_i` short, and DR-015's step 3 makes that comparison only by multiplying by a slack. With 15 inputs beside it, the comparison multiplies 15 slacks, of operator norm up to `(2T)^15` (inferred). On the zero accumulator every child and the fresh instance is rewound on its own `c_i`, as DR-010's step did. The zero accumulator's own opening is still rebuilt, as `w* − Σ_i c_i w̄_i`, but nothing reads it before the sum-check: once the sum-check shows each `w̄_i` short, the residue is short and in `ker A`, so it is 0 or an MSIS solution of norm at most `γ_out + 16T`, below `8T γ_out` (inferred, from the review below). It costs one `c` more, one unit over `C`, and 336 more in the output's norm, which 15 children still hold (computed).

**Children.** `K = 15` is the fewest with `(K + 1) T + 64 T ≤ 2^K − 1`: `16 · 336 + 64 · 336 = 26,880 ≤ 32,767`, and 14 children hold only `16,383` (computed).

### 4. The transcript

The refresh step has its own pattern, so its tag differs from the light step's and neither verifier accepts the other's proof (DR-008, inferred from the tag's definition). After the statement and `pgl/state`:

| Operation | Label | Content |
|---|---|---|
| absorb | `dec/children` | the 15 children's commitments, 435 ring elements |
| squeeze, absorb | `sum/…` | DR-015's `alpha` and `beta`, then `theta` (1 of `E`), then DR-015's `gamma`, rounds and `r` |
| absorb | `sum/claims` | `Y'_f`, then `Y'_0` to `Y'_14`: 128 ring elements |
| squeeze | `fold/sigma`, `fold/delta` | 1 of `C` each |
| absorb | `fold/F` | 3 ring elements |
| squeeze | `fold/alpha` | 1 of `C` |
| squeeze | `fold/c` | 16 of `C`, the fresh input's first |

A refresh proof is 191,712 bytes at `2^18`, 146,160 of them the children's commitments, against 7,920 for a light proof (computed).

### 5. Soundness

**The refresh step.** Its tree adds to DR-015's `θ` of arity 16, and its fold's `c` is one challenge in `C^16`, squeezed at once, in place of one in `C`. That round is coordinate-wise 2-special sound: a star of 17 transcripts, a base vector and, for each coordinate, one vector that differs from it only there, gives every input's opening, and its knowledge error is `16 (2 − 1)/|C|` (Fenzi, Moghaddas and Nguyen, ePrint 2023/846, Definition 2.29 and Lemma 7.1, read). That is the same 16 units over `C` as 16 values of arity 2. It spends 168 units over `E` and 33 over `C` at `2^23` rows, so `Er = 2^−120.60`, and 143 and 33 at `2^18`, `2^−120.83`. The binding route's threshold is `2^−119.79` at `2^23` (computed). Every size from `2^18` to `2^23` meets DR-012's 120 bits for a CCS of degree at most 3 (computed; Lean, `V1RefreshErrors`), which every v1 circuit is since DR-019. At degree 7 and `2^23` rows the tree spends 260 units over `E`, about `2^−119.97`, and misses it (computed by unit 1); the light step stays within its 255-unit budget at degree 7 (DR-002), so the refresh narrows the shapes a v1 application may take to degree 3 at `2^23`.

**Extraction, in order** (inferred; Lean proves it in unit 1):

1. Each fold input `i` is rewound on its own `c_i`, from the star's base vector and the vector that differs from it at `i`: `(c_i − c'_i) w̄_i = w*_c − w*_{c'}`, a relaxed opening of input `i`'s commitment. A tree of 16 rounds of arity 2 would not do: two of its leaves need not differ in `c_i` alone, and the review's second adversary built one on a toy where no pair does and the formula opens the commitment wrongly (computed, see below). Two such openings from different paths differ by a collision of norm at most `8T γ_out`, as DR-010's step's cross-multiplied slacks (DR-015 section 5, step 2). So every opening is the same on every path.
2. The sum-check then runs on fixed polynomials. Its `γ` and `θ` identities give `NC` on the fresh input and on each child, so all 16 are in `{−1, 0, 1}`; `F = 0`, so the fresh input satisfies the CCS (`CCSPublicBridge`); and `Acc`, so the parent `w̄ = Σ_j 2^j w̄_j` satisfies `U`'s relation at `r`.
3. `A w̄ = Σ_j 2^j cm_j = cm`, and `‖w̄‖∞ ≤ 2^15 − 1 = 32,767`, whatever the output's bound. This is SuperNeo's "a refresh fold recovers its input below `B`" (`Refresh.knowledge_of_sourceHolds`, read).

**The chain.** A light fold recovers its input at its output's bound plus 336 (`V1FoldChain`, Lean today). Backwards from a final check at `accBound d`, or from a refresh's input at 32,767, through at most 64 light folds, no extracted accumulator exceeds 54,271, whatever the run's length: an input at depth `d` is extracted at `γ(d) = 32,767 + (64 − d) · 336` (Lean, `V1BoundedChain`, unit 2). A final check at depth `d` has only `d` light folds back to its refresh, so that path stays at or below 48,384. The largest MSIS bound is then `8T · 54,271 = 145,880,448 ≈ 2^27.12` at a refresh node and `6T · 53,935 = 108,732,960` at a light node, whose children are at depth 1 or more (Lean, `V1BoundedChain`, which pins a new MSIS instance at 145,880,448 beside `V1MSIS`'s). At κ = 29 the first gives 152.38 bits at a key width of `2^23` in the paper's Table 5 convention, by the lattice estimator's run of 2026-11-10 at DR-012's commit (`msis_estimates.json`), which `msis_cost.py`'s model reproduces to 0.005 bit, against 155.2 today at `V1FoldChain`'s 115,605,504, and 175.5 at `2^18` (computed by `msis_cost.py`'s model; the lattice estimator has not run at this bound). Lean proves `8T` (`RefreshStepTreeSS`): each node rewinds every input on its own `c_i`, so comparing two nodes cross-multiplies two relaxed openings, four outputs in all, and DR-015's `6T`, which needs one output on one line, has no counterpart with 16 inputs.

**The IVC.** DR-018's Lemma 17 extracts backwards over the steps. With two slots each step's extractor runs the fold of the slot it folded, so the reverse extraction is SuperNeo's over two circuits (`BoundedDepthReverse.lean`, `reverse_extracts`, read). The knowledge error stays `n ε` for `n` steps under Assumption 1 (DR-018 item 5), with one `ε` for the scheme's non-interactive fold verifier, which runs the light fold below the cap and the refresh fold at any depth (Lean, `V1Knowledge`, unit 6). Stated for each fold on its own, Lemma 17's count would give `ε_light + ε_refresh` a stage, not the larger of the two that an earlier draft inferred. It gives no concrete level at large `n`, as today at 64 steps. The relations open slot `c` on circuit `c`'s CCS at `γ(depth)`, tag each fresh witness with its circuit, and count as a break an MSIS solution at 145,880,448 or two slots with one digest.

### 6. Sizes

Both circuits are emitted at one size `2^ℓ₁`, because a light fold into slot 1 runs the sum-check of the refresh circuit's CCS, and the light circuit verifies folds into both slots. SuperNeo gives both its keys one width for the same reason (`keyWidth`, read).

- **The refresh verifier circuit is 833,666 rows and 830,052 columns at `2^18`**, against 95,932 rows for the light one (Lean, unit 5b-1). Its 2,179 Poseidon2 calls are 78% of its rows; 1,523 of them absorb the children's commitments, 447 the claims and 56 the 16 challenges `c`. Its 633 ring products are 13%, 605 of them the fold's. With the light `F'`'s other 93,638 rows at `2^20`, mostly two accumulator digests, the refresh `F'` is about 928,100 rows and 951,500 columns, so `2^20` is the smallest size that holds it, with about 120,000 rows and 97,000 columns left for an application (inferred by unit 5b-1; unit 6 states it, below).
- The light `F'` on two slots is 190,189 rows and 189,661 columns at `2^18`, 1,223 rows more than on one slot (Lean, `FPrimeV1`, unit 5a).
- **Both circuits at `2^20` (Lean, unit 6).** The light `F'` is 191,609 rows and 191,081 own columns with 4,075 input columns; the refresh `F'` is 927,521 rows and 923,890 own columns with 27,049 input columns, its inputs the light one's followed by the refresh proof. `2^19` cannot hold the refresh `F'`. The refresh circuit sets the room for an application: 97,628 own columns and 121,047 rows, against 69,652 and 73,170 at v1's `2^18` before this record (DR-019).
- **Emitting the packages at `2^20` takes 307 s and 9.43 GB of peak memory**, against 56 s and 2.38 GB at `2^18` (measured by unit 6, one run, the light package and the refresh CCS). CI's runners share one workstation and have lost their connection at 2.4 GB, so this is a risk for the Lean job. Unit 7's full emitter, both packages with both golden steps, took 382.3 and 383.4 s at a load average of 4 and 527.1 s beside a 15-core job, with a peak of 9.58 GB in all three, bound by one core (measured, `vectors/README.md`). It peaked at 10.94 GB before a memory cut that folds each CCS's cells where they are.
- A light step's time follows the columns its assembly fills, not the package's size (DR-018 Phase 9 follow-up, measured there), so a light step stays near 1.44 s (guess). Unit 8 measured 1.577 s (1.548 to 1.659) at `2^20` (below).
- **A refresh step takes 5.4 light steps** on v1's package at `2^18` with the reference application: 7.915 s against 1.476 s, the medians of three interleaved rounds from an honest run at depth 63 (7.737 to 8.032 s and 1.468 to 1.534 s), on the Mac mini, an Apple M5 Pro with 18 cores, while Lean builds of other units ran beside it (measured by unit 4, `refresh_step_time` in `crates/protogalattice/src/tests/refresh.rs`). It is bound by the children's 15 commitments, 47% of its time, then the sum-check, 28%, the claims, 12%, and the fresh commitment, 9% (measured, phase timers in a scratch build). So the refresh is about 8% of a slot's proving time over 65 folds (computed from these medians). These are provisional until a run on a quiet machine with five rounds a side. **At `2^20` (unit 8)**, five interleaved rounds on the Mac mini from copies of one honest run give a light step 1.577 s (1.548 to 1.659) and a refresh step 8.280 s (8.092 to 8.640), 5.25 light steps, with another agent's Lean emitter on one core beside them (measured, `crates/DESIGN-HISTORY.md`, open question 6). The fold is 97% of a light step and 98.8% of a refresh step (computed from the medians).
- **The final proof carries both slots' witnesses**, each up to its circuit's live columns: slot 1's is zero until the first refresh, at step 66. Today's proof carries the full width, 88,080,384 bytes at `2^18` (`ivc_v1.json`, read). At `2^20` the full width would be four times that for each slot, so unit 8 encodes each slot's witness up to its assembly's live columns, a length the verifier knows (DR-017 amendment). With the reference application that is 195,465 entries for the light circuit and 951,248 for the refresh circuit: 65,708,609 bytes after 2 steps and 385,342,373 after 66 (measured, unit 8). A light fold into slot 1 follows the refresh circuit's live columns and takes about 7.5 s, so 66 steps cost about 12% more than 66 light steps (computed from two runs of 66 steps, 146.0 and 146.3 s at a peak of 4,776.2 MiB, unit 8). `ivc::verify_ivc` on the 66-step proof takes 3.395 s (3.359 to 3.570, five runs).

## Options

| Option | Cap | Step error at `2^23` | MSIS at any length | Circuits | Evidence |
|---|---|---|---|---|---|
| A. Keep the cap (today) | 64 steps | `2^−120.74` | `2^26.78` | 1 | Lean |
| B. SuperNeo's light and refresh folds, two slots (this decision) | none | `2^−120.74` light, `2^−120.60` refresh | `2^27.12` | 2 | computed |
| C. Refresh every step, as SuperNeo's Π_DEC after each fold, one slot | none | about `2^−120.6` | about `2^26.5` | 1 | inferred |
| D. DR-004's repaired boot | none | `2^−117.78` (sub-digit range) | `2^30.60` | 2 | DR-004, computed there |

C needs one circuit but commits 15 children and absorbs them in every step, about seven times the light step's circuit for every step (guess). D misses 120 bits. B is the owner's request and pays C's cost once in 65 steps.

## The review

On 2026-11-10 an adversary on another model built the refresh on `merged_toys.py`'s toy (`q = 40163`, `Φ_11`, `T = 20`, 8 children, cap 3) and tried to break sections 1 to 5. It found no break. `refresh_toys.py` keeps its runs, with `θ` in place of the `γ` powers its first version used (computed):

- the split is exact and ternary for every `|v| < 2^15`;
- an honest schedule of light and refresh steps is accepted, and each output is in its relation at `accBound d`;
- rewinding each `c_i` alone recovers the fresh witness and every child, the zero accumulator's residue is 0, and the parent is in `U`'s relation at `2^8 − 1`;
- an accumulator with a coefficient `2^8`, which 8 ternary children cannot hold: children with a digit 2 fail the sum-check; a prover that shifts the sum-check and solves for one child's CCS claim passes the step's verifier, as DR-015's step can be passed, but the output is outside its relation at all 18 sampled challenges and the next light step rejects it 4 times out of 4;
- section 1's scheduler at v1's parameters: slot 1 first takes a fold at step 66, slot 0 refreshes at its 65th, 130th and 195th folds, 200 adversarial schedules that refresh at any depth keep every refresh's input at most `2^15 − 1`, and the largest recovered bound is 54,271.

A second adversary, on a third model (Codex), found one gap, which the extraction above now closes. Section 5 had counted the fold's 16 values of `c` as 16 rounds of arity 2 in AFK22's tree. Its toy over `F_1009` has 16 such rounds, 65,536 accepted leaves and binary branches at every node, and no two leaves that differ only in `c_0`; the step-1 formula on a cross-branch pair gives the opening 3 of a commitment to 1 (computed, rerun on 2026-11-10). The fix is the model, not the protocol: `c` was squeezed at once, so it is one round of `C^16`, and coordinate-wise special soundness asks for exactly the star that step 1 uses, at the same 16 units.

## What Lean must prove

- **Unit 1, done 2026-11-10** (`formal/tests/V1/Refresh.lean`, every target on `propext`, `Classical.choice` and `Quot.sound` only):
  - `RefreshSplit`: the sign-magnitude digits are ternary and recombine every vector of norm at most `2^K − 1`, and ternary children recombine to norm at most `2^K − 1`.
  - `RefreshFrontEnd`: the honest prover is accepted, and on trees fixed openings with exact claims give every range, the fresh input's CCS and the parent's equation at `r`.
  - `RefreshStepComplete`: an accumulator in its relation at norm at most `2^K − 1` is refreshed and accepted at every `c ∈ C^{K+1}`, with the output in its relation at `(K + 1) T (b − 1)` and `e* = 0`.
  - `RefreshStepTreeSS`: at v1, at every size and degree, on trees of `refreshRoundList 15`'s arities with the fold's `c` a star, every break is 0 or an `MSIS_{8Tγ}` solution, and with no break the fresh opening satisfies the CCS and the parent is in the input's relation at 32,767, whatever `γ` is.
  - `V1RefreshNumbers` and `V1RefreshErrors`: section 3's 15 children and `accBound`, and the error `168/q² + 33/9^42` at `2^23`, between `2^−121` and `2^−120` at every size.
- **Unit 2, done 2026-11-10** (`formal/tests/V1/RefreshChain.lean`, `RefreshChainNonVacuity.lean`). Extraction backwards over any schedule of light and refresh folds, every bound at most the computed 54,271 and every MSIS bound at most 145,880,448, independent of the length (`V1BoundedChain`, `SlotChainExtraction`, `SlotChainNodes`), with its hypotheses met together on an honest schedule with a refresh (`SlotChainNonVacuous`).
- **Unit 3, done 2026-11-10.** The executable refresh step is the specification's and complete (`RefreshVerifyAccepts`, `RefreshHonestCSpec`, `RefreshExecComplete`).
- **Unit 5, done 2026-11-10.** Both circuits encode their step: rows hold exactly when the step relation holds, with the depth guard in the light one (`FPrimeEncodes`, `RefreshEncodes`), at their sizes (`FPrimeV1`, `RefreshCircuitV1`, `RefreshVerifierV1`).
- **Unit 6, done 2026-11-10.** The IVC complete for every run length (`V1Complete`) and knowledge sound under Assumption 1 (`V1Knowledge`), and the cell-level assembly of both circuits (`V1Assembly`), at every size from `2^20` to `2^23`.
- **Unit 7, done 2026-11-10.** `refresh_ccs.bin` is the refresh circuit alone (`xc_refreshAlone_v1`), and the emitter checks that the refresh verifier accepts the golden refresh proof and that every row of its assembly holds before it writes.

## The plan

Riskiest first: the refresh step's soundness is the one open question that Lean can refute, so units 1 and 2 come before any circuit.

| Unit | Work | Bytes |
|---|---|---|
| 0 | This record, `refresh_security.py` in paper CI | None |
| 1 | Lean: the refresh step's specification, completeness and special soundness | Done, 2026-11-10. None |
| 2 | Lean: the bounded-depth chain | Done, 2026-11-10. None |
| 3 | Lean: the executable refresh step with DR-008's transcript, proved equal to the specification; `vectors/refresh/` and `refresh_check.py` | Done, 2026-11-10. `refresh/` new. Lean proves the executable step the specification's and complete (`RefreshVerifyAccepts`, `RefreshHonestCSpec`, `RefreshExecComplete` in `formal/tests/Exec/ExecRefresh.lean`) |
| 4 | Rust: the refresh prover and verifier, byte for byte against unit 3's vectors | Done, 2026-11-10. None |
| 5 | Lean: two slots, the depth guard and the refresh circuit | Done, 2026-11-10, on the integration branch `claude/refresh-slots`. 5a, two slots and the depth guard, and 5b-1, the refresh verifier circuit, with `package/` regenerated. 5b-2, the refresh `F'`, landed with unit 6 |
| 6 | Lean: the IVC over two circuits | Done, 2026-11-10, on the integration branch: the refresh `F'` on two slots, v1 at `2^20` for both circuits, the IVC complete for every run length and knowledge sound under Assumption 1 |
| 7 | Lean: both packages at one size | Done, 2026-11-10. `package/` gains `refresh_v1.json` and the refresh circuit's four files beside `F'`'s, which are unchanged, and `package_check.py` checks both |
| 8 | Rust: the IVC with two slots and the final proof's live witnesses; `ivc_check.py` | Done, 2026-11-10. `ivc/` holds a run of 66 steps that refreshes slot 0 and folds into slot 1, with 32 cases |
| 9 | `SPEC.md`, `AUDIT.md`, `TRUST.md`, the READMEs, DR-002, DR-004, DR-008, DR-017 and DR-018; delete `boot.rs` | Done, 2026-11-10. None |

Units 4 and 5 touch no common file and can run side by side.

## Cost

- A refresh proof of 191,712 bytes, absorbed and checked by the refresh circuit, once in 65 steps (computed).
- A refresh step commits 15 ternary vectors of the witness's width (inferred: one more commitment for each child).
- Both circuits at `2^20` (Lean, unit 6). Emitting both packages takes 382 to 383 s and 9.58 GB, against 56 s and 2.38 GB for `F'` at `2^18` (measured, units 6 and 7).
- A final proof with two witnesses after step 65: 385,342,373 bytes after 66 steps, against 65,708,609 after 2 (measured, unit 8).
- A light step of 1.577 s and a refresh step of 8.280 s at `2^20`, and about 12% more time for 66 steps than for 66 light steps (measured and computed, unit 8). `ivc::verify_ivc` takes 3.395 s on the 66-step proof, and the verifying process peaks at 4,776.2 MiB in `IvcKey::new` (measured, unit 8).
- CI takes about 3.5 minutes to regenerate `vectors/ivc/`, and 702 to 729 s at 3.1 GB for `ivc_check.py` (measured, unit 8).
- The chain's MSIS bound rises from `2^26.78` to `2^27.12`: 152.4 bits at `2^23`, from 155.2 (computed). In ADPS16's quantum core-SVP model it gives 113.42 bits at κ = 29 and 118.98 at κ = 30, against 116.07 and 121.90 before, so a post-quantum 120-bit target needs κ = 31, 124.55 bits (computed with `msis_cost.py`'s model in unit 9, and asserted by no script; `AUDIT.md`, decision 1).

## What the owner decided

1. **Lift the cap with this design.** The owner's request names SuperNeo's refresh (2026-11-10: "we need the refresh so we dont have a 64 fold cap limit. so you need to update Lean and then also Rust. copy or port as much as required from Nightstream").
2. **The split stays SuperNeo's, sign-magnitude base 2** (the owner, 2026-11-10: "keep the same as nighstream"). The alternatives were computed the same day at `2^18`: balanced ternary, base 3 with digits in `{−1, 0, 1}`, needs 10 children and a refresh proof of 129,552 bytes, with the error `2^−120.64` at `2^23`; base 5 with digits in `{−2, …, 2}` needs 7 children and 93,024 bytes, at `2^−120.23`, with a second range in the sum-check; base 7 needs 6 and misses 120 bits, at `2^−119.89`. Eight children with digits in `{−1, 0, 1}` hold at most 255 in base 2 and 3,280 in base 3, against 24,528 at depth 64. `K` stays 15, not SuperNeo's 16, because 15 holds v1's slots (section 3, "Children").

The units built two defaults that no recorded word of the owner's confirms:

- The cap on a slot's depth stays 64, SuperNeo's and DR-018's `L`. With 16 children it could reach 178 (computed: `17 · 336 + 178 · 336 ≤ 2^16 − 1`), for fewer refreshes and an MSIS bound of about `2^28.3` (inferred).
- The final proof carries both slots' witnesses, each up to its live columns.

## Open

- **`σ` is not needed.** Unit 1's extraction needs one value of `σ`, so its 7 units over `C` could go (Lean, `refresh_step_tree_extract` takes any nonempty set of `σ`). V1RefreshErrors keeps arity 8 so that it states this record's 33 units.
- **The refresh's tag reuses the light step's parameter words**, `k = 1` among them, the one fresh instance a fold takes. The pattern alone separates the two tags (unit 3a). That is sound, since DR-008's tag binds the pattern, but a reader may take `k` for the fold's 16 inputs.
- **The executable split leaves the top digit unreduced, and the specification reduces it mod 2.** The two agree whenever every coefficient is below `2^15`, which completeness assumes; above it the executable children still recombine, but the top child's norm can exceed 1, so the refresh is rejected (unit 3b).
- **No vector catches a top digit reduced by mistake.** An honest coefficient stays below `2^15`, so the top digit is 0 or 1 whether it is reduced or not; only a Rust unit test catches it (unit 4). A rejection vector with a coefficient of `2^15` would.
- **Rust's `Backend` gained a required method**, `open_refresh`, with `SPI_VERSION` left at 1, as DR-015's breaking changes were handled (unit 4).
- **The lattice estimator's verdict at `2^27.12`, settled 2026-11-10.** At κ = 29 and `m = 2^23` it gives 152.38 bits by its default model, 124.98 in ADPS16's classical core-SVP model and 113.42 in its quantum one; κ = 30 gives 118.98 and κ = 31 124.55 in the quantum model (the estimator at `3e48ef42`, Sage 10.9, `msis_estimates.json`; `refresh_security.py` asserts them). So the refresh meets DR-012's 120 bits at v1's κ in both classical models, and a post-quantum target needs κ = 31, where the run's bound before DR-020 needed κ = 30 (AUDIT, decision 1).
- **A refresh proof of zeros passes the refresh verifier.** From slot 1 at its start, the initial accumulator, a refresh proof of all zeros is accepted by the refresh verifier, and the IVC's final check rejects it (`vectors/ivc/ivc_v1.json`, case `refresh_of_zeros`, unit 8). Knowledge comes from the final check, as for a light step.
- **The golden refresh step is accepted, not honest.** An honest refresh at `2^20` is out of Lean's reach, as an honest light step is (DR-018, 6a), so the package's golden refresh proof comes from a simulator: SplitMix64 words, with child 0 set so that the children recombine and the fresh claim of `C` set so that the final check holds. The refresh verifier accepts it and every row of the refresh circuit's assembly holds on it, but no witness opens its output (unit 7). Honest refresh steps are Rust's, in `vectors/ivc/`.
- **`vectors/params/v1.json` does not hold this record's MSIS bound.** Its `/msis/chain/beta` is `V1FoldChain`'s 115,605,504, so `v1_security.py` and `SPEC.md`'s parameters table show the bound of a slot's light folds, not the IVC's 145,880,448.
- **CI's cost.** The Lean job's `pgl-package` peaks at 9.58 GB on runners that have lost their connection at 2.4 GB, and the Rust job's `ivc_check.py` takes about 12 minutes (Cost).

## Sources

- SuperNeo at `577ca95` (2026-11-10): `SPEC.md` sections 2.5, 3, 8 and Algorithms 3, 4, 6; `wiki/architecture/lifecycle.md`; `decisions/terminal-verifier-depth-bound.md`; `formal/nightstream-fprime/NightstreamFPrime/Spec/Folding/Refresh/`, `Spec/Folding/Schedule.lean`, `Lifecycle/BoundedDepth/State.lean`, `Layout/BoundedDepth/DepthGuard.lean`; `crates/nightstream/src/folding/{bounded_depth,pi_dec}.rs`.
- DR-001, DR-002, DR-004, DR-008, DR-010, DR-012, DR-015, DR-017, DR-018.
- `paper/checks/refresh_security.py`, `msis_cost.py`, `v1_security.py`.
