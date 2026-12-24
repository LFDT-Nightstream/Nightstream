import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Sound
import tests.V1.AccumulationCompiledV1
import tests.Meta.AxiomAudit

/-!
# Knowledge soundness of the compiled accumulation step at v1

Paper: ePrint 2025/753, Construction 10.4 and Theorem 10.3. Decision records:
`paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1, and
`paper/decisions/DR-041-refresh-certificate.md`. The instance of `CompiledStep.compiled_sound`
at `v1Compiled`, the code of dimension `2^19` and length `2^23`, and DR-008's sponge of rate 12
and capacity 4 over `q = 2^64 − 59`, with every side condition discharged and its error evaluated
in exact rational arithmetic. The hypotheses left
are the system's degree and the adversary's query bound: the challenge field has `q^4` elements
because it has coordinates of length 4, and the five capacities need not differ.

* `v1Compiled_sizes`, `v1Blocks`, `v1Compiled_stageBound`: the squeezes of 6532, 4 and 164
  elements differ, take 545, 1 and 14 blocks, and have at most `1633 q^6528`, `33 + 2^29` and
  `v1MidBound` bad lists.
* `v1_compiled_soundWithin`: `SoundWithin` at `soundError`, the exact error.
* `v1EscRate`, `v1SoundRate`, `v1SoundError_le`: at `N ≤ B ≤ 2^128` queries the error is at most
  `N · v1SoundRate B`.
* At `2^64` queries: the escapes below `2^-124` (`v1EscTerm`), the head squeeze below `2^-117`,
  a round's below `2^-126`, the mid's between `2^-57` and `3/4 · 2^-56` (`v1SqueezeTerms`).
* `v1SoundError_le_work`: at most `N · 2^-120` up to `2^123` queries. `v1SoundError_ge`,
  `v1SoundError_exceeds`: above `N · 2^-120` at `2^124`, where the collisions of the head
  squeeze's 545 blocks add to the shift queries' miss. `v1SoundError_tolerates`: below
  `2^-64`, `2^-56`, `2^-40` at `2^56`, `2^64`, `2^80` queries.
* `v1_compiled_sound`: `SoundWithin` at `(N + c) · 2^-120`, `c = ⌊(69κ + 467)/12⌋ + 5550` the
  verifier's calls. `v1_compiled_advantage`: below `2^-56` at `2^64` queries in all.
* `V1CompiledSound`, `V1CompiledAdvantage`: the two statements as targets, for every challenge
  field with coordinates of length 4, every system of degree at most `7` and every capacities.
-/

namespace ProtogaLattice.Tests.AccumulationCompiledSound

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.HashTree ProtogaLattice.RoK.Duplex
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Compression
  ProtogaLattice.Tests.AccumulationSound ProtogaLattice.Tests.AccumulationCompiledV1

local notation "Q" => ProtogaLattice.Params.v1Modulus

variable (K : Type) [Field K] [Fintype K] [DecidableEq K] [Algebra (ZMod Q) K] {κ : ℕ}
  (S : EquationSystem (ZMod Q) 25 κ (2 ^ 19)) (coords : K ≃ₗ[ZMod Q] (Fin 4 → ZMod Q))
  (T : V1Tags)

omit [Fintype K] [DecidableEq K] in
/-- The three squeeze sizes differ: 6532, 4 and 164 elements. -/
theorem v1Compiled_sizes :
    (v1Compiled K S coords T).headSize ≠ (v1Compiled K S coords T).acc.width ∧
      (v1Compiled K S coords T).headSize ≠ (v1Compiled K S coords T).midSize ∧
      (v1Compiled K S coords T).acc.width ≠ (v1Compiled K S coords T).midSize := by
  rw [v1Compiled_headSize, v1Compiled_midSize, v1Compiled_width]
  norm_num

theorem v1Blocks :
    squeezeBlocks 12 6532 = 545 ∧ squeezeBlocks 12 4 = 1 ∧ squeezeBlocks 12 164 = 14 := by
  simp [squeezeBlocks]

omit [DecidableEq K] in
/-- The bad lists of each squeeze at v1: the head's, a round's and the mid's bound. -/
theorem v1Compiled_stageBound :
    (v1Compiled K S coords T).stageBound ((2 : ℚ) ^ 23 / Fintype.card K)
        (v1Compiled K S coords T).headSize = 1633 * Q ^ 6528 ∧
      (v1Compiled K S coords T).stageBound ((2 : ℚ) ^ 23 / Fintype.card K)
        (v1Compiled K S coords T).acc.width = 33 + 2 ^ 29 ∧
      (v1Compiled K S coords T).stageBound ((2 : ℚ) ^ 23 / Fintype.card K)
        (v1Compiled K S coords T).midSize = v1MidBound := by
  obtain ⟨h₁, h₂, h₃⟩ := v1Compiled_sizes K S coords T
  refine ⟨?_, ?_, ?_⟩
  · rw [CompiledStep.stageBound_headSize _ _ h₁ h₂, v1Compiled_headBound]
  · rw [CompiledStep.stageBound_width _ _ h₁.symm h₃, v1Compiled_roundBound]
    norm_num
  · rw [CompiledStep.stageBound_midSize _ _ h₂.symm h₃.symm, v1Compiled_midBound_eq]

/-- **The compiled step at v1 is sound within `soundError`**, for a system of degree at most
`7`, at rate 12 and the pair error `2^23/|K|`. -/
theorem v1_compiled_soundWithin (hS : S.degree ≤ 7) :
    (v1Compiled K S coords T).SoundWithin v1StepCode (v1StepCorrector K) 12 fun N =>
      (((v1Compiled K S coords T).soundError 12 ((2 : ℚ) ^ 23 / Fintype.card K)
        (N + (v1Compiled K S coords T).verifyCalls 12) : ℚ) : ℝ) :=
  CompiledStep.compiled_sound (v1Compiled_code K S coords T) (v1StepParams_hasDist K S)
    (by change 2 * 3932160 < _; norm_num) (v1StepCorrector_isErasureCorrector K S) hS
    (by positivity) (v1StepParams_agreement K S) (by norm_num)
    (by rw [v1Compiled_midSize]; norm_num) (v1Compiled_fresh K S coords T).1
    (v1Compiled_fresh K S coords T).2.1 (v1Compiled_fresh K S coords T).2.2
    (v1Compiled_acc K S coords T).1 (v1Compiled_acc K S coords T).2.1
    (v1Compiled_acc K S coords T).2.2.1 (v1Compiled_val K S coords T).1
    (v1Compiled_val K S coords T).2

/-! ## The error at `N` queries -/

/-- The rate per query of the escapes at `B` queries: the capacity collisions at five roots, and
the digest events of the fresh tree and of the accumulators' tree, both of arity 3 with one old
accumulator. -/
def v1EscRate (B : ℕ) : ℚ :=
  ((B + 5 : ℕ) : ℚ) / (Q ^ 4 - 1 : ℕ) + ((5 * B + 8 : ℕ) : ℚ) / (Q ^ 4 : ℕ) +
    ((6 * B + 10 : ℕ) : ℚ) / (Q ^ 4 : ℕ)

/-- The rate per query of `soundError` at v1 and `B` queries: the escapes, the head squeeze of
6532 elements, a round's of 4 and the mid's of 164, at their densities. -/
def v1SoundRate (B : ℕ) : ℚ :=
  v1EscRate B + squeezeRate Q 12 4 6532 (1633 / (Q ^ 4 : ℕ)) B +
    squeezeRate Q 12 4 4 (((33 + 2 ^ 29 : ℕ) : ℚ) / (Q ^ 4 : ℕ)) B +
    squeezeRate Q 12 4 164 v1MidDensity B

omit [Fintype K] [DecidableEq K] in
theorem v1Compiled_soundRate (δh δr δm : ℚ) (B : ℕ) :
    (v1Compiled K S coords T).soundRate 12 δh δr δm B =
      v1EscRate B + squeezeRate Q 12 4 6532 δh B + squeezeRate Q 12 4 4 δr B +
        squeezeRate Q 12 4 164 δm B := by
  rw [CompiledStep.soundRate, CompiledStep.escRate, v1Compiled_headSize, v1Compiled_midSize,
    v1Compiled_width, card_v1Field, v1EscRate]
  rfl

theorem v1Modulus_pos : (0 : ℚ) < (Q : ℕ) := by
  exact_mod_cast (Fact.out : Nat.Prime Q).pos

omit [DecidableEq K] in
/-- **The error at v1 is linear in the queries.** At `N ≤ B ≤ 2^128` queries, `soundError` is at
most `N · v1SoundRate B`. -/
theorem v1SoundError_le {N B : ℕ} (hN : N ≤ B) (hB : B ≤ 2 ^ 128) :
    (v1Compiled K S coords T).soundError 12 ((2 : ℚ) ^ 23 / Fintype.card K) N ≤
      N * v1SoundRate B := by
  have hq := v1Modulus_pos
  obtain ⟨hh, hr, hm⟩ := v1Compiled_stageBound K S coords T
  obtain ⟨b₁, b₂, b₃⟩ := v1Blocks
  have hroom : ∀ b ≤ 545, b * (B + b) < Fintype.card (ZMod Q) ^ 12 * Fintype.card (ZMod Q) ^ 4 := by
    intro b hb
    have h16 : 545 * (2 ^ 128 + 545) < Q ^ 12 * Q ^ 4 := by rw [Params.v1Modulus_eq]; norm_num
    rw [card_v1Field]
    calc b * (B + b) ≤ 545 * (2 ^ 128 + 545) := Nat.mul_le_mul hb (Nat.add_le_add hB hb)
      _ < Q ^ 12 * Q ^ 4 := h16
  have h := (v1Compiled K S coords T).soundError_le_mul (r := 12)
    (err := (2 : ℚ) ^ 23 / Fintype.card K) (δh := 1633 / (Q ^ 4 : ℕ))
    (δr := ((33 + 2 ^ 29 : ℕ) : ℚ) / (Q ^ 4 : ℕ)) (δm := v1MidDensity) hN
    (hB.trans (v1Compiled_room le_rfl).2.1) (v1Compiled_room (le_refl (2 ^ 128))).2.2.2.1
    (by norm_num) (v1Compiled_fresh K S coords T).2.1 (v1Compiled_acc K S coords T).2.1
    (by
      rw [hh, v1Compiled_headSize, card_v1Field]
      push_cast
      rw [div_mul_eq_mul_div, le_div_iff₀ (pow_pos hq 4)]
      apply le_of_eq
      ring)
    (by
      rw [hr, v1Compiled_width, card_v1Field]
      push_cast
      rw [div_mul_cancel₀ _ (pow_pos hq 4).ne'])
    (by
      rw [hm, v1Compiled_midSize, card_v1Field]
      exact Nat.floor_le (mul_nonneg v1MidDensity_nonneg (pow_nonneg hq.le 164)))
    (by rw [v1Compiled_headSize, b₁]; exact hroom 545 le_rfl)
    (by rw [v1Compiled_width, b₂]; exact hroom 1 (by norm_num))
    (by rw [v1Compiled_midSize, b₃]; exact hroom 14 (by norm_num))
  rwa [v1Compiled_soundRate] at h

/-! ## The terms at `2^64` queries -/

theorem v1EscTerm : (2 : ℚ) ^ 64 * v1EscRate (2 ^ 64) < 1 / 2 ^ 124 := by
  rw [v1EscRate, Params.v1Modulus_eq]
  norm_num

/-- The squeezes at `2^64` queries: the head's and a round's are their collisions, the mid's is
the shift queries' miss, between `2^-57` and `3/4 · 2^-56`. -/
theorem v1SqueezeTerms :
    (2 : ℚ) ^ 64 * squeezeRate Q 12 4 6532 (1633 / (Q ^ 4 : ℕ)) (2 ^ 64) < 1 / 2 ^ 117 ∧
      (2 : ℚ) ^ 64 * squeezeRate Q 12 4 4 (((33 + 2 ^ 29 : ℕ) : ℚ) / (Q ^ 4 : ℕ)) (2 ^ 64) <
        1 / 2 ^ 126 ∧
      (2 : ℚ) ^ 64 * squeezeRate Q 12 4 164 v1MidDensity (2 ^ 64) < 3 / 4 * (1 / 2 ^ 56) ∧
      1 / 2 ^ 57 < (2 : ℚ) ^ 64 * squeezeRate Q 12 4 164 v1MidDensity (2 ^ 64) := by
  obtain ⟨b₁, b₂, b₃⟩ := v1Blocks
  simp only [squeezeRate, b₁, b₂, b₃, v1MidDensity]
  rw [Params.v1Modulus_eq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> norm_num

/-! ## The queries the bound tolerates -/

theorem v1SoundRate_lt : v1SoundRate (2 ^ 123) < 1 / 2 ^ 120 := by
  obtain ⟨b₁, b₂, b₃⟩ := v1Blocks
  simp only [v1SoundRate, v1EscRate, squeezeRate, b₁, b₂, b₃, v1MidDensity]
  rw [Params.v1Modulus_eq]
  norm_num

omit [DecidableEq K] in
/-- **120 bits of work over advantage.** Up to `2^123` queries the error is at most
`N · 2^-120`. -/
theorem v1SoundError_le_work {N : ℕ} (hN : N ≤ 2 ^ 123) :
    (v1Compiled K S coords T).soundError 12 ((2 : ℚ) ^ 23 / Fintype.card K) N ≤
      N * (1 / 2 ^ 120) :=
  (v1SoundError_le K S coords T hN (by norm_num)).trans
    (mul_le_mul_of_nonneg_left v1SoundRate_lt.le (Nat.cast_nonneg _))

omit [DecidableEq K] in
theorem v1SoundError_tolerates :
    (v1Compiled K S coords T).soundError 12 ((2 : ℚ) ^ 23 / Fintype.card K) (2 ^ 56) <
        1 / 2 ^ 64 ∧
      (v1Compiled K S coords T).soundError 12 ((2 : ℚ) ^ 23 / Fintype.card K) (2 ^ 64) <
        1 / 2 ^ 56 ∧
      (v1Compiled K S coords T).soundError 12 ((2 : ℚ) ^ 23 / Fintype.card K) (2 ^ 80) <
        1 / 2 ^ 40 := by
  obtain ⟨b₁, b₂, b₃⟩ := v1Blocks
  refine ⟨(v1SoundError_le K S coords T le_rfl (by norm_num)).trans_lt ?_,
    (v1SoundError_le K S coords T le_rfl (by norm_num)).trans_lt ?_,
    (v1SoundError_le K S coords T le_rfl (by norm_num)).trans_lt ?_⟩ <;>
  · simp only [v1SoundRate, v1EscRate, squeezeRate, b₁, b₂, b₃, v1MidDensity]
    rw [Params.v1Modulus_eq]
    norm_num

/-- The collisions' rate per query of a draw of `b` blocks at `N` queries. -/
def v1Collide (b N : ℕ) : ℚ :=
  ((b * ((2 * (N + b) + 1) * Q ^ 12) : ℕ) : ℚ) / (Q ^ 12 * Q ^ 4 - N - b + 1 : ℕ)

omit [DecidableEq K] in
/-- The error is at least `N` times the three squeezes' collisions and the mid squeeze's
density, less one list. -/
theorem v1SoundError_ge (N : ℕ) :
    N * (v1Collide 545 N + v1Collide 1 N + v1Collide 14 N +
        (v1MidDensity - 1 / (Q : ℚ) ^ 164)) ≤
      (v1Compiled K S coords T).soundError 12 ((2 : ℚ) ^ 23 / Fintype.card K) N := by
  have hq := v1Modulus_pos
  have hqn := (Fact.out : Nat.Prime Q).pos
  obtain ⟨hh, hr, hm⟩ := v1Compiled_stageBound K S coords T
  obtain ⟨b₁, b₂, b₃⟩ := v1Blocks
  have hwalk : ∀ b βb, 0 < b → (N : ℚ) * v1Collide b N ≤ walkError (Q ^ 12) (Q ^ 4) N b βb := by
    intro b βb hb
    refine le_trans (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _))
      (mul_div_le_walkError (Q ^ 12) (Q ^ 4) N b βb hb (Nat.pow_pos hqn) (Nat.pow_pos hqn))
    exact le_add_of_nonneg_right (div_nonneg (Nat.cast_nonneg _) (by positivity))
  have hmid := mul_div_le_walkError (Q ^ 12) (Q ^ 4) N 14 (v1MidBound * Q ^ 4) (by norm_num)
    (Nat.pow_pos hqn) (Nat.pow_pos hqn)
  have hfloor : v1MidDensity * (Q : ℚ) ^ 164 < v1MidBound + 1 := Nat.lt_floor_add_one _
  have hshare : v1MidDensity - 1 / (Q : ℚ) ^ 164 ≤
      ((v1MidBound * Q ^ 4 : ℕ) : ℚ) / ((Q ^ 12 : ℕ) : ℚ) ^ 14 := by
    have h164 : (0 : ℚ) < (Q : ℚ) ^ 164 := pow_pos hq 164
    have heq : ((v1MidBound * Q ^ 4 : ℕ) : ℚ) / ((Q ^ 12 : ℕ) : ℚ) ^ 14 =
        (v1MidBound : ℚ) / (Q : ℚ) ^ 164 := by
      push_cast
      rw [div_eq_div_iff (by positivity) (by positivity)]
      ring
    rw [heq, le_div_iff₀ h164, sub_mul, one_div, inv_mul_cancel₀ h164.ne']
    linarith
  have hmid' : (N : ℚ) * (v1Collide 14 N + (v1MidDensity - 1 / (Q : ℚ) ^ 164)) ≤
      walkError (Q ^ 12) (Q ^ 4) N 14 (v1MidBound * Q ^ 4) :=
    le_trans (mul_le_mul_of_nonneg_left (add_le_add le_rfl hshare) (Nat.cast_nonneg _)) hmid
  have hesc := permEscapeSum_nonneg ((v1Compiled K S coords T).compiledEscBound 12 5)
    (Q ^ 12 * Q ^ 4) 0 N
  rw [CompiledStep.soundError, hh, hr, hm, v1Compiled_headSize, v1Compiled_width,
    v1Compiled_midSize]
  simp only [squeezeError, b₁, b₂, b₃, card_v1Field, Nat.reduceMul, Nat.reduceSub]
  have hsplit : (N : ℚ) * (v1Collide 545 N + v1Collide 1 N + v1Collide 14 N +
        (v1MidDensity - 1 / (Q : ℚ) ^ 164)) =
      N * v1Collide 545 N + N * v1Collide 1 N +
        N * (v1Collide 14 N + (v1MidDensity - 1 / (Q : ℚ) ^ 164)) := by
    ring
  rw [hsplit]
  exact add_le_add (add_le_add (le_add_of_nonneg_of_le hesc (hwalk 545 _ (by norm_num)))
    (hwalk 1 _ (by norm_num))) hmid'

omit [DecidableEq K] in
/-- **The threshold is `2^123` queries.** At `2^124` queries the error is above
`2^124 · 2^-120`: the head squeeze's 545 blocks collide at a rate of `1090 N/q^4` a query. -/
theorem v1SoundError_exceeds :
    (2 : ℚ) ^ 124 * (1 / 2 ^ 120) <
      (v1Compiled K S coords T).soundError 12 ((2 : ℚ) ^ 23 / Fintype.card K) (2 ^ 124) := by
  refine lt_of_lt_of_le ?_ (v1SoundError_ge K S coords T (2 ^ 124))
  simp only [v1Collide, v1MidDensity]
  rw [Params.v1Modulus_eq]
  norm_num

/-! ## Knowledge soundness at v1 -/

/-- **Knowledge soundness of the compiled accumulation step at v1** (ePrint 2025/753,
Theorem 10.3). For a system of `2^25` equations of degree at most `7` in `2^19` witness
variables over `q = 2^64 − 59`, words of length `2^23`, a challenge field with coordinates of
length 4, and DR-008's sponge of rate 12 and capacity 4:
every adversary of at most `N` forward and backward queries to the permutation outputs a
statement, a new accumulator and a proof that the verifier accepts and from whose outcome the
extractor fails on at most an `(N + c) · 2^-120` share of the permutations, where
`c = ⌊(69κ + 467)/12⌋ + 5550` bounds the verifier's own calls, 5634 at `κ = 8`. The bound is
`soundError` up to `2^123` queries (`v1SoundError_le_work`) and above `1` past `2^120`. -/
theorem v1_compiled_sound (hS : S.degree ≤ 7) :
    (v1Compiled K S coords T).SoundWithin v1StepCode (v1StepCorrector K) 12 fun N =>
      ((N + ((69 * κ + 467) / 12 + 5550) : ℕ) : ℝ) * (1 / 2 ^ 120) := by
  classical
  intro N A hA
  by_cases hN : N + ((69 * κ + 467) / 12 + 5550) ≤ 2 ^ 123
  · refine (v1_compiled_soundWithin K S coords T hS N A hA).trans ?_
    have h := (Rat.cast_le (K := ℝ)).mpr (v1SoundError_le_work K S coords T hN)
    rw [v1Compiled_verifyCalls]
    push_cast at h ⊢
    exact h
  · have hfact : (0 : ℝ) < (Fintype.card (Block (ZMod Q) 12 4)).factorial := by
      exact_mod_cast Nat.factorial_pos _
    have hone : (#{σ : Perm (Block (ZMod Q) 12 4) |
        (v1Compiled K S coords T).Fails v1StepCode (v1StepCorrector K) A σ} : ℝ) /
        (Fintype.card (Block (ZMod Q) 12 4)).factorial ≤ 1 := by
      rw [div_le_one hfact]
      exact_mod_cast (card_le_univ _).trans_eq Fintype.card_perm
    refine hone.trans ?_
    have hbig : (2 : ℝ) ^ 123 ≤ ((N + ((69 * κ + 467) / 12 + 5550) : ℕ) : ℝ) := by
      exact_mod_cast (not_le.mp hN).le
    calc (1 : ℝ) ≤ (2 : ℝ) ^ 123 * (1 / 2 ^ 120) := by norm_num
      _ ≤ _ := mul_le_mul_of_nonneg_right hbig (by positivity)

open Classical in
/-- **The advantage at `2^64` queries.** An adversary whose queries and the verifier's calls
number at most `2^64` makes the compiled step fail on less than a `2^-56` share of the
permutations. -/
theorem v1_compiled_advantage (hS : S.degree ≤ 7) {N : ℕ}
    {A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
      ((v1Compiled K S coords T).Statement ×
        AccInstance (v1Compiled K S coords T).acc.Digest K 25 κ 23 ×
        (v1Compiled K S coords T).Proof)}
    (hA : A.QueryBound N) (hN : N + ((69 * κ + 467) / 12 + 5550) ≤ 2 ^ 64) :
    (#{σ : Perm (Block (ZMod Q) 12 4) |
        (v1Compiled K S coords T).Fails v1StepCode (v1StepCorrector K) A σ} : ℝ) /
        (Fintype.card (Block (ZMod Q) 12 4)).factorial < 1 / 2 ^ 56 := by
  refine (v1_compiled_soundWithin K S coords T hS N A hA).trans_lt ?_
  rw [v1Compiled_verifyCalls]
  have hle := (v1SoundError_le K S coords T (B := 2 ^ 64) hN (by norm_num)).trans
    (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hN) ?_)
  · have hlt : ((2 ^ 64 : ℕ) : ℚ) * v1SoundRate (2 ^ 64) < 1 / 2 ^ 56 := by
      obtain ⟨b₁, b₂, b₃⟩ := v1Blocks
      simp only [v1SoundRate, v1EscRate, squeezeRate, b₁, b₂, b₃, v1MidDensity]
      rw [Params.v1Modulus_eq]
      norm_num
    have h := (Rat.cast_lt (K := ℝ)).mpr (hle.trans_lt hlt)
    push_cast at h ⊢
    exact h
  · obtain ⟨b₁, b₂, b₃⟩ := v1Blocks
    simp only [v1SoundRate, v1EscRate, squeezeRate, b₁, b₂, b₃, v1MidDensity]
    rw [Params.v1Modulus_eq]
    norm_num

/-- **Knowledge soundness of the compiled accumulation step at v1, with every side condition
discharged.** For every challenge field `K` with coordinates of length 4 over `q = 2^64 − 59`,
every system `S` of `2^25` equations of degree at most `7` in `2^19` witness variables and every
choice `T` of capacities: `v1Compiled` is sound within `(N + c) · 2^-120` for `v1StepCode` and
`v1StepCorrector`, with `c = ⌊(69κ + 467)/12⌋ + 5550` the verifier's calls. The share is of the
permutations of DR-008's sponge of rate 12 and capacity 4, against an adversary of at most `N`
forward and backward queries. The hypothesis is the system's degree. The bound is at least `1`
once `N + c ≥ 2^120`. -/
def V1CompiledSound : Prop :=
  ∀ (K : Type) [Field K] [Fintype K] [DecidableEq K] [Algebra (ZMod Q) K] {κ : ℕ}
    (S : EquationSystem (ZMod Q) 25 κ (2 ^ 19)) (coords : K ≃ₗ[ZMod Q] (Fin 4 → ZMod Q))
    (T : V1Tags), S.degree ≤ 7 →
    (v1Compiled K S coords T).SoundWithin v1StepCode (v1StepCorrector K) 12 fun N =>
      ((N + ((69 * κ + 467) / 12 + 5550) : ℕ) : ℝ) * (1 / 2 ^ 120)

theorem v1CompiledSound : V1CompiledSound :=
  fun K _ _ _ _ _ S coords T hS => v1_compiled_sound K S coords T hS

open Classical in
/-- **The advantage against the compiled accumulation step at v1 at `2^64` queries.** For every
challenge field `K` with coordinates of length 4, every system of degree at most `7` and every
choice of capacities: an adversary whose `N` queries and the verifier's `⌊(69κ + 467)/12⌋ + 5550`
calls number at most `2^64` makes `v1Compiled` fail on less than a `2^-56` share of the
permutations. The bound is `2^-56` and not `2^-120`: the error grows with the queries. -/
def V1CompiledAdvantage : Prop :=
  ∀ (K : Type) [Field K] [Fintype K] [DecidableEq K] [Algebra (ZMod Q) K] {κ : ℕ}
    (S : EquationSystem (ZMod Q) 25 κ (2 ^ 19)) (coords : K ≃ₗ[ZMod Q] (Fin 4 → ZMod Q))
    (T : V1Tags), S.degree ≤ 7 →
    ∀ {N : ℕ} {A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
        ((v1Compiled K S coords T).Statement ×
          AccInstance (v1Compiled K S coords T).acc.Digest K 25 κ 23 ×
          (v1Compiled K S coords T).Proof)},
      A.QueryBound N → N + ((69 * κ + 467) / 12 + 5550) ≤ 2 ^ 64 →
      (#{σ : Perm (Block (ZMod Q) 12 4) |
          (v1Compiled K S coords T).Fails v1StepCode (v1StepCorrector K) A σ} : ℝ) /
          (Fintype.card (Block (ZMod Q) 12 4)).factorial < 1 / 2 ^ 56

theorem v1CompiledAdvantage : V1CompiledAdvantage :=
  fun K _ _ _ _ _ S coords T hS _ _ hA hN => v1_compiled_advantage K S coords T hS hA hN

#audit_axioms ProtogaLattice.Tests.AccumulationCompiledSound.v1Compiled_sizes
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledSound.v1Blocks
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledSound.v1Compiled_stageBound
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledSound.v1_compiled_soundWithin
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledSound.v1Compiled_soundRate
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledSound.v1Modulus_pos
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledSound.v1SoundError_le
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledSound.v1EscTerm
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledSound.v1SqueezeTerms
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledSound.v1SoundRate_lt
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledSound.v1SoundError_le_work
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledSound.v1SoundError_tolerates
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledSound.v1SoundError_ge
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledSound.v1SoundError_exceeds
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledSound.v1_compiled_sound
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledSound.v1_compiled_advantage
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledSound.v1CompiledSound
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledSound.v1CompiledAdvantage

end ProtogaLattice.Tests.AccumulationCompiledSound
