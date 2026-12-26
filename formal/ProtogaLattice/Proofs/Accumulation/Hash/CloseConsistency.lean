import ProtogaLattice.Proofs.Accumulation.Hash.SystematicConsistency

/-!
# The claims on an accumulator as one linear form in its coefficients and one opening of its message

Paper: ePrint 2025/753, Definitions 3.6 and 5.6. Decision record:
`paper/decisions/DR-041-refresh-certificate.md`, sections 1 and 2.

Two tables are fixed: the message `w` and a coefficient vector `c`, each of `k = 2^κ` cells of
`K`. The claims are the evaluation claim `û(α) = µ` on the codeword `u = Enc(w)` and `t` symbols
`s` of it at the positions `pos`. After both tables are fixed, a point `ρ` of `E^κ` and a
batching challenge `γ` of `E` are drawn, for a subfield `E` of `K`. The check is one opening of
`w` at `ρ` and one linear form in `c`.

* `EvaluatesOn g C`: the code `C` sends the systematic message of `c` to the values of
  `∑_m c_m X^m` on the points `g^i`. `evaluatesOn_rs` is the Reed-Solomon code over `K` on the
  points `g^i`, and `evaluatesOn_extend` is the extension to `K` of the Reed-Solomon code over a
  subfield `F`, with `g` in `F`.
* `mleVal_encode_sysMessage`: for such a code the evaluation claim is the linear form in `c` with
  the product weights `powerWeight g α`.
* `jointForms`, `jointTargets`: the `t + 2` linear forms in `c` and their targets. Form 0 is the
  consistency form with the target `w̃(ρ)`, form 1 the evaluation claim with the target `µ`, and
  form `i + 2` the symbol at `pos i` with the target `s i`.
* `JointClaim`: `w` is the systematic message of `c`, the evaluation claim holds of `Enc(w)`, and
  `Enc(w)` has the symbols `s` at the positions.
* `jointAccepts`: the forms batched with the powers of `γ` equal the batched targets.
* `jointAccepts_of_claim`: perfect completeness.
* `exists_jointForm_ne`: when the claim fails, at each `ρ` outside the consistency check's bad
  set one of the `t + 2` forms misses its target.
* `card_jointAccepting_le`, `jointAccepting_density_le`: when the claim fails, the check accepts
  at no more than `κ · |E|^(κ−1) · |E| + |E|^κ · (t + 1)` of the `|E|^(κ+1)` challenges, a
  fraction `(κ + t + 1) / |E|`.
* `jointClaim_of_accepts`: outside `jointExceptions`, a set of that density, acceptance gives the
  claim.
* `joint_v1_error_lt`: with `|E| = q^2` at v1, `κ = 21` and `t = 140`, the fraction is below
  `2^(−120)`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset Polynomial ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.Exec

variable {F K : Type*} [Field F] [Field K] [Algebra F K] {κ ν t : ℕ}

/-- The code sends the systematic message of a coefficient vector `c` to the values of
`∑_m c_m X^m` on the points `g^i`. -/
def EvaluatesOn (g : K) (C : LinearCode K (2 ^ κ) ν) : Prop :=
  ∀ (c : Fin (2 ^ κ) → K) (b : Fin ν → Bool),
    C.encode (sysMessage g c) b = ∑ m : Fin (2 ^ κ), c m * (g ^ (binEquiv ν b : ℕ)) ^ (m : ℕ)

/-- The Reed-Solomon code over `K` on the points `g^i`. -/
theorem evaluatesOn_rs (g : K) (hk : 2 ^ κ ≤ 2 ^ ν)
    (hx : Function.Injective (ReedSolomon.geomPoints g (2 ^ ν))) :
    EvaluatesOn g (ReedSolomon.code (ReedSolomon.geomPoints g (2 ^ ν)) hx hk).onCube := by
  intro c b
  rw [LinearCode.onCube_encode, cubeWord_apply, ← eval_coeffPoly]
  have h := congrFun (rsEncode_eval g hk hx (degree_coeffPoly_lt c)) (binEquiv ν b)
  rw [← h]
  exact congrArg (fun v => ReedSolomon.encode (ReedSolomon.geomPoints g (2 ^ ν)) hk v
    (binEquiv ν b)) (funext (sysMessage_apply g c))

/-- The extension to `K` of the Reed-Solomon code over `F` on the points `g^i`. -/
theorem evaluatesOn_extend (g : F) (hk : 2 ^ κ ≤ 2 ^ ν)
    (hx : Function.Injective (ReedSolomon.geomPoints g (2 ^ ν))) :
    EvaluatesOn (algebraMap F K g)
      ((ReedSolomon.code (ReedSolomon.geomPoints g (2 ^ ν)) hx hk).extend K).onCube := by
  have hlift : liftWord K (ReedSolomon.geomPoints g (2 ^ ν)) =
      ReedSolomon.geomPoints (algebraMap F K g) (2 ^ ν) :=
    funext fun i => map_pow (algebraMap F K) g i
  have hx' : Function.Injective (ReedSolomon.geomPoints (algebraMap F K g) (2 ^ ν)) :=
    hlift ▸ ReedSolomon.liftWord_points_injective hx
  intro c b
  rw [← evaluatesOn_rs (algebraMap F K g) hk hx' c b, LinearCode.onCube_encode,
    LinearCode.onCube_encode]
  refine congrArg (fun u => cubeWord ν u b) ?_
  show extendEnc K (ReedSolomon.encode (ReedSolomon.geomPoints g (2 ^ ν)) hk) _ = _
  rw [ReedSolomon.extendEnc_encode, hlift]
  rfl

section Forms

variable {g : K} {C : LinearCode K (2 ^ κ) ν}

/-- **The evaluation claim on the coefficients**: the linear form with the product weights. -/
theorem mleVal_encode_sysMessage (hC : EvaluatesOn g C) (c : Fin (2 ^ κ) → K) (α : Fin ν → K) :
    mleVal (C.encode (sysMessage g c)) α = ∑ m : Fin (2 ^ κ), c m * powerWeight g α m := by
  rw [show C.encode (sysMessage g c) =
      cubeWord ν fun i : Fin (2 ^ ν) => (coeffPoly c).eval (g ^ (i : ℕ)) from
    funext fun b => by rw [hC c b, cubeWord_apply, eval_coeffPoly],
    mleVal_eval_geomPoints g (degree_coeffPoly_lt c) α, sum_coeffPoly_range]

variable (g) in
/-- The `t + 2` linear forms in the coefficients: the consistency form at `ρ`, the evaluation
claim at `α`, and the symbols at the positions. -/
def jointForms (α : Fin ν → K) (pos : Fin t → Fin ν → Bool) (ρ : Fin κ → K) :
    Fin (t + 1 + 1) → Fin (2 ^ κ) → K :=
  Fin.cons (fun m => powerWeight g ρ m)
    (Fin.cons (fun m => powerWeight g α m) fun i m => (g ^ (binEquiv ν (pos i) : ℕ)) ^ (m : ℕ))

/-- The targets of the forms: the opening of `w` at `ρ`, the evaluation `µ`, and the symbols. -/
def jointTargets (w : Fin (2 ^ κ) → K) (μ : K) (s : Fin t → K) (ρ : Fin κ → K) :
    Fin (t + 1 + 1) → K :=
  Fin.cons (mleVal (cubeWord κ w) ρ) (Fin.cons μ s)

/-- On the systematic message of `c` the forms give its opening at `ρ`, the evaluation of its
codeword at `α`, and its codeword's symbols. -/
theorem sum_jointForms_sysMessage (hC : EvaluatesOn g C) (c : Fin (2 ^ κ) → K) (α : Fin ν → K)
    (pos : Fin t → Fin ν → Bool) (ρ : Fin κ → K) (i : Fin (t + 1 + 1)) :
    ∑ m, c m * jointForms g α pos ρ i m =
      jointTargets (sysMessage g c) (mleVal (C.encode (sysMessage g c)) α)
        (fun i => C.encode (sysMessage g c) (pos i)) ρ i := by
  refine Fin.cases ?_ (fun i => Fin.cases ?_ (fun i => ?_) i) i
  · simp only [jointForms, jointTargets, Fin.cons_zero]
    exact (mleVal_sysMessage g c ρ).symm
  · simp only [jointForms, jointTargets, Fin.cons_succ, Fin.cons_zero]
    exact (mleVal_encode_sysMessage hC c α).symm
  · simp only [jointForms, jointTargets, Fin.cons_succ]
    exact (hC c (pos i)).symm

variable (g C) in
/-- **The claim on the two tables**: `w` is the systematic message of `c`, the codeword of `w`
has the evaluation `µ` at `α`, and it has the symbols `s` at the positions. -/
def JointClaim (w c : Fin (2 ^ κ) → K) (α : Fin ν → K) (μ : K) (pos : Fin t → Fin ν → Bool)
    (s : Fin t → K) : Prop :=
  w = sysMessage g c ∧ mleVal (C.encode w) α = μ ∧ ∀ i, C.encode w (pos i) = s i

variable {E : Type*} [Field E] [Algebra E K]

variable (g) in
/-- **The check**: with the opening of `w` at `ρ`, the forms in `c` batched with the powers of
`γ` equal the batched targets. -/
def jointAccepts (w c : Fin (2 ^ κ) → K) (α : Fin ν → K) (μ : K) (pos : Fin t → Fin ν → Bool)
    (s : Fin t → K) (ρ : Fin κ → E) (γ : E) : Prop :=
  ∑ m, c m * batchWeights (algebraMap E K γ) (jointForms g α pos (embedPoint ρ)) m =
    batchTarget (algebraMap E K γ) (jointTargets w μ s (embedPoint ρ))

variable {w c : Fin (2 ^ κ) → K} {α : Fin ν → K} {μ : K} {pos : Fin t → Fin ν → Bool}
  {s : Fin t → K}

/-- **Perfect completeness**: a true claim is accepted at every challenge. -/
theorem jointAccepts_of_claim (hC : EvaluatesOn g C) (h : JointClaim g C w c α μ pos s)
    (ρ : Fin κ → E) (γ : E) : jointAccepts g w c α μ pos s ρ γ := by
  obtain ⟨rfl, hμ, hs⟩ := h
  refine sum_batchWeights_of_forall (fun i => ?_) _
  rw [sum_jointForms_sysMessage hC, hμ, funext hs]

variable [Fintype E]

/-- When the claim fails, at a point outside the consistency check's bad set one of the forms
misses its target. -/
theorem exists_jointForm_ne (hC : EvaluatesOn g C) (h : ¬ JointClaim g C w c α μ pos s)
    {ρ : Fin κ → E} (hρ : w ≠ sysMessage g c → ρ ∉ consistencyHolds (E := E) g w c) :
    ∃ i, ∑ m, c m * jointForms g α pos (embedPoint ρ) i m ≠
      jointTargets w μ s (embedPoint ρ) i := by
  classical
  by_cases hw : w = sysMessage g c
  · subst hw
    by_cases hμ : mleVal (C.encode (sysMessage g c)) α = μ
    · obtain ⟨i, hi⟩ := not_forall.mp fun hs => h ⟨rfl, hμ, hs⟩
      refine ⟨i.succ.succ, ?_⟩
      rw [sum_jointForms_sysMessage hC]
      simpa only [jointTargets, Fin.cons_succ] using hi
    · refine ⟨(0 : Fin (t + 1)).succ, ?_⟩
      rw [sum_jointForms_sysMessage hC]
      simpa only [jointTargets, Fin.cons_succ, Fin.cons_zero] using hμ
  · refine ⟨0, fun h0 => hρ hw ?_⟩
    simp only [jointForms, jointTargets, Fin.cons_zero] at h0
    rw [consistencyHolds, mem_filter]
    exact ⟨mem_univ _, h0.symm⟩

open Classical in
variable (g) in
/-- The challenges at which the check accepts. -/
noncomputable def jointAccepting (w c : Fin (2 ^ κ) → K) (α : Fin ν → K) (μ : K)
    (pos : Fin t → Fin ν → Bool) (s : Fin t → K) : Finset ((Fin κ → E) × E) :=
  univ.filter fun x => jointAccepts g w c α μ pos s x.1 x.2

/-- **Soundness**: when the claim fails, the check accepts at no more than
`κ · |E|^(κ−1) · |E| + |E|^κ · (t + 1)` of the challenges `(ρ, γ)`. -/
theorem card_jointAccepting_le (hC : EvaluatesOn g C) (h : ¬ JointClaim g C w c α μ pos s) :
    (jointAccepting (E := E) g w c α μ pos s).card ≤
      κ * Fintype.card E ^ (κ - 1) * Fintype.card E + Fintype.card E ^ κ * (t + 1) := by
  classical
  rw [jointAccepting, ← univ_product_univ, ProtogaLattice.RoK.card_filter_product]
  refine (ProtogaLattice.RoK.sum_le_card_filter_mul_add univ
    (fun ρ : Fin κ → E => w ≠ sysMessage g c ∧ ρ ∈ consistencyHolds (E := E) g w c) _
    (M := Fintype.card E) (m := t + 1) (fun ρ _ _ => (card_filter_le _ _).trans_eq card_univ)
    fun ρ _ hq => ?_).trans (add_le_add (Nat.mul_le_mul_right _ ?_) (le_of_eq ?_))
  · refine le_trans (card_le_card fun γ hγ => ?_) (card_batch_bad_le (E := E)
      (exists_jointForm_ne hC h fun hw hρ => hq ⟨hw, hρ⟩))
    rw [batchHolds, mem_filter]
    exact ⟨mem_univ _, (mem_filter.mp hγ).2⟩
  · by_cases hw : w = sysMessage g c
    · rw [filter_false_of_mem fun ρ _ hq => hq.1 hw]
      exact Nat.zero_le _
    · exact (card_le_card fun ρ hρ => (mem_filter.mp hρ).2.2).trans (card_consistencyHolds_le hw)
  · rw [card_univ, Fintype.card_fun, Fintype.card_fin]

/-- The soundness error of the check: a fraction `(κ + t + 1) / |E|` of the challenges. -/
theorem jointAccepting_density_le (hC : EvaluatesOn g C) (h : ¬ JointClaim g C w c α μ pos s) :
    ((jointAccepting (E := E) g w c α μ pos s).card : ℚ) / (Fintype.card E : ℚ) ^ (κ + 1) ≤
      ((κ + t + 1 : ℕ) : ℚ) / Fintype.card E := by
  have hE : (0 : ℚ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  have hpow : κ * Fintype.card E ^ (κ - 1) * Fintype.card E ≤ κ * Fintype.card E ^ κ := by
    rcases Nat.eq_zero_or_pos κ with rfl | hκ
    · simp
    · rw [mul_assoc, ← pow_succ, Nat.sub_add_cancel hκ]
  have hcard : ((jointAccepting (E := E) g w c α μ pos s).card : ℚ) ≤
      ((κ + t + 1 : ℕ) : ℚ) * (Fintype.card E : ℚ) ^ κ := by
    have hnat : (jointAccepting (E := E) g w c α μ pos s).card ≤
        (κ + t + 1) * Fintype.card E ^ κ :=
      (card_jointAccepting_le hC h).trans (by nlinarith [hpow])
    exact_mod_cast hnat
  rw [div_le_div_iff₀ (by positivity) hE, pow_succ, ← mul_assoc]
  exact mul_le_mul_of_nonneg_right hcard hE.le

open Classical in
variable (g C) in
/-- The challenges excepted from the implication: none when the claim holds, and the accepting
ones when it fails. -/
noncomputable def jointExceptions (w c : Fin (2 ^ κ) → K) (α : Fin ν → K) (μ : K)
    (pos : Fin t → Fin ν → Bool) (s : Fin t → K) : Finset ((Fin κ → E) × E) :=
  if JointClaim g C w c α μ pos s then ∅ else jointAccepting g w c α μ pos s

/-- The excepted challenges are a fraction of at most `(κ + t + 1) / |E|`. -/
theorem jointExceptions_density_le (hC : EvaluatesOn g C) :
    ((jointExceptions (E := E) g C w c α μ pos s).card : ℚ) / (Fintype.card E : ℚ) ^ (κ + 1) ≤
      ((κ + t + 1 : ℕ) : ℚ) / Fintype.card E := by
  classical
  by_cases h : JointClaim g C w c α μ pos s
  · rw [jointExceptions, ite_eq_left h, card_empty, Nat.cast_zero, zero_div]
    positivity
  · rw [jointExceptions, ite_eq_right h]
    exact jointAccepting_density_le hC h

/-- **The statement for the game.** With both tables fixed before `ρ` and `γ` are drawn, outside
the excepted challenges an accepted check gives the claim: `w` is the systematic message of `c`,
the codeword of `w` has the evaluation `µ` at `α`, and it has the symbols `s` at the positions. -/
theorem jointClaim_of_accepts {ρ : Fin κ → E} {γ : E}
    (hx : (ρ, γ) ∉ jointExceptions (E := E) g C w c α μ pos s)
    (hacc : jointAccepts g w c α μ pos s ρ γ) : JointClaim g C w c α μ pos s := by
  classical
  by_contra h
  rw [jointExceptions, ite_eq_right h, jointAccepting, mem_filter] at hx
  exact hx ⟨mem_univ _, hacc⟩

end Forms

/-- At v1 the challenge field has `q^2` elements. With `κ = 21` and `t = 140` the error of the
check is below `2^(−120)`. -/
theorem joint_v1_error_lt :
    ((21 + 140 + 1 : ℕ) : ℚ) / ((2 ^ 64 - 59 : ℚ) ^ 2) < 1 / 2 ^ 120 := by
  norm_num

end ProtogaLattice.Protocols.HashAccumulation
