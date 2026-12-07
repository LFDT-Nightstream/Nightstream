import ProtogaLattice.Proofs.Folding.Lane.Count
import ProtogaLattice.Spec.Folding.Lane.Step
import ProtogaLattice.Proofs.Folding.Stack.Bind

/-!
# DR-030: the step on the lane cube by the binding route

Decision records: `paper/decisions/DR-030-hybrid-encoding.md`, section 3 ("The knowledge error"),
and `paper/decisions/DR-027-stacked-claims.md`, section 8 ("The binding route"). It is DR-027's
binding route (`Proofs.Folding.Stack.Bind`) for the step on the lane cube (`Spec.Folding.Lane.Step`).

The tuples are `((π, σ), δ, α_f, c) ∈ (G × C) × C × C × C` for the front end's paths
`G = stackPaths S ℓ₀ (ℓ₀ + ℓ₁) ℓ₂`. Binding fixes the openings `o = (w̄_0, w̄_1)` of
`(cm_0, cm_1)` before the front end's challenges.

* `lane_identity_at`: at one `((π, σ), δ, α_f)`, two accepted values of `c` on an opening's line
  give the front end's acceptance and the fold's two identities on the stacked rows at `r'`.
* `lane_count_inexact`: on a path `π` whose claims are not exact for `o`, at most
  `(ν − 1 + t)|C|²` of the triples `(σ, δ, α_f)` have two accepted values of `c` on `o`'s line.
* `lane_step_bind_count` (the counting core): for every opening `o` of `(cm_0, cm_1)` that is not
  valid (`LaneBindValid`), the accepted tuples on `o`'s line number at most
  `bindCount 1 ν t (E|C|) (|G||C|) |C|` with `E = (laneUnits + ℓ₂) · |S|^{2ℓ+ℓ₀+ℓ₂}`
  (`lane_count`). If `LaneValid` holds for `o`, an accepted tuple on `o`'s line would make `o`
  valid, so there is none.
* `lane_bindError_eq`: its fraction is `(ν + t)/|C| + (laneUnits + ℓ₂)/|S|`, which is
  `3/|C| + 236/|S|` at `ν = 2`, `t = 1`, `ℓ₂ = 3` and v1's `233` units.
* `lane_bind_extractor`: the binding route's extractor (`aff_bind_extractor_any`,
  `aff_bind_extractor_frac`), with `ε_bind` that fraction. Every win outputs openings valid for
  `LaneBindValid` or a solution of `MSIS_{6Tγ}`; the expected number of prover calls is at most
  `2 + εM`; above `ε_bind`, with `Δ = ε − ε_bind`, the extractor wins with probability at least
  `(ε − 1/|C|)(1 − (1 − Δ)^M)` with at most `2 + ε/Δ` expected calls.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset Fintype ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

/-- The binding route's fraction for the step on the lane cube:
`(ν + t)/|C| + (laneUnits + ℓ₂)/|S|`. -/
theorem lane_bindError_eq {E R : Type*} {t ν : ℕ} (hν : 1 ≤ ν) (S : Finset E) (hS : 0 < #S)
    {C : Finset R} (hC : 0 < #C) (ℓ₀ ℓ₁ ℓ₂ b dg : ℕ) :
    bindError 1 ν t ((laneUnits ℓ₀ ℓ₁ b dg + ℓ₂) * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀ + ℓ₂) * #C)
        #(stackPaths S ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ ×ˢ C) #C =
      ((ν + t : ℕ) : ℚ) / #C + ((laneUnits ℓ₀ ℓ₁ b dg + ℓ₂ : ℕ) : ℚ) / #S := by
  have hS' : (#S : ℚ) ≠ 0 := by exact_mod_cast hS.ne'
  have hC' : (#C : ℚ) ≠ 0 := by exact_mod_cast hC.ne'
  rw [bindError, card_product, card_stackPaths, show 1 + (ν - 1) + t = ν + t by omega]
  push_cast
  congr 1
  rw [pow_succ]
  field_simp

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₁ ℓz m s κ t ℓ₂ : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (lay : Layout q ℓz m D) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) [Fact q.Prime]

section Identity

variable {cr ctw idx bE rt pos lay bits} {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R}
  {b γ : ℕ} {cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s} {P : Finset (Fin ℓz → Bool)}
  {x : (Fin ℓz → Bool) → ZMod q} {inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t}
  {cm1 : Fin κ → R} {pr : StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t}

/-- The fixed-`((π, σ), δ, α_f)` step. Let `S` be a sampling set with at least two elements. If at
every `c ∈ S` the step accepts at `((π, σ), δ, α_f, c)` with its output on the line of
`o = (w̄_0, w̄_1)`, then the front end accepts `π`, the fresh input's stacked rows at `r'` with the
multipliers `G'` of `π` satisfy `∑_a pow_a(σ⃗ + α_f δ⃗) row_a(1, Ŷ_1, w̄_1) = 0`, and the
accumulator's satisfy `∑_a pow_a(σ⃗ + α_f δ⃗) row_a(u_0, Ŷ_0, w̄_0) = ∑_{i=1}^t F_i α_f^i`. -/
theorem lane_identity_at {o : Fin (1 + 1) → Fin m → R} {τ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R}
    {δ α : R} {S : Finset R} (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R)
    (hcard : 1 < #S)
    (hon : ∀ c ∈ S,
      LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr (τ, δ, α, c) ∧
        OnLine pr o (τ, δ, α, c)) :
    (pr.rp 0).LaneAccepts cr ctw idx bE rt bits b cs P x inst τ.1 ∧
      ∑ a : Fin ν, pow (fun l => sigmaVec t τ.2 l + α * δ ^ 2 ^ (l : ℕ)) a *
          laneStackRow bE rt pos lay (cs.priv P) τ.1.1.2.2.2
            (laneMult cr ctw idx bE bits (inst.toLin bE rt) τ.1.1.2.1 τ.1.1.2.2.2 τ.1.2) a 1
            ((pr.rp 0).Y1 τ.1.1.1 τ.1.1.2.1 τ.1.1.2.2.1 τ.1.1.2.2.2 τ.1.2) (o 1) = 0 ∧
      ∑ a : Fin ν, pow (fun l => sigmaVec t τ.2 l + α * δ ^ 2 ^ (l : ℕ)) a *
          laneStackRow bE rt pos lay (cs.priv P) τ.1.1.2.2.2
            (laneMult cr ctw idx bE bits (inst.toLin bE rt) τ.1.1.2.1 τ.1.1.2.2.2 τ.1.2) a inst.u
            ((pr.rp 0).Y0 τ.1.1.1 τ.1.1.2.1 τ.1.1.2.2.1 τ.1.1.2.2.2 τ.1.2) (o 0) =
        0 + ∑ i : Fin t, (pr.fold fun _ => τ).F δ i * α ^ ((i : ℕ) + 1) := by
  obtain ⟨c₁, hc₁⟩ : S.Nonempty := card_pos.mp (by omega)
  have h₁ := (hon c₁ hc₁).1
  have hat := rowFold_identity_at hS hcard
    (totalDegree_laneStackRowPoly_le bE rt pos lay (cs.priv P) τ.1.1.2.2.2
      (laneMult cr ctw idx bE bits (inst.toLin bE rt) τ.1.1.2.1 τ.1.1.2.2.2 τ.1.2))
    (inp := laneFoldInput inst cm1 (pr.rp 0) τ) (F := (pr.fold fun _ => τ).F δ)
    (G := (pr.fold fun _ => τ).G δ α) h₁.2.1 (w0 := o 0) (w1 := o 1) fun c hc => by
      obtain ⟨hacc, hline⟩ := hon c hc
      have h := hacc.2.2.2.2.2.2
      have e : ((pr.fold fun _ => τ).out δ α fun _ => c).w = o 0 + c • o 1 := hline
      rwa [e] at h
  simp only [eval_laneStackRowPoly, eval_homogenize_laneStackRowPoly] at hat
  exact ⟨h₁.1, hat.1, hat.2⟩

end Identity

open Classical in
/-- On a front-end path `π` whose claims are not exact for `o = (w̄_0, w̄_1)`, at most
`(ν − 1 + t)|C|²` of the triples `(σ, δ, α_f) ∈ C³` have more than one accepted value of `c` whose
output is on `o`'s line, for the `ν ≤ 2^t` stacked rows (`count_inexact`). -/
theorem lane_count_inexact {N : NormModel R} (Ch : ChallengeSet N) (hn : ν ≤ 2 ^ t)
    (A : Matrix (Fin κ) (Fin m) R) (b γ : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cm1 : Fin κ → R)
    (pr : StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t) (o : Fin (1 + 1) → Fin m → R)
    {π : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂}
    (hπ : ¬ (pr.rp 0).LaneExact cr ctw idx bE rt pos lay bits cs P inst (o 0) (o 1) π) :
    ∑ σ ∈ Ch.C, ∑ δ ∈ Ch.C, #{a ∈ Ch.C | 1 < #{c ∈ Ch.C |
        LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr
            ((π, σ), δ, a, c) ∧
          OnLine pr o ((π, σ), δ, a, c)}} ≤ (ν - 1 + t) * #Ch.C ^ 2 := by
  have hC : ∀ a ∈ Ch.C, ∀ b ∈ Ch.C, a ≠ b → a - b ∈ nonZeroDivisors R := fun a ha b hb hab =>
    (Ch.isUnit_sub a ha b hb hab).mem_nonZeroDivisors
  exact count_inexact hC hn hπ _ (fun σ δ => (pr.fold fun _ => (π, σ)).F δ) fun σ δ a h =>
    (lane_identity_at (sampling_mono hC (filter_subset _ _)) h
      fun c hc => (mem_filter.mp hc).2).2

open Classical in
/-- The counting core of the binding route for the step on the lane cube. For a norm that is the
largest centred coefficient, `1 ≤ b`, `D ≤ M` and `ν ≤ 2^t` stacked rows, let `S ⊆ E` be the front
end's sampling set and `G = stackPaths S ℓ₀ (ℓ₀ + ℓ₁) ℓ₂`. For every opening `o` of `(cm_0, cm_1)`
that is not valid (`LaneBindValid`), the accepted tuples of `stepTuples (G ×ˢ C) C` whose output
lies on `o`'s line number at most `bindCount 1 ν t (E|C|) (|G||C|) |C|`, with
`E = (laneUnits + ℓ₂) · |S|^{2ℓ+ℓ₀+ℓ₂}`. -/
theorem lane_step_bind_count {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hDM : D ≤ M) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet N) (S : Finset E)
    (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cm1 : Fin κ → R)
    (pr : StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t) {γ : ℕ}
    {o : Fin (1 + 1) → Fin m → R} (ho0 : A *ᵥ o 0 = inst.cm) (ho1 : A *ᵥ o 1 = cm1)
    (hinv : ¬ LaneBindValid cr bE rt pos lay N A cs P x b γ Ch.T inst cm1 o) :
    #{y ∈ stepTuples (stackPaths S ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ ×ˢ Ch.C) Ch.C |
        LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr y ∧
          OnLine pr o y} ≤
      bindCount 1 ν t
        ((laneUnits ℓ₀ ℓ₁ b cs.degree + ℓ₂) * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀ + ℓ₂) * #Ch.C)
        #(stackPaths S ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ ×ˢ Ch.C) #Ch.C := by
  set G := stackPaths S ℓ₀ (ℓ₀ + ℓ₁) ℓ₂
  by_cases hval : LaneValid cr idx bE rt pos lay b cs P x (inst.toLin bE rt) (o 0) (o 1)
  · have hnone : ∀ y ∈ stepTuples (G ×ˢ Ch.C) Ch.C,
        ¬ (LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr y ∧
          OnLine pr o y) := by
      rintro y hy ⟨hacc, hline⟩
      have hyC : y.2.2.2 ∈ Ch.C := by
        simp only [stepTuples, mem_product] at hy
        exact hy.2.2.2
      obtain ⟨hNC, hsat, heq⟩ := hval
      have hfr : CCSFreshRelLane cr N A lay cs P x (b - 1) cm1 (o 1) :=
        ⟨ho1, (freshNC_iff cr idx pos hN hb hDM (o 1)).mp hNC, hsat⟩
      have h0 : o 0 = stepOut1 pr y - ∑ _j : Fin 1, y.2.2.2 • o 1 := by
        rw [Fin.sum_univ_one, hline, add_sub_cancel_right]
      have hnorm : N.vecNorm (o 0) ≤ γ + Ch.T * (b - 1) := by
        rw [h0]
        have h := vecNorm_sub_sum_smul_le (k := 1) (N := N) (T := Ch.T) (B := b - 1)
          (c := fun _ => y.2.2.2) (wbar := fun _ => o 1) (fun _ => Ch.opNorm_le _ hyC)
          hacc.isAffOpening.2 fun _ => hfr.2.1
        rwa [one_mul] at h
      exact hinv ⟨hfr, ho0, hnorm, (laneAccEq_iff_lin bE rt pos lay (cs.priv P) inst (o 0)).mpr heq⟩
    rw [Finset.card_eq_zero.mpr (filter_eq_empty_iff.mpr hnone)]
    exact Nat.zero_le _
  have hcount := lane_count cr ctw idx bE rt pos lay bits hb hDM S cs P x inst (pr.rp 0) hval
  have hπ : ∀ π ∈ G, ¬ ((pr.rp 0).LaneAccepts cr ctw idx bE rt bits b cs P x inst π ∧
      (pr.rp 0).LaneExact cr ctw idx bE rt pos lay bits cs P inst (o 0) (o 1) π) →
      ∑ σ ∈ Ch.C, ∑ δ ∈ Ch.C, #{a ∈ Ch.C | 1 < #{c ∈ Ch.C |
        LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr
            ((π, σ), δ, a, c) ∧
          OnLine pr o ((π, σ), δ, a, c)}} ≤ (ν - 1 + t) * #Ch.C ^ 2 := by
    intro π _ hbad
    by_cases hex : (pr.rp 0).LaneExact cr ctw idx bE rt pos lay bits cs P inst (o 0) (o 1) π
    · have hC : ∀ a ∈ Ch.C, ∀ b ∈ Ch.C, a ≠ b → a - b ∈ nonZeroDivisors R :=
        fun a ha b hb hab => (Ch.isUnit_sub a ha b hb hab).mem_nonZeroDivisors
      refine (sum_eq_zero fun σ _ => sum_eq_zero fun δ _ => Finset.card_eq_zero.mpr
        (filter_eq_empty_iff.mpr fun a _ hg => hbad ⟨(lane_identity_at (pr := pr) (o := o)
          (τ := (π, σ)) (δ := δ) (α := a) (sampling_mono hC (filter_subset _ _)) hg
          fun c hc => (mem_filter.mp hc).2).1, hex⟩)).trans_le (Nat.zero_le _)
    · exact lane_count_inexact cr ctw idx bE rt pos lay bits Ch hn A b γ cs P x inst cm1 pr o hex
  have hgood : ∀ π ∈ G, (pr.rp 0).LaneAccepts cr ctw idx bE rt bits b cs P x inst π ∧
      (pr.rp 0).LaneExact cr ctw idx bE rt pos lay bits cs P inst (o 0) (o 1) π →
      ∑ σ ∈ Ch.C, ∑ δ ∈ Ch.C, #{a ∈ Ch.C | 1 < #{c ∈ Ch.C |
        LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr
            ((π, σ), δ, a, c) ∧
          OnLine pr o ((π, σ), δ, a, c)}} ≤ #Ch.C ^ 3 := fun π _ _ =>
    (sum_le_sum fun σ _ => sum_le_sum fun δ _ => card_filter_le _ _).trans (by
      rw [sum_const, sum_const, smul_eq_mul, smul_eq_mul]
      ring_nf
      exact le_rfl)
  have hle := card_filter_stepTuples_le (G ×ˢ Ch.C) Ch.C
    (fun y => LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr y ∧
      OnLine pr o y) 1
  rw [sum_product] at hle
  refine hle.trans ?_
  calc 1 * #(G ×ˢ Ch.C) * #Ch.C ^ 2 + #Ch.C * ∑ π ∈ G, ∑ σ ∈ Ch.C, ∑ δ ∈ Ch.C,
        #{a ∈ Ch.C | 1 < #{c ∈ Ch.C |
          LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr
              ((π, σ), δ, a, c) ∧ OnLine pr o ((π, σ), δ, a, c)}}
      ≤ 1 * #(G ×ˢ Ch.C) * #Ch.C ^ 2 + #Ch.C * (#{π ∈ G |
          (pr.rp 0).LaneAccepts cr ctw idx bE rt bits b cs P x inst π ∧
            (pr.rp 0).LaneExact cr ctw idx bE rt pos lay bits cs P inst (o 0) (o 1) π} *
              #Ch.C ^ 3 +
          #G * ((ν - 1 + t) * #Ch.C ^ 2)) :=
        Nat.add_le_add_left (Nat.mul_le_mul_left _
          (sum_le_card_filter_mul_add G _ _ hgood hπ)) _
    _ ≤ 1 * #(G ×ˢ Ch.C) * #Ch.C ^ 2 + #Ch.C *
          ((laneUnits ℓ₀ ℓ₁ b cs.degree + ℓ₂) * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀ + ℓ₂) * #Ch.C ^ 3 +
            #G * ((ν - 1 + t) * #Ch.C ^ 2)) :=
        Nat.add_le_add_left (Nat.mul_le_mul_left _ (Nat.add_le_add_right
          (Nat.mul_le_mul_right _ hcount) _)) _
    _ = bindCount 1 ν t
          ((laneUnits ℓ₀ ℓ₁ b cs.degree + ℓ₂) * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀ + ℓ₂) * #Ch.C)
          #(G ×ˢ Ch.C) #Ch.C := by
        rw [bindCount, card_product]
        ring

open Classical in
/-- The binding route's extractor for the step on the lane cube (`aff_bind_extractor_any`,
`aff_bind_extractor_frac`). For a norm that is the largest centred coefficient, `1 ≤ b`, `D ≤ M`,
`ν ≤ 2^t` stacked rows, the front end's sampling set `S ⊆ E` and a cap of `M` samples, for every
deterministic prover with accepted fraction `ε` over the tuples
`((π, σ), δ, α_f, c) ∈ stackPaths × C⁴`, and with `ε_bind = (ν + t)/|C| + (laneUnits + ℓ₂)/|S|`:

1. every win outputs openings valid for `LaneBindValid` or a solution of `MSIS_{6Tγ}`;
2. the expected number of prover calls is at most `2 + εM`;
3. if `ε > ε_bind`, with `Δ = ε − ε_bind`, the extractor wins with probability at least
   `(ε − 1/|C|)(1 − (1 − Δ)^M)` and makes at most `2 + ε/Δ` expected prover calls. -/
theorem lane_bind_extractor {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hDM : D ≤ M) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet N) (S : Finset E)
    (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cm1 : Fin κ → R)
    (pr : StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t) (γ cap : ℕ) :
    let G := stackPaths S ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ ×ˢ Ch.C
    let Acc := LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr
    let H : (StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R → R → Prop := fun τ c =>
      Acc (τ.1, τ.2.1, τ.2.2, c)
    let Ω₁ := gameCoins (G ×ˢ Ch.C ×ˢ Ch.C) Ch.C
    let X := stepTuples G Ch.C
    let Good : ((StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R) × R × (Fin #Ch.C → R) → Prop :=
      fun ω₁ => LaneBindValid cr bE rt pos lay N A cs P x b γ Ch.T inst cm1
        (bindExtract pr ω₁.1.1 ω₁.1.2.1 ω₁.1.2.2 ω₁.2.1 (gameSecond H ω₁))
    let Bad : ((StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R) × R × (Fin #Ch.C → R) →
        (StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R × R → Prop := fun ω₁ y =>
      Acc y ∧ bindCollision pr ω₁.1.1 ω₁.1.2.1 ω₁.1.2.2 ω₁.2.1 (gameSecond H ω₁) y ≠ 0
    let Ω := Ω₁ ×ˢ piFinset fun _ : Fin cap => X
    let ε : ℚ := (#{y ∈ X | Acc y} : ℚ) / #X
    let εbind : ℚ :=
      ((ν + t : ℕ) : ℚ) / #Ch.C + ((laneUnits ℓ₀ ℓ₁ b cs.degree + ℓ₂ : ℕ) : ℚ) / #S
    let Δ : ℚ := ε - εbind
    let calls : ℚ :=
      ((∑ ω ∈ Ω, extractCost (GameWins H) (gameCost H) Good Bad ω : ℕ) : ℚ) / #Ω
    (∀ ω ∈ Ω, ExtractWins (GameWins H) Good Bad ω →
      Good ω.1 ∨ ∃ i, IsMSISSolution N A (6 * Ch.T * γ)
        (bindCollision pr ω.1.1.1 ω.1.1.2.1 ω.1.1.2.2 ω.1.2.1 (gameSecond H ω.1) (ω.2 i))) ∧
      calls ≤ 2 + ε * cap ∧
      (εbind < ε →
        (ε - 1 / #Ch.C) * (1 - (1 - Δ) ^ cap) ≤
          (#{ω ∈ Ω | ExtractWins (GameWins H) Good Bad ω} : ℚ) / #Ω ∧
        calls ≤ 2 + ε / Δ) := by
  intro G Acc H Ω₁ X Good Bad Ω ε εbind Δ calls
  have haff : ∀ y, Acc y → IsAffOpening N A γ
      (Fin.cons inst.cm fun _ => cm1 : Fin (1 + 1) → Fin κ → R) (fun _ => y.2.2.2)
      (stepOut1 pr y) := fun y hy => hy.isAffOpening
  obtain ⟨hout, hany⟩ := aff_bind_extractor_any (G := G)
    (Valid := LaneBindValid cr bE rt pos lay N A cs P x b γ Ch.T inst cm1) Ch pr haff cap
  refine ⟨hout, hany, fun hε => ?_⟩
  set bc := bindCount 1 ν t
    ((laneUnits ℓ₀ ℓ₁ b cs.degree + ℓ₂) * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀ + ℓ₂) * #Ch.C) #G #Ch.C
    with hbc
  have hpairs : #G * #Ch.C ^ 2 ≤ bc := by
    rw [hbc, bindCount, one_mul]
    exact Nat.le_add_right _ _
  have hXpos : 0 < #X := by
    by_contra h0
    have hε0 : ε = 0 := by
      show (#{y ∈ X | Acc y} : ℚ) / #X = 0
      rw [Nat.eq_zero_of_not_pos h0, Nat.cast_zero, div_zero]
    have : (0 : ℚ) ≤ εbind := by positivity
    linarith
  have hX : #X = #G * #Ch.C ^ 3 := card_stepTuples G Ch.C
  have hG0 : 0 < #G := Nat.pos_of_mul_pos_right (hX ▸ hXpos)
  have hC0 : 0 < #Ch.C := Nat.pos_of_ne_zero fun h => by simp [hX, h] at hXpos
  have hS0 : 0 < #S := by
    have h := hG0
    rw [card_product, card_stackPaths] at h
    exact Nat.pos_of_ne_zero fun hS => by simp [hS] at h
  have hν : 1 ≤ ν := Fin.pos_iff_nonempty.mpr bE.index_nonempty
  have he : (bc : ℚ) / #X = εbind := by
    rw [hX, Nat.cast_mul, Nat.cast_pow, bindCount_div hG0 hC0, lane_bindError_eq hν S hS0 hC0]
  have hXq : (0 : ℚ) < #X := by exact_mod_cast hXpos
  have hgt : bc < #{y ∈ stepTuples G Ch.C | Acc y} := by
    have hlt : (bc : ℚ) / #X < (#{y ∈ X | Acc y} : ℚ) / #X := by
      rw [he]
      exact hε
    rw [div_lt_div_iff_of_pos_right hXq] at hlt
    exact_mod_cast hlt
  obtain ⟨-, hsucc, -, hcost⟩ := aff_bind_extractor_frac Ch pr haff
    (fun o ho0 ho1 hinv => lane_step_bind_count cr ctw idx bE rt pos lay bits hN hb hDM hn Ch S A
      cs P x inst cm1 pr ho0 ho1 hinv) hpairs cap hgt
  have hΔ : Δ = ε - (bc : ℚ) / #X := by
    show ε - εbind = _
    rw [he]
  rw [hΔ]
  exact ⟨hsucc, hcost⟩

end ProtogaLattice.Protocols
