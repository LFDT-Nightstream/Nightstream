import ProtogaLattice.Spec.Folding.Lane.FrontEnd
import ProtogaLattice.Proofs.Folding.Stack.Count

/-!
# DR-030: the stacked front end on the lane cube, on fixed openings, counted

Decision records: `paper/decisions/DR-030-hybrid-encoding.md`, section 3 ("The knowledge error"),
and DR-027's binding route, which fixes the openings before the challenges and counts the paths.

`lane_sound_tree` needs a tree. Here the openings `(w̄_0, w̄_1)` are fixed and `LaneValid` at
`toLin` fails. A path is DR-027's `StackPath`, counted over `stackPaths S`, `|S|^{2ℓ+ℓ₀+ℓ₂+1}` of
them for `ℓ = ℓ₀ + ℓ₁`.

* `lane_countQ`: the sum-check of `laneQ` passes on at most `laneUnits · |S|^{2ℓ+ℓ₀}` of the
  front end's paths `(α, β_lo, γ, r')`, with
  `laneUnits = 2 + ℓ + ℓ₀ + max(2b, deg + 1) ℓ`: `2` for `γ`, `ℓ` for `α`, `ℓ₀` for `β_lo`, and
  every round's degree. It is DR-015's count (`merged_countL`) with every round at the position
  rounds' degree.
* `lane_count`: every prover is accepted with exact claims on at most
  `(laneUnits + ℓ₂) · |S|^{2ℓ+ℓ₀+ℓ₂}` paths. If the values on `ρ` are not the true readings, the
  stacked claim's check holds for at most `ℓ₂ |S|^{ℓ₂−1}` of the `λ⃗` (`card_stack_zeros_le`); if
  they are, the final check is `Q(r')` (`eval_laneQ`) and `lane_countQ` applies.
* `laneUnits_v1`: `233` at `b = 2`, `ℓ₀ = 6`, `ℓ₁ = 19` and degree `7`, v1's sizes (DR-033,
  item 5), so `236` with `ℓ₂ = 3`. That is `65 + 9 ℓ₁` at `ℓ₁ = 19`, against `41 + 9 ℓ₁` for
  DR-027's step.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset Fintype ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK

/-- DR-030's error units for the front end on the lane cube: `2` for `γ`, `ℓ₀ + ℓ₁` for `α`, `ℓ₀`
for `β_lo`, and `max(2b, deg + 1)` for each of the `ℓ₀ + ℓ₁` rounds. -/
def laneUnits (ℓ₀ ℓ₁ b dg : ℕ) : ℕ :=
  2 + (ℓ₀ + ℓ₁) + ℓ₀ + max (2 * b) (dg + 1) * (ℓ₀ + ℓ₁)

/-- v1's sizes, a CCS of degree `7` on `2^19` positions: `233` units, and `236` with the
`ℓ₂ = 3` coordinates of `λ⃗`, which is `65 + 9 ℓ₁`. -/
theorem laneUnits_v1 : laneUnits 6 19 2 7 = 233 ∧ laneUnits 6 19 2 7 + 3 = 65 + 9 * 19 := by
  decide

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₁ ℓz m s κ t ℓ₂ : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (lay : Layout q ℓz m D) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) [Fact q.Prime]

open Classical in
/-- DR-015's `γ`-batched sum-check, counted on fixed coefficients. Let
`∑_x Q_γ(x) − c_γ = a_0 + γ a_1 + γ² a_2` for every `γ`, with some `a_i ≠ 0`, and let every `Q_γ`
have degree at most `D_i` in variable `i`. Then the sum-check of `Q_γ` for the claim `c_γ` passes on
at most `2 |S|^ℓ + |S| (∑_i D_i) |S|^{ℓ−1}` of the pairs `(γ, r') ∈ S × S^ℓ`. -/
theorem batch_sumcheck_count (S : Finset E) {ℓ : ℕ} {Dg : Fin ℓ → ℕ}
    {Q : E → MvPolynomial (Fin ℓ) E} (hQ : ∀ γ i, (Q γ).degreeOf i ≤ Dg i) {c : E → E}
    {a : Fin 3 → E} (hsum : ∀ γ, cubeSum (Q γ) - c γ = ∑ i : Fin 3, γ ^ (i : ℕ) * a i)
    {i₀ : Fin 3} (ha : a i₀ ≠ 0) (sc : E → SumcheckProver E ℓ) :
    ∑ γ ∈ S, #{r ∈ piFinset (fun _ : Fin ℓ => S) | SumcheckPassesAt Dg (Q γ) (c γ) (sc γ) r} ≤
      2 * #S ^ ℓ + #S * ((∑ i, Dg i) * #S ^ (ℓ - 1)) := by
  refine (sum_le_card_filter_mul_add S (fun γ => ∑ i : Fin 3, γ ^ (i : ℕ) * a i = 0) _
    (M := #S ^ ℓ) (m := (∑ i, Dg i) * #S ^ (ℓ - 1))
    (fun γ _ _ => (card_filter_le _ _).trans (by simp)) fun γ _ hγ0 => ?_).trans
    (Nat.add_le_add_right (Nat.mul_le_mul_right _ (card_batch_zeros_le (k := 3) S ha)) _)
  refine le_trans (card_le_card fun r hr => ?_) (sumcheck_count_at (sampling_field S) (hQ γ)
    (c := c γ) (fun h0 => hγ0 ?_) (sc γ))
  · rw [mem_filter] at hr ⊢
    exact hr
  · rw [← hsum γ, h0, sub_self]

open Classical in
/-- The CCS and the accumulator's equation, counted. If the decoding of `w̄_1` with `z_P = x` fails
the CCS or `∑_i ω_i X_i(u, w̄_0) ≠ c_0`, then `A_1(α) = ∑_y eq(α, y) F(y)` and the accumulator's
zero-check `A_2(β_lo)` both vanish on at most `(ℓ + ℓ₀) |S|^{ℓ+ℓ₀−1}` of the pairs `(α, β_lo)`. -/
theorem lane_ccsAcc_count (hDM : D ≤ M) (S : Finset E) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) {w0 w1 : Fin m → R}
    (hv : ¬ (cs.Sat (pubSubst P x (decodeLane cr lay w1)) ∧
      ∑ i : Fin ((s + 1) * ν), L.ω i * laneVal bE rt pos lay (cs.priv P) L.r i L.u w0 = L.c0)) :
    #{ab ∈ piFinset (fun _ : Fin (ℓ₀ + ℓ₁) => S) ×ˢ piFinset (fun _ : Fin ℓ₀ => S) |
        ∑ y, eqVal ab.1 (cube y) * algebraMap (ZMod q) E (laneCCS cr lay cs P x w1 y) = 0 ∧
        ∑ y, eqVal ab.2 (cube y) * algebraMap (ZMod q) E ((cr.rep
          (laneAccZ bE rt pos lay (cs.priv P) L.r L.ω L.c0 L.u w0)).coeff (idx y)) = 0} * #S ≤
      (ℓ₀ + ℓ₁ + ℓ₀) * #S ^ (ℓ₀ + ℓ₁ + ℓ₀) := by
  set A := piFinset fun _ : Fin (ℓ₀ + ℓ₁) => S
  set B := piFinset fun _ : Fin ℓ₀ => S
  have hA : #A = #S ^ (ℓ₀ + ℓ₁) := by simp [A]
  have hB : #B = #S ^ ℓ₀ := by simp [B]
  set Z := laneAccZ bE rt pos lay (cs.priv P) L.r L.ω L.c0 L.u w0
  set A1 : (Fin (ℓ₀ + ℓ₁) → E) → E := fun α =>
    ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (laneCCS cr lay cs P x w1 y)
  set A2 : (Fin ℓ₀ → E) → E := fun βlo =>
    ∑ y, eqVal βlo (cube y) * algebraMap (ZMod q) E ((cr.rep Z).coeff (idx y))
  by_cases hsat : cs.Sat (pubSubst P x (decodeLane cr lay w1))
  · have hZ : Z ≠ 0 := fun h0 => hv ⟨hsat, sub_eq_zero.mp h0⟩
    have hrep : cr.rep Z ≠ 0 := fun h0 => hZ (cr.injective (h0.trans (map_zero cr.rep).symm))
    obtain ⟨k, hk⟩ : ∃ k, (cr.rep Z).coeff k ≠ 0 := by
      by_contra hk
      push Not at hk
      exact hrep (AddMonoidAlgebra.ext <| Finsupp.ext fun k => by rw [hk k, Polynomial.coeff_zero])
    have hkD : k < D := by
      by_contra hkD
      exact hk (Polynomial.coeff_eq_zero_of_natDegree_lt ((cr.natDegree_lt _).trans_le
        (not_lt.mp hkD)))
    have hy₀ : algebraMap (ZMod q) E ((cr.rep Z).coeff (idx (idx.symm ⟨k, hkD.trans_le hDM⟩)))
        ≠ 0 := by
      rw [Equiv.apply_symm_apply]
      exact (map_ne_zero_iff _ (algebraMap (ZMod q) E).injective).mpr hk
    have hsub : {ab ∈ A ×ˢ B | A1 ab.1 = 0 ∧ A2 ab.2 = 0} ⊆ A ×ˢ {βlo ∈ B | A2 βlo = 0} := fun ab hab => by
      rw [mem_filter, mem_product] at hab
      rw [mem_product, mem_filter]
      exact ⟨hab.1.1, hab.1.2, hab.2.2⟩
    have hzc := mul_le_mul_pow_of_le_pred (s := #S) (card_zeroCheck_zeros_le S
      (h := fun y => algebraMap (ZMod q) E ((cr.rep Z).coeff (idx y)))
      (x₀ := idx.symm ⟨k, hkD.trans_le hDM⟩) hy₀)
    calc #{ab ∈ A ×ˢ B | A1 ab.1 = 0 ∧ A2 ab.2 = 0} * #S
        ≤ #(A ×ˢ {βlo ∈ B | A2 βlo = 0}) * #S := Nat.mul_le_mul_right _ (card_le_card hsub)
      _ = #S ^ (ℓ₀ + ℓ₁) * (#{βlo ∈ B | A2 βlo = 0} * #S) := by
          rw [card_product, hA]
          ring
      _ ≤ #S ^ (ℓ₀ + ℓ₁) * (ℓ₀ * #S ^ ℓ₀) := Nat.mul_le_mul_left _ hzc
      _ ≤ (ℓ₀ + ℓ₁ + ℓ₀) * #S ^ (ℓ₀ + ℓ₁ + ℓ₀) := by
          rw [pow_add #S (ℓ₀ + ℓ₁) ℓ₀]
          calc #S ^ (ℓ₀ + ℓ₁) * (ℓ₀ * #S ^ ℓ₀) = ℓ₀ * (#S ^ (ℓ₀ + ℓ₁) * #S ^ ℓ₀) := by ring
            _ ≤ (ℓ₀ + ℓ₁ + ℓ₀) * (#S ^ (ℓ₀ + ℓ₁) * #S ^ ℓ₀) :=
                Nat.mul_le_mul_right _ (by omega)
  · have hinst : ¬ (cs.inst P x).Sat (decodeLane cr lay w1) := fun h =>
      hsat ((cs.inst_sat_iff P x (decodeLane_zero cr lay w1)).mp h)
    obtain ⟨y₀, hy₀⟩ : ∃ y, (cs.inst P x).rowVal (decodeLane cr lay w1) y ≠ 0 := by
      by_contra h
      push Not at h
      exact hinst h
    have hsub : {ab ∈ A ×ˢ B | A1 ab.1 = 0 ∧ A2 ab.2 = 0} ⊆ {α ∈ A | A1 α = 0} ×ˢ B :=
      fun ab hab => by
        rw [mem_filter, mem_product] at hab
        rw [mem_product, mem_filter]
        exact ⟨⟨hab.1.1, hab.2.1⟩, hab.1.2⟩
    have hzc := mul_le_mul_pow_of_le_pred (s := #S) (card_zeroCheck_zeros_le S
      (h := fun y => algebraMap (ZMod q) E (laneCCS cr lay cs P x w1 y)) (x₀ := y₀)
      ((map_ne_zero_iff _ (algebraMap (ZMod q) E).injective).mpr hy₀))
    calc #{ab ∈ A ×ˢ B | A1 ab.1 = 0 ∧ A2 ab.2 = 0} * #S
        ≤ #({α ∈ A | A1 α = 0} ×ˢ B) * #S := Nat.mul_le_mul_right _ (card_le_card hsub)
      _ = #{α ∈ A | A1 α = 0} * #S * #S ^ ℓ₀ := by
          rw [card_product, hB]
          ring
      _ ≤ (ℓ₀ + ℓ₁) * #S ^ (ℓ₀ + ℓ₁) * #S ^ ℓ₀ := Nat.mul_le_mul_right _ hzc
      _ ≤ (ℓ₀ + ℓ₁ + ℓ₀) * #S ^ (ℓ₀ + ℓ₁ + ℓ₀) := by
          rw [pow_add #S (ℓ₀ + ℓ₁) ℓ₀, ← mul_assoc]
          exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by omega))

open Classical in
/-- The sum-check of `Q` on fixed openings, counted. If `LaneValid` fails for `(w̄_0, w̄_1)`, the
sum-check of `laneQ` passes for the claim `γ² v_acc` on at most `laneUnits · |S|^{2ℓ+ℓ₀}` of the
`|S|^{2ℓ+ℓ₀+1}` paths `(α, β_lo, γ, r')`. -/
theorem lane_countQ {b : ℕ} (hb : 1 ≤ b) (hDM : D ≤ M) (S : Finset E)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν))
    (sc : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → SumcheckProver E (ℓ₀ + ℓ₁))
    {w0 w1 : Fin m → R} (hv : ¬ LaneValid cr idx bE rt pos lay b cs P x L w0 w1) :
    #{ρ ∈ mergedPaths S ℓ₀ (ℓ₀ + ℓ₁) | SumcheckPassesAt (laneDeg (ℓ₀ + ℓ₁) b cs.degree)
        (laneQ cr ctw idx bE rt pos lay b cs P x L ρ.1 ρ.2.1 ρ.2.2.1 w0 w1)
        (ρ.2.2.1 ^ 2 * vAccL cr ctw idx ρ.2.1 L.c0) (sc ρ.1 ρ.2.1 ρ.2.2.1) ρ.2.2.2} ≤
      laneUnits ℓ₀ ℓ₁ b cs.degree * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀) := by
  set A := piFinset fun _ : Fin (ℓ₀ + ℓ₁) => S
  set B := piFinset fun _ : Fin ℓ₀ => S
  have hA : #A = #S ^ (ℓ₀ + ℓ₁) := by simp [A]
  have hB : #B = #S ^ ℓ₀ := by simp [B]
  set A0 : (Fin (ℓ₀ + ℓ₁) → E) → E := fun α =>
    ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshNC cr idx pos b w1 y)
  set A1 : (Fin (ℓ₀ + ℓ₁) → E) → E := fun α =>
    ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (laneCCS cr lay cs P x w1 y)
  set Z := laneAccZ bE rt pos lay (cs.priv P) L.r L.ω L.c0 L.u w0
  set A2 : (Fin ℓ₀ → E) → E := fun βlo =>
    ∑ y, eqVal βlo (cube y) * algebraMap (ZMod q) E ((cr.rep Z).coeff (idx y))
  have hA2 : ∀ βlo, cubeSum (laneAccPoly bE rt pos lay ctw idx (cs.priv P) L.r L.ω βlo L.u w0) -
      vAccL cr ctw idx βlo L.c0 = A2 βlo := fun βlo => by
    rw [cubeSum_laneAccPoly_sub_vAccL bE rt pos lay ctw idx hDM,
      ctAt_eqLo_eq_sum_cube cr ctw idx hDM]
  set pred : MergedPath E ℓ₀ (ℓ₀ + ℓ₁) → Prop := fun ρ =>
    SumcheckPassesAt (laneDeg (ℓ₀ + ℓ₁) b cs.degree)
      (laneQ cr ctw idx bE rt pos lay b cs P x L ρ.1 ρ.2.1 ρ.2.2.1 w0 w1)
      (ρ.2.2.1 ^ 2 * vAccL cr ctw idx ρ.2.1 L.c0) (sc ρ.1 ρ.2.1 ρ.2.2.1) ρ.2.2.2
  set Bad : (Fin (ℓ₀ + ℓ₁) → E) × (Fin ℓ₀ → E) → Prop := fun ab =>
    A0 ab.1 = 0 ∧ A1 ab.1 = 0 ∧ A2 ab.2 = 0
  set g : (Fin (ℓ₀ + ℓ₁) → E) × (Fin ℓ₀ → E) → ℕ := fun ab =>
    ∑ γ ∈ S, #{r ∈ A | pred (ab.1, ab.2, γ, r)}
  have hsplit : #{ρ ∈ mergedPaths S ℓ₀ (ℓ₀ + ℓ₁) | pred ρ} = ∑ ab ∈ A ×ˢ B, g ab := by
    rw [mergedPaths, card_filter_product, sum_product]
    refine sum_congr rfl fun α _ => ?_
    rw [card_filter_product]
    refine sum_congr rfl fun βlo _ => ?_
    rw [card_filter_product]
  have hgood : ∀ ab ∈ A ×ˢ B, ¬ Bad ab → g ab ≤ 2 * #S ^ (ℓ₀ + ℓ₁) +
      #S * ((∑ i, laneDeg (ℓ₀ + ℓ₁) b cs.degree i) * #S ^ (ℓ₀ + ℓ₁ - 1)) := by
    rintro ⟨α, βlo⟩ _ hbad
    have hc : ∃ i, (![A0 α, A1 α, A2 βlo] : Fin 3 → E) i ≠ 0 := by
      by_contra hc
      push Not at hc
      exact hbad ⟨hc 0, hc 1, hc 2⟩
    obtain ⟨i₀, hi₀⟩ := hc
    refine batch_sumcheck_count S
      (Q := fun γ => laneQ cr ctw idx bE rt pos lay b cs P x L α βlo γ w0 w1)
      (c := fun γ => γ ^ 2 * vAccL cr ctw idx βlo L.c0)
      (fun γ => degreeOf_laneQ_le cr ctw idx bE rt pos lay hb cs P x L α βlo γ w0 w1)
      (fun γ => ?_) hi₀ (sc α βlo)
    rw [cubeSum_laneQ]
    simp only [Fin.sum_univ_three, Fin.val_zero, Fin.val_one, Fin.val_two, pow_zero, pow_one,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons,
      Matrix.tail_cons, one_mul, A0, A1]
    linear_combination γ ^ 2 * hA2 βlo
  have hbadle : ∀ ab ∈ A ×ˢ B, Bad ab → g ab ≤ #S * #S ^ (ℓ₀ + ℓ₁) := fun ab _ _ =>
    (sum_le_sum fun γ _ => (card_filter_le _ _).trans hA.le).trans (by rw [sum_const, smul_eq_mul])
  have hfresh : ∀ {f : (Fin (ℓ₀ + ℓ₁) → Bool) → E} {y₀ : Fin (ℓ₀ + ℓ₁) → Bool}, f y₀ ≠ 0 →
      (∀ ab, Bad ab → ∑ y, eqVal ab.1 (cube y) * f y = 0) →
      #{ab ∈ A ×ˢ B | Bad ab} * #S ≤ (ℓ₀ + ℓ₁ + ℓ₀) * #S ^ (ℓ₀ + ℓ₁ + ℓ₀) := by
    intro f y₀ hy₀ hf
    have hsub : {ab ∈ A ×ˢ B | Bad ab} ⊆
        {α ∈ A | ∑ y, eqVal α (cube y) * f y = 0} ×ˢ B := fun ab hab => by
      rw [mem_filter, mem_product] at hab
      rw [mem_product, mem_filter]
      exact ⟨⟨hab.1.1, hf ab hab.2⟩, hab.1.2⟩
    have hzc := mul_le_mul_pow_of_le_pred (s := #S) (card_zeroCheck_zeros_le S hy₀)
    calc #{ab ∈ A ×ˢ B | Bad ab} * #S
        ≤ #({α ∈ A | ∑ y, eqVal α (cube y) * f y = 0} ×ˢ B) * #S :=
          Nat.mul_le_mul_right _ (card_le_card hsub)
      _ = #{α ∈ A | ∑ y, eqVal α (cube y) * f y = 0} * #S * #S ^ ℓ₀ := by
          rw [card_product, hB]
          ring
      _ ≤ (ℓ₀ + ℓ₁) * #S ^ (ℓ₀ + ℓ₁) * #S ^ ℓ₀ := Nat.mul_le_mul_right _ hzc
      _ ≤ (ℓ₀ + ℓ₁ + ℓ₀) * #S ^ (ℓ₀ + ℓ₁ + ℓ₀) := by
          rw [pow_add #S (ℓ₀ + ℓ₁) ℓ₀, ← mul_assoc]
          exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by omega))
  have hbadcount : #{ab ∈ A ×ˢ B | Bad ab} * #S ≤ (ℓ₀ + ℓ₁ + ℓ₀) * #S ^ (ℓ₀ + ℓ₁ + ℓ₀) := by
    by_cases hNC : ∀ y, freshNC cr idx pos b w1 y = 0
    · refine (Nat.mul_le_mul_right _ (card_le_card fun ab hab => ?_)).trans
        (lane_ccsAcc_count cr idx bE rt pos lay hDM S cs P x L fun h => hv ⟨hNC, h.1, h.2⟩)
      rw [mem_filter] at hab ⊢
      exact ⟨hab.1, hab.2.2.1, hab.2.2.2⟩
    · obtain ⟨y₀, hy₀⟩ := not_forall.mp hNC
      exact hfresh (f := fun y => algebraMap (ZMod q) E (freshNC cr idx pos b w1 y)) (y₀ := y₀)
        ((map_ne_zero_iff _ (algebraMap (ZMod q) E).injective).mpr hy₀) fun ab hab => hab.1
  rw [hsplit]
  calc ∑ ab ∈ A ×ˢ B, g ab
      ≤ #{ab ∈ A ×ˢ B | Bad ab} * (#S * #S ^ (ℓ₀ + ℓ₁)) + #(A ×ˢ B) * (2 * #S ^ (ℓ₀ + ℓ₁) +
          #S * ((∑ i, laneDeg (ℓ₀ + ℓ₁) b cs.degree i) * #S ^ (ℓ₀ + ℓ₁ - 1))) :=
        sum_le_card_filter_mul_add _ Bad g hbadle hgood
    _ ≤ (ℓ₀ + ℓ₁ + ℓ₀) * #S ^ (ℓ₀ + ℓ₁ + ℓ₀) * #S ^ (ℓ₀ + ℓ₁) + #S ^ (ℓ₀ + ℓ₁) * #S ^ ℓ₀ *
          (2 * #S ^ (ℓ₀ + ℓ₁) + (∑ i, laneDeg (ℓ₀ + ℓ₁) b cs.degree i) * #S ^ (ℓ₀ + ℓ₁)) := by
        rw [card_product, hA, hB, mul_sum_mul_pow_pred]
        refine Nat.add_le_add_right ?_ _
        calc #{ab ∈ A ×ˢ B | Bad ab} * (#S * #S ^ (ℓ₀ + ℓ₁))
            = #{ab ∈ A ×ˢ B | Bad ab} * #S * #S ^ (ℓ₀ + ℓ₁) := by ring
          _ ≤ _ := Nat.mul_le_mul_right _ hbadcount
    _ = laneUnits ℓ₀ ℓ₁ b cs.degree * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀) := by
        rw [laneUnits, sum_laneDeg]
        ring

open Classical in
/-- The stacked front end on the lane cube, on fixed openings, counted. If `LaneValid` at `toLin`
fails for `(w̄_0, w̄_1)`, every prover is accepted with claims exact for `(w̄_0, w̄_1)` on at most
`(laneUnits + ℓ₂) · |S|^{2ℓ+ℓ₀+ℓ₂}` of the `|S|^{2ℓ+ℓ₀+ℓ₂+1}` paths. -/
theorem lane_count {b : ℕ} (hb : 1 ≤ b) (hDM : D ≤ M) (S : Finset E)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (pr : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν) {w0 w1 : Fin m → R}
    (hv : ¬ LaneValid cr idx bE rt pos lay b cs P x (inst.toLin bE rt) w0 w1) :
    #{π ∈ stackPaths S ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ | pr.LaneAccepts cr ctw idx bE rt bits b cs P x inst π ∧
        pr.LaneExact cr ctw idx bE rt pos lay bits cs P inst w0 w1 π} ≤
      (laneUnits ℓ₀ ℓ₁ b cs.degree + ℓ₂) * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀ + ℓ₂) := by
  set G := mergedPaths S ℓ₀ (ℓ₀ + ℓ₁)
  set Λ := piFinset fun _ : Fin ℓ₂ => S
  set L := inst.toLin bE rt
  set pred : MergedPath E ℓ₀ (ℓ₀ + ℓ₁) → Prop := fun ρ =>
    SumcheckPassesAt (laneDeg (ℓ₀ + ℓ₁) b cs.degree)
      (laneQ cr ctw idx bE rt pos lay b cs P x L ρ.1 ρ.2.1 ρ.2.2.1 w0 w1)
      (ρ.2.2.1 ^ 2 * vAccL cr ctw idx ρ.2.1 L.c0) (pr.sc ρ.1 ρ.2.1 ρ.2.2.1) ρ.2.2.2
  have hsplit : #{π ∈ stackPaths S ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ |
      pr.LaneAccepts cr ctw idx bE rt bits b cs P x inst π ∧
        pr.LaneExact cr ctw idx bE rt pos lay bits cs P inst w0 w1 π} =
      ∑ ρ ∈ G, #{lam ∈ Λ | pr.LaneAccepts cr ctw idx bE rt bits b cs P x inst (ρ, lam) ∧
        pr.LaneExact cr ctw idx bE rt pos lay bits cs P inst w0 w1 (ρ, lam)} :=
    card_filter_product _ _ _
  have hgood : ∀ ρ ∈ G, pred ρ →
      #{lam ∈ Λ | pr.LaneAccepts cr ctw idx bE rt bits b cs P x inst (ρ, lam) ∧
        pr.LaneExact cr ctw idx bE rt pos lay bits cs P inst w0 w1 (ρ, lam)} ≤ #S ^ ℓ₂ :=
    fun _ _ _ => (card_filter_le _ _).trans (by simp [Λ])
  have hbad : ∀ ρ ∈ G, ¬ pred ρ →
      #{lam ∈ Λ | pr.LaneAccepts cr ctw idx bE rt bits b cs P x inst (ρ, lam) ∧
        pr.LaneExact cr ctw idx bE rt pos lay bits cs P inst w0 w1 (ρ, lam)} ≤
        ℓ₂ * #S ^ (ℓ₂ - 1) := by
    rintro ⟨α, βlo, γ, r⟩ _ hg
    by_cases h1 : pr.v1 α βlo γ r = laneReads cr ctw idx bE rt pos lay cs P L βlo r 1 w1
    · by_cases h0 : pr.v0 α βlo γ r = laneReads cr ctw idx bE rt pos lay cs P L βlo r inst.u w0
      · refine (Finset.card_eq_zero.mpr (filter_eq_empty_iff.mpr fun lam _ hp => hg ?_)).trans_le
          (Nat.zero_le _)
        obtain ⟨⟨hc, hfin, -, -⟩, -⟩ := hp
        refine ⟨hc, hfin.trans ?_⟩
        simp only at h1 h0 ⊢
        rw [h1, h0]
        exact eval_laneQ cr ctw idx bE rt pos lay hDM b cs P x L α βlo γ r w0 w1
      · refine (card_le_card fun lam hlam => ?_).trans (card_stack_zeros_le bits S h0)
        rw [mem_filter] at hlam ⊢
        obtain ⟨hl, ⟨-, -, -, hY0⟩, hex⟩ := hlam
        exact ⟨hl, hY0.symm.trans (ctR_of_laneStackRows cr bE rt pos lay bits (cs.priv P) r _ lam
          inst.u _ w0 fun a => (hex a).2)⟩
    · refine (card_le_card fun lam hlam => ?_).trans (card_stack_zeros_le bits S h1)
      rw [mem_filter] at hlam ⊢
      obtain ⟨hl, ⟨-, -, hY1, -⟩, hex⟩ := hlam
      exact ⟨hl, hY1.symm.trans (ctR_of_laneStackRows cr bE rt pos lay bits (cs.priv P) r _ lam 1
        _ w1 fun a => (hex a).1)⟩
  rw [hsplit]
  calc ∑ ρ ∈ G, #{lam ∈ Λ | pr.LaneAccepts cr ctw idx bE rt bits b cs P x inst (ρ, lam) ∧
          pr.LaneExact cr ctw idx bE rt pos lay bits cs P inst w0 w1 (ρ, lam)}
      ≤ #{ρ ∈ G | pred ρ} * #S ^ ℓ₂ + #G * (ℓ₂ * #S ^ (ℓ₂ - 1)) :=
        sum_le_card_filter_mul_add G _ _ hgood hbad
    _ ≤ laneUnits ℓ₀ ℓ₁ b cs.degree * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀) * #S ^ ℓ₂ +
          #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀) * (ℓ₂ * #S ^ ℓ₂) := by
        refine Nat.add_le_add (Nat.mul_le_mul_right _
          (lane_countQ cr ctw idx bE rt pos lay hb hDM S cs P x L pr.sc hv)) ?_
        calc #G * (ℓ₂ * #S ^ (ℓ₂ - 1))
            = #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀) * (ℓ₂ * #S ^ (ℓ₂ - 1) * #S) := by
              rw [card_mergedPaths, pow_succ]
              ring
          _ ≤ #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀) * (ℓ₂ * #S ^ ℓ₂) :=
              Nat.mul_le_mul_left _ (mul_le_mul_pow_of_le_pred le_rfl)
    _ = (laneUnits ℓ₀ ℓ₁ b cs.degree + ℓ₂) * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀ + ℓ₂) := by
        rw [pow_add #S (2 * (ℓ₀ + ℓ₁) + ℓ₀) ℓ₂]
        ring

end ProtogaLattice.Protocols
