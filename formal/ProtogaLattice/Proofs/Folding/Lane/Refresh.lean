import ProtogaLattice.Spec.Folding.Lane.Refresh
import ProtogaLattice.Proofs.Folding.Lane.Count

/-!
# DR-020's refresh on the lane cube, on fixed openings, counted

Decision records: `paper/decisions/DR-038-incremental-memory.md`, Route A's item 1, and
`paper/decisions/DR-020-refresh.md`, section 2. As `Proofs.Folding.Lane.Count` does for the light
step, the openings are fixed: the fresh opening `w_f` and the `K` children `w_j`. Here
`LaneRefreshValid` at `toLin` fails. A path is a `RefreshPath`, counted over `refreshPaths S`,
`|S|^{2ℓ+ℓ₀+ℓ₂+2}` of them for `ℓ = ℓ₀ + ℓ₁`.

* `laneRefresh_countQ`: the sum-check of `laneRefreshQ` passes on at most
  `(laneUnits + K) · |S|^{2ℓ+ℓ₀+1}` of the paths `(α, β_lo, θ, γ, r')`. The `K` units are `θ`'s.
  `∑_{i ≤ K} θ^i A_{0,i}(α)` has degree `K` in `θ` (`card_batch_zeros_le`), and `γ`, the rounds,
  `α` and `β_lo` cost what they cost the light step (`batch_sumcheck_count`, `lane_ccsAcc_count`).
* `laneRefresh_count`: every prover is accepted with exact claims on at most
  `(laneUnits + K + ℓ₂) · |S|^{2ℓ+ℓ₀+ℓ₂+1}` paths. If the values of the fresh input or of a child
  are not its true readings, that input's stacked claim's check holds for at most
  `ℓ₂ |S|^{ℓ₂−1}` of the `λ⃗`. Otherwise the final check is `Q_R(r')` (`eval_laneRefreshQ`).
* `laneRefreshUnits_v1`: `250` at v1's sizes with DR-038's `14` children, `233 + 14 + 3`, within the
  binding route's budget of `255`.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset Fintype ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK

section Paths

variable {E : Type*}

/-- The refresh's sum-check paths `S^ℓ × S^{ℓ₀} × S × S × S^ℓ`, in transcript order. -/
def refreshFrontPaths (S : Finset E) (ℓ₀ ℓ : ℕ) : Finset (RefreshFrontPath E ℓ₀ ℓ) :=
  piFinset (fun _ : Fin ℓ => S) ×ˢ (piFinset (fun _ : Fin ℓ₀ => S) ×ˢ
    (S ×ˢ (S ×ˢ piFinset fun _ : Fin ℓ => S)))

theorem card_refreshFrontPaths (S : Finset E) (ℓ₀ ℓ : ℕ) :
    #(refreshFrontPaths S ℓ₀ ℓ) = #S ^ (2 * ℓ + ℓ₀ + 2) := by
  simp only [refreshFrontPaths, card_product, card_piFinset, prod_const, card_univ,
    Fintype.card_fin]
  ring

/-- The stacked refresh's paths: `refreshFrontPaths`, then `λ⃗ ∈ S^{ℓ₂}`. -/
def refreshPaths (S : Finset E) (ℓ₀ ℓ ℓ₂ : ℕ) : Finset (RefreshPath E ℓ₀ ℓ ℓ₂) :=
  refreshFrontPaths S ℓ₀ ℓ ×ˢ piFinset fun _ : Fin ℓ₂ => S

theorem card_refreshPaths (S : Finset E) (ℓ₀ ℓ ℓ₂ : ℕ) :
    #(refreshPaths S ℓ₀ ℓ ℓ₂) = #S ^ (2 * ℓ + ℓ₀ + ℓ₂ + 2) := by
  rw [refreshPaths, card_product, card_refreshFrontPaths, card_piFinset, prod_const, card_univ,
    Fintype.card_fin, ← pow_add]
  ring

end Paths

/-- v1's sizes with DR-038's `14` children: `250` units, `233` for the light front end, `14` for
`θ` and `3` for `λ⃗`, which is `65 + 9 ℓ₁ + 14` at `ℓ₁ = 19`. -/
theorem laneRefreshUnits_v1 :
    laneUnits 6 19 2 7 + 14 + 3 = 250 ∧ laneUnits 6 19 2 7 + 14 + 3 = 65 + 9 * 19 + 14 := by
  decide

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₁ ℓz m s κ t ℓ₂ K : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (lay : Layout q ℓz m D) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) [Fact q.Prime]

open Classical in
/-- The refresh's sum-check on fixed openings, counted. If `LaneRefreshValid` fails for the fresh
opening `w_f` and the children `w_j`, the sum-check of `laneRefreshQ` passes for the claim
`γ² v_acc` on at most `(laneUnits + K) · |S|^{2ℓ+ℓ₀+1}` of the `|S|^{2ℓ+ℓ₀+2}` paths
`(α, β_lo, θ, γ, r')`. -/
theorem laneRefresh_countQ {b : ℕ} (hb : 1 ≤ b) (hDM : D ≤ M) (S : Finset E)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν))
    (sc : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → E → SumcheckProver E (ℓ₀ + ℓ₁))
    {wf : Fin m → R} {w : Fin K → Fin m → R}
    (hv : ¬ LaneRefreshValid cr idx bE rt pos lay b cs P x L wf w) :
    #{ρ ∈ refreshFrontPaths S ℓ₀ (ℓ₀ + ℓ₁) | SumcheckPassesAt (laneDeg (ℓ₀ + ℓ₁) b cs.degree)
        (laneRefreshQ cr ctw idx bE rt pos lay b cs P x L ρ.1 ρ.2.1 ρ.2.2.1 ρ.2.2.2.1 wf w)
        (ρ.2.2.2.1 ^ 2 * vAccL cr ctw idx ρ.2.1 L.c0) (sc ρ.1 ρ.2.1 ρ.2.2.1 ρ.2.2.2.1)
        ρ.2.2.2.2} ≤
      (laneUnits ℓ₀ ℓ₁ b cs.degree + K) * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀ + 1) := by
  set A := piFinset fun _ : Fin (ℓ₀ + ℓ₁) => S
  set B := piFinset fun _ : Fin ℓ₀ => S
  have hA : #A = #S ^ (ℓ₀ + ℓ₁) := by simp [A]
  have hB : #B = #S ^ ℓ₀ := by simp [B]
  set A0 : (Fin (ℓ₀ + ℓ₁) → E) → E := fun α =>
    ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshNC cr idx pos b wf y)
  set Ac : Fin K → (Fin (ℓ₀ + ℓ₁) → E) → E := fun j α =>
    ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshNC cr idx pos b (w j) y)
  set A1 : (Fin (ℓ₀ + ℓ₁) → E) → E := fun α =>
    ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (laneCCS cr lay cs P x wf y)
  set Z := laneAccZ bE rt pos lay (cs.priv P) L.r L.ω L.c0 L.u (recomb w)
  set A2 : (Fin ℓ₀ → E) → E := fun βlo =>
    ∑ y, eqVal βlo (cube y) * algebraMap (ZMod q) E ((cr.rep Z).coeff (idx y))
  have hA2 : ∀ βlo, cubeSum (laneAccPoly bE rt pos lay ctw idx (cs.priv P) L.r L.ω βlo L.u
      (recomb w)) - vAccL cr ctw idx βlo L.c0 = A2 βlo := fun βlo => by
    rw [cubeSum_laneAccPoly_sub_vAccL bE rt pos lay ctw idx hDM,
      ctAt_eqLo_eq_sum_cube cr ctw idx hDM]
  set cθ : (Fin (ℓ₀ + ℓ₁) → E) → Fin (K + 1) → E := fun α => Fin.cons (A0 α) fun j => Ac j α
  set Aθ : (Fin (ℓ₀ + ℓ₁) → E) → E → E := fun α θ => ∑ i : Fin (K + 1), θ ^ (i : ℕ) * cθ α i
  have hAθ : ∀ α θ, Aθ α θ = A0 α + ∑ j : Fin K, θ ^ ((j : ℕ) + 1) * Ac j α := fun α θ => by
    simp only [Aθ, cθ, Fin.sum_univ_succ, Fin.cons_zero, Fin.cons_succ, Fin.val_zero, pow_zero,
      one_mul, Fin.val_succ]
  set pred : RefreshFrontPath E ℓ₀ (ℓ₀ + ℓ₁) → Prop := fun ρ =>
    SumcheckPassesAt (laneDeg (ℓ₀ + ℓ₁) b cs.degree)
      (laneRefreshQ cr ctw idx bE rt pos lay b cs P x L ρ.1 ρ.2.1 ρ.2.2.1 ρ.2.2.2.1 wf w)
      (ρ.2.2.2.1 ^ 2 * vAccL cr ctw idx ρ.2.1 L.c0) (sc ρ.1 ρ.2.1 ρ.2.2.1 ρ.2.2.2.1) ρ.2.2.2.2
  set Bad : (Fin (ℓ₀ + ℓ₁) → E) × (Fin ℓ₀ → E) → Prop := fun ab =>
    A0 ab.1 = 0 ∧ (∀ j, Ac j ab.1 = 0) ∧ A1 ab.1 = 0 ∧ A2 ab.2 = 0
  set Zθ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → Prop := fun α βlo θ =>
    Aθ α θ = 0 ∧ A1 α = 0 ∧ A2 βlo = 0
  set h : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → ℕ := fun α βlo θ =>
    ∑ γ ∈ S, #{r ∈ A | pred (α, βlo, θ, γ, r)}
  set g : (Fin (ℓ₀ + ℓ₁) → E) × (Fin ℓ₀ → E) → ℕ := fun ab => ∑ θ ∈ S, h ab.1 ab.2 θ
  set good : ℕ := 2 * #S ^ (ℓ₀ + ℓ₁) +
    #S * ((∑ i, laneDeg (ℓ₀ + ℓ₁) b cs.degree i) * #S ^ (ℓ₀ + ℓ₁ - 1))
  have hsplit : #{ρ ∈ refreshFrontPaths S ℓ₀ (ℓ₀ + ℓ₁) | pred ρ} = ∑ ab ∈ A ×ˢ B, g ab := by
    rw [refreshFrontPaths, card_filter_product, sum_product]
    refine sum_congr rfl fun α _ => ?_
    rw [card_filter_product]
    refine sum_congr rfl fun βlo _ => ?_
    rw [card_filter_product]
    exact sum_congr rfl fun θ _ => card_filter_product _ _ _
  have hθgood : ∀ α βlo θ, ¬ Zθ α βlo θ → h α βlo θ ≤ good := by
    intro α βlo θ hz
    have hc : ∃ i, (![Aθ α θ, A1 α, A2 βlo] : Fin 3 → E) i ≠ 0 := by
      by_contra hc
      push Not at hc
      exact hz ⟨hc 0, hc 1, hc 2⟩
    obtain ⟨i₀, hi₀⟩ := hc
    refine batch_sumcheck_count S
      (Q := fun γ => laneRefreshQ cr ctw idx bE rt pos lay b cs P x L α βlo θ γ wf w)
      (c := fun γ => γ ^ 2 * vAccL cr ctw idx βlo L.c0)
      (fun γ => degreeOf_laneRefreshQ_le cr ctw idx bE rt pos lay hb cs P x L α βlo θ γ wf w)
      (fun γ => ?_) hi₀ (sc α βlo θ)
    rw [cubeSum_laneRefreshQ, cubeSum_laneQ]
    simp only [Fin.sum_univ_three, Fin.val_zero, Fin.val_one, Fin.val_two, pow_zero, pow_one,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons,
      Matrix.tail_cons, one_mul]
    rw [hAθ]
    simp only [A0, A1, Ac]
    linear_combination γ ^ 2 * hA2 βlo
  have hθall : ∀ α βlo θ, h α βlo θ ≤ #S * #S ^ (ℓ₀ + ℓ₁) := fun α βlo θ =>
    (sum_le_sum fun γ _ => (card_filter_le _ _).trans hA.le).trans (by rw [sum_const, smul_eq_mul])
  have hθcount : ∀ ab, ¬ Bad ab → #{θ ∈ S | Zθ ab.1 ab.2 θ} ≤ K := by
    rintro ⟨α, βlo⟩ hbad
    by_cases h12 : A1 α = 0 ∧ A2 βlo = 0
    · have hc : ∃ i, cθ α i ≠ 0 := by
        by_contra hc
        push Not at hc
        exact hbad ⟨hc 0, fun j => hc j.succ, h12.1, h12.2⟩
      obtain ⟨i₀, hi₀⟩ := hc
      refine (card_le_card fun θ hθ => ?_).trans (card_batch_zeros_le (k := K + 1) S hi₀)
      rw [mem_filter] at hθ ⊢
      exact ⟨hθ.1, hθ.2.1⟩
    · refine (Finset.card_eq_zero.mpr (filter_eq_empty_iff.mpr fun θ _ hz =>
        h12 ⟨hz.2.1, hz.2.2⟩)).trans_le (Nat.zero_le _)
  have hgood : ∀ ab ∈ A ×ˢ B, ¬ Bad ab → g ab ≤ K * (#S * #S ^ (ℓ₀ + ℓ₁)) + #S * good :=
    fun ab _ hbad => (sum_le_card_filter_mul_add S (Zθ ab.1 ab.2) (h ab.1 ab.2)
      (fun θ _ _ => hθall _ _ θ) fun θ _ hz => hθgood _ _ θ hz).trans
      (Nat.add_le_add_right (Nat.mul_le_mul_right _ (hθcount ab hbad)) _)
  have hbadle : ∀ ab ∈ A ×ˢ B, Bad ab → g ab ≤ #S * (#S * #S ^ (ℓ₀ + ℓ₁)) := fun ab _ _ =>
    (sum_le_sum fun θ _ => hθall ab.1 ab.2 θ).trans (by rw [sum_const, smul_eq_mul])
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
    by_cases hNC : ∀ y, freshNC cr idx pos b wf y = 0
    · by_cases hNCc : ∀ j y, freshNC cr idx pos b (w j) y = 0
      · refine (Nat.mul_le_mul_right _ (card_le_card fun ab hab => ?_)).trans
          (lane_ccsAcc_count cr idx bE rt pos lay hDM S cs P x L
            fun h => hv ⟨⟨hNC, h.1, h.2⟩, hNCc⟩)
        rw [mem_filter] at hab ⊢
        exact ⟨hab.1, hab.2.2.2.1, hab.2.2.2.2⟩
      · push Not at hNCc
        obtain ⟨j₀, y₀, hy₀⟩ := hNCc
        exact hfresh (f := fun y => algebraMap (ZMod q) E (freshNC cr idx pos b (w j₀) y))
          (y₀ := y₀) ((map_ne_zero_iff _ (algebraMap (ZMod q) E).injective).mpr hy₀)
          fun ab hab => hab.2.1 j₀
    · obtain ⟨y₀, hy₀⟩ := not_forall.mp hNC
      exact hfresh (f := fun y => algebraMap (ZMod q) E (freshNC cr idx pos b wf y)) (y₀ := y₀)
        ((map_ne_zero_iff _ (algebraMap (ZMod q) E).injective).mpr hy₀) fun ab hab => hab.1
  rw [hsplit]
  calc ∑ ab ∈ A ×ˢ B, g ab
      ≤ #{ab ∈ A ×ˢ B | Bad ab} * (#S * (#S * #S ^ (ℓ₀ + ℓ₁))) +
          #(A ×ˢ B) * (K * (#S * #S ^ (ℓ₀ + ℓ₁)) + #S * good) :=
        sum_le_card_filter_mul_add _ Bad g hbadle hgood
    _ ≤ (ℓ₀ + ℓ₁ + ℓ₀) * #S ^ (ℓ₀ + ℓ₁ + ℓ₀) * (#S * #S ^ (ℓ₀ + ℓ₁)) +
          #S ^ (ℓ₀ + ℓ₁) * #S ^ ℓ₀ * (K * (#S * #S ^ (ℓ₀ + ℓ₁)) + #S * (2 * #S ^ (ℓ₀ + ℓ₁) +
            (∑ i, laneDeg (ℓ₀ + ℓ₁) b cs.degree i) * #S ^ (ℓ₀ + ℓ₁))) := by
        simp only [good]
        rw [card_product, hA, hB, mul_sum_mul_pow_pred]
        refine Nat.add_le_add_right ?_ _
        calc #{ab ∈ A ×ˢ B | Bad ab} * (#S * (#S * #S ^ (ℓ₀ + ℓ₁)))
            = #{ab ∈ A ×ˢ B | Bad ab} * #S * (#S * #S ^ (ℓ₀ + ℓ₁)) := by ring
          _ ≤ _ := Nat.mul_le_mul_right _ hbadcount
    _ = (laneUnits ℓ₀ ℓ₁ b cs.degree + K) * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀ + 1) := by
        rw [laneUnits, sum_laneDeg]
        ring

open Classical in
/-- The stacked refresh on the lane cube, on fixed openings, counted. If `LaneRefreshValid` at
`toLin` fails for the fresh opening `w_f` and the `K ≥ 1` children `w_j`, every prover is accepted
with claims exact for them on at most `(laneUnits + K + ℓ₂) · |S|^{2ℓ+ℓ₀+ℓ₂+1}` of the
`|S|^{2ℓ+ℓ₀+ℓ₂+2}` paths. -/
theorem laneRefresh_count (hK : 0 < K) {b : ℕ} (hb : 1 ≤ b) (hDM : D ≤ M) (S : Finset E)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (pr : RefreshProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν K) {wf : Fin m → R}
    {w : Fin K → Fin m → R}
    (hv : ¬ LaneRefreshValid cr idx bE rt pos lay b cs P x (inst.toLin bE rt) wf w) :
    #{π ∈ refreshPaths S ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ | pr.LaneAccepts cr ctw idx bE rt bits b cs P x inst π ∧
        pr.LaneExact cr ctw idx bE rt pos lay bits cs P inst wf w π} ≤
      (laneUnits ℓ₀ ℓ₁ b cs.degree + K + ℓ₂) * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀ + ℓ₂ + 1) := by
  set G := refreshFrontPaths S ℓ₀ (ℓ₀ + ℓ₁)
  set Λ := piFinset fun _ : Fin ℓ₂ => S
  set L := inst.toLin bE rt
  set pred : RefreshFrontPath E ℓ₀ (ℓ₀ + ℓ₁) → Prop := fun ρ =>
    SumcheckPassesAt (laneDeg (ℓ₀ + ℓ₁) b cs.degree)
      (laneRefreshQ cr ctw idx bE rt pos lay b cs P x L ρ.1 ρ.2.1 ρ.2.2.1 ρ.2.2.2.1 wf w)
      (ρ.2.2.2.1 ^ 2 * vAccL cr ctw idx ρ.2.1 L.c0) (pr.sc ρ.1 ρ.2.1 ρ.2.2.1 ρ.2.2.2.1)
      ρ.2.2.2.2
  set acc : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → Prop := fun π =>
    pr.LaneAccepts cr ctw idx bE rt bits b cs P x inst π ∧
      pr.LaneExact cr ctw idx bE rt pos lay bits cs P inst wf w π
  have hsplit : #{π ∈ refreshPaths S ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ | acc π} =
      ∑ ρ ∈ G, #{lam ∈ Λ | acc (ρ, lam)} :=
    card_filter_product _ _ _
  have hgood : ∀ ρ ∈ G, pred ρ → #{lam ∈ Λ | acc (ρ, lam)} ≤ #S ^ ℓ₂ :=
    fun _ _ _ => (card_filter_le _ _).trans (by simp [Λ])
  have hbad : ∀ ρ ∈ G, ¬ pred ρ → #{lam ∈ Λ | acc (ρ, lam)} ≤ ℓ₂ * #S ^ (ℓ₂ - 1) := by
    rintro ⟨α, βlo, θ, γ, r⟩ _ hg
    by_cases hf : pr.vf (α, βlo, θ, γ, r) = laneReads cr ctw idx bE rt pos lay cs P L βlo r 1 wf
    · by_cases hc : ∀ j, pr.vc (α, βlo, θ, γ, r) j =
          laneReads cr ctw idx bE rt pos lay cs P L βlo r (childSlack inst.u j) (w j)
      · refine (Finset.card_eq_zero.mpr (filter_eq_empty_iff.mpr fun lam _ hp => hg ?_)).trans_le
          (Nat.zero_le _)
        obtain ⟨⟨hrc, hfin, -, -⟩, -⟩ := hp
        refine ⟨hrc, hfin.trans ?_⟩
        simp only at hf hc ⊢
        rw [hf, funext hc]
        exact eval_laneRefreshQ cr ctw idx bE rt pos lay hK hDM b cs P x L α βlo θ γ r wf w
      · push Not at hc
        obtain ⟨j, hj⟩ := hc
        refine (card_le_card fun lam hlam => ?_).trans (card_stack_zeros_le bits S hj)
        rw [mem_filter] at hlam ⊢
        obtain ⟨hl, ⟨-, -, -, hYc⟩, hex⟩ := hlam
        exact ⟨hl, (hYc j).symm.trans (ctR_of_laneStackRows cr bE rt pos lay bits (cs.priv P) r _
          lam (childSlack inst.u j) _ (w j) fun a => (hex a).2 j)⟩
    · refine (card_le_card fun lam hlam => ?_).trans (card_stack_zeros_le bits S hf)
      rw [mem_filter] at hlam ⊢
      obtain ⟨hl, ⟨-, -, hYf, -⟩, hex⟩ := hlam
      exact ⟨hl, hYf.symm.trans (ctR_of_laneStackRows cr bE rt pos lay bits (cs.priv P) r _ lam 1
        _ wf fun a => (hex a).1)⟩
  rw [hsplit]
  calc ∑ ρ ∈ G, #{lam ∈ Λ | acc (ρ, lam)}
      ≤ #{ρ ∈ G | pred ρ} * #S ^ ℓ₂ + #G * (ℓ₂ * #S ^ (ℓ₂ - 1)) :=
        sum_le_card_filter_mul_add G _ _ hgood hbad
    _ ≤ (laneUnits ℓ₀ ℓ₁ b cs.degree + K) * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀ + 1) * #S ^ ℓ₂ +
          #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀ + 1) * (ℓ₂ * #S ^ ℓ₂) := by
        refine Nat.add_le_add (Nat.mul_le_mul_right _
          (laneRefresh_countQ cr ctw idx bE rt pos lay hb hDM S cs P x L pr.sc hv)) ?_
        calc #G * (ℓ₂ * #S ^ (ℓ₂ - 1))
            = #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀ + 1) * (ℓ₂ * #S ^ (ℓ₂ - 1) * #S) := by
              rw [card_refreshFrontPaths, show 2 * (ℓ₀ + ℓ₁) + ℓ₀ + 2 =
                2 * (ℓ₀ + ℓ₁) + ℓ₀ + 1 + 1 by omega, pow_succ]
              ring
          _ ≤ #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀ + 1) * (ℓ₂ * #S ^ ℓ₂) :=
              Nat.mul_le_mul_left _ (mul_le_mul_pow_of_le_pred le_rfl)
    _ = (laneUnits ℓ₀ ℓ₁ b cs.degree + K + ℓ₂) * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀ + ℓ₂ + 1) := by
        rw [show 2 * (ℓ₀ + ℓ₁) + ℓ₀ + ℓ₂ + 1 = 2 * (ℓ₀ + ℓ₁) + ℓ₀ + 1 + ℓ₂ by omega,
          pow_add #S (2 * (ℓ₀ + ℓ₁) + ℓ₀ + 1) ℓ₂]
        ring

end ProtogaLattice.Protocols
