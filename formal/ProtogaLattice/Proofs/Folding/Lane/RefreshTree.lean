import ProtogaLattice.Spec.Folding.Lane.Refresh

/-!
# The refresh front end on the lane cube: soundness on trees

Decision records: `paper/decisions/DR-020-refresh.md`, section 5, and
`paper/decisions/DR-030-hybrid-encoding.md`, section 3. It is `lane_sound_tree`
(`Spec.Folding.Lane.FrontEnd`) with the round of `θ` that batches the children's range checks.

* `laneRefresh_sound_tree`: on fixed openings `w_f` and `w_j` and no norm, if every leaf of
  `refreshTree` with at least `2` children per coordinate of `α`, `β_lo` and `λ⃗`, `K + 1` values
  of `θ`, `3` values of `γ` and more than `max(2b, deg + 1)` children in every round accepts with
  exact claims, then `LaneRefreshValid` at `toLin`. Over the tree of `λ⃗` the values are the true
  readings (`eq_of_stack_tree`), then the sum-check (`sumcheck_sound_tree_at`), the three values of
  `γ` and the `K + 1` values of `θ` (`eq_zero_of_batch`), and the zero-checks over `α` and `β_lo`
  (`laneValid_of_identities`).
* `laneRefresh_sound_tree_fresh`: for a norm that is the largest centred coefficient, the fresh
  opening is in `CCSFreshRelLane` with bound `b − 1`, every child has norm at most `b − 1`, and
  the parent `∑_j d^j w_j` satisfies the stacked accumulator's equation at `r`.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₁ ℓz m s κ t ℓ₂ K : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (lay : Layout q ℓz m D) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) [Fact q.Prime] (d : ℕ)

/-- Soundness on trees, on fixed openings `w_f` and `w_j` and with no norm assumed. Let every node
of `Tα` and of every `Tβ α` have at least two children, every `Sθ α β_lo` at least `K + 1`
elements, every `Sγ α β_lo θ` at least three, every node of every `Tr α β_lo θ γ` more than
`max(2b, deg + 1)` children, and every node of every `Tlam ρ` at least two children. If at every
leaf the prover is accepted and its claims are exact for `(w_f, w_j)`, then `LaneRefreshValid` at
`toLin`. -/
theorem laneRefresh_sound_tree (hK : 0 < K) {b : ℕ} (hb : 1 ≤ b) (hDM : D ≤ M)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (pr : RefreshProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν K) (wf : Fin m → R)
    (w : Fin K → Fin m → R) {Tα : ChallengeTree E (ℓ₀ + ℓ₁)} (hα : ∀ i pre, 1 < (Tα i pre).card)
    {Tβ : (Fin (ℓ₀ + ℓ₁) → E) → ChallengeTree E ℓ₀} (hβ : ∀ α i pre, 1 < (Tβ α i pre).card)
    {Sθ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → Finset E} (hθ : ∀ α βlo, K + 1 ≤ (Sθ α βlo).card)
    {Sγ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → Finset E}
    (hγ : ∀ α βlo θ, 3 ≤ (Sγ α βlo θ).card)
    {Tr : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → E → ChallengeTree E (ℓ₀ + ℓ₁)}
    (hr : ∀ α βlo θ γ i pre, laneDeg (ℓ₀ + ℓ₁) b cs.degree i < (Tr α βlo θ γ i pre).card)
    {Tlam : RefreshFrontPath E ℓ₀ (ℓ₀ + ℓ₁) → ChallengeTree E ℓ₂}
    (hlam : ∀ ρ i pre, 1 < (Tlam ρ i pre).card)
    (h : ∀ π ∈ refreshTree Tα Tβ Sθ Sγ Tr Tlam,
      pr.LaneAccepts cr ctw idx bE rt bits d b cs P x inst π ∧
        pr.LaneExact cr ctw idx bE rt pos lay bits cs P inst wf w π) :
    LaneRefreshValid cr idx bE rt pos lay d b cs P x (inst.toLin bE rt) wf w := by
  set L := inst.toLin bE rt
  have hreads : ∀ ρ ∈ refreshFrontTree Tα Tβ Sθ Sγ Tr,
      pr.vf ρ = laneReads cr ctw idx bE rt pos lay cs P L ρ.2.1 ρ.2.2.2.2 1 wf ∧
        ∀ j, pr.vc ρ j = laneReads cr ctw idx bE rt pos lay cs P L ρ.2.1 ρ.2.2.2.2
          (childSlack inst.u j) (w j) := by
    rintro ⟨α, βlo, θ, γ, r⟩ hρ
    refine ⟨eq_of_stack_tree bits (Tlam (α, βlo, θ, γ, r)) (hlam _) fun lam hlam' => ?_,
      fun j => eq_of_stack_tree bits (Tlam (α, βlo, θ, γ, r)) (hlam _) fun lam hlam' => ?_⟩
    · obtain ⟨⟨-, -, h1, -⟩, hex⟩ := h ((α, βlo, θ, γ, r), lam) ⟨hρ, hlam'⟩
      exact h1.symm.trans (ctR_of_laneStackRows cr bE rt pos lay bits (cs.priv P) r _ lam 1 _ wf
        fun a => (hex a).1)
    · obtain ⟨⟨-, -, -, h0⟩, hex⟩ := h ((α, βlo, θ, γ, r), lam) ⟨hρ, hlam'⟩
      exact (h0 j).symm.trans (ctR_of_laneStackRows cr bE rt pos lay bits (cs.priv P) r _ lam _ _
        (w j) fun a => (hex a).2 j)
  set A0 : (Fin (ℓ₀ + ℓ₁) → E) → E := fun α =>
    ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshNC cr idx pos b wf y)
  set A1 : (Fin (ℓ₀ + ℓ₁) → E) → E := fun α =>
    ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (laneCCS cr lay cs P x wf y)
  set A2 : (Fin ℓ₀ → E) → E := fun βlo =>
    cubeSum (laneAccPoly bE rt pos lay ctw idx (cs.priv P) L.r L.ω βlo L.u (recomb d w)) -
      vAccL cr ctw idx βlo L.c0
  set a : (Fin (ℓ₀ + ℓ₁) → E) → Fin K → E := fun α j =>
    ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshNC cr idx pos b (w j) y)
  have h1 : ∀ α, Tα.IsPath α → ∀ βlo, (Tβ α).IsPath βlo → ∀ θ ∈ Sθ α βlo, ∀ γ ∈ Sγ α βlo θ,
      γ ^ 2 * vAccL cr ctw idx βlo L.c0 =
        cubeSum (laneRefreshQ cr ctw idx bE rt pos lay d b cs P x L α βlo θ γ wf w) :=
    fun α hα' βlo hβ' θ hθ' γ hγ' => sumcheck_sound_tree_at (Tr α βlo θ γ)
      (fun i pre => ⟨sampling_field _, hr α βlo θ γ i pre⟩)
      (degreeOf_laneRefreshQ_le cr ctw idx bE rt pos lay d hb cs P x L α βlo θ γ wf w)
      (pr.sc α βlo θ γ) fun r hr' => by
        have hρ : (α, βlo, θ, γ, r) ∈ refreshFrontTree Tα Tβ Sθ Sγ Tr :=
          ⟨hα', hβ', hθ', hγ', hr'⟩
        obtain ⟨lam₀, hlam₀⟩ := (Tlam (α, βlo, θ, γ, r)).exists_isPath fun i pre =>
          card_pos.mp (by have := hlam (α, βlo, θ, γ, r) i pre; omega)
        obtain ⟨⟨hc, hfin, -, -⟩, -⟩ := h ((α, βlo, θ, γ, r), lam₀) ⟨hρ, hlam₀⟩
        obtain ⟨hvf, hvc⟩ := hreads _ hρ
        refine ⟨hc, hfin.trans ?_⟩
        simp only at hvf hvc ⊢
        rw [hvf, funext hvc]
        exact eval_laneRefreshQ cr ctw idx bE rt pos lay d hK hDM b cs P x L α βlo θ γ r wf w
  have h2 : ∀ α, Tα.IsPath α → ∀ βlo, (Tβ α).IsPath βlo → ∀ θ ∈ Sθ α βlo,
      A0 α + ∑ j : Fin K, θ ^ ((j : ℕ) + 1) * a α j = 0 ∧ A1 α = 0 ∧ A2 βlo = 0 :=
    fun α hα' βlo hβ' θ hθ' => by
      have hbatch : ∀ γ ∈ Sγ α βlo θ, ∑ i : Fin 3, γ ^ (i : ℕ) *
          ![A0 α + ∑ j : Fin K, θ ^ ((j : ℕ) + 1) * a α j, A1 α, A2 βlo] i = 0 := fun γ hγ' => by
        have h' := h1 α hα' βlo hβ' θ hθ' γ hγ'
        rw [cubeSum_laneRefreshQ, cubeSum_laneQ] at h'
        simp only [Fin.sum_univ_three, Fin.val_zero, Fin.val_one, Fin.val_two, pow_zero,
          pow_one, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
          Matrix.head_cons, Matrix.tail_cons, one_mul, A0, A1, A2, a]
        linear_combination -h'
      exact ⟨eq_zero_of_batch (hγ α βlo θ) hbatch 0, eq_zero_of_batch (hγ α βlo θ) hbatch 1,
        eq_zero_of_batch (hγ α βlo θ) hbatch 2⟩
  have h3 : ∀ α, Tα.IsPath α → ∀ βlo, (Tβ α).IsPath βlo → A0 α = 0 ∧ ∀ j, a α j = 0 :=
    fun α hα' βlo hβ' => by
      have hbatch : ∀ θ ∈ Sθ α βlo, ∑ i : Fin (K + 1),
          θ ^ (i : ℕ) * (Fin.cons (A0 α) (a α) : Fin (K + 1) → E) i = 0 := fun θ hθ' => by
        rw [← (h2 α hα' βlo hβ' θ hθ').1]
        simp only [Fin.sum_univ_succ, Fin.cons_zero, Fin.cons_succ, Fin.val_zero, pow_zero,
          one_mul, Fin.val_succ]
      exact ⟨by simpa using eq_zero_of_batch (hθ α βlo) hbatch 0,
        fun j => by simpa using eq_zero_of_batch (hθ α βlo) hbatch j.succ⟩
  have hβpath : ∀ α, ∃ βlo, (Tβ α).IsPath βlo := fun α =>
    (Tβ α).exists_isPath fun i pre => card_pos.mp (by have := hβ α i pre; omega)
  have hθne : ∀ α βlo, (Sθ α βlo).Nonempty := fun α βlo => card_pos.mp (by
    have := hθ α βlo; omega)
  obtain ⟨α₀, hα₀⟩ := Tα.exists_isPath fun i pre => card_pos.mp (by have := hα i pre; omega)
  refine ⟨laneValid_of_identities cr ctw idx bE rt pos lay hDM cs P x L (recomb d w) wf hα
    (hβ α₀) (fun α hα' => (h3 α hα' _ (hβpath α).choose_spec).1)
    (fun α hα' => (h2 α hα' _ (hβpath α).choose_spec _ (hθne α _).choose_spec).2.1)
    fun βlo hβ' => (h2 α₀ hα₀ βlo hβ' _ (hθne α₀ βlo).choose_spec).2.2, fun j y => ?_⟩
  exact (map_eq_zero_iff _ (algebraMap (ZMod q) E).injective).mp
    (eq_zero_of_zeroCheck_tree Tα hα (f := fun y => algebraMap (ZMod q) E
      (freshNC cr idx pos b (w j) y)) (fun α hα' => (h3 α hα' _ (hβpath α).choose_spec).2 j) y)

/-- `laneRefresh_sound_tree` with the fresh opening in `CCSFreshRelLane`: for a norm that is the
largest centred coefficient, an opening `w_f` of `cm_f` that passes the tree is a fresh witness
with bound `b − 1`, every child `w_j` has norm at most `b − 1`, and the parent `∑_j d^j w_j`
satisfies the stacked accumulator's equation at `r` for the rows of `priv P`. -/
theorem laneRefresh_sound_tree_fresh {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) (hK : 0 < K) {b : ℕ}
    (hb : 1 ≤ b) (hDM : D ≤ M) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (pr : RefreshProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν K) {cmf : Fin κ → R} {wf : Fin m → R}
    {w : Fin K → Fin m → R} (hA : A *ᵥ wf = cmf)
    {Tα : ChallengeTree E (ℓ₀ + ℓ₁)} (hα : ∀ i pre, 1 < (Tα i pre).card)
    {Tβ : (Fin (ℓ₀ + ℓ₁) → E) → ChallengeTree E ℓ₀} (hβ : ∀ α i pre, 1 < (Tβ α i pre).card)
    {Sθ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → Finset E} (hθ : ∀ α βlo, K + 1 ≤ (Sθ α βlo).card)
    {Sγ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → Finset E}
    (hγ : ∀ α βlo θ, 3 ≤ (Sγ α βlo θ).card)
    {Tr : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → E → ChallengeTree E (ℓ₀ + ℓ₁)}
    (hr : ∀ α βlo θ γ i pre, laneDeg (ℓ₀ + ℓ₁) b cs.degree i < (Tr α βlo θ γ i pre).card)
    {Tlam : RefreshFrontPath E ℓ₀ (ℓ₀ + ℓ₁) → ChallengeTree E ℓ₂}
    (hlam : ∀ ρ i pre, 1 < (Tlam ρ i pre).card)
    (h : ∀ π ∈ refreshTree Tα Tβ Sθ Sγ Tr Tlam,
      pr.LaneAccepts cr ctw idx bE rt bits d b cs P x inst π ∧
        pr.LaneExact cr ctw idx bE rt pos lay bits cs P inst wf w π) :
    CCSFreshRelLane cr N A lay cs P x (b - 1) cmf wf ∧ (∀ j, N.vecNorm (w j) ≤ b - 1) ∧
      ∑ a : Fin ν, pow inst.β a * laneStackRow bE rt pos lay (cs.priv P) inst.r inst.G a inst.u
        inst.Y (recomb d w) = inst.e := by
  obtain ⟨⟨hNC, hsat, heq⟩, hw⟩ := laneRefresh_sound_tree cr ctw idx bE rt pos lay bits d hK hb
    hDM cs P x inst pr wf w hα hβ hθ hγ hr hlam h
  exact ⟨⟨hA, (freshNC_iff cr idx pos hN hb hDM wf).mp hNC, hsat⟩,
    fun j => (freshNC_iff cr idx pos hN hb hDM (w j)).mp (hw j),
    (laneAccEq_iff_lin bE rt pos lay (cs.priv P) inst (recomb d w)).mpr heq⟩

end ProtogaLattice.Protocols
