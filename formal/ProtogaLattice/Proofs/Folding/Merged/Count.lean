import ProtogaLattice.Spec.Folding.Merged.FrontEnd

/-!
# DR-015's merged front end on fixed openings, counted

Decision record: `paper/decisions/DR-015-merged-sumcheck.md`, section 5 ("Knowledge error"), and
DR-002's binding route, which fixes the openings before the challenges and counts the paths.

`merged_sound_treeL` needs a tree. Here the openings `(w̄_0, w̄_1)` are fixed and `MergedValidL`
fails, for the accumulator's linear equation `L` (`AccLin`). A path is
`(α, β_lo, γ, r') ∈ S^ℓ × S^{ℓ₀} × S × S^ℓ` (`mergedPaths`, `|S|^{2ℓ+ℓ₀+1}` of them,
`ℓ = ℓ₀ + ℓ₁`). They are the paths of the front end's tree whose every node has the children `S`
(`mem_mergedTree_const`).

* `merged_countL`: every prover is accepted with exact claims on at most
  `mergedUnits · |S|^{2ℓ+ℓ₀}` paths, with
  `mergedUnits = 2 + ℓ + ℓ₀ + 2b ℓ₀ + max(2b, deg + 1) ℓ₁`: `2` for `γ` (`Q` has degree `2` in
  `γ`), `ℓ` for `α` and `ℓ₀` for `β_lo` (multilinear), and the rounds' degrees
  (`RoK.sumcheck_count_at`). A path counts only if `A_0(α) = A_1(α) = 0` and `∑_x Acc − v_acc = 0`
  at `β_lo`, which a failing fresh opening allows for at most `ℓ |S|^{ℓ−1}` values of `α` and a
  failing accumulator for at most `ℓ₀ |S|^{ℓ₀−1}` values of `β_lo`; or `γ` is one of the at most
  `2` roots of the nonzero `A_0 + γ A_1 + γ² A_2`; or the sum-check passes on a false claim. The
  count does not depend on `L`; DR-015's accumulator is `L = toLin` (`merged_count`).
* `mergedUnits_v1`: at `b = 2`, `ℓ₀ = 6`, `ℓ₁ = 20` and degree `7`, v1's sizes (DR-026, DR-028), it
  is `218`.
* `merged_count_divL`: the fraction of the paths is at most `mergedUnits/|S|`, so `218/|E|` at
  v1's sizes with `S = E` (`merged_count_div` at `toLin`).
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset Fintype ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK

section Paths

variable {E : Type*}

/-- The merged front end's paths `S^ℓ × S^{ℓ₀} × S × S^ℓ`, in transcript order. -/
def mergedPaths (S : Finset E) (ℓ₀ ℓ : ℕ) : Finset (MergedPath E ℓ₀ ℓ) :=
  piFinset (fun _ : Fin ℓ => S) ×ˢ (piFinset (fun _ : Fin ℓ₀ => S) ×ˢ
    (S ×ˢ piFinset fun _ : Fin ℓ => S))

theorem card_mergedPaths (S : Finset E) (ℓ₀ ℓ : ℕ) :
    #(mergedPaths S ℓ₀ ℓ) = #S ^ (2 * ℓ + ℓ₀ + 1) := by
  simp only [mergedPaths, card_product, card_piFinset, prod_const, card_univ, Fintype.card_fin]
  ring

end Paths

section Const

universe v

variable {E : Type v} {ℓ₀ ℓ₁ : ℕ}

/-- The paths of the front end's tree whose every node has the children `S` are the paths with
every coordinate in `S`. -/
theorem mem_mergedTree_const {S : Finset E} {ρ : MergedPath E ℓ₀ (ℓ₀ + ℓ₁)} :
    ρ ∈ mergedTree (fun _ _ => S) (fun _ _ _ => S) (fun _ _ => S) (fun _ _ _ _ _ => S) ↔
      ρ ∈ mergedPaths S ℓ₀ (ℓ₀ + ℓ₁) := by
  simp [mergedTree, mergedPaths, ChallengeTree.IsPath, mem_product, Fintype.mem_piFinset]

end Const

/-- DR-015's error units for the merged front end: `2` for `γ`, `ℓ₀ + ℓ₁` for `α`, `ℓ₀` for
`β_lo`, and `∑_i mergedDeg i` for the rounds. -/
def mergedUnits (ℓ₀ ℓ₁ b dg : ℕ) : ℕ :=
  2 + (ℓ₀ + ℓ₁) + ℓ₀ + (2 * b * ℓ₀ + max (2 * b) (dg + 1) * ℓ₁)

/-- v1's sizes, a CCS of degree `7` with `2^20` rows: `218` units. -/
theorem mergedUnits_v1 : mergedUnits 6 20 2 7 = 218 := by
  decide

/-- `c ≤ n |S|^{n−1}` gives `c |S| ≤ n |S|^n`, also at `n = 0`. -/
theorem mul_le_mul_pow_of_le_pred {c n s : ℕ} (h : c ≤ n * s ^ (n - 1)) : c * s ≤ n * s ^ n := by
  calc c * s ≤ n * s ^ (n - 1) * s := Nat.mul_le_mul_right _ h
    _ = s * (n * 1 * s ^ (n - 1)) := by ring
    _ = n * s ^ n := by rw [mul_mul_pow_pred, mul_one]

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E) {ℓ₁ m s κ t : ℕ}
  (pos : (Fin ℓ₁ → Bool) ≃ Fin m) [Fact q.Prime]

open Classical in
/-- The merged front end on fixed openings, counted, for the accumulator's linear equation `L`. If
`MergedValidL` fails for `(w̄_0, w̄_1)`, every prover is accepted with claims exact for
`(w̄_0, w̄_1)` on at most `mergedUnits · |S|^{2ℓ+ℓ₀}` of the `|S|^{2ℓ+ℓ₀+1}` paths. -/
theorem merged_countL {b : ℕ} (hb : 1 ≤ b) (hD : 1 ≤ D) (hDM : D ≤ M) (S : Finset E)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (L : AccLin R E ℓ₁ ((s + 1) * ν))
    (pr : MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν)) {w0 w1 : Fin m → R}
    (hv : ¬ MergedValidL cr idx bE pos b cs P x L w0 w1) :
    #{ρ ∈ mergedPaths S ℓ₀ (ℓ₀ + ℓ₁) | pr.AcceptsL cr ctw idx bE b cs P x L ρ ∧
        pr.ExactL bE pos cs P L w0 w1 ρ} ≤
      mergedUnits ℓ₀ ℓ₁ b cs.degree * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀) := by
  set A := piFinset fun _ : Fin (ℓ₀ + ℓ₁) => S
  set B := piFinset fun _ : Fin ℓ₀ => S
  have hA : #A = #S ^ (ℓ₀ + ℓ₁) := by simp [A]
  have hB : #B = #S ^ ℓ₀ := by simp [B]
  set A0 : (Fin (ℓ₀ + ℓ₁) → E) → E := fun α =>
    ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshNC cr idx pos b w1 y)
  set A1 : (Fin (ℓ₀ + ℓ₁) → E) → E := fun α =>
    ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshCCS cr pos cs P x w1 y)
  set Z := accZL bE pos (cs.priv P) L.r L.ω L.c0 L.u w0
  set A2 : (Fin ℓ₀ → E) → E := fun βlo =>
    ∑ y, eqVal βlo (cube y) * algebraMap (ZMod q) E ((cr.rep Z).coeff (idx y))
  have hA2 : ∀ βlo, cubeSum (accPolyL cr ctw idx bE pos (cs.priv P) L.r L.ω βlo L.u w0) -
      vAccL cr ctw idx βlo L.c0 = A2 βlo := fun βlo => by
    rw [cubeSum_accPolyL_sub_vAccL cr ctw idx bE pos hDM, ctAt_eqLo_eq_sum_cube cr ctw idx hDM]
  set pred : MergedPath E ℓ₀ (ℓ₀ + ℓ₁) → Prop := fun ρ =>
    pr.AcceptsL cr ctw idx bE b cs P x L ρ ∧ pr.ExactL bE pos cs P L w0 w1 ρ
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
      #S * ((∑ i, mergedDeg ℓ₀ ℓ₁ b cs.degree i) * #S ^ (ℓ₀ + ℓ₁ - 1)) := by
    rintro ⟨α, βlo⟩ _ hbad
    have hc : ∃ i, (![A0 α, A1 α, A2 βlo] : Fin 3 → E) i ≠ 0 := by
      by_contra hc
      push Not at hc
      exact hbad ⟨hc 0, hc 1, hc 2⟩
    obtain ⟨i₀, hi₀⟩ := hc
    have hγ := card_batch_zeros_le (k := 3) S hi₀
    refine (sum_le_card_filter_mul_add S
      (fun γ => ∑ i : Fin 3, γ ^ (i : ℕ) * (![A0 α, A1 α, A2 βlo] : Fin 3 → E) i = 0) _
      (M := #S ^ (ℓ₀ + ℓ₁))
      (m := (∑ i, mergedDeg ℓ₀ ℓ₁ b cs.degree i) * #S ^ (ℓ₀ + ℓ₁ - 1))
      (fun γ _ _ => (card_filter_le _ _).trans hA.le) fun γ _ hγ0 => ?_).trans
      (Nat.add_le_add_right (Nat.mul_le_mul_right _ hγ) _)
    refine le_trans (card_le_card fun r hr => ?_) (sumcheck_count_at (sampling_field S)
      (degreeOf_mergedQL_le cr ctw idx bE pos hb cs P x L α βlo γ w0 w1)
      (c := γ ^ 2 * vAccL cr ctw idx βlo L.c0) (fun h0 => hγ0 ?_) (pr.sc α βlo γ))
    · rw [mem_filter] at hr ⊢
      exact ⟨hr.1, hr.2.1.1, hr.2.1.2.trans (eval_mergedQL_of_exact cr ctw idx bE pos hD hDM b cs
        P x L α βlo γ r hr.2.2)⟩
    · rw [cubeSum_mergedQL] at h0
      simp only [Fin.sum_univ_three, Fin.val_zero, Fin.val_one, Fin.val_two, pow_zero,
        pow_one, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
        Matrix.head_cons, Matrix.tail_cons, one_mul, A0, A1]
      linear_combination -h0 - γ ^ 2 * hA2 βlo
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
    · by_cases hsat : cs.Sat (pubSubst P x (decodeCoeff cr pos w1))
      · have hZ : Z ≠ 0 := fun h0 => hv ⟨hNC, hsat, sub_eq_zero.mp h0⟩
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
        have hsub : {ab ∈ A ×ˢ B | Bad ab} ⊆ A ×ˢ {βlo ∈ B | A2 βlo = 0} := fun ab hab => by
          rw [mem_filter, mem_product] at hab
          rw [mem_product, mem_filter]
          exact ⟨hab.1.1, hab.1.2, hab.2.2.2⟩
        have hzc := mul_le_mul_pow_of_le_pred (s := #S) (card_zeroCheck_zeros_le S
          (h := fun y => algebraMap (ZMod q) E ((cr.rep Z).coeff (idx y)))
          (x₀ := idx.symm ⟨k, hkD.trans_le hDM⟩) hy₀)
        calc #{ab ∈ A ×ˢ B | Bad ab} * #S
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
      · have hinst : ¬ (cs.inst P x).Sat (decodeCoeff cr pos w1) := fun h =>
          hsat ((cs.inst_sat_iff P x (decodeCoeff_zero cr pos w1)).mp h)
        obtain ⟨xhi, hxhi⟩ : ∃ xhi, (cs.inst P x).rowVal (decodeCoeff cr pos w1) xhi ≠ 0 := by
          by_contra h
          push Not at h
          exact hinst h
        refine hfresh (f := fun y => algebraMap (ZMod q) E (freshCCS cr pos cs P x w1 y))
          (y₀ := Fin.append (fun _ => false) xhi) ?_ fun ab hab => hab.2.1
        refine (map_ne_zero_iff _ (algebraMap (ZMod q) E).injective).mpr ?_
        simpa [freshCCS, Fin.append_right] using hxhi
    · obtain ⟨y₀, hy₀⟩ := not_forall.mp hNC
      exact hfresh (f := fun y => algebraMap (ZMod q) E (freshNC cr idx pos b w1 y)) (y₀ := y₀)
        ((map_ne_zero_iff _ (algebraMap (ZMod q) E).injective).mpr hy₀) fun ab hab => hab.1
  rw [hsplit]
  calc ∑ ab ∈ A ×ˢ B, g ab
      ≤ #{ab ∈ A ×ˢ B | Bad ab} * (#S * #S ^ (ℓ₀ + ℓ₁)) + #(A ×ˢ B) * (2 * #S ^ (ℓ₀ + ℓ₁) +
          #S * ((∑ i, mergedDeg ℓ₀ ℓ₁ b cs.degree i) * #S ^ (ℓ₀ + ℓ₁ - 1))) :=
        sum_le_card_filter_mul_add _ Bad g hbadle hgood
    _ ≤ (ℓ₀ + ℓ₁ + ℓ₀) * #S ^ (ℓ₀ + ℓ₁ + ℓ₀) * #S ^ (ℓ₀ + ℓ₁) + #S ^ (ℓ₀ + ℓ₁) * #S ^ ℓ₀ *
          (2 * #S ^ (ℓ₀ + ℓ₁) + (∑ i, mergedDeg ℓ₀ ℓ₁ b cs.degree i) * #S ^ (ℓ₀ + ℓ₁)) := by
        rw [card_product, hA, hB, mul_sum_mul_pow_pred]
        refine Nat.add_le_add_right ?_ _
        calc #{ab ∈ A ×ˢ B | Bad ab} * (#S * #S ^ (ℓ₀ + ℓ₁))
            = #{ab ∈ A ×ˢ B | Bad ab} * #S * #S ^ (ℓ₀ + ℓ₁) := by ring
          _ ≤ _ := Nat.mul_le_mul_right _ hbadcount
    _ = mergedUnits ℓ₀ ℓ₁ b cs.degree * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀) := by
        rw [mergedUnits, sum_mergedDeg]
        ring

open Classical in
/-- The merged front end on fixed openings, counted. If `MergedValid` fails for `(w̄_0, w̄_1)`,
every prover is accepted with claims exact for `(w̄_0, w̄_1)` on at most
`mergedUnits · |S|^{2ℓ+ℓ₀}` of the `|S|^{2ℓ+ℓ₀+1}` paths. -/
theorem merged_count {b : ℕ} (hb : 1 ≤ b) (hD : 1 ≤ D) (hDM : D ≤ M) (S : Finset E)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
    (pr : MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν)) {w0 w1 : Fin m → R}
    (hv : ¬ MergedValid cr idx bE pos b cs P x inst w0 w1) :
    #{ρ ∈ mergedPaths S ℓ₀ (ℓ₀ + ℓ₁) | pr.Accepts cr ctw idx bE b cs P x inst ρ ∧
        pr.Exact bE pos cs P inst w0 w1 ρ} ≤
      mergedUnits ℓ₀ ℓ₁ b cs.degree * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀) :=
  merged_countL cr ctw idx bE pos hb hD hDM S cs P x inst.toLin pr
    ((mergedValid_iff_lin cr idx bE pos b cs P x inst w0 w1).not.mp hv)

open Classical in
/-- The fraction form: if `MergedValidL` fails, at most a `mergedUnits/|S|` fraction of the paths
accept with exact claims. -/
theorem merged_count_divL {b : ℕ} (hb : 1 ≤ b) (hD : 1 ≤ D) (hDM : D ≤ M) (S : Finset E)
    (hS : S.Nonempty) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (L : AccLin R E ℓ₁ ((s + 1) * ν))
    (pr : MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν)) {w0 w1 : Fin m → R}
    (hv : ¬ MergedValidL cr idx bE pos b cs P x L w0 w1) :
    (#{ρ ∈ mergedPaths S ℓ₀ (ℓ₀ + ℓ₁) | pr.AcceptsL cr ctw idx bE b cs P x L ρ ∧
        pr.ExactL bE pos cs P L w0 w1 ρ} : ℚ) / #(mergedPaths S ℓ₀ (ℓ₀ + ℓ₁)) ≤
      mergedUnits ℓ₀ ℓ₁ b cs.degree / #S := by
  have hnat : #{ρ ∈ mergedPaths S ℓ₀ (ℓ₀ + ℓ₁) | pr.AcceptsL cr ctw idx bE b cs P x L ρ ∧
      pr.ExactL bE pos cs P L w0 w1 ρ} * #S ≤
        mergedUnits ℓ₀ ℓ₁ b cs.degree * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀ + 1) := by
    rw [pow_succ, ← mul_assoc]
    exact Nat.mul_le_mul_right _ (merged_countL cr ctw idx bE pos hb hD hDM S cs P x L pr hv)
  rw [card_mergedPaths, div_le_div_iff₀ (by exact_mod_cast pow_pos hS.card_pos _)
    (by exact_mod_cast hS.card_pos)]
  exact_mod_cast hnat

open Classical in
/-- The fraction form: if `MergedValid` fails, at most a `mergedUnits/|S|` fraction of the paths
accept with exact claims. -/
theorem merged_count_div {b : ℕ} (hb : 1 ≤ b) (hD : 1 ≤ D) (hDM : D ≤ M) (S : Finset E)
    (hS : S.Nonempty) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
    (pr : MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν)) {w0 w1 : Fin m → R}
    (hv : ¬ MergedValid cr idx bE pos b cs P x inst w0 w1) :
    (#{ρ ∈ mergedPaths S ℓ₀ (ℓ₀ + ℓ₁) | pr.Accepts cr ctw idx bE b cs P x inst ρ ∧
        pr.Exact bE pos cs P inst w0 w1 ρ} : ℚ) / #(mergedPaths S ℓ₀ (ℓ₀ + ℓ₁)) ≤
      mergedUnits ℓ₀ ℓ₁ b cs.degree / #S :=
  merged_count_divL cr ctw idx bE pos hb hD hDM S hS cs P x inst.toLin pr
    ((mergedValid_iff_lin cr idx bE pos b cs P x inst w0 w1).not.mp hv)

end ProtogaLattice.Protocols
