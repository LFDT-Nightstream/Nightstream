import tests.Whiteout.Honest

/-! # Construction of honest fresh and main round messages -/

namespace Whiteout
open Polynomial ProtogaLattice.Compression.Lib ProtogaLattice.Exec.IVC.DirectFresh
noncomputable section

variable {K : Type} [Field K]

def valuesAt (p : Inputs K) (W : ℕ → K) (i : Fin 3) (j : Fin 5) :=
  cubeSum 22 fun x => W x * p.weights i j x

theorem make_main (p : Inputs K) (W : ℕ → K) :
    ∃ t : Fin 22 → Pair K, replay 2 (List.ofFn fun i => main (p.rho i) (t i))
      (combinedClaim (valuesAt p W) p.omega p.mu) (mle (List.ofFn p.rho) W * p.G) := by
  let T : Fin 2 → ℕ → K := Fin.cases W (fun _ => combinedG p.weights p.omega p.mu)
  have start : combTruth 22 T productComb [] = combinedClaim (valuesAt p W) p.omega p.mu :=
    (product_truth_nil 22 T).trans (cubeSum_linear_comb 22 3 5 W p.weights p.omega p.mu)
  have finish : combTruth 22 T productComb (List.ofFn p.rho) = mle (List.ofFn p.rho) W * p.G := by
    have h := product_truth_final (List.ofFn p.rho) T
    rw [List.length_ofFn] at h
    exact h
  rw [← start, ← finish]
  have tr := combRound_truth 22 2 T productComb productComb_degree
  apply make_rounds p.rho (fun i => main (p.rho i)) (fun i => main_valid _) (fun _ _ => rfl) tr
  intro i
  have small : ((List.ofFn p.rho).take i.val).length < 22 :=
    (List.length_take_le _ _).trans_lt i.isLt
  rw [← tr.halves _ small]
  exact main_recover _ (tr.degree _ small)

theorem mle_zero_on {n : ℕ} (a : Fin n → K) (f : ℕ → K)
    (zero : ∀ i < 2 ^ n, f i = 0) : mle (List.ofFn a) f = 0 := by
  rw [mle_eq_cubeSum, List.length_ofFn, cubeSum_eq_sum_range]
  exact Finset.sum_eq_zero fun i hi => by rw [zero i (Finset.mem_range.mp hi), mul_zero]

theorem make_fresh {n : ℕ} (b : DirectBatch K 3 5) (T : Fin b.members × Option (Fin 5) → ℕ → K)
    (degree : b.Degree) (hd : b.d = 8) (d : Draw K n) (o : BatchedFreshOut K b.n)
    (shape : OpenDraw d o) (zero : ∀ j, (∀ i < 2 ^ b.n, b.residual (b.lane j) T i = 0) ∧
      ∀ i < 2 ^ b.n, b.residual (b.ccs j) T i = 0) :
    ∃ t : Fin n → Tail K, replay 8 (d.rounds t) 0 (b.truth T o.1 o.2.1 o.2.2.1 o.2.2.2.1) := by
  obtain ⟨hn, y, ho⟩ := shape
  subst n
  subst o
  have tr := b.roundTruth T degree
  have start : b.truth T d.alpha d.gamma d.beta [] = 0 := by
    rw [tr.start]
    refine Finset.sum_eq_zero fun j _ => ?_
    rw [mle_zero_on d.alpha _ (zero j).1, mle_zero_on d.alpha _ (zero j).2]
    ring
  have rt := tr.roundTruth d.alpha d.gamma d.beta
  rw [hd] at rt
  rw [← start]
  apply make_rounds d.point (fun i => fresh (d.alpha i) (d.point i))
    (fun i => fresh_valid _ _) (fun _ _ => rfl) rt
  intro i
  have len : i.val < (List.ofFn d.alpha).length := by simp
  refine batch_recover b T degree hd d.alpha d.gamma d.beta _
    ((List.ofFn d.alpha).take i.val) ((List.ofFn d.alpha).drop (i.val+1)) (d.alpha i) ?_ ?_
  · have h := List.take_append_drop i.val (List.ofFn d.alpha)
    rw [List.drop_eq_getElem_cons len, List.getElem_ofFn] at h
    exact h.symm
  · simp

variable {B : Fin 2 → DirectBatch K 3 5} {owner : Fin 3 → Fin 2} {A : Matrices K}
    {o : BatchResults B} {p : Inputs K}

theorem terminal_truth (W : ℕ → K) (routing : ∀ g j, owner ((B g).run j) = g)
    (weights : p.weights = scalarWeights B owner A o) (g : Fin 2)
    (len : (o g).2.2.2.1.length = (B g).n) :
    let b := B g
    b.truth (b.columns 22 W A) (o g).1 (o g).2.1 (o g).2.2.1 (o g).2.2.2.1 =
      terminal b (o g) (valuesAt p W) := by
  dsimp only
  unfold terminal DirectBatch.truth
  have finish := combTruth_final ((B g).tables ((B g).columns 22 W A) (o g).1)
    ((B g).combination (o g).2.1 (o g).2.2.1) (o g).2.2.2.1
  rw [len] at finish
  rw [finish]
  apply congrArg (fun z => MvPolynomial.eval z _)
  funext s
  cases s with
  | none => exact mle_eqAt _ _ (len.trans List.length_ofFn.symm)
  | some s =>
    rcases s with ⟨j, _ | e⟩
    · change mle _ (fun i => _ + (0 : K)) = mle _ _ + 0
      simp
    · change mle _ (fun i => _ + cubeSum 22 (fun x => W x * A _ e i x)) =
        mle _ _ + valuesAt p W _ e
      rw [mle_add, mle_weighted, valuesAt, weights]
      have same := congrArg (fun group => (o group).2.2.2.1) (routing g j)
      simp only [scalarWeights]
      rw [show (o (owner ((B g).run j))).2.2.2.1 = (o g).2.2.2.1 from same]

omit [Field K] in
theorem OpenDraw.length {n m : ℕ} {d : Draw K n} {o : BatchedFreshOut K m}
    (h : OpenDraw d o) : o.2.2.2.1.length = m := by
  obtain ⟨hn, y, rfl⟩ := h
  exact List.length_ofFn

theorem make_source (W : ℕ → K) (deg : ∀ g, (B g).Degree) (eight : ∀ g, (B g).d = 8)
    (routing : ∀ g j, owner ((B g).run j) = g) (layout : Layout p B owner A o)
    (ok : Cleared B A W 22) : ∃ v, Source p W v ∧ v.named = valuesAt p W := by
  obtain ⟨l, hl⟩ := make_fresh (B 0) _ (deg 0) (eight 0) p.wasm (o 0) layout.first (ok 0)
  obtain ⟨r, hr⟩ := make_fresh (B 1) _ (deg 1) (eight 1) p.interleaving (o 1) layout.second (ok 1)
  obtain ⟨q, hq⟩ := make_main p W
  let v : Values K := ⟨l, r, valuesAt p W, q, mle (List.ofFn p.rho) W⟩
  rw [terminal_truth W routing layout.weights 0 layout.first.length] at hl
  rw [terminal_truth W routing layout.weights 1 layout.second.length] at hr
  refine ⟨v, ⟨?_, ?_, hq, rfl⟩, rfl⟩
  · rw [← layout.firstForm]; exact hl
  · rw [← layout.secondForm]; exact hr

end
end Whiteout
