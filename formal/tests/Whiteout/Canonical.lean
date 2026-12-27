import tests.Whiteout.Generate

/-! # Canonical sumcheck messages for a registered create -/

namespace Whiteout.Canonical
open Polynomial ProtogaLattice.Compression.Lib ProtogaLattice.Exec.IVC.DirectFresh
noncomputable section

variable {K : Type} [Field K]

def quotientTail (a : K) (q : K[X]) : Tail K :=
  fun j => (q / (C (1 - a) + C (2 * a - 1) * X)).coeff (j.val + 1)

theorem quotientTail_fresh (a c : K) (t : Tail K) : quotientTail a (freshPoly a c t) = t := by
  have nonzero : C (1 - a) + C (2 * a - 1) * X ≠ (0 : K[X]) := by
    intro zero
    have e := congrArg (fun p : K[X] => p.eval 0 + p.eval 1) zero
    simp only [eval_add, eval_C, eval_mul, eval_X, mul_zero, add_zero, mul_one, eval_zero] at e
    exact one_ne_zero (by linear_combination e : (1 : K) = 0)
  funext j
  rw [quotientTail, freshPoly, factoredRound, mul_div_cancel_left₀ _ nonzero,
    coeff_add, coeff_C, coeff_X_mul]
  simp [coeffPoly, Fin.val_inj]

def mainPair (q : K[X]) : Pair K := ![q.coeff 0, q.coeff 2]

theorem mainPair_main (c : K) (t : Pair K) : mainPair (mainPoly c t) = t := by
  funext j
  fin_cases j <;> simp [mainPair, mainPoly, coeff_C]

def freshMessages {n : ℕ} (b : DirectBatch K 3 5)
    (T : Fin b.members × Option (Fin 5) → ℕ → K)
    (size : n = b.n) (d : Draw K n) (i : Fin n) : Tail K :=
  quotientTail (d.alpha i)
    (b.rounds T (d.alpha ∘ Fin.cast size.symm) d.gamma d.beta ((List.ofFn d.point).take i.val))

def mainMessages (p : Inputs K) (W : ℕ → K) (i : Fin 22) :=
  mainPair (combRound 22 (Fin.cases W (fun _ : Fin 1 => combinedG p.weights p.omega p.mu))
    productComb ((List.ofFn p.rho).take i.val))

private theorem replay_of_messages {n d : ℕ} (r : Fin n → K) (msg : Fin n → Round K)
    (valid : ∀ i, (msg i).Valid d) (pt : ∀ i, (msg i).challenge = r i)
    {truth : List K → K} {round : List K → K[X]} (tr : RoundTruth d n truth round)
    (recover : ∀ i, (msg i).message (truth ((List.ofFn r).take i.val)) =
      round ((List.ofFn r).take i.val)) :
    replay d (List.ofFn msg) (truth []) (truth (List.ofFn r)) := by
  obtain ⟨_, h⟩ := make_rounds r (fun i (_ : Unit) => msg i) (fun i _ => valid i)
    (fun i _ => pt i) tr (fun i => ⟨(), recover i⟩)
  exact h

theorem main_replay (p : Inputs K) (W : ℕ → K) :
    replay 2 (List.ofFn fun i => main (p.rho i) (mainMessages p W i))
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
  apply replay_of_messages p.rho _ (fun _ => main_valid _ _) (fun _ => rfl) tr
  intro i
  let pt := (List.ofFn p.rho).take i.val
  have small : pt.length < 22 := (List.length_take_le _ _).trans_lt i.isLt
  change mainPoly (combTruth 22 T productComb pt) (mainPair (combRound 22 T productComb pt)) = _
  rw [← tr.halves _ small]
  obtain ⟨t, ht⟩ := main_recover _ (tr.degree _ small)
  have eq := congrArg mainPair ht
  rw [mainPair_main] at eq
  rw [← eq]
  exact ht

theorem fresh_replay {n : ℕ} (b : DirectBatch K 3 5) (T : Fin b.members × Option (Fin 5) → ℕ → K)
    (degree : b.Degree) (hd : b.d = 8) (d : Draw K n) (o : BatchedFreshOut K b.n)
    (size : n = b.n) (shape : OpenDraw d o) (zero : ∀ j, (∀ i < 2 ^ b.n, b.residual (b.lane j) T i = 0) ∧
      ∀ i < 2 ^ b.n, b.residual (b.ccs j) T i = 0) :
    replay 8 (d.rounds (freshMessages b T size d)) 0
      (b.truth T o.1 o.2.1 o.2.2.1 o.2.2.2.1) := by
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
  apply replay_of_messages d.point (fun i => fresh (d.alpha i) (d.point i)
    (freshMessages b T rfl d i)) (fun _ => fresh_valid _ _ _) (fun _ => rfl) rt
  intro i
  have len : i.val < (List.ofFn d.alpha).length := by simp
  let pt := (List.ofFn d.point).take i.val
  obtain ⟨t, ht⟩ := batch_recover b T degree hd d.alpha d.gamma d.beta pt
    ((List.ofFn d.alpha).take i.val) ((List.ofFn d.alpha).drop (i.val+1)) (d.alpha i)
    (by
      have h := List.take_append_drop i.val (List.ofFn d.alpha)
      rw [List.drop_eq_getElem_cons len, List.getElem_ofFn] at h
      exact h.symm) (by simp [pt])
  have eq := congrArg (quotientTail (d.alpha i)) ht
  rw [quotientTail_fresh] at eq
  change freshPoly (d.alpha i) _ (quotientTail (d.alpha i)
    (b.rounds T d.alpha d.gamma d.beta pt)) = _
  rw [← eq]
  exact ht
structure Shape (B : Fin 2 → DirectBatch K 3 5) : Prop where
  wasm : 21 = (B 0).n
  interleaving : 20 = (B 1).n

variable {B : Fin 2 → DirectBatch K 3 5} {owner : Fin 3 → Fin 2} {A : Matrices K}
    {o : BatchResults B} {p : Inputs K}

theorem shape_of_layout (h : Layout p B owner A o) : Shape B := by
  obtain ⟨wasm, _⟩ := h.first
  obtain ⟨interleaving, _⟩ := h.second
  exact ⟨wasm, interleaving⟩

def prover (shape : Shape B) (matrices : Matrices K) (W : ℕ → K) (inputs : Inputs K) :
    Values K where
  wasm := freshMessages (B 0) ((B 0).columns 22 W matrices) shape.wasm inputs.wasm
  interleaving := freshMessages (B 1) ((B 1).columns 22 W matrices) shape.interleaving
    inputs.interleaving
  named := valuesAt inputs W
  quadratic := mainMessages inputs W
  evaluation := mle (List.ofFn inputs.rho) W

theorem source (shape : Shape B) (W : ℕ → K) (deg : ∀ g, (B g).Degree)
    (eight : ∀ g, (B g).d = 8) (routing : ∀ g j, owner ((B g).run j) = g)
    (layout : Layout p B owner A o) (ok : Cleared B A W 22) :
    Source p W (prover shape A W p) := by
  have hl := fresh_replay (B 0) _ (deg 0) (eight 0) p.wasm (o 0) shape.wasm layout.first (ok 0)
  have hr := fresh_replay (B 1) _ (deg 1) (eight 1) p.interleaving (o 1)
    shape.interleaving layout.second (ok 1)
  rw [terminal_truth W routing layout.weights 0 layout.first.length] at hl
  rw [terminal_truth W routing layout.weights 1 layout.second.length] at hr
  refine ⟨?_, ?_, main_replay p W, rfl⟩
  · rw [← layout.firstForm]
    exact hl
  · rw [← layout.secondForm]
    exact hr

omit [Field K] in
private theorem same_prior {n : ℕ} (x y : Fin n → K) (i : Fin n)
    (agree : ∀ j, j < i → x j = y j) :
    (List.ofFn x).take i.val = (List.ofFn y).take i.val := by
  apply List.ext_getElem
  · simp
  intro j hj _
  rw [List.getElem_take, List.getElem_take, List.getElem_ofFn, List.getElem_ofFn]
  apply agree
  change j < i.val
  exact lt_of_lt_of_le hj (List.length_take_le _ _)

theorem fresh_online {n : ℕ} (b : DirectBatch K 3 5)
    (T : Fin b.members × Option (Fin 5) → ℕ → K) (size : n = b.n)
    (x y : Draw K n) (i : Fin n) (a : x.alpha = y.alpha) (g : x.gamma = y.gamma)
    (β : x.beta = y.beta) (prior : ∀ j, j < i → x.point j = y.point j) :
    freshMessages b T size x i = freshMessages b T size y i := by
  rw [freshMessages, freshMessages, a, g, β, same_prior _ _ i prior]

theorem named_online (W : ℕ → K) {q : Inputs K} (weights : p.weights = q.weights) :
    valuesAt p W = valuesAt q W := by
  funext i j
  rw [valuesAt, valuesAt, weights]

theorem main_online (W : ℕ → K) (i : Fin 22) {q : Inputs K}
    (weights : p.weights = q.weights) (ω : p.omega = q.omega) (μ : p.mu = q.mu)
    (prior : ∀ j, j < i → p.rho j = q.rho j) :
    mainMessages p W i = mainMessages q W i := by
  rw [mainMessages, mainMessages, weights, ω, μ, same_prior _ _ i prior]

end
end Whiteout.Canonical
