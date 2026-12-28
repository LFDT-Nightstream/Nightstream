import tests.Whiteout.Transfer

/-! # Public columns and terminal sums for the three runs -/

namespace Whiteout
open ProtogaLattice.Compression.Lib ProtogaLattice.Exec.IVC.DirectFresh
noncomputable section

abbrev Matrices (K : Type) := Fin 3 → Fin 5 → ℕ → ℕ → K

variable {K : Type} [Field K]

structure Columns (b : DirectBatch K 3 5) (o : BatchedFreshOut K b.n) (p : Inputs K) : Prop where
  selector : ∀ j, mle o.2.2.2.1 (b.known (j, none)) = p.lane (b.run j)
  noShift : ∀ j, mle o.2.2.2.1 (b.known (j, some 0)) = 0
  shifts : ∀ j (l : Fin 4), mle o.2.2.2.1 (b.known (j, some l.succ)) = p.offsets (b.run j) l
  lane : ∀ j, b.lane j = MvPolynomial.X (j, none) *
    (MvPolynomial.X (j, some 0) * (MvPolynomial.X (j, some 0) ^ 2 - 1))
  ccs : ∀ j, b.ccs j = MvPolynomial.X (j, some 1) * MvPolynomial.X (j, some 2) -
    MvPolynomial.X (j, some 3) + MvPolynomial.X (j, some 4) ^ 7

def OpenDraw {n m : ℕ} (d : Draw K n) (o : BatchedFreshOut K m) : Prop :=
  ∃ hn : n = m, ∃ y, o = (hn ▸ d : Draw K m).output y

structure Layout (p : Inputs K) (B : Fin 2 → DirectBatch K 3 5)
    (owner : Fin 3 → Fin 2) (A : Matrices K) (o : BatchResults B) : Prop where
  weights : p.weights = scalarWeights B owner A o
  first : OpenDraw p.wasm (o 0)
  second : OpenDraw p.interleaving (o 1)
  columns : ∀ g, Columns (B g) (o g) p
  wasm : List.ofFn (B 0).run = [0, 1]
  interleaving : List.ofFn (B 1).run = [2]

theorem terminal_columns {b : DirectBatch K 3 5} {o : BatchedFreshOut K b.n} {p : Inputs K}
    {n : ℕ} {d : Draw K n} (shape : OpenDraw d o) (h : Columns b o p) (v : Fin 3 → Named K) :
    terminal b o v = ∑ j, clear (v (b.run j)) (p.offsets (b.run j)) (p.lane (b.run j))
      (d.scale * d.beta ^ j.val) d.gamma := by
  obtain ⟨hn, y, ho⟩ := shape
  subst n
  subst o
  unfold terminal DirectBatch.combination
  simp only [map_mul, map_sum, map_add, MvPolynomial.eval_X, MvPolynomial.eval_C,
    MvPolynomial.eval_rename, Option.elim_none]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  have col (l : Fin 4) := h.shifts j l
  have h1 := col 0
  have h2 := col 1
  have h3 := col 2
  have h4 := col 3
  change mle _ (b.known (j, some 1)) = _ at h1
  change mle _ (b.known (j, some 2)) = _ at h2
  change mle _ (b.known (j, some 3)) = _ at h3
  change mle _ (b.known (j, some 4)) = _ at h4
  simp only [h.lane, h.ccs, map_mul, map_pow, map_sub, map_add, map_one,
    MvPolynomial.eval_X, Function.comp_apply, Option.elim_some, Option.elim_none, h.selector,
    h.noShift, h1, h2, h3, h4, clear]
  simp only [Draw.scale, Draw.output]
  ring

theorem wasm_sum {m : ℕ} (r : Fin m → Fin 3) (order : List.ofFn r = [0, 1]) (f : Fin 3 → ℕ → K) :
    (∑ j, f (r j) j.val) = f 0 0 + f 1 1 := by
  have len := congrArg List.length order
  simp only [List.length_ofFn, List.length_cons, List.length_nil] at len
  subst m
  simp [List.ofFn_succ] at order
  simp [Fin.sum_univ_succ, order.1, order.2]

theorem interleaving_sum {m : ℕ} (r : Fin m → Fin 3) (order : List.ofFn r = [2]) (f : Fin 3 → ℕ → K) :
    (∑ j, f (r j) j.val) = f 2 0 := by
  have len := congrArg List.length order
  simp only [List.length_ofFn, List.length_cons, List.length_nil] at len
  subst m
  simp [List.ofFn_succ] at order
  simp [order]

variable {B : Fin 2 → DirectBatch K 3 5} {owner : Fin 3 → Fin 2} {A : Matrices K}
    {o : BatchResults B} {p : Inputs K}

theorem Layout.firstForm (h : Layout p B owner A o) (v : Values K) :
    terminal (B 0) (o 0) v.named = p.first v := by
  rw [terminal_columns h.first (h.columns 0), wasm_sum _ h.wasm
    (fun i j => clear (v.named i) (p.offsets i) (p.lane i)
      (p.wasm.scale * p.wasm.beta ^ j) p.wasm.gamma)]
  simp [Inputs.first]

theorem Layout.secondForm (h : Layout p B owner A o) (v : Values K) :
    terminal (B 1) (o 1) v.named = p.second v := by
  rw [terminal_columns h.second (h.columns 1), interleaving_sum _ h.interleaving
    (fun i j => clear (v.named i) (p.offsets i) (p.lane i)
      (p.interleaving.scale * p.interleaving.beta ^ j) p.interleaving.gamma)]
  simp [Inputs.second]

end
end Whiteout
