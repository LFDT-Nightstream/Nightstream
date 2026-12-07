import ProtogaLattice.Implementation.Folding.Merged.Computation.Columns

/-!
# Column weights from the populated row prefix
-/

namespace ProtogaLattice.Exec

open ProtogaLattice.Math ProtogaLattice.RoK ProtogaLattice.Protocols

variable {q r ℓn ℓz s : ℕ} [Fact q.Prime] [Fact (NonSquare q r)]

/-- Materializing equality weights through the last private row preserves each column weight. -/
theorem colWeightC_prefix (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (rc : Fin ℓn → Fq2 q r)
    (l : Fin s) (a : Fin 2) (b : Fin (2 ^ ℓz)) (used : ℕ)
    (bound : ∀ c ∈ (privCCS cs).mats l, c.row.val < used) :
    let eq := fun i : Fin (2 ^ ℓn) => eqVal (cube ((binEquiv ℓn).symm i)) rc
    let table := (List.ofFn eq).take used
    ((((privCCS cs).mats l).filter fun c => c.col = b).foldr
      (fun c acc => (table.getD c.row.val 0).coord a * c.val + acc) 0) = colWeightC cs rc l a b := by
  dsimp only
  unfold colWeightC
  generalize h : ((privCCS cs).mats l).filter (fun c => decide (c.col = b)) = cells
  have live : ∀ c ∈ cells, c.row.val < used := by
    intro c hc
    exact bound c (List.mem_filter.mp (h.symm ▸ hc)).1
  clear h bound
  induction cells with
  | nil => rfl
  | cons c rest ih =>
    have below := live c (List.mem_cons_self ..)
    simp only [List.foldr_cons]
    rw [ih (fun x hx => live x (List.mem_cons_of_mem _ hx))]
    simp [List.getD_eq_getElem?_getD, below]

end ProtogaLattice.Exec
