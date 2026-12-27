import scripts.Create.Joint
import tests.Meta.AxiomAudit
import Batteries.Tactic.OpenPrivate

namespace CreateHistory.JointCircuit

open ProtogaLattice.Exec Circuit Memory
open private appendCells from scripts.Create.Joint

private def orderedCells (row first : ℕ) (cells : List Cell) : Prop :=
  (∀ c ∈ cells, c.row = row ∧ first ≤ c.col ∧ 0 < c.value ∧ c.value < fieldModulus) ∧
    cells.Pairwise (fun a b => a.col < b.col)

theorem appendCells_correct (out : Array Cell) (i : ℕ) (f : Linear) :
    ∃ cells : List Cell, (appendCells out i f).toList = out.toList ++ cells ∧
      (∀ c ∈ cells, c.row = i ∧ 0 < c.value ∧ c.value < fieldModulus) ∧
      cells.Pairwise (fun a b => a.col < b.col) ∧
      ∀ z : Memory.Env, z 0 = 1 →
        (cells.map fun c => natWord c.value * z c.col).sum = f.eval z := by
  let cmp (a b : ℕ × F) := decide (a.1 ≤ b.1)
  have sorted : (f.terms.mergeSort cmp).Pairwise (fun a b => a.1 ≤ b.1) := by
    simpa [cmp] using List.pairwise_mergeSort (le := cmp)
      (by simp [cmp]; omega) (by simp [cmp]; omega) f.terms
  suffices ∃ cells : List Cell, (appendCells out i f).toList = out.toList ++ cells ∧
      orderedCells i 0 cells ∧ ∀ z : Memory.Env,
        (cells.map fun c => natWord c.value * z c.col).sum =
          f.const * z 0 + ((f.terms.mergeSort cmp).map fun t => t.2 * z t.1).sum by
    obtain ⟨cells, eq, ⟨valid, asc⟩, eval⟩ := this
    refine ⟨cells, eq, ?_, asc, fun z one => ?_⟩
    · simpa using valid
    rw [eval, one, mul_one, Lin.eval, ((List.mergeSort_perm f.terms cmp).map
      (fun t => t.2 * z t.1)).sum_eq]
  unfold appendCells
  dsimp only [cmp] at sorted ⊢
  generalize f.terms.mergeSort (fun a b => decide (a.1 ≤ b.1)) = terms at sorted ⊢
  generalize f.const = sum
  have lower : ∀ t ∈ terms, 0 ≤ t.1 := fun _ _ => Nat.zero_le _
  generalize (0 : ℕ) = last at lower ⊢
  induction terms generalizing out last sum with
  | nil =>
    simp only [List.forIn_nil, pure_bind]
    by_cases zero : sum = 0
    · refine ⟨[], ?_, ?_, ?_⟩ <;> simp [orderedCells, zero, Id.run, pure]
    · refine ⟨[⟨i, last, sum.val⟩], ?_, ?_, ?_⟩ <;>
        simp [orderedCells, zero, natWord_of_val, sum.isLt, Id.run, pure]
      exact Fin.pos_of_ne_zero zero
  | cons t ts ih =>
    obtain ⟨j, v⟩ := t
    obtain ⟨rest, tailSorted⟩ := List.pairwise_cons.mp sorted
    have le : last ≤ j := lower _ List.mem_cons_self
    simp only [List.forIn_cons, List.map_cons, List.sum_cons]
    by_cases same : j = last
    · subst j
      simp only [bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, pure_bind]
      obtain ⟨cs, eq, good, eval⟩ := ih out tailSorted (sum + v) last rest
      refine ⟨cs, eq, good, fun z => ?_⟩
      rw [eval, add_mul, add_assoc]
    by_cases zero : sum = 0
    · simp only [ite_eq_left (bne_iff_ne.mpr same), zero, zero_mul, zero_add]
      obtain ⟨cs, eq, ⟨valid, asc⟩, eval⟩ := ih out tailSorted v j rest
      refine ⟨cs, eq, ⟨?_, asc⟩, eval⟩
      intro c mem
      obtain ⟨row, col, small⟩ := valid c mem
      exact ⟨row, le.trans col, small⟩
    · simp only [ite_eq_left (bne_iff_ne.mpr same), ite_eq_left (bne_iff_ne.mpr zero), pure_bind]
      let c : Cell := ⟨i, last, sum.val⟩
      obtain ⟨cs, eq, ⟨valid, asc⟩, eval⟩ := ih (out.push c) tailSorted v j rest
      refine ⟨c :: cs, ?_, ⟨?_, ?_⟩, fun z => ?_⟩
      · simpa using eq
      · refine List.forall_mem_cons.mpr ⟨⟨rfl, le_rfl, Fin.pos_of_ne_zero zero, sum.isLt⟩, ?_⟩
        intro d mem
        obtain ⟨row, col, small⟩ := valid d mem
        exact ⟨row, le.trans col, small⟩
      · exact List.pairwise_cons.mpr ⟨fun d mem =>
          lt_of_lt_of_le (lt_of_le_of_ne le (Ne.symm same)) (valid d mem).2.1, asc⟩
      · simp [c, natWord_of_val, eval]

end CreateHistory.JointCircuit

#audit_axioms CreateHistory.JointCircuit.appendCells_correct
