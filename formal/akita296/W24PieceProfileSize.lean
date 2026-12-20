import W24PieceProfileBase

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium
open ProtogaLattice.Exec
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate (linked512)
open ProtogaLattice.Exec.IVC.HeterogeneousCreate
open ProtogaLattice.Exec.Memory
attribute [local instance] Circuit.fact_nonSquare_v1
open Fin.CommRing

variable (C : Create)

noncomputable section

def chunks : Fin 5 → ℕ := ![113, 113, 113, 113, 53]

def chunkCount (c : Fin 5) :=
  (columns C c + 2 ^ (direct C).chunkVars - 1) / 2 ^ (direct C).chunkVars

def usedRows (c : Fin 5) :=
  Circuit.CompactLane.firstRow + (C.runFor c).block.rows.length

def rounds (c : Fin 5) := linked512.n (linked512.group c)

structure Size : Prop where
  uncovered : ∀ c, ∃ col, Uncovered C c col
  placement : ∀ c, chunkCount C c = chunks c
  rowBound : ∀ c, usedRows C c ≤ 2 ^ rounds c

theorem columnBound (c : Fin 5) : columns C c ≤ 2 ^ rounds c := by
  exact (compact_fits C c).2.1.trans
    (Nat.pow_le_pow_right (by decide) (show Create.columns c ≤ rounds c by fin_cases c <;> decide))

theorem packed (s : Size C) (c : Fin 5) :
    (direct C).chunkOffset c * 2 ^ (direct C).chunkVars + (direct C).directCols c ≤
      2 ^ (direct C).wVars := by
  have h := s.placement c
  change (columns C c + 2 ^ 15 - 1) / 2 ^ 15 = chunks c at h
  change ![0, 113, 226, 339, 452] c * 2 ^ 15 + columns C c ≤ 2 ^ 24
  fin_cases c <;> norm_num [chunks] at h ⊢ <;> omega

theorem contiguous (s : Size C) :
    (direct C).chunkOffset 0 = 0 ∧
    (∀ i : Fin 4, (direct C).chunkOffset i.succ =
      (direct C).chunkOffset i.castSucc + chunkCount C i.castSucc) ∧
    (direct C).chunkOffset 4 + chunkCount C 4 = 505 := by
  refine ⟨rfl, fun i => ?_, ?_⟩
  · rw [s.placement]
    fin_cases i <;> rfl
  · rw [s.placement]
    rfl

theorem witness_cube (s : Size C) :
    let used := ((direct C).chunkOffset 4 + chunkCount C 4) * 2 ^ (direct C).chunkVars
    used = 16547840 ∧ 2 ^ ((direct C).wVars - 1) < used ∧ used ≤ 2 ^ (direct C).wVars := by
  dsimp only
  rw [(contiguous C s).2.2]
  change 505 * 2 ^ 15 = 16547840 ∧ 2 ^ (24 - 1) < 505 * 2 ^ 15 ∧ 505 * 2 ^ 15 ≤ 2 ^ 24
  decide

theorem disjoint (s : Size C) (i j : Fin 5) (h : i < j) :
    (direct C).chunkOffset i * 2 ^ (direct C).chunkVars + (direct C).directCols i ≤
      (direct C).chunkOffset j * 2 ^ (direct C).chunkVars := by
  have aligned : (direct C).chunkOffset i + chunks i ≤ (direct C).chunkOffset j := by
    change ![0, 113, 226, 339, 452] i + chunks i ≤ ![0, 113, 226, 339, 452] j
    fin_cases i <;> fin_cases j <;> first | decide | contradiction
  have place := s.placement i
  change (columns C i + 2 ^ 15 - 1) / 2 ^ 15 = chunks i at place
  change (direct C).chunkOffset i * 2 ^ 15 + columns C i ≤ (direct C).chunkOffset j * 2 ^ 15
  omega

theorem hasUncovered (s : Size C) (c : Fin 5) : ∃ col, (direct C).isLane c col = true := by
  obtain ⟨col, h⟩ := s.uncovered c
  exact ⟨_, (keep_iff C c col).mpr h⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.columnBound
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.packed
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.contiguous
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.witness_cube
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.disjoint
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.hasUncovered

end
end ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium
