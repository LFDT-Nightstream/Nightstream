import W24MediumPrivateCells
import W24PieceProfile

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.PrivateCells

open Exec Math
open Exec.Memory (fieldModulus)
open Exec.IVC.HeterogeneousCreate (Create)
open Pieces.V2.Medium (register Size Input mapped compact_rows cell_lt)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC
local notation "E" => Fq2 fieldModulus 2

variable (C : Create) (claims : C.Checked) (s : Size C) (input : Input C)
variable (c : Fin 5) (m : Fin 4)

local notation "reg" => register C claims s input

theorem matrix_live_iff (a : Cell reg c)
    (ha : a ∈ ((reg).lane c).dk.cs.mats m) :
    a.row.val < 2 ^ rounds c ∧ live reg c ((binEquiv _).symm a.col) ↔ 9 ≤ a.col.val := by
  constructor
  · rintro ⟨_, ne, np, _⟩
    rw [Ne, ← binEquiv_eq_zero_iff, Equiv.apply_symm_apply] at ne
    simp only [FqCCS.pubSet, Finset.mem_filter, FqCCS.isPub, decide_eq_true_eq,
      Equiv.apply_symm_apply] at np
    exact Nat.lt_of_not_ge fun h => np ⟨Finset.mem_univ _, Nat.pos_of_ne_zero ne, h⟩
  · intro h
    have pos := mapped C c m a ha (by omega)
    have row := (compact_rows C c m a ha).trans_le (s.rowBound c)
    refine ⟨?_, ?_, ?_, Nat.ne_of_gt pos, ?_⟩
    · exact row
    · rw [Ne, ← binEquiv_eq_zero_iff, Equiv.apply_symm_apply]
      omega
    · simp only [FqCCS.pubSet, Finset.mem_filter, FqCCS.isPub, decide_eq_true_eq,
        Equiv.apply_symm_apply]
      exact fun p => (Nat.not_le_of_lt h) p.2.2
    · rw [Equiv.apply_symm_apply]
      exact cell_lt C c m a ha

theorem matrixCells_eq :
    matrixCells reg c m =
      ((((reg).lane c).dk.cs.mats m).filter fun a => 9 ≤ a.col.val).map fun a =>
        ⟨a.row.val, ![0, 113, 226, 339, 452] c * 32768 + a.col.val,
          algebraMap (ZMod fieldModulus) E (Exec.toZ a.val)⟩ := by
  rw [matrixCells, pack, List.filter_map, List.map_map]
  apply congrArg₂ List.map
  · funext a
    simp only [Function.comp_def, address, Equiv.apply_symm_apply]
    rfl
  · apply List.filter_congr
    intro a ha
    simp only [Function.comp_def, matrix_live_iff C claims s input c m a ha]

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.PrivateCells

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.PrivateCells.matrix_live_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.PrivateCells.matrixCells_eq
