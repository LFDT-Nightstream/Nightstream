import ProtogaLattice.Proofs.Compression.Fresh.Direct.CompactRegistered
import tests.Meta.AxiomAudit

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Profile
open ProtogaLattice.Exec ProtogaLattice.Exec.Memory
open ProtogaLattice.Math
open Fin.CommRing

variable {n k : ℕ}

def gateTerms : List (F × List (Fin 4)) :=
  [(1, [0, 1]), (-1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])]

def cells (cs : FqCCS fieldModulus n (2 ^ k) 4) (r : Fin n) (l : Fin 4) :=
  (cs.mats l).filter fun cell => cell.row = r

/-- DR-034, the per-row test in LaneSetup::build (folding/setup.rs,
`bool_covered`), with the constant column first in sparse order. -/
def BooleanRowPattern (cs : FqCCS fieldModulus n (2 ^ k) 4) (i : Fin (2 ^ k)) : Prop :=
  ∃ r, cells cs r 0 = [⟨r, i, 1⟩] ∧
    cells cs r 1 = [⟨r, 0, -1⟩, ⟨r, i, 1⟩] ∧
    cells cs r 2 = [] ∧ cells cs r 3 = []

theorem boolean_row {cs : FqCCS fieldModulus n (2 ^ k) 4} {i : Fin (2 ^ k)}
    (terms : cs.terms = gateTerms) (row : BooleanRowPattern cs i) (z : Fin (2 ^ k) → F)
    (sat : cs.satC z = true) (normalized : z (binEquiv k (fun _ => false)) = 1) :
    toZ (z i) * (toZ (z i) - 1) = 0 := by
  obtain ⟨r, a, b, c, d⟩ := row
  have zero : binEquiv k (fun _ => false) = 0 :=
    Fin.ext ((binEquiv_eq_zero_iff _ _).mpr rfl)
  rw [zero] at normalized
  simp only [FqCCS.satC, List.all_eq_true, List.mem_finRange, true_implies,
    decide_eq_true_eq] at sat
  have h := sat r
  unfold cells at a b c d
  simp only [FqCCS.rowValC, terms, gateTerms, List.map_cons, List.map_nil, List.sum_cons,
    List.sum_nil, List.prod_cons, List.prod_nil, FqCCS.mulVecC, a, b, c, d,
    List.foldr_cons, List.foldr_nil, normalized] at h
  have p : z i * (z i - 1) = 0 := by
    simpa [sub_eq_neg_add] using h
  rw [← toZ_one, ← toZ_sub, ← toZ_mul, p, toZ_zero]

private def tiny : FqCCS fieldModulus 1 (2 ^ 1) 4 where
  mats := ![[⟨0, 1, 1⟩], [⟨0, 0, -1⟩, ⟨0, 1, 1⟩], [], []]
  terms := gateTerms

theorem constant_column_required :
    ∃ (cs : FqCCS fieldModulus 1 (2 ^ 1) 4) (z : Fin (2 ^ 1) → F),
      cs.terms = gateTerms ∧ BooleanRowPattern cs 1 ∧ cs.satC z = true ∧ z 0 ≠ 1 ∧
      toZ (z 1) * (toZ (z 1) - 1) ≠ 0 := by
  refine ⟨tiny, fun _ => 2, rfl, ⟨0, rfl, rfl, rfl, rfl⟩, ?_, by decide +kernel, ?_⟩
  · simp [tiny, FqCCS.satC, FqCCS.rowValC, gateTerms, FqCCS.mulVecC]
  · rw [← toZ_one, ← toZ_sub, ← toZ_mul]
    intro h
    have v := congrArg ZMod.val h
    unfold Exec.toZ at v
    rw [ZMod.val_natCast_of_lt (Fin.isLt _), ZMod.val_zero] at v
    exact absurd v (by decide +kernel)

#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.boolean_row
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.constant_column_required
end ProtogaLattice.Akita.Fresh24.Profile
