import W24HistoryProfile

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 420000

namespace ProtogaLattice.Akita.Fresh24.History

open ProtogaLattice.Exec ProtogaLattice.Exec.Memory
open ProtogaLattice.Exec.IVC.HeterogeneousCreate
open Fin.CommRing
open scoped Matrix

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn Circuit.CompactLane.slotFC

noncomputable section
namespace Template

variable (t : Template) (caps : t.Caps)

private theorem step_size (c : Fin 3) : (t.run c).n ≤ 8 := by
  rw [t.blockSteps c]
  fin_cases c <;> decide

private def counter (n : ℕ) (le : n ≤ 8) : F :=
  ⟨n, le.trans_lt (by decide : 8 < fieldModulus)⟩

private def words (n : ℕ) (le : n ≤ 8) (c : Fin 3) : Fin 42 → F :=
  fun i => if i = 0 then counter n le else if i = 1 then counter (t.run c).n (step_size t c) else 0

private def state (c : Fin 3) : List F := List.replicate (t.run c).app.width 0

private def claim (n : ℕ) (le : n ≤ 8) (c : Fin 3) : IVC.PieceWire.Claim fieldModulus where
  steps := UInt32.ofNat n
  segments := UInt64.ofNat n
  z0 := Run.wireDigest (state t c) (t.run c).startWords
  zn := Run.wireDigest (state t c) (words t n le c)
  finalState := state t c
  finalWords := words t n le c

private theorem step_count (n : ℕ) (le : n ≤ 8) (c : Fin 3) : (claim t n le c).steps.toNat = n := by
  change (UInt32.ofNat n).toNat = n
  rw [UInt32.toNat_ofNat', Nat.mod_eq_of_lt (by omega)]

include caps in
private theorem header_checks (n : ℕ) (pos : 1 ≤ n) (le : n ≤ 8) (c : Fin 3) :
    IVC.PieceWire.ClaimChecks Run.wireDigest ((t.run c).wireStart t.seed (state t c)) (claim t n le c) := by
  have count : (claim t n le c).segments.toNat = n := by
    change (UInt64.ofNat n).toNat = n
    rw [UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by omega)]
  have size : (state t c).length = (t.run c).app.width := List.length_replicate
  refine ⟨size, size, rfl, rfl, ?_, ?_, ?_, ?_, ?_⟩
  · exact (caps c).1.symm
  · exact count.symm ▸ pos
  · change _ ≤ (t.run c).plan.sMax
    rw [count, (caps c).2]
    fin_cases c <;> simp <;> omega
  · change (claim t n le c).steps.toNat * (t.run c).n =
      (claim t n le c).segments.toNat * (t.run c).plan.n
    rw [step_count, count, (caps c).1]
  · exact count.symm

include caps in
theorem wire_iff (n : ℕ) : Nonempty (Wire t n) ↔ 1 ≤ n ∧ n ≤ 8 := by
  constructor
  · rintro ⟨x⟩
    exact x.admissible caps
  · rintro ⟨pos, le⟩
    cases n with
    | zero => omega
    | succ m =>
      exact ⟨Wire.ofMiddle (state t) (claim t _ le) (step_count t _ le)
        (header_checks t caps _ pos le) (fun _ _ => fun _ => 0)⟩

include caps in
theorem boundaries : Nonempty (Wire t 8) ∧ IsEmpty (Wire t 9) ∧ IsEmpty (Wire t 64) := by
  refine ⟨(t.wire_iff caps _).mpr (by decide), ⟨fun x => ?_⟩, ⟨fun x => ?_⟩⟩
  · exact (by decide : ¬9 ≤ 8) (x.admissible caps).2
  · exact (by decide : ¬64 ≤ 8) (x.admissible caps).2

end Template
end
end ProtogaLattice.Akita.Fresh24.History

#audit_axioms ProtogaLattice.Akita.Fresh24.History.Template.wire_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Template.boundaries
