import ProtogaLattice.Proofs.History.Extraction.Adaptive.OutputSupport
import ProtogaLattice.Proofs.Security.StateHash.Profile

/-!
# Exact zero advantage below the minimum lengths of framed primitive evidence
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open Protocols.IVC OutputSupport

theorem zero_of_short_output (wins : List UInt8 → List Bool → Prop) (p : MachineProfile) (width : ℕ)
    (short : cap p < width) (required : ∀ seed out, wins seed out → width ≤ out.length) :
    BoundedSuccess wins p 0 := by
  classical
  intro bits A adm
  have empty (z : Seed) :
      (Finset.univ.filter fun r => wins (List.ofFn z) (A (seedBits (List.ofFn z)) r)) = ∅ := by
    apply Finset.filter_false_of_mem
    intro r _ h
    exact (Nat.not_lt_of_ge ((required _ _ h).trans (output_le adm _ List.length_ofFn r))) short
  simp only [evidenceChance,empty,Finset.card_empty,Nat.cast_zero,zero_div,Finset.sum_const_zero,le_refl]

theorem state_hash_cutoff (base : Wire) (header : Encoding FramedStateHash.Header) (p : MachineProfile)
    (short : cap p < 254849) : BoundedSuccess (collisionWins (FramedStateHash.wire base header)) p 0 :=
  zero_of_short_output _ p _ short (FramedStateHash.evidence_length base header)

theorem msis_cutoff (base : Wire) (app : Encoding Application) (p : MachineProfile)
    (short : cap p < 2147483649) : BoundedSuccess (solutionWins (FramedMSIS.wire base app)) p 0 :=
  zero_of_short_output _ p _ short (FramedMSIS.solution_length base app)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame
