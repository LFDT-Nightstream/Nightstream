import K30Format

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Format

open Exec Exec.IVC.Lane
open Exec.IVC.AdaptiveFoldGame (V1Lane)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open K30Schedule (Registered)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
local notation "E" => Fq2 Memory.fieldModulus 2

variable {e k : ℕ} {X : Fin k → V1Lane e} {r : Registered}
  {Wire : Type} (f : Format X r Wire) (m : Manifest X r)
  (s : Supply) (p : Packet.Prover Wire E maxStages)
  (coin : Packet.Coins Wire E maxStages retries)

noncomputable def Issued (first : Wire) : Prop :=
  let opened := (f.packet m).openingOf s p coin
  Decommits ((view r).keys (supply r s)) (fun _ => 31) (· ≠ 2)
    (fun g => f.payload g first) opened ∧
    Batch.tablesOf opened 0 = (f.track m).layer.key ∧
    Batch.tablesOf opened 1 = (f.packet m).recover s p coin

theorem issued (accepted : (f.packet m).Accepted s (p.run coin.1) coin.1)
    (complete : ¬ (f.packet m).Skipped s p coin) (safe : ¬ (f.packet m).Hit s p coin) :
    f.Issued m s p coin (p.run coin.1 0) := by
  cases got : (f.packet m).output s p coin with
  | none => exact (complete ⟨accepted, got⟩).elim
  | some result =>
    have proof := (((f.packet m).certified s p coin result got).2.resolve_right safe).2
    obtain ⟨⟨w, found, valid⟩, key⟩ := proof
    refine ⟨⟨w, found, fun g ne => ?_⟩, key, rfl⟩
    have hit := valid g ne
    have first := Fresh24.Starstream.finalWire ((f.packet m).Accept s)
      (p.run coin.1) coin.1 0 (Nat.zero_le _)
    simp only [packet, track, ne, ite_false, Prefix.wire_take le_rfl] at hit
    rw [← first]
    exact hit

end ProtogaLattice.Akita.K30.Format

#audit_axioms ProtogaLattice.Akita.K30.Format.issued
