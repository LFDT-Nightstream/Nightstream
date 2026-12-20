import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ObservedMachine

/-! # Composing the two report projections with a machine producing framed reports -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open PhysicalBitProgram AdaptiveChildStage PhysicalRecursiveStage

abbrev Entry := Σ a : Application, Σ seed : List UInt8, Option (ReturnProof a seed)

noncomputable def packed (r : Entry) := packedReport r.1 r.2.1 (reportBytes r.2.2)
def vector (r : Entry) := msisVectorOutput (reportBytes r.2.2)
noncomputable def digest (r : Entry) := digestBits r.1 r.2.1 (reportBytes r.2.2)

def packedWidth := 2 * 256 + 1 + (2^31 + 8)

theorem packed_bound (r : Entry) : (packed r).length ≤ packedWidth := by
  rw [packed,packedReport,FramedMSIS.frame_length,ComputedRecursiveUpdate.key_width]
  exact Nat.add_le_add_left (report_bound r.2.2) _

noncomputable def readerProfile (p : Charge) (reader : Expr) :=
  follow p reader.cost.control reader.cost.slope reader.cost.fixed packedWidth

variable {τ : Type} [Fintype τ] {input : τ → List Bool} {p : Charge} {r : τ → Entry}

theorem kernel_machine (records : ObservedMachine p input (packed ∘ r)) :
    Nonempty (ObservedMachine (readerProfile p kernelReader) input (vector ∘ r)) := by
  have eq : vector ∘ r = kernelReader.eval ∘ (packed ∘ r) := by
    funext x
    simp only [Function.comp_apply,packed,vector,kernel_read]
  rw [eq]
  obtain ⟨reader⟩ := kernelReader.compileAtCost
  exact observe_then records reader (fun t => packed_bound (r t))

theorem digest_machine (records : ObservedMachine p input (packed ∘ r)) :
    Nonempty (ObservedMachine (readerProfile p digestReader) input (digest ∘ r)) := by
  have eq : digest ∘ r = digestReader.eval ∘ (packed ∘ r) := by
    funext x
    simp only [Function.comp_apply,packed,digest,digest_read]
  rw [eq]
  obtain ⟨reader⟩ := digestReader.compileAtCost
  exact observe_then records reader (fun t => packed_bound (r t))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
