import ProtogaLattice.Proofs.History.Recovery.Terminal.Table.Support
import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Game

/-!
# Charging private extractor coins on a bounded recursive stage

HyperNova Lemma 18 and DR-018 A4. The lookup machine reads the encoded stage
tape and the extractor's separate random tape with their machine separator.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageExtractorTable

open Protocols.IVC

noncomputable def profile (input output coins : ℕ) : MachineProfile :=
  TerminalTable.profile (input + 1 + coins) output (Polynomial.C coins)

theorem efficient {T : Types} (wire : StageWire T) (A : NifsAdversary T) (E : NifsExtractor A)
    (input output coins k : ℕ) (within : k ≤ coins) (repr : (Fin k → Bool) ≃ E.Coins)
    (xBound : ∀ t, ((wire.tape A.Tape).encode t).length ≤ input)
    (yBound : ∀ t r, (wire.opening.encode (E.run t r)).length ≤ output) :
    extractorEfficient (profile input output coins) wire A E := by
  let run : Run (fun _ => k) := fun x r =>
    (((wire.tape A.Tape).decode x).map fun t => wire.opening.encode (E.run t (repr r))).getD []
  refine ⟨k,repr,run,TerminalTable.admits run _ _ _ (fun _ => by simpa using within) ?_ ?_,?_⟩
  · intro x r
    cases eq : (wire.tape A.Tape).decode x with
    | none => simp [run,eq]
    | some t => simpa [run,eq] using yBound t (repr r)
  · intro x r long
    cases eq : (wire.tape A.Tape).decode x with
    | none => simp [run,eq]
    | some t =>
      have size := xBound t
      rw [((wire.tape A.Tape).canonical _ _).mp eq] at size
      simp only [machineInput,List.length_append,List.length_map,List.length_singleton,List.length_ofFn] at long
      omega
  · intro t r
    simp [run,((wire.tape A.Tape).canonical _ _).mpr rfl]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageExtractorTable
