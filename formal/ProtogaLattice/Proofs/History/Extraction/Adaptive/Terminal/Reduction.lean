import ProtogaLattice.Proofs.History.Extraction.Adaptive.Terminal.Selection
import ProtogaLattice.Proofs.History.Recovery.Terminal.Table.Realization

/-!
# Uniform adaptive evidence machines from supported terminal results
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.TerminalReduction

open Protocols.IVC OutputSupport

noncomputable def extractProfile (depth : ℕ) (wire : Wire) (attack : MachineProfile) :=
  TerminalTable.extractProfile attack 0 (bound depth wire attack)

noncomputable def jointProfile (depth : ℕ) (wire : Wire) (attack : MachineProfile) :=
  TerminalTable.jointProfile attack 0 (bound depth wire attack)

/-- For each supported accepted statement, a reachable valid terminal result gives a
zero-private-coin history extractor and two evidence producers with the same charged joint profile. -/
theorem reduction (depth : ℕ) (wire : Wire) (attack : MachineProfile) (capDepth : depth ≤ 64)
    (supported : Supported depth wire attack) :
    EvidenceReduction depth wire attack (extractProfile depth wire attack) (jointProfile depth wire attack)
      (jointProfile depth wire attack) 0 := by
  apply reduction_of_terminal_machine
  intro bits A adm
  let f : TerminalTable.Renderer bits 0 := fun z r _ => chosen depth wire z (A (seedBits (List.ofFn z)) r)
  have size (z : Seed) (r : Coins (bits (seedBits (List.ofFn z)).length)) : (A (seedBits (List.ofFn z)) r).length ≤ cap attack :=
    output_le adm _ List.length_ofFn r
  obtain ⟨E,cost,joint,exactRun⟩ := TerminalTable.machines attack A adm 0 (bound depth wire attack) f
    (fun z r _ => chosen_le depth wire attack z _ (size z r))
  refine ⟨fun _ => 0,E,cost,joint,joint,?_⟩
  have zero := residual_zero depth wire A E (fun z r v => by
    rw [exactRun z r v]
    exact covers depth wire attack capDepth supported z _ (size z r))
  rw [zero,mul_zero]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.TerminalReduction
