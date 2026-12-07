import ProtogaLattice.Proofs.Security.StateHash.Framing.Projection
import ProtogaLattice.Proofs.History.Recovery.Reporter.Reduction

/-!
# Clear-history recovery from a budgeted terminal extractor

DR-018 A1–A3. The reporter replays the supplied extractor on the original joint tape.
The residual event counts accepted statements for which it returns no valid reachable report.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CompactKeyedHistory

open Protocols.IVC TerminalReduction FramedStateHash FoldProjectionMachine

attribute [local instance] Circuit.fact_nonSquare_v1

def missingReport (wire : Wire) (depth : Nat) : Event := fun seed raw out =>
  (∃ (a : Application) (c : ClaimAt a seed), (wire.statement seed).decode raw = some ⟨a,c⟩ ∧
    c.steps ≤ depth ∧ clearAccepts a seed c) ∧ ¬ Reports depth wire seed raw out

theorem report_loss {a e : Nat → Nat} (wire : Wire) (depth : Nat) (A : Run a) (E : Run e) :
    advantage 32 (missingHistory wire depth) A E ≤ advantage 32 (missingReport wire depth) A E +
      evidenceChance 32 (jointOutput A E reportEvidence) (KeyedStateHash.wins wire) +
      evidenceChance 32 (jointOutput A E reportEvidence) (solutionWins wire) := by
  let H : Event := fun s _ out => KeyedStateHash.wins wire s out
  let M : Event := fun s _ out => solutionWins wire s out
  have cover : ∀ s raw out, missingHistory wire depth s raw out → (missingReport wire depth s raw out ∨ H s raw out) ∨ M s raw out := by
    intro s raw out miss
    by_cases hit : Reports depth wire s raw out
    · obtain ⟨app,c,result,decode,_,accepted,reached,valid,rfl⟩ := hit
      have counter := (ClearVerifierDepth.accepted_steps app s c accepted).trans_lt (show 64 < Params.v1Modulus by decide)
      rcases KeyedStateHash.terminal_covers wire depth s app c raw decode counter result reached valid miss with hh | hm
      · exact Or.inl (Or.inr hh)
      · exact Or.inr hm
    · obtain ⟨app,c,decoded,cap,accept,_⟩ := miss
      exact Or.inl (Or.inl ⟨⟨app,c,decoded,cap,accept⟩,hit⟩)
  rw [joint_output_chance,joint_output_chance]
  exact (advantage_mono 32 A E cover).trans ((advantage_union 32 A E _ M).trans
    (add_le_add_left (advantage_union 32 A E _ H) _))

theorem primitive_control (ext : MachineProfile) (k : Nat) :
    let reporter := CompactReporter.Repack.profile ext 257 k
    (profileWithTape reporter reporter.tape).control = 2*(ext.control + 2*k + 274)+6 := by
  change 2*(ext.control+2*k+257+17)+6 = _
  omega

theorem recovery (depth : Nat) (base : Wire) (app : Encoding Application) (header : Encoding Header)
    (attack ext : MachineProfile) (ε δhash δsis : ℚ) :
    let wire := evidenceWire base app header
    let reporter := CompactReporter.Repack.profile ext 257 (attack.tape.eval 256)
    let primitive := profileWithTape reporter reporter.tape
    (∀ (a : Nat → Nat) (A : Run a), attack.Admits a A → ∃ (e : Nat → Nat) (E : Run e),
      ext.Admits e E ∧ advantage 32 (missingReport wire depth) A E ≤ ε) →
    BoundedSuccess keyedStructuredCollision primitive δhash →
    BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS) primitive δsis →
    ∀ (a : Nat → Nat) (A : Run a), attack.Admits a A → ∃ (e : Nat → Nat) (E : Run e),
      ext.Admits e E ∧ advantage 32 (missingHistory wire depth) A E ≤ ε + δhash + δsis := by
  intro wire reporter primitive machines hash sis a A allowed
  obtain ⟨e,E,ok,residual⟩ := machines a A allowed
  have report := CompactReporter.Repack.admitted ok CompactReporter.setupFrame (a 256) (attack.tape.eval 256) (allowed.1 256)
  rw [congrArg (fun n => CompactReporter.Repack.profile ext n (attack.tape.eval 256)) CompactReporter.width] at report
  have h := keyed_physical_reduction (FramedMSIS.wire base app) header reporter δhash hash _ _ report
  have m := FramedMSIS.bounded base app reporter δsis sis _ _ report
  have loss := report_loss wire depth A E
  rw [←CompactReporter.Repack.same_chance A E (KeyedStateHash.wins wire),←CompactReporter.Repack.same_chance A E (solutionWins wire)] at loss
  exact ⟨e,E,ok,loss.trans (add_le_add (add_le_add residual h) m)⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CompactKeyedHistory
