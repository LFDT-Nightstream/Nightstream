import ProtogaLattice.Proofs.Compression.Akita.Registered.ReferenceRestoration
import ProtogaLattice.Proofs.Compression.Transfer.Resubmission

/-! # Which verified statements can be restored in the ideal game? -/

namespace ProtogaLattice.Claims.CompressedHistory

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.BatchHistory Protocols.IVC Compression.Game
  Exec.Circuit AdaptiveFoldGame AkitaRegisteredJoin ReplayWork RegisteredLayout Compress Compress.Lane
open scoped Classical
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] verifyRegisteredBits
set_option maxRecDepth 4096

variable {e k : ℕ} (h8 : 4+4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Exec.Span) (st : Fin k → CompressedPrefix.Statement)
  (key : CompressedTranscript.Key) (budget : ℕ)

theorem kind15_registered_draws {bits : List Bool} {r : Runs (v1Runs h8 ScheduledFile.pinnedSeed B spans)}
    (accepted : verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans
      (setup h8 B spans) rfl rfl key false
      (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget bits = some r) :
    (∀ c, (r c).Pre) ∧ 0 < k ∧ k ≤ 32 ∧ drawCount (stepsOf r) ≤ 922 :=
  admitted_runs h8 B spans st key budget accepted

theorem kind15_insufficient_draws (r : Runs (v1Runs h8 ScheduledFile.pinnedSeed B spans))
    (s : Strategy (Result (v1Runs h8 ScheduledFile.pinnedSeed B spans))) {Q : ℕ}
    (short : Q < drawCount (stepsOf r)) :
    prob s (restore (setup h8 B spans).game Q [])
      (fun out => statements h8 ScheduledFile.pinnedSeed B spans out = some r) = 0 :=
  below_count h8 B spans r s short

theorem kind15_restoration_threshold (hk : k ≤ 64)
    (r : Runs (v1Runs h8 ScheduledFile.pinnedSeed B spans)) (Q : ℕ) (limit : Q ≤ 2^100) :
    let lanes := v1Runs h8 ScheduledFile.pinnedSeed B spans
    (∃ s, prob s (restore (setup h8 B spans).game Q [])
      (fun out => statements h8 ScheduledFile.pinnedSeed B spans out = some r) ≥ 1-1/2^47) ↔
      drawCount (stepsOf r) ≤ Q ∧ (∀ c, (r c).Pre ∧ ∃ W w,
        laneDecide (lanes c).lay (lanes c).idx (lanes c).bits (lanes c).dk.cs
          (lanes c).key (runBound lanes (stepsOf r) c) (r c).running W = true ∧
        FreshOK (lanes c) (r c).fresh w) :=
  threshold h8 B spans hk r Q limit

theorem kind15_submitted_iff {bits : List Bool} {r : Runs (v1Runs h8 ScheduledFile.pinnedSeed B spans)}
    (accepted : verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans
      (setup h8 B spans) rfl rfl key false
      (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget bits = some r)
    {Q : ℕ} (room : 922 ≤ Q) (limit : Q ≤ 2^100) :
    let lanes := v1Runs h8 ScheduledFile.pinnedSeed B spans
    (∃ s, prob s (restore (setup h8 B spans).game Q [])
      (fun out => statements h8 ScheduledFile.pinnedSeed B spans out = some r) ≥ 1-1/2^47) ↔
      ∀ c, ∃ W w,
        laneDecide (lanes c).lay (lanes c).idx (lanes c).bits (lanes c).dk.cs
          (lanes c).key (runBound lanes (stepsOf r) c) (r c).running W = true ∧
        FreshOK (lanes c) (r c).fresh w :=
  submitted_iff h8 B spans st key budget accepted room limit

theorem kind15_published_opening (bs : CompressedArgument.Bytes) (size : bs.length = 118123)
    (f : CompressedVerifiedFile.File st)
    (accepted : RegisteredReplay.verify st (inputs h8 B spans) key budget bs = some f)
    {H Q : ℕ} (kept : 2835340 ≤ H) (limit : Q ≤ 2^100) :
    let A := resubmit (seedBits bs)
    (∃ p : JointOpening A.Coins (setup h8 B spans).game Q,
      chance (p.unmatched (A.cut H (verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans
        (setup h8 B spans) rfl rfl key false
        (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget))
        (statements h8 ScheduledFile.pinnedSeed B spans)) ≤ 1/2^47) ↔
      drawCount (CompressedPrefix.Statement.steps ∘ st) ≤ Q ∧
      HasWitnesses h8 B spans (f.runs st h8 ScheduledFile.pinnedSeed B spans) :=
  resubmission_iff h8 B spans st key budget bs size f accepted kept limit

theorem kind15_draw_examples :
    drawCount (fun _ : Fin 1 => 64) = 82 ∧
    drawCount (fun _ : Fin 3 => 64) = 137 ∧
    drawCount (fun _ : Fin 32 => 1) = 922 ∧
    CompressedSchedule.pick (List.replicate 32 1) = some (30,30) :=
  draw_examples

theorem kind15_reference_restoration (z : Fin 4 → Fin Params.v1Modulus) :
    let h := (by decide : 4+4 < 2^17)
    let blocks := fun _ : Fin 1 => chainApp.block
    let spans := fun _ : Fin 1 => chainApp.block.fields
    let chain := v1Runs h ScheduledFile.pinnedSeed blocks spans
    let setup17 := setup h blocks spans
    ∃ (r : Runs chain) (s : Strategy (Result chain)),
      stepsOf r = (fun _ => 64) ∧ (∀ c, (r c).z0 = z ∧ (r c).zn = chainF^[64] z) ∧
      prob s (restore (setup17).game 82 [])
        (fun out => ∃ o, out = some (some o) ∧ o.1 = r ∧ (setup17).Clear o) ≥ 1-1/2^47 :=
  reference_restoration z

end ProtogaLattice.Claims.CompressedHistory
