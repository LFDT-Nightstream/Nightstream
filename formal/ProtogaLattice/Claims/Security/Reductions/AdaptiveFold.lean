import ProtogaLattice.Claims.Security.Open.Security
import ProtogaLattice.Proofs.History.Recovery.CappedEvidence
import ProtogaLattice.Proofs.History.Recovery.Reporter.Evidence
import ProtogaLattice.Proofs.History.Extraction.Stage.Closure.Counterexample
import ProtogaLattice.Proofs.History.Extraction.Stage.Closure.CoinCounterexample
import ProtogaLattice.Proofs.Security.Evidence.TerminalProfileLimit

/-! # From stage extraction to adaptive folding -/

namespace ProtogaLattice.Claims.Security

open ProtogaLattice.Protocols.IVC

open ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC.Lane

attribute [local instance] fact_nonSquare_v1

open Exec.IVC.InteractiveGame
open scoped BigOperators

/-- For supported accepted applications up to depth 64, fixed-setup A1 at the stated fold
profile gives an adaptive evidence reduction with zero residual error. The charged tables
select a reachable valid terminal result on the finite support of the attack. -/
theorem adaptive_evidence_from_stages (depth : ℕ) (wire : Exec.IVC.AdaptiveFoldGame.Wire)
    (attack : MachineProfile) (sw : TerminalReduction.Wires) (ext : MachineProfile) (ε : ℝ)
    (cap : depth ≤ 64) (loss : ε < 1) (a1 : TerminalReduction.StageKnowledge depth wire attack sw
      (ConstantOutput.profile (TerminalReduction.foldCap wire attack sw)) ext ε) :
    OpenSecurity.adaptive_evidence_reduction depth wire attack (TerminalReduction.extractProfile depth wire attack)
      (TerminalReduction.jointProfile depth wire attack) (TerminalReduction.jointProfile depth wire attack) 0 :=
  TerminalReduction.supported_reduction depth wire attack sw ext ε cap loss a1

/-- Canonical stage tape encodings alone do not bound the cost of mapping a product tape to
its parent. The construction uses two finite tape types and the output cost on an empty input. -/
theorem stage_tape_projection_limit {T : Types} (base : StageWire T) (p : MachineProfile) :
    ∃ wire : StageWire T, ¬ realizes p (wire.tape (Unit × Bool)) (wire.tape Unit) Prod.fst :=
  StageProduct.projection_obstruction base p

/-- No single bit length covers the encodings of all finite stage-tape types. -/
theorem stage_tape_extent {T : Types} (wire : StageWire T) :
    ¬ ∃ n, ∀ (α : Type) [Fintype α] [Nonempty α] (t : α), ((wire.tape α).encode t).length ≤ n :=
  StageTapeExtent.no_uniform_bound wire

/-- Up to depth 64, fixed-setup A1 on the calibrated singleton profile and the two primitive
bounds at the joint reporting profile imply witness-only history loss at most δhash + δmsis.
The profile includes the complete terminal lookup table. -/
theorem adaptive_history_from_stages (depth : ℕ) (wire : Exec.IVC.AdaptiveFoldGame.Wire)
    (attack : MachineProfile) (sw : TerminalReduction.Wires) (ext : MachineProfile)
    (ε : ℝ) (δhash δmsis : ℚ) (cap : depth ≤ 64) (loss : ε < 1)
    (a1 : TerminalReduction.StageKnowledge depth wire attack sw (ConstantOutput.profile (TerminalReduction.foldCap wire attack sw)) ext ε)
    (hash : OpenSecurity.state_hash_advantage wire (TerminalReduction.jointProfile depth wire attack) δhash)
    (msis : OpenSecurity.msis_advantage wire (TerminalReduction.jointProfile depth wire attack) δmsis) :
    OpenSecurity.adaptive_ivc depth wire attack (TerminalReduction.extractProfile depth wire attack) (δhash + δmsis) :=
  TerminalReduction.supported_history depth wire attack sw ext ε δhash δmsis cap loss a1 hash msis

/-- When the recursive wire frames the extractor coins before the parent tape, one machine
replays the original admitted stage and recovers its claim and pending state. -/
theorem parent_stage_replay {T : Types} (S : Scheme T) (R : Relations T) (wire : StageWire T)
    (st : Stage T T.RunningWitness) (E : NifsExtractor st.nifs) (k : ℕ) (coins : (Fin k → Bool) ≃ E.Coins)
    (p : MachineProfile) (admitted : stageAdmitted p wire st)
    (framed : ∀ t : (st.next S R E).Tape, ((wire.tape (st.next S R E).Tape).encode t) =
      (StageProduct.product (wire.tape st.Tape) (StageProduct.coinEncoding k coins)).encode t) :
    realizes (StageProduct.parentProfile p) (wire.tape (st.next S R E).Tape) wire.stage
      (fun t => (st.claim t.1,st.pending t.1)) :=
  StageProduct.parent_stage S R wire st E k coins p admitted framed

/-- For any v1 setup and stage profile that admits empty output, a canonical stage encoding
can make the successor of an admitted pending stage exceed the same output budget. -/
theorem recursive_closure_codec_limit (a : Application) (seed : List UInt8) (base : StageWire (a.lane seed).types)
    (stageCost foldCost : MachineProfile) (emptyOK : stageCost.Admits (fun _ => 0) (fun _ _ => [])) :
    ∃ wire : StageWire (a.lane seed).types, ¬ StageCoinClosureCounterexample.relabelledClosure seed a wire stageCost foldCost
      (ConstantOutput.profile (base.opening.encode (.inr 0)).length) :=
  StageClosureCounterexample.v1 a seed base stageCost foldCost emptyOK

/-- On the framed state-hash wire, the finite-table history theorem cannot yield loss below
one if a fixed application's collision evidence and its machine overhead fit in 2^256 control units. -/
theorem history_reporter_hash_limit (depth : ℕ) (base : Exec.IVC.AdaptiveFoldGame.Wire)
    (header : Encoding FramedStateHash.Header) (a : Application) (attack : MachineProfile) (δ : ℚ)
    (fits : FramedStateHash.evidenceWidth header a + 14 ≤ 2^256)
    (hard : OpenSecurity.state_hash_advantage (FramedStateHash.wire base header)
      (TerminalReduction.jointProfile depth (FramedStateHash.wire base header) attack) δ) : 1 ≤ δ :=
  TerminalReduction.framed_history_limit depth base header a attack δ fits hard

/-- At the charged finite-table budget the fixed-hash fold loss is bounded by ε exactly when
the adversary's probability of submitting an accepted claim without any valid opening pair or
break is bounded by ε. The extractor is fixed before the 32-byte setup is sampled. -/
theorem adaptive_fold_iff_unopenable (wire : Exec.IVC.AdaptiveFoldGame.Wire) (attack : MachineProfile) (ε : ℚ) :
    OpenSecurity.adaptive_fold wire attack (FoldSelection.profile attack) ε ↔
      BoundedSuccess (FoldSelection.unopenable wire) attack ε :=
  FoldSelection.characterization wire attack ε

/-- Fixed-setup A1 with loss below one for the supported singleton claims yields one
deterministic adaptive fold extractor with zero loss at the stated finite-table budget. -/
theorem adaptive_fold_from_stages (wire : Exec.IVC.AdaptiveFoldGame.Wire) (attack : MachineProfile)
    (sw : FoldSelection.Wires) (ext : MachineProfile) (ε : ℝ) (small : ε < 1)
    (a1 : FoldSelection.StageKnowledge wire attack sw ext ε) :
    OpenSecurity.adaptive_fold wire attack (FoldSelection.profile attack) 0 :=
  FoldSelection.adaptive_from_stages wire attack sw ext ε small a1

/-- For attacks with zero private bits at setup length 256, an admitted extractor with
the stated residual loss gives two reporters using 259 additional finite-control units. -/
theorem compact_evidence_reporters (depth : ℕ) (wire : Exec.IVC.AdaptiveFoldGame.Wire)
    (attack ext : MachineProfile) (ε : ℚ) (empty : attack.tape.eval 256=0)
    (machines : ∀ (a : ℕ → ℕ) (A : Run a), attack.Admits a A → ∃ (e : ℕ → ℕ) (E : Run e), ext.Admits e E ∧
      advantage 32 (residualMiss wire depth reportEvidence reportEvidence) A E ≤ depth * ε) :
    OpenSecurity.adaptive_evidence_reduction depth wire attack ext (CompactReporter.profile ext 257) (CompactReporter.profile ext 257) ε :=
  CompactReporter.reduction depth wire attack ext ε empty machines

/-- With a fixed seed and application the canonical Module-SIS evidence fits a constant-output
extractor of 2,147,483,670 control units, zero private bits and input length plus two transitions. -/
theorem fixed_stage_evidence (seed : List UInt8) (a : Application) (wire : StageWire (a.lane seed).types)
    (foldCost : MachineProfile) :
    OpenSecurity.efficient_stage_extraction seed a (FoldEvidence.canonical seed a wire) foldCost
      (ConstantOutput.profile 2147483656) 0 :=
  FoldEvidence.fixed seed a wire foldCost

/-- At the indicated lookup-table budget, a single extractor chosen before setup has
zero loss in the game's opening-pair-or-Module-SIS-evidence predicate. -/
theorem adaptive_fold_evidence (wire : Exec.IVC.AdaptiveFoldGame.Wire) (attack : MachineProfile) :
    OpenSecurity.adaptive_fold wire attack (FoldSelection.profile attack) 0 :=
  FoldEvidence.adaptive wire attack

/-- For clear histories through depth 64, the finite-table extractor and reporters leave
zero residual loss after charging their state-hash and Module-SIS evidence probabilities. -/
theorem adaptive_evidence_table (depth : ℕ) (wire : Exec.IVC.AdaptiveFoldGame.Wire) (attack : MachineProfile)
    (cap : depth ≤ 64) :
    OpenSecurity.adaptive_evidence_reduction depth wire attack (TerminalReduction.extractProfile depth wire attack)
      (TerminalReduction.jointProfile depth wire attack) (TerminalReduction.jointProfile depth wire attack) 0 :=
  FoldEvidence.evidence depth wire attack cap

/-- The witnesses-only bound charges both primitive advantages at the table reporters' profile. -/
theorem adaptive_history_table (depth : ℕ) (wire : Exec.IVC.AdaptiveFoldGame.Wire) (attack : MachineProfile)
    (δhash δmsis : ℚ) (cap : depth ≤ 64)
    (hash : OpenSecurity.state_hash_advantage wire (TerminalReduction.jointProfile depth wire attack) δhash)
    (msis : OpenSecurity.msis_advantage wire (TerminalReduction.jointProfile depth wire attack) δmsis) :
    OpenSecurity.adaptive_ivc depth wire attack (TerminalReduction.extractProfile depth wire attack) (δhash + δmsis) :=
  FoldEvidence.history depth wire attack δhash δmsis cap hash msis

/-- The clear verifier enforces a 64-step cap on every accepted claim. At any declared
depth the capped profiles suffice for zero residual loss after charging both reporters. -/
theorem adaptive_evidence_any_depth (depth : ℕ) (wire : Exec.IVC.AdaptiveFoldGame.Wire) (attack : MachineProfile) :
    OpenSecurity.adaptive_evidence_reduction depth wire attack (TerminalReduction.extractProfile (min depth 64) wire attack)
      (TerminalReduction.jointProfile (min depth 64) wire attack) (TerminalReduction.jointProfile (min depth 64) wire attack) 0 :=
  CappedEvidence.evidence depth wire attack

/-- At arbitrary declared depth, witnesses-only recovery charges both primitive advantages
at the reporter profile for the maximum depth the verifier can accept. -/
theorem adaptive_history_any_depth (depth : ℕ) (wire : Exec.IVC.AdaptiveFoldGame.Wire) (attack : MachineProfile)
    (δhash δmsis : ℚ)
    (hash : OpenSecurity.state_hash_advantage wire (TerminalReduction.jointProfile (min depth 64) wire attack) δhash)
    (msis : OpenSecurity.msis_advantage wire (TerminalReduction.jointProfile (min depth 64) wire attack) δmsis) :
    OpenSecurity.adaptive_ivc depth wire attack (TerminalReduction.extractProfile (min depth 64) wire attack) (δhash + δmsis) :=
  CappedEvidence.history depth wire attack δhash δmsis hash msis

end ProtogaLattice.Claims.Security
