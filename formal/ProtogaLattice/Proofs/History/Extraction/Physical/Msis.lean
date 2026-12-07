import ProtogaLattice.Proofs.History.Extraction.Physical.Extractor

/-! # Reporting terminal Module-SIS evidence under the original setup seed -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalHistoryMsis

open Protocols.IVC PhysicalBitProgram PhysicalRecursiveStage HistoryChainExperiment
open HistoryChainLoss InitialHistoryRecord CompactRecursiveChain AdaptiveChildStage

attribute [local instance] Circuit.fact_nonSquare_v1

def readVector := PhysicalHistoryOutput.extract.tail

def output (r : Record) := readVector.eval (bits r)

theorem broken_bytes {r : Record} {v : WitnessVector (2^19)} (done : r.2.2 = .done (.broken v)) :
    output r = seedBits (RqC.encodeVec v) := by
  obtain ⟨s,c,p⟩ := r
  change p = .done (.broken v) at done
  subst p
  simp only [output,readVector,PhysicalHistoryOutput.extract,Expr.eval,bits,CanonicalStageWire.stage,StageProjection.encode,
    StageProjection.split,Split.fst_frame,Split.snd_frame]
  rw [CanonicalStageWire.metadata_encode_done s.app (List.ofFn s.seed) c (.broken v), Split.fst_frame]
  exact PhysicalInheritedUpdate.solution_encode s.app (List.ofFn s.seed) v

noncomputable def vectorProfile (p : MachineProfile) :=
  PhysicalTapeUpdate.profile p readVector.cost.control readVector.cost.slope readVector.cost.fixed

theorem producer {τ : Type} [Fintype τ] {enc : Encoding τ} {r : τ → Record} {p : MachineProfile}
    (records : TapeMachine p enc raw (bits ∘ r)) :
    Nonempty (TapeMachine (vectorProfile p) enc raw (output ∘ r)) := by
  obtain ⟨reader⟩ := readVector.compileAtCost
  exact PhysicalTapeUpdate.thenRun (f := bits ∘ r) (g := readVector.eval) records reader

def Broken (r : Record) : Prop :=
  ∃ v, r.2.2 = .done (.broken v) ∧ Reached r.1.app (List.ofFn r.1.seed) r.2.1 (.done (.broken v)) ∧
    (r.1.app.relation (List.ofFn r.1.seed)).breaks v

theorem vector_wins (r : Record) (broken : Broken r) :
    keySolutionWins 17 (2^19) Params.v1.chainMSIS (List.ofFn r.1.seed) (output r) := by
  obtain ⟨v,done,_,valid⟩ := broken
  rw [broken_bytes done]
  exact ⟨v,vectorRoundtrip (by decide) v,(v1Break_eq ..).mp valid⟩

variable {a : ℕ → ℕ} {claim : Root a → Input} {n : ℕ} (ch : ExperimentChain claim n)

noncomputable def reporterProfile (p : MachineProfile) (tapeLimit : ℕ) : MachineProfile :=
  CompactReporter.Repack.profile (PhysicalHistoryExtractor.profile ch p) 257 tapeLimit

/-- An admitted final-record reader supplies a primitive reporter on the original joint tapes.
The caller need only cover the selected event on those tapes. -/
theorem reporter_bound (A : Run a) (emit : Record → List Bool) {p : MachineProfile}
    (m : TapeMachine p ch.finalState.enc raw (emit ∘ ch.finalState.record))
    (tapeLimit : ℕ) (fits : a 256 ≤ tapeLimit)
    (wins : List UInt8 → List Bool → Prop) (δ : ℚ) (hard : BoundedSuccess wins (reporterProfile ch p tapeLimit) δ)
    (P : ch.finalState.Tape → Prop)
    (covers : ∀ t, P t → wins (List.ofFn (origin ch t).1) (emit (ch.finalState.record t))) :
    mass P ≤ δ := by
  let E := PhysicalHistoryExtractor.run ch emit
  let ev : Event := fun seed _ out => wins seed out
  have reader := PhysicalHistoryExtractor.admitted ch emit m
  have report := CompactReporter.Repack.admitted reader CompactReporter.setupFrame (a 256) tapeLimit fits
  rw [CompactReporter.width] at report
  have chance := hard _ _ report
  rw [CompactReporter.Repack.same_chance A E wins,joint_output_chance] at chance
  change advantage 32 ev A (PhysicalHistoryExtractor.run ch emit) ≤ δ at chance
  rw [PhysicalHistoryExtractor.same_advantage,experiment_mass] at chance
  exact (mass_mono covers).trans chance

theorem seeded_loss (A : Run a) (setup : ∀ u, (claim u).1.seed = u.1)
    {p : MachineProfile} (m : TapeMachine p ch.finalState.enc raw (bits ∘ ch.finalState.record))
    (tapeLimit : ℕ) (fits : a 256 ≤ tapeLimit) (δ : ℚ)
    (hard : BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS)
      (reporterProfile ch (vectorProfile p) tapeLimit) δ) :
    mass (fun t => accepted n (claim (origin ch t)) ∧ Broken (ch.finalState.record t)) ≤ δ := by
  obtain ⟨read⟩ := producer m
  refine reporter_bound ch A output read tapeLimit fits _ δ hard _ ?_
  intro t h
  have root : statement (ch.finalState.record t) = claim (origin ch t) := final_statement ch t
  have same := (congrArg (fun x : Input => x.1.seed) root).trans (setup _)
  change (ch.finalState.record t).1.seed = (origin ch t).1 at same
  rw [← same]
  exact vector_wins _ h.2

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalHistoryMsis
