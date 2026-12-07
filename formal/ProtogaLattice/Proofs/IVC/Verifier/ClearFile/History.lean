import ProtogaLattice.Implementation.IVC.Verifier.ClearFile.Arguments
import ProtogaLattice.Proofs.History.Extraction.SubmittedHistory

/-! # History extraction for the clear verifier's application, endpoints and proof file -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14History

open Protocols.IVC Kind14Verifier InitialHistoryRecord HistoryChainLoss HistoryChainExperiment
open PhysicalRecursiveStage PhysicalBitProgram HistoryOpeningChain
attribute [local instance] Circuit.fact_nonSquare_v1

def Submission.root (s : Submission) (z : Seed) : Input :=
  ⟨s.key z, (s.read z).getD ⟨1,0,0,none⟩⟩

theorem eligible (s : Submission) (z : Seed) (depth : ℕ) :
    accepted depth (s.root z) ↔ s.steps.toNat ≤ depth ∧
      verifyV1 (s.key z) s.steps s.start s.finish s.file = some () := by
  rw [acceptsV1]
  cases h : s.read z with
  | none =>
    constructor
    · intro ha
      have bad := ha.2
      simp [Submission.root,h,clearAccepts,LaneIVC.verify] at bad
    · rintro ⟨_,z0,zn,p,h0,hn,hp,_⟩
      have hit := (read_iff s z ⟨_,z0,zn,p⟩).mpr ⟨rfl,h0,hn,hp⟩
      rw [h] at hit
      contradiction
  | some c =>
    obtain ⟨count,h0,hn,hp⟩ := (read_iff s z c).mp h
    change (s.root z).2.steps ≤ depth ∧ clearAccepts _ _ (s.root z).2 ↔ _
    simp only [Submission.root,h,Option.getD_some]
    constructor
    · rintro ⟨cap,ok⟩
      refine ⟨count.trans_le cap,c.z0,c.zn,c.proof,h0,hn,hp,?_⟩
      rw [count]
      exact ((s.key z).lane.verifyAccepts ..).mp ok
    · rintro ⟨cap,z0,zn,p,a,b,f,ok⟩
      have hit := (read_iff s z ⟨_,z0,zn,p⟩).mpr ⟨rfl,a,b,f⟩
      rw [h] at hit
      cases Option.some.inj hit
      exact ⟨cap, ((s.key z).lane.verifyAccepts ..).mpr ok⟩

def historyValid (x : Input) (out : List Bool) : Prop :=
  ∃ ws, (CanonicalStageWire.history x.1.app (List.ofFn x.1.seed)).decode out = some ws ∧
    (Extraction.history ws).Valid x.1.lane.scheme (x.1.app.relation (List.ofFn x.1.seed)) x.2

theorem terminal_history (r : AdaptiveChildStage.Record) (ok : ValidTerminal r)
    (absent : ¬historyValid (statement r) (PhysicalHistoryOutput.output r)) : PhysicalHistoryOutput.Evidence r := by
  obtain ⟨result,done,reach,valid⟩ := ok
  cases result with
  | history ws =>
    exact (absent ⟨ws, ((CanonicalStageWire.history _ _).canonical ..).mpr
      (PhysicalHistoryOutput.history done).symm,valid⟩).elim
  | broken _ => exact ⟨_,done,reach,valid,trivial⟩
  | collision _ _ => exact ⟨_,done,reach,valid,trivial⟩

def root (caller : Caller) {a : ℕ → ℕ} (A : Run a) (u : Root a) : Input :=
  (caller (List.ofFn u.1) (attackOutput A u)).root u.1

def missing (caller : Caller) (depth : ℕ) : Event := fun seed out history =>
  ∃ z : Seed, List.ofFn z = seed ∧
    let s := caller seed out
    s.steps.toNat ≤ depth ∧ verifyV1 (s.key z) s.steps s.start s.finish s.file = some () ∧
      ¬historyValid (s.root z) history

open CompactRecursiveChain in
theorem history_loss (caller : Caller) {a : ℕ → ℕ} (A : Run a) {depth : ℕ}
    (ch : ExperimentChain (root caller A) depth) :
    let eligible := fun u => accepted depth (root caller A u)
    advantage 32 (missing caller depth) A (PhysicalHistoryExtractor.run ch PhysicalHistoryOutput.output) ≤
      firstFailureSum ch eligible +
        mass (fun t => eligible (origin ch t) ∧ PhysicalHistoryOutput.Evidence (ch.finalState.record t)) := by
  intro eligible
  rw [PhysicalHistoryExtractor.same_advantage,experiment_mass]
  let bad := fun t => let u := origin ch t
    missing caller depth (List.ofFn u.1) (attackOutput A u) (PhysicalHistoryOutput.output (ch.finalState.record t))
  change mass bad ≤ _
  rw [mass_partition bad (fun t => ValidTerminal (ch.finalState.record t)),add_comm]
  have observed t (h : bad t) : eligible (origin ch t) ∧
      ¬historyValid (statement (ch.finalState.record t)) (PhysicalHistoryOutput.output (ch.finalState.record t)) := by
    obtain ⟨z,same,cap,accept,absent⟩ := h
    cases List.ofFn_injective same
    rw [final_statement]
    exact ⟨(Kind14History.eligible ..).mpr ⟨cap,accept⟩,absent⟩
  apply add_le_add
  · exact (mass_mono fun t h => And.intro (observed t h.1).1 h.2).trans
      (terminal_loss (rootEncoding a) (root caller A) ch)
  · exact mass_mono fun t h => ⟨(observed t h.1).1,terminal_history _ h.2 (observed t h.1).2⟩

noncomputable def width (caller : Caller) (attack : MachineProfile) : ℕ :=
  Finset.univ.sup fun z : Seed => (OutputSupport.strings (OutputSupport.cap attack)).sup fun bs =>
    (source ((caller (List.ofFn z) bs).root z)).length

noncomputable def rootProfile (caller : Caller) (attack : MachineProfile) : MachineProfile :=
  FiniteStageAdvance.boundedProfile (513 + attack.tape.eval 256) (width caller attack)

set_option maxRecDepth 4000 in
theorem sized (caller : Caller) {a : ℕ → ℕ} (A : Run a) {attack : MachineProfile}
    (admitted : attack.Admits a A) (u : Root a) : (source (root caller A u)).length ≤ width caller attack := by
  have mem := (OutputSupport.mem_strings (attackOutput A u) _).mpr
    (OutputSupport.output_le admitted _ List.length_ofFn (attackerCoins a u.1 u.2))
  exact (Finset.le_sup (f := fun bs => (source ((caller (List.ofFn u.1) bs).root u.1)).length) mem).trans
    (Finset.le_sup (f := fun z : Seed => (OutputSupport.strings (OutputSupport.cap attack)).sup fun bs =>
      (source ((caller (List.ofFn z) bs).root z)).length) (Finset.mem_univ u.1))

theorem producer (caller : Caller) {a : ℕ → ℕ} (A : Run a) {attack : MachineProfile}
    (admitted : attack.Admits a A) : Nonempty (TapeMachine (rootProfile caller attack)
      (rootEncoding a) raw (source ∘ root caller A)) := by
  apply PhysicalRecursiveStage.of_realizes
  apply FiniteStageAdvance.realizes_with_bounds
  · intro u
    change (extractorInput (seedBits (List.ofFn u.1)) (List.ofFn u.2)).length ≤ _
    rw [extractorInput_length,seedBits_length,List.length_ofFn,List.length_ofFn]
    exact Nat.add_le_add_left (admitted.1 256) 513
  · exact sized caller A admitted

theorem extract : ∃ (rc sc : ℕ) (rt st : Polynomial ℕ),
    ∀ {a : ℕ → ℕ} (A : Run a) (attack : MachineProfile) (_ : attack.Admits a A)
      (caller : Caller)
      (depth : ℕ) (budget : Schedule) (ε : ℕ → ℚ) (_ : OneStage (root caller A) depth budget ε),
      let w := Polynomial.C (width caller attack)
      let root := AdaptiveUpdateStage.boundedProfile (rootProfile caller attack) w rc rt
      let width := (Polynomial.X + 1 + rt * Polynomial.C rc).comp w
      let final := profileAfter budget sc st depth 0 root width
      ∃ ch : ExperimentChain (Kind14History.root caller A) depth,
        let E := PhysicalHistoryExtractor.run ch PhysicalHistoryOutput.output
        (PhysicalHistoryExtractor.profile ch (PhysicalHistoryOutput.profile final)).Admits (fun _ => privateWidth ch) E ∧
        ∀ δstate δacc δsis : ℚ,
          BoundedSuccess KeyedAccumulatorBreak.keyedStateBranchCollision
            (PhysicalHistoryMsis.reporterProfile ch (PhysicalHistoryHash.profile final) (attack.tape.eval 256)) δstate →
          PhysicalHistoryRecovery.accumulatorMass ch ≤ δacc →
          BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS)
            (PhysicalHistoryMsis.reporterProfile ch (PhysicalHistoryMsis.vectorProfile final) (attack.tape.eval 256)) δsis →
          advantage 32 (missing caller depth) A E ≤
            (∑ j ∈ Finset.range depth, ε j) + δstate + δacc + δsis := by
  obtain ⟨rc,sc,rt,st,build⟩ := HistoryOpeningChain.build
  refine ⟨rc,sc,rt,st,?_⟩
  intro a A attack adm caller depth budget ε one w init extent final
  obtain ⟨machine⟩ := producer caller A adm
  obtain ⟨ch,within,_,⟨records⟩⟩ := build (root caller A) (fun _ => rfl) depth budget ε one
    (rootProfile caller attack) w (fun u => by simpa only [w,Polynomial.eval_C] using sized caller A adm u) machine
  obtain ⟨reader⟩ := PhysicalHistoryOutput.producer records
  refine ⟨ch,PhysicalHistoryExtractor.admitted ch _ reader,?_⟩
  intro δstate δacc δsis state acc sis
  have evidence := PhysicalHistoryRecovery.evidence_loss ch A (fun _ => rfl) records _ (adm.1 256) _ _ _ state acc sis
  have failed := HistoryOpeningSchedule.sum_le ch _ 0 ε within
  simp only [Nat.zero_add] at failed
  exact (history_loss caller A ch).trans (by simpa only [add_assoc] using add_le_add failed evidence)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14History

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Arguments

open Kind14History
open Protocols.IVC HistoryChainExperiment
attribute [local instance] Circuit.fact_nonSquare_v1

def returnsHistory (s : Submission) (z : Seed) (out : List Bool) : Prop :=
  let X := (s.key z).lane
  ∃ ws start, (CanonicalStageWire.history s.app (List.ofFn z)).decode out = some ws ∧
    List.ofFn start = s.start ∧ ws.length = s.steps.toNat ∧ X.scheme.ValidRun start ws ∧
    List.ofFn (ws.foldl X.scheme.step start) = s.finish

theorem returned_iff (s : Submission) (z : Seed) (out : List Bool)
    (ok : Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ()) :
    historyValid (s.root z) out ↔ returnsHistory s z out := by
  obtain ⟨z0,zn,p,h0,hn,hp,_⟩ := (Kind14Verifier.acceptsV1 ..).mp ok
  have read := (read_iff s z ⟨_,z0,zn,p⟩).mpr ⟨rfl,h0,hn,hp⟩
  simp only [historyValid,Submission.root,read,Option.getD_some,returnsHistory,Extraction.Valid]
  constructor
  · rintro ⟨ws,found,len,valid,last⟩
    exact ⟨ws,z0,found,h0,len,valid,last ▸ hn⟩
  · rintro ⟨ws,start,found,original,len,valid,last⟩
    cases List.ofFn_injective (original.trans h0.symm)
    exact ⟨ws,found,len,valid,List.ofFn_injective (last.trans hn.symm)⟩

def missingHistoryFile : Event := fun seed bs out =>
  ∃ (z : Seed) (s : Submission), List.ofFn z = seed ∧ decode bs = some s ∧
    Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some () ∧ ¬returnsHistory s z out

theorem all_accepted (fallback : Application) : missing (caller fallback) 64 = missingHistoryFile := by
  funext seed bs out
  apply propext
  constructor
  · rintro ⟨z,rfl,_,ok,absent⟩
    cases h : decode bs with
    | none => exact (by rw [invalid fallback bs h z] at ok; contradiction)
    | some s =>
      simp only [caller,h,Option.getD_some] at ok absent
      exact ⟨z,s,rfl,h,ok,fun hit => absent ((returned_iff s z out ok).mpr hit)⟩
  · rintro ⟨z,s,rfl,h,ok,absent⟩
    refine ⟨z,rfl,?_⟩
    simp only [caller,h,Option.getD_some]
    obtain ⟨z0,zn,p,_,_,_,accept⟩ := (Kind14Verifier.acceptsV1 ..).mp ok
    have cap := ClearVerifierDepth.accepted_steps s.app (List.ofFn z) ⟨s.steps.toNat,z0,zn,p⟩
      (((s.key z).lane.verifyAccepts ..).mpr accept)
    exact ⟨cap,ok,fun hit => absent ((returned_iff s z out ok).mp hit)⟩

open Protocols.IVC HistoryChainExperiment HistoryOpeningChain in
theorem extraction : ∃ (rc sc : ℕ) (rt st : Polynomial ℕ),
    ∀ {a : ℕ → ℕ} (A : Run a) (attack : MachineProfile) (_ : attack.Admits a A)
      (fallback : Application)
      (budget : Schedule) (ε : ℕ → ℚ) (_ : OneStage (root (caller fallback) A) 64 budget ε),
      let w := Polynomial.C (width (caller fallback) attack)
      let root := AdaptiveUpdateStage.boundedProfile (rootProfile (caller fallback) attack) w rc rt
      let width := (Polynomial.X + 1 + rt * Polynomial.C rc).comp w
      let final := profileAfter budget sc st 64 0 root width
      ∃ ch : ExperimentChain (Kind14History.root (caller fallback) A) 64,
        let E := PhysicalHistoryExtractor.run ch PhysicalHistoryOutput.output
        (PhysicalHistoryExtractor.profile ch (PhysicalHistoryOutput.profile final)).Admits (fun _ => privateWidth ch) E ∧
        ∀ δstate δacc δsis : ℚ,
          BoundedSuccess KeyedAccumulatorBreak.keyedStateBranchCollision
            (PhysicalHistoryMsis.reporterProfile ch (PhysicalHistoryHash.profile final) (attack.tape.eval 256)) δstate →
          PhysicalHistoryRecovery.accumulatorMass ch ≤ δacc →
          BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS)
            (PhysicalHistoryMsis.reporterProfile ch (PhysicalHistoryMsis.vectorProfile final) (attack.tape.eval 256)) δsis →
          advantage 32 missingHistoryFile A E ≤
            (∑ j ∈ Finset.range 64, ε j) + δstate + δacc + δsis := by
  obtain ⟨rc,sc,rt,st,extract⟩ := Kind14History.extract
  refine ⟨rc,sc,rt,st,?_⟩
  intro a A attack adm fallback
  rw [← all_accepted fallback]
  exact extract A attack adm (caller fallback) 64

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Arguments
