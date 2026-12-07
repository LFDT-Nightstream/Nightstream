import ProtogaLattice.Proofs.History.Extraction.FromOpenings

/-! # Terminal reports and nested extractor tapes -/

namespace ProtogaLattice.Claims.HistoryExtraction

open Exec.IVC.AdaptiveFoldGame CompactRecursiveChain InitialHistoryChain InitialHistoryRecord HistoryChainLoss

/-- Each stage of the supplied chain admits its opening machine at its own profile.
For accepted claims within depth, failure to return a valid reached terminal result costs at most
the sum of first-opening failures. A uniform stage bound ε gives a loss of at most n·ε. -/
theorem terminal_report_loss {τ : Type} [Fintype τ] [Nonempty τ] (enc : Encoding τ)
    (claim : τ → Input) {n : ℕ} (ch : Chain (initialState enc claim) n) (ε : ℚ) :
    let eligible := fun u => accepted n (claim u)
    (∀ t, statement (ch.finalState.record t) = claim (origin ch t)) ∧
      mass (fun t => eligible (origin ch t) ∧ ¬ ValidTerminal (ch.finalState.record t)) ≤
        firstFailureSum ch eligible ∧
      (WithinOpeningLoss ch eligible ε → firstFailureSum ch eligible ≤ n * ε) :=
  HistoryChainLoss.terminal_report_loss enc claim ch ε

/-- On the chain tape, a missing report for the original wire bytes costs at most the sum of
first-opening failures. The root producer must agree with every successful statement decode.
Malformed statement bytes are allowed. -/
theorem wire_report_loss (wire : Wire) {τ : Type} [Fintype τ] [Nonempty τ] (enc : Encoding τ)
    (claim : τ → Input) (raw : τ → List Bool) (decoded : ∀ u, decodedStatement wire (claim u) (raw u))
    {n : ℕ} (ch : Chain (initialState enc claim) n) :
    mass (fun t => let u := origin ch t
      CompactKeyedHistory.missingReport wire n (List.ofFn (claim u).1.seed) (raw u)
        (reportBytes wire (ch.finalState.record t))) ≤ firstFailureSum ch (fun u => accepted n (claim u)) :=
  wire_loss wire enc claim raw decoded ch

open Protocols.IVC PhysicalRecursiveStage PhysicalBitProgram AdaptiveChildStage in
/-- The same finite-tape machine that produces the final record can emit canonical witness
history bytes by paying the history reader's affine cost. -/
theorem history_reader {τ : Type} [Fintype τ] {enc : Encoding τ} {r : τ → Record} {p : MachineProfile}
    (records : TapeMachine p enc raw (bits ∘ r)) :
    Nonempty (TapeMachine (PhysicalHistoryOutput.profile p) enc raw (PhysicalHistoryOutput.output ∘ r)) :=
  PhysicalHistoryOutput.producer records

/-- For the canonical history encoding, the physical reader fails only on a failed opening or
a reached, valid primitive break from an accepted statement. -/
theorem history_reader_loss (base : Wire) {τ : Type} [Fintype τ] [Nonempty τ] (enc : Encoding τ)
    (claim : τ → Input) (raw : τ → List Bool)
    (dec : ∀ u, decodedStatement (PhysicalHistoryOutput.wire base) (claim u) (raw u))
    {n : ℕ} (ch : Chain (initialState enc claim) n) :
    let eligible := fun u => accepted n (claim u)
    mass (fun t => let u := origin ch t
      missingHistory (PhysicalHistoryOutput.wire base) n (List.ofFn (claim u).1.seed) (raw u)
        (PhysicalHistoryOutput.output (ch.finalState.record t))) ≤
      firstFailureSum ch eligible +
        mass (fun t => eligible (origin ch t) ∧ PhysicalHistoryOutput.Evidence (ch.finalState.record t)) :=
  PhysicalHistoryOutput.loss base enc claim raw dec ch

open HistoryChainExperiment in
/-- Flattening the private opening tapes preserves every event in the 32-byte uniform setup
experiment. The attacker sees the same seed and its output uses its original coins. -/
theorem experiment_mass {a : ℕ → ℕ} {claim : Root a → Input} {n : ℕ}
    (emit : AdaptiveChildStage.Record → List Bool) (ch : ExperimentChain claim n) (A : Run a) (event : Event) :
    advantage 32 event A (extract emit ch) =
      mass (fun t => let u := origin ch t
        event (List.ofFn u.1) (attackOutput A u) (emit (ch.finalState.record t))) :=
  HistoryChainExperiment.experiment_mass emit ch A event

open HistoryChainExperiment in
/-- The mathematical report extractor pays the sum of first-opening failures on the actual
experiment. Physical admission of that extractor at a chosen profile is a separate obligation. -/
theorem adaptive_report_loss {a : ℕ → ℕ} (A : Run a) (wire : Wire) (claim : Root a → Input)
    (setup : ∀ u, (claim u).1.seed = u.1)
    (decoded : ∀ u, decodedStatement wire (claim u) (attackOutput A u))
    {n : ℕ} (ch : ExperimentChain claim n) :
    advantage 32 (CompactKeyedHistory.missingReport wire n) A (extract (reportBytes wire) ch) ≤
      firstFailureSum ch (fun u => accepted n (claim u)) :=
  HistoryChainExperiment.adaptive_report_loss A wire claim setup decoded ch

open HistoryChainExperiment in
/-- On the actual joint tapes, canonical witness-history recovery charges the first failed
opening and reached evidence on accepted claims. The public extractor's physical admission
at the desired budget must also be established. -/
theorem adaptive_history_reader_loss {a : ℕ → ℕ} (A : Run a) (base : Wire) (claim : Root a → Input)
    (setup : ∀ u, (claim u).1.seed = u.1)
    (decoded : ∀ u, decodedStatement (PhysicalHistoryOutput.wire base) (claim u) (attackOutput A u))
    {n : ℕ} (ch : ExperimentChain claim n) :
    let eligible := fun u => accepted n (claim u)
    advantage 32 (missingHistory (PhysicalHistoryOutput.wire base) n) A (extract PhysicalHistoryOutput.output ch) ≤
      firstFailureSum ch eligible +
        mass (fun t => eligible (origin ch t) ∧ PhysicalHistoryOutput.Evidence (ch.finalState.record t)) :=
  HistoryChainExperiment.adaptive_history_reader_loss A base claim setup decoded ch

open Protocols.IVC HistoryChainExperiment PhysicalRecursiveStage in
/-- At a fixed seed and attacker tape, the mean transitions of the same chain machine are
bounded by its joint mean budget times the number of seeds and attacker tapes. -/
theorem fixed_root_mean {a : ℕ → ℕ} {claim : Root a → Input} {n : ℕ} (ch : ExperimentChain claim n)
    {β : Type} {out : Encoding β} {p : MachineProfile} {f : ch.finalState.Tape → β}
    (m : TapeMachine p ch.finalState.enc out f) (u : Root a) :
    (∑ v, (m.steps ((flatten ch).symm (u,v)) : ℚ)) / (2 : ℚ) ^ privateWidth ch ≤
      ((p.time.eval (513 + a 256 + 2 * privateWidth ch + n) : ℕ) : ℚ) * 2 ^ (256 + a 256) :=
  HistoryChainTime.root_mean ch m u

open Protocols.IVC HistoryChainExperiment PhysicalRecursiveStage in
/-- Fraction of fixed roots (uniform seed and attacker coins) whose certified mean steps
over private opening coins exceed a positive cutoff. -/
theorem fixed_root_mean_tail {a : ℕ → ℕ} {claim : Root a → Input} {n : ℕ} (ch : ExperimentChain claim n)
    {β : Type} {out : Encoding β} {p : MachineProfile} {f : ch.finalState.Tape → β}
    (m : TapeMachine p ch.finalState.enc out f) (cutoff : ℚ) (positive : 0 < cutoff) :
    mass (fun u : Root a =>
      cutoff < (∑ v, (m.steps ((flatten ch).symm (u,v)) : ℚ)) / (2 : ℚ) ^ privateWidth ch) ≤
      ((p.time.eval (513 + a 256 + 2 * privateWidth ch + n) : ℕ) : ℚ) / cutoff :=
  HistoryChainTime.root_mean_tail ch m cutoff positive

open Protocols.IVC PhysicalBitProgram PhysicalRecursiveStage HistoryChainExperiment PhysicalHistoryExtractor in
/-- Starting with canonical clear-claim bytes, run the initial fold check, every opening
machine, and the witness reader within one admitted extractor's resource profile. -/
theorem admitted_history_reader : ∃ (rootControl stepControl : ℕ) (rootTime stepTime : Polynomial ℕ),
    ∀ {a : ℕ → ℕ} (A : Run a) (base : Wire) (claim : Root a → Input)
      (_ : ∀ u, (claim u).1.seed = u.1)
      (_ : ∀ u, decodedStatement (PhysicalHistoryOutput.wire base) (claim u) (attackOutput A u))
      (p : MachineProfile) (w : Polynomial ℕ)
      (_ : ∀ t, (source (claim t)).length ≤ w.eval ((rootEncoding a).encode t).length)
      (_ : TapeMachine p (rootEncoding a) raw (source ∘ claim))
      {n : ℕ} (ch : ExperimentChain claim n),
      let initial := AdaptiveUpdateStage.boundedProfile p w rootControl rootTime
      let initialWidth := (Polynomial.X + 1 + rootTime * Polynomial.C rootControl).comp w
      let final := ch.finalProfile initial initialWidth stepControl stepTime
      let E := run ch PhysicalHistoryOutput.output
      (profile ch (PhysicalHistoryOutput.profile final)).Admits (fun _ => privateWidth ch) E ∧
        advantage 32 (missingHistory (PhysicalHistoryOutput.wire base) n) A E ≤
          firstFailureSum ch (fun u => accepted n (claim u)) +
          mass (fun t => accepted n (claim (origin ch t)) ∧ PhysicalHistoryOutput.Evidence (ch.finalState.record t)) :=
  PhysicalHistoryExtractor.from_clear_claim

open Protocols.IVC PhysicalBitProgram PhysicalRecursiveStage HistoryChainExperiment HistoryOpeningChain
  KeyedAccumulatorBreak in
/-- Given a width-bounded canonical claim producer that agrees with successful decodes,
one-stage fold knowledge on the induced tapes yields an admitted history extractor. Its
loss is at most the sum of stage allowances, the two budgeted primitive bounds, and the
probability of a reached accumulator collision on the chosen chain. -/
theorem from_stage_openings : ∃ (rc sc : ℕ) (rt st : Polynomial ℕ),
    ∀ {a : ℕ → ℕ} (A : Run a) (attack : MachineProfile) (_ : attack.Admits a A)
      (base : Wire) (claim : Root a → Input) (_ : ∀ u, (claim u).1.seed = u.1)
      (_ : ∀ u, decodedStatement (PhysicalHistoryOutput.wire base) (claim u) (attackOutput A u))
      (depth : ℕ) (budget : Schedule) (ε : ℕ → ℚ) (_ : OneStage claim depth budget ε)
      (p : MachineProfile) (w : Polynomial ℕ)
      (_ : ∀ t, (source (claim t)).length ≤ w.eval ((rootEncoding a).encode t).length)
      (_ : TapeMachine p (rootEncoding a) raw (source ∘ claim)),
      let root := AdaptiveUpdateStage.boundedProfile p w rc rt
      let width := (Polynomial.X + 1 + rt * Polynomial.C rc).comp w
      let final := profileAfter budget sc st depth 0 root width
      ∃ ch : ExperimentChain claim depth,
        let E := PhysicalHistoryExtractor.run ch PhysicalHistoryOutput.output
        (PhysicalHistoryExtractor.profile ch (PhysicalHistoryOutput.profile final)).Admits (fun _ => privateWidth ch) E ∧
        ∀ δstate δacc δsis : ℚ,
          BoundedSuccess keyedStateBranchCollision
            (PhysicalHistoryMsis.reporterProfile ch (PhysicalHistoryHash.profile final) (attack.tape.eval 256)) δstate →
          PhysicalHistoryRecovery.accumulatorMass ch ≤ δacc →
          BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS)
            (PhysicalHistoryMsis.reporterProfile ch (PhysicalHistoryMsis.vectorProfile final) (attack.tape.eval 256)) δsis →
          advantage 32 (missingHistory (PhysicalHistoryOutput.wire base) depth) A E ≤
            (∑ j ∈ Finset.range depth, ε j) + δstate + δacc + δsis :=
  HistoryFromOpenings.extract

open Protocols.IVC PhysicalRecursiveStage PhysicalBitProgram AdaptiveChildStage HistoryChainExperiment
  KeyedAccumulatorBreak in
/-- For a supplied final-record machine, the three budgeted security premises are explicit
binders. The accumulator bound covers this chain's reached collisions. -/
theorem from_selected_chain {a : ℕ → ℕ} {claim : Root a → Input} {n : ℕ} (ch : ExperimentChain claim n) (A : Run a) (base : Wire) (setup : ∀ u, (claim u).1.seed = u.1)
    (decoded : ∀ u, decodedStatement (PhysicalHistoryOutput.wire base) (claim u) (attackOutput A u))
    {p : MachineProfile} (records : TapeMachine p ch.finalState.enc raw (bits ∘ ch.finalState.record))
    (limit : ℕ) (fits : a 256 ≤ limit) (δstate δacc δsis : ℚ)
    (poseidon : BoundedSuccess keyedStateBranchCollision
      (PhysicalHistoryMsis.reporterProfile ch (PhysicalHistoryHash.profile p) limit) δstate)
    (acc : PhysicalHistoryRecovery.accumulatorMass ch ≤ δacc)
    (sis : BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS)
      (PhysicalHistoryMsis.reporterProfile ch (PhysicalHistoryMsis.vectorProfile p) limit) δsis) :
    let E := PhysicalHistoryExtractor.run ch PhysicalHistoryOutput.output
    (PhysicalHistoryExtractor.profile ch (PhysicalHistoryOutput.profile p)).Admits (fun _ => privateWidth ch) E ∧
      advantage 32 (missingHistory (PhysicalHistoryOutput.wire base) n) A E ≤
        firstFailureSum ch (fun u => accepted n (claim u)) + (δstate + δacc + δsis) :=
  PhysicalHistoryRecovery.recovery ch A base setup decoded records limit fits δstate δacc δsis poseidon acc sis

end ProtogaLattice.Claims.HistoryExtraction
