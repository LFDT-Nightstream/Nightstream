import NightstreamFPrime.Export.BoundedDepth.IvcWalk
import NightstreamFPrime.Export.BoundedDepth.FinalVerifier

namespace NightstreamFPrime.Export.BoundedDepth.LightVisit

open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.HyperNova.Construction2
open NightstreamFPrime.Spec.HyperNova.Construction2.Paper
open NightstreamFPrime.Lifecycle
open NightstreamFPrime.Lifecycle.BoundedDepth
open StepRelation TerminalBridge IvcWalk

variable {logicalWidth : Nat}
  {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤ RingCarrierLayout.carrierWidth logicalWidth}
  {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
  (ajtai : PaperAlgebra.AjtaiKey (logicalWidth := logicalWidth) (publicFits := publicFits))
  (circuitKeys : Fin 2 → CircuitKey logicalWidth publicFits)
  {step : AppState → AppWitness → AppState}
  {cubeFits : RingCarrierLayout.carrierWidth logicalWidth ≤ 2 ^ cubeVariables}
  (exports : Exports relation ajtai circuitKeys step cubeFits)

def Light (visit : Visit logicalWidth publicFits) : Prop :=
  match visit.proof with
  | .bottom => True
  | .recursive payload => payload.pc = 1 ∧ (payload.running 1).2 = 0

theorem initial_light (setup : FinalVerifier.Setup .light logicalWidth publicFits)
    (statement : TerminalStatement AppState) (claims : FinalVerifier.Claims logicalWidth publicFits)
    (W : ℕ → F) (V : StrongReduction.Probe K CompressionFresh.oneShape) (checked : FinalVerifier.ModeChecks .light claims) :
    Light (initial (statement, setup.proofOf (statement, some (claims, W, V)))) := by
  exact ⟨checked.1, congrArg Prod.snd checked.2⟩

theorem step_light (keysShaped : ∀ key, (circuitKeys key).digest.length = 4)
    (visit : Visit logicalWidth publicFits) (light : Light visit)
    (relaxed : Relaxed ajtai circuitKeys visit) (safe : ¬ WalkCollision ajtai circuitKeys exports visit) :
    (∀ attempt, attemptOf ajtai circuitKeys exports visit = some attempt →
      attempt.link.fold.circuit = 0 ∧ attempt.link.fold.key = circuitKeys 0) ∧
    (∀ answer, Light (back ajtai circuitKeys exports visit answer)) := by
  rcases visit with ⟨statement, proof, bounds⟩
  cases proof with
  | bottom => exact ⟨by simp [attemptOf], by simp [back, Light]⟩
  | recursive payload =>
    obtain ⟨pc, empty⟩ := light
    rcases bridge_linked exports keysShaped statement payload relaxed.1 with ⟨holds, ends⟩ | collision
    · obtain ⟨_, _, _, _, base | recursive⟩ := (stepHolds_iff _ ajtai circuitKeys step _ _ _ _).mp holds
      · simp [attemptOf, back, base.1, Light, pc, empty]
      · obtain ⟨valid, pos, _, _, _, depth, kept⟩ := recursive
        rw [← circuitOf_selected valid] at depth kept
        have kind : Spec.HyperNova.Construction2.BoundedDepth.circuitStep (circuitOf payload.pc) = .light := by
          rw [pc]; rfl
        rw [kind] at depth
        have shaped := decode_shaped ajtai circuitKeys exports (circuitOf payload.pc)
          payload.freshWitness payload.running
        have zero : ((exports.last payload).output.runningNext 1).2 = 0 := by
          apply natWord_injective (shaped.nextDepth 1) (by decide)
          rw [← empty]
          exact ends.depths 1
        have prior : (exports.last payload).input.priorPc = 1 := by
          by_contra other
          have two : (exports.last payload).input.priorPc = 2 := by obtain ⟨_, _⟩ := valid; omega
          have selected : circuitOf (exports.last payload).input.priorPc = 1 := by rw [two]; rfl
          rw [selected] at depth
          simp [Folding.Schedule.nextDepth, zero] at depth
        have slot : circuitOf (exports.last payload).input.priorPc = 0 := by rw [prior]; rfl
        rw [slot] at kept
        have old : ((exports.last payload).input.running 1).2 = 0 := by
          rw [← kept 1 (by decide)]
          exact zero
        simp [attemptOf, foldOf, back, pos, Light, pc, prior, circuitOf, old]
    · exact (safe collision).elim

open NightstreamFPrime.Spec.HyperNova.ReverseStages

def attempts (visit : Visit logicalWidth publicFits) :
    List (Answer logicalWidth publicFits) → List (WalkAttempt logicalWidth publicFits)
  | [] => []
  | answer :: rest => (attemptOf ajtai circuitKeys exports visit).toList ++
      attempts (back ajtai circuitKeys exports visit answer) rest

private theorem attempts_none (visit : Visit logicalWidth publicFits)
    (noneFound : attemptOf ajtai circuitKeys exports visit = none)
    (answers : List (Answer logicalWidth publicFits)) :
    attempts ajtai circuitKeys exports visit answers = [] := by
  have sticky (answer : Answer logicalWidth publicFits) : back ajtai circuitKeys exports visit answer = visit := by
    rcases visit with ⟨statement, proof, bounds⟩
    cases proof with
    | bottom => rfl
    | recursive payload =>
      have no : ¬ 0 < (exports.last payload).input.iteration := by
        intro pos
        simp [attemptOf, pos] at noneFound
      simp [back, no]
  induction answers with
  | nil => rfl
  | cons a rest ih => simp [attempts, noneFound, sticky, ih]

theorem attempts_of_good_prefix (keysShaped : ∀ key, (circuitKeys key).digest.length = 4) :
    ∀ (answers : List (Answer logicalWidth publicFits)) (visit : Visit logicalWidth publicFits),
      Light visit → Relaxed ajtai circuitKeys visit →
      (∀ j < answers.length,
        ¬ WalkCollision ajtai circuitKeys exports
            (visitAfter (back ajtai circuitKeys exports) visit (answers.take j)) ∧
          ¬ StageFails (attemptOf ajtai circuitKeys exports) (back ajtai circuitKeys exports)
            (WalkSucceeds ajtai) (WalkExtracted ajtai) visit answers j) →
      let live := attempts ajtai circuitKeys exports visit answers
      live.length = min answers.length (visit.statement.iteration - 1) ∧
      ∀ a ∈ live, a.link.fold.circuit = 0 ∧ a.link.fold.key = circuitKeys 0
  | [], _, _, _, _ => by simp [attempts]
  | _ :: _, ⟨statement, .bottom, bounds⟩, _, relaxed, _ => by
    rw [attempts_none ajtai circuitKeys exports _ rfl]
    have zero : statement.iteration = 0 := relaxed.1
    simp [zero]
  | answer :: rest, ⟨statement, .recursive payload, bounds⟩, light, relaxed, good => by
    obtain ⟨safe, noFailure⟩ := good 0 (by simp)
    have extracts : ∀ attempt, attemptOf ajtai circuitKeys exports
        ⟨statement, .recursive payload, bounds⟩ = some attempt →
        WalkSucceeds ajtai attempt → WalkExtracted ajtai attempt answer :=
      fun attempt found succeeds => Classical.byContradiction fun fails =>
        noFailure ⟨attempt, answer, found, rfl, succeeds, fails⟩
    obtain ⟨_, _, _, count, base | ⟨pos, prior, statementEq⟩⟩ :=
      walk_step ajtai circuitKeys exports keysShaped statement payload bounds answer relaxed safe extracts
    · have no : ¬ 0 < (exports.last payload).input.iteration := by omega
      rw [attempts_none ajtai circuitKeys exports _ (by simp [attemptOf, no])]
      simp [← count, base.1]
    · obtain ⟨first, preserves⟩ := step_light ajtai circuitKeys exports keysShaped _ light relaxed safe
      obtain ⟨len, allLight⟩ := attempts_of_good_prefix keysShaped rest _ (preserves answer) prior fun j inside => by
        have next := good (j+1) (by simp; omega)
        rw [visitAfter_cons, stageFails_cons] at next
        exact next
      generalize found : attemptOf ajtai circuitKeys exports
        ⟨statement, .recursive payload, bounds⟩ = maybe at *
      cases maybe with
      | none => simp [attemptOf, pos] at found
      | some a =>
        have current := first a rfl
        simp only [attempts, found, Option.toList_some, List.singleton_append, List.length_cons,
          List.mem_cons]
        constructor
        · rw [len, statementEq]
          change min rest.length ((exports.last payload).input.iteration - 1) + 1 =
            min (rest.length + 1) (statement.iteration - 1)
          omega
        · intro other present
          rcases present with rfl | later
          · exact current
          · exact allLight _ later

end NightstreamFPrime.Export.BoundedDepth.LightVisit
