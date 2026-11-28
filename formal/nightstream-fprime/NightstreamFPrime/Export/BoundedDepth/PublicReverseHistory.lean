import NightstreamFPrime.Export.BoundedDepth.LightVisit
import NightstreamFPrime.Export.BoundedDepth.NebulaSecurity

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.PublicReverseHistory

open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.HyperNova.ReverseStages
open NightstreamFPrime.Lifecycle
open NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Lifecycle.Nebula.EndToEnd (MemoryStatement)
open StepRelation TerminalBridge IvcWalk NebulaSecurity

variable {w lw : Nat} {fits : ringDegree * PaperAlgebra.publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
  {relation : ProductionKey.LogicalRelation lw fits}
  (ajtai : PaperAlgebra.AjtaiKey (logicalWidth := lw) (publicFits := fits))
  (keys : Fin 2 → CircuitKey lw fits) {step : AppState → AppWitness → AppState}
  {cubeFits : RingCarrierLayout.carrierWidth lw ≤ 2 ^ cubeVariables}
  (exports : Exports relation ajtai keys step cubeFits)

def start (input : MemoryStatement w × IvcSecurity.Output lw fits) : Sample w lw fits :=
  (input.1, initial input.2, [])

def cursor (s : Sample w lw fits) : Visit lw fits :=
  visitAfter (back ajtai keys exports) s.2.1 s.2.2

def advance (s : Sample w lw fits) (answer : Answer lw fits) : Sample w lw fits :=
  (s.1, s.2.1, s.2.2 ++ [answer])

def skip (s : Sample w lw fits) : Sample w lw fits := advance s (0, 0)

noncomputable def lightAttempt (v : Visit lw fits) : Option (WalkAttempt lw fits) := by
  classical
  exact (attemptOf ajtai keys exports v).filter fun a => decide (a.link.fold.circuit = 0 ∧ a.link.fold.key = keys 0)

noncomputable def target (s : Sample w lw fits) := lightAttempt ajtai keys exports (cursor ajtai keys exports s)

theorem cursor_advance (s : Sample w lw fits) (answer : Answer lw fits) :
    cursor ajtai keys exports (advance s answer) = back ajtai keys exports (cursor ajtai keys exports s) answer := by
  simp [cursor, advance, visitAfter]

theorem no_attempt_stays (v : Visit lw fits) (answer : Answer lw fits)
    (inactive : attemptOf ajtai keys exports v = none) : back ajtai keys exports v answer = v := by
  rcases v with ⟨stmt, proof, bounds⟩
  cases proof with
  | bottom => rfl
  | recursive payload =>
    have zero : ¬ 0 < (exports.last payload).input.iteration := by
      intro pos
      simp [attemptOf, pos] at inactive
    simp [back, zero]

theorem lightAttempt_of_safe (keysShaped : ∀ k, (keys k).digest.length = 4)
    (v : Visit lw fits) (light : LightVisit.Light v) (relaxed : Relaxed ajtai keys v)
    (safe : ¬ WalkCollision ajtai keys exports v) :
    lightAttempt ajtai keys exports v = attemptOf ajtai keys exports v := by
  classical
  obtain ⟨allLight, _⟩ := LightVisit.step_light ajtai keys exports keysShaped v light relaxed safe
  unfold lightAttempt
  cases found : attemptOf ajtai keys exports v with
  | none => rfl
  | some a => simp [allLight a found]

private theorem back_preserves (keysShaped : ∀ k, (keys k).digest.length = 4)
    (v : Visit lw fits) (answer : Answer lw fits) (relaxed : Relaxed ajtai keys v)
    (safe : ¬ WalkCollision ajtai keys exports v)
    (extracts : ∀ a, attemptOf ajtai keys exports v = some a → WalkSucceeds ajtai a →
      WalkExtracted ajtai a answer) : Relaxed ajtai keys (back ajtai keys exports v answer) := by
  rcases v with ⟨stmt, proof, bounds⟩
  cases proof with
  | bottom => exact relaxed
  | recursive payload =>
    obtain ⟨_, _, _, _, base | recursive⟩ :=
      walk_step ajtai keys exports keysShaped stmt payload bounds answer relaxed safe extracts
    · simpa [back, base.1] using relaxed
    · exact recursive.2.1

private theorem failure_light (keysShaped : ∀ k, (keys k).digest.length = 4)
    (answers : List (Answer lw fits)) (v : Visit lw fits)
    (light : LightVisit.Light v) (relaxed : Relaxed ajtai keys v)
    (failed : Failure ajtai keys exports v answers) :
    ∃ j < answers.length, WalkCollision ajtai keys exports
        (visitAfter (back ajtai keys exports) v (answers.take j)) ∨
      StageFails (lightAttempt ajtai keys exports) (back ajtai keys exports)
        (WalkSucceeds ajtai) (WalkExtracted ajtai) v answers j := by
  classical
  induction answers generalizing v with
  | nil => simp [Failure] at failed
  | cons answer rest ih =>
    by_cases safe : WalkCollision ajtai keys exports v
    · exact ⟨0, by simp, Or.inl safe⟩
    have same := lightAttempt_of_safe ajtai keys exports keysShaped v light relaxed safe
    by_cases bad : StageFails (attemptOf ajtai keys exports) (back ajtai keys exports)
        (WalkSucceeds ajtai) (WalkExtracted ajtai) v (answer :: rest) 0
    · obtain ⟨a, z, ha, hz, ok, missed⟩ := bad
      exact ⟨0, by simp, Or.inr ⟨a, z, same.trans ha, hz, ok, missed⟩⟩
    have extracts : ∀ a, attemptOf ajtai keys exports v = some a → WalkSucceeds ajtai a →
        WalkExtracted ajtai a answer := by
      intro a found ok
      by_contra miss
      exact bad ⟨a, answer, found, rfl, ok, miss⟩
    obtain ⟨j, inside, h⟩ := failed
    cases j with
    | zero => exact False.elim (h.elim safe bad)
    | succ j =>
      rw [visitAfter_cons, stageFails_cons] at h
      have next := ih _ ((LightVisit.step_light ajtai keys exports keysShaped v light relaxed safe).2 answer)
        (back_preserves ajtai keys exports keysShaped v answer relaxed safe extracts)
        ⟨j, by simpa using inside, h⟩
      obtain ⟨i, hi, event⟩ := next
      refine ⟨i+1, by simpa using hi, ?_⟩
      rw [visitAfter_cons, stageFails_cons]
      exact event

def record (s : Sample w lw fits) (answer : Option (Answer lw fits)) : Sample w lw fits :=
  advance s (answer.getD (0, 0))

def Extends (s t : Sample w lw fits) : Prop := ∃ a, t = advance s a

theorem record_extends (s : Sample w lw fits) (answer : Option (Answer lw fits)) :
    Extends s (record s answer) := ⟨_, rfl⟩

structure Path (input : MemoryStatement w × IvcSecurity.Output lw fits) (s : Nat → Sample w lw fits) : Prop where
  origin : s 0 = start input
  next : ∀ j, Extends (s j) (s (j+1))

theorem Path.initial_data {input : MemoryStatement w × IvcSecurity.Output lw fits} {s : Nat → Sample w lw fits}
    (path : Path input s) (j : Nat) :
    (s j).1 = input.1 ∧ (s j).2.1 = initial input.2 ∧ (s j).2.2.length = j := by
  induction j with
  | zero => rw [path.origin]; exact ⟨rfl, rfl, rfl⟩
  | succ j ih =>
    obtain ⟨a, h⟩ := path.next j
    simp [h, advance, ih.1, ih.2.1, ih.2.2]

theorem Path.prefix {input : MemoryStatement w × IvcSecurity.Output lw fits} {s : Nat → Sample w lw fits}
    (path : Path input s) {j d : Nat} (le : j ≤ d) : (s d).2.2.take j = (s j).2.2 := by
  induction d with
  | zero => obtain rfl : j = 0 := by omega
            simp [path.origin, start]
  | succ d ih =>
    by_cases hj : j = d+1
    · subst j
      exact List.take_of_length_le (path.initial_data (d+1)).2.2.le
    · obtain ⟨answer, h⟩ := path.next d
      rw [h]
      change ((s d).2.2 ++ [answer]).take j = _
      rw [List.take_append_of_le_length (by have := (path.initial_data d).2.2; omega)]
      exact ih (by omega)

theorem Path.answer_at {input : MemoryStatement w × IvcSecurity.Output lw fits} {s : Nat → Sample w lw fits}
    (path : Path input s) {j d : Nat} (lt : j < d) {a : Answer lw fits} (got : (s d).2.2[j]? = some a) :
    s (j+1) = advance (s j) a := by
  obtain ⟨b, next⟩ := path.next j
  have pre := path.prefix (j := j+1) (d := d) lt
  have eq : ((s d).2.2.take (j+1))[j]? = some a := by
    rw [List.getElem?_take_of_lt (Nat.lt_succ_self j), got]
  rw [pre, next] at eq
  change ((s j).2.2 ++ [b])[j]? = some a at eq
  rw [List.getElem?_append_right (by rw [(path.initial_data j).2.2]), (path.initial_data j).2.2, Nat.sub_self] at eq
  have same : b = a := Option.some.inj eq
  exact same ▸ next

def StageLoss (s t : Sample w lw fits) : Prop :=
  ∃ a z, target ajtai keys exports s = some a ∧ t = advance s z ∧
    WalkSucceeds ajtai a ∧ ¬ WalkExtracted ajtai a z

theorem Path.failure_at {input : MemoryStatement w × IvcSecurity.Output lw fits} {s : Nat → Sample w lw fits}
    (path : Path input s) (keysShaped : ∀ k, (keys k).digest.length = 4)
    (light : LightVisit.Light (initial input.2)) (relaxed : Relaxed ajtai keys (initial input.2))
    {d : Nat} (failed : Failure ajtai keys exports (s d).2.1 (s d).2.2) :
    ∃ j < d, WalkCollision ajtai keys exports (cursor ajtai keys exports (s j)) ∨
      StageLoss ajtai keys exports (s j) (s (j+1)) := by
  have orig := (path.initial_data d).2.1
  obtain ⟨j, inside, hit⟩ := failure_light ajtai keys exports keysShaped _ _ (orig ▸ light) (orig ▸ relaxed) failed
  rw [(path.initial_data d).2.2] at inside
  have cur : visitAfter (back ajtai keys exports) (s d).2.1 ((s d).2.2.take j) = cursor ajtai keys exports (s j) := by
    rw [path.prefix inside.le, orig, cursor, (path.initial_data j).2.1]
  refine ⟨j, inside, hit.elim (fun collision => Or.inl (cur ▸ collision)) ?_⟩
  rintro ⟨a, z, active, got, ok, bad⟩
  rw [cur] at active
  exact Or.inr ⟨a, z, active, path.answer_at inside got, ok, bad⟩

def Fault (s : Nat → Sample w lw fits) (j : Nat) : Prop :=
  WalkCollision ajtai keys exports (cursor ajtai keys exports (s j)) ∨ StageLoss ajtai keys exports (s j) (s (j+1))

def Clear (s : Nat → Sample w lw fits) (j : Nat) : Prop :=
  ∀ k < j, ¬ Fault ajtai keys exports s k

def FirstFault (s : Nat → Sample w lw fits) (j : Nat) : Prop :=
  Clear ajtai keys exports s j ∧ Fault ajtai keys exports s j

theorem firstFault_unique (s : Nat → Sample w lw fits) {i j : Nat}
    (hi : FirstFault ajtai keys exports s i) (hj : FirstFault ajtai keys exports s j) : i = j := by
  exact le_antisymm (Nat.le_of_not_lt (fun h => hi.1 j h hj.2))
    (Nat.le_of_not_lt (fun h => hj.1 i h hi.2))

theorem firstFault_exists (s : Nat → Sample w lw fits) {d : Nat} (err : ∃ j < d, Fault ajtai keys exports s j) :
    ∃ j < d, FirstFault ajtai keys exports s j := by
  classical
  obtain ⟨i, hi, bad⟩ := err
  let someFault : ∃ j, Fault ajtai keys exports s j := ⟨i, bad⟩
  exact ⟨Nat.find someFault, (Nat.find_min' someFault bad).trans_lt hi,
    fun k hk => Nat.find_min someFault hk, Nat.find_spec someFault⟩

private theorem iteration_step (keysShaped : ∀ k, (keys k).digest.length = 4)
    (v : Visit lw fits) (relaxed : Relaxed ajtai keys v) (noCollision : ¬ WalkCollision ajtai keys exports v) :
    ((attemptOf ajtai keys exports v).isSome ↔ 1 < v.statement.iteration) ∧
      ∀ z, (back ajtai keys exports v z).statement.iteration - 1 = v.statement.iteration - 2 := by
  rcases v with ⟨stmt, proof, bounds⟩
  cases proof with
  | bottom =>
    have zero : stmt.iteration = 0 := relaxed.1
    simp [attemptOf, back, zero]
  | recursive payload =>
    rcases bridge_linked exports keysShaped stmt payload relaxed.1 with ⟨_, ends⟩ | collision
    · have it := ends.iteration
      by_cases pos : 0 < (exports.last payload).input.iteration
      · simp [attemptOf, back, pos]; omega
      · simp [attemptOf, back, pos]; omega
    · exact (noCollision collision).elim

theorem Path.clear_cursor {input : MemoryStatement w × IvcSecurity.Output lw fits} {s : Nat → Sample w lw fits}
    (path : Path input s) (keysShaped : ∀ k, (keys k).digest.length = 4)
    (light : LightVisit.Light (initial input.2)) (relaxed : Relaxed ajtai keys (initial input.2))
    (j : Nat) (clear : Clear ajtai keys exports s j) :
    let v := cursor ajtai keys exports (s j)
    LightVisit.Light v ∧ Relaxed ajtai keys v ∧ v.statement.iteration - 1 = input.2.1.iteration - 1 - j := by
  induction j with
  | zero => simpa [path.origin, cursor, start, visitAfter, initial] using And.intro light relaxed
  | succ j ih =>
    obtain ⟨oldLight, oldRelax, it⟩ := ih (fun k hk => clear k (Nat.lt_succ_of_lt hk))
    obtain ⟨z, next⟩ := path.next j
    have clean := not_or.mp (clear j (Nat.lt_succ_self _))
    have same := lightAttempt_of_safe ajtai keys exports keysShaped _ oldLight oldRelax clean.1
    have extracts : ∀ a, attemptOf ajtai keys exports (cursor ajtai keys exports (s j)) = some a →
        WalkSucceeds ajtai a → WalkExtracted ajtai a z := by
      intro a member ok
      by_contra miss
      exact clean.2 ⟨a, z, same.trans member, next, ok, miss⟩
    have decreased := (iteration_step ajtai keys exports keysShaped _ oldRelax clean.1).2 z
    dsimp only
    rw [next, cursor_advance]
    exact ⟨(LightVisit.step_light ajtai keys exports keysShaped _ oldLight oldRelax clean.1).2 z,
      back_preserves ajtai keys exports keysShaped _ z oldRelax clean.1 extracts, by omega⟩

theorem Path.target_on_clear {input : MemoryStatement w × IvcSecurity.Output lw fits} {s : Nat → Sample w lw fits}
    (path : Path input s) (keysShaped : ∀ k, (keys k).digest.length = 4)
    (light : LightVisit.Light (initial input.2)) (relaxed : Relaxed ajtai keys (initial input.2))
    (j : Nat) (clear : Clear ajtai keys exports s j)
    (safe : ¬ WalkCollision ajtai keys exports (cursor ajtai keys exports (s j))) :
    (target ajtai keys exports (s j)).isSome ↔ j < input.2.1.iteration - 1 := by
  obtain ⟨live, ok, it⟩ := path.clear_cursor ajtai keys exports keysShaped light relaxed j clear
  rw [target, lightAttempt_of_safe ajtai keys exports keysShaped _ live ok safe,
    (iteration_step ajtai keys exports keysShaped _ ok safe).1]
  omega

open NightstreamFPrime.Spec.Nebula
open NightstreamFPrime.Lifecycle.Nebula
open NightstreamFPrime.Lifecycle.Nebula.EndToEnd

variable {p : Plan} (app : PortApp p.toGeometry)

theorem checked_cover {input : MemoryStatement app.width × IvcSecurity.Output lw fits}
    {s : Nat → Sample app.width lw fits} (path : Path input s) (valid : p.Valid)
    (keysShaped : ∀ k, (keys k).digest.length = 4)
    (program : exports.program = MemoryApp.program p.toGeometry app)
    (control : AppState → AppWitness → Fin 2) (light : LightVisit.Light (initial input.2)) :
    let x := experiment app ajtai keys exports
    let d := p.sMax * p.n
    x.Bad app (Checked app ajtai keys (step := step) control) (s d) →
      (∃ j < d, WalkCollision ajtai keys exports (cursor ajtai keys exports (s j)) ∨
        StageLoss ajtai keys exports (s j) (s (j+1))) ∨
      x.StateLinkCollision app (s d) ∨ x.ChainCollision app (s d) ∨ x.Unbalanced app (s d) := by
  intro x d bad
  obtain ⟨⟨holds, bounds⟩, checks, untrue⟩ := bad
  have length := (path.initial_data d).2.2
  have width : (s d).2.1.statement.iteration ≤ p.sMax * p.n := checks.iteration_le
  have bad' : x.Bad app (Accepted app ajtai keys (step := step) control) (s d) :=
    ⟨⟨holds, bounds, length.symm ▸ width⟩, checks, untrue⟩
  have cover := bad_subset valid (stage1Extraction app ajtai keys exports keysShaped program control) bad'
  rcases cover with ((err | state) | chain) | eta
  · left
    rw [(path.initial_data d).2.1] at holds
    exact path.failure_at ajtai keys exports keysShaped light
      (initial_relaxed ajtai keys control input.2 holds) err
  · exact Or.inr (Or.inl state)
  · exact Or.inr (Or.inr (Or.inl chain))
  · exact Or.inr (Or.inr (Or.inr eta))

def FirstCollision (s : Nat → Sample w lw fits) (j : Nat) : Prop :=
  Clear ajtai keys exports s j ∧ WalkCollision ajtai keys exports (cursor ajtai keys exports (s j))

def FirstFoldLoss (input : IvcSecurity.Output lw fits) (s : Nat → Sample w lw fits) (j : Nat) : Prop :=
  Clear ajtai keys exports s j ∧ ¬ WalkCollision ajtai keys exports (cursor ajtai keys exports (s j)) ∧
    j < input.1.iteration - 1 ∧ StageLoss ajtai keys exports (s j) (s (j+1))

theorem checked_first {input : MemoryStatement app.width × IvcSecurity.Output lw fits}
    {s : Nat → Sample app.width lw fits} (path : Path input s) (valid : p.Valid)
    (keysShaped : ∀ k, (keys k).digest.length = 4)
    (program : exports.program = MemoryApp.program p.toGeometry app)
    (control : AppState → AppWitness → Fin 2) (light : LightVisit.Light (initial input.2)) :
    let x := experiment app ajtai keys exports
    let d := p.sMax * p.n
    x.Bad app (Checked app ajtai keys (step := step) control) (s d) →
      (∃ j < d, FirstCollision ajtai keys exports s j ∨ FirstFoldLoss ajtai keys exports input.2 s j) ∨
      (Clear ajtai keys exports s d ∧
        (x.StateLinkCollision app (s d) ∨ x.ChainCollision app (s d) ∨ x.Unbalanced app (s d))) := by
  intro x d bad
  classical
  by_cases failed : ∃ j < d, Fault ajtai keys exports s j
  · obtain ⟨j, h, first⟩ := firstFault_exists ajtai keys exports s failed
    refine Or.inl ⟨j, h, ?_⟩
    by_cases coll : WalkCollision ajtai keys exports (cursor ajtai keys exports (s j))
    · exact Or.inl ⟨first.1, coll⟩
    · have loss := first.2.resolve_left coll
      have accepted := bad.1.1
      rw [(path.initial_data d).2.1] at accepted
      have relax := initial_relaxed ajtai keys control input.2 accepted
      have active := path.target_on_clear ajtai keys exports keysShaped light relax j first.1 coll
      have witness := loss
      obtain ⟨a, z, found, _⟩ := witness
      exact Or.inr ⟨first.1, coll, active.mp (by simp [found]), loss⟩
  · have cover := checked_cover ajtai keys exports app path valid keysShaped program control light bad
    exact Or.inr ⟨fun j h hit => failed ⟨j, h, hit⟩, cover.resolve_left failed⟩

end NightstreamFPrime.Export.BoundedDepth.PublicReverseHistory
