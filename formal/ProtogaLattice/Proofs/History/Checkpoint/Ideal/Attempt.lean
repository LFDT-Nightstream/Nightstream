import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Pair

/-! # Deciding when two checked byte executions supply a certificate -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryFoldCollision
  HistoryAdaptiveFork.ChosenFile HistoryCheckpointBytes HistoryAddressResume HistoryByteSubmission
  ChallengeWords FinalResponse
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "C" => Params.nega64ChallengeSet.C

open _root_.OracleComp _root_.OracleSpec

variable {a : Application} {seed : List UInt8} (A : Prover a seed) (H G : Environment)

noncomputable def result := evalWithAnswerFn (answer H.bytes) (HistoryJointOracle.checked a seed (byteRun H A))

noncomputable def attempt : Option (Fork a seed A) :=
  (result A H).bind fun r =>
  (result A G).bind fun u =>
  let x : Runs (Submission a seed) := ⟨H,G,r,u⟩
  if h : Valid A x then some ⟨x,h⟩ else none

theorem attempt_iff (x : Fork a seed A) :
    attempt A H G = some x ↔ x.val.original = H ∧ x.val.replay = G := by
  constructor
  · unfold attempt
    cases result A H <;> simp only [Option.bind_none,Option.bind_some,reduceCtorEq,false_implies]
    cases result A G <;> simp only [Option.bind_none,Option.bind_some,reduceCtorEq,false_implies]
    split
    · rintro h
      cases Option.some.inj h
      exact ⟨rfl,rfl⟩
    · simp
  · rintro ⟨rfl,rfl⟩
    have first : result A x.val.original = some x.val.first := x.property.accepted
    have second : result A x.val.replay = some x.val.second := x.property.repeated
    simp only [attempt,first,second,Option.bind_some]
    rw [dite_eq_left (show Valid A _ from x.property)]

variable (s : Statement seed)

noncomputable def project (x : Fork a seed A) : Option (Certificate seed s) :=
  if eq : input x = s then
    if clean : ¬ DigestCollision x then some (eq ▸ certificate x clean) else none
  else none

noncomputable def trial := (attempt A H G).bind (project A s)

def Selected : Prop :=
  ∃ r, result A H = some r ∧ statement a seed r.1 = s

theorem project_iff (x : Fork a seed A) :
    (project A s x).isSome = true ↔ input x = s ∧ ¬ DigestCollision x := by
  unfold project
  split
  · split <;> simp_all
  · simp_all

theorem available :
    (trial A H G s).isSome = true ↔ ∃ x, attempt A H G = some x ∧ input x = s ∧ ¬ DigestCollision x := by
  unfold trial
  cases h : attempt A H G with
  | none => simp
  | some x => simp [project_iff]

theorem supplied (y : Certificate seed s) (ok : trial A H G s = some y) :
    ∃ x : Fork a seed A, x.val.original = H ∧ x.val.replay = G ∧
      ∃ (clean : ¬ DigestCollision x) (eq : input x = s), eq ▸ certificate x clean = y := by
  obtain ⟨x,hit,yes⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨left,right⟩ := (attempt_iff A H G x).mp hit
  refine ⟨x,left,right,?_⟩
  unfold project at yes
  split at yes
  next eq =>
    split at yes
    next clean => exact ⟨clean,eq,Option.some.inj yes⟩
    next => contradiction
  next => contradiction

theorem selected (x : Fork a seed A) (hit : attempt A H G = some x) :
    Selected A H s ↔ input x = s := by
  obtain ⟨rfl,_⟩ := (attempt_iff A H G x).mp hit
  have first : result A x.val.original = some x.val.first := x.property.accepted
  simp only [Selected,first,Option.some.injEq,input,exists_eq_left']

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
