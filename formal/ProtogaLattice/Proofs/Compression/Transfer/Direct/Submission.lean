import ProtogaLattice.Proofs.Compression.Transfer.Direct.Preliminary

/-! # One shared opening across the lanes of the submitted statements -/

namespace ProtogaLattice.Exec.IVC.Lane.TableRead

open Circuit CompressedArgument CompressedVerifiedFile CompressedOneStepLoss Compression.Game
  ReplayWork BatchHistory Protocols.IVC AdaptiveFoldGame RegisteredLayout
open scoped Classical BigOperators
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] v1LaneIVC Duplex.hash LaneIVC.pp deriveKey ScheduledFile.pinnedSeed
  CompressedTranscript.key30Bytes AkitaRegisteredCubic.verify RegisteredReplay.verify chance
set_option maxRecDepth 4096

variable {e k : ℕ} (h8 : 4+4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span) (key : CompressedTranscript.Key) (budget : ℕ)

local notation "seed" => ScheduledFile.pinnedSeed
local notation "lanes" => v1Runs h8 seed B spans
local notation "cfg" => (setup h8 B spans)
local notation "data" => (inputs h8 B spans)

def falseExecution (input : Option (Submission k)) : Prop :=
  ∃ s, input = some s ∧
    ∃ f, RegisteredReplay.verify s.statements data key budget s.file = some f ∧
      ∃ c, ¬ (registry h8 B spans s.statements key budget).HasHistory c

theorem lane_limit {input : Option (Submission k)} (bad : falseExecution h8 B spans key budget input) :
    k ≤ 32 := by
  obtain ⟨s,_,f,accepted,_⟩ := bad
  exact (accepted_parameters h8 B spans s.statements key budget accepted).2.2

variable (source : ClaimSource k) (A : Solver) (H : ℕ) (X : Readback A)

noncomputable def result (t : X.Tape) : Result lanes :=
  (A.cut H source.read t.1).bind fun s =>
    (RegisteredReplay.verify s.statements data key budget s.file).map fun f =>
      some ((registry h8 B spans s.statements key budget).outcome f (witness A X t))

local notation "out" => result h8 B spans key budget source A H X

theorem pre (c : Fin k) (t : X.Tape) (o : Outcome lanes) (accepted : out t = some (some o)) :
    (o.1 c).Pre := by
  obtain ⟨s,_,next⟩ := Option.bind_eq_some_iff.mp accepted
  obtain ⟨f,ok,eq⟩ := Option.map_eq_some_iff.mp next
  cases Option.some.inj eq
  exact registry_pre h8 B spans s.statements key budget
    (accepted_file h8 B spans s.statements key budget ok) c

def replayLoss (t : X.Tape) : Prop :=
  ∃ p, preliminary h8 B spans key budget source A H X t p ∧ p.hit

theorem split_submission (t : X.Tape)
    (bad : falseExecution h8 B spans key budget (A.cut H source.read t.1)) :
    (∃ c, FalseHistory c (out t) ∧ allClear h8 seed B spans cfg (out t)) ∨
      replayLoss h8 B spans key budget source A H X t ∨
      wrongEvaluation h8 B spans key budget source A H X t := by
  obtain ⟨s,keep,f,ok,c,fails⟩ := bad
  let K := registry h8 B spans s.statements key budget
  let W := witness A X t
  let V := inverse A X t
  have read := accepted_file h8 B spans s.statements key budget ok
  obtain ⟨bytes,verified,eq⟩ := submitted h8 B spans s.statements key budget read
  rw [readOctets_seedBits,Option.bind_some] at bytes
  by_cases opened : K.OpeningsAgree f W V
  case neg => exact Or.inr (Or.inr ⟨s,keep,f,bytes,verified,fun hit => opened ((eq W V).mp hit)⟩)
  by_cases clean : K.ReplayOutside f W V
  case neg =>
    have missed := mt (outside_iff K f W V).mpr clean
    push Not at missed
    obtain ⟨p,seen,hit⟩ := missed
    unfold RegisteredReplay.verify at ok
    exact Or.inr (Or.inl ⟨p,⟨s,keep,f,(Option.filter_eq_some_iff.mp ok).1,
      (eq W V).mpr opened,seen⟩,hit⟩)
  have returned : out t = some (some (K.outcome f W)) := by
    rw [result,keep,Option.bind_some,ok]
    rfl
  refine Or.inl ⟨c,⟨K.outcome f W,returned,fails⟩,?_⟩
  rw [returned]
  rintro _ eq o ho
  cases eq
  cases ho
  exact registry_clear h8 B spans s.statements key budget read opened clean

theorem joint {b : Fin k → ℝ} (lanesBound : ∀ c, chance (fun t => FalseHistory c (out t) ∧
    allClear h8 seed B spans cfg (out t)) ≤ b c) :
    chance (fun r => falseExecution h8 B spans key budget (A.cut H source.read r)) ≤
      (∑ c, b c) + chance (replayLoss h8 B spans key budget source A H X) +
        chance (wrongEvaluation h8 B spans key budget source A H X) := by
  rw [← first_marginal (Δ := X.solver.Coins)]
  exact (chance_le_three _ _ _ _ (split_submission h8 B spans key budget source A H X)).trans
    (add_le_add (add_le_add ((BatchHistory.union _).trans
      (Finset.sum_le_sum fun c _ => lanesBound c)) le_rfl) le_rfl)

end ProtogaLattice.Exec.IVC.Lane.TableRead
