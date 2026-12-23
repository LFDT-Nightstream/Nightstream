import ProtogaLattice.Proofs.Folding.TwoSlot.Coverage
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlot

/-!
# The two-slot scheme's verifier on frames enforces the deterministic schedule

A frame is the public part of one fold that the two-slot scheme's `NIFS.V` accepts, and a terminal
state is the public part of a running instance.

* `View`: how the scheme's data projects to blocks: the commitment of an accumulator and of a fresh
  instance, the challenge of a fold and the coins of a refresh proof.
* `View.frame`: the frame of the fold of `u` into `U` with proof `π` and result `U'`. Its source is
  `u`'s kind, its mode is light for a light proof and refresh with the proof's coins otherwise, and
  it carries the fold's challenge, `u`'s commitment and the commitment of the replaced slot of `U'`.
* `View.terminal`: the schedule of a running instance and the commitments of both slots.
* `Chained`: frames of folds that `NIFS.V` accepts in a row.
* `Opened`: frames, a terminal state and the two terminal slot witnesses pass when the frames are
  those of folds accepted in a row from the default running instance, the terminal state is the
  result's, and the final check accepts the result with those witnesses. The witnesses are checked,
  not asserted to exist.
* `schemeVerifier`: the `Verifier` whose verdict says that some witnesses pass `Opened`. The
  verdict's type has no witness argument, so this form is existential over the terminal openings.
* `Opened.scheduled`, `scheme_schedule_enforced`: both forms accept only claims on the
  deterministic schedule, so `two_slot_schedule_enforced` holds for `schemeVerifier`.
-/

namespace ProtogaLattice.Exec.TwoSlot.Coverage

open ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec ProtogaLattice.Params

variable {X : Shape} {κ m : ℕ}

/-- The public part of the scheme's data, as blocks of the reader. -/
structure View (X : Shape) (κ : ℕ) where
  commitment : X.Acc → Block κ
  fresh : X.Inst → Block κ
  challenge : Running X.Acc → Fresh X.Inst → X.LightProof ⊕ X.RefreshProof → Word
  coins : X.RefreshProof → Block 10

namespace View

variable (V : View X κ)

/-- A light proof's mode is light, and a refresh proof's mode is refresh with its coins. -/
def mode : X.LightProof ⊕ X.RefreshProof → Mode
  | .inl _ => .light
  | .inr π => .refresh (V.coins π)

theorem mode_kind (π : X.LightProof ⊕ X.RefreshProof) : (V.mode π).kind = proofKind π := by
  cases π <;> rfl

/-- The frame of the fold of `u` into `U` with proof `π` and result `U'`. -/
def frame (U : Running X.Acc) (u : Fresh X.Inst) (π : X.LightProof ⊕ X.RefreshProof)
    (U' : Running X.Acc) : Frame κ :=
  ⟨u.kind, V.mode π, V.challenge U u π, V.fresh u.inst,
    V.commitment (U'.slots.get U.schedule.previous)⟩

/-- The terminal state of a running instance. -/
def terminal (U : Running X.Acc) : Terminal κ :=
  ⟨U.schedule, V.commitment U.slots.light, V.commitment U.slots.refresh⟩

end View

/-- `Chained S V U frames U'`: `frames` are the frames of folds that `NIFS.V` accepts in a row from
`U`, the last with result `U'`. -/
inductive Chained (S : Config X) (V : View X κ) :
    Running X.Acc → List (Frame κ) → Running X.Acc → Prop
  | done (U : Running X.Acc) : Chained S V U [] U
  | more {U U' last : Running X.Acc} {u : Fresh X.Inst} {π : X.LightProof ⊕ X.RefreshProof}
      {frames : List (Frame κ)} (accepted : verify S.cap S.folds S.key U u π = some U')
      (rest : Chained S V U' frames last) : Chained S V U (V.frame U u π U' :: frames) last

/-- `Opened S V limit O frames last W`: the frames are those of folds accepted in a row from the
default running instance, the terminal state is the result's, and the final check accepts the
result with the two slot witnesses `W` at the honest bounds. The witnesses are an argument that is
checked, as the scheme's `Accepts` runs its decider on the witness that `FinalProof` carries. The
running instance behind the terminal state is not public and is quantified. -/
def Opened (S : Config X) (V : View X κ) (limit : ℕ → ℕ) (O : Opens X) (frames : List (Frame κ))
    (last : Terminal κ) (W : Slots X.AccWitness) : Prop :=
  ∃ U, Chained S V S.default frames U ∧ last = V.terminal U ∧
    finalCheck S.cap limit O frames.length U W

/-- The verifier on frames of the two-slot scheme that the seed selects. `Verifier.accepts` has no
argument for the terminal witnesses, so this verdict says that some witnesses pass `Opened`. It is
existential over the terminal openings: it does not hand an extractor the openings, and a bound
that starts from them must take `Opened` with its witnesses instead. -/
def schemeVerifier (key : List UInt8 → Key κ m) (S : List UInt8 → Config X) (V : View X κ)
    (limit : ℕ → ℕ) (O : Opens X) : Verifier κ m :=
  ⟨key, fun seed frames last => ∃ W, Opened (S seed) V limit O frames last W⟩

/-- Chained frames follow the schedule from their first running instance, and advance it once per
frame. -/
theorem Chained.scheduled {S : Config X} {V : View X κ} {U U' : Running X.Acc}
    {frames : List (Frame κ)} (h : Chained S V U frames U') :
    Scheduled S.cap U.schedule frames ∧
      ∀ n, U.schedule = afterFolds S.cap n → U'.schedule = afterFolds S.cap (n + frames.length) := by
  induction h with
  | done U => exact ⟨trivial, fun n start => by simpa using start⟩
  | @more U U' last u π frames accepted rest ih =>
    obtain ⟨source, kind, -⟩ := (verify_eq_some_iff ..).mp accepted
    have moved := verify_schedule accepted
    refine ⟨⟨source, (V.mode_kind π).trans kind, moved ▸ ih.1⟩, fun n start => ?_⟩
    rw [ih.2 (n + 1) (by rw [moved, start]; rfl), List.length_cons]
    congr 1
    omega

/-- Frames and a terminal state that pass with checked terminal witnesses are on the deterministic
schedule of the cap, and the terminal depths are within it. -/
theorem Opened.scheduled {S : Config X} {V : View X κ} {limit : ℕ → ℕ} {O : Opens X}
    {frames : List (Frame κ)} {last : Terminal κ} {W : Slots X.AccWitness}
    (h : Opened S V limit O frames last W) :
    OnSchedule S.cap frames last ∧ last.schedule.within S.cap := by
  obtain ⟨U, chained, rfl, final⟩ := h
  obtain ⟨scheduled, schedule⟩ := chained.scheduled
  exact ⟨⟨scheduled, show U.schedule = _ by simpa using schedule 0 rfl⟩, final.1⟩

/-- The two-slot scheme's verifier on frames accepts only claims on the deterministic schedule of
its cap. -/
theorem scheme_schedule_enforced (key : List UInt8 → Key κ m) (S : List UInt8 → Config X)
    (V : View X κ) (limit : ℕ → ℕ) (O : Opens X) (cap : ℕ) (fixed : ∀ seed, (S seed).cap = cap) :
    two_slot_schedule_enforced (schemeVerifier key S V limit O) cap := by
  rintro seed frames last ⟨W, opened⟩
  exact fixed seed ▸ opened.scheduled.1

end ProtogaLattice.Exec.TwoSlot.Coverage
