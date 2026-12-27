import ProtogaLattice.Spec.IVC.Scheme.Construction2
import ProtogaLattice.Spec.Folding.TwoSlot.Schedule

/-!
# The two-slot IVC as an instance of Construction 2

Two circuits, light and refresh, fold into two accumulators. The scheme is one instance of
`Protocols.IVC.Scheme`, so Lemma 17 (`Proofs.IVC.Scheme.Lemma17`) applies to it unchanged.

* `Running`: the schedule and both accumulators. The state hash covers the running instance, so
  it binds both depths and the circuit that ran last.
* `Fresh`: a fresh instance with the kind of the circuit that produced it.
* `Shape`, `Shape.types`: the raw types and the scheme's `Types`. A fold proof is a light proof or
  a refresh proof, and a running witness is one accumulator witness per slot.
* `Folds`: the light and the refresh fold verifier on one accumulator. Each reads the kind of the
  fresh instance, which is the slot it folds into, and that slot's depth.
* `verify`: `NIFS.V`. It accepts when the fresh instance has the kind of the circuit that ran
  last, the proof has the kind that the schedule selects, the selected slot's depth is at most the
  cap, and the selected fold accepts on the selected slot. A refresh is accepted at depth `cap`
  alone. The result advances the schedule and replaces the selected slot.
* `Config`, `Config.scheme`: the cap, the key, the folds, the initial accumulator and the
  application, and their scheme. The scheme's fold count is not read: the schedule holds the
  depths.
* `Opens`, `relations`, `finalCheck`: both depths within the cap and each slot open, as the slot
  it is, at the bound of its depth, read from the hashed schedule, so the relation is the same at
  every run length. An accumulator opens per slot because each slot folds its own circuit.
* `Config.run`, `Reached`: folds accepted in a row, and the running instance after `i` steps of the
  augmented transition.
* `ScheduledRun`, `refreshCount`, `lightSteps`, `insertRests`: a run whose steps are valid for
  the kind of circuit the schedule gives them, the number of its refresh steps, the witnesses of
  its light steps, and a run with a rest put at every refresh step.
* `Prover`, `Prover.Correct`, `Prover.prove`: an honest prover from a complete fold of each kind and
  a complete circuit of each kind.
-/

namespace ProtogaLattice.Protocols.TwoSlot

open ProtogaLattice.Protocols.IVC

/-- The schedule and both accumulators. -/
structure Running (Acc : Type) where
  schedule : Schedule
  slots : Slots Acc
  deriving DecidableEq

/-- A fresh instance and the kind of the circuit that produced it. -/
structure Fresh (Inst : Type) where
  kind : CircuitKind
  inst : Inst
  deriving DecidableEq

/-- The kind of a fold proof: a light proof or a refresh proof. -/
def proofKind {L R : Type} : L ⊕ R → CircuitKind
  | .inl _ => .light
  | .inr _ => .refresh

variable {Acc : Type}

/-- The accumulator that the next fold replaces. -/
def Running.active (U : Running Acc) : Acc :=
  U.slots.get U.schedule.previous

/-- The running instance after a fold whose result is `acc`. -/
def Running.next (U : Running Acc) (cap : ℕ) (acc : Acc) : Running Acc :=
  ⟨U.schedule.advance cap, U.slots.replace U.schedule.previous acc⟩

/-- The raw types of a two-slot scheme. -/
structure Shape where
  (Key Digest State Witness Acc Inst LightProof RefreshProof AccWitness FreshWitness Break : Type)

/-- The scheme's types: a running instance holds the schedule and both accumulators, a fresh
instance carries its kind, a proof is a light or a refresh proof, and a running witness is one
accumulator witness per slot. -/
abbrev Shape.types (X : Shape) : Types where
  Key := X.Key
  Digest := X.Digest
  State := X.State
  Witness := X.Witness
  Running := Running X.Acc
  Fresh := Fresh X.Inst
  Proof := X.LightProof ⊕ X.RefreshProof
  RunningWitness := Slots X.AccWitness
  FreshWitness := X.FreshWitness
  Break := X.Break

variable {X : Shape}

/-- The fold verifier of each kind on one accumulator. Each reads the key, the kind of the fresh
instance, the depth of the slot it folds into, the accumulator, the fresh instance and its
proof. -/
structure Folds (X : Shape) where
  light : X.Key → CircuitKind → ℕ → X.Acc → X.Inst → X.LightProof → Option X.Acc
  refresh : X.Key → CircuitKind → ℕ → X.Acc → X.Inst → X.RefreshProof → Option X.Acc

/-- The fold verifier that the proof's kind selects. -/
def Folds.apply (folds : Folds X) (key : X.Key) (source : CircuitKind) (depth : ℕ) (acc : X.Acc)
    (inst : X.Inst) : X.LightProof ⊕ X.RefreshProof → Option X.Acc
  | .inl π => folds.light key source depth acc inst π
  | .inr π => folds.refresh key source depth acc inst π

/-- `NIFS.V` on both slots: the fresh instance has the kind of the circuit that ran last, the proof
has the kind that the schedule selects, the selected depth is at most `cap`, and the selected fold
accepts on the selected slot at its depth. -/
def verify (cap : ℕ) (folds : Folds X) (key : X.Key) (U : Running X.Acc) (u : Fresh X.Inst)
    (π : X.LightProof ⊕ X.RefreshProof) : Option (Running X.Acc) :=
  if u.kind = U.schedule.previous ∧ proofKind π = U.schedule.kind cap ∧
      U.schedule.activeDepth ≤ cap then
    (folds.apply key u.kind U.schedule.activeDepth U.active u.inst π).map (U.next cap)
  else none

/-- The cap, the key, the folds, the initial accumulator of both slots, the application as a step
and a validity check, the state hash, and what a fresh instance carries for the next step. -/
structure Config (X : Shape) where
  cap : ℕ
  key : X.Key
  folds : Folds X
  init : X.Acc
  step : X.State → X.Witness → X.State
  valid : X.State → X.Witness → Prop
  hash : HashInput X.types → X.Digest
  out : Fresh X.Inst → X.Digest
  decEq : DecidableEq (HashInput X.types)

/-- Both slots hold the initial accumulator at depth `0`, and the base step counts as light. -/
def Config.default (S : Config X) : Running X.Acc :=
  ⟨base, ⟨S.init, S.init⟩⟩

/-- The two-slot scheme as a scheme of Construction 2. -/
def Config.scheme (S : Config X) : Scheme X.types where
  key := S.key
  verify key _ U u π := verify S.cap S.folds key U u π
  default := S.default
  step := S.step
  valid := S.valid
  hash := S.hash
  out := S.out
  decEq := S.decEq

/-- How accumulators and fresh instances open: an accumulator of each slot at a norm bound, a fresh
instance of each kind, how a fresh witness reads as the augmented function's input and output, and
what breaks an assumption. -/
structure Opens (X : Shape) where
  acc : CircuitKind → ℕ → X.Acc → X.AccWitness → Prop
  fresh : CircuitKind → X.Inst → X.FreshWitness → Prop
  read : X.FreshWitness → Input X.types × Output X.types
  breaks : X.Break → Prop

/-- Both depths are within `cap`, and each slot opens at the bound of its depth. -/
def Opens.slots (O : Opens X) (cap : ℕ) (bound : ℕ → ℕ) (U : Running X.Acc)
    (W : Slots X.AccWitness) : Prop :=
  U.schedule.within cap ∧
    ∀ slot, O.acc slot (bound (U.schedule.depths.get slot)) (U.slots.get slot) (W.get slot)

/-- The relations with the extraction bound `γ` of a depth. The running relation reads the depths
from the schedule and ignores the fold count. -/
def relations (cap : ℕ) (γ : ℕ → ℕ) (O : Opens X) : Relations X.types where
  running _ U W := O.slots cap γ U W
  fresh u w := O.fresh u.kind u.inst w
  read := O.read
  breaks := O.breaks

/-- The final check on a witness in the clear, with the honest bound `limit` of a depth. -/
def finalCheck (cap : ℕ) (limit : ℕ → ℕ) (O : Opens X) (_ : ℕ) (U : Running X.Acc)
    (W : Slots X.AccWitness) : Prop :=
  O.slots cap limit U W

/-- The running instance after the folds of `transcript`, each accepted on the result of the one
before it. -/
def Config.run (S : Config X) :
    Running X.Acc → List (Fresh X.Inst × (X.LightProof ⊕ X.RefreshProof)) → Option (Running X.Acc)
  | U, [] => some U
  | U, f :: rest => (verify S.cap S.folds S.key U f.1 f.2).bind fun U' => S.run U' rest

/-- `Reached S i U`: `U` is the running instance after `i ≥ 1` steps of the augmented transition
from the base case. -/
inductive Reached (S : Config X) : ℕ → Running X.Acc → Prop
  | base {inp : Input X.types} {out : Output X.types} (first : inp.iteration = 0)
      (holds : S.scheme.Transition inp out) : Reached S 1 out.runningNext
  | step {i : ℕ} {inp : Input X.types} {out : Output X.types} (prior : Reached S i inp.running)
      (index : inp.iteration = i) (holds : S.scheme.Transition inp out) :
      Reached S (i + 1) out.runningNext

/-! ## Runs on the schedule -/

section Scheduled

variable {σ ω : Type}

/-- **A run on the schedule.** The steps `ws` from the state `z` are each valid for the kind of
the circuit that runs it, with `s` the schedule that the first of them writes: that kind is
`s.previous`, the state advances by `step` and the schedule by `Schedule.advance`. A whole run
starts at `base`, whose step is light. -/
def ScheduledRun (cap : ℕ) (valid : CircuitKind → σ → ω → Prop) (step : σ → ω → σ) :
    Schedule → σ → List ω → Prop
  | _, _, [] => True
  | s, z, w :: ws =>
    valid s.previous z w ∧ ScheduledRun cap valid step (s.advance cap) (step z w) ws

/-- **The refresh steps among the first `n` steps** of a run whose first step writes the
schedule `s`. Of a whole run it is `refreshCount cap base n`. -/
def refreshCount (cap : ℕ) : Schedule → ℕ → ℕ
  | _, 0 => 0
  | s, n + 1 => (if s.previous = .refresh then 1 else 0) + refreshCount cap (s.advance cap) n

/-- The witnesses of the light steps of a run whose first step writes the schedule `s`, in
order. -/
def lightSteps (cap : ℕ) : Schedule → List ω → List ω
  | _, [] => []
  | s, w :: ws =>
    if s.previous = .light then w :: lightSteps cap (s.advance cap) ws
    else lightSteps cap (s.advance cap) ws

/-- **A run with the rests that the schedule asks for.** Before each witness of `ws` it puts
`rest` of the state at every refresh step the schedule places there: none, one or two. A rest
keeps the state, so the witnesses of `ws` meet the states they met without the rests. Past two
refresh steps in a row the next step is light for a positive cap. -/
def insertRests (cap : ℕ) (step : σ → ω → σ) (rest : σ → ω) : Schedule → σ → List ω → List ω
  | _, _, [] => []
  | s, z, w :: ws =>
    if s.previous = .light then w :: insertRests cap step rest (s.advance cap) (step z w) ws
    else if (s.advance cap).previous = .light then
      rest z :: w :: insertRests cap step rest ((s.advance cap).advance cap) (step z w) ws
    else
      rest z :: rest z :: w ::
        insertRests cap step rest (((s.advance cap).advance cap).advance cap) (step z w) ws

end Scheduled

/-! ## The honest prover -/

/-- An honest prover's parts: the fold prover of each kind on one accumulator at its depth and its
witness, the witness of the initial accumulator, the instance and witness of each circuit for an
input and output of the augmented function, and the advice that the base step ignores. -/
structure Prover (X : Shape) where
  light : X.Key → CircuitKind → ℕ → X.Acc → X.AccWitness → X.Inst → X.FreshWitness →
    X.LightProof × X.Acc × X.AccWitness
  refresh : X.Key → CircuitKind → ℕ → X.Acc → X.AccWitness → X.Inst → X.FreshWitness →
    X.RefreshProof × X.Acc × X.AccWitness
  init : X.AccWitness
  write : CircuitKind → Input X.types → Output X.types → X.Inst × X.FreshWitness
  blank : Fresh X.Inst
  blankProof : X.LightProof ⊕ X.RefreshProof

/-- The prover's state after a step: `z_i`, `U_i` with its witnesses, and `u_i` with its witness. -/
structure ProverState (X : Shape) where
  zi : X.State
  running : Running X.Acc
  witness : Slots X.AccWitness
  fresh : Fresh X.Inst
  w : X.FreshWitness

namespace Prover

variable (H : Prover X) (S : Config X)

/-- The honest fold of `u_i` into the selected slot of `U_i`, of the kind that the schedule
selects: the proof, `U_{i+1}` and its witnesses. -/
def fold (ps : ProverState X) :
    (X.LightProof ⊕ X.RefreshProof) × Running X.Acc × Slots X.AccWitness :=
  let slot := ps.running.schedule.previous
  match ps.running.schedule.kind S.cap with
  | .light =>
    let r := H.light S.key ps.fresh.kind ps.running.schedule.activeDepth ps.running.active
      (ps.witness.get slot) ps.fresh.inst ps.w
    (.inl r.1, ps.running.next S.cap r.2.1, ps.witness.replace slot r.2.2)
  | .refresh =>
    let r := H.refresh S.key ps.fresh.kind ps.running.schedule.activeDepth ps.running.active
      (ps.witness.get slot) ps.fresh.inst ps.w
    (.inr r.1, ps.running.next S.cap r.2.1, ps.witness.replace slot r.2.2)

/-- Step `0` from `z_0`: no fold, `U_1` is the default, and the light circuit writes `u_1`. -/
def first (z0 : X.State) (ω : X.Witness) : ProverState X :=
  let zn := S.step z0 ω
  let x := H.write .light ⟨S.key, 0, z0, z0, S.default, H.blank, ω, H.blankProof⟩
    ⟨zn, S.default, S.hash ⟨S.key, 1, z0, zn, S.default⟩⟩
  ⟨zn, S.default, ⟨H.init, H.init⟩, ⟨.light, x.1⟩, x.2⟩

/-- Step `i ≥ 1`: fold `u_i` into `U_i`, and the circuit that the schedule selects writes
`u_{i+1}`. -/
def advance (z0 : X.State) (i : ℕ) (ps : ProverState X) (ω : X.Witness) : ProverState X :=
  let f := H.fold S ps
  let zn := S.step ps.zi ω
  let kind := ps.running.schedule.kind S.cap
  let x := H.write kind ⟨S.key, i, z0, ps.zi, ps.running, ps.fresh, ω, f.1⟩
    ⟨zn, f.2.1, S.hash ⟨S.key, i + 1, z0, zn, f.2.1⟩⟩
  ⟨zn, f.2.1, f.2.2, ⟨kind, x.1⟩, x.2⟩

/-- The steps `i, i + 1, …` on the witnesses in turn. -/
def steps (z0 : X.State) : ℕ → ProverState X → List X.Witness → ProverState X
  | _, ps, [] => ps
  | i, ps, ω :: ωs => steps z0 (i + 1) (H.advance S z0 i ps ω) ωs

/-- The final proof of a run: none for no steps, and otherwise `U_n`, `u_n`, the last fold's proof
and the witnesses of `U_{n+1}`. -/
def prove (z0 : X.State) : List X.Witness → Option (FinalProof X.types (Slots X.AccWitness))
  | [] => none
  | ω :: ωs =>
    let ps := H.steps S z0 1 (H.first S z0 ω) ωs
    some ⟨ps.running, ps.fresh, (H.fold S ps).1, (H.fold S ps).2.2⟩

/-- The prover's parts are complete below `steps` iterations at the honest bound `limit` of a
depth: the initial accumulator opens in each slot at depth `0`; a light fold below the cap is
accepted and its result opens in the same slot one depth up; a refresh fold at the cap is accepted
and its result opens in the same slot at depth `0`; and each circuit's instance and witness for an
input and output of the augmented transition that it serves, the base step or a step whose fold
the schedule selects with that circuit's kind, open and carry the output. -/
structure Correct (limit : ℕ → ℕ) (O : Opens X) (steps : ℕ) : Prop where
  init : ∀ kind, O.acc kind (limit 0) S.init H.init
  light : ∀ kind a W x w d, d < S.cap → O.acc kind (limit d) a W → O.fresh kind x w →
    S.folds.light S.key kind d a x (H.light S.key kind d a W x w).1 =
        some (H.light S.key kind d a W x w).2.1 ∧
      O.acc kind (limit (d + 1)) (H.light S.key kind d a W x w).2.1
        (H.light S.key kind d a W x w).2.2
  refresh : ∀ kind a W x w, O.acc kind (limit S.cap) a W → O.fresh kind x w →
    S.folds.refresh S.key kind S.cap a x (H.refresh S.key kind S.cap a W x w).1 =
        some (H.refresh S.key kind S.cap a W x w).2.1 ∧
      O.acc kind (limit 0) (H.refresh S.key kind S.cap a W x w).2.1
        (H.refresh S.key kind S.cap a W x w).2.2
  write : ∀ kind inp out, S.scheme.Transition inp out → inp.iteration < steps →
    (inp.iteration = 0 ∨ inp.running.schedule.kind S.cap = kind) →
    O.fresh kind (H.write kind inp out).1 (H.write kind inp out).2 ∧
      S.out ⟨kind, (H.write kind inp out).1⟩ = out.x

end Prover

end ProtogaLattice.Protocols.TwoSlot
