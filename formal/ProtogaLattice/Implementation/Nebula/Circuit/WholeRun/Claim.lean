import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.CloseRun
import ProtogaLattice.Proofs.IVC.Scheme.Paired

/-!
# DR-037's claim check on a step run and its one-step close

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 2, unit R2. A whole-run
memory proof is two IVC claims: the step run of `K` IVC steps of `n` Nebula steps each, and the
close run of one step on its own lane. The verifier checks the two public statements against the
memory claim (initial and final application words, final timestamp and memory root) and the plan,
as Rust's verifier does, and the two extractions then attest an execution of `K · n` steps.

* `RunClaim`, `RunClaim.statement`: the memory claim and the model's statement it attests.
* `RunStatement`, `RunStatement.ofClaim`: an IVC claim's public statement, its steps and endpoints.
* `RunChecks`: the claim check. `1 ≤ K`, `K · n ≤ S_max · N`; the step run starts at the run state
  digest of the initial words and the start carry; the close has one step, starts where the step
  run ends, and ends at the claim digest of the final words, timestamp, root and the plan's
  `D_init`.
* `closeLane`, `closeRelations`: v1's IVC on the close block's cells, the ones the emitter writes.
* `RunOutcome`, `RunHistories`: what a step run's witnesses and the close's witness give, an
  execution of the claimed program or one of the run's and the close's failures.
* `RunChecks.sound`: histories valid for two checked claims give `RunHistories`.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory ProtogaLattice.Protocols.IVC
open Circuit
open Fin.CommRing

attribute [local instance] fact_nonSquare_v1

local notation "Q" => fieldModulus

/-- A whole-run memory claim on an application of width `w`: its initial and final application
words, final timestamp and final memory root. -/
structure RunClaim (w : ℕ) where
  initial : Fin w → F
  final : Fin w → F
  finalTs : F
  finalRoot : Digest

/-- The model's statement that a claim attests for `steps` Nebula steps. -/
def RunClaim.statement {w : ℕ} (m : RunClaim w) (steps : ℕ) :
    Protocols.Memory.WholeRun.Statement (Fin w → F) Digest :=
  ⟨steps, m.initial, m.final, m.finalTs.val, m.finalRoot⟩

/-- An IVC claim's public statement: its steps and endpoint states. -/
structure RunStatement (St : Type) where
  steps : ℕ
  z0 : St
  zn : St

/-- The public statement of a claim. -/
def RunStatement.ofClaim {T : Types} {P : Type} (c : Claim T P) : RunStatement T.State :=
  ⟨c.steps, c.z0, c.zn⟩

/-- DR-037's claim check on the step run's statement `step`, the close's statement `close` and the
memory claim `m`, with `n` Nebula steps an IVC step. -/
structure RunChecks (plan : Plan) {w : ℕ} (n : ℕ) (step close : RunStatement (Fin 4 → F))
    (m : RunClaim w) : Prop where
  steps : 1 ≤ step.steps ∧ step.steps * n ≤ plan.sMax * plan.n
  start : List.ofFn step.z0 = runStateWords (List.ofFn m.initial)
    (List.ofFn (runVector (Protocols.Memory.WholeRun.startCarry (context plan))))
  oneClose : close.steps = 1
  link : close.z0 = step.zn
  claim : List.ofFn close.zn =
    claimWords (List.ofFn m.final) m.finalTs m.finalRoot (context plan).initRoot

variable (plan : Plan) (app : PortApp plan.toGeometry)

/-- The close's lane: v1's IVC on the close block's cells. -/
def closeLane {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (spans : List Span) :
    Exec.IVC.LaneIVC Q 2 64 64 17 6 19 ℓz 4 3 1 :=
  Exec.IVC.v1LaneIVC h8 seed (Block.ofCells (MemoryApp.blockCells (CloseBlock.block plan.toGeometry app)))
    spans

/-- The close lane's relations. -/
def closeRelations {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (spans : List Span) :
    Relations (closeLane plan app h8 seed spans).types :=
  Exec.IVC.v1LaneRelations h8 seed
    (Block.ofCells (MemoryApp.blockCells (CloseBlock.block plan.toGeometry app))) spans

variable {plan app} {Wit : Type}
  (model : Application plan.toGeometry (Fin app.width → F)) (n : ℕ)
  (read : Wit → Protocols.Memory.WholeRun.RunStep (Fin app.width → F) (Fin 23 → F) Digest)

/-- What the step run's witnesses `ws` and the close's witness `ω` give for the claim `m`: an
execution of the program from the initial to the final words in `|ws| · n` steps to the final
timestamp and root; or two of the run's chain inputs collide; or its challenge passes the product
test with unbalanced multisets; or a state digest collides along the run; or the close's state or
claim digest collides. -/
def RunOutcome (m : RunClaim app.width) (ws : List Wit)
    (ω : Fin (4 + (CloseBlock.block plan.toGeometry app).k) → F) : Prop :=
  (∃ proposal, Protocols.Memory.WholeRun.proposalOf read ws = some proposal ∧
    (Protocols.Memory.WholeRun.Attests (context plan) model (m.statement (ws.length * n))
        (Protocols.Memory.WholeRun.runOf read ws) ∨
      Protocols.Memory.WholeRun.RunCollision (context plan)
        (Protocols.Memory.WholeRun.view proposal (Protocols.Memory.WholeRun.runOf read ws)
          (CloseBlock.scanOf plan.toGeometry (CloseBlock.view plan.toGeometry app ω))) ∨
      Protocols.Memory.WholeRun.BadChallenge (context plan)
        (Protocols.Memory.WholeRun.view proposal (Protocols.Memory.WholeRun.runOf read ws)
          (CloseBlock.scanOf plan.toGeometry (CloseBlock.view plan.toGeometry app ω))))) ∨
    Protocols.Memory.WholeRun.LinkCollision read (RunBlock.blockBinding plan.toGeometry app)
      (m.initial, runVector (Protocols.Memory.WholeRun.startCarry (context plan))) ws ∨
    CloseBlock.CloseCollision plan app ω m.final m.finalTs m.finalRoot
      (Protocols.Memory.WholeRun.wordsAfter read
        (m.initial, runVector (Protocols.Memory.WholeRun.startCarry (context plan))) ws)

/-- What two histories give for the claim `m`: the close's history is one witness, and with the
step run's history it gives `RunOutcome`. -/
def RunHistories {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (spans : List Span)
    (m : RunClaim app.width) (ws : List Wit)
    (ws' : List (closeLane plan app h8 seed spans).types.Witness) : Prop :=
  ∃ ω, ws' = [ω] ∧ RunOutcome model n read m ws ω

theorem ofFn_eq_digest {initial : Fin app.width → F} {z : Fin 4 → F}
    (start : List.ofFn z = runStateWords (List.ofFn initial)
      (List.ofFn (runVector (Protocols.Memory.WholeRun.startCarry (context plan))))) :
    z = (RunBlock.blockBinding plan.toGeometry app).digest initial
      (runVector (Protocols.Memory.WholeRun.startCarry (context plan))) := by
  funext j
  change z j = (runStateWords _ _).getD j.val 0
  rw [← start]
  fin_cases j <;> rfl

variable {model n read}

/-- DR-037's claim check is sound: on a valid plan whose geometry fits the field, with a step relation
that refines the whole-run step with `n ≥ 1` calls a witness from the start carry, with room for
`S_max · N` calls, a step run's history valid for the step claim and a close history valid for the
close claim, two claims that pass the claim check for `m`, give `RunHistories`. -/
theorem RunChecks.sound {ℓz ℓz' : ℕ} {h8 : 4 + 4 < 2 ^ ℓz} {seed : List UInt8} {B : Block Q 4}
    {spans : List Span} {R : Relations (Exec.IVC.v1LaneIVC h8 seed B spans).types}
    {read : (Fin (4 + B.k) → F) →
      Protocols.Memory.WholeRun.RunStep (Fin app.width → F) (Fin 23 → F) Digest}
    {bound : ℕ} {Reach : RunCarry → Prop} (planValid : plan.Valid)
    (valid : plan.toGeometry.FieldValid)
    (ref : Protocols.Memory.WholeRun.StepRefines (context plan) model
      (RunBlock.blockBinding plan.toGeometry app) n bound B.valid B.step read Reach)
    (hn : 0 < n) (room : plan.sMax * plan.n ≤ bound) (h8' : 4 + 4 < 2 ^ ℓz') (seed' : List UInt8)
    (spans' : List Span) {R' : Relations (closeLane plan app h8' seed' spans').types} {P P' : Type}
    {c : Claim (Exec.IVC.v1LaneIVC h8 seed B spans).types P}
    {c' : Claim (closeLane plan app h8' seed' spans').types P'} {m : RunClaim app.width}
    (checks : RunChecks plan n (RunStatement.ofClaim c) (RunStatement.ofClaim c') m)
    {ws : List (Fin (4 + B.k) → F)} {ws' : List (closeLane plan app h8' seed' spans').types.Witness}
    (history : (Extraction.history ws).Valid (Exec.IVC.v1LaneIVC h8 seed B spans).scheme R c)
    (closeHistory :
      (Extraction.history ws').Valid (closeLane plan app h8' seed' spans').scheme R' c') :
    RunHistories model n read h8' seed' spans' m ws ws' := by
  obtain ⟨length, run, reach⟩ := history
  obtain ⟨length', run', reach'⟩ := closeHistory
  have one : ws'.length = 1 := length'.trans checks.oneClose
  obtain ⟨ω, rfl⟩ := List.length_eq_one_iff.mp one
  refine ⟨ω, rfl, ?_⟩
  have link : c'.z0 = ws.foldl B.step c.z0 := checks.link.trans reach.symm
  have same := (MemoryApp.blockCells_block (CloseBlock.block plan.toGeometry app)).2.2 c'.z0 ω
  have hv : (CloseBlock.block plan.toGeometry app).valid (ws.foldl B.step c.z0) ω :=
    link ▸ same.1.mp run'.1
  have claim : List.ofFn ((CloseBlock.block plan.toGeometry app).step (ws.foldl B.step c.z0) ω) =
        claimWords (List.ofFn m.final) m.finalTs m.finalRoot (context plan).initRoot := by
    rw [← link, ← same.2, ← checks.claim]
    exact congrArg List.ofFn reach'
  have steps := checks.steps
  change 1 ≤ c.steps ∧ c.steps * n ≤ plan.sMax * plan.n at steps
  rw [← length] at steps
  have atLeast : 1 ≤ ws.length * n :=
    Nat.one_le_iff_ne_zero.mpr (Nat.mul_ne_zero (Nat.one_le_iff_ne_zero.mp steps.1) hn.ne')
  exact Protocols.Memory.WholeRun.sound_or_collision (Exec.IVC.v1LaneIVC h8 seed B spans).scheme
    planValid ref
    (RunBlock.start_decode plan app) hn run (ofFn_eq_digest checks.start) (steps.2.trans room)
    ⟨atLeast, steps.2⟩ fun x fold => CloseBlock.closes_or_collision plan app valid hv claim x fold

end ProtogaLattice.Exec.Memory.WholeRun
