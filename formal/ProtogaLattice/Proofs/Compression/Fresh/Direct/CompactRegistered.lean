import ProtogaLattice.Spec.Parameters.Memory
import ProtogaLattice.Proofs.Compression.Fresh.Direct.CompactDirect
import ProtogaLattice.Proofs.Compression.Fresh.Direct.RunFrame
import ProtogaLattice.Implementation.Circuits.Gadgets.CompactAssembly

/-!
# Registered whole-run direct proofs with the compact circuit

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 2, unit R2. The create's
six whole-run lanes (`WholeRunCreate.Create.specs`) carried on the assembled compact verifier
(`Exec.Circuit.CompactLane.assembled`) instead of `F'`'s own circuit, with the compact accumulator
as the running instance. The direct assignment, its batches and its checkpoint bound are
`DirectFresh.RegisteredLanes`'s; only the circuit and the scheme change.

* `compactLane`, `compactRead`, `LaneFits`, `compactSound`: one lane spec's compact circuit, its
  layout, where that circuit fits, and `F'`'s soundness there.
* `compactStep`, `v1Step`, `transfer`: a lane's compact and v1 one-step evidence are the same
  block step, so compact evidence at the create's six statements gives `Create.Good`.
* `lanes`, `read`, `link`, `header`: the six compact lanes, their layouts, how a header binds its
  endpoints, and the header at a checked claim's statement from the caller's private words.
* `Registered`, `Registered.evidence`, `Registered.Joined`, `Registered.joined`: a registered
  compact create, its direct assignment's evidence, that evidence joined for the create's three
  run outcomes, and a cleared batch's evidence being joined.
* `Registered.failed`, `Registered.avoids`, `Registered.density`, `registered_checkpoint_bound`:
  the opening's failure, its two bounds, and the checkpoint bound for a prover-selected create.
* `smallCreateSplit`, `smallCreate`: Rust's batches and direct layout of the Small create's six
  compact lanes.
* `SmallCreate`, `smallCreateGame`, `SmallCreateFailure`, `smallCreate_checkpoint_bound`: the
  registered creates at that layout, their opening game, its failure and its checkpoint bound.
-/

namespace ProtogaLattice.Exec.IVC.CompactLane.Direct

open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.WholeRun
  ProtogaLattice.Exec.IVC.HeterogeneousFresh ProtogaLattice.Exec.IVC.WholeRunCreate
  ProtogaLattice.Exec.Memory ProtogaLattice.Math ProtogaLattice.Protocols.IVC
  ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1
open Fin.CommRing
local notation "Q" => fieldModulus
local notation "E" => Fq2 Q 2

/-- One lane spec's circuit, assembled on the compact verifier. -/
noncomputable def compactLane (seed : List UInt8) (S : LaneSpec) :
    LaneIVC Q 2 64 64 17 6 19 S.cols 4 3 1 :=
  Circuit.CompactLane.assembled (Circuit.CompactLane.base S.colFits seed S.block S.spans) S.colFits

/-- `F'`'s layout on that circuit. -/
noncomputable def compactRead (seed : List UInt8) (S : LaneSpec) :
    Layout (compactLane seed S) :=
  Circuit.CompactLane.layout (Circuit.CompactLane.base S.colFits seed S.block S.spans) S.colFits

/-- The lane's block and spans fit the compact circuit's rows, columns and span elements. -/
def LaneFits (S : LaneSpec) : Prop := Circuit.CompactLane.Fits (ℓz := S.cols) S.block S.spans

theorem compactSound (seed : List UInt8) (S : LaneSpec) (fits : LaneFits S) :
    FPrimeSound (compactLane seed S) (compactRead seed S) :=
  Circuit.CompactLane.sound S.colFits seed S.block S.spans fits

/-- One-step evidence on the compact circuit is a step of the lane's block. -/
theorem compactStep (seed : List UInt8) (S : LaneSpec) (z0 zn : Fin 4 → Fin Q)
    (w : Fin (4 + S.block.k) → Fin Q) :
    evidenceValid (compactScheme (compactLane seed S)) z0 zn (.inl w)
      ↔ (S.block.valid z0 w ∧ S.block.step z0 w = zn) := Iff.rfl

/-- One-step evidence on `F'`'s own circuit is the same step of the same block. -/
theorem v1Step (seed : List UInt8) (S : LaneSpec) (z0 zn : Fin 4 → Fin Q)
    (w : Fin (4 + S.block.k) → Fin Q) :
    evidenceValid (Exec.IVC.v1LaneIVC S.colFits seed S.block S.spans).scheme z0 zn (.inl w)
      ↔ (S.block.valid z0 w ∧ S.block.step z0 w = zn) := Iff.rfl

/-- The create's six lanes on the compact verifier. -/
noncomputable def lanes (C : Create) : RegisteredLanes 6 :=
  ⟨fun c => (C.specs c).cols, fun c => compactLane C.seed (C.specs c)⟩

/-- `F'`'s layout on each of them. -/
noncomputable def read (C : Create) (c : Fin 6) : Layout ((lanes C).lane c) :=
  compactRead C.seed (C.specs c)

/-- One witness a lane, each the lane's block witness. -/
abbrev Witnesses (C : Create) := (c : Fin 6) → Fin (4 + (C.specs c).block.k) → Fin Q

/-- Each run's outcome, at those widths. -/
def Good (C : Create) (m : C.Checked) (ws : Witnesses C) : Prop := C.Good m ws

/-- Compact witnesses valid at the six checked statements give each run's outcome, the `pieces`
premise of `HeterogeneousFresh.join` on the compact schemes. -/
theorem transfer (C : Create) (m : C.Checked) (ws : Witnesses C)
    (valid : ∀ c, evidenceValid (compactScheme ((lanes C).lane c)) (C.statements m c).z0
      (C.statements m c).zn (.inl (ws c))) :
    Good C m ws :=
  C.statementPieces m ws fun c =>
    (v1Step C.seed (C.specs c) _ _ (ws c)).mpr
      ((compactStep C.seed (C.specs c) _ _ (ws c)).mp (valid c))

/-- How a compact header binds its endpoints: the compact state hash at one iteration. -/
noncomputable def link (C : Create) : (lanes C).HeaderLink := fun c z0 zn =>
  compactStateHash ((lanes C).lane c) ⟨((lanes C).lane c).ppElems, 1, z0, zn,
    Exec.CompactLane.project laneInitAcc⟩

/-- Lane `c`'s one-step header at its checked statement, carrying the caller's private words. -/
noncomputable def header (C : Create) (m : C.Checked) (words : Fin 6 → ℕ → Fin Q) (c : Fin 6) :
    DirectProfile.DirectHeader ((lanes C).lane c) (link C c) where
  z0 := (C.statements m c).z0
  zn := (C.statements m c).zn
  state := directPublicState (L := (lanes C).lane) c (fun i => words c i.val)
    (C.statements m c).z0 (C.statements m c).zn
  binds := funext fun j => Fin.addCases_right j

/-- A create whose six compact lanes, their direct layout and a checked claim are registered. -/
structure Registered where
  groups : ℕ
  create : Create
  fits : ∀ c, LaneFits (create.specs c)
  profile : DirectProfile (lanes create).lane
  words : Fin 6 → ℕ → Fin Q
  arity : ∀ c t, t ∈ ((lanes create).lane c).dk.cs.terms → t.2.length ≤ 7
  small : SmallDirect groups
  layout : small.Layout profile
  support : RegisteredLanes.Supports (lanes create) profile small.split
  checked : create.Checked

namespace Registered

/-- The six headers of this create. -/
noncomputable abbrev hdr (r : Registered) := header r.create r.checked r.words

/-- The batch of each group of this create's lanes. -/
noncomputable abbrev batches (r : Registered) :=
  RegisteredLanes.batch (lanes r.create) r.profile (hdr r) r.small.split

/-- The opening game on the compact lanes. -/
noncomputable abbrev game (r : Registered) :=
  (lanes r.create).openingGame r.profile (batches r) r.small.split.group
    (RegisteredLanes.weights (lanes r.create) r.profile r.small.split)

/-- Lane `c`'s one-step evidence from the packed table alone. -/
noncomputable def evidence (r : Registered) (W : ℕ → ZMod Q) (c : Fin 6) :
    OneStepEvidence (compactTypes ((lanes r.create).lane c)) :=
  oneStepEvidence (compactScheme ((lanes r.create).lane c))
    (relations ((lanes r.create).lane c) (read r.create c) (fun _ => 0)
      (((lanes r.create).lane c).b - 1) 0)
    (r.create.statements r.checked c).z0 (r.create.statements r.checked c).zn
    (compactScheme ((lanes r.create).lane c)).default
    (r.profile.directW W c (hdr r c).state)

/-- The evidence is every lane's witness with each run's outcome, or one lane's state hash
collision. -/
def Joined (r : Registered) (W : ℕ → ZMod Q) : Prop :=
  HeterogeneousFresh.Joined (fun c => compactScheme ((lanes r.create).lane c))
    (Good r.create r.checked) (evidence r W)

theorem joined (r : Registered) (W : ℕ → ZMod Q)
    (clear : Cleared (batches r) (RegisteredLanes.weights (lanes r.create) r.profile r.small.split)
      (RegisteredLanes.embedTable W) r.profile.wVars) : r.Joined W := by
  have rows := RegisteredLanes.rowBinding (lanes r.create) r.profile (hdr r) r.small.split
    (SmallDirect.packed (lanes r.create) r.profile r.small r.layout) r.support
  refine HeterogeneousFresh.join _ (transfer r.create r.checked) (evidence r W) fun c => ?_
  obtain ⟨cs, ternary⟩ := rows.assignment _ _ _ _ _ _ W clear c
  exact directFresh_valid r.profile c (read r.create c)
    (compactSound r.create.seed (r.create.specs c) (r.fits c)) W (fun i => r.words c i.val) _ _
    cs ternary

/-- The opening failed: the batch rejected, or it accepted a table whose direct assignment is not
every run's outcome. -/
def failed (r : Registered) (out : Option (Option (Option (ℕ → ZMod Q)))) : Prop :=
  out = some (some none) ∨ ∃ W, out = some (some (some W)) ∧ ¬ r.Joined W

theorem avoids (r : Registered) : (game r).Avoids (fun out => ¬ r.failed (some out)) := by
  intro W
  rw [avoids_bind]
  refine (jointGame_avoids (batches r) r.small.split.group _ _
    (batchDegree (lanes r.create) r.profile (hdr r) r.small r.arity)
    r.small.split.routes).mono ?_
  rintro (_ | _) clear
  · simp [Avoids, failed]
  · rintro (missing | ⟨W', h, bad⟩)
    · simp at missing
    cases h
    exact bad (r.joined W (clear rfl))

theorem density (r : Registered) : (game r).DensityLe (32 / (Fintype.card E : ℝ)) :=
  (lanes r.create).opening_densityLe r.profile
    (batchDegree (lanes r.create) r.profile (hdr r) r.small r.arity)
    (batchPositive (lanes r.create) r.profile (hdr r) r.small)
    (batchSize (lanes r.create) r.profile (hdr r) r.small) mainSize

end Registered

/-- A compact create the prover selects, and the table its opening named. -/
abbrev Result := RegisteredResult Registered

/-- The prover names a registered compact create, then plays its opening game. -/
noncomputable def registeredGame : Game Result := gameFor Registered.game

/-- The named create's opening failed. -/
def RegisteredFailure : Option Result → Prop := failureFor Registered.failed

/-- With ideal openings, a prover that selects its compact create fails the opening with
probability at most `queries · 32 / |E|`. -/
theorem registered_ideal_sound (s : Strategy (Option Result)) (queries : ℕ) :
    prob s (restore registeredGame queries []) RegisteredFailure ≤
      queries * (32 / (Fintype.card E : ℝ)) :=
  registered_ideal_of_checks _ _ Registered.avoids Registered.density s queries

/-- For a prover-selected registered compact create, the Akita checkpoint coupling bounds accepted
missing or invalid extraction by `queries` times 32 over the challenge field size plus the
accepted-miss and returned-break probabilities. A concrete reduction must identify those breaks as
Module-SIS solutions. -/
theorem registered_checkpoint_bound {Real Certificate Break : Type} (wins : Real → ℝ)
    (queries : ℕ) (couple : Real → CheckpointOpening registeredGame queries Certificate Break)
    (law : ∀ real, wins real = @chance _ (couple real).finite
      (fun ω => RegisteredFailure ((couple real).actual ω)))
    {miss collision : ℝ}
    (hm : ∀ real, @chance _ (couple real).finite (couple real).Miss ≤ miss)
    (hc : ∀ real, @chance _ (couple real).finite (couple real).Collision ≤ collision)
    (real : Real) : wins real ≤ queries * (32 / (Fintype.card E : ℝ)) + (miss + collision) :=
  (OpeningKnowledge.of_checkpoint couple (by exact id : ¬ RegisteredFailure none) law hm hc).transfer
    (fun s => registered_ideal_sound s queries) real

/-- Rust's batches of the Small create's six compact lanes, in `Create.specs` order
(`compress::fresh_batches`). -/
def smallCreateSplit : RegisteredLanes.Grouping 6 3 where
  n := ![22, 21, 20]
  d := fun _ => 8
  m := ![2, 3, 1]
  run
    | 0 => ![0, 2]
    | 1 => ![1, 3, 4]
    | 2 => ![5]
  group := ![0, 1, 0, 1, 1, 2]
  localIndex
    | 0 => (0 : Fin 2)
    | 1 => (0 : Fin 3)
    | 2 => (1 : Fin 2)
    | 3 => (1 : Fin 3)
    | 4 => (2 : Fin 3)
    | 5 => (0 : Fin 1)
  routes := by decide
  covers := by decide
  hasLane := ![true, false, true, false, true, false]

/-- Rust's direct layout of the Small create's six compact lanes (`compress::layout_fresh`). -/
def smallCreate : SmallDirect 3 where
  split := smallCreateSplit
  wVars := 24
  chunkVars := 15
  chunkOffset := ![0, 73, 111, 184, 222, 259]
  directCols := ![2369477, 1233925, 2369477, 1233925, 1189500, 621002]
  degree := fun _ => rfl
  density := by decide
  bounds := by decide

/-- A registered compact create at the Small create's direct layout. -/
abbrev SmallCreate :=
  {r : Registered // (⟨r.groups, r.small⟩ : Σ groups, SmallDirect groups) = ⟨3, smallCreate⟩}

/-- The prover names a registered compact create at the Small create's layout, then plays its
opening game. -/
noncomputable def smallCreateGame : Game (RegisteredResult SmallCreate) :=
  gameFor fun r : SmallCreate => Registered.game r.1

/-- The named create's opening failed. -/
def SmallCreateFailure : Option (RegisteredResult SmallCreate) → Prop :=
  failureFor fun r : SmallCreate => Registered.failed r.1

/-- For a prover-selected registered compact create at the Small create's layout, the Akita
checkpoint coupling bounds accepted missing or invalid extraction by `queries` times 32 over the
challenge field size plus the accepted-miss and returned-break probabilities. A concrete reduction
must identify those breaks as Module-SIS solutions. -/
theorem smallCreate_checkpoint_bound {Real Certificate Break : Type} (wins : Real → ℝ)
    (queries : ℕ) (couple : Real → CheckpointOpening smallCreateGame queries Certificate Break)
    (law : ∀ real, wins real = @chance _ (couple real).finite
      (fun ω => SmallCreateFailure ((couple real).actual ω)))
    {miss collision : ℝ}
    (hm : ∀ real, @chance _ (couple real).finite (couple real).Miss ≤ miss)
    (hc : ∀ real, @chance _ (couple real).finite (couple real).Collision ≤ collision)
    (real : Real) : wins real ≤ queries * (32 / (Fintype.card E : ℝ)) + (miss + collision) :=
  (OpeningKnowledge.of_checkpoint couple (by exact id : ¬ SmallCreateFailure none) law hm hc).transfer
    (fun s => registered_ideal_of_checks _ _ (fun r => r.1.avoids) (fun r => r.1.density) s queries)
    real

end ProtogaLattice.Exec.IVC.CompactLane.Direct
