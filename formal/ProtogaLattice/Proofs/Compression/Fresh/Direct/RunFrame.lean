import ProtogaLattice.Proofs.Compression.Fresh.Direct.RegisteredRows
import ProtogaLattice.Proofs.Compression.Heterogeneous.RunCreate

/-!
# The registered direct assignment of DR-037's six whole-run lanes

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 2, unit R2. The create's
coordinator, UTXO and interleaving runs are each a step run and a close run, six lanes on one seed
(`WholeRunCreate.Create.frame`). The direct-assignment extraction registers those six lanes, binds
each lane's CCS rows and uncovered width-one columns to the batched sum-checks (`RegisteredLanes`),
and takes the create's joint property `Create.Good`, each run's `RunOutcome`.

* `SmallDirect`, `SmallDirect.Layout`, `SmallDirect.packed`: Rust's grouping of six lanes into
  batches and their chunk layout in the packed table, and the packing that layout gives.
* `batchDegree`, `batchPositive`, `batchSize`, `mainSize`: the four size hypotheses of
  `RegisteredLanes`'s bounds at a degree-8 grouping of at most 32 draws a batch.
* `lanes`, `Input`, `header`, `inputWords`, `endpoints`: the create's six registered lanes, the
  private words a lane's public state carries, the one-step header at the lane's statement, those
  words, and the header's endpoints.
* `small_checkpoint_bound`: the checkpoint bound for one create's six lanes under explicit layout,
  support and arity hypotheses.
* `Registered`, `register`, `Registered.game`, `Registered.failed`, `Registered.avoids`,
  `Registered.density`, `Registered.checkpoint`: a registered create, one built from input words,
  its opening game, that game's failure, the game's two bounds and its checkpoint bound.
* `registeredGame`, `RegisteredFailure`, `registered_ideal_sound`, `registered_checkpoint_bound`:
  the same for a create the prover selects.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh.WholeRun

open ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Math
  ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.IVC.HeterogeneousFresh ProtogaLattice.Exec.IVC.WholeRunCreate
open Fin.CommRing

attribute [local instance] Circuit.fact_nonSquare_v1

local notation "Q" => Memory.fieldModulus
local notation "E" => Fq2 Q 2

/-- How six lanes group into batches and how their columns sit in the packed table. Rust's direct
layout fixes these numbers (DR-037 plan item 2, unit R3), so they are fields here. Every batch has
the v1 lane CCS's degree 8, costs `n + d + m` draws, at most 32, and every lane's chunk ends
within the table. -/
structure SmallDirect (groups : ℕ) where
  split : RegisteredLanes.Grouping 6 groups
  wVars : ℕ
  chunkVars : ℕ
  chunkOffset : Fin 6 → ℕ
  directCols : Fin 6 → ℕ
  degree : ∀ g, split.d g = 8
  density : ∀ g, split.n g + 8 + split.m g ≤ 32
  bounds : ∀ c, chunkOffset c * 2 ^ chunkVars + directCols c ≤ 2 ^ wVars

section Layout

variable {groups : ℕ} (S : SmallDirect groups) {s : ℕ} {bV cV stV repV : Fin 6 → ℕ}
  {L : ∀ c, LaneIVC Q 2 64 64 17 6 (bV c) (cV c) s (stV c) (repV c)}

/-- The profile chunks the packed table as the layout says. -/
def SmallDirect.Layout (P : DirectProfile L) : Prop :=
  P.wVars = S.wVars ∧ P.chunkVars = S.chunkVars ∧ P.chunkOffset = S.chunkOffset ∧
    P.directCols = S.directCols

end Layout

section Bounds

variable {groups : ℕ} (C : RegisteredLanes 6) (P : DirectProfile C.lane) {link : C.HeaderLink}
  (hdr : ∀ c, DirectProfile.DirectHeader (C.lane c) (link c)) (S : SmallDirect groups)

/-- Every live column of every lane lies in the packed table. -/
theorem SmallDirect.packed (layout : S.Layout P) : RegisteredLanes.Packed C P :=
  RegisteredLanes.packed_of_bounds _ _ fun c => by
    rw [layout.1, layout.2.1, layout.2.2.1, layout.2.2.2]
    exact S.bounds c

/-- Every batch's combination stays within its batch's degree. -/
theorem batchDegree (arity : ∀ c t, t ∈ (C.lane c).dk.cs.terms → t.2.length ≤ 7) (g : Fin groups) :
    (RegisteredLanes.batch C P hdr S.split g).Degree :=
  RegisteredLanes.degree C P hdr S.split g (by rw [S.degree]; decide)
    (fun _ t ht => by rw [S.degree]; exact Nat.lt_succ_of_le (arity _ t ht))

/-- Every batch has a positive degree. -/
theorem batchPositive (g : Fin groups) : 1 ≤ (RegisteredLanes.batch C P hdr S.split g).d := by
  change 1 ≤ S.split.d g
  rw [S.degree]
  decide

/-- Every batch costs at most 32 draws. -/
theorem batchSize (g : Fin groups) :
    (((RegisteredLanes.batch C P hdr S.split g).n +
        (RegisteredLanes.batch C P hdr S.split g).d +
        (RegisteredLanes.batch C P hdr S.split g).members : ℕ) : ℝ) / Fintype.card E ≤
      32 / (Fintype.card E : ℝ) := by
  have denom : (0 : ℝ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  refine div_le_div_of_nonneg_right ?_ denom.le
  change ((S.split.n g + S.split.d g + S.split.m g : ℕ) : ℝ) ≤ 32
  rw [S.degree g]
  exact_mod_cast S.density g

end Bounds

/-- The scalar main game's six lanes and five named evaluations cost at most 32 draws. -/
theorem mainSize : ((6 + 5 + 2 : ℕ) : ℝ) / Fintype.card E ≤ 32 / (Fintype.card E : ℝ) := by
  have denom : (0 : ℝ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  exact div_le_div_of_nonneg_right (by norm_num) denom.le

/-- The create's six lanes, registered: each memory run's step lane and then its close lane. -/
def lanes (C : Create) : RegisteredLanes 6 := C.frame.toRegistered

/-- The private words a lane's public state carries beside its state hash. -/
abbrev Input (C : Create) := (c : Fin 6) → Fin ((lanes C).lane c).dk.cs.w → Fin Q

/-- Lane `c`'s one-step header: its statement's endpoints, the caller's input words and the state
hash that the registered key and those endpoints determine. -/
noncomputable def header (C : Create) (m : C.Checked) (input : Input C) (c : Fin 6) :
    DirectProfile.DirectHeader ((lanes C).lane c) where
  z0 := (C.statements m c).z0
  zn := (C.statements m c).zn
  state := Fin.addCases (input c) (((lanes C).lane c).scheme.hash
    ⟨((lanes C).lane c).scheme.key, 1, (C.statements m c).z0, (C.statements m c).zn,
      ((lanes C).lane c).scheme.default⟩)
  binds := by funext j; exact Fin.addCases_right j

/-- The header carries the caller's input words in its first half. -/
theorem inputWords (C : Create) (m : C.Checked) (input : Input C) (c : Fin 6)
    (i : Fin ((lanes C).lane c).dk.cs.w) :
    (header C m input c).state (Fin.castAdd _ i) = input c i := by simp [header]

/-- The header's endpoints are its lane's statement's. -/
theorem endpoints (C : Create) (m : C.Checked) (input : Input C) (c : Fin 6) :
    (header C m input c).z0 = (C.statements m c).z0 ∧
      (header C m input c).zn = (C.statements m c).zn := ⟨rfl, rfl⟩

/-- For one create's six registered whole-run lanes and the canonical weights, a checkpoint
coupling bounds accepted missing or invalid joint extraction by `queries` times 32 over the
challenge field size plus the accepted extractor miss and returned-break probabilities. A concrete
reduction must identify those breaks as Module-SIS solutions. -/
theorem small_checkpoint_bound {groups : ℕ} (C : Create) (m : C.Checked)
    (P : DirectProfile (lanes C).lane) (input : Input C) (S : SmallDirect groups)
    {Real Certificate Break : Type} (wins : Real → ℝ) (queries : ℕ)
    (couple : Real → CheckpointOpening ((lanes C).openingGame P
      (RegisteredLanes.batch (lanes C) P (header C m input) S.split) S.split.group
      (RegisteredLanes.weights (lanes C) P S.split)) queries Certificate Break)
    (law : ∀ real, wins real = @chance _ (couple real).finite
      (fun ω => (lanes C).OpeningFailed P C.frame.read (header C m input) (C.Good m)
        ((couple real).actual ω)))
    {miss collision : ℝ}
    (hm : ∀ real, @chance _ (couple real).finite (couple real).Miss ≤ miss)
    (hc : ∀ real, @chance _ (couple real).finite (couple real).Collision ≤ collision)
    (layout : S.Layout P) (support : RegisteredLanes.Supports (lanes C) P S.split)
    (arity : ∀ c t, t ∈ ((lanes C).lane c).dk.cs.terms → t.2.length ≤ 7) (real : Real) :
    wins real ≤ queries * (32 / (Fintype.card E : ℝ)) + (miss + collision) :=
  (lanes C).checkpoint_sound P C.frame.read (header C m input) (C.Good m) wins queries couple law
    hm hc C.frame.circuitSound (batchDegree (lanes C) P (header C m input) S arity)
    (batchPositive (lanes C) P (header C m input) S) S.split.routes
    (RegisteredLanes.rowBinding (lanes C) P (header C m input) S.split
      (SmallDirect.packed (lanes C) P S layout) support)
    (endpoints C m input) (C.statementPieces m) (by positivity)
    (batchSize (lanes C) P (header C m input) S) mainSize real

/-- A create with its direct layout registered: the six lanes' profile and headers, the batches
Rust's layout fixes, and a checked claim whose statements the headers sit at. -/
structure Registered where
  groups : ℕ
  create : Create
  profile : DirectProfile (lanes create).lane
  header : ∀ c, DirectProfile.DirectHeader ((lanes create).lane c)
  arity : ∀ c t, t ∈ ((lanes create).lane c).dk.cs.terms → t.2.length ≤ 7
  small : SmallDirect groups
  layout : small.Layout profile
  support : RegisteredLanes.Supports (lanes create) profile small.split
  checked : create.Checked
  aligned : ∀ c, (header c).z0 = (create.statements checked c).z0 ∧
    (header c).zn = (create.statements checked c).zn

/-- The registered create whose headers carry the given input words. -/
noncomputable def register {groups : ℕ} (C : Create) (m : C.Checked)
    (P : DirectProfile (lanes C).lane) (input : Input C) (S : SmallDirect groups)
    (layout : S.Layout P) (support : RegisteredLanes.Supports (lanes C) P S.split)
    (arity : ∀ c t, t ∈ ((lanes C).lane c).dk.cs.terms → t.2.length ≤ 7) : Registered :=
  ⟨groups, C, P, header C m input, arity, S, layout, support, m, endpoints C m input⟩

namespace Registered

/-- The batch of each group of this create's lanes. -/
noncomputable abbrev batches (r : Registered) :=
  RegisteredLanes.batch (lanes r.create) r.profile r.header r.small.split

/-- The named evaluations' weights against the packed table. -/
noncomputable abbrev weights (r : Registered) :=
  RegisteredLanes.weights (lanes r.create) r.profile r.small.split

/-- The opening game: the prover names the packed table, then the batched sum-checks run on it. -/
noncomputable abbrev game (r : Registered) :=
  (lanes r.create).openingGame r.profile (batches r) r.small.split.group (weights r)

/-- The opening failed: the batch rejected, or it accepted a table whose direct assignment is not
every run's outcome. -/
def failed (r : Registered) : Option (Option (Option (ℕ → ZMod Q))) → Prop :=
  (lanes r.create).OpeningFailed r.profile r.create.frame.read r.header
    (r.create.Good r.checked)

theorem avoids (r : Registered) : (game r).Avoids (fun out => ¬ failed r (some out)) :=
  (lanes r.create).opening_avoids r.profile r.create.frame.read r.header
    (r.create.Good r.checked)
    (start := fun c => (r.create.statements r.checked c).z0)
    (final := fun c => (r.create.statements r.checked c).zn)
    r.create.frame.circuitSound
    (batchDegree (lanes r.create) r.profile r.header r.small r.arity)
    r.small.split.routes
    (RegisteredLanes.rowBinding (lanes r.create) r.profile r.header r.small.split
      (SmallDirect.packed (lanes r.create) r.profile r.small r.layout) r.support)
    r.aligned (r.create.statementPieces r.checked)

theorem density (r : Registered) : (game r).DensityLe (32 / (Fintype.card E : ℝ)) :=
  (lanes r.create).opening_densityLe r.profile
    (batchDegree (lanes r.create) r.profile r.header r.small r.arity)
    (batchPositive (lanes r.create) r.profile r.header r.small)
    (batchSize (lanes r.create) r.profile r.header r.small) mainSize

/-- A missing opening is not a failure. -/
theorem not_failed_none (r : Registered) : ¬ failed r none := by
  rintro (h | ⟨_, h, -⟩) <;> simp at h

/-- With ideal openings, a prover with `queries` restorations fails this create's opening with
probability at most `queries · 32 / |E|`. -/
theorem ideal (r : Registered) (s : Strategy (Option (Option (Option (ℕ → ZMod Q)))))
    (queries : ℕ) :
    prob s (restore (game r) queries []) (failed r) ≤ queries * (32 / (Fintype.card E : ℝ)) := by
  apply (prob_mono s _ ?_).trans
    (restore_sound _ s _ _ (avoids r) (density r) (by positivity) queries)
  rintro _ (rfl | ⟨W, rfl, bad⟩) h
  · exact h _ rfl (Or.inl rfl)
  · exact h _ rfl (Or.inr ⟨W, rfl, bad⟩)

/-- Under a checkpoint coupling whose misses and collisions have probability at most `miss` and
`collision`, the real prover fails this create's opening with probability at most
`queries · 32 / |E| + (miss + collision)`. -/
theorem checkpoint (r : Registered) {Real Certificate Break : Type} (wins : Real → ℝ)
    (queries : ℕ) (couple : Real → CheckpointOpening (game r) queries Certificate Break)
    (law : ∀ real, wins real = @chance _ (couple real).finite
      (fun ω => failed r ((couple real).actual ω)))
    {miss collision : ℝ}
    (hm : ∀ real, @chance _ (couple real).finite (couple real).Miss ≤ miss)
    (hc : ∀ real, @chance _ (couple real).finite (couple real).Collision ≤ collision)
    (real : Real) : wins real ≤ queries * (32 / (Fintype.card E : ℝ)) + (miss + collision) :=
  (OpeningKnowledge.of_checkpoint couple (not_failed_none r) law hm hc).transfer
    (fun s => ideal r s queries) real

end Registered

/-- A create the prover selects, and the table its opening named. -/
abbrev Result := RegisteredResult Registered

/-- The prover names a registered create, then plays its opening game. -/
noncomputable def registeredGame : Game Result := gameFor Registered.game

/-- The named create's opening failed. -/
def RegisteredFailure : Option Result → Prop := failureFor Registered.failed

/-- With ideal openings, a prover that selects its create fails the opening with probability at
most `queries · 32 / |E|`. -/
theorem registered_ideal_sound (s : Strategy (Option Result)) (queries : ℕ) :
    prob s (restore registeredGame queries []) RegisteredFailure ≤
      queries * (32 / (Fintype.card E : ℝ)) :=
  registered_ideal_of_checks _ _ Registered.avoids Registered.density s queries

/-- For a prover-selected registered create, the Akita checkpoint coupling bounds accepted missing
or invalid extraction by `queries` times 32 over the field size plus the accepted-miss and
returned-break probabilities. -/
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

end ProtogaLattice.Exec.IVC.DirectFresh.WholeRun
