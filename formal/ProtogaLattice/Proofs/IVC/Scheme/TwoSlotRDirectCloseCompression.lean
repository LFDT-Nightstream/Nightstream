import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectClose
import ProtogaLattice.Proofs.Accumulation.Hash.CloseConsistency
import ProtogaLattice.Proofs.Accumulation.Hash.SpotDecider.Verifier
import ProtogaLattice.Proofs.Compression.Fresh.Direct.Composition
import ProtogaLattice.Proofs.Compression.Game.SubfieldSumCheck
import ProtogaLattice.Proofs.Compression.Game.OpeningKnowledge

/-!
# Variant R: the compression game of the direct close

Decision record: `paper/decisions/DR-045-direct-close-compression.md`. It compresses the clear
final verifier of `paper/decisions/DR-044-direct-close.md` on DR-034's direct path.

**Superseded as a model of a succinct verifier** by the game with drawn positions,
`DirectCloseCoin.game` of `Proofs.IVC.Scheme.TwoSlotRDirectCloseCoin` (DR-045, section 10). In
this game the opened positions are a function of the accumulator's whole message (move 2), and
the verifier's view holds them. A verifier that holds a commitment and not the message cannot
compute them, so this game is that of a verifier that is given the positions and does not
check where they come from. Its theorems stand as stated and are kept for the modules that
import them.

The game is one public-coin game with ideal openings, on a permutation `O` that draws the
opened positions. Its moves, in order:

1. The prover names the statement and the first table (`CloseOpening`): the step count, `z_0`,
   `z_n`, and for each kind with a hash accumulator its instance, its message `w` and the
   coefficients `c` of the message's interpolant.
2. The opened positions of each kind are the spot-check decider's: the positions that the
   decider's sponge on `O` gives the accumulator's root, its claim and `w` (`spotPlaces`). With
   ideal openings the committed table is the message, so the sponge over the statement and the
   commitment is the decider's sponge.
3. The verifier draws the consistency point `ρ` of `E^ℓz`. Its bad set is `pointBad`.
4. The prover names the main table (`CloseBody`): the last running instance, each kind's
   pending steps and the last step with their assignments, and for each kind the paths and the
   opened symbols.
5. The verifier draws the batching challenge `γ` of `E`. Its bad set is `batchBad`. It is drawn
   after the main table because the opened symbols are cells of the main table.
6. For each kind with a hash accumulator, a sum-check of the accumulator's bundled-system claim
   with round polynomials over `K` and challenges in `E` (`bundlePart`), after which the prover
   names the values that the sum-check ends in.
7. DR-034's direct game `DirectFresh.jointGame` on the two tables as one packed table: the
   batched fresh sum-checks of the lanes, the named values, and the one scalar main sum-check
   that ends in the opening.

* `CloseOpening`, `CloseBody`, `CloseTranscript`, `CloseTranscript.claim`: the prover's two
  tables, an accepted transcript, and **the clear claim that the two tables hold**.
* `spotPlaces`: the opened positions.
* `CloseView`, `CloseTranscript.view`: **what the verifier reads**: the statement, the
  instances, the opened positions and the two challenges. The positions are computed from the
  first table's message, so the view is not one that a verifier without the message has. The
  verifier's computations in the game are functions of it.
* `LaneChecked`, `PathsOpen`, `Bundled`, `JointClaimed`, `JointAccepted`: the five parts of
  what the game shows of the two tables.
* `directCloseAccepts_of_checks`: **the reduction, check by check**: the five parts give
  `DirectCloseAccepts` on `O` for the clear claim.
* `DirectCloseCompression`: the setup: the generator of the code's points, the bundled
  sum-check's rounds, and the register of the direct game with its binding to the two tables.
* `DirectCloseCompression.pointBad`, `batchBad`, `bundlePart`, `argument`, `game`: **the game.**
* `DirectCloseCompression.Fits`: the sizes of the draws, each at most `ε`.
* `DirectCloseCompression.game_avoids`, `game_densityLe`, `sound`: off the bad sets an accepted
  transcript's clear claim is accepted by `DirectCloseAccepts`; each draw has density at most
  `ε`; so a prover with `Q` queries makes the verifier accept two tables whose clear claim the
  clear verifier rejects with probability at most `Q · ε`.
* `CloseForged`, `DirectCloseCompression.sound_forged`, `real_sound`: the statement of an
  accepted transcript has no accepted clear claim, with probability at most `Q · ε` with ideal
  openings and `Q · ε + εAkita` under `OpeningKnowledge` for this game.
* `honestOpening`, `honestBody`, `honest`, `honest_claim`, `honest_checks`,
  `DirectCloseCompression.honest_off_bad`: **completeness at the level of the claims.**
* `DirectCloseCompression.argument_of_no_accumulator`, `bad_of_no_accumulator`,
  `no_accumulator`, `honest_complete`: with no hash
  accumulator the argument is DR-034's direct game and neither challenge has a bad value.
* `prob_or_le`, `DirectCloseCompression.AcceptsFailing`, `ClearAcceptsFailing`, `composed`,
  `composed_real`: **composition with a bound for the clear verifier**: the game accepts a
  failing clear claim with probability at most `Q · ε` plus the clear verifier's, plus `εAkita`
  with Akita's openings.
* `DirectCloseCompression.Fits.of_sizes`: the draws fit when every size is at most a bound.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
  (Ds : CircuitKind → SpotDecider (ZMod q) cp)

/-- **The statement and the first table**: the step count, `z_0`, `z_n`, and for each kind with
a hash accumulator its instance, its message and the coefficients of the message's
interpolant. -/
structure CloseOpening where
  steps : ℕ
  z0 : R.types.State
  zn : R.types.State
  first : ∀ kind, Option (R.Acc kind × (Fin (2 ^ ℓz) → K) × (Fin (2 ^ ℓz) → K))

/-- **The main table**: the last running instance, each kind's pending steps and the last step
with their assignments, and for each kind the path and the opened symbol of each position. -/
structure CloseBody where
  running : R.types.Running
  pending : CircuitKind → List (R.shape.Pub × R.shape.Wit)
  last : R.shape.Pub × R.shape.Wit
  paths : ∀ kind, Fin (Ds kind).queries →
    List (Step (R.steps kind).acc.Digest (R.steps kind).acc.arity)
  symbols : ∀ kind, Fin (Ds kind).queries → K

/-- A transcript that the verifier accepted: both tables and both challenges. -/
structure CloseTranscript (E : Type) where
  opening : R.CloseOpening
  point : Fin ℓz → E
  body : R.CloseBody Ds
  batch : E

/-- **What the verifier reads of a transcript**: the statement, each accumulator's instance, the
opened positions and the two challenges. It has no field for a cell of a table. In
`CloseTranscript.view` the positions are `spotPlaces`, a function of the accumulator's whole
message, so that view depends on every cell of the message. The verifier's own computations in
the game are functions of the view: the final check of each bundled sum-check, the batches of
the register and their weight tables. -/
structure CloseView (E : Type) where
  steps : ℕ
  z0 : R.types.State
  zn : R.types.State
  instances : ∀ kind, Option (R.Acc kind)
  places : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool
  point : Fin ℓz → E
  batch : E

variable {R Ds}

/-- **The clear claim that the two tables hold**: the statement, the main table's running
instance and uncertified steps, and each accumulator with its message and the paths. -/
def CloseTranscript.claim {E : Type} (T : R.CloseTranscript Ds E) : R.DirectCloseClaim Ds :=
  ⟨T.opening.steps, T.opening.z0, T.opening.zn, some ⟨T.body.running,
    ⟨T.body.pending, T.body.last, fun kind =>
      (T.opening.first kind).map fun f => (f.1, ⟨f.2.1, T.body.paths kind⟩)⟩⟩⟩

variable (R Ds)

/-- **The opened positions of a kind**: those that the spot-check decider's sponge on `O` gives
the accumulator's root, its claim and the message. -/
def spotPlaces (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (kind : CircuitKind)
    (a : R.Acc kind) (w : Fin (2 ^ ℓz) → K) (j : Fin (Ds kind).queries) : Fin ν → Bool :=
  (R.steps kind).spotPositions (Ds kind) ((R.steps kind).spotSqueezeOn (Ds kind) O a w) j

variable {R Ds} {E : Type}

/-- **The verifier's view of a transcript** on `O`: the statement, each accumulator's instance,
the opened positions and the two challenges. -/
def CloseTranscript.view (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (T : R.CloseTranscript Ds E) : R.CloseView Ds E where
  steps := T.opening.steps
  z0 := T.opening.z0
  zn := T.opening.zn
  instances kind := (T.opening.first kind).map fun f => f.1
  places kind j := match T.opening.first kind with
    | none => fun _ => false
    | some f => R.spotPlaces Ds O kind f.1 f.2.1 j
  point := T.point
  batch := T.batch

/-- **Each accumulator's paths open its root** on `O`: every path has the tree's height, opens
the leaf of its opened symbol under the accumulator's root, and runs to its position. -/
def PathsOpen (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (T : R.CloseTranscript Ds E) :
    Prop :=
  ∀ kind a w c, T.opening.first kind = some (a, w, c) →
    (∀ j, (T.body.paths kind j).length = (R.steps kind).accHeight) ∧
    (∀ j, (R.steps kind).acc.VerifiesOn O a.root
      ((R.steps kind).coords (T.body.symbols kind j)) (T.body.paths kind j)) ∧
    ∀ j, (T.body.paths kind j).map Prod.fst =
      digits (R.steps kind).acc.arity (R.steps kind).accHeight
        (binEquiv ν (R.spotPlaces Ds O kind a w j))

/-- **Each accumulator's bundled-system claim holds of its message.** -/
def Bundled (T : R.CloseTranscript Ds E) : Prop :=
  ∀ kind a w c, T.opening.first kind = some (a, w, c) →
    (R.steps kind).step.system.bundle a.claim.τ a.claim.x w = a.claim.η

/-- **The claim on each accumulator's two tables**: the message is the systematic message of
the coefficients, its codeword has the claimed evaluation, and it has the opened symbols at the
opened positions. -/
def JointClaimed (g : K) (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (T : R.CloseTranscript Ds E) : Prop :=
  ∀ kind a w c, T.opening.first kind = some (a, w, c) →
    JointClaim g (R.steps kind).step.code w c a.claim.α a.claim.μ (R.spotPlaces Ds O kind a w)
      (T.body.symbols kind)

variable [Field E] [Algebra E K]

/-- **The check on each accumulator's two tables** at the transcript's challenges. -/
def JointAccepted (g : K) (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (T : R.CloseTranscript Ds E) : Prop :=
  ∀ kind a w c, T.opening.first kind = some (a, w, c) →
    jointAccepts g w c a.claim.α a.claim.μ (R.spotPlaces Ds O kind a w) (T.body.symbols kind)
      T.point T.batch

variable [Fact (NonSquare q r)] [NeZero N] [DecidableEq K]

/-- **The checks of the clear verifier that read no permutation**, on the clear claim of the
two tables: the step count is positive and below `q`, the last public input's output half is
the claimed state's hash, both depths are within the cap, the pending and accumulator digests
open, every uncertified step satisfies its kind's circuit, and each kind has at most `cap`
pending steps. -/
def LaneChecked (T : R.CloseTranscript Ds E) : Prop :=
  T.claim.Checks R.state (fun kind x w => (R.steps kind).step.system.Sat x w)
      (fun U => U.1.schedule.within X.cap) q ∧
    ∀ kind, (T.body.pending kind).length ≤ X.cap

omit [Field E] [Algebra E K] [DecidableEq K] in
/-- **The reduction to the clear final verifier, check by check.** For a transcript on the
permutation `O`, the five parts give `DirectCloseAccepts` on `O` for the clear claim of the two
tables. Each conjunct of `directCloseAccepts_iff` comes from one part:

* `n < q`, `n ≥ 1`, the last public input's output half, the depth caps, the openings of the
  pending and accumulator digests and every uncertified step's circuit: `LaneChecked`, which
  the lanes of the uncertified steps and the closing lane give.
* At most `cap` pending steps a kind: `LaneChecked`.
* Each path has the tree's height and runs to its position: `PathsOpen`, from the closing lane.
* Each path opens the symbol of the message's codeword at its position: `PathsOpen` opens the
  opened symbol, and `JointClaimed` says that the opened symbol is the codeword's.
* The positions are those of the decider's sponge on `O`: `spotPlaces` is that draw.
* The accumulator's claim holds of the message's codeword: the evaluation from `JointClaimed`
  and the bundled-system part from `Bundled`. -/
theorem directCloseAccepts_of_checks {g : K}
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} {T : R.CloseTranscript Ds E}
    (lanes : LaneChecked T) (paths : PathsOpen O T) (bundled : Bundled T)
    (joint : JointClaimed g O T) : R.DirectCloseAccepts Ds O T.claim := by
  rw [R.directCloseAccepts_iff]
  refine ⟨lanes.1, fun p hp => ?_⟩
  obtain rfl : _ = p := Option.some.inj hp
  refine ⟨fun kind a W hacc => ?_, lanes.2⟩
  change (T.opening.first kind).map (fun f => (f.1, (⟨f.2.1, T.body.paths kind⟩ :
    (R.steps kind).SpotOpening (Ds kind)))) = some (a, W) at hacc
  rcases hfirst : T.opening.first kind with _ | ⟨a', w, c⟩
  · rw [hfirst] at hacc
    cases hacc
  · rw [hfirst] at hacc
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hacc)
    obtain ⟨heights, verifies, directions⟩ := paths kind a' w c hfirst
    obtain ⟨-, evaluation, symbols⟩ := joint kind a' w c hfirst
    refine (CompiledStep.run_spotDecideM _ _ _ _ _).mpr
      ⟨heights, fun j => ?_, directions, w, rfl, fun _ => evaluation, bundled kind a' w c hfirst⟩
    have opened := verifies j
    rw [← symbols j] at opened
    exact opened

variable (R Ds) in
/-- **The setup of the compression game of the direct close** on the permutation `O`, with
challenges in `E`.

* `generator`, `evaluates`: the code of each kind's accumulator sends the systematic message of
  a coefficient vector to the values of its polynomial on the powers of `generator`.
* `bundleDegree`, `named`, `bundleRound`, `bundleTruth`, `bundleEnd`, `bundleNamed`,
  `bundle_rounds`, `bundle_start`, `bundle_end`: the sum-check of a kind's bundled-system
  claim. Its true round polynomials are over `K`, it starts at the bundled sum on the message,
  and at its last point it is `bundleEnd` of `named` values that are linear in the message.
* `wVars`, `groups`, `lanes`, `values`, `batches`, `owner`, `weights`, `table`, `degrees`,
  `positive`, `routing`: the register of DR-034's direct game `DirectFresh.jointGame` on the
  two tables as one packed table of `2^wVars` cells over `E`. The batches, the weight tables
  and `bundleEnd` are functions of the verifier's view `CloseView`, so the verifier computes
  them from the statement, the instances, the opened positions and the challenges.
* `binds`: **what the register binds.** When every batch's residuals vanish on the packed
  table, the uncertified steps' and the closing lane's checks hold of the two tables
  (`LaneChecked`, `PathsOpen`), the check on each accumulator's two tables accepts
  (`JointAccepted`), and the values that the prover named for each bundled sum-check are the
  true ones. It is the row binding of the direct game (`RegisteredLanes.RowBinding`) for this
  register. -/
structure DirectCloseCompression (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (E : Type)
    [Field E] [Fintype E] [DecidableEq E] [Algebra E K] where
  generator : K
  evaluates : ∀ kind, EvaluatesOn generator (R.steps kind).step.code
  bundleDegree : ℕ
  named : ℕ
  bundleRound : R.CloseTranscript Ds E → CircuitKind → List K → Polynomial K
  bundleTruth : R.CloseTranscript Ds E → CircuitKind → List K → K
  bundleEnd : R.CloseView Ds E → CircuitKind → List E → (Fin named → K) → K
  bundleNamed : R.CloseTranscript Ds E → CircuitKind → List E → Fin named → K
  bundle_rounds : ∀ T kind,
    Lib.RoundTruth bundleDegree (ℓ₀ + ℓ₁) (bundleTruth T kind) (bundleRound T kind)
  bundle_start : ∀ T kind a w c, T.opening.first kind = some (a, w, c) →
    bundleTruth T kind [] = (R.steps kind).step.system.bundle a.claim.τ a.claim.x w
  bundle_end : ∀ T kind (point : List E), point.length = ℓ₀ + ℓ₁ →
    bundleTruth T kind (embed point) = bundleEnd (T.view O) kind point (bundleNamed T kind point)
  wVars : ℕ
  groups : ℕ
  lanes : ℕ
  values : ℕ
  batches : R.CloseView Ds E → (CircuitKind → List E × (Fin named → K)) →
    Fin groups → DirectBatch E lanes values
  owner : Fin lanes → Fin groups
  weights : R.CloseView Ds E → (CircuitKind → List E × (Fin named → K)) →
    Fin lanes → Fin values → ℕ → ℕ → E
  table : R.CloseOpening → R.CloseBody Ds → ℕ → E
  degrees : ∀ V β g, (batches V β g).Degree
  positive : ∀ V β g, 1 ≤ (batches V β g).d
  routing : ∀ V β g j, owner ((batches V β g).run j) = g
  binds : ∀ T β, Cleared (batches (T.view O) β) (weights (T.view O) β) (table T.opening T.body)
      wVars →
    LaneChecked T ∧ PathsOpen O T ∧ JointAccepted generator O T ∧
      ∀ kind a w c, T.opening.first kind = some (a, w, c) →
        (β kind).2 = bundleNamed T kind (β kind).1

namespace DirectCloseCompression

variable {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} [Fintype E] [DecidableEq E]
  (S : R.DirectCloseCompression Ds O E)

open Classical in
/-- The points at which a kind's message that is not the systematic message of its coefficients
passes the consistency check. -/
noncomputable def kindPointBad (o : R.CloseOpening) (kind : CircuitKind) :
    Finset (Fin ℓz → E) :=
  univ.filter fun point => ∃ a w c, o.first kind = some (a, w, c) ∧
    w ≠ sysMessage S.generator c ∧ point ∈ consistencyHolds S.generator w c

/-- **The bad set of the consistency point**, fixed by the first table. -/
noncomputable def pointBad (o : R.CloseOpening) : Finset (Fin ℓz → E) :=
  S.kindPointBad o .light ∪ S.kindPointBad o .refresh

open Classical in
/-- The batching challenges at which a kind's false claim on its two tables is accepted, for a
consistency point outside that kind's bad set. -/
noncomputable def kindBatchBad (o : R.CloseOpening) (point : Fin ℓz → E) (b : R.CloseBody Ds)
    (kind : CircuitKind) : Finset E :=
  univ.filter fun batch => ∃ a w c, o.first kind = some (a, w, c) ∧
    ¬ JointClaim S.generator (R.steps kind).step.code w c a.claim.α a.claim.μ
        (R.spotPlaces Ds O kind a w) (b.symbols kind) ∧
      (w ≠ sysMessage S.generator c → point ∉ consistencyHolds S.generator w c) ∧
      jointAccepts S.generator w c a.claim.α a.claim.μ (R.spotPlaces Ds O kind a w)
        (b.symbols kind) point batch

/-- **The bad set of the batching challenge**, fixed by both tables and the point. -/
noncomputable def batchBad (o : R.CloseOpening) (point : Fin ℓz → E) (b : R.CloseBody Ds) :
    Finset E :=
  S.kindBatchBad o point b .light ∪ S.kindBatchBad o point b .refresh

/-- **The sum-check of a kind's bundled-system claim.** For a kind with a hash accumulator:
`ℓ₀ + ℓ₁` rounds from the claimed `η`, with round polynomials over `K` and challenges in `E`;
then the prover names the values, and the verifier checks the final claim against
`bundleEnd`. A kind with no accumulator has no sum-check. -/
noncomputable def bundlePart (T : R.CloseTranscript Ds E) (kind : CircuitKind) :
    Game (Option (List E × (Fin S.named → K))) :=
  match T.opening.first kind with
  | none => .pure (some ([], 0))
  | some f =>
    Game.bind (subfieldSumcheck S.bundleDegree (S.bundleRound T kind) (ℓ₀ + ℓ₁) []
      f.1.claim.η) fun
      | none => .pure none
      | some pv => .recv (Fin S.named → K) fun v =>
          .pure (if pv.2 = S.bundleEnd (T.view O) kind pv.1 v then some (pv.1, v) else none)

/-- The two kinds' results as one function of the kind. -/
def bundles {α : Type} (light refresh : α) : CircuitKind → α
  | .light => light
  | .refresh => refresh

/-- **The argument on the two tables**: each kind's bundled sum-check, then the direct game on
the register. -/
noncomputable def argument (T : R.CloseTranscript Ds E) : Game Bool :=
  Game.bind (S.bundlePart T .light) fun
    | none => .pure false
    | some light => Game.bind (S.bundlePart T .refresh) fun
      | none => .pure false
      | some refresh =>
        jointGame (S.batches (T.view O) (bundles light refresh)) S.owner
          (S.weights (T.view O) (bundles light refresh)) (S.table T.opening T.body) S.wVars

/-- **The compression game of the direct close.** -/
noncomputable def game : Game (Option (R.CloseTranscript Ds E)) :=
  .recv (Option R.CloseOpening) fun
    | none => .pure none
    | some o => .draw (Fin ℓz → E) (S.pointBad o) fun point =>
      .recv (Option (R.CloseBody Ds)) fun
        | none => .pure none
        | some b => .draw E (S.batchBad o point b) fun batch =>
          Game.bind (S.argument ⟨o, point, b, batch⟩) fun ok =>
            .pure (if ok then some ⟨o, point, b, batch⟩ else none)

/-- **The sizes of the game's draws**, each at most `ε`: the consistency point, the batching
challenge, a round of a bundled sum-check, a draw of a batched fresh sum-check, and a draw of
the scalar main sum-check. -/
structure Fits (ε : ℝ) : Prop where
  nonneg : 0 ≤ ε
  point : ((2 * ℓz : ℕ) : ℝ) / Fintype.card E ≤ ε
  batch : (((Ds .light).queries + (Ds .refresh).queries + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε
  bundle : (S.bundleDegree : ℝ) / Fintype.card E ≤ ε
  fresh : ∀ V β g, (((S.batches V β g).n + (S.batches V β g).d + (S.batches V β g).members : ℕ) :
    ℝ) / Fintype.card E ≤ ε
  main : ((S.lanes + S.values + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε

end DirectCloseCompression

namespace DirectCloseCompression

variable {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} [Fintype E] [DecidableEq E]
  (S : R.DirectCloseCompression Ds O E)

/-- On a path that avoids the bad sets, an accepted bundled sum-check whose named values are
the true ones shows the bundled-system claim. -/
theorem bundlePart_avoids (T : R.CloseTranscript Ds E) (kind : CircuitKind) :
    (S.bundlePart T kind).Avoids fun res => ∀ β, res = some β → ∀ a w c,
      T.opening.first kind = some (a, w, c) → β.2 = S.bundleNamed T kind β.1 →
        (R.steps kind).step.system.bundle a.claim.τ a.claim.x w = a.claim.η := by
  unfold bundlePart
  rcases hfirst : T.opening.first kind with _ | f
  · intro β _ a w c h
    cases h
  · dsimp only
    rw [avoids_bind]
    have sound := subfieldSumcheck_avoids (E := E) S.bundleDegree (ℓ₀ + ℓ₁) (S.bundleTruth T kind)
      (S.bundleRound T kind) (S.bundle_rounds T kind) (ℓ₀ + ℓ₁) [] f.1.claim.η (by simp)
    have ends := subfieldSumcheck_ends (E := E) S.bundleDegree (S.bundleRound T kind) (ℓ₀ + ℓ₁) []
      f.1.claim.η
    refine (sound.and_ends ends).mono fun res ⟨transfer, length⟩ => ?_
    rcases res with _ | ⟨point, final⟩
    · intro β h
      cases h
    · intro v β hβ a w c h named
      dsimp only at hβ
      split_ifs at hβ with checked
      obtain rfl := Option.some.inj hβ
      obtain rfl : f = (a, w, c) := Option.some.inj h
      obtain ⟨cs, rfl, hcs⟩ := length point final rfl
      by_contra differ
      refine transfer _ final rfl ?_ ?_
      · rw [show embed (K := K) ([] : List E) = [] from rfl,
          S.bundle_start T kind a w c (by rw [hfirst])]
        exact fun h => differ h.symm
      · dsimp only at named
        rw [S.bundle_end T kind _ (by simpa using hcs), ← named]
        exact checked

/-- Each draw of a bundled sum-check has density at most `bundleDegree / |E|`. -/
theorem bundlePart_densityLe (T : R.CloseTranscript Ds E) (kind : CircuitKind) :
    (S.bundlePart T kind).DensityLe (S.bundleDegree / Fintype.card E) := by
  unfold bundlePart
  rcases T.opening.first kind with _ | f
  · trivial
  · dsimp only
    refine densityLe_bind (subfieldSumcheck_densityLe (E := E) S.bundleDegree (ℓ₀ + ℓ₁)
      (S.bundleRound T kind) (S.bundle_rounds T kind).degree (ℓ₀ + ℓ₁) [] f.1.claim.η (by simp))
      (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun res _ => ?_
    rcases res with _ | pv
    · trivial
    · exact fun _ => trivial

/-- **What an accepted argument shows of the two tables**, on a path that avoids the bad sets:
the lanes' checks, the paths, the check on each accumulator's two tables, and each bundled
claim. -/
theorem argument_avoids (T : R.CloseTranscript Ds E) :
    (S.argument T).Avoids fun ok => ok = true →
      LaneChecked T ∧ PathsOpen O T ∧ JointAccepted S.generator O T ∧ Bundled T := by
  unfold argument
  rw [avoids_bind]
  refine (S.bundlePart_avoids T .light).mono fun light hl => ?_
  rcases light with _ | light
  · exact fun h => nomatch h
  · dsimp only
    rw [avoids_bind]
    refine (S.bundlePart_avoids T .refresh).mono fun refresh hr => ?_
    rcases refresh with _ | refresh
    · exact fun h => nomatch h
    · dsimp only
      refine (jointGame_avoids _ S.owner _ _ (S.degrees _ _) (S.routing _ _)).mono
        fun ok cleared accepted => ?_
      obtain ⟨lanes, paths, joint, named⟩ := S.binds T _ (cleared accepted)
      refine ⟨lanes, paths, joint, fun kind a w c h => ?_⟩
      cases kind
      · exact hl light rfl a w c h (named .light a w c h)
      · exact hr refresh rfl a w c h (named .refresh a w c h)

/-- Each draw of the argument has density at most `ε`. -/
theorem argument_densityLe {ε : ℝ} (fits : S.Fits ε) (T : R.CloseTranscript Ds E) :
    (S.argument T).DensityLe ε := by
  unfold argument
  refine densityLe_bind ((S.bundlePart_densityLe T .light).mono fits.bundle)
    (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun light _ => ?_
  rcases light with _ | light
  · trivial
  · dsimp only
    refine densityLe_bind ((S.bundlePart_densityLe T .refresh).mono fits.bundle)
      (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun refresh _ => ?_
    rcases refresh with _ | refresh
    · trivial
    · exact jointGame_densityLe _ S.owner _ _ (S.degrees _ _) (S.positive _ _)
        (fits.fresh _ _) fits.main

/-- A kind's bad points number at most `ℓz · |E|^(ℓz − 1)`. -/
theorem card_kindPointBad_le (o : R.CloseOpening) (kind : CircuitKind) :
    (S.kindPointBad o kind).card ≤ ℓz * Fintype.card E ^ (ℓz - 1) := by
  classical
  unfold kindPointBad
  rcases hfirst : o.first kind with _ | ⟨a, w, c⟩
  · rw [filter_false_of_mem fun point _ ⟨_, _, _, h, _⟩ => nomatch h]
    exact Nat.zero_le _
  · by_cases hw : w = sysMessage S.generator c
    · rw [filter_false_of_mem fun point _ ⟨a', w', c', h, hne, _⟩ => by
        obtain ⟨-, rfl, rfl⟩ : a = a' ∧ w = w' ∧ c = c' := by
          simpa using Option.some.inj h
        exact hne hw]
      exact Nat.zero_le _
    · refine (card_le_card fun point hpoint => ?_).trans (card_consistencyHolds_le (E := E) hw)
      obtain ⟨a', w', c', h, -, inside⟩ := (mem_filter.mp hpoint).2
      obtain ⟨-, rfl, rfl⟩ : a = a' ∧ w = w' ∧ c = c' := by simpa using Option.some.inj h
      exact inside

/-- The consistency point's bad set has density at most `2 ℓz / |E|`. -/
theorem pointBad_density (o : R.CloseOpening) :
    ((S.pointBad o).card : ℝ) / Fintype.card (Fin ℓz → E) ≤
      ((2 * ℓz : ℕ) : ℝ) / Fintype.card E := by
  have card : (S.pointBad o).card ≤ 2 * (ℓz * Fintype.card E ^ (ℓz - 1)) := by
    refine (card_union_le _ _).trans ?_
    have light := S.card_kindPointBad_le o .light
    have refresh := S.card_kindPointBad_le o .refresh
    omega
  have hE : (0 : ℝ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  rw [Fintype.card_fun, Fintype.card_fin, Nat.cast_pow, div_le_div_iff₀ (by positivity) hE]
  have scaled : (S.pointBad o).card * Fintype.card E ≤ 2 * ℓz * Fintype.card E ^ ℓz := by
    rcases Nat.eq_zero_or_pos ℓz with rfl | pos
    · have : (S.pointBad o).card = 0 := by simpa using card
      simp [this]
    · calc (S.pointBad o).card * Fintype.card E
          ≤ 2 * (ℓz * Fintype.card E ^ (ℓz - 1)) * Fintype.card E :=
            Nat.mul_le_mul_right _ card
        _ = 2 * ℓz * Fintype.card E ^ ℓz := by
            rw [mul_assoc, mul_assoc, ← pow_succ, Nat.sub_add_cancel pos, mul_assoc]
  exact_mod_cast scaled

omit [DecidableEq K] in
/-- A kind's bad batching challenges number at most its positions and one. -/
theorem card_kindBatchBad_le (o : R.CloseOpening) (point : Fin ℓz → E) (b : R.CloseBody Ds)
    (kind : CircuitKind) : (S.kindBatchBad o point b kind).card ≤ (Ds kind).queries + 1 := by
  classical
  unfold kindBatchBad
  rcases hfirst : o.first kind with _ | ⟨a, w, c⟩
  · rw [filter_false_of_mem fun batch _ ⟨_, _, _, h, _⟩ => nomatch h]
    exact Nat.zero_le _
  · by_cases claim : JointClaim S.generator (R.steps kind).step.code w c a.claim.α a.claim.μ
        (R.spotPlaces Ds O kind a w) (b.symbols kind) ∨
        ¬ (w ≠ sysMessage S.generator c → point ∉ consistencyHolds S.generator w c)
    · rw [filter_false_of_mem fun batch _ ⟨a', w', c', h, false_claim, good, _⟩ => by
        obtain ⟨rfl, rfl, rfl⟩ : a = a' ∧ w = w' ∧ c = c' := by
          simpa using Option.some.inj h
        rcases claim with holds | bad
        · exact false_claim holds
        · exact bad good]
      exact Nat.zero_le _
    · rw [not_or, not_not] at claim
      refine (card_le_card fun batch hbatch => ?_).trans
        (card_batch_bad_le (E := E) (exists_jointForm_ne (S.evaluates kind) claim.1 claim.2))
      obtain ⟨a', w', c', h, -, -, accepted⟩ := (mem_filter.mp hbatch).2
      obtain ⟨rfl, rfl, rfl⟩ : a = a' ∧ w = w' ∧ c = c' := by simpa using Option.some.inj h
      unfold batchHolds
      exact mem_filter.mpr ⟨mem_univ _, accepted⟩

omit [DecidableEq K] in
/-- The batching challenge's bad set has density at most the two kinds' positions and two, over
`|E|`. -/
theorem batchBad_density (o : R.CloseOpening) (point : Fin ℓz → E) (b : R.CloseBody Ds) :
    ((S.batchBad o point b).card : ℝ) / Fintype.card E ≤
      (((Ds .light).queries + (Ds .refresh).queries + 2 : ℕ) : ℝ) / Fintype.card E := by
  refine div_le_div_of_nonneg_right ?_ (by positivity)
  have card : (S.batchBad o point b).card ≤ (Ds .light).queries + (Ds .refresh).queries + 2 := by
    refine (card_union_le _ _).trans ?_
    have light := S.card_kindBatchBad_le o point b .light
    have refresh := S.card_kindBatchBad_le o point b .refresh
    omega
  exact_mod_cast card

/-- **On each path of the game that avoids the bad sets, the clear final verifier accepts the
clear claim of an accepted transcript's two tables** on `O`. -/
theorem game_avoids :
    S.game.Avoids fun res => ∀ T, res = some T → R.DirectCloseAccepts Ds O T.claim := by
  classical
  rintro (_ | o)
  · intro T h
    cases h
  intro point point_good
  rintro (_ | b)
  · intro T h
    cases h
  intro batch batch_good
  dsimp only
  rw [avoids_bind]
  refine (S.argument_avoids ⟨o, point, b, batch⟩).mono fun ok shown T hT => ?_
  split_ifs at hT with accepted
  obtain rfl := Option.some.inj hT
  obtain ⟨lanes, paths, joint, bundled⟩ := shown accepted
  refine directCloseAccepts_of_checks (g := S.generator) lanes paths bundled
    fun kind a w c h => ?_
  by_contra false_claim
  have consistent : w ≠ sysMessage S.generator c →
      point ∉ consistencyHolds S.generator w c := fun differs inside => by
    apply point_good
    have member : point ∈ S.kindPointBad o kind :=
      mem_filter.mpr ⟨mem_univ _, a, w, c, h, differs, inside⟩
    cases kind
    · exact mem_union_left _ member
    · exact mem_union_right _ member
  apply batch_good
  have member : batch ∈ S.kindBatchBad o point b kind :=
    mem_filter.mpr ⟨mem_univ _, a, w, c, h, false_claim, consistent, joint kind a w c h⟩
  cases kind
  · exact mem_union_left _ member
  · exact mem_union_right _ member

/-- **Each draw of the game has density at most `ε`.** -/
theorem game_densityLe {ε : ℝ} (fits : S.Fits ε) : S.game.DensityLe ε := by
  rintro (_ | o)
  · trivial
  refine ⟨(S.pointBad_density o).trans fits.point, fun point => ?_⟩
  rintro (_ | b)
  · trivial
  refine ⟨(S.batchBad_density o point b).trans fits.batch, fun batch => ?_⟩
  exact densityLe_bind (S.argument_densityLe fits _)
    (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun _ _ => trivial

/-- **Knowledge of the compression game with ideal openings.** In the state-restoration
experiment with `Q` queries, the verifier accepts two tables whose clear claim the clear final
verifier `DirectCloseAccepts` rejects on `O` with probability at most `Q · ε`. The extractor
reads the two tables and does not rewind. -/
theorem sound {ε : ℝ} (fits : S.Fits ε) (st : Strategy (Option (Option (R.CloseTranscript Ds E))))
    (Q : ℕ) :
    prob st (restore S.game Q [])
        (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
          R.DirectCloseAccepts Ds O T.claim) ≤ Q * ε :=
  restore_sound S.game st (fun res => ∀ T, res = some T → R.DirectCloseAccepts Ds O T.claim) ε
    S.game_avoids (S.game_densityLe fits) fits.nonneg Q

end DirectCloseCompression

/-- **The verifier accepts a statement that has no accepted clear claim** on `O`: a result of
the game's experiment with an accepted transcript such that the clear final verifier accepts no
claim of the transcript's step count and states. -/
def CloseForged (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (res : Option (Option (R.CloseTranscript Ds E))) : Prop :=
  ¬ ∀ a, res = some a → ∀ T, a = some T →
    ∃ claim : R.DirectCloseClaim Ds, claim.statement = T.claim.statement ∧
      R.DirectCloseAccepts Ds O claim

namespace DirectCloseCompression

variable {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} [Fintype E] [DecidableEq E]
  (S : R.DirectCloseCompression Ds O E)

/-- With ideal openings, the verifier accepts a statement with no accepted clear claim with
probability at most `Q · ε`. -/
theorem sound_forged {ε : ℝ} (fits : S.Fits ε)
    (st : Strategy (Option (Option (R.CloseTranscript Ds E)))) (Q : ℕ) :
    prob st (restore S.game Q []) (CloseForged O) ≤ Q * ε :=
  (prob_mono st _ fun _ forged clear =>
    forged fun a ha T hT => ⟨T.claim, rfl, clear a ha T hT⟩).trans (S.sound fits st Q)

/-- **Knowledge of the compression game with Akita's openings.** Under DR-028's opening
knowledge for this game and the event `CloseForged`, with the error `εAkita`, each prover with
Akita's openings makes the verifier accept a statement with no accepted clear claim with
probability at most `Q · ε + εAkita`. -/
theorem real_sound {ε : ℝ} (fits : S.Fits ε) {Real : Type} (winsOf : Real → ℝ) (Q : ℕ)
    (εAkita : ℝ) (akita : OpeningKnowledge S.game winsOf (CloseForged O) Q εAkita)
    (real : Real) : winsOf real ≤ Q * ε + εAkita :=
  OpeningKnowledge.transfer akita (fun st => S.sound_forged fits st Q) real

end DirectCloseCompression

/-! ## Completeness at the level of the claims -/

section Honest

variable (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
  (p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds))
  (coeffs : CircuitKind → Fin (2 ^ ℓz) → K)

omit [Fact q.Prime] in
/-- **The honest first table** for a clear claim with the proof `p`: the claim's statement, and
each accumulator with its message and the coefficients `coeffs` of the message's interpolant. -/
def honestOpening (steps : ℕ) (z0 zn : R.types.State) : R.CloseOpening :=
  ⟨steps, z0, zn, fun kind => (p.close.acc kind).map fun aW => (aW.1, aW.2.msg, coeffs kind)⟩

omit [Fact q.Prime] in
/-- **The honest main table**: the proof's running instance and uncertified steps, each
accumulator's paths, and the symbols of each message's codeword at the opened positions. -/
def honestBody : R.CloseBody Ds :=
  ⟨p.running, p.close.pending, p.close.last,
    fun kind j => match p.close.acc kind with
      | some aW => aW.2.paths j
      | none => [],
    fun kind j => match p.close.acc kind with
      | some aW => (R.steps kind).step.code.encode aW.2.msg
          (R.spotPlaces Ds O kind aW.1 aW.2.msg j)
      | none => 0⟩

/-- The honest transcript at a consistency point and a batching challenge. -/
def honest (steps : ℕ) (z0 zn : R.types.State) (point : Fin ℓz → E) (batch : E) :
    R.CloseTranscript Ds E :=
  ⟨honestOpening p coeffs steps z0 zn, point, honestBody O p, batch⟩

omit [NeZero q] [Field E] [Algebra E K] [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] in
/-- The honest transcript's clear claim is the claim. -/
theorem honest_claim (steps : ℕ) (z0 zn : R.types.State) (point : Fin ℓz → E) (batch : E) :
    (honest O p coeffs steps z0 zn point batch).claim = ⟨steps, z0, zn, some p⟩ := by
  obtain ⟨running, pending, last, acc⟩ := p
  unfold honest honestOpening honestBody CloseTranscript.claim
  dsimp only
  refine congrArg (fun acc' => (⟨steps, z0, zn, some ⟨running, ⟨pending, last, acc'⟩⟩⟩ :
    R.DirectCloseClaim Ds)) (funext fun kind => ?_)
  generalize acc kind = x
  rcases x with _ | ⟨a, W⟩ <;> rfl

variable {O p coeffs}

omit [DecidableEq K] in
/-- **Completeness at the level of the claims.** For a claim that the clear final verifier
accepts on `O`, and coefficients of which each accumulator's message is the systematic message,
the honest transcript at every consistency point and batching challenge has the five parts that
the argument shows, and the check on each accumulator's two tables accepts. -/
theorem honest_checks {g : K} (evaluates : ∀ kind, EvaluatesOn g (R.steps kind).step.code)
    {steps : ℕ} {z0 zn : R.types.State}
    (accepts : R.DirectCloseAccepts Ds O ⟨steps, z0, zn, some p⟩)
    (systematic : ∀ kind a W, p.close.acc kind = some (a, W) →
      W.msg = sysMessage g (coeffs kind)) (point : Fin ℓz → E) (batch : E) :
    LaneChecked (honest O p coeffs steps z0 zn point batch) ∧
      PathsOpen O (honest O p coeffs steps z0 zn point batch) ∧
      Bundled (honest O p coeffs steps z0 zn point batch) ∧
      JointClaimed g O (honest O p coeffs steps z0 zn point batch) ∧
      JointAccepted g O (honest O p coeffs steps z0 zn point batch) := by
  obtain ⟨checks, decided⟩ := (R.directCloseAccepts_iff O _).mp accepts
  obtain ⟨spot, short⟩ := decided p rfl
  have each : ∀ kind a w c,
      (honest O p coeffs steps z0 zn point batch).opening.first kind = some (a, w, c) →
      ∃ W, p.close.acc kind = some (a, W) ∧ W.msg = w ∧ c = coeffs kind := by
    intro kind a w c h
    change (p.close.acc kind).map (fun aW => (aW.1, aW.2.msg, coeffs kind)) = some (a, w, c) at h
    rcases hacc : p.close.acc kind with _ | ⟨a', W⟩
    · rw [hacc] at h
      cases h
    · rw [hacc] at h
      obtain ⟨rfl, rfl, rfl⟩ : a' = a ∧ W.msg = w ∧ coeffs kind = c := by
        simpa using Option.some.inj h
      exact ⟨W, rfl, rfl, rfl⟩
  have accepted : ∀ kind a W, p.close.acc kind = some (a, W) →
      (R.steps kind).SpotAcceptsOn (Ds kind) O a W := fun kind a W hacc =>
    (CompiledStep.run_spotDecideM _ _ _ _ _).mp (spot kind a W hacc)
  have paths_eq : ∀ kind a W, p.close.acc kind = some (a, W) → ∀ j,
      (honest O p coeffs steps z0 zn point batch).body.paths kind j = W.paths j := by
    intro kind a W hacc j
    change (match p.close.acc kind with
      | some aW => aW.2.paths j
      | none => []) = _
    rw [hacc]
  have symbols_eq : ∀ kind a W, p.close.acc kind = some (a, W) → ∀ j,
      (honest O p coeffs steps z0 zn point batch).body.symbols kind j =
        (R.steps kind).step.code.encode W.msg (R.spotPlaces Ds O kind a W.msg j) := by
    intro kind a W hacc j
    change (match p.close.acc kind with
      | some aW => (R.steps kind).step.code.encode aW.2.msg
          (R.spotPlaces Ds O kind aW.1 aW.2.msg j)
      | none => 0) = _
    rw [hacc]
  have claimed : JointClaimed g O (honest O p coeffs steps z0 zn point batch) := by
    intro kind a w c h
    obtain ⟨W, hacc, rfl, rfl⟩ := each kind a _ c h
    obtain ⟨-, -, -, w', encoded, evaluation, -⟩ := accepted kind a W hacc
    obtain rfl := (R.steps kind).step.code.injective encoded
    exact ⟨systematic kind a W hacc, evaluation 0, fun j => (symbols_eq kind a W hacc j).symm⟩
  refine ⟨⟨?_, short⟩, ?_, ?_, claimed, fun kind a w c h =>
    jointAccepts_of_claim (evaluates kind) (claimed kind a w c h) point batch⟩
  · rw [honest_claim]
    exact checks
  · intro kind a w c h
    obtain ⟨W, hacc, rfl, rfl⟩ := each kind a _ c h
    obtain ⟨heights, verifies, directions, -⟩ := accepted kind a W hacc
    refine ⟨fun j => ?_, fun j => ?_, fun j => ?_⟩
    · rw [paths_eq kind a W hacc]
      exact heights j
    · rw [paths_eq kind a W hacc, symbols_eq kind a W hacc]
      exact verifies j
    · rw [paths_eq kind a W hacc]
      exact directions j
  · intro kind a w c h
    obtain ⟨W, hacc, rfl, rfl⟩ := each kind a _ c h
    obtain ⟨-, -, -, w', encoded, -, bundled⟩ := accepted kind a W hacc
    obtain rfl := (R.steps kind).step.code.injective encoded
    exact bundled

end Honest

namespace DirectCloseCompression

variable {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} [Fintype E] [DecidableEq E]
  (S : R.DirectCloseCompression Ds O E)

omit [DecidableEq K] in
/-- **No challenge is bad for the honest prover.** For the honest tables of an accepted clear
claim, the consistency point's bad set and the batching challenge's bad set are empty. -/
theorem honest_off_bad {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    {coeffs : CircuitKind → Fin (2 ^ ℓz) → K} {steps : ℕ} {z0 zn : R.types.State}
    (accepts : R.DirectCloseAccepts Ds O ⟨steps, z0, zn, some p⟩)
    (systematic : ∀ kind a W, p.close.acc kind = some (a, W) →
      W.msg = sysMessage S.generator (coeffs kind)) (point : Fin ℓz → E) :
    S.pointBad (honestOpening p coeffs steps z0 zn) = ∅ ∧
      S.batchBad (honestOpening p coeffs steps z0 zn) point (honestBody O p) = ∅ := by
  classical
  have claimed := (honest_checks (E := E) S.evaluates accepts systematic point 0).2.2.2.1
  constructor
  · refine union_eq_empty.mpr ⟨?_, ?_⟩ <;>
    · refine filter_false_of_mem fun candidate _ ⟨a, w, c, h, differs, _⟩ => differs ?_
      exact (claimed _ a w c h).1
  · refine union_eq_empty.mpr ⟨?_, ?_⟩ <;>
    · refine filter_false_of_mem fun candidate _ ⟨a, w, c, h, false_claim, _⟩ => false_claim ?_
      exact claimed _ a w c h

end DirectCloseCompression

/-! ## A run with no hash accumulator -/

namespace DirectCloseCompression

variable {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} [Fintype E] [DecidableEq E]
  (S : R.DirectCloseCompression Ds O E)

/-- **With no hash accumulator the argument is DR-034's direct game.** For two tables with no
accumulator of either kind, the argument on them is `DirectFresh.jointGame` on the register and
the packed table, with no sum-check before it. -/
theorem argument_of_no_accumulator (T : R.CloseTranscript Ds E)
    (absent : ∀ kind, T.opening.first kind = none) :
    S.argument T =
      jointGame (S.batches (T.view O) (bundles ([], 0) ([], 0))) S.owner
        (S.weights (T.view O) (bundles ([], 0) ([], 0))) (S.table T.opening T.body) S.wVars := by
  unfold argument bundlePart
  rw [absent .light, absent .refresh]
  rfl

omit [DecidableEq K] in
/-- **With no hash accumulator neither challenge has a bad value**: the consistency point and
the batching challenge bind nothing, and a verifier need not draw them. -/
theorem bad_of_no_accumulator (o : R.CloseOpening) (absent : ∀ kind, o.first kind = none)
    (point : Fin ℓz → E) (b : R.CloseBody Ds) :
    S.pointBad o = ∅ ∧ S.batchBad o point b = ∅ := by
  classical
  constructor <;> refine union_eq_empty.mpr ⟨?_, ?_⟩ <;>
    exact filter_false_of_mem fun candidate _ ⟨a, w, c, h, _⟩ => by
      rw [absent] at h
      cases h

end DirectCloseCompression

namespace DirectCloseCompression

variable {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} [Fintype E] [DecidableEq E]
  (S : R.DirectCloseCompression Ds O E)

/-- With no hash accumulator: the argument is the direct game, and neither challenge of the
transcript has a bad value. -/
theorem no_accumulator (T : R.CloseTranscript Ds E)
    (absent : ∀ kind, T.opening.first kind = none) :
    S.argument T =
        jointGame (S.batches (T.view O) (bundles ([], 0) ([], 0))) S.owner
          (S.weights (T.view O) (bundles ([], 0) ([], 0))) (S.table T.opening T.body) S.wVars ∧
      S.pointBad T.opening = ∅ ∧ S.batchBad T.opening T.point T.body = ∅ :=
  ⟨S.argument_of_no_accumulator T absent, S.bad_of_no_accumulator T.opening absent _ _⟩

omit [DecidableEq K] in
/-- **Completeness at the level of the claims, in one statement**: the honest transcript holds
the accepted claim, has the five parts at every challenge, and no challenge is bad. -/
theorem honest_complete {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    {coeffs : CircuitKind → Fin (2 ^ ℓz) → K} {steps : ℕ} {z0 zn : R.types.State}
    (accepts : R.DirectCloseAccepts Ds O ⟨steps, z0, zn, some p⟩)
    (systematic : ∀ kind a W, p.close.acc kind = some (a, W) →
      W.msg = sysMessage S.generator (coeffs kind)) (point : Fin ℓz → E) (batch : E) :
    (honest O p coeffs steps z0 zn point batch).claim = ⟨steps, z0, zn, some p⟩ ∧
      (LaneChecked (honest O p coeffs steps z0 zn point batch) ∧
        PathsOpen O (honest O p coeffs steps z0 zn point batch) ∧
        Bundled (honest O p coeffs steps z0 zn point batch) ∧
        JointClaimed S.generator O (honest O p coeffs steps z0 zn point batch) ∧
        JointAccepted S.generator O (honest O p coeffs steps z0 zn point batch)) ∧
      S.pointBad (honestOpening p coeffs steps z0 zn) = ∅ ∧
      S.batchBad (honestOpening p coeffs steps z0 zn) point (honestBody O p) = ∅ :=
  ⟨honest_claim O p coeffs steps z0 zn point batch,
    honest_checks S.evaluates accepts systematic point batch,
    S.honest_off_bad accepts systematic point⟩

end DirectCloseCompression

/-! ## Composition with a bound for the clear verifier -/

/-- The probability of either of two events is at most the sum of their probabilities. -/
theorem prob_or_le {α : Type} (st : Strategy α) (g : Game α) (first second : α → Prop) :
    prob st g (fun a => first a ∨ second a) ≤ prob st g first + prob st g second := by
  classical
  induction g with
  | pure a =>
      simp only [prob]
      by_cases hf : first a <;> by_cases hs : second a <;> simp [hf, hs]
  | draw C bad next ih =>
      simp only [prob]
      rw [← Finset.expect_add_distrib]
      exact Finset.expect_le_expect fun c _ => ih c
  | recv M next ih => exact ih _

namespace DirectCloseCompression

variable {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} [Fintype E] [DecidableEq E]
  (S : R.DirectCloseCompression Ds O E)

/-- **The verifier accepts two tables whose clear claim fails**: a result of the game's
experiment with an accepted transcript whose clear claim has the property `Fails`. -/
def AcceptsFailing (Fails : R.DirectCloseClaim Ds → Prop)
    (res : Option (Option (R.CloseTranscript Ds E))) : Prop :=
  ∃ T, res = some (some T) ∧ Fails T.claim

/-- **The clear verifier accepts the two tables' clear claim, and the claim fails**: as
`AcceptsFailing`, with `DirectCloseAccepts` on `O` of the clear claim. This is an event of the
clear verifier's own experiment: a clear claim that it accepts on `O` and that fails. -/
def ClearAcceptsFailing (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (Fails : R.DirectCloseClaim Ds → Prop)
    (res : Option (Option (R.CloseTranscript Ds E))) : Prop :=
  ∃ T, res = some (some T) ∧ R.DirectCloseAccepts Ds O T.claim ∧ Fails T.claim

/-- **Composition with ideal openings.** For every property `Fails` of a clear claim, such as
that an extractor returns no valid run from it: the verifier of the game accepts two tables
whose clear claim fails with probability at most `Q · ε` more than the probability that the
clear verifier accepts that claim on `O` and it fails. -/
theorem composed {ε : ℝ} (fits : S.Fits ε) (Fails : R.DirectCloseClaim Ds → Prop)
    (st : Strategy (Option (Option (R.CloseTranscript Ds E)))) (Q : ℕ) :
    prob st (restore S.game Q []) (AcceptsFailing Fails) ≤
      Q * ε + prob st (restore S.game Q []) (ClearAcceptsFailing O Fails) := by
  classical
  refine (prob_mono st _ (E' := fun res =>
    (¬ ∀ a, res = some a → ∀ T, a = some T → R.DirectCloseAccepts Ds O T.claim) ∨
      ClearAcceptsFailing O Fails res) fun res ⟨T, hres, fails⟩ => ?_).trans
    ((prob_or_le st _ _ _).trans (add_le_add_left (S.sound fits st Q) _))
  by_cases clear : R.DirectCloseAccepts Ds O T.claim
  · exact Or.inr ⟨T, hres, clear, fails⟩
  · exact Or.inl fun all => clear (all _ hres T rfl)

/-- **Composition with Akita's openings.** Under DR-028's opening knowledge for this game and
the event `AcceptsFailing Fails`, with the error `εAkita`: if the clear verifier accepts on `O`
a failing clear claim of the game's two tables with probability at most `δ` for every strategy,
then each prover with Akita's openings makes the verifier accept a failing claim with
probability at most `Q · ε + δ + εAkita`. The three terms stay apart: the game's, the clear
verifier's and the opening's. -/
theorem composed_real {ε δ : ℝ} (fits : S.Fits ε) (Fails : R.DirectCloseClaim Ds → Prop)
    {Real : Type} (winsOf : Real → ℝ) (Q : ℕ) (εAkita : ℝ)
    (akita : OpeningKnowledge S.game winsOf (AcceptsFailing Fails) Q εAkita)
    (clear : ∀ st, prob st (restore S.game Q []) (ClearAcceptsFailing O Fails) ≤ δ)
    (real : Real) : winsOf real ≤ Q * ε + δ + εAkita :=
  OpeningKnowledge.transfer akita
    (fun st => (S.composed fits Fails st Q).trans (add_le_add_right (clear st) _)) real

omit [DecidableEq K] in
/-- **The draws fit when every size is at most `bound`** and `bound / |E| ≤ ε`. -/
theorem Fits.of_sizes {bound : ℕ} {ε : ℝ} (size : (bound : ℝ) / Fintype.card E ≤ ε)
    (point : 2 * ℓz ≤ bound)
    (batch : (Ds .light).queries + (Ds .refresh).queries + 2 ≤ bound)
    (bundle : S.bundleDegree ≤ bound)
    (fresh : ∀ V β g,
      (S.batches V β g).n + (S.batches V β g).d + (S.batches V β g).members ≤ bound)
    (main : S.lanes + S.values + 2 ≤ bound) : S.Fits ε := by
  have under {x : ℕ} (le : x ≤ bound) : (x : ℝ) / Fintype.card E ≤ ε :=
    (div_le_div_of_nonneg_right (Nat.cast_le.mpr le) (Nat.cast_nonneg _)).trans size
  exact ⟨le_trans (by positivity) size, under point, under batch, under bundle,
    fun V β g => under (fresh V β g), under main⟩

end DirectCloseCompression

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
