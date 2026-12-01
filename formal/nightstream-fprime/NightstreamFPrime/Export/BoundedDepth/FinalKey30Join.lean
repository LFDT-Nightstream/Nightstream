import NightstreamFPrime.Export.BoundedDepth.FinalKey30All
import NightstreamFPrime.Spec.Compression.Akita.Key30Shift
import NightstreamFPrime.Spec.Compression.Akita.Replay.Sound30
import NightstreamFPrime.Spec.Compression.Akita.Replay.Join30Public

/-! The opening of the final verifier over `crates/ns-compress/artifacts/key30.aks` for the tower
data of the byte verifier (SPEC.md Algorithm 10; Akita, ePrint 2026/1983, revision of 2026-11-23,
Section 9 with Lemma 9.1, Figure 4 and Section 8.2).

- `finalRoot setup shape` is the stage `Compose.root` of the batching root of the opening: the
  draws of Π_CCS on the fresh instance, of `τ` and of `Compression.Verifier.back` (`root_eq`).
- `joinTower member pub blocks total stage` is the tower data `Replay.tower30` of the public input
  `pub` with the setup prefix `flat30 pub`, so its honest preprocessing `Key30.Tower.preprocessed`
  is `tower30` (`joinTower_preprocessed`). `joinTower_shared`: it has `Key30.Tower.Shared`.
- `joinOpening` is the `Opening` of a claim shape with this tower and the fold challenges of the
  terminal at the stage `finalRoot + 586`. `joinOpening_staged`: the hypothesis `opening` of
  `Opening.Drawn`, `Key30.Tower.Staged` at the stage `Compose.root`, holds for injective block
  maps (`Replay.Blocks30.Apart`) and `finalRoot + 586 < total`. `joinOpening_drawn`: with this,
  `Opening.Drawn` holds when the layout conditions `laid` and `row` and the hypothesis `early` on
  the commitments of `W` and `V` hold. `laid_of_ran` and `row_of_ran`: a transcript that passes the
  checks `Compose.Ran` before the opening gives `laid` and `row`.
- `joinGuard`: a closed instance for each setup, claim shape and public input with `laid` and
  `row`: the block maps `Replay.guardBlocks30`, the commitments of the zero tables of `W` and `V`,
  and `total = finalRoot + 587`.
- `ran_of_take`: `Compose.Ran` reads only the stage input of the stage `Compose.root`.
- `final_bytes_presents`: the pointwise join. For a transcript `point₀` of the stages before the
  batching root with `Compose.Ran`, when the byte verifier `runProof` accepts bytes for the public
  input `Replay.pubOf30` of `point₀`, a transcript with the stages of `point₀` before the batching
  root exists, and `Opening.accepts` of `joinOpening` accepts it: the transcript of the byte
  verifier (`Replay.verifyProof_accepts30`) after these stages (`Replay.Prefix.graft`), with the
  message before the batching root of `point₀` (`Replay.presentsAt30_restart`), and the shift of
  the verifier of the opening (`Key30.noteTower_links_shift`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FinalKey30

open NightstreamFPrime.Spec.Compression.Akita.Replay (CodeSlot Public Blocks30 tower30 flat30
  Registered30 layout30 fold30 pubOf30 Fq)

open scoped BigOperators
open NightstreamFPrime.Spec NightstreamFPrime.Spec.FieldExtensionRing
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.HyperNova.Construction2
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Production
open NightstreamFPrime.Spec.Compression.Akita NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier (Mode Claims)
open NightstreamFPrime.Export.BoundedDepth.FinalAkita
open FinalCommon (laidSetup)

attribute [local instance low] Classical.propDecidable

attribute [local instance] NightstreamFPrime.Export.BoundedDepth.FinalCommon.instAlgebraZqK
  NightstreamFPrime.Export.BoundedDepth.FinalCommon.instDegree2K

variable {logicalWidth : Nat}
  {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
    RingCarrierLayout.carrierWidth logicalWidth}
  {mode : Mode}

/-- The stage of the batching root of the Akita opening of the final verifier for a setup and a
claim shape: the draws of Π_CCS on the fresh instance and of `τ`, and the draws of
`Compression.Verifier.back`. -/
noncomputable def finalRoot (setup : FinalVerifier.Setup mode logicalWidth publicFits)
    (shape : Claims logicalWidth publicFits) : ℕ :=
  (Compression.Fresh.costs CompressionFresh.oneShape 8 ++
      [Compression.Verifier.tauError (setup.params shape)]).length +
    (Compression.Verifier.backCosts (setup.verifier shape)).length

/-- `Compose.root` of the final verifier is `finalRoot`: it does not read the messages, the
commitments or the packages. -/
theorem root_eq (setup : FinalVerifier.Setup mode logicalWidth publicFits)
    (packageWidths : Fin 2 → ℕ) (step : AppState → AppWitness → AppState)
    (control : AppState → AppWitness → Fin 2) (shape : Claims logicalWidth publicFits)
    {B : Batch (Fin 3)} {Wire Coord : Type} {total : ℕ} (read : Reader Wire)
    (head : Wire → First logicalWidth publicFits)
    (bound : Prefix Wire (Option Coord → CodeSlot K) total → (g : Fin 3) → (B.shape g).Payload) :
    Compose.root (compose setup packageWidths step control shape read head bound)
      (setup.verifier shape) = finalRoot setup shape := by
  show 0 + _ + _ = _
  rw [Nat.zero_add]
  rfl

section Tower

variable {r : Key30.Row} (member : r ∈ Key30.rows) (pub : Public) {Coord : Type}
  (blocks : Blocks30 r Coord) (total stage : ℕ)

/-- The tower data of the byte verifier for the public input `pub` (`Replay.tower30`), with the
setup prefix `flat30 pub` before the padding: its honest preprocessing is `tower30`. -/
noncomputable def joinTower : Key30.Tower r member K (Key30.Wire r K) Coord total :=
  { tower30 member pub blocks.root blocks.level₁ blocks.level₂ blocks.level₃ blocks.level₄
      blocks.level₅ blocks.level₆ blocks.terminal total stage with flat := flat30 pub }

/-- The honest preprocessing of `joinTower` is the tower data `tower30` of the byte verifier. -/
theorem joinTower_preprocessed :
    (joinTower member pub blocks total stage).preprocessed =
      tower30 member pub blocks.root blocks.level₁ blocks.level₂ blocks.level₃ blocks.level₄
        blocks.level₅ blocks.level₆ blocks.terminal total stage :=
  rfl

/-- `Key30.Tower.Shared` for `joinTower`: the matrices of the root are the views of the setup
prefix, which read only its first `2^23` cells (`Key30.prefix_pad`). -/
theorem joinTower_shared : (joinTower member pub blocks total stage).Shared := by
  have shared := Replay.tower30_shared (E := K) member pub (block := blocks.root)
    (block₁ := blocks.level₁) (block₂ := blocks.level₂) (block₃ := blocks.level₃)
    (block₄ := blocks.level₄) (block₅ := blocks.level₅) (block₆ := blocks.level₆)
    (blockL := blocks.terminal) (total := total) (stage := stage)
  have same : (fun p : Fin (2 ^ Key30.setupVars) =>
      (tower30 (E := K) member pub blocks.root blocks.level₁ blocks.level₂ blocks.level₃
        blocks.level₄ blocks.level₅ blocks.level₆ blocks.terminal total stage).flat p) =
      fun p : Fin (2 ^ Key30.setupVars) => (joinTower member pub blocks total stage).flat p :=
    Key30.prefix_pad (flat30 pub)
  unfold Key30.Tower.Shared at shared ⊢
  rw [same] at shared
  exact shared

end Tower

/-- The Akita opening of the final verifier for the claim shape `shape` with the tower data
`joinTower` of the byte verifier for `pub`, the commitments `commitments` of `W` and `V`, and the
fold challenges of the terminal at the stage `stage`. -/
noncomputable def joinOpening (shape : Claims logicalWidth publicFits) {r : Key30.Row}
    (member : r ∈ Key30.rows) (pub : Public) {Coord : Type} (blocks : Blocks30 r Coord)
    {total : ℕ}
    (commitments : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) total → (g : Fin 2) →
      ((Key30.root r).shape g.succ).Payload) (stage : ℕ) :
    Opening logicalWidth publicFits (Key30.Wire r K) Coord total :=
  ⟨r, member, shape, commitments, joinTower member pub blocks total stage⟩

variable (setup : FinalVerifier.Setup mode logicalWidth publicFits) (packageWidths : Fin 2 → ℕ)
  (step : AppState → AppWitness → AppState) (control : AppState → AppWitness → Fin 2)
  (shape : Claims logicalWidth publicFits) {r : Key30.Row} (member : r ∈ Key30.rows)
  (pub : Public) {Coord : Type} (blocks : Blocks30 r Coord) {total : ℕ}
  (commitments : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) total → (g : Fin 2) →
    ((Key30.root r).shape g.succ).Payload)
  (read : Reader (Key30.Wire r K)) (head : Key30.Wire r K → First logicalWidth publicFits)

local notation "O" =>
  joinOpening shape member pub blocks commitments (finalRoot (laidSetup setup shape) shape + 586)

/-- The hypothesis `opening` of `Opening.Drawn` for `joinOpening`: `Key30.Tower.Staged` of its
honest preprocessing at the stage `Compose.root` of the final verifier, for injective block maps
and `finalRoot + 586 < total` (`Key30.noteTower_staged`, `root_eq`). -/
theorem joinOpening_staged [Fintype Coord] (apart : blocks.Apart)
    (inside : finalRoot (laidSetup setup shape) shape + 586 < total) :
    (O).tower.preprocessed.Staged ((O).tower.preprocessed_shared (joinTower_shared member pub blocks
        total _))
      (Compose.read (compose (laidSetup setup shape) packageWidths step control shape read head
        ((O).bound setup)))
      (Compose.root (compose (laidSetup setup shape) packageWidths step control shape read head
        ((O).bound setup)) ((laidSetup setup shape).verifier shape)) := by
  rw [root_eq]
  show (tower30 member pub blocks.root blocks.level₁ blocks.level₂ blocks.level₃ blocks.level₄
    blocks.level₅ blocks.level₆ blocks.terminal total
    (finalRoot (laidSetup setup shape) shape + 586)).Staged _ read _
  exact Key30.noteTower_staged _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
    apart.root apart.level₁ apart.level₂ apart.level₃ apart.level₄ apart.level₅ apart.level₆
    apart.terminal inside

/-- `Opening.Drawn` for `joinOpening`: the hypothesis `opening` holds by `joinOpening_staged`, and
the hypotheses `laid` (the shape passes the layout of step 5), `row` (`W` has the variables of the
row) and `early` (the commitment of `W` is fixed by the first message) are hypotheses here. -/
theorem joinOpening_drawn [Fintype Coord] [DecidableEq Coord] [Nonempty Coord]
    (laid : setup.Laid shape)
    (row : (FinalVerifier.Setup.params (laidSetup setup shape) shape).witnessVars = r.vars)
    (early : ∀ anchor, commitments anchor 0 = commitments (anchor.take 0) 0)
    (apart : blocks.Apart) (inside : finalRoot (laidSetup setup shape) shape + 586 < total) :
    (O).Drawn setup packageWidths step control read head
      (joinTower_shared member pub blocks total _) :=
  ⟨laid, row, early, joinOpening_staged setup packageWidths step control shape member pub blocks
    commitments read head apart inside⟩

/-- The commitments of the zero tables of `W` and `V` under the keys of the root of `joinTower`. -/
noncomputable def zeroCommitments {total : ℕ} (stage : ℕ) :
    Prefix (Key30.Wire r K) (Option (Replay.Coord30 r) → CodeSlot K) total → (g : Fin 2) →
      ((Key30.root r).shape g.succ).Payload :=
  fun _ g => (Compression.Akita.commit
    ((joinTower member pub (Replay.guardBlocks30 r) total stage).key g.succ) 0).1

/-- A closed instance of the hypotheses of the final verifier over `key30.aks` on the opening
(the guard against a vacuous statement): the wire messages are a finite type, and for each setup,
claim shape, row and public input, the opening `joinOpening` with the block maps
`Replay.guardBlocks30`, the commitments of the zero tables of `W` and `V`, and `finalRoot + 587`
stages has `Key30.Tower.Shared`, and it has `Opening.Drawn` for each reader and each decoder of the
first message when the shape passes the layout of step 5 (`laid`) and `W` has the variables of the
row (`row`). `FinalVerifier.laid_guard` (`FinalLaid.lean`) is a closed instance of `laid` and `row`
for each row. -/
theorem joinGuard (laid : setup.Laid shape)
    (row : (FinalVerifier.Setup.params (laidSetup setup shape) shape).witnessVars = r.vars)
    (read : Reader (Key30.Wire r K)) (head : Key30.Wire r K → First logicalWidth publicFits) :
    Finite (Key30.Wire r K) ∧ ∃ shared : (joinOpening shape member pub (Replay.guardBlocks30 r)
        (total := finalRoot (laidSetup setup shape) shape + 587)
        (zeroCommitments member pub (finalRoot (laidSetup setup shape) shape + 586))
        (finalRoot (laidSetup setup shape) shape + 586)).tower.Shared,
      (joinOpening shape member pub (Replay.guardBlocks30 r)
        (zeroCommitments member pub (finalRoot (laidSetup setup shape) shape + 586))
        (finalRoot (laidSetup setup shape) shape + 586)).Drawn setup packageWidths step control
        read head shared :=
  ⟨inferInstance, joinTower_shared member pub _ _ _,
    joinOpening_drawn setup packageWidths step control shape member pub (Replay.guardBlocks30 r)
      _ read head laid row (fun _ => rfl) (Replay.sound30_guard r (L := 0) (B := 0) (C := 0)
        (S := 0) (D := 0)).1 (Nat.lt_succ_self _)⟩

section Ran

variable {E : Type} [Field E] [Fintype E] {Slot : Type} [Fintype Slot] [Nonempty Slot]
  [FieldSlot Slot E] [DecidableEq E] [Algebra Zq E] {P : Compression.Verifier.Params Zq E}
  {B : Batch (Fin 3)} {Wire Coord Lead : Type} {total : ℕ} [Fintype Coord] [DecidableEq Coord]
  {C : Compose P B Wire Coord Slot Lead total} {vf : Compression.Verifier.VerifierData P}
  {commit : Wire → (g : Fin 3) → (B.shape g).Payload} {value : Wire → Fin 3 → E}
  {place : Wire → Fin 3 → List E}

omit [Nonempty Slot] [FieldSlot Slot E] in
/-- `Compose.Ran` reads a transcript only at the stages before `Compose.root` and at the message
before it: a transcript with the same stage input of the stage `Compose.root` has it. -/
theorem ran_of_take {point point' : Prefix Wire (Option Coord → Slot) total}
    (ran : C.Ran vf commit value place point')
    (same : point.take (C.root vf) = point'.take (C.root vf)) : C.Ran vf commit value place point := by
  have before : C.front.finish ≤ C.root vf := Nat.le_add_right _ _
  have front : point.take C.front.finish = point'.take C.front.finish := by
    rw [← Prefix.take_take before point, same, Prefix.take_take before]
  have frontGame : ∀ tables, C.front.game tables point = C.front.game tables point' :=
    fun tables => by
      rw [← C.front.game_take_finish tables point, front, C.front.game_take_finish]
  have backGame : ∀ tables, (C.back vf).game tables point = (C.back vf).game tables point' :=
    fun tables => by
      rw [← (C.back vf).game_take_finish tables point,
        ← (C.back vf).game_take_finish tables point']
      exact congrArg ((C.back vf).game tables) same
  have wire : point.wire (C.root vf) = point'.wire (C.root vf) := by
    rw [← Prefix.wire_take le_rfl point, same, Prefix.wire_take le_rfl]
  obtain ⟨led, bound, ended⟩ := ran
  refine ⟨?_, ?_, ?_⟩
  · rw [frontGame]
    exact led
  · rw [wire, front]
    exact bound
  · rw [backGame, wire]
    exact ended

end Ran

section Stages

/-- The game of a result with no draw is this result at each transcript. -/
theorem position_pure {Wire Reply α : Type} [Fintype Reply] (read : Reader Wire) (result : α)
    (first : Wire) : ∀ moves : List (Reply × Wire),
      position read (.pure result) first moves = .pure result := by
  intro moves
  unfold position
  show moves.foldl _ (Game.pure result) = _
  induction moves with
  | nil => rfl
  | cons move moves induction => exact induction

section Generic

variable {B : Batch (Fin 3)} {Wire Coord : Type} {total : ℕ} [Fintype Coord] [DecidableEq Coord]
  (read : Reader Wire) (head : Wire → First logicalWidth publicFits)
  (bound : Prefix Wire (Option Coord → CodeSlot K) total → (g : Fin 3) → (B.shape g).Payload)
  {commit : Wire → (g : Fin 3) → (B.shape g).Payload} {value : Wire → Fin 3 → K}
  {place : Wire → Fin 3 → List K}

/-- A transcript that passes the checks before the opening has a shape that passes the layout of
step 5 (SPEC.md Algorithm 10): the first stage runs the gate `FinalVerifier.Setup.Gate`. -/
theorem laid_of_ran {point : Prefix Wire (Option Coord → CodeSlot K) total}
    (ran : Compose.Ran (compose (laidSetup setup shape) packageWidths step control shape read head
      bound) (FinalVerifier.Setup.verifier (laidSetup setup shape) shape) commit value place point) :
    setup.Laid shape := by
  by_contra unlaid
  obtain ⟨lead, τ, ended⟩ := ran.led
  have stuck : ∀ wire W, (laidSetup setup shape).lead (head wire).statement
      ((head wire).claims shape) W = .pure none := fun wire W => by
    unfold FinalVerifier.Setup.lead
    exact ite_eq_right fun checked => unlaid checked.2.laid
  have check : ∀ anchor tables, (compose (laidSetup setup shape) packageWidths step control shape
      read head bound).front.check anchor tables = .pure none := fun anchor tables => by
    exact (congrArg (fun game => Compression.Verifier.led ((laidSetup setup shape).params shape) game
      tables.2) (stuck (anchor.wire 0) tables.2)).trans rfl
  unfold Segment.game at ended
  rw [check, position_pure] at ended
  cases ended

end Generic

/-- A transcript that passes the checks before the opening `joinOpening` has the row of the
opening: the point of `W` in the message at the batching root has `r.vars` coordinates, and the
point of the sum-check has the variables of `W`. -/
theorem row_of_ran {r : Key30.Row} (member : r ∈ Key30.rows) (base : Public) {Coord : Type}
    [Fintype Coord] [DecidableEq Coord] (blocks : Blocks30 r Coord) {total : ℕ}
    (commitments : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) total → (g : Fin 2) →
      ((Key30.root r).shape g.succ).Payload)
    (head : Key30.Wire r K → First logicalWidth publicFits) (stage : ℕ)
    {point : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) total}
    (ran : Compose.Ran (compose (laidSetup setup shape) packageWidths step control shape
        Extract.Page.read head (Opening.bound setup
          (joinOpening shape member base blocks commitments stage)))
      (FinalVerifier.Setup.verifier (laidSetup setup shape) shape)
      (joinOpening shape member base blocks commitments stage).tower.commit
      (joinOpening shape member base blocks commitments stage).tower.value
      (joinOpening shape member base blocks commitments stage).tower.place point) :
    (FinalVerifier.Setup.params (laidSetup setup shape) shape).witnessVars = r.vars := by
  have laid := laid_of_ran setup packageWidths step control shape Extract.Page.read head _ ran
  have lengths := (ran.lengths (FinalVerifier.laid_facts (laidSetup setup shape) laid).1).2.1
  rw [← lengths]
  exact List.length_ofFn

end Stages

section Join

variable {r : Key30.Row} (member : r ∈ Key30.rows) (base : Public) {Coord : Type}
  [Fintype Coord] [DecidableEq Coord] (blocks : Blocks30 r Coord) {total : ℕ}
  (commitments : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) total → (g : Fin 2) →
    ((Key30.root r).shape g.succ).Payload)
  (head : Key30.Wire r K → First logicalWidth publicFits)
  (session : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) total → ByteArray)

local notation "S₀" => laidSetup setup shape

local notation "O₀" =>
  joinOpening shape member base blocks commitments (finalRoot (laidSetup setup shape) shape + 586)

local notation "C₀" =>
  compose (laidSetup setup shape) packageWidths step control shape Extract.Page.read head
    (Opening.bound setup (O₀))

/-- The pointwise join of the byte verifier of the Akita opening with the final verifier over
`key30.aks` (SPEC.md Algorithm 10; Akita, ePrint 2026/1983, revision of 2026-11-23, Section 9
and Section 10.3). `point₀` is a transcript of the final verifier with the stages before the
batching root of the opening at the stage `finalRoot` (`long`) and with the conditions
`Compose.Ran` of these stages (`ran`). When the byte verifier `runProof` accepts the bytes
`proof` for the public input `pubOf30 base session (finalRoot …) point₀` (the commitments, the
points and the values of the message before the batching root, the session `session point₀`,
and the setup of `base`), a transcript `point` with the stages of `point₀` before the batching
root exists, and the final verifier `Opening.accepts` of the opening `joinOpening` accepts it.
The other hypotheses are the setup of `base` (`layout`, `terminalSetup`, `expanded`), the premise
`Registered30` of Akita Lemma 9.1, injective block maps with 28 slots or more (`apart`) and
`finalRoot + 587 ≤ total` stages (`inside`). The reader of the messages is `Page.read`. -/
theorem final_bytes_presents (apart : blocks.Apart) {zMax rice : ℕ}
    (layout : base.layout = layout30 r zMax rice) {full : Array Fq}
    (terminalSetup : base.setupFor base.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (base.setupFor (fold30 r ℓ).setupCount).isSome)
    (registered : Registered30 r base) (inside : finalRoot S₀ shape + 587 ≤ total)
    {point₀ : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) total}
    (long : finalRoot S₀ shape ≤ point₀.rest.length)
    (ran : Compose.Ran C₀ (FinalVerifier.Setup.verifier S₀ shape) (O₀).tower.commit (O₀).tower.value
      (O₀).tower.place point₀)
    {proof : ByteArray}
    (accepted : Replay.runProof (pubOf30 r base session (finalRoot S₀ shape) point₀) proof =
      .verdict .accept) :
    ∃ point : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) total,
      point.take (finalRoot S₀ shape) = point₀.take (finalRoot S₀ shape) ∧
        (O₀).accepts setup packageWidths step control Extract.Page.read head
          (joinTower_shared member base blocks total _) point := by
  obtain ⟨messages, decoded, tLast, eLast, q, last, presents, -⟩ :=
    Replay.verifyProof_accepts30 (E := K) (member := member)
      (pubOf30 r base session (finalRoot S₀ shape) point₀) proof layout accepted terminalSetup
      expanded (fun g => Replay.points_ofNote30 g) Replay.values_ofNote30 registered apart.root
      apart.level₁ apart.level₂ apart.level₃ apart.level₄ apart.level₅ apart.level₆
      apart.terminal apart.slots (by omega : 587 ≤ total)
  obtain ⟨first, rest⟩ := Replay.Prefix.drop_graft (point₀ := point₀) (s := finalRoot S₀ shape) q long
  have reads := Replay.note30_ofNote30 (r := r) (base := base) (session := session point₀)
    (note := (point₀.wire (finalRoot S₀ shape)).data) proof messages tLast eLast
  have restarted := Replay.presentsAt30_restart _ _ _ proof messages tLast eLast presents
    (point' := (point₀.graft (finalRoot S₀ shape) q).drop (finalRoot S₀ shape))
    (by rw [rest, List.take_take, Nat.min_eq_left (by omega)])
    (by have := presents.long; rw [rest, List.length_take]; omega)
    (by rw [show ((point₀.graft (finalRoot S₀ shape) q).drop (finalRoot S₀ shape)).wire 0 =
      point₀.wire (finalRoot S₀ shape) from first]; exact reads.1.symm)
    (by rw [show ((point₀.graft (finalRoot S₀ shape) q).drop (finalRoot S₀ shape)).wire 0 =
      point₀.wire (finalRoot S₀ shape) from first]; exact reads.2.1.symm)
    (by rw [show ((point₀.graft (finalRoot S₀ shape) q).drop (finalRoot S₀ shape)).wire 0 =
      point₀.wire (finalRoot S₀ shape) from first]; exact reads.2.2.symm)
    (Nat.lt_succ_self 586)
  have accepts : (tower30 member base blocks.root blocks.level₁ blocks.level₂ blocks.level₃
      blocks.level₄ blocks.level₅ blocks.level₆ blocks.terminal total 586).accepts
      (Replay.tower30_shared member base) Extract.Page.read
      ((point₀.graft (finalRoot S₀ shape) q).drop (finalRoot S₀ shape)) :=
    Replay.presents30_accepts (pubOf30 r base session (finalRoot S₀ shape) point₀) proof messages
      tLast eLast layout accepted terminalSetup decoded expanded
      (fun g => Replay.points_ofNote30 g) Replay.values_ofNote30 registered last restarted
  have shifted := Key30.noteTower_links_shift _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
    _ _ _ _ accepts
  have root := root_eq S₀ packageWidths step control shape Extract.Page.read head
    (Opening.bound setup (O₀))
  have ranPoint : Compose.Ran C₀ (FinalVerifier.Setup.verifier S₀ shape) (O₀).tower.commit
      (O₀).tower.value (O₀).tower.place (point₀.graft (finalRoot S₀ shape) q) :=
    ran_of_take ran (by rw [root]; exact Replay.Prefix.take_graft q long)
  have links : (O₀).tower.preprocessed.links
      ((O₀).tower.preprocessed_shared (joinTower_shared member base blocks total _))
      (Compose.read C₀) (Compose.root C₀ (FinalVerifier.Setup.verifier S₀ shape))
      (point₀.graft (finalRoot S₀ shape) q) := by
    rw [root]
    exact shifted
  exact ⟨point₀.graft (finalRoot S₀ shape) q, Replay.Prefix.take_graft q long,
    And.intro ranPoint links⟩

end Join

end NightstreamFPrime.Export.BoundedDepth.FinalKey30
