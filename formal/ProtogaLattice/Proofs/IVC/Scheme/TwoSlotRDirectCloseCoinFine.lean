import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinCommitted
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedClaimPublic
import ProtogaLattice.Proofs.Compression.Game.EnsureEnds

/-!
# Variant R: the committed protocol of the direct close with the argument's rounds as moves

Decision records: `paper/decisions/DR-050-final-composition.md`,
`paper/decisions/DR-047-opening-argument-assumption.md`.

`DirectCloseCoin.committedFirst` has the game's whole argument as its ideal check, so it is
not in the shape of ePrint 2026/1983, Theorem 10.45. `DirectCloseCoin.fine` is the protocol
with the argument's rounds as moves of the tree: the first table is committed, the positions
and the consistency point are drawn, the main table is committed, the batching challenge is
drawn, each message of the argument is sent in the clear, and the ideal check is one test on
the two tables.

The clear part of the first table is what the verifier's view reads of it
(`CloseOpening.seen`), and the clear part of the main table is the setup's `shown`. The
commitments and the opening argument are parameters: no commitment of the two tables and no
verifier of an opening argument is defined in Lean.

* `Seen`, `CloseOpening.seen`, `Seen.view`, `Seen.claimed`, `Seen.statement`: the clear part
  of the first table.
* `DirectCloseCoin.publicArgument`, `DirectCloseCoin.argumentTest`,
  `DirectCloseCoin.argument_eq_public`: **the game's argument is a game with public messages
  followed by one test on the two tables.**
* `DirectCloseCoin.FineView`, `DirectCloseCoin.fineRest`, `DirectCloseCoin.fine`: **the
  protocol.**
* `Seen.Sized`, `sizedPart`: **a clear part is sent only within its bound**, so that the
  messages of the committed game have finitely many values.
* `DirectCloseCoin.fine_ideal_canEnsure`: **a prover that can win the game with drawn
  positions on tables within the bounds can win the protocol's ideal game.**
* `DirectCloseCoin.fine_inShapeAt`: **one message after the first holds a table**, and the
  ideal check is a test.
* `DirectCloseCoin.fine_not_inShape`: the protocol is not in the published shape, because the
  main table is committed after the first coins.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Compression.Game.Interaction

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type} [Field E] [Algebra E K]

variable (R) in
/-- **The clear part of the first table**: the statement and the shown part of each
accumulator's instance. It is what `CompactView` reads of the first table. -/
structure Seen where
  steps : ℕ
  z0 : R.types.State
  zn : R.types.State
  accs : CircuitKind → Option (AccShown K (ℓ₀ + ℓ₁) ν)

/-- The clear part of a first table. -/
def CloseOpening.seen (o : R.CloseOpening) : R.Seen :=
  ⟨o.steps, o.z0, o.zn, fun kind => (o.first kind).map fun f =>
    ⟨f.1.claim.α, f.1.claim.τ, f.1.claim.η⟩⟩

/-- The verifier's view from the clear part of the first table. -/
def Seen.view {Shown : Type} (x : R.Seen) (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (shown : Shown) (point : Fin ℓz → E) (batch : E) : R.CompactView Ds Shown E :=
  ⟨x.steps, x.z0, x.zn, x.accs, shown, pl, point, batch⟩

/-- A kind's claimed bundled value, read from the clear part. -/
def Seen.claimed (x : R.Seen) (kind : CircuitKind) : K :=
  match x.accs kind with
  | none => 0
  | some a => a.η

/-- The statement that the clear part holds. -/
def Seen.statement (x : R.Seen) : Claim R.types Unit :=
  ⟨x.steps, x.z0, x.zn, none⟩

/-- **The clear part's step count is below `q`**, the bound that the verifier of the scheme
checks of a claim (`claim.steps < q` in `Proofs.IVC.Scheme.TwoSlotRDirectCloseCalls`). A
clear part is sent only within this bound, so that the first message of the committed game
has finitely many values. -/
def Seen.Sized (x : R.Seen) : Prop :=
  x.steps < q

open Classical in
/-- A value with the proof that it is within a bound, or nothing. -/
noncomputable def sizedPart {α : Type} (P : α → Prop) (a : α) : Option {a // P a} :=
  if h : P a then some ⟨a, h⟩ else none

theorem sizedPart_pos {α : Type} {P : α → Prop} {a : α} (h : P a) :
    sizedPart P a = some ⟨a, h⟩ :=
  dite_eq_left h

theorem sizedPart_eq_some {α : Type} {P : α → Prop} {a : α} {x : {a // P a}}
    (same : sizedPart P a = some x) : x.1 = a := by
  unfold sizedPart at same
  split at same
  · exact (congrArg Subtype.val (Option.some.inj same)).symm
  · cases same

omit [NeZero q] [Field E] [Algebra E K] in
theorem claimedOf_eq_seen (T : R.CloseTranscript Ds E) : claimedOf T = T.opening.seen.claimed := by
  funext kind
  rcases present : T.opening.first kind with _ | f <;>
    simp [claimedOf, Seen.claimed, CloseOpening.seen, present]

variable [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  (S : R.DirectCloseCoin Ds Shown O E)

/-- The public result of the argument: nothing if the middle check fails, and otherwise the
point, the named values, the two challenges of the main sum-check, its point and its final
claim. -/
abbrev ArgEnd : Type :=
  Option (List E × S.Named × E × E × List E × E)

/-- **The argument up to its last test, as a game with public messages** over the two
tables, at the view `V`, the claimed bundled values `claimed`, the consistency point and the
batching challenge. -/
noncomputable def publicArgument (V : R.CompactView Ds Shown E) (claimed : CircuitKind → K)
    (point : Fin ℓz → E) (batch : E) : TGame (S.First × S.Main) S.ArgEnd :=
  .draw E (fun ts => S.toCompact.mixBad (S.transcript ts.1 point ts.2 batch)) fun ζ =>
    publicSharedGame (S.batch V) (S.weights V) (fun ts => S.table ts.1 ts.2) S.wVars (S.codec V)
      (ℓ₀ + ℓ₁) (S.toCompact.mix ζ claimed)
      (fun ts => (S.toCompact.side (S.transcript ts.1 point ts.2 batch) ζ).truth)
      (fun ts => (S.toCompact.side (S.transcript ts.1 point ts.2 batch) ζ).round)
      (S.forms V) (S.finish V ζ) S.Named (S.named V)

/-- **The argument's last test**: the scalar main sum-check's final claim against the two
tables. -/
noncomputable def argumentTest (V : R.CompactView Ds Shown E) (ts : S.First × S.Main)
    (o : S.ArgEnd) : Bool :=
  sharedTest (S.table ts.1 ts.2) (S.forms V) o

omit [DecidableEq K] in
/-- The side claim's claimed sum is read from the clear part of the first table. -/
theorem side_eq_seen (T : R.CloseTranscript Ds E) (ζ : E) :
    S.toCompact.side T ζ =
      ⟨ℓ₀ + ℓ₁, S.toCompact.mix ζ T.opening.seen.claimed, (S.toCompact.side T ζ).truth,
        (S.toCompact.side T ζ).round⟩ := by
  rw [← claimedOf_eq_seen]
  rfl

omit [DecidableEq K] in
/-- **The game's argument is its public game followed by the last test.** -/
theorem argument_eq_public (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) :
    S.argument pl f point m batch =
      ((S.publicArgument (S.view pl f point m batch) (S.opening f).seen.claimed point
        batch).run (f, m)).bind fun o =>
          .pure (S.argumentTest (S.view pl f point m batch) (f, m) o) := by
  unfold argument publicArgument
  simp only [TGame.run]
  refine congrArg (Game.draw E _) (funext fun ζ => ?_)
  rw [S.side_eq_seen]
  have shared := sharedGame_eq_public (S.batch (S.view pl f point m batch))
    (S.weights (S.view pl f point m batch)) (fun ts : S.First × S.Main => S.table ts.1 ts.2)
    S.wVars (S.codec (S.view pl f point m batch)) (ℓ₀ + ℓ₁)
    (S.toCompact.mix ζ (S.opening f).seen.claimed)
    (fun ts => (S.toCompact.side (S.transcript ts.1 point ts.2 batch) ζ).truth)
    (fun ts => (S.toCompact.side (S.transcript ts.1 point ts.2 batch) ζ).round)
    (S.forms (S.view pl f point m batch)) (S.finish (S.view pl f point m batch) ζ) S.Named
    (S.named (S.view pl f point m batch)) (f, m)
  exact shared

/-- **The verifier's view of the protocol**: nothing if the first message is absent, and
otherwise the clear part of the first table, the drawn positions and the consistency point,
with the clear part of the main table, the public result of the argument and the batching
challenge unless the second message is absent. -/
abbrev FineView : Type :=
  PublicPath ℓz Ds E R.Seen (Shown × S.ArgEnd)

/-- The statement of a view. -/
def FineView.statement (v : S.FineView) : Option (Claim R.types Unit) :=
  v.map fun path => path.1.statement

variable {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]

/-- The protocol after the first message with the clear part `x₁`. The clear part of the
main table is sent only within the bound `sized`. -/
noncomputable def fineRest (sized : Shown → Prop) (commit₂ : Key → Option S.Main → Com₂)
    (argue : Key → Com₁ → Com₂ → S.FineView → Game Bool) :
    Option {x : R.Seen // x.Sized} → CommitProtocol Key S.FineView (R.CoinTranscript Ds E)
      (Unit × Option S.First) (Unit × Com₁)
  | none => .close none (fun _ => .pure none) fun _ _ => .pure false
  | some x₁ =>
    .draw (SpotCoins Ds) (fun ts => match ts.2 with
        | none => ∅
        | some f => S.spotExceptions f) fun x =>
      .draw (Fin ℓz → E) (fun ts => match ts.2 with
          | none => ∅
          | some f => pointExceptions S.generator (S.opening f)) fun point =>
        .send (Option S.Main) (Option {x : Shown // sized x}) Com₂ (fun ts m => match ts.2 with
            | none => none
            | some f => m.bind fun m => sizedPart sized (S.shown f m)) commit₂ fun
          | none => .close (some (x₁.1, x, point, none)) (fun _ => .pure none)
              fun _ _ => .pure false
          | some x₂ =>
            .draw E (fun ts => match ts.1.2, ts.2 with
                | some f, some m => batchExceptionsAt S.generator (R.placesAt Ds x.lists)
                    (S.opening f) point (S.body f m)
                | _, _ => ∅) fun batch =>
              (S.publicArgument (x₁.1.view (R.placesAt Ds x.lists) x₂.1 point batch) x₁.1.claimed
                point batch).protocol
                (fun p => some (x₁.1, x, point, some ((x₂.1, p), batch)))
                (fun ts p =>
                  if S.argumentTest (x₁.1.view (R.placesAt Ds x.lists) x₂.1 point batch) ts p then
                    some (⟨S.transcript ts.1 point ts.2 batch, x, S.word ts.1⟩ : R.CoinTranscript Ds E)
                  else none)
                (fun (key : Key) (cs : Com₁ × Com₂) p =>
                  argue key cs.1 cs.2 (some (x₁.1, x, point, some ((x₂.1, p), batch))))
                (fun ts => match ts.1.2, ts.2 with
                  | some f, some m => some (f, m)
                  | _, _ => none)
                fun cs => (cs.1.2, cs.2)

/-- **The committed protocol of the direct close with the argument's rounds as moves.** The
first message is the first table, with the clear part `CloseOpening.seen` and the commitment
`commit₁`. The verifier draws the positions and the consistency point. The second message is
the main table, with the clear part `shown` and the commitment `commit₂`. The verifier draws
the batching challenge, and the argument's messages are sent in the clear. The ideal check
is the argument's last test on the two tables. The committed check is `argue` on the key,
the two commitments and the view.

**A clear part is sent only within its bound.** The first clear part has a step count below
`q` (`Seen.Sized`), and the second is within `sized`, a bound that the statement names. A
table whose clear part is outside its bound has no clear part, as an absent table has none,
and the verifier rejects it. So the two clear parts have finitely many values where the
application's states, the field `K` and the values within `sized` are finitely many, which
a codec of the committed game needs (`Game.finite_of_codec`). -/
noncomputable def fine (sized : Shown → Prop) (commit₁ : Key → Option S.First → Com₁)
    (commit₂ : Key → Option S.Main → Com₂)
    (argue : Key → Com₁ → Com₂ → S.FineView → Game Bool) :
    Committed Key S.FineView (R.CoinTranscript Ds E) where
  M := Option S.First
  X := Option {x : R.Seen // x.Sized}
  Com := Com₁
  clear f := f.bind fun f => sizedPart Seen.Sized (S.opening f).seen
  commit := commit₁
  rest := S.fineRest sized commit₂ argue

variable (sized : Shown → Prop) (commit₁ : Key → Option S.First → Com₁)
  (commit₂ : Key → Option S.Main → Com₂) (argue : Key → Com₁ → Com₂ → S.FineView → Game Bool)

omit [DecidableEq K] [Nonempty Com₁] [Nonempty Com₂] in
/-- **The ideal game of the protocol after both tables and the batching challenge** is the
public argument on the two tables with the view and the test's result. -/
theorem fine_ideal_argument (x₁ : R.Seen) (x : SpotCoins Ds) (point : Fin ℓz → E) (x₂ : Shown)
    (batch : E) (first : Option S.First) (f : S.First) (m : S.Main) (present : first = some f) :
    ((S.publicArgument (x₁.view (R.placesAt Ds x.lists) x₂ point batch) x₁.claimed point
        batch).protocol (Key := Key)
      (fun p => (some (x₁, x, point, some ((x₂, p), batch)) : S.FineView))
      (fun ts p =>
        if S.argumentTest (x₁.view (R.placesAt Ds x.lists) x₂ point batch) ts p then
          some (⟨S.transcript ts.1 point ts.2 batch, x, S.word ts.1⟩ : R.CoinTranscript Ds E)
        else none)
      (fun (key : Key) (cs : Com₁ × Com₂) p =>
        argue key cs.1 cs.2 (some (x₁, x, point, some ((x₂, p), batch))))
      (fun ts : (Unit × Option S.First) × Option S.Main => match ts.1.2, ts.2 with
        | some f, some m => some (f, m)
        | _, _ => none)
      (fun cs : (Unit × Com₁) × Com₂ => (cs.1.2, cs.2))).ideal (((), first), some m) =
      ((S.publicArgument (x₁.view (R.placesAt Ds x.lists) x₂ point batch) x₁.claimed point
        batch).run (f, m)).bind fun p =>
          .pure (some (x₁, x, point, some ((x₂, p), batch)),
            if S.argumentTest (x₁.view (R.placesAt Ds x.lists) x₂ point batch) (f, m) p then
              some (⟨S.transcript f point m batch, x, S.word f⟩ : R.CoinTranscript Ds E)
            else none) := by
  subst present
  exact TGame.protocol_ideal _ _ _ _ _ _ _ (f, m) rfl

/-- **A prover that can win the game with drawn positions on tables within the bounds can
win the ideal game of the protocol**, for every choice of the commitments and the opening
argument. `P` is an event of the game's result that the absent result does not have and that
holds only of transcripts whose two tables have clear parts within the bounds. -/
theorem fine_ideal_canEnsure (P : Option (R.CoinTranscript Ds E) → Prop) (absent : ¬ P none)
    (within : ∀ f x point m batch,
      P (some ⟨S.transcript f point m batch, x, S.word f⟩) →
        (S.opening f).seen.Sized ∧ sized (S.shown f m))
    (ensure : S.game.CanEnsure P) :
    ((S.fine sized commit₁ commit₂ argue).protocol.ideal ()).CanEnsure fun y => P y.2 := by
  obtain ⟨first, ensure⟩ := ensure
  rcases first with _ | f
  · exact absurd ensure absent
  have tail : ∀ x point m batch,
      (Game.bind (S.argument (R.placesAt Ds x.lists) f point m batch) fun ok =>
        .pure (if ok then some (⟨S.transcript f point m batch, x, S.word f⟩ :
          R.CoinTranscript Ds E) else none)).CanEnsure P →
      P (some ⟨S.transcript f point m batch, x, S.word f⟩) := by
    intro x point m batch won
    obtain ⟨a, holds, ok, rfl⟩ := CanEnsure.exists_end won
      ((ends_bind _ _ fun a => ∃ ok : Bool, a = if ok then some (⟨S.transcript f point m batch,
        x, S.word f⟩ : R.CoinTranscript Ds E) else none).mpr (Ends.of_forall (fun ok => ⟨ok, rfl⟩) _))
    cases ok
    · exact absurd holds absent
    · exact holds
  have main : ∀ x point, ∃ m, ∀ batch,
      (Game.bind (S.argument (R.placesAt Ds x.lists) f point m batch) fun ok =>
        .pure (if ok then some (⟨S.transcript f point m batch, x, S.word f⟩ :
          R.CoinTranscript Ds E) else none)).CanEnsure P := by
    intro x point
    obtain ⟨second, won⟩ := ensure x point
    rcases second with _ | m
    · exact absurd won absent
    · exact ⟨m, won⟩
  have first : (S.opening f).seen.Sized := by
    obtain ⟨m, won⟩ := main (Classical.arbitrary _) (Classical.arbitrary _)
    exact (within _ _ _ _ _ (tail _ _ _ _ (won (Classical.arbitrary _)))).1
  refine ⟨some f, ?_⟩
  show ((S.fineRest sized commit₂ argue (sizedPart Seen.Sized (S.opening f).seen)).ideal
    ((), some f)).CanEnsure _
  rw [sizedPart_pos first]
  intro x point
  obtain ⟨m, won⟩ := main x point
  have second : sized (S.shown f m) :=
    (within _ _ _ _ _ (tail _ _ _ _ (won (Classical.arbitrary _)))).2
  refine ⟨some m, ?_⟩
  show (CommitProtocol.ideal (match sizedPart sized (S.shown f m) with
    | none => _
    | some x₂ => _) (((), some f), some m)).CanEnsure _
  rw [sizedPart_pos second]
  intro batch
  refine (congrArg (fun g => Game.CanEnsure g _) (S.fine_ideal_argument argue (S.opening f).seen
    x point (S.shown f m) batch (some f) f m rfl)).mpr ?_
  have tested := won batch
  rw [S.argument_eq_public (R.placesAt Ds x.lists) f point m batch, Game.bind_assoc] at tested
  exact (CanEnsure.of_bind_pure _ _ tested).bind _ fun p holds => holds

/-- **One message after the first holds a table**: the main table, committed after the
positions and the consistency point. Every other message is its own clear part, and the
ideal check is a test with no move. -/
theorem fine_inShapeAt : (S.fine sized commit₁ commit₂ argue).InShapeAt 1 := by
  rintro (_ | x₁)
  · exact fun _ => ⟨_, rfl⟩
  · refine fun x point => Or.inr ⟨0, rfl, ?_⟩
    rintro (_ | x₂)
    · exact fun _ => ⟨_, rfl⟩
    · exact fun batch => TGame.protocol_checkpoints _ _ _ _ _ _ 0

/-- **The protocol is not in the published shape.** Its second message holds the main table,
which its clear part does not fix: with the first table absent, every main table has the
same clear part. So `opening_assumption` says nothing of it, and
`two_checkpoint_opening_assumption` is the statement about it. -/
theorem fine_not_inShape [Nonempty S.First] [Nonempty S.Main] :
    ¬ (S.fine sized commit₁ commit₂ argue).InShape := by
  intro shape
  obtain ⟨f⟩ := ‹Nonempty S.First›
  obtain ⟨m⟩ := ‹Nonempty S.Main›
  have checkpoints := (Committed.inShape_iff _).mp shape
    (some ⟨⟨0, (S.opening f).z0, (S.opening f).zn, fun _ => none⟩,
      Nat.pos_of_ne_zero (NeZero.ne q)⟩)
    (Classical.arbitrary _) (Classical.arbitrary _)
  rcases checkpoints with ⟨injective, -⟩ | ⟨j, impossible, -⟩
  · exact absurd (@injective ((), none) none (some m) rfl) (by simp)
  · exact absurd impossible (by omega)

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
