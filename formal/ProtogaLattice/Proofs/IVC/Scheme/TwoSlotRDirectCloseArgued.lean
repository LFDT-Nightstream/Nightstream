import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinFine
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseShell
import ProtogaLattice.Proofs.Compression.Game.HonestRestoreWithin

/-!
# Variant R: the committed protocol of the game around any argument with public rounds

Decision records: `paper/decisions/DR-050-final-composition.md`,
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 17.

`DirectCloseCoin.fine` is the committed protocol of the setup's own argument, the one
sum-check of degree 8. The theorems past it read that argument in one form only: a game
with public messages over the two tables (`TGame`) followed by one test on the two tables.
Here that form is the interface. `DirectCloseCoin.Argued` is an argument on the two tables
of a setup together with its public rounds and its last test, and the protocol, its stage
errors, its statement and the completeness of its final verifier are stated for every such
argument. The setup's own argument is one (`DirectCloseCoin.own`,
`Proofs.IVC.Scheme.TwoSlotRDirectCloseArguedOwn`), and so is the argument of a register of
degree 4 that leaves values out of its message (`Solved.argued`,
`Proofs.IVC.Scheme.TwoSlotRDirectCloseArguedSolved`).

* `DirectCloseCoin.Argued`: **an argument with public rounds**: the public result, the
  rounds as a game with public messages at a view, the last test, the argument, and that the
  argument is the rounds followed by the test.
* `Argued.game`: **the game with drawn positions around it** (`DirectCloseCoin.gameWith`).
* `Argued.Fits`: the sizes of the draws: the three outside the argument, and each draw of
  the rounds, with a bound on the draws of a path.
* `Argued.FineView`, `Argued.fineRest`, `Argued.fine`: **the committed protocol.**
* `Argued.fine_ideal_canEnsure`, `Argued.fine_inShapeAt`, `Argued.fine_not_inShape`: as for
  `DirectCloseCoin.fine`.
* `Argued.fine_idealAt_densityLe`, `Argued.fine_idealAt_drawsLe`, `Argued.fine_stageCostLe`:
  **the stage errors**: `draws + 3` stages of error `ε`.
* `Argued.fine_ideal_ends`, `Argued.fine_explained_statement`: **the view of an explained
  path holds the statement of the accepted transcript.**
* `Argued.fine_argueComplete`, `Argued.fine_final_complete`: the opening argument is
  complete where it can be won at every view whose test the tables pass, and
  **completeness of the final verifier.**
-/

namespace ProtogaLattice.Compression.Game

private theorem canEnsure_and_ends {α : Type} {P Q : α → Prop} :
    ∀ {g : Game α}, g.CanEnsure P → g.Ends Q → g.CanEnsure fun a => P a ∧ Q a := by
  intro g
  induction g with
  | pure a => exact fun ensure ends => ⟨ensure, ends⟩
  | draw C bad next ih => exact fun ensure ends c => ih c (ensure c) (ends c)
  | recv M next ih => exact fun ⟨m, ensure⟩ ends => ⟨m, ih m ensure (ends m)⟩

end ProtogaLattice.Compression.Game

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
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}

/-- **An argument on the two tables of the setup `S` with public rounds.**

* `End`: the public result of the rounds.
* `rounds`: the argument up to its last test, as a game with public messages over the two
  tables, at a view of the verifier.
* `test`: the last test, on the two tables and the public result.
* `argument`, `argument_eq`: the argument as a game on the two tables, and that it is the
  rounds on those tables followed by the test.
* `Clear`, `clear`, `fill`: **the clear part of the first message**: its type, the clear part
  of a first table's `Seen`, and the `Seen` at which the verifier reads a clear part.
* `fill_statement`, `rounds_fill`, `test_fill`: the verifier reads the statement of the first
  table, and its rounds and its test are those at the first table's `Seen`. So the rounds and
  the test read nothing of a `Seen` that its clear part leaves out. -/
structure Argued (S : R.DirectCloseCoin Ds Shown O E Paths) where
  End : Type
  rounds : R.CompactView Ds Shown E → TGame (S.First × S.Main) End
  test : R.CompactView Ds Shown E → S.First × S.Main → End → Bool
  argument : S.Argument
  argument_eq : ∀ pl f point m batch, argument pl f point m batch =
    ((rounds (S.view pl f point m batch)).run (f, m)).bind fun o =>
      .pure (test (S.view pl f point m batch) (f, m) o)
  Clear : Type
  clear : R.Seen → Clear
  fill : Clear → R.Seen
  fill_statement : ∀ x, (fill (clear x)).statement = x.statement
  rounds_fill : ∀ x pl (shown : Shown) (point : Fin ℓz → E) (batch : E),
    rounds ((fill (clear x)).view pl shown point batch) = rounds (x.view pl shown point batch)
  test_fill : ∀ x pl (shown : Shown) (point : Fin ℓz → E) (batch : E),
    test ((fill (clear x)).view pl shown point batch) = test (x.view pl shown point batch)

namespace Argued

variable {S : R.DirectCloseCoin Ds Shown O E Paths} (A : S.Argued)

/-- **The game with drawn positions around the argument.** -/
noncomputable def game : Game (Option (R.CoinTranscript Ds E)) :=
  S.gameWith A.argument

/-- **The sizes of the draws**, each at most `ε`: the three draws outside the argument, and
each draw of the rounds on any two tables at any view. `draws` bounds the draws of a path of
the rounds. -/
structure Fits (ε : ℝ) (draws : ℕ) : Prop where
  shell : ShellFits (R := R) (Ds := Ds) (E := E) ε
  dense : ∀ V ts, ((A.rounds V).run ts).DensityLe ε
  short : ∀ V ts, ((A.rounds V).run ts).DrawsLe draws

/-- **The verifier's view of the protocol**: nothing if the first message is absent, and
otherwise the clear part of the first table, the drawn positions and the consistency point,
with the clear part of the main table, the public result of the rounds and the batching
challenge unless the second message is absent. -/
abbrev FineView : Type :=
  PublicPath ℓz Ds E A.Clear (Shown × A.End)

/-- The statement of a view. -/
def FineView.statement (v : A.FineView) : Option (Claim R.types Unit) :=
  v.map fun path => (A.fill path.1).statement

/-- **A clear part's step count is below `q`** (`Seen.Sized` of the `Seen` at which the
verifier reads it). -/
abbrev ClearSized (c : A.Clear) : Prop :=
  (A.fill c).Sized

omit [DecidableEq K] in
/-- The clear part of a `Seen` is within the bound exactly when the `Seen` is. -/
theorem clearSized_iff (x : R.Seen) : A.ClearSized (A.clear x) ↔ x.Sized := by
  have steps : (A.fill (A.clear x)).steps = x.steps :=
    congrArg (fun c : Claim R.types Unit => c.steps) (A.fill_statement x)
  unfold ClearSized Seen.Sized
  rw [steps]

variable {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]

/-- The protocol after the first message with the clear part `x₁`. The clear part of the
main table is sent only within the bound `sized`. -/
noncomputable def fineRest (sized : Shown → Prop) (commit₂ : Key → Option S.Main → Com₂)
    (argue : Key → Com₁ → Com₂ → A.FineView → Game Bool) :
    Option {x : A.Clear // A.ClearSized x} → CommitProtocol Key A.FineView (R.CoinTranscript Ds E)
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
              (A.rounds ((A.fill x₁.1).view (R.placesAt Ds x.lists) x₂.1 point batch)).protocol
                (fun p => some (x₁.1, x, point, some ((x₂.1, p), batch)))
                (fun ts p =>
                  if A.test ((A.fill x₁.1).view (R.placesAt Ds x.lists) x₂.1 point batch) ts p then
                    some (⟨S.transcript ts.1 point ts.2 batch, x, S.word ts.1⟩ :
                      R.CoinTranscript Ds E)
                  else none)
                (fun (key : Key) (cs : Com₁ × Com₂) p =>
                  argue key cs.1 cs.2 (some (x₁.1, x, point, some ((x₂.1, p), batch))))
                (fun ts => match ts.1.2, ts.2 with
                  | some f, some m => some (f, m)
                  | _, _ => none)
                fun cs => (cs.1.2, cs.2)

/-- **The committed protocol of the game around the argument, with the rounds as moves.**
It is `DirectCloseCoin.fine` with the rounds and the last test of `A` in place of the
setup's own. The first message is the first table, with the clear part `A.clear` of
`CloseOpening.seen` and the commitment `commit₁`. The verifier draws the positions and the consistency point.
The second message is the main table, with the clear part `shown` and the commitment
`commit₂`. The verifier draws the batching challenge, and the messages of the rounds are
sent in the clear. The ideal check is the last test on the two tables. The committed check
is `argue` on the key, the two commitments and the view. A clear part is sent only within
its bound, as in `DirectCloseCoin.fine`. -/
noncomputable def fine (sized : Shown → Prop) (commit₁ : Key → Option S.First → Com₁)
    (commit₂ : Key → Option S.Main → Com₂)
    (argue : Key → Com₁ → Com₂ → A.FineView → Game Bool) :
    Committed Key A.FineView (R.CoinTranscript Ds E) where
  M := Option S.First
  X := Option {x : A.Clear // A.ClearSized x}
  Com := Com₁
  clear f := f.bind fun f => sizedPart A.ClearSized (A.clear (S.opening f).seen)
  commit := commit₁
  rest := A.fineRest sized commit₂ argue

variable (sized : Shown → Prop) (commit₁ : Key → Option S.First → Com₁)
  (commit₂ : Key → Option S.Main → Com₂) (argue : Key → Com₁ → Com₂ → A.FineView → Game Bool)

omit [DecidableEq K] [Nonempty Com₁] [Nonempty Com₂] in
/-- **The ideal game of the protocol after both tables and the batching challenge** is the
rounds on the two tables with the view and the test's result. -/
theorem fine_ideal_argument (x₁ : A.Clear) (x : SpotCoins Ds) (point : Fin ℓz → E) (x₂ : Shown)
    (batch : E) (first : Option S.First) (f : S.First) (m : S.Main) (present : first = some f) :
    ((A.rounds ((A.fill x₁).view (R.placesAt Ds x.lists) x₂ point batch)).protocol (Key := Key)
      (fun p => (some (x₁, x, point, some ((x₂, p), batch)) : A.FineView))
      (fun ts p =>
        if A.test ((A.fill x₁).view (R.placesAt Ds x.lists) x₂ point batch) ts p then
          some (⟨S.transcript ts.1 point ts.2 batch, x, S.word ts.1⟩ : R.CoinTranscript Ds E)
        else none)
      (fun (key : Key) (cs : Com₁ × Com₂) p =>
        argue key cs.1 cs.2 (some (x₁, x, point, some ((x₂, p), batch))))
      (fun ts : (Unit × Option S.First) × Option S.Main => match ts.1.2, ts.2 with
        | some f, some m => some (f, m)
        | _, _ => none)
      (fun cs : (Unit × Com₁) × Com₂ => (cs.1.2, cs.2))).ideal (((), first), some m) =
      ((A.rounds ((A.fill x₁).view (R.placesAt Ds x.lists) x₂ point batch)).run (f, m)).bind fun p =>
          .pure (some (x₁, x, point, some ((x₂, p), batch)),
            if A.test ((A.fill x₁).view (R.placesAt Ds x.lists) x₂ point batch) (f, m) p then
              some (⟨S.transcript f point m batch, x, S.word f⟩ : R.CoinTranscript Ds E)
            else none) := by
  subst present
  exact TGame.protocol_ideal _ _ _ _ _ _ _ (f, m) rfl

/-- **A prover that can win the game around the argument on tables within the bounds can
win the ideal game of the protocol**, for every choice of the commitments and the opening
argument. `P` is an event of the game's result that the absent result does not have and that
holds only of transcripts whose two tables have clear parts within the bounds. -/
theorem fine_ideal_canEnsure (P : Option (R.CoinTranscript Ds E) → Prop) (absent : ¬ P none)
    (within : ∀ f x point m batch,
      P (some ⟨S.transcript f point m batch, x, S.word f⟩) →
        (S.opening f).seen.Sized ∧ sized (S.shown f m))
    (ensure : A.game.CanEnsure P) :
    ((A.fine sized commit₁ commit₂ argue).protocol.ideal ()).CanEnsure fun y => P y.2 := by
  obtain ⟨first, ensure⟩ := ensure
  rcases first with _ | f
  · exact absurd ensure absent
  have tail : ∀ x point m batch,
      (Game.bind (A.argument (R.placesAt Ds x.lists) f point m batch) fun ok =>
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
      (Game.bind (A.argument (R.placesAt Ds x.lists) f point m batch) fun ok =>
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
  show ((A.fineRest sized commit₂ argue (sizedPart A.ClearSized (A.clear (S.opening f).seen))).ideal
    ((), some f)).CanEnsure _
  rw [sizedPart_pos ((A.clearSized_iff _).mpr first)]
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
  refine (congrArg (fun g => Game.CanEnsure g _) (A.fine_ideal_argument argue
    (A.clear (S.opening f).seen) x point (S.shown f m) batch (some f) f m rfl)).mpr ?_
  rw [A.rounds_fill, A.test_fill]
  have tested := won batch
  rw [A.argument_eq (R.placesAt Ds x.lists) f point m batch, Game.bind_assoc] at tested
  exact (CanEnsure.of_bind_pure _ _ tested).bind _ fun p holds => holds

/-- **One message after the first holds a table**: the main table, committed after the
positions and the consistency point. Every other message is its own clear part, and the
ideal check is a test with no move. -/
theorem fine_inShapeAt : (A.fine sized commit₁ commit₂ argue).InShapeAt 1 := by
  rintro (_ | x₁)
  · exact fun _ => ⟨_, rfl⟩
  · refine fun x point => Or.inr ⟨0, rfl, ?_⟩
    rintro (_ | x₂)
    · exact fun _ => ⟨_, rfl⟩
    · exact fun batch => TGame.protocol_checkpoints _ _ _ _ _ _ 0

/-- **The protocol is not in the published shape.** Its second message holds the main table,
which its clear part does not fix. -/
theorem fine_not_inShape [Nonempty S.First] [Nonempty S.Main] :
    ¬ (A.fine sized commit₁ commit₂ argue).InShape := by
  intro shape
  obtain ⟨f⟩ := ‹Nonempty S.First›
  obtain ⟨m⟩ := ‹Nonempty S.Main›
  have checkpoints := (Committed.inShape_iff _).mp shape
    (some ⟨A.clear ⟨0, (S.opening f).z0, (S.opening f).zn, fun _ => none⟩,
      (A.clearSized_iff _).mpr (Nat.pos_of_ne_zero (NeZero.ne q))⟩)
    (Classical.arbitrary _) (Classical.arbitrary _)
  rcases checkpoints with ⟨injective, -⟩ | ⟨j, impossible, -⟩
  · exact absurd (@injective ((), none) none (some m) rfl) (by simp)
  · exact absurd impossible (by omega)

/-- **Each draw of the protocol's ideal game after the first message has density at most
`ε`**, for values that are distinct and below `q`, at every clear part and every first
table, a table with another clear part included. -/
theorem fine_idealAt_densityLe {ε : ℝ} {draws : ℕ} (fits : A.Fits ε draws)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (x₁ : Option {x : A.Clear // A.ClearSized x}) (first : Option S.First) :
    ((A.fine sized commit₁ commit₂ argue).idealAt x₁ first).DensityLe ε := by
  have empty : ∀ C : Type, [Fintype C] → ((∅ : Finset C).card : ℝ) / Fintype.card C ≤ ε :=
    fun C _ => by rw [card_empty, Nat.cast_zero, zero_div]; exact fits.shell.nonneg
  rcases x₁ with _ | x₁
  · trivial
  rcases first with _ | f
  · exact ⟨empty _, fun x => ⟨empty _, fun point m => trivial⟩⟩
  refine ⟨(S.spotExceptions_density hval hlt f).trans fits.shell.spot, fun x => ?_⟩
  refine ⟨(pointExceptions_density S.generator (S.opening f)).trans fits.shell.point,
    fun point => ?_⟩
  rintro (_ | m)
  · trivial
  show (CommitProtocol.ideal (match sizedPart sized (S.shown f m) with
    | none => _
    | some x₂ => _) (((), some f), some m)).DensityLe ε
  rcases sizedPart sized (S.shown f m) with _ | x₂
  · trivial
  refine ⟨(batchExceptionsAt_density _ (S.opening f) point (S.body f m) S.evaluates).trans
    fits.shell.batch, fun batch => ?_⟩
  refine (congrArg (fun g => Game.DensityLe g ε)
    (A.fine_ideal_argument argue x₁.1 x point x₂.1 batch (some f) f m rfl)).mpr ?_
  exact densityLe_bind (fits.dense _ (f, m))
    (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun _ _ => trivial

/-- **A path of the protocol's ideal game after the first message has at most `draws + 3`
draws**: the positions, the consistency point, the batching challenge, and the draws of the
rounds. -/
theorem fine_idealAt_drawsLe {ε : ℝ} {draws : ℕ} (fits : A.Fits ε draws)
    (x₁ : Option {x : A.Clear // A.ClearSized x}) (first : Option S.First) :
    ((A.fine sized commit₁ commit₂ argue).idealAt x₁ first).DrawsLe (draws + 3) := by
  rcases x₁ with _ | x₁
  · trivial
  refine ⟨by omega, fun x => ⟨by omega, fun point => ?_⟩⟩
  rcases first with _ | f
  · exact fun m => trivial
  rintro (_ | m)
  · trivial
  show (CommitProtocol.ideal (match sizedPart sized (S.shown f m) with
    | none => _
    | some x₂ => _) (((), some f), some m)).DrawsLe _
  rcases sizedPart sized (S.shown f m) with _ | x₂
  · trivial
  refine ⟨by omega, fun batch => ?_⟩
  refine DrawsLe.mono (d := draws + 0) ?_ (by omega)
  refine (congrArg (fun g => Game.DrawsLe g _)
    (A.fine_ideal_argument argue x₁.1 x point x₂.1 batch (some f) f m rfl)).mpr ?_
  refine DrawsLe.bind (fits.short _ (f, m)) ?_
  exact fun _ => trivial

/-- **The stage errors of the protocol's ideal game**: `draws + 3` stages of error `ε`
each. It is the premise of `two_checkpoint_opening_assumption` about the ideal game. -/
theorem fine_stageCostLe {ε : ℝ} {draws : ℕ} (fits : A.Fits ε draws)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (x₁ : Option {x : A.Clear // A.ClearSized x}) (first : Option S.First) :
    ((A.fine sized commit₁ commit₂ argue).idealAt x₁ first).StageCostLe
      (List.replicate (draws + 3) ε) :=
  StageCostLe.of_density
    (A.fine_idealAt_densityLe sized commit₁ commit₂ argue fits hval hlt x₁ first)
    (A.fine_idealAt_drawsLe sized commit₁ commit₂ argue fits x₁ first)

/-- **At every end of the protocol's ideal game the view holds the statement of the accepted
transcript.** -/
theorem fine_ideal_ends :
    ((A.fine sized commit₁ commit₂ argue).protocol.ideal ()).Ends fun y =>
      ∀ T, y.2 = some T → FineView.statement A y.1 = some T.close.claim.statement := by
  rintro (_ | f)
  · exact fun T accepted => absurd accepted (by simp)
  show ((A.fineRest sized commit₂ argue (sizedPart A.ClearSized (A.clear (S.opening f).seen))).ideal
    ((), some f)).Ends _
  rcases first : sizedPart A.ClearSized (A.clear (S.opening f).seen) with _ | x₁
  · exact fun T accepted => absurd accepted (by simp)
  intro x point
  rintro (_ | m)
  · exact fun T accepted => absurd accepted (by simp)
  show (CommitProtocol.ideal (match sizedPart sized (S.shown f m) with
    | none => _
    | some x₂ => _) (((), some f), some m)).Ends _
  rcases sizedPart sized (S.shown f m) with _ | x₂
  · exact fun T accepted => absurd accepted (by simp)
  intro batch
  refine (congrArg (fun g => Game.Ends g _) (A.fine_ideal_argument argue x₁.1 x
    point x₂.1 batch (some f) f m rfl)).mpr ?_
  refine (ends_bind _ _ _).mpr (Ends.of_forall (fun p T accepted => ?_) _)
  dsimp only at accepted
  split at accepted
  · obtain rfl := Option.some.inj accepted
    exact (congrArg (fun c : A.Clear => some (A.fill c).statement)
      (sizedPart_eq_some first)).trans (congrArg some (A.fill_statement _))
  · exact absurd accepted (by simp)

/-- **The view of an explained path holds the statement of the accepted transcript.** If the
committed verifier accepts and the rewinding strategy's tables explain the accepted path
with the view `y.1` and the transcript `y.2`, then the statement of the view is that of the
transcript's claim. -/
theorem fine_explained_statement {α Sol : Type}
    (rel : (A.fine sized commit₁ commit₂ argue).protocol.Relaxation) (key : Key)
    (z : (A.fine sized commit₁ commit₂ argue).Run key α ×
      (A.fine sized commit₁ commit₂ argue).PathOut Sol × ℕ)
    (y : A.FineView × R.CoinTranscript Ds E)
    (explained : Committed.PathExplained rel key z y) :
    FineView.statement A y.1 = some y.2.close.claim.statement := by
  obtain ⟨-, w, -, path⟩ := explained
  exact CommitProtocol.explainsWith_ends _ _ rel w key () () _ y
    (A.fine_ideal_ends sized commit₁ commit₂ argue) path y.2 rfl

/-- **The opening argument is complete along the protocol**, if it can be won on the key and
the commitments of two tables at every view whose last test the two tables pass. The premise
is about the parameter `argue` and is proved of no argument here. -/
theorem fine_argueComplete (key : Key)
    (complete : ∀ (f : S.First) (m : S.Main) (x : SpotCoins Ds) (point : Fin ℓz → E) (batch : E)
      (p : A.End),
      A.test ((S.opening f).seen.view (R.placesAt Ds x.lists) (S.shown f m) point batch)
        (f, m) p = true →
      (argue key (commit₁ key (some f)) (commit₂ key (some m))
        (some (A.clear (S.opening f).seen, x, point, some ((S.shown f m, p), batch)))).CanEnsure
          (· = true)) :
    (A.fine sized commit₁ commit₂ argue).protocol.ArgueComplete key () () := by
  rintro (_ | f)
  · exact fun (accepted : (none : Option (R.CoinTranscript Ds E)).isSome = true) =>
      absurd accepted (by simp)
  show (A.fineRest sized commit₂ argue (sizedPart A.ClearSized (A.clear (S.opening f).seen))).ArgueComplete
    key ((), some f) ((), commit₁ key (some f))
  rcases first : sizedPart A.ClearSized (A.clear (S.opening f).seen) with _ | x₁
  · exact fun (accepted : (none : Option (R.CoinTranscript Ds E)).isSome = true) =>
      absurd accepted (by simp)
  obtain ⟨x₁, sized₁⟩ := x₁
  obtain rfl : x₁ = A.clear (S.opening f).seen := sizedPart_eq_some first
  intro x point
  rintro (_ | m)
  · exact fun (accepted : (none : Option (R.CoinTranscript Ds E)).isSome = true) =>
      absurd accepted (by simp)
  show CommitProtocol.ArgueComplete key (match sizedPart sized (S.shown f m) with
    | none => _
    | some x₂ => _) (((), some f), some m) (((), commit₁ key (some f)), commit₂ key (some m))
  rcases second : sizedPart sized (S.shown f m) with _ | x₂
  · exact fun (accepted : (none : Option (R.CoinTranscript Ds E)).isSome = true) =>
      absurd accepted (by simp)
  obtain ⟨x₂, sized₂⟩ := x₂
  obtain rfl : x₂ = S.shown f m := sizedPart_eq_some second
  intro batch
  refine TGame.protocol_argueComplete _ _ _ key _ _ _ _ _ fun p t present accepted => ?_
  obtain rfl : (f, m) = t := Option.some.inj present
  dsimp only at accepted
  rw [A.test_fill] at accepted
  split at accepted
  · exact complete f m x point batch p ‹_›
  · exact absurd accepted (by simp)

/-- **Completeness of the final verifier of the protocol.** If the game around the argument
can be won with an accepted transcript in `Good`, every transcript in `Good` has its two
clear parts within the bounds (`within`), and the opening argument is complete, then on
every function `O'` in place of the permutation, at every tag and every codec, some proof
string makes the compiled verifier of the committed game accept with a view that holds the
statement of a transcript in `Good`. -/
theorem fine_final_complete {F : Type} [Add F] [Zero F] {rate cap : ℕ} (key : Key)
    (tag : Fin cap → F) (cod : Codec F ((A.fine sized commit₁ commit₂ argue).real key))
    (O' : PermQuery (Block F rate cap) → Block F rate cap)
    (Good : R.CoinTranscript Ds E → Prop)
    (within : ∀ f x point m batch, Good ⟨S.transcript f point m batch, x, S.word f⟩ →
      (S.opening f).seen.Sized ∧ sized (S.shown f m))
    (ensure : CanEnsure A.game fun res => ∃ T, res = some T ∧ Good T)
    (complete : (A.fine sized commit₁ commit₂ argue).protocol.ArgueComplete key () ()) :
    ∃ proof v, (A.fine sized commit₁ commit₂ argue).finalResult key tag cod O' proof =
        some (v, true) ∧
      ∃ T, FineView.statement A v = some T.close.claim.statement ∧ Good T := by
  have ideal := Game.canEnsure_and_ends
    (A.fine_ideal_canEnsure sized commit₁ commit₂ argue
      (fun res => ∃ T, res = some T ∧ Good T) (by rintro ⟨T, absent, -⟩; cases absent)
      (fun f x point m batch ⟨T, same, good⟩ =>
        within f x point m batch (Option.some.inj same ▸ good)) ensure)
    (A.fine_ideal_ends sized commit₁ commit₂ argue)
  exact Committed.final_complete _ key tag cod O'
    (fun v => ∃ T, FineView.statement A v = some T.close.claim.statement ∧ Good T) complete
    (ideal.mono fun y ⟨⟨T, accepted, good⟩, statement⟩ =>
      ⟨by rw [CommitProtocol.IdealAccepts, accepted]; rfl, T, statement T accepted, good⟩)

end Argued

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
