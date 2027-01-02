import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseArgued
import ProtogaLattice.Proofs.Compression.Commit.PublicGameEmb
import ProtogaLattice.Proofs.Compression.Commit.AlignedLift

/-!
# Variant R: an explained path of the committed protocol of any argument with public rounds
is an accepting path of its table game

Decision records: `paper/decisions/DR-050-final-composition.md` and
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 17.

`TwoSlotRFinalAligned` names, for the first register's argument, a map (`Game.Emb`) of the
committed game into the table game along tables. Here are the same map and the same theorem
for the game around any argument with public rounds and one test (`DirectCloseCoin.Argued`):
a message is sent to the table that the tables read at it, a coin to the same coin, and the
map stops where the clear part is not the table's.

* `Argued.gameFirst`, `Argued.gameMain`, `Argued.game_eq`: the table game after each table.
* `Argued.fineEmb`: **the map of the committed game into the table game along tables.**
* `Argued.fine_explained_aligned`: **tables that explain an accepted path send it to an
  accepting path of the table game on those tables and the same coins.**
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
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]

namespace DirectCloseCoin.Argued

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  {S : R.DirectCloseCoin Ds Shown O E Paths} (A : S.Argued)

/-- The table game after the main table. -/
noncomputable def gameMain (f : S.First) (x : SpotCoins Ds) (point : Fin ℓz → E) :
    Option S.Main → Game (Option (R.CoinTranscript Ds E))
  | none => .pure none
  | some m =>
    .draw E (batchExceptionsAt S.generator (R.placesAt Ds x.lists) (S.opening f) point
        (S.body f m)) fun batch =>
      Game.bind (A.argument (R.placesAt Ds x.lists) f point m batch) fun ok =>
        .pure (if ok then some ⟨S.transcript f point m batch, x, S.word f⟩ else none)

/-- The table game after the first table. -/
noncomputable def gameFirst : Option S.First → Game (Option (R.CoinTranscript Ds E))
  | none => .pure none
  | some f => .draw (SpotCoins Ds) (S.spotExceptions f) fun x =>
      .draw (Fin ℓz → E) (pointExceptions S.generator (S.opening f)) fun point =>
        .recv (Option S.Main) (A.gameMain f x point)

theorem game_eq : A.game = .recv (Option S.First) A.gameFirst := by
  unfold game gameWith
  refine congrArg (Game.recv (Option S.First)) (funext fun first => ?_)
  cases first with
  | none => rfl
  | some f =>
    refine congrArg (Game.draw _ _) (funext fun x => congrArg (Game.draw _ _)
      (funext fun point => congrArg (Game.recv _) (funext fun second => ?_)))
    cases second <;> rfl

variable {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂] (sized : Shown → Prop)
  (commit₂ : Key → Option S.Main → Com₂) (argue : Key → Com₁ → Com₂ → A.FineView → Game Bool)

/-- The fine protocol after the batching challenge. -/
noncomputable def fineTail (x₁ : A.Clear) (x : SpotCoins Ds) (point : Fin ℓz → E) (x₂ : Shown)
    (batch : E) : CommitProtocol Key A.FineView (R.CoinTranscript Ds E)
      ((Unit × Option S.First) × Option S.Main) ((Unit × Com₁) × Com₂) :=
  (A.rounds ((A.fill x₁).view (R.placesAt Ds x.lists) x₂ point batch)).protocol
    (fun p => some (x₁, x, point, some ((x₂, p), batch)))
    (fun ts p =>
      if A.test ((A.fill x₁).view (R.placesAt Ds x.lists) x₂ point batch) ts p then
        some (⟨S.transcript ts.1 point ts.2 batch, x, S.word ts.1⟩ : R.CoinTranscript Ds E)
      else none)
    (fun (key : Key) (cs : Com₁ × Com₂) p =>
      argue key cs.1 cs.2 (some (x₁, x, point, some ((x₂, p), batch))))
    (fun ts => match ts.1.2, ts.2 with
      | some f, some m => some (f, m)
      | _, _ => none)
    fun cs => (cs.1.2, cs.2)

/-- The fine protocol after the main table's clear part. -/
noncomputable def fineBranch (x₁ : A.Clear) (x : SpotCoins Ds) (point : Fin ℓz → E) :
    Option {x : Shown // sized x} → CommitProtocol Key A.FineView (R.CoinTranscript Ds E)
      ((Unit × Option S.First) × Option S.Main) ((Unit × Com₁) × Com₂)
  | none => .close (some (x₁, x, point, none)) (fun _ => .pure none) fun _ _ => .pure false
  | some x₂ =>
    .draw E (fun ts => match ts.1.2, ts.2 with
        | some f, some m => batchExceptionsAt S.generator (R.placesAt Ds x.lists)
            (S.opening f) point (S.body f m)
        | _, _ => ∅) fun batch => A.fineTail argue x₁ x point x₂.1 batch

omit [Nonempty Com₁] in
theorem fineRest_some (x₁ : {x : A.Clear // A.ClearSized x}) :
    A.fineRest sized commit₂ argue (some x₁) =
      .draw (SpotCoins Ds) (fun ts => match ts.2 with
          | none => ∅
          | some f => S.spotExceptions f) fun x =>
        .draw (Fin ℓz → E) (fun ts => match ts.2 with
            | none => ∅
            | some f => pointExceptions S.generator (S.opening f)) fun point =>
          .send (Option S.Main) (Option {x : Shown // sized x}) Com₂ (fun ts m => match ts.2 with
              | none => none
              | some f => m.bind fun m => sizedPart sized (S.shown f m)) commit₂
            (A.fineBranch sized argue x₁.1 x point) :=
  rfl

omit [DecidableEq K] in
/-- The table game after the batching challenge is the public argument on the two tables
followed by the last test, at clear parts that are the tables'. -/
theorem argument_bind_eq (x₁ : A.Clear) (x₂ : Shown) (x : SpotCoins Ds) (point : Fin ℓz → E)
    (batch : E) (f : S.First) (m : S.Main) (h₁ : x₁ = A.clear (S.opening f).seen)
    (h₂ : x₂ = S.shown f m) :
    (((A.rounds ((A.fill x₁).view (R.placesAt Ds x.lists) x₂ point batch)).run (f, m)).bind fun p =>
          .pure (if A.test ((A.fill x₁).view (R.placesAt Ds x.lists) x₂ point batch) (f, m) p then
            some (⟨S.transcript f point m batch, x, S.word f⟩ : R.CoinTranscript Ds E)
          else none)) =
      Game.bind (A.argument (R.placesAt Ds x.lists) f point m batch) fun ok =>
        .pure (if ok then some ⟨S.transcript f point m batch, x, S.word f⟩ else none) := by
  subst h₁ h₂
  rw [A.argument_eq, Game.bind_assoc, A.rounds_fill, A.test_fill]
  rfl

variable (key : Key)

/-- The map after the batching challenge. -/
noncomputable def tailEmb (x₁ : A.Clear) (x : SpotCoins Ds) (point : Fin ℓz → E) (x₂ : Shown)
    (batch : E) (f : S.First) (m : S.Main) (cs : (Unit × Com₁) × Com₂) :
    Emb ((A.fineTail argue x₁ x point x₂ batch).real key cs)
      (((A.rounds ((A.fill x₁).view (R.placesAt Ds x.lists) x₂ point batch)).run (f, m)).bind fun p =>
          .pure (if A.test ((A.fill x₁).view (R.placesAt Ds x.lists) x₂ point batch) (f, m) p then
            some (⟨S.transcript f point m batch, x, S.word f⟩ : R.CoinTranscript Ds E)
          else none)) :=
  TGame.emb _ _ _ key (f, m) _ _ _ _ _ cs

open Classical in
/-- The map after the main table's message, to the table game after the main table
`second`. It stops unless the clear part is that of the table. -/
noncomputable def mainEmb (x₁ : A.Clear) (f : S.First) (h₁ : x₁ = A.clear (S.opening f).seen)
    (x : SpotCoins Ds) (point : Fin ℓz → E) (c₁ : Com₁) :
    (x₂ : Option {x : Shown // sized x}) → (second : Option S.Main) → (c₂ : Com₂) →
      Emb ((A.fineBranch sized argue x₁ x point x₂).real key (((), c₁), c₂))
        (A.gameMain f x point second)
  | some x₂, some m, c₂ =>
      if h₂ : x₂.1 = S.shown f m then
        .draw fun batch => Emb.cast (A.argument_bind_eq x₁ x₂.1 x point batch f m h₁ h₂)
          (A.tailEmb argue key x₁ x point x₂.1 batch f m (((), c₁), c₂))
      else .cut _ _
  | _, _, _ => .cut _ _

open Classical in
/-- The map after the first message, to the table game after the first table `first`. It
stops unless the clear part is that of the table. -/
noncomputable def restEmb : (x₁ : Option {x : A.Clear // A.ClearSized x}) → (first : Option S.First) →
    (c₁ : Com₁) → (A.fineRest sized commit₂ argue x₁).Tables →
      Emb ((A.fineRest sized commit₂ argue x₁).real key ((), c₁)) (A.gameFirst first)
  | some x₁, some f, c₁, w =>
      if h₁ : x₁.1 = A.clear (S.opening f).seen then
        .draw fun x => .draw fun point => .recv (fun m₂ => (w x point).1 m₂) fun m₂ =>
          A.mainEmb sized argue key x₁.1 f h₁ x point c₁ m₂.1 ((w x point).1 m₂) m₂.2
      else .cut _ _
  | _, _, _, _ => .cut _ _

variable (commit₁ : Key → Option S.First → Com₁)

/-- **The map of the committed game of the fine protocol into the table game, along the
tables `w`.** A message is sent to the table that `w` reads at it, and a coin to the same
coin. The map stops at a message whose clear part is not that of its table, and the table
game has ended where the opening argument runs. -/
noncomputable def fineEmb (w : (A.fine sized commit₁ commit₂ argue).protocol.Tables) :
    Emb ((A.fine sized commit₁ commit₂ argue).real key) A.game :=
  Emb.cast A.game_eq.symm
    (Emb.recv (fun m => w.1 m) fun m =>
      A.restEmb sized commit₂ argue key m.1 (w.1 m) m.2 (w.2 m.1) :
      Emb (Game.recv (Option {x : A.Clear // A.ClearSized x} × Com₁) fun m =>
          (A.fineRest sized commit₂ argue m.1).real key ((), m.2))
        (Game.recv (Option S.First) A.gameFirst))

omit [DecidableEq K] [Nonempty Com₁] [Nonempty Com₂] in
theorem tailEmb_explained (x₁ : A.Clear) (x : SpotCoins Ds) (point : Fin ℓz → E) (x₂ : Shown)
    (batch : E) (f : S.First) (m : S.Main) (cs : (Unit × Com₁) × Com₂)
    (rel : (A.fineTail argue x₁ x point x₂ batch).Relaxation)
    (w : (A.fineTail argue x₁ x point x₂ batch).Tables)
    (steps : List (Step ((A.fineTail argue x₁ x point x₂ batch).real key cs)))
    (p : Pos ((A.fineTail argue x₁ x point x₂ batch).real key cs)) (b : A.FineView × Bool)
    (y : A.FineView × R.CoinTranscript Ds E) (followed : follow _ steps p = some b)
    (explained : (A.fineTail argue x₁ x point x₂ batch).ExplainsWith rel w key
      (((), some f), some m) cs p y) :
    (A.tailEmb argue key x₁ x point x₂ batch f m cs).Live p ∧
      (A.tailEmb argue key x₁ x point x₂ batch f m cs).result p = some (some y.2) :=
  TGame.emb_explained _ _ _ key (f, m) _ _ _ (((), some f), some m) cs rel w steps p b y rfl
    followed explained

omit [DecidableEq K] [Nonempty Com₁] [Nonempty Com₂] in
theorem mainEmb_explained (x₁ : A.Clear) (f : S.First) (h₁ : x₁ = A.clear (S.opening f).seen)
    (x : SpotCoins Ds) (point : Fin ℓz → E) (c₁ : Com₁) :
    ∀ (x₂ : Option {x : Shown // sized x}) (second : Option S.Main) (c₂ : Com₂)
      (rel : (A.fineBranch sized argue x₁ x point x₂).Relaxation)
      (w : (A.fineBranch sized argue x₁ x point x₂).Tables)
      (steps : List (Step ((A.fineBranch sized argue x₁ x point x₂).real key (((), c₁), c₂))))
      (p : Pos ((A.fineBranch sized argue x₁ x point x₂).real key (((), c₁), c₂)))
      (b : A.FineView × Bool) (y : A.FineView × R.CoinTranscript Ds E),
      follow _ steps p = some b →
      (A.fineBranch sized argue x₁ x point x₂).ExplainsWith rel w key (((), some f), second)
        (((), c₁), c₂) p y →
      (second.bind fun m => sizedPart sized (S.shown f m)) = x₂ →
      (A.mainEmb sized argue key x₁ f h₁ x point c₁ x₂ second c₂).Live p ∧
        (A.mainEmb sized argue key x₁ f h₁ x point c₁ x₂ second c₂).result p =
          some (some y.2) := by
  classical
  rintro (_ | x₂) second c₂ rel w steps p b y followed explained clear
  · exact absurd (Game.pure.inj explained.1) (by simp)
  rcases second with _ | m
  · cases clear
  have h₂ : x₂.1 = S.shown f m := sizedPart_eq_some clear
  have unfolded : A.mainEmb sized argue key x₁ f h₁ x point c₁ (some x₂) (some m) c₂ =
      .draw fun batch => Emb.cast (A.argument_bind_eq x₁ x₂.1 x point batch f m h₁ h₂)
        (A.tailEmb argue key x₁ x point x₂.1 batch f m (((), c₁), c₂)) :=
    dite_eq_left h₂
  rw [unfolded]
  match p with
  | none => exact explained.elim
  | some ⟨batch, q⟩ =>
    have followed' : follow ((A.fineTail argue x₁ x point x₂.1 batch).real key (((), c₁), c₂))
        (steps.filterMap (Step.belowDraw batch)) q = some b := by
      have h := followed
      simp only [fineBranch, CommitProtocol.real, follow] at h
      split_ifs at h
      exact h
    have inner := A.tailEmb_explained argue key x₁ x point x₂.1 batch f m (((), c₁), c₂)
      (rel batch) (w batch) _ q b y followed' explained.2
    exact ⟨(Emb.cast_live _ _ q).mpr inner.1, (Emb.cast_result _ _ q).trans inner.2⟩

omit [Nonempty Com₁] in
theorem restEmb_explained : ∀ (x₁ : Option {x : A.Clear // A.ClearSized x}) (first : Option S.First)
    (c₁ : Com₁) (rel : (A.fineRest sized commit₂ argue x₁).Relaxation)
    (w : (A.fineRest sized commit₂ argue x₁).Tables)
    (steps : List (Step ((A.fineRest sized commit₂ argue x₁).real key ((), c₁))))
    (p : Pos ((A.fineRest sized commit₂ argue x₁).real key ((), c₁)))
    (b : A.FineView × Bool) (y : A.FineView × R.CoinTranscript Ds E),
    follow _ steps p = some b →
    (A.fineRest sized commit₂ argue x₁).ExplainsWith rel w key ((), first) ((), c₁) p y →
    (first.bind fun f => sizedPart A.ClearSized (A.clear (S.opening f).seen)) = x₁ →
    (A.restEmb sized commit₂ argue key x₁ first c₁ w).Live p ∧
      (A.restEmb sized commit₂ argue key x₁ first c₁ w).result p = some (some y.2) := by
  classical
  rintro (_ | x₁) first c₁ rel w steps p b y followed explained clear
  · exact absurd (Game.pure.inj explained.1) (by simp)
  rcases first with _ | f
  · cases clear
  have h₁ : x₁.1 = A.clear (S.opening f).seen := sizedPart_eq_some clear
  have unfolded : A.restEmb sized commit₂ argue key (some x₁) (some f) c₁ w =
      .draw fun x => .draw fun point => .recv (fun m₂ => (w x point).1 m₂) fun m₂ =>
        A.mainEmb sized argue key x₁.1 f h₁ x point c₁ m₂.1 ((w x point).1 m₂) m₂.2 :=
    dite_eq_left h₁
  rw [unfolded]
  match p with
  | none => exact explained.elim
  | some ⟨x, none⟩ => exact explained.2.elim
  | some ⟨x, some ⟨point, none⟩⟩ => exact explained.2.2.elim
  | some ⟨x, some ⟨point, some ⟨m₂, q⟩⟩⟩ =>
    have followed' : follow ((A.fineBranch sized argue x₁.1 x point m₂.1).real key
        (((), c₁), m₂.2)) (((steps.filterMap (Step.belowDraw x)).filterMap
          (Step.belowDraw point)).filterMap (Step.belowRecv m₂)) q = some b := by
      have h := followed
      simp only [fineRest, CommitProtocol.real, follow] at h
      split_ifs at h
      exact h
    exact A.mainEmb_explained sized argue key x₁.1 f h₁ x point c₁ m₂.1 ((w x point).1 m₂) m₂.2
      ((rel x point).2 m₂.1) ((w x point).2 m₂.1) _ q b y followed' explained.2.2.2.2
      explained.2.2.1

/-- **Tables that explain an accepted path send it to an accepting path of the table game on
those tables and the same coins.** For every choice of the commitments and the opening
argument: if the committed verifier accepts the final path of a run and the tables `w`
explain it with the transcript `y.2`, then the map of `w` keeps the path, and the table game
ends at its image with `some y.2`. -/
theorem fine_explained_aligned {α : Type}
    (rel : (A.fine sized commit₁ commit₂ argue).protocol.Relaxation)
    (r : (A.fine sized commit₁ commit₂ argue).Run key α)
    (w : (A.fine sized commit₁ commit₂ argue).protocol.Tables)
    (y : A.FineView × R.CoinTranscript Ds E)
    (accepted : (A.fine sized commit₁ commit₂ argue).Accepted key r)
    (explained : (A.fine sized commit₁ commit₂ argue).Explained rel key r w y) :
    (A.fineEmb sized commit₂ argue key commit₁ w).Live r.2.1 ∧
      (A.fineEmb sized commit₂ argue key commit₁ w).result r.2.1 = some (some y.2) := by
  obtain ⟨steps, p, a⟩ := r
  obtain ⟨v, followed⟩ := accepted
  match p with
  | none => exact explained.elim
  | some ⟨m, q⟩ =>
    have followed' : follow ((A.fineRest sized commit₂ argue m.1).real key ((), m.2))
        (steps.filterMap (Step.belowRecv m)) q = some (v, true) := by
      have h := followed
      simp only [Committed.real, follow] at h
      exact h
    have inner := A.restEmb_explained sized commit₂ argue key m.1 (w.1 m) m.2 (rel.2 m.1)
      (w.2 m.1) _ q _ y followed' explained.2.2 explained.1
    exact ⟨(Emb.cast_live A.game_eq.symm _ _).mpr inner.1,
      (Emb.cast_result A.game_eq.symm _ _).trans inner.2⟩

end DirectCloseCoin.Argued

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
