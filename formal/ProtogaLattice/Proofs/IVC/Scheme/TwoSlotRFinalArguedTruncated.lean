import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedClear
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedAligned
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalTruncated

/-!
# Variant R: the game around any argument with public rounds, with truncated tables as their
own commitments

Decision records: `paper/decisions/DR-050-final-composition.md` and
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 20.

`TwoSlotRFinalTruncated` names the truncated tables of the first register, whose last test
reads the first `2^wVars` cells of one table. Here are the truncated tables of the game around
any argument with public rounds and one test (`DirectCloseCoin.Argued`). What the last test
reads is a field of the structure: a property that every public result of the rounds has, and
that the test at a result with it is the same on two tables and on the tables of their cuts.
For the first register the property is the length of the point and the field follows from
`argumentTest_congr`. For a register on two committed tables it follows from the test's
congruence in each of the two tables (`Solved.argued_test_congr`).

* `Argued.Truncation`: **the truncated tables.**
* `Truncation.commit₁`, `Truncation.commit₂`, `Truncation.argue`, `Truncation.tables`: the
  commitments, the opening argument, and the tables read off the commitments.
* `Truncation.fine_argueComplete`: **the argument is complete.**
* `Truncation.fine_reads`: **the argument accepts only what the tables read explain.**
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
  {S : R.DirectCloseCoin Ds Shown O E Paths} (A : S.Argued) (sized : Shown → Prop)

/-- **Truncated tables.** `T₁` and `T₂` are the truncated first and main tables, each with
the table it stands for (`lift₁`, `lift₂`) and a cut of a table to its truncated one
(`cut₁`, `cut₂`), which returns nothing for a table with no truncated one. The cut of the
table of a truncated table is that truncated table. A first table whose clear part is
within its bound has a cut with the same clear part (`seen`); so does a main table, beside
a first table that has a cut (`shown`). Every public result of the rounds has `Sized`
(`ends`), and at a result with `Sized` the last test on two tables is the test on the tables
of their cuts (`test`). -/
structure Truncation (T₁ T₂ : Type) where
  lift₁ : T₁ → S.First
  lift₂ : T₂ → S.Main
  cut₁ : S.First → Option T₁
  cut₂ : S.Main → Option T₂
  cut_lift₁ : ∀ t, cut₁ (lift₁ t) = some t
  cut_lift₂ : ∀ u, cut₂ (lift₂ u) = some u
  seen : ∀ f, (S.opening f).seen.Sized →
    ∃ t, cut₁ f = some t ∧ (S.opening (lift₁ t)).seen = (S.opening f).seen
  shown : ∀ f t m, cut₁ f = some t → sized (S.shown f m) →
    ∃ u, cut₂ m = some u ∧ S.shown (lift₁ t) (lift₂ u) = S.shown f m
  Sized : A.End → Prop
  ends : ∀ V, (A.rounds V).Ends Sized
  test : ∀ f t m u, cut₁ f = some t → cut₂ m = some u → ∀ V o, Sized o →
    A.test V (lift₁ t, lift₂ u) o = A.test V (f, m) o

namespace Truncation

variable {A sized} {T₁ T₂ : Type} (U : A.Truncation sized T₁ T₂) {Key : Type}

/-- The commitment of a first table: its cut. -/
def commit₁ : Key → Option S.First → Option T₁ :=
  fun _ f => f.bind U.cut₁

/-- The commitment of a main table: its cut. -/
def commit₂ : Key → Option S.Main → Option T₂ :=
  fun _ m => m.bind U.cut₂

/-- **The opening argument**: the clear check on the tables of the two truncated tables. -/
noncomputable def argue : Key → Option T₁ → Option T₂ → A.FineView → Game Bool :=
  fun key c₁ c₂ v => A.clearArgue key (c₁.map U.lift₁) (c₂.map U.lift₂) v

omit [DecidableEq K] in
theorem commit₁_lift (key : Key) (c₁ : Option T₁) : U.commit₁ key (c₁.map U.lift₁) = c₁ := by
  cases c₁ with
  | none => rfl
  | some t => exact U.cut_lift₁ t

omit [DecidableEq K] in
theorem commit₂_lift (key : Key) (c₂ : Option T₂) : U.commit₂ key (c₂.map U.lift₂) = c₂ := by
  cases c₂ with
  | none => rfl
  | some u => exact U.cut_lift₂ u

variable (Key) in
/-- The tables after the main table's message: each message is its own table. -/
noncomputable def branchTables (x₁ : A.Clear) (x : SpotCoins Ds) (point : Fin ℓz → E) :
    (x₂ : Option {x : Shown // sized x}) →
      (A.fineBranch (Com₁ := Option T₁) sized (U.argue (Key := Key)) x₁ x point x₂).Tables
  | none => ()
  | some _ => fun _ => TGame.ownTables _ _ _ _ _ _ _ _

variable (Key) in
/-- The tables after the first message: the main table is that of its commitment. -/
noncomputable def restTables : (x₁ : Option {x : A.Clear // A.ClearSized x}) →
    (A.fineRest (Com₁ := Option T₁) sized (U.commit₂ (Key := Key)) U.argue x₁).Tables
  | none => ()
  | some x₁ => fun x point =>
      (fun m₂ => m₂.2.map U.lift₂, fun x₂ => U.branchTables Key x₁.1 x point x₂)

variable (Key) in
/-- **The tables read off the commitments**: the table of each truncated table, and each
clear message. -/
noncomputable def tables : (A.fine sized (U.commit₁ (Key := Key)) U.commit₂ U.argue).protocol.Tables :=
  (fun m => m.2.map U.lift₁, fun x₁ => U.restTables Key x₁)

omit [DecidableEq K] in
/-- What the argument's acceptance at a view says of the two truncated tables. -/
theorem argue_accepts {c₁ : Option T₁} {c₂ : Option T₂} {x₁ : A.Clear}
    {x : SpotCoins Ds} {point : Fin ℓz → E} {x₂ : Shown} {p : A.End} {batch : E}
    (accepted : A.ClearOpens (c₁.map U.lift₁) (c₂.map U.lift₂)
      (some (x₁, x, point, some ((x₂, p), batch)))) :
    ∃ f m, c₁.map U.lift₁ = some f ∧ c₂.map U.lift₂ = some m ∧ x₁ = A.clear (S.opening f).seen ∧
      x₂ = S.shown f m ∧
      A.test ((A.fill x₁).view (R.placesAt Ds x.lists) x₂ point batch) (f, m) p = true := by
  obtain ⟨f, m, x', point', p', batch', first, second, view, passed⟩ := accepted
  simp only [Option.some.injEq, Prod.mk.injEq] at view
  obtain ⟨rfl, rfl, rfl, ⟨rfl, rfl⟩, rfl⟩ := view
  exact ⟨f, m, first, second, rfl, rfl, by rw [A.test_fill]; exact passed⟩

/-- **The argument is complete** along the protocol whose commitments are the truncated
tables. -/
theorem fine_argueComplete (key : Key) :
    (A.fine sized (U.commit₁ (Key := Key)) U.commit₂ U.argue).protocol.ArgueComplete key () () := by
  rintro (_ | f)
  · exact fun (accepted : (none : Option (R.CoinTranscript Ds E)).isSome = true) =>
      absurd accepted (by simp)
  show (A.fineRest sized U.commit₂ U.argue (sizedPart A.ClearSized (A.clear (S.opening f).seen))).ArgueComplete
    key ((), some f) ((), U.commit₁ key (some f))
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
    | some x₂ => _) (((), some f), some m) (((), U.commit₁ key (some f)), U.commit₂ key (some m))
  rcases second : sizedPart sized (S.shown f m) with _ | x₂
  · exact fun (accepted : (none : Option (R.CoinTranscript Ds E)).isSome = true) =>
      absurd accepted (by simp)
  obtain ⟨x₂, sized₂⟩ := x₂
  obtain rfl : x₂ = S.shown f m := sizedPart_eq_some second
  intro batch
  refine TGame.protocol_argueComplete_of_ends _ _ _ key U.Sized _ _ _ _ _
    (U.ends _) fun p t ends present accepted => ?_
  obtain rfl : (f, m) = t := Option.some.inj present
  dsimp only at accepted
  split at accepted
  · rename_i passed
    rw [A.test_fill] at passed
    obtain ⟨t₁, cut₁, seen⟩ := U.seen f ((A.clearSized_iff _).mp sized₁)
    obtain ⟨u, cut₂, shown⟩ := U.shown f t₁ m cut₁ sized₂
    refine (A.clearArgue_accepts_iff key _ _ _).mpr ⟨U.lift₁ t₁, U.lift₂ u, x, point, p, batch,
      ?_, ?_, ?_, ?_⟩
    · show ((some f).bind U.cut₁).map U.lift₁ = _
      rw [Option.bind_some, cut₁]
      rfl
    · show ((some m).bind U.cut₂).map U.lift₂ = _
      rw [Option.bind_some, cut₂]
      rfl
    · rw [seen, shown]
    · rw [seen, shown, U.test f t₁ m u cut₁ cut₂ _ p ends]
      exact passed
  · exact absurd accepted (by simp)

omit [DecidableEq K] in
theorem branch_ends (key : Key) (x₁ : A.Clear) (x : SpotCoins Ds) (point : Fin ℓz → E)
    (c₁ : Option T₁) (c₂ : Option T₂) :
    ∀ x₂ : Option {x : Shown // sized x},
      (∀ x₂' p batch, x₂ = some x₂' → ¬ A.ClearOpens (c₁.map U.lift₁) (c₂.map U.lift₂)
        (some (x₁, x, point, some ((x₂'.1, p), batch)))) →
      ((A.fineBranch sized U.argue x₁ x point x₂).real key (((), c₁), c₂)).Ends
        fun y => y.2 = false := by
  classical
  rintro (_ | x₂) no
  · exact rfl
  · intro batch
    exact TGame.protocol_real_ends _ _ _ key _ _ _ _ _ _ _ fun p =>
      decide_eq_false (no x₂ p batch rfl)

theorem rest_ends (key : Key) (c₁ : Option T₁) :
    ∀ x₁ : Option {x : A.Clear // A.ClearSized x},
      (∀ x₁' x point (c₂ : Option T₂) (x₂ : Shown) p batch, x₁ = some x₁' →
        ¬ A.ClearOpens (c₁.map U.lift₁) (c₂.map U.lift₂)
          (some (x₁'.1, x, point, some ((x₂, p), batch)))) →
      ((A.fineRest sized U.commit₂ U.argue x₁).real key ((), c₁)).Ends fun y => y.2 = false := by
  rintro (_ | x₁) no
  · exact rfl
  · intro x point m₂
    exact U.branch_ends key x₁.1 x point c₁ m₂.2 m₂.1 fun x₂' p batch _ =>
      no x₁ x point m₂.2 x₂'.1 p batch rfl

omit [DecidableEq K] in
theorem branch_reads (key : Key) (x₁ : A.Clear) (x : SpotCoins Ds) (point : Fin ℓz → E)
    (c₁ : Option T₁) (c₂ : Option T₂) :
    ∀ x₂ : Option {x : Shown // sized x},
      (A.fineBranch sized U.argue x₁ x point x₂).Reads (CommitProtocol.Relaxation.exact _)
        (U.branchTables Key x₁ x point x₂) key (((), c₁.map U.lift₁), c₂.map U.lift₂)
        (((), c₁), c₂) := by
  classical
  rintro (_ | x₂)
  · exact fun accepted => absurd accepted (by simp)
  · intro batch
    refine TGame.protocol_reads _ _ _ key _ _ _ _ _ _ _ fun p accepted => ?_
    obtain ⟨f, m, first, second, -, -, passed⟩ := U.argue_accepts (of_decide_eq_true accepted)
    simp only [first, second, Option.bind_some, passed, ite_true, Option.isSome_some]

theorem rest_reads (key : Key) (c₁ : Option T₁) :
    ∀ x₁ : Option {x : A.Clear // A.ClearSized x},
      (A.fineRest sized U.commit₂ U.argue x₁).Reads (CommitProtocol.Relaxation.exact _)
        (U.restTables Key x₁) key ((), c₁.map U.lift₁) ((), c₁) := by
  rintro (_ | x₁)
  · exact fun accepted => absurd accepted (by simp)
  · intro x point m₂
    refine ⟨fun _ => U.branch_reads key x₁.1 x point c₁ m₂.2 m₂.1, fun inconsistent => ?_⟩
    refine U.branch_ends key x₁.1 x point c₁ m₂.2 m₂.1 fun x₂' p batch same accepted =>
      inconsistent ⟨?_, U.commit₂_lift key m₂.2⟩
    obtain ⟨f, m, first, second, -, shown, -⟩ := U.argue_accepts accepted
    show (match c₁.map U.lift₁ with
      | none => none
      | some f => (m₂.2.map U.lift₂).bind fun m => sizedPart sized (S.shown f m)) = m₂.1
    rw [first, second, same]
    exact sizedPart_of_eq x₂' shown

/-- **The argument accepts only what the tables read off the commitments explain**, with no
slack in the openings: a commitment opens to the table of its truncated table and to no
other. Where the argument accepts, the two commitments are truncated tables whose tables
have the clear parts on the path and pass the last test at the view. -/
theorem fine_reads (key : Key) :
    (A.fine sized (U.commit₁ (Key := Key)) U.commit₂ U.argue).protocol.Reads
      (CommitProtocol.Relaxation.exact _) (U.tables Key) key () () := by
  intro m
  refine ⟨fun _ => U.rest_reads key m.2 m.1, fun inconsistent => ?_⟩
  refine U.rest_ends key m.2 m.1 fun x₁' x point c₂ x₂ p batch same accepted =>
    inconsistent ⟨?_, U.commit₁_lift key m.2⟩
  obtain ⟨f, m', first, -, seen, -, -⟩ := U.argue_accepts accepted
  show ((m.2.map U.lift₁).bind fun f => sizedPart A.ClearSized (A.clear (S.opening f).seen)) = m.1
  rw [first, same]
  exact sizedPart_of_eq x₁' seen

end Truncation

end DirectCloseCoin.Argued

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
