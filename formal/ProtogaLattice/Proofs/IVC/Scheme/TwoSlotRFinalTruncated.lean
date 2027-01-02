import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalClear
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalAligned
import ProtogaLattice.Proofs.Compression.Commit.PublicGameReads
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedClaimEnds

/-!
# Variant R: the direct close with truncated tables as their own commitments

Decision record: `paper/decisions/DR-050-final-composition.md`.

`DirectCloseCoin.clearArgue` checks the two tables in the clear, with the tables as their
own commitments. Where a table is a function on `ℕ` the commitments then have infinitely
many values and the committed game has no codec. The verifier reads finitely much of a
table, so a commitment can be the part it reads. A `Truncation` names that part: two types
of truncated tables with a table for each, a cut of each table to its truncated one, and
the facts that the cut loses nothing the verifier reads.

For the instance whose commitments are the truncated tables and whose opening argument is
the clear check on their tables, this file proves that the argument is complete, and that
it accepts only what the tables read off the commitments explain
(`CommitProtocol.Reads`), with no slack in the openings.

* `DirectCloseCoin.ArgEnd.Sized`, `DirectCloseCoin.publicArgument_ends`,
  `DirectCloseCoin.argumentTest_congr`: **the last test reads the first `2^wVars` cells of
  the table**, at every public result of the argument.
* `DirectCloseCoin.Truncation`: **the truncated tables.**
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

theorem sizedPart_of_eq {α : Type} {P : α → Prop} {a : α} (x : {a // P a}) (same : x.1 = a) :
    sizedPart P a = some x := by
  subst same
  exact sizedPart_pos x.2

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  (S : R.DirectCloseCoin Ds Shown O E) (sized : Shown → Prop)

/-- The point of the main sum-check in a public result has `wVars` coordinates. -/
def ArgEnd.Sized (o : S.ArgEnd) : Prop :=
  ∀ p, o = some p → p.2.2.2.2.1.length = S.wVars

omit [DecidableEq K] in
/-- Every public result of the argument has a point of `wVars` coordinates. -/
theorem publicArgument_ends (V : R.CompactView Ds Shown E) (claimed : CircuitKind → K)
    (point : Fin ℓz → E) (batch : E) :
    (S.publicArgument V claimed point batch).Ends (ArgEnd.Sized S) :=
  fun _ => publicSharedGame_ends _ _ _ _ _ _ _ _ _ _ _ _ _

omit [DecidableEq K] in
/-- **The last test reads the first `2^wVars` cells of the opened table**, at a public
result of the argument. -/
theorem argumentTest_congr (V : R.CompactView Ds Shown E) (ts ts' : S.First × S.Main)
    (o : S.ArgEnd) (sized : ArgEnd.Sized S o)
    (same : ∀ x < 2 ^ S.wVars, S.table ts.1 ts.2 x = S.table ts'.1 ts'.2 x) :
    S.argumentTest V ts o = S.argumentTest V ts' o :=
  sharedTest_congr S.wVars (S.forms V) o sized same

/-- **Truncated tables.** `T₁` and `T₂` are the truncated first and main tables, each with
the table it stands for (`lift₁`, `lift₂`) and a cut of a table to its truncated one
(`cut₁`, `cut₂`), which returns nothing for a table with no truncated one. The cut of the
table of a truncated table is that truncated table. A first table whose clear part is
within its bound has a cut with the same clear part (`seen`); so does a main table, beside
a first table that has a cut (`shown`); and the table that the argument opens has, in its
first `2^wVars` cells, the cells of the table of the cuts (`table`). The argument's last test
reads no other cell (`argumentTest_congr`). -/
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
  table : ∀ f t m u, cut₁ f = some t → cut₂ m = some u →
    ∀ x < 2 ^ S.wVars, S.table (lift₁ t) (lift₂ u) x = S.table f m x

namespace Truncation

variable {S sized} {T₁ T₂ : Type} (U : S.Truncation sized T₁ T₂) {Key : Type}

/-- The commitment of a first table: its cut. -/
def commit₁ : Key → Option S.First → Option T₁ :=
  fun _ f => f.bind U.cut₁

/-- The commitment of a main table: its cut. -/
def commit₂ : Key → Option S.Main → Option T₂ :=
  fun _ m => m.bind U.cut₂

/-- **The opening argument**: the clear check on the tables of the two truncated tables. -/
noncomputable def argue : Key → Option T₁ → Option T₂ → S.FineView → Game Bool :=
  fun key c₁ c₂ v => S.clearArgue key (c₁.map U.lift₁) (c₂.map U.lift₂) v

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
noncomputable def branchTables (x₁ : R.Seen) (x : SpotCoins Ds) (point : Fin ℓz → E) :
    (x₂ : Option {x : Shown // sized x}) →
      (S.fineBranch (Com₁ := Option T₁) sized (U.argue (Key := Key)) x₁ x point x₂).Tables
  | none => ()
  | some _ => fun _ => TGame.ownTables _ _ _ _ _ _ _ _

variable (Key) in
/-- The tables after the first message: the main table is that of its commitment. -/
noncomputable def restTables : (x₁ : Option {x : R.Seen // x.Sized}) →
    (S.fineRest (Com₁ := Option T₁) sized (U.commit₂ (Key := Key)) U.argue x₁).Tables
  | none => ()
  | some x₁ => fun x point =>
      (fun m₂ => m₂.2.map U.lift₂, fun x₂ => U.branchTables Key x₁.1 x point x₂)

variable (Key) in
/-- **The tables read off the commitments**: the table of each truncated table, and each
clear message. -/
noncomputable def tables : (S.fine sized (U.commit₁ (Key := Key)) U.commit₂ U.argue).protocol.Tables :=
  (fun m => m.2.map U.lift₁, fun x₁ => U.restTables Key x₁)

omit [DecidableEq K] in
/-- What the argument's acceptance at a view says of the two truncated tables. -/
theorem argue_accepts {c₁ : Option T₁} {c₂ : Option T₂} {x₁ : R.Seen}
    {x : SpotCoins Ds} {point : Fin ℓz → E} {x₂ : Shown} {p : S.ArgEnd} {batch : E}
    (accepted : S.ClearOpens (c₁.map U.lift₁) (c₂.map U.lift₂)
      (some (x₁, x, point, some ((x₂, p), batch)))) :
    ∃ f m, c₁.map U.lift₁ = some f ∧ c₂.map U.lift₂ = some m ∧ x₁ = (S.opening f).seen ∧
      x₂ = S.shown f m ∧
      S.argumentTest (x₁.view (R.placesAt Ds x.lists) x₂ point batch) (f, m) p = true := by
  obtain ⟨f, m, x', point', p', batch', first, second, view, passed⟩ := accepted
  simp only [Option.some.injEq, Prod.mk.injEq] at view
  obtain ⟨rfl, rfl, rfl, ⟨rfl, rfl⟩, rfl⟩ := view
  exact ⟨f, m, first, second, rfl, rfl, passed⟩

/-- **The argument is complete** along the protocol whose commitments are the truncated
tables. -/
theorem fine_argueComplete (key : Key) :
    (S.fine sized (U.commit₁ (Key := Key)) U.commit₂ U.argue).protocol.ArgueComplete key () () := by
  rintro (_ | f)
  · exact fun (accepted : (none : Option (R.CoinTranscript Ds E)).isSome = true) =>
      absurd accepted (by simp)
  show (S.fineRest sized U.commit₂ U.argue (sizedPart Seen.Sized (S.opening f).seen)).ArgueComplete
    key ((), some f) ((), U.commit₁ key (some f))
  rcases first : sizedPart Seen.Sized (S.opening f).seen with _ | x₁
  · exact fun (accepted : (none : Option (R.CoinTranscript Ds E)).isSome = true) =>
      absurd accepted (by simp)
  obtain ⟨x₁, sized₁⟩ := x₁
  obtain rfl : x₁ = (S.opening f).seen := sizedPart_eq_some first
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
  refine TGame.protocol_argueComplete_of_ends _ _ _ key (ArgEnd.Sized S) _ _ _ _ _
    (S.publicArgument_ends _ _ _ _) fun p t ends present accepted => ?_
  obtain rfl : (f, m) = t := Option.some.inj present
  dsimp only at accepted
  split at accepted
  · rename_i passed
    obtain ⟨t₁, cut₁, seen⟩ := U.seen f sized₁
    obtain ⟨u, cut₂, shown⟩ := U.shown f t₁ m cut₁ sized₂
    refine (S.clearArgue_accepts_iff key _ _ _).mpr ⟨U.lift₁ t₁, U.lift₂ u, x, point, p, batch,
      ?_, ?_, ?_, ?_⟩
    · show ((some f).bind U.cut₁).map U.lift₁ = _
      rw [Option.bind_some, cut₁]
      rfl
    · show ((some m).bind U.cut₂).map U.lift₂ = _
      rw [Option.bind_some, cut₂]
      rfl
    · rw [seen, shown]
    · rw [seen, shown, S.argumentTest_congr _ (U.lift₁ t₁, U.lift₂ u) (f, m) p ends
        (U.table f t₁ m u cut₁ cut₂)]
      exact passed
  · exact absurd accepted (by simp)

omit [DecidableEq K] in
theorem branch_ends (key : Key) (x₁ : R.Seen) (x : SpotCoins Ds) (point : Fin ℓz → E)
    (c₁ : Option T₁) (c₂ : Option T₂) :
    ∀ x₂ : Option {x : Shown // sized x},
      (∀ x₂' p batch, x₂ = some x₂' → ¬ S.ClearOpens (c₁.map U.lift₁) (c₂.map U.lift₂)
        (some (x₁, x, point, some ((x₂'.1, p), batch)))) →
      ((S.fineBranch sized U.argue x₁ x point x₂).real key (((), c₁), c₂)).Ends
        fun y => y.2 = false := by
  classical
  rintro (_ | x₂) no
  · exact rfl
  · intro batch
    exact TGame.protocol_real_ends _ _ _ key _ _ _ _ _ _ _ fun p =>
      decide_eq_false (no x₂ p batch rfl)

theorem rest_ends (key : Key) (c₁ : Option T₁) :
    ∀ x₁ : Option {x : R.Seen // x.Sized},
      (∀ x₁' x point (c₂ : Option T₂) (x₂ : Shown) p batch, x₁ = some x₁' →
        ¬ S.ClearOpens (c₁.map U.lift₁) (c₂.map U.lift₂)
          (some (x₁'.1, x, point, some ((x₂, p), batch)))) →
      ((S.fineRest sized U.commit₂ U.argue x₁).real key ((), c₁)).Ends fun y => y.2 = false := by
  rintro (_ | x₁) no
  · exact rfl
  · intro x point m₂
    exact U.branch_ends key x₁.1 x point c₁ m₂.2 m₂.1 fun x₂' p batch _ =>
      no x₁ x point m₂.2 x₂'.1 p batch rfl

omit [DecidableEq K] in
theorem branch_reads (key : Key) (x₁ : R.Seen) (x : SpotCoins Ds) (point : Fin ℓz → E)
    (c₁ : Option T₁) (c₂ : Option T₂) :
    ∀ x₂ : Option {x : Shown // sized x},
      (S.fineBranch sized U.argue x₁ x point x₂).Reads (CommitProtocol.Relaxation.exact _)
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
    ∀ x₁ : Option {x : R.Seen // x.Sized},
      (S.fineRest sized U.commit₂ U.argue x₁).Reads (CommitProtocol.Relaxation.exact _)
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
    (S.fine sized (U.commit₁ (Key := Key)) U.commit₂ U.argue).protocol.Reads
      (CommitProtocol.Relaxation.exact _) (U.tables Key) key () () := by
  intro m
  refine ⟨fun _ => U.rest_reads key m.2 m.1, fun inconsistent => ?_⟩
  refine U.rest_ends key m.2 m.1 fun x₁' x point c₂ x₂ p batch same accepted =>
    inconsistent ⟨?_, U.commit₁_lift key m.2⟩
  obtain ⟨f, m', first, -, seen, -, -⟩ := U.argue_accepts accepted
  show ((m.2.map U.lift₁).bind fun f => sizedPart Seen.Sized (S.opening f).seen) = m.1
  rw [first, same]
  exact sizedPart_of_eq x₁' seen

end Truncation

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
