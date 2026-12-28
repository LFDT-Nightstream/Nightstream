import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalClass
import ProtogaLattice.Proofs.Compression.Game.RestorerPull
import ProtogaLattice.Proofs.Compression.Game.HonestReplay

/-!
# Variant R: the honest families of the truncated tables, from one printed family

Decision record: `paper/decisions/DR-050-final-composition.md`.

`truncated_milestone` takes two honesty facts of the classes of provers: the table class
holds an honest family (`DirectCloseCompressedHonest`) and the committed class at the codes
read through the map of the trees holds one (`DirectCloseCommittedHonest`). This file
reduces both to one statement about one machine.

The honest prover of the committed game is built on the challenge table
(`truncated_honest_family`): it asks no query, restores no position twice and at most as
often as a path of the table game draws, restores and names positions that the map of the
trees keeps, and the committed verifier accepts it with probability 1 with a view whose
statement has a valid run. Its image under the map is a family of provers of the table
game. If one machine within a profile prints that image at the codes of the table game,
then at that profile both classes hold an honest family (`truncated_honest_of_prints`): the
same machine prints the family at the codes read through the map (`Restorer.Prints.pull`),
because the map sends two kept positions to two positions (`Truncation.fine_apart`), and the
table game accepts the image wherever the committed verifier accepts the family
(`Truncation.fine_accepted`).

The table class holds an honest family at every profile at which the committed class does
(`truncated_compressed_of_committed`), so `truncated_milestone` needs the second fact alone
(`truncated_milestone_of_committed`).

What is not shown. No machine is built here. The statement left is that one machine within
the profile prints the image family, which is a family of provers and no machine: it comes
from an existence statement and its moves hold tables.

* `Restorer.memo_of_fresh`, `TGame.emb_apart`, `TGame.emb_accepted`: facts of the maps.
* `DirectCloseCoin.Truncation.fine_apart`: **the map of the trees sends two kept positions
  to two positions.**
* `DirectCloseCoin.Truncation.fine_accepted`: **the table game ends in an accepted
  transcript with the statement of the view, at the image of an accepted path.**
* `DirectCloseCoin.fine_real_canEnsure`: the committed game can be won where the table game
  can.
* `truncated_honest_family`: **the honest family of the committed games.**
* `truncated_image_accepted`: the table game accepts the image of an accepted family.
* `truncated_committed_of_prints`, `truncated_compressed_of_prints`,
  `truncated_honest_of_prints`: **both classes hold an honest family where one machine
  prints the image.**
* `seedMean_eq_one`, `truncated_compressed_of_committed`: **the table class holds an honest
  family where the committed class does.**
* `truncated_milestone_of_committed`: **the milestone with one honesty fact of the
  classes.**
-/

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.Protocols.IVC
open scoped BigOperators

variable {T F α β : Type}

theorem CanEnsure.and_ends {P Q : β → Prop} :
    ∀ {g : Game β}, g.CanEnsure P → g.Ends Q → g.CanEnsure fun a => P a ∧ Q a := by
  intro g
  induction g with
  | pure a => exact fun ensure ends => ⟨ensure, ends⟩
  | draw C bad next ih => exact fun ensure ends c => ih c (ensure c) (ends c)
  | recv M next ih => exact fun ⟨m, ensure⟩ ends => ⟨m, ih m ensure (ends m)⟩

theorem follow_of_pure {g : Game β} {a : β} (plain : g = Game.pure a) (steps : List (Step g))
    (p : Pos g) : follow g steps p = some a := by
  subst plain
  rfl

theorem Pos.eq_of_pure {g : Game β} (plain : ∃ a, g = Game.pure a) (p p' : Pos g) : p = p' := by
  obtain ⟨a, rfl⟩ := plain
  rfl

/-- **A prover that restores no position twice skips nothing.** -/
theorem Restorer.memo_of_fresh {g : Game β} : ∀ (X : Restorer T F g α) (acc : List (Step g))
    (seen : List (Pos g)), X.Fresh seen → (∀ p ∈ acc.map Sigma.fst, p ∈ seen) →
    X.memo acc = X := by
  intro X
  induction X with
  | query t k ih =>
    intro acc seen unseen sub
    exact congrArg (Restorer.query t) (funext fun u => ih u acc seen (unseen u) sub)
  | restore p next ih =>
    intro acc seen unseen sub
    have absent : answerAt p acc = none :=
      answerAt_eq_none_iff.mpr fun mem => unseen.1 (sub p mem)
    unfold Restorer.memo
    rw [absent]
    refine congrArg (Restorer.restore p) (funext fun c =>
      ih c (⟨p, c⟩ :: acc) (p :: seen) (unseen.2 c) fun p' mem => ?_)
    rcases List.mem_cons.mp mem with same | rest
    · exact same ▸ List.mem_cons_self
    · exact List.mem_cons_of_mem _ (sub p' rest)
  | name p a => exact fun _ _ _ _ => rfl

theorem expect_eq_one {ι : Type} [Fintype ι] {g : ι → ℝ} (le : ∀ i, g i ≤ 1)
    (mean : 𝔼 i, g i = 1) (i : ι) : g i = 1 := by
  have : Nonempty ι := ⟨i⟩
  have gap : 𝔼 i, (1 - g i) = 0 := by
    rw [Finset.expect_sub_distrib, Finset.expect_const Finset.univ_nonempty, mean, sub_self]
  have zero := (Finset.expect_eq_zero_iff_of_nonneg fun i _ => sub_nonneg.mpr (le i)).mp gap i
    (Finset.mem_univ i)
  linarith

/-- **A mean of probabilities that is 1 is 1 at every seed and tape.** -/
theorem seedMean_eq_one {tape : ℕ} {f : (Fin 32 → UInt8) → (Fin tape → Bool) → ℝ}
    (le : ∀ z r, f z r ≤ 1) (mean : seedMean tape f = 1) (z : Fin 32 → UInt8)
    (r : Fin tape → Bool) : f z r = 1 :=
  expect_eq_one (le z)
    (expect_eq_one (fun z => Finset.expect_le Finset.univ_nonempty fun r _ => le z r) mean z) r

end ProtogaLattice.Compression.Game

namespace ProtogaLattice.Compression

open Game

namespace TGame

variable {Key V A Ts₀ Cs₀ P : Type} (view : P → V) (check : Ts₀ → P → Option A)
  (argue : Key → Cs₀ → P → Game Bool) (key : Key) (t : Ts₀)

/-- **The map sends two kept positions to two positions, where the opening argument has no
move.** -/
theorem emb_apart (plain : ∀ c p, ∃ ok, argue key c p = Game.pure ok) (g : TGame Ts₀ P) :
    ∀ {Ts Cs : Type} (pt : Ts → Option Ts₀) (pc : Cs → Cs₀) (cs : Cs),
      (g.emb view check argue key t Ts Cs pt pc cs).Apart := by
  induction g with
  | pure p₀ =>
    intro Ts Cs pt pc cs
    obtain ⟨ok, same⟩ := plain (pc cs) p₀
    exact fun p p' _ _ => Pos.eq_of_pure
      ⟨(view p₀, ok), by simp only [protocol, CommitProtocol.real, same, Game.bind]⟩ p p'
  | draw C bad next ih =>
    intro Ts Cs pt pc cs
    exact fun c => ih c pt pc cs
  | recv M next ih =>
    intro Ts Cs pt pc cs
    exact ⟨fun m m' _ _ _ _ same => Prod.ext same rfl,
      fun m => ih m.1 (fun ts : Ts × M => pt ts.1) (fun cs : Cs × PUnit => pc cs.1) (cs, m.2)⟩

/-- **An answered path ends at the test's result, where the opening argument has no move.**
The image of the path ends in the test's result at the public result `p₀` of the path, the
view is that of `p₀`, and the opening argument returned the bit of the path. -/
theorem emb_accepted (plain : ∀ c p, ∃ ok, argue key c p = Game.pure ok) (g : TGame Ts₀ P) :
    ∀ {Ts Cs : Type} (pt : Ts → Option Ts₀) (pc : Cs → Cs₀) (cs : Cs)
      (steps : List (Step ((g.protocol view check argue pt pc).real key cs)))
      (p : Pos ((g.protocol view check argue pt pc).real key cs)) (b : V × Bool),
      follow _ steps p = some b →
      ∃ p₀, (g.emb view check argue key t Ts Cs pt pc cs).result p = some (check t p₀) ∧
        b.1 = view p₀ ∧ argue key (pc cs) p₀ = Game.pure b.2 := by
  induction g with
  | pure p₀ =>
    intro Ts Cs pt pc cs steps p b followed
    obtain ⟨ok, same⟩ := plain (pc cs) p₀
    have ended : ((TGame.pure p₀ : TGame Ts₀ P).protocol view check argue pt pc).real key cs =
        Game.pure (view p₀, ok) := by
      simp only [protocol, CommitProtocol.real, same, Game.bind]
    obtain rfl := Option.some.inj ((follow_of_pure ended steps p).symm.trans followed)
    exact ⟨p₀, rfl, rfl, same⟩
  | draw C bad next ih =>
    intro Ts Cs pt pc cs steps p b followed
    match p with
    | none => exact absurd followed (by simp [protocol, CommitProtocol.real, follow])
    | some ⟨c, q⟩ =>
      simp only [protocol, CommitProtocol.real, follow] at followed
      split_ifs at followed
      exact ih c pt pc cs _ q b followed
  | recv M next ih =>
    intro Ts Cs pt pc cs steps p b followed
    match p with
    | none => exact absurd followed (by simp [protocol, CommitProtocol.real, follow])
    | some ⟨m, q⟩ =>
      simp only [protocol, CommitProtocol.real, follow] at followed
      exact ih m.1 (fun ts : Ts × M => pt ts.1) (fun cs : Cs × PUnit => pc cs.1) (cs, m.2)
        _ q b followed

end TGame

end ProtogaLattice.Compression

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin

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
  {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  (S : R.DirectCloseCoin Ds Shown O E) (sized : Shown → Prop)

section Map

variable {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (commit₁ : Key → Option S.First → Com₁) (commit₂ : Key → Option S.Main → Com₂)
  (argue : Key → Com₁ → Com₂ → S.FineView → Game Bool) (key : Key)

omit [DecidableEq K] [Nonempty Com₁] [Nonempty Com₂] in
theorem tailEmb_apart (plain : ∀ c₁ c₂ v, ∃ ok, argue key c₁ c₂ v = Game.pure ok) (x₁ : R.Seen)
    (x : SpotCoins Ds) (point : Fin ℓz → E) (x₂ : Shown) (batch : E) (f : S.First) (m : S.Main)
    (cs : (Unit × Com₁) × Com₂) :
    (S.tailEmb argue key x₁ x point x₂ batch f m cs).Apart :=
  TGame.emb_apart _ _ _ key (f, m) (fun c _ => plain c.1 c.2 _) _ _ _ cs

omit [DecidableEq K] [Nonempty Com₁] [Nonempty Com₂] in
theorem tailEmb_accepted (plain : ∀ c₁ c₂ v, ∃ ok, argue key c₁ c₂ v = Game.pure ok)
    (x₁ : R.Seen) (x : SpotCoins Ds) (point : Fin ℓz → E) (x₂ : Shown) (batch : E) (f : S.First)
    (m : S.Main) (cs : (Unit × Com₁) × Com₂)
    (steps : List (Step ((S.fineTail argue x₁ x point x₂ batch).real key cs)))
    (p : Pos ((S.fineTail argue x₁ x point x₂ batch).real key cs)) (b : S.FineView × Bool)
    (followed : follow _ steps p = some b) :
    ∃ p₀, (S.tailEmb argue key x₁ x point x₂ batch f m cs).result p =
        some (if S.argumentTest (x₁.view (R.placesAt Ds x.lists) x₂ point batch) (f, m) p₀ then
          some (⟨S.transcript f point m batch, x, S.word f⟩ : R.CoinTranscript Ds E)
        else none) ∧
      b.1 = some (x₁, x, point, some ((x₂, p₀), batch)) ∧
      argue key cs.1.2 cs.2 (some (x₁, x, point, some ((x₂, p₀), batch))) = Game.pure b.2 :=
  TGame.emb_accepted _ _ _ key (f, m) (fun c _ => plain c.1 c.2 _) _ _ _ cs steps p b followed

omit [DecidableEq K] [Nonempty Com₁] [Nonempty Com₂] in
/-- A position that the map after the main table's message keeps has a main table with the
clear part of the message. -/
theorem mainEmb_live (x₁ : R.Seen) (f : S.First) (h₁ : x₁ = (S.opening f).seen)
    (x : SpotCoins Ds) (point : Fin ℓz → E) (c₁ : Com₁) :
    ∀ (x₂ : Option {x : Shown // sized x}) (second : Option S.Main) (c₂ : Com₂)
      (p : Pos ((S.fineBranch sized argue x₁ x point x₂).real key (((), c₁), c₂))),
      (S.mainEmb sized argue key x₁ f h₁ x point c₁ x₂ second c₂).Live p →
      ∃ x₂' m, x₂ = some x₂' ∧ second = some m ∧ x₂'.1 = S.shown f m := by
  classical
  rintro (_ | x₂) (_ | m) c₂ p live
  · exact False.elim live
  · exact False.elim live
  · exact False.elim live
  · by_cases h₂ : x₂.1 = S.shown f m
    · exact ⟨x₂, m, rfl, rfl, h₂⟩
    · have unfolded : S.mainEmb sized argue key x₁ f h₁ x point c₁ (some x₂) (some m) c₂ =
          .cut _ _ := dite_eq_right h₂
      rw [unfolded] at live
      exact False.elim live

omit [DecidableEq K] [Nonempty Com₁] [Nonempty Com₂] in
theorem mainEmb_apart (plain : ∀ c₁ c₂ v, ∃ ok, argue key c₁ c₂ v = Game.pure ok) (x₁ : R.Seen)
    (f : S.First) (h₁ : x₁ = (S.opening f).seen) (x : SpotCoins Ds) (point : Fin ℓz → E)
    (c₁ : Com₁) :
    ∀ (x₂ : Option {x : Shown // sized x}) (second : Option S.Main) (c₂ : Com₂),
      (S.mainEmb sized argue key x₁ f h₁ x point c₁ x₂ second c₂).Apart := by
  classical
  rintro (_ | x₂) (_ | m) c₂
  · exact trivial
  · exact trivial
  · exact trivial
  · by_cases h₂ : x₂.1 = S.shown f m
    · have unfolded : S.mainEmb sized argue key x₁ f h₁ x point c₁ (some x₂) (some m) c₂ =
          .draw fun batch => Emb.cast (S.argument_bind_eq x₁ x₂.1 x point batch f m h₁ h₂)
            (S.tailEmb argue key x₁ x point x₂.1 batch f m (((), c₁), c₂)) :=
        dite_eq_left h₂
      rw [unfolded]
      exact fun batch => (Emb.cast_apart _ _).mpr
        (S.tailEmb_apart argue key plain x₁ x point x₂.1 batch f m (((), c₁), c₂))
    · have unfolded : S.mainEmb sized argue key x₁ f h₁ x point c₁ (some x₂) (some m) c₂ =
          .cut _ _ := dite_eq_right h₂
      rw [unfolded]
      exact trivial

omit [Nonempty Com₁] in
/-- A position that the map after the first message keeps has a first table with the clear
part of the message. -/
theorem restEmb_live :
    ∀ (x₁ : Option {x : R.Seen // x.Sized}) (first : Option S.First) (c₁ : Com₁)
      (w : (S.fineRest sized commit₂ argue x₁).Tables)
      (p : Pos ((S.fineRest sized commit₂ argue x₁).real key ((), c₁))),
      (S.restEmb sized commit₂ argue key x₁ first c₁ w).Live p →
      ∃ x₁' f, x₁ = some x₁' ∧ first = some f ∧ x₁'.1 = (S.opening f).seen := by
  classical
  rintro (_ | x₁) (_ | f) c₁ w p live
  · exact False.elim live
  · exact False.elim live
  · exact False.elim live
  · by_cases h₁ : x₁.1 = (S.opening f).seen
    · exact ⟨x₁, f, rfl, rfl, h₁⟩
    · have unfolded : S.restEmb sized commit₂ argue key (some x₁) (some f) c₁ w = .cut _ _ :=
        dite_eq_right h₁
      rw [unfolded] at live
      exact False.elim live

/-- **The committed game can be won where the table game can**, with a view that holds the
statement of an accepted transcript in `Good`: every transcript in `Good` has its two clear
parts within the bounds, and the opening argument is complete. -/
theorem fine_real_canEnsure (Good : R.CoinTranscript Ds E → Prop)
    (within : ∀ f x point m batch, Good ⟨S.transcript f point m batch, x, S.word f⟩ →
      (S.opening f).seen.Sized ∧ sized (S.shown f m))
    (ensure : CanEnsure S.game fun res => ∃ T, res = some T ∧ Good T)
    (complete : (S.fine sized commit₁ commit₂ argue).protocol.ArgueComplete key () ()) :
    ((S.fine sized commit₁ commit₂ argue).real key).CanEnsure fun y =>
      y.2 = true ∧ ∃ T, FineView.statement S y.1 = some T.close.claim.statement ∧ Good T := by
  have ideal := CanEnsure.and_ends
    (S.fine_ideal_canEnsure sized commit₁ commit₂ argue
      (fun res => ∃ T, res = some T ∧ Good T) (by rintro ⟨T, absent, -⟩; cases absent)
      (fun f x point m batch ⟨T, same, good⟩ =>
        within f x point m batch (Option.some.inj same ▸ good)) ensure)
    (S.fine_ideal_ends sized commit₁ commit₂ argue)
  exact (S.fine sized commit₁ commit₂ argue).protocol.real_canEnsure key
    (fun v => ∃ T, FineView.statement S v = some T.close.claim.statement ∧ Good T) () ()
    complete (ideal.mono fun y ⟨⟨T, accepted, good⟩, statement⟩ =>
      ⟨by rw [CommitProtocol.IdealAccepts, accepted]; rfl, T, statement T accepted, good⟩)

end Map

namespace Truncation

variable {S sized} {T₁ T₂ : Type} (U : S.Truncation sized T₁ T₂) {Key : Type}

omit [DecidableEq K] in
theorem lift₁_injective : Function.Injective U.lift₁ := fun a b same =>
  Option.some.inj ((U.cut_lift₁ a).symm.trans ((congrArg U.cut₁ same).trans (U.cut_lift₁ b)))

omit [DecidableEq K] in
theorem lift₂_injective : Function.Injective U.lift₂ := fun a b same =>
  Option.some.inj ((U.cut_lift₂ a).symm.trans ((congrArg U.cut₂ same).trans (U.cut_lift₂ b)))

theorem rest_apart (key : Key) (c₁ : Option T₁) :
    ∀ (x₁ : Option {x : R.Seen // x.Sized}) (first : Option S.First),
      (S.restEmb sized U.commit₂ U.argue key x₁ first c₁ (U.restTables Key x₁)).Apart := by
  classical
  rintro (_ | x₁) (_ | f)
  · exact trivial
  · exact trivial
  · exact trivial
  · by_cases h₁ : x₁.1 = (S.opening f).seen
    · have unfolded : S.restEmb sized U.commit₂ U.argue key (some x₁) (some f) c₁
            (U.restTables Key (some x₁)) =
          .draw fun x => .draw fun point =>
            .recv (fun m₂ => (U.restTables Key (some x₁) x point).1 m₂) fun m₂ =>
              S.mainEmb sized U.argue key x₁.1 f h₁ x point c₁ m₂.1
                ((U.restTables Key (some x₁) x point).1 m₂) m₂.2 :=
        dite_eq_left h₁
      rw [unfolded]
      refine fun x point => ⟨fun m₂ m₂' p p' live live' same => ?_, fun m₂ =>
        S.mainEmb_apart sized U.argue key (fun _ _ _ => ⟨_, rfl⟩) x₁.1 f h₁ x point c₁ _ _ _⟩
      obtain ⟨x₂, m, clear, second, shown⟩ :=
        S.mainEmb_live sized U.argue key x₁.1 f h₁ x point c₁ _ _ _ p live
      obtain ⟨x₂', m', clear', second', shown'⟩ :=
        S.mainEmb_live sized U.argue key x₁.1 f h₁ x point c₁ _ _ _ p' live'
      have tables : m₂.2 = m₂'.2 := Option.map_injective U.lift₂_injective same
      have main : m = m' := Option.some.inj (second.symm.trans (same.trans second'))
      exact Prod.ext (clear.trans ((congrArg some (Subtype.ext
        (shown.trans ((congrArg (S.shown f) main).trans shown'.symm)))).trans clear'.symm))
        tables
    · have unfolded : S.restEmb sized U.commit₂ U.argue key (some x₁) (some f) c₁
          (U.restTables Key (some x₁)) = .cut _ _ := dite_eq_right h₁
      rw [unfolded]
      exact trivial

/-- **The map of the trees along the tables of the commitments sends two kept positions to
two positions.** Two messages with one table are one message where the map keeps a position
below each: the truncated table is the cut of its table, and the clear part is that of the
table. So a move at a kept position is read back from its image
(`Restorer.Codes.pull_move_of_apart`). -/
theorem fine_apart (key : Key) :
    (S.fineEmb sized U.commit₂ U.argue key U.commit₁ (U.tables Key)).Apart := by
  refine (Emb.cast_apart S.game_eq.symm _).mpr
    ⟨fun m m' p p' live live' same => ?_, fun m => U.rest_apart key m.2 m.1 _⟩
  obtain ⟨x₁, f, clear, first, seen⟩ := S.restEmb_live sized U.commit₂ U.argue key _ _ _ _ p live
  obtain ⟨x₁', f', clear', first', seen'⟩ :=
    S.restEmb_live sized U.commit₂ U.argue key _ _ _ _ p' live'
  have tables : m.2 = m'.2 := Option.map_injective U.lift₁_injective same
  have firsts : f = f' := Option.some.inj (first.symm.trans (same.trans first'))
  exact Prod.ext (clear.trans ((congrArg some (Subtype.ext
    (seen.trans ((congrArg (fun f => (S.opening f).seen) firsts).trans seen'.symm)))).trans
      clear'.symm)) tables

omit [DecidableEq K] in
theorem branch_accepted (key : Key) (x₁ : R.Seen) (f : S.First) (h₁ : x₁ = (S.opening f).seen)
    (x : SpotCoins Ds) (point : Fin ℓz → E) (c₁ : Option T₁)
    (first : c₁.map U.lift₁ = some f) :
    ∀ (x₂ : Option {x : Shown // sized x}) (c₂ : Option T₂)
      (steps : List (Step ((S.fineBranch sized U.argue x₁ x point x₂).real key (((), c₁), c₂))))
      (p : Pos ((S.fineBranch sized U.argue x₁ x point x₂).real key (((), c₁), c₂)))
      (v : S.FineView), follow _ steps p = some (v, true) →
      ∃ T : R.CoinTranscript Ds E,
        (S.mainEmb sized U.argue key x₁ f h₁ x point c₁ x₂ (c₂.map U.lift₂) c₂).result p =
          some (some T) ∧
        FineView.statement S v = some T.close.claim.statement := by
  classical
  rintro (_ | x₂) c₂ steps p v followed
  · have ends := U.branch_ends key x₁ x point c₁ c₂ none fun _ _ _ same => by cases same
    exact absurd (Game.follow_ends _ ends steps p _ followed) (by simp)
  by_cases opens : ∃ o batch, S.ClearOpens (c₁.map U.lift₁) (c₂.map U.lift₂)
      (some (x₁, x, point, some ((x₂.1, o), batch)))
  · obtain ⟨o, batch₀, accepted⟩ := opens
    obtain ⟨f', m, first', second, -, shown, -⟩ := U.argue_accepts accepted
    obtain rfl : f = f' := Option.some.inj (first.symm.trans first')
    have unfolded : S.mainEmb sized U.argue key x₁ f h₁ x point c₁ (some x₂) (some m) c₂ =
        .draw fun batch => Emb.cast (S.argument_bind_eq x₁ x₂.1 x point batch f m h₁ shown)
          (S.tailEmb U.argue key x₁ x point x₂.1 batch f m (((), c₁), c₂)) :=
      dite_eq_left shown
    rw [second, unfolded]
    match p with
    | none => exact absurd followed (by simp [fineBranch, CommitProtocol.real, follow])
    | some ⟨batch, p'⟩ =>
      have followed' : follow ((S.fineTail U.argue x₁ x point x₂.1 batch).real key
          (((), c₁), c₂)) (steps.filterMap (Step.belowDraw batch)) p' = some (v, true) := by
        have h := followed
        simp only [fineBranch, CommitProtocol.real, follow] at h
        split_ifs at h
        exact h
      obtain ⟨p₀, result, view, argued⟩ := S.tailEmb_accepted U.argue key
        (fun _ _ _ => ⟨_, rfl⟩) x₁ x point x₂.1 batch f m (((), c₁), c₂) _ p' _ followed'
      obtain ⟨f'', m'', first'', second'', -, -, passed⟩ :=
        U.argue_accepts (of_decide_eq_true (Game.pure.inj argued))
      obtain rfl : f = f'' := Option.some.inj (first.symm.trans first'')
      obtain rfl : m = m'' := Option.some.inj (second.symm.trans second'')
      obtain rfl : v = some (x₁, x, point, some ((x₂.1, p₀), batch)) := view
      exact ⟨⟨S.transcript f point m batch, x, S.word f⟩,
        ((Emb.cast_result (S.argument_bind_eq x₁ x₂.1 x point batch f m h₁ shown) _ p').trans
          result).trans (congrArg some (ite_eq_left passed)),
        congrArg (fun x : R.Seen => some x.statement) h₁⟩
  · have ends := U.branch_ends key x₁ x point c₁ c₂ (some x₂) fun x₂' o batch same accepted =>
      opens ⟨o, batch, by cases same; exact accepted⟩
    exact absurd (Game.follow_ends _ ends steps p _ followed) (by simp)

theorem rest_accepted (key : Key) (c₁ : Option T₁) :
    ∀ (x₁ : Option {x : R.Seen // x.Sized})
      (steps : List (Step ((S.fineRest sized U.commit₂ U.argue x₁).real key ((), c₁))))
      (p : Pos ((S.fineRest sized U.commit₂ U.argue x₁).real key ((), c₁))) (v : S.FineView),
      follow _ steps p = some (v, true) →
      ∃ T : R.CoinTranscript Ds E,
        (S.restEmb sized U.commit₂ U.argue key x₁ (c₁.map U.lift₁) c₁
          (U.restTables Key x₁)).result p = some (some T) ∧
        FineView.statement S v = some T.close.claim.statement := by
  classical
  rintro (_ | x₁) steps p v followed
  · have ends := U.rest_ends key c₁ none fun _ _ _ _ _ _ _ same => by cases same
    exact absurd (Game.follow_ends _ ends steps p _ followed) (by simp)
  by_cases opens : ∃ x point c₂ x₂ o batch, S.ClearOpens (c₁.map U.lift₁)
      ((c₂ : Option T₂).map U.lift₂) (some (x₁.1, x, point, some ((x₂, o), batch)))
  · obtain ⟨x₀, point₀, c₂, x₂, o, batch, accepted⟩ := opens
    obtain ⟨f, m, first, -, seen, -, -⟩ := U.argue_accepts accepted
    rw [first]
    have unfolded : S.restEmb sized U.commit₂ U.argue key (some x₁) (some f) c₁
          (U.restTables Key (some x₁)) =
        .draw fun x => .draw fun point =>
          .recv (fun m₂ => (U.restTables Key (some x₁) x point).1 m₂) fun m₂ =>
            S.mainEmb sized U.argue key x₁.1 f seen x point c₁ m₂.1
              ((U.restTables Key (some x₁) x point).1 m₂) m₂.2 :=
      dite_eq_left seen
    rw [unfolded]
    match p with
    | none => exact absurd followed (by simp [fineRest, CommitProtocol.real, follow])
    | some ⟨x, none⟩ =>
      exact absurd followed (by simp [fineRest, CommitProtocol.real, follow])
    | some ⟨x, some ⟨point, none⟩⟩ =>
      exact absurd followed (by simp [fineRest, CommitProtocol.real, follow])
    | some ⟨x, some ⟨point, some ⟨m₂, p'⟩⟩⟩ =>
      have followed' : follow ((S.fineBranch sized U.argue x₁.1 x point m₂.1).real key
          (((), c₁), m₂.2)) (((steps.filterMap (Step.belowDraw x)).filterMap
            (Step.belowDraw point)).filterMap (Step.belowRecv m₂)) p' = some (v, true) := by
        have h := followed
        simp only [fineRest, CommitProtocol.real, follow] at h
        split_ifs at h
        exact h
      exact U.branch_accepted key x₁.1 f seen x point c₁ first m₂.1 m₂.2 _ p' v followed'
  · have ends := U.rest_ends key c₁ (some x₁) fun x₁' x point c₂ x₂ o batch same accepted =>
      opens ⟨x, point, c₂, x₂, o, batch, by cases same; exact accepted⟩
    exact absurd (Game.follow_ends _ ends steps p _ followed) (by simp)

/-- **At the image of a path that the committed verifier of the truncated tables accepts,
the table game ends in an accepted transcript whose statement is the statement of the
view.** The tables are those of the commitments on the path. -/
theorem fine_accepted (key : Key)
    (steps : List (Step ((S.fine sized (U.commit₁ (Key := Key)) U.commit₂ U.argue).real key)))
    (p : Pos ((S.fine sized (U.commit₁ (Key := Key)) U.commit₂ U.argue).real key))
    (v : S.FineView) (followed : follow _ steps p = some (v, true)) :
    ∃ T : R.CoinTranscript Ds E,
      (S.fineEmb sized U.commit₂ U.argue key U.commit₁ (U.tables Key)).result p =
        some (some T) ∧
      FineView.statement S v = some T.close.claim.statement := by
  match p with
  | none => exact absurd followed (by simp [Committed.real, follow])
  | some ⟨m, p'⟩ =>
    have followed' : follow ((S.fineRest sized U.commit₂ U.argue m.1).real key ((), m.2))
        (steps.filterMap (Step.belowRecv m)) p' = some (v, true) := by
      have h := followed
      simp only [Committed.real, follow] at h
      exact h
    obtain ⟨T, result, statement⟩ := U.rest_accepted key m.2 m.1 _ p' v followed'
    exact ⟨T, (Emb.cast_result S.game_eq.symm _ _).trans result, statement⟩

end Truncation

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  [NeZero N] {K : Type} [Field K] [DecidableEq K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {E Shown : Type} [Field E] [Fintype E] [DecidableEq E]
  [Algebra E K]
  {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
  {σ : Perm (Block (ZMod q) rt cp)}
  {S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E} {sized : Shown → Prop}
  {T₁ T₂ : Type} (U : ∀ seed, (S seed).Truncation sized T₁ T₂) {Key : Type}
  (key : List UInt8 → Key) {α : Type}

/-- **The honest family of the committed games of the truncated tables.** Let the table
game of every seed be won with an accepted transcript in `Good`, whose statement has a valid
run and whose clear parts are within the bounds, and let every path of the table game have
at most `n` draws. Then some family of provers of the committed games, on no tape, at every
seed asks no query, restores at most `n` times and no position twice, restores and names
positions that the map of the trees keeps, and on every oracle names with probability 1 an
answered path that the committed verifier accepts with a view whose statement has a valid
run. The family comes from an existence statement and no machine is shown to print it. -/
theorem truncated_honest_family {n : ℕ} (a : α)
    (Good : ∀ seed, (R seed).CoinTranscript (Ds seed) E → Prop)
    (valid : ∀ seed T, Good seed T → ¬ (R seed).NoValidRun T.close.claim.statement)
    (within : ∀ seed f x point m batch,
      Good seed ⟨(S seed).transcript f point m batch, x, (S seed).word f⟩ →
        ((S seed).opening f).seen.Sized ∧ sized ((S seed).shown f m))
    (ensure : ∀ seed, CanEnsure (S seed).game fun res => ∃ T, res = some T ∧ Good seed T)
    (draws : ∀ seed, (S seed).game.DrawsLe n) :
    ∃ prover : CommittedProvers (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (truncatedProtocol U) key α 0,
      (∀ seed b, (prover seed b).AtMost n ∧ (prover seed b).Asks 0 ∧ (prover seed b).Fresh [] ∧
        (prover seed b).Names (TruncatedKept U key seed)) ∧
      ∀ seed b (O : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp),
        Interaction.prob O ((prover seed b).replay [] []) (fun _ y =>
          ∃ v, follow ((truncatedProtocol U seed).real (key seed)) y.1 y.2.1 = some (v, true) ∧
            FinalGood S seed v) = 1 := by
  have each := fun seed : List UInt8 =>
    Emb.exists_honest (T := PermQuery (Block (ZMod q) rt cp)) (F := Block (ZMod q) rt cp)
      ((S seed).fineEmb sized (U seed).commit₂ (U seed).argue (key seed) (U seed).commit₁
        (truncatedTables U Key seed)) a (draws seed)
      ((S seed).fine_real_canEnsure sized (U seed).commit₁ (U seed).commit₂ (U seed).argue
        (key seed) (Good seed) (within seed) (ensure seed)
        ((U seed).fine_argueComplete (key seed)))
      fun steps p y followed holds => (U seed).fine_accepted_kept (key seed) steps p y.1
        (by rw [followed]; exact congrArg some (Prod.ext rfl holds.1))
  choose prover atMost asks unseen names accepted using each
  refine ⟨fun seed _ => prover seed,
    fun seed _ => ⟨atMost seed, asks seed, unseen seed, names seed⟩,
    fun seed _ O => le_antisymm (Interaction.prob_le_one _ _ _) ?_⟩
  refine (accepted seed O).ge.trans (Interaction.prob_mono _ _ ?_)
  rintro _ y ⟨⟨v, ok⟩, followed, passed, T, statement, good⟩
  obtain rfl : ok = true := passed
  exact ⟨v, followed, T.close.claim.statement, statement, valid seed T good⟩

/-- **The table game accepts the image of a family that the committed verifier accepts.**
For a prover of the committed game of the truncated tables that names kept positions and
that the committed verifier accepts with probability 1 with a view whose statement has a
valid run, the table game accepts its image under the map of the trees with probability 1
on a transcript whose claim has a valid run, at the fixed permutation. -/
theorem truncated_image_accepted (seed : List UInt8)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      ((truncatedProtocol U seed).real (key seed)) α}
    (names : prover.Names (TruncatedKept U key seed))
    (accepted : Interaction.prob (answer σ) (prover.replay [] []) (fun _ y =>
      ∃ v, follow ((truncatedProtocol U seed).real (key seed)) y.1 y.2.1 = some (v, true) ∧
        FinalGood S seed v) = 1) :
    Interaction.prob (answer σ)
      (((prover.memo []).along ((S seed).fineEmb sized (U seed).commit₂ (U seed).argue
        (key seed) (U seed).commit₁ (truncatedTables U Key seed))).erase [])
      (fun _ y => ∃ T, y.2 = some (some T) ∧
        ¬ (R seed).NoValidRun T.close.claim.statement) = 1 := by
  refine le_antisymm (Interaction.prob_le_one _ _ _) (accepted.ge.trans ?_)
  refine Emb.prob_replay_le _ (answer σ) prover names
    (fun y => ∃ v, follow ((truncatedProtocol U seed).real (key seed)) y.1 y.2.1 =
      some (v, true) ∧ FinalGood S seed v)
    (fun y => ∃ T, y.2 = some (some T) ∧ ¬ (R seed).NoValidRun T.close.claim.statement)
    fun acc p _ held _ => ?_
  obtain ⟨v, followed, c, statement, valid⟩ := held
  obtain ⟨T, result, statement'⟩ := (U seed).fine_accepted (key seed) acc p v followed
  obtain rfl : c = T.close.claim.statement := Option.some.inj (statement.symm.trans statement')
  exact ⟨⟨_, followed⟩, T, result, valid⟩

variable (codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp))
  (Block (ZMod q) rt cp) (S seed).game α)

/-- **The committed class holds an honest family where one machine prints its image.** Take
a family of provers of the committed games of the truncated tables that restores at most
`n` times and no position twice, names kept positions, and that the committed verifier
accepts with probability 1 with a view whose statement has a valid run. If one machine
within `profile` prints the image of the family under the map of the trees at the codes
`codesT` of the table game, the same machine prints the family at the codes read through the
map, so the committed class of `profile` holds an honest family. -/
theorem truncated_committed_of_prints {n tape : ℕ} {profile : MachineProfile}
    (prover : CommittedProvers (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (truncatedProtocol U) key α tape)
    (atMost : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool), (prover (List.ofFn z) b).AtMost n)
    (unseen : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool), (prover (List.ofFn z) b).Fresh [])
    (names : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool),
      (prover (List.ofFn z) b).Names (TruncatedKept U key (List.ofFn z)))
    (accepted : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool),
      Interaction.prob (answer σ) ((prover (List.ofFn z) b).replay [] []) (fun _ y =>
        ∃ v, follow ((truncatedProtocol U (List.ofFn z)).real (key (List.ofFn z))) y.1 y.2.1 =
          some (v, true) ∧ FinalGood S (List.ofFn z) v) = 1)
    (prints : Restorer.Prints profile tape codesT fun seed b =>
      (prover seed b).along ((S seed).fineEmb sized (U seed).commit₂ (U seed).argue (key seed)
        (U seed).commit₁ (truncatedTables U Key seed))) :
    DirectCloseCommittedHonest S sized (fun seed => (U seed).commit₁)
      (fun seed => (U seed).commit₂) (fun seed => (U seed).argue) key
      (truncatedCodes U key codesT) profile n := by
  refine ⟨tape, prover, Restorer.Prints.pull
    (fun seed => (S seed).fineEmb sized (U seed).commit₂ (U seed).argue (key seed)
      (U seed).commit₁ (truncatedTables U Key seed)) codesT
    (fun z => (U (List.ofFn z)).fine_apart (key (List.ofFn z))) unseen names prints, atMost, ?_⟩
  exact (congrArg (seedMean tape) (funext fun z => funext fun b =>
    share_const _ _ fun _ => accepted z b)).trans (seedMean_const tape 1)

/-- **The table class holds an honest family where one machine prints the image**, under
the conditions of `truncated_committed_of_prints`: the family is the image. -/
theorem truncated_compressed_of_prints {n tape : ℕ} {profile : MachineProfile}
    (prover : CommittedProvers (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (truncatedProtocol U) key α tape)
    (atMost : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool), (prover (List.ofFn z) b).AtMost n)
    (unseen : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool), (prover (List.ofFn z) b).Fresh [])
    (names : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool),
      (prover (List.ofFn z) b).Names (TruncatedKept U key (List.ofFn z)))
    (accepted : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool),
      Interaction.prob (answer σ) ((prover (List.ofFn z) b).replay [] []) (fun _ y =>
        ∃ v, follow ((truncatedProtocol U (List.ofFn z)).real (key (List.ofFn z))) y.1 y.2.1 =
          some (v, true) ∧ FinalGood S (List.ofFn z) v) = 1)
    (prints : Restorer.Prints profile tape codesT fun seed b =>
      (prover seed b).along ((S seed).fineEmb sized (U seed).commit₂ (U seed).argue (key seed)
        (U seed).commit₁ (truncatedTables U Key seed))) :
    DirectCloseCompressedHonest S codesT profile := by
  refine ⟨tape, _, n, prints, fun z b => (atMost z b).along _, fun z b => ?_⟩
  have image := truncated_image_accepted U key (List.ofFn z) (names z b) (accepted z b)
  rw [Restorer.memo_of_fresh _ [] [] (unseen z b) fun _ mem => absurd mem (by simp)] at image
  exact image

/-- **Both classes hold an honest family where one machine prints the image of the honest
family.** Under the conditions of `truncated_honest_family`, some family of provers of the
committed games on no tape asks no query, restores at most `n` times and names kept
positions, and for every codes of the table game and every profile: if one machine within
the profile prints the image of the family under the map of the trees at those codes, then
the committed class at the codes read through the map and the table class at the codes both
hold an honest family, at that profile and with `n` restorations. -/
theorem truncated_honest_of_prints {n : ℕ} (a : α)
    (Good : ∀ seed, (R seed).CoinTranscript (Ds seed) E → Prop)
    (valid : ∀ seed T, Good seed T → ¬ (R seed).NoValidRun T.close.claim.statement)
    (within : ∀ seed f x point m batch,
      Good seed ⟨(S seed).transcript f point m batch, x, (S seed).word f⟩ →
        ((S seed).opening f).seen.Sized ∧ sized ((S seed).shown f m))
    (ensure : ∀ seed, CanEnsure (S seed).game fun res => ∃ T, res = some T ∧ Good seed T)
    (draws : ∀ seed, (S seed).game.DrawsLe n) :
    ∃ prover : CommittedProvers (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (truncatedProtocol U) key α 0,
      (∀ seed b, (prover seed b).AtMost n ∧ (prover seed b).Asks 0 ∧ (prover seed b).Fresh [] ∧
        (prover seed b).Names (TruncatedKept U key seed)) ∧
      ∀ (codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp))
          (Block (ZMod q) rt cp) (S seed).game α) (profile : MachineProfile),
        Restorer.Prints profile 0 codesT (fun seed b =>
          (prover seed b).along ((S seed).fineEmb sized (U seed).commit₂ (U seed).argue
            (key seed) (U seed).commit₁ (truncatedTables U Key seed))) →
        DirectCloseCommittedHonest S sized (fun seed => (U seed).commit₁)
            (fun seed => (U seed).commit₂) (fun seed => (U seed).argue) key
            (truncatedCodes U key codesT) profile n ∧
          DirectCloseCompressedHonest S codesT profile := by
  obtain ⟨prover, each, accepted⟩ :=
    truncated_honest_family U key a Good valid within ensure draws
  refine ⟨prover, each, fun codesT profile prints => ?_⟩
  exact ⟨truncated_committed_of_prints U key codesT prover (fun z b => (each _ b).1)
      (fun z b => (each _ b).2.2.1) (fun z b => (each _ b).2.2.2)
      (fun z b => accepted _ b (answer σ)) prints,
    truncated_compressed_of_prints U key codesT prover (fun z b => (each _ b).1)
      (fun z b => (each _ b).2.2.1) (fun z b => (each _ b).2.2.2)
      (fun z b => accepted _ b (answer σ)) prints⟩

theorem share_unit {T F γ : Type} (O : T → F) (I : Interaction T F γ)
    (Ev : Unit → List (T × F) → γ → Prop) :
    share (fun _ : Unit => O) I Ev = Interaction.prob O I (Ev ()) :=
  share_const _ _ fun _ => rfl

/-- **The table class holds an honest family at every profile at which the committed class
at the codes read through the map does.** The family is the image, under the map of the
trees, of the committed family with its repeated restorations skipped, printed by the same
machine (`Restorer.Prints.along`). -/
theorem truncated_compressed_of_committed {n : ℕ} {profile : MachineProfile}
    (committed : DirectCloseCommittedHonest S sized (fun seed => (U seed).commit₁)
      (fun seed => (U seed).commit₂) (fun seed => (U seed).argue) key
      (truncatedCodes U key codesT) profile n) :
    DirectCloseCompressedHonest S codesT profile := by
  obtain ⟨tape, prover, prints, atMost, mean⟩ := committed
  obtain ⟨names, printed⟩ := Restorer.Prints.along
    (fun seed => (S seed).fineEmb sized (U seed).commit₂ (U seed).argue (key seed)
      (U seed).commit₁ (truncatedTables U Key seed)) codesT prints
  refine ⟨tape, _, n, printed, fun z b => (Restorer.atMost_memo (atMost z b) []).along _,
    fun z b => truncated_image_accepted U key (List.ofFn z) (names z b) ?_⟩
  have one := seedMean_eq_one (fun z b => by rw [share_unit]; exact Interaction.prob_le_one _ _ _)
    mean z b
  rw [share_unit] at one
  exact one

variable (tag : List UInt8 → Fin cp → ZMod q)
  (cod : ∀ seed, Codec (ZMod q) ((truncatedProtocol U seed).real (key seed)))

/-- **The milestone for the truncated tables with one honesty fact of the classes.** It is
`truncated_milestone` without the hypothesis that the table class holds an honest family,
which follows from the committed class holding one
(`truncated_compressed_of_committed`). -/
theorem truncated_milestone_of_committed {n stages : ℕ} {slack fserr ε₀ target : ℝ}
    {ε : ℕ → ℝ}
    {attack attackC : MachineProfile}
    (accepted : ∀ seed, ∃ (proof : List (ZMod q)) (stmt : Claim (R seed).types Unit),
      directCloseFinalVerify S sized (fun seed => (U seed).commit₁)
        (fun seed => (U seed).commit₂) (fun seed => (U seed).argue) key tag cod seed stmt
        proof = true ∧ ¬ (R seed).NoValidRun stmt)
    (printer : ∃ (bits : ℕ → ℕ) (Adv : Run bits), attack.Admits bits Adv ∧
      evidenceChance 32 Adv (FinalHonest S sized (fun seed => (U seed).commit₁)
        (fun seed => (U seed).commit₂) (fun seed => (U seed).argue) key tag cod) = 1)
    (faithful : ∀ seed, (codesT seed).Faithful (FinalWithin S sized seed))
    (committed : DirectCloseCommittedHonest S sized (fun seed => (U seed).commit₁)
      (fun seed => (U seed).commit₂) (fun seed => (U seed).argue) key
      (truncatedCodes U key codesT) attackC n)
    (table : DirectCloseCompressedSound S codesT attackC ε)
    (fs : fiat_shamir_fixed (truncatedProtocol U) key tag cod (answer σ) (FinalBad S)
      (truncatedCodes U key codesT) attack attackC n slack fserr)
    (nontrivial : ∀ seed, ∃ c : Claim (R seed).types Unit, (R seed).NoValidRun c)
    (below : finalBound slack fserr 0 0 0 (ε n) 0 (List.replicate stages ε₀) n ≤ target)
    (small : target < 1) :
    DirectCloseFinalMilestone S sized (fun seed => (U seed).commit₁)
      (fun seed => (U seed).commit₂) (fun seed => (U seed).argue) key tag cod
      (truncatedCodes U key codesT) codesT (fun _ => CommitProtocol.Relaxation.exact _)
      (fun (_ : Key) (_ : Empty) => False)
      (PathExtractor.reader (truncatedProtocol U) key α Empty (truncatedTables U Key))
      (fun _ _ => 0) attack attackC attackC n n 0 stages slack fserr 0 0 0 ε₀ ε target :=
  truncated_milestone U key tag codesT cod accepted printer faithful
    (truncated_compressed_of_committed U key codesT committed) committed table fs nontrivial
    below small

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
