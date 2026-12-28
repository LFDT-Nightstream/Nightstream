import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalHonest
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinPlan

/-!
# Variant R: the honest prover of the committed game of the truncated tables, as a definition

Decision record: `paper/decisions/DR-050-final-composition.md`, section 9.

`truncated_honest_family` gives a family of honest provers from an existence statement:
`Emb.exists_honest` takes each message by `Classical.choice`. Here the family is a
definition. `truncatedHonest` plays a plan of the table game (`Game.Plan`, for example
`DirectCloseCoin.gamePlan`) in the committed game: where the plan sends a table, it sends
the table's clear part and its commitment, which is the truncated table; where the plan
sends a round message or the named values, it sends the same message with the empty
commitment. The opening argument of the truncated tables has no move.

* `CommitProtocol.ArgueQuiet`, `TGame.protocol_argueQuiet`: the opening argument has no
  move of the prover.
* `CommitProtocol.realPlan`: **a plan of the ideal game gives the plan of the committed
  game** that sends each table's clear part and commitment.
* `DirectCloseCoin.fineIdealPlan`, `fineRealPlan`: the plan of the table game as a plan of
  the protocol's ideal game and of its committed game.
* `DirectCloseCoin.Truncation.fine_argueQuiet`: the argument of the truncated tables has no
  move.
* `truncatedHonest`: **the honest family of the committed games of the truncated tables.**
* `truncatedHonest_honest`: **it asks no query, restores at most `n` times and no position
  twice, names kept positions, and the committed verifier accepts it with probability 1 on
  every oracle.**
* `truncatedHonest_of_prints`: **both classes hold an honest family where one machine
  prints its image.**
-/

namespace ProtogaLattice.Compression

open Game

namespace CommitProtocol

variable {Key V A : Type}

/-- **The opening argument has no move of the prover**, at every end of the protocol. -/
def ArgueQuiet : {Ts Cs : Type} → CommitProtocol Key V A Ts Cs → Prop
  | _, _, close _ _ argue => ∀ key cs, (argue key cs).Quiet
  | _, _, draw _ _ next => ∀ c, ArgueQuiet (next c)
  | _, _, send _ _ _ _ _ next => ∀ x, ArgueQuiet (next x)

/-- **A plan of the ideal game gives the plan of the committed game**, with a view in `Q`,
when the opening argument is complete and has no move: where the plan of the ideal game
sends a table, the plan of the committed game sends the table's clear part and its
commitment. -/
noncomputable def realPlan (key : Key) (Q : V → Prop) {Ts Cs : Type}
    (P : CommitProtocol Key V A Ts Cs) :
    ∀ (ts : Ts) (cs : Cs), P.ArgueComplete key ts cs → P.ArgueQuiet →
      Plan (P.ideal ts) (fun y => IdealAccepts y ∧ Q y.1) →
      Plan (P.real key cs) fun y => RealAccepts y ∧ Q y.1 := by
  induction P with
  | close view check argue =>
      intro ts cs complete quiet plan
      have checked : (check ts).CanEnsure fun a => a.isSome = true ∧ Q view :=
        Game.CanEnsure.of_bind_pure _ _ plan.canEnsure
      have holds : Q view := by
        obtain ⟨-, -, -, -, -, holds⟩ := checked.exists_follow
        exact holds
      exact (Plan.ofQuiet (quiet key cs) (complete (checked.mono fun _ h => h.1))).bind _
        fun ok accepted => Plan.done ⟨accepted, holds⟩
  | draw C bad next ih =>
      intro ts cs complete quiet plan c
      exact ih c ts cs (complete c) (quiet c) (plan c)
  | send M X Com clear commit next ih =>
      intro ts cs complete quiet plan
      obtain ⟨m, won⟩ := plan
      exact Plan.send (clear ts m, commit key m)
        (ih _ (ts, m) (cs, commit key m) (complete m) (quiet _) won)

end CommitProtocol

namespace TGame

variable {Key V A Ts₀ Cs₀ P : Type} (view : P → V) (check : Ts₀ → P → Option A)
  (argue : Key → Cs₀ → P → Game Bool)

/-- **The opening argument has no move along the protocol of a game with public messages**
if it has none at every result. -/
theorem protocol_argueQuiet (quiet : ∀ key c p, (argue key c p).Quiet) (g : TGame Ts₀ P) :
    ∀ {Ts Cs : Type} (pt : Ts → Option Ts₀) (pc : Cs → Cs₀),
      (g.protocol view check argue pt pc).ArgueQuiet := by
  induction g with
  | pure p => exact fun pt pc key cs => quiet key (pc cs) p
  | draw C bad next ih => exact fun pt pc c => ih c pt pc
  | recv M next ih => exact fun pt pc m => ih m _ _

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


/-- **The opening argument has no move along the protocol** if it has none at every
commitments and view. -/
theorem fine_argueQuiet (quiet : ∀ key c₁ c₂ v, (argue key c₁ c₂ v).Quiet) :
    (S.fine sized commit₁ commit₂ argue).protocol.ArgueQuiet := by
  rintro (_ | x₁)
  · exact fun _ _ => trivial
  · intro x point
    rintro (_ | x₂)
    · exact fun _ _ => trivial
    · intro batch
      exact TGame.protocol_argueQuiet _ _ _ (fun key cs p => quiet _ _ _ _) _ _ _

/-- **A plan of the game with drawn positions on tables within the bounds is a plan of the
ideal game of the protocol**, with the same messages: the two tables, the round messages
and the named values. `P` is as in `fine_ideal_canEnsure`. -/
noncomputable def fineIdealPlan (P : Option (R.CoinTranscript Ds E) → Prop) (absent : ¬ P none)
    (within : ∀ f x point m batch,
      P (some ⟨S.transcript f point m batch, x, S.word f⟩) →
        (S.opening f).seen.Sized ∧ sized (S.shown f m))
    (plan : Plan S.game P) :
    Plan ((S.fine sized commit₁ commit₂ argue).protocol.ideal ()) fun y => P y.2 := by
  obtain ⟨first, ensure⟩ := plan
  rcases first with _ | f
  · exact absurd (Plan.holds ensure) absent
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
  have main : ∀ x point, Σ m, ∀ batch,
      Plan (Game.bind (S.argument (R.placesAt Ds x.lists) f point m batch) fun ok =>
        .pure (if ok then some (⟨S.transcript f point m batch, x, S.word f⟩ :
          R.CoinTranscript Ds E) else none)) P := by
    intro x point
    obtain ⟨second, won⟩ := ensure x point
    rcases second with _ | m
    · exact absurd (Plan.holds won) absent
    · exact ⟨m, won⟩
  have first : (S.opening f).seen.Sized :=
    (within _ _ _ _ _ (tail _ _ _ _ ((main (Classical.arbitrary _) (Classical.arbitrary _)).2
      (Classical.arbitrary _)).canEnsure)).1
  refine Plan.send (some f) ?_
  show Plan ((S.fineRest sized commit₂ argue (sizedPart Seen.Sized (S.opening f).seen)).ideal
    ((), some f)) _
  rw [sizedPart_pos first]
  intro x point
  obtain ⟨m, won⟩ := main x point
  have second : sized (S.shown f m) :=
    (within _ _ _ _ _ (tail _ _ _ _ (won (Classical.arbitrary _)).canEnsure)).2
  refine Plan.send (some m) ?_
  show Plan (CommitProtocol.ideal (match sizedPart sized (S.shown f m) with
    | none => _
    | some x₂ => _) (((), some f), some m)) _
  rw [sizedPart_pos second]
  intro batch
  refine cast (congrArg (fun g => Plan g _) (S.fine_ideal_argument argue (S.opening f).seen
    x point (S.shown f m) batch (some f) f m rfl)).symm ?_
  have tested := won batch
  rw [S.argument_eq_public (R.placesAt Ds x.lists) f point m batch, Game.bind_assoc] at tested
  refine Plan.bind _ (fun p holds => Plan.done ?_) (Plan.ofBindPure _ tested)
  exact holds

/-- **A plan of the table game is a plan of the committed game**, with a view that holds
the statement of an accepted transcript in `Good`, under the conditions of
`fine_real_canEnsure` and an opening argument with no move. -/
noncomputable def fineRealPlan (Good : R.CoinTranscript Ds E → Prop)
    (within : ∀ f x point m batch, Good ⟨S.transcript f point m batch, x, S.word f⟩ →
      (S.opening f).seen.Sized ∧ sized (S.shown f m))
    (plan : Plan S.game fun res => ∃ T, res = some T ∧ Good T)
    (complete : (S.fine sized commit₁ commit₂ argue).protocol.ArgueComplete key () ())
    (quiet : (S.fine sized commit₁ commit₂ argue).protocol.ArgueQuiet) :
    Plan ((S.fine sized commit₁ commit₂ argue).real key) fun y =>
      y.2 = true ∧ ∃ T, FineView.statement S y.1 = some T.close.claim.statement ∧ Good T :=
  (S.fine sized commit₁ commit₂ argue).protocol.realPlan key
    (fun v => ∃ T, FineView.statement S v = some T.close.claim.statement ∧ Good T) () ()
    complete quiet
    (((S.fineIdealPlan sized commit₁ commit₂ argue
      (fun res => ∃ T, res = some T ∧ Good T) (by rintro ⟨T, absent, -⟩; cases absent)
      (fun f x point m batch ⟨T, same, good⟩ =>
        within f x point m batch (Option.some.inj same ▸ good)) plan).andEnds
      (S.fine_ideal_ends sized commit₁ commit₂ argue)).mono
        fun y ⟨⟨T, accepted, good⟩, statement⟩ =>
          ⟨by rw [CommitProtocol.IdealAccepts, accepted]; rfl, T, statement T accepted, good⟩)

end Map

namespace Truncation

variable {S sized} {T₁ T₂ : Type} (U : S.Truncation sized T₁ T₂) {Key : Type}

/-- **The argument of the truncated tables has no move.** -/
theorem fine_argueQuiet :
    (S.fine sized (U.commit₁ (Key := Key)) U.commit₂ U.argue).protocol.ArgueQuiet :=
  S.fine_argueQuiet sized _ _ _ fun _ _ _ _ => trivial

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

/-- **The honest family of the committed games of the truncated tables**, on no tape. At
each seed it plays the plan of the table game in the committed game
(`DirectCloseCoin.fineRealPlan`): it restores once at each draw, sends the clear part and
the truncated table of each table of the plan, sends each other message of the plan with
the empty commitment, and names its path with the output `a`. -/
noncomputable def truncatedHonest (a : α)
    (Good : ∀ seed, (R seed).CoinTranscript (Ds seed) E → Prop)
    (within : ∀ seed f x point m batch,
      Good seed ⟨(S seed).transcript f point m batch, x, (S seed).word f⟩ →
        ((S seed).opening f).seen.Sized ∧ sized ((S seed).shown f m))
    (plan : ∀ seed, Plan (S seed).game fun res => ∃ T, res = some T ∧ Good seed T) :
    CommittedProvers (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (truncatedProtocol U) key α 0 :=
  fun seed _ => Restorer.ofPlan a
    ((S seed).fineRealPlan sized (U seed).commit₁ (U seed).commit₂ (U seed).argue (key seed)
      (Good seed) (within seed) (plan seed) ((U seed).fine_argueComplete (key seed))
      (U seed).fine_argueQuiet)

/-- **The honest family is honest.** Let every transcript in `Good` have a statement with a
valid run, and let every path of the table game have at most `n` draws. Then at every seed
the family `truncatedHonest` asks no query, restores at most `n` times and no position
twice, restores and names positions that the map of the trees keeps, and on every oracle
names with probability 1 an answered path that the committed verifier accepts with a view
whose statement has a valid run. It is `truncated_honest_family` of a family that is a
definition. -/
theorem truncatedHonest_honest {n : ℕ} (a : α)
    (Good : ∀ seed, (R seed).CoinTranscript (Ds seed) E → Prop)
    (valid : ∀ seed T, Good seed T → ¬ (R seed).NoValidRun T.close.claim.statement)
    (within : ∀ seed f x point m batch,
      Good seed ⟨(S seed).transcript f point m batch, x, (S seed).word f⟩ →
        ((S seed).opening f).seen.Sized ∧ sized ((S seed).shown f m))
    (plan : ∀ seed, Plan (S seed).game fun res => ∃ T, res = some T ∧ Good seed T)
    (draws : ∀ seed, (S seed).game.DrawsLe n) :
    (∀ seed b, (truncatedHonest U key a Good within plan seed b).AtMost n ∧
        (truncatedHonest U key a Good within plan seed b).Asks 0 ∧
        (truncatedHonest U key a Good within plan seed b).Fresh [] ∧
        (truncatedHonest U key a Good within plan seed b).Names (TruncatedKept U key seed)) ∧
      ∀ seed b (O : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp),
        Interaction.prob O ((truncatedHonest U key a Good within plan seed b).replay [] [])
          (fun _ y =>
            ∃ v, follow ((truncatedProtocol U seed).real (key seed)) y.1 y.2.1 = some (v, true) ∧
              FinalGood S seed v) = 1 := by
  have each := fun seed : List UInt8 =>
    Emb.ofPlan_honest (T := PermQuery (Block (ZMod q) rt cp)) (F := Block (ZMod q) rt cp)
      ((S seed).fineEmb sized (U seed).commit₂ (U seed).argue (key seed) (U seed).commit₁
        (truncatedTables U Key seed)) a (draws seed)
      ((S seed).fineRealPlan sized (U seed).commit₁ (U seed).commit₂ (U seed).argue
        (key seed) (Good seed) (within seed) (plan seed)
        ((U seed).fine_argueComplete (key seed)) (U seed).fine_argueQuiet)
      fun steps p y followed holds => (U seed).fine_accepted_kept (key seed) steps p y.1
        (by rw [followed]; exact congrArg some (Prod.ext rfl holds.1))
  refine ⟨fun seed _ => ⟨(each seed).1, (each seed).2.1, (each seed).2.2.1, (each seed).2.2.2.1⟩,
    fun seed _ O => le_antisymm (Interaction.prob_le_one _ _ _) ?_⟩
  refine ((each seed).2.2.2.2 O).ge.trans (Interaction.prob_mono _ _ ?_)
  rintro _ y ⟨⟨v, ok⟩, followed, passed, T, statement, good⟩
  obtain rfl : ok = true := passed
  exact ⟨v, followed, T.close.claim.statement, statement, valid seed T good⟩

/-- **Both classes hold an honest family where one machine prints the image of
`truncatedHonest`.** Under the conditions of `truncatedHonest_honest`, for every codes of
the table game and every profile: if one machine within the profile prints, at those
codes, the image of `truncatedHonest` under the map of the trees, then the committed class
at the codes read through the map and the table class at the codes both hold an honest
family, at that profile and with `n` restorations. -/
theorem truncatedHonest_of_prints {n : ℕ} (a : α)
    (Good : ∀ seed, (R seed).CoinTranscript (Ds seed) E → Prop)
    (valid : ∀ seed T, Good seed T → ¬ (R seed).NoValidRun T.close.claim.statement)
    (within : ∀ seed f x point m batch,
      Good seed ⟨(S seed).transcript f point m batch, x, (S seed).word f⟩ →
        ((S seed).opening f).seen.Sized ∧ sized ((S seed).shown f m))
    (plan : ∀ seed, Plan (S seed).game fun res => ∃ T, res = some T ∧ Good seed T)
    (draws : ∀ seed, (S seed).game.DrawsLe n)
    (codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp))
      (Block (ZMod q) rt cp) (S seed).game α) (profile : MachineProfile)
    (prints : Restorer.Prints profile 0 codesT fun seed b =>
      (truncatedHonest U key a Good within plan seed b).along
        ((S seed).fineEmb sized (U seed).commit₂ (U seed).argue (key seed) (U seed).commit₁
          (truncatedTables U Key seed))) :
    DirectCloseCommittedHonest S sized (fun seed => (U seed).commit₁)
        (fun seed => (U seed).commit₂) (fun seed => (U seed).argue) key
        (truncatedCodes U key codesT) profile n ∧
      DirectCloseCompressedHonest S codesT profile := by
  obtain ⟨each, accepted⟩ := truncatedHonest_honest U key a Good valid within plan draws
  exact ⟨truncated_committed_of_prints U key codesT _ (fun z b => (each _ b).1)
      (fun z b => (each _ b).2.2.1) (fun z b => (each _ b).2.2.2)
      (fun z b => accepted _ b (answer σ)) prints,
    truncated_compressed_of_prints U key codesT _ (fun z b => (each _ b).1)
      (fun z b => (each _ b).2.2.1) (fun z b => (each _ b).2.2.2)
      (fun z b => accepted _ b (answer σ)) prints⟩

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
