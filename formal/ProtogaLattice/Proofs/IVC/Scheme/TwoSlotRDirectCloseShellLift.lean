import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinLift
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseShell

/-!
# Every prover of the game around an argument lifts to a run with legal positions

Decision records: `paper/decisions/DR-045-direct-close-compression.md`, section 10, and
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 19.

`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinLift` lifts a state-restoration prover of the
setup's own game, whose argument is the one sum-check of degree 8, to a run with legal
positions of the game whose first message carries a list of queries. The lift reads the
argument through three facts of its shape and through nothing else. Here those facts are the
interface, and the lift is stated for the game around any argument that has them
(`DirectCloseCoin.gameWith`).

* `DirectCloseCoin.Shaped`: **an argument with the shape that the lift reads**: the argument
  on the setup, the argument on the setup whose first message carries a list, that the second
  is the first at the first message without the list, and three facts of its first moves:
  it opens with two draws, it does not open with a draw, a move of the prover and three
  draws, and no draw of it opens as the game after a first message does.
* `DirectCloseCoin.shapedOwn`: the setup's own argument is one. The argument of a register
  that leaves values out of its message is another
  (`Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedLift`).
* `Shaped.game`, `Shaped.loggedGame`: the game around the argument, and the game with the
  list around it.
* `Shaped.afterSpot_free`, `Shaped.afterFirst_opens`: **no node below a positions' draw is a
  positions' draw.**
* `Shaped.firstOf`, `Shaped.LogLegal`: **a legal position** of the game with the list, as
  `DirectCloseCoin.LogLegal`.
* `Shaped.lift`: **the lift**, as `DirectCloseCoin.lift`.
* `Shaped.lift_rounds`, `Shaped.lift_asks`, `Shaped.lift_restores`, `Shaped.lift_le`,
  `Shaped.lift_preserves`: **what the lift keeps**, with the statements of
  `DirectCloseCoin.lift_preserves`: the restorations; at most `2 · (restorations + 1)` more
  queries; on every oracle the lift's experiment is a run with `LogLegal` positions; and its
  result is an accepted transcript with any property of the prover's output, the two tables
  and the drawn elements at least as often as the prover's is.

What the lift does not keep is what `DirectCloseCoin.lift` does not keep: the queries, which
gain the root queries, and the declared word, which is the one read from the list.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.DirectFresh

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K] {E Y : Type}

namespace DirectCloseCoin

variable [Field E] [Fintype E] [DecidableEq E] [Algebra E K] {Shown : Type}
  {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}

/-- **An argument on the two tables with the shape that the lift reads.**

* `argument`: the argument on the setup.
* `logged`, `logged_eq`: the argument on the setup whose first message carries a list of
  queries, and that it is `argument` at the first message without the list.
* `opens`: the argument opens with two draws.
* `closed`: the argument does not open with a draw, a move of the prover and three draws.
* `free`: no draw of the argument opens with a draw, a draw, a move of the prover and three
  draws, as the game after a first message does. -/
structure Shaped (S : R.DirectCloseCoin Ds Shown O E Paths) where
  argument : S.Argument
  logged : S.withLog.Argument
  logged_eq : ∀ pl f L point m batch,
    logged pl (f, L) point m batch = argument pl f point m batch
  opens : ∀ pl f point m batch, Opens [true, true] (argument pl f point m batch)
  closed : ∀ pl f point m batch,
    ¬ Opens [true, false, true, true, true] (argument pl f point m batch)
  free : ∀ pl f point m batch,
    (argument pl f point m batch).Free (Opens [true, true, false, true, true, true])

/-- **The setup's own argument has the shape that the lift reads.** -/
noncomputable def shapedOwn (S : R.DirectCloseCoin Ds Shown O E Paths) : S.Shaped where
  argument := S.argument
  logged := S.withLog.argument
  logged_eq _ _ _ _ _ _ := rfl
  opens _ _ _ _ _ := ⟨Classical.arbitrary _, Classical.arbitrary _, trivial⟩
  closed _ _ _ _ _ := fun ⟨_, opens⟩ =>
    sharedGame_not_opens_move _ _ _ _ _ _ _ _ _ _ _ opens
  free _ _ _ _ _ := ⟨fun ⟨_, opens⟩ => sharedGame_not_opens _ _ _ _ _ _ _ _ _ _ _ opens,
    fun _ => sharedGame_free _ _ _ _ _ _ _ _ _ _⟩

namespace Shaped

variable {S : R.DirectCloseCoin Ds Shown O E Paths} (A : S.Shaped)

/-- **The game with drawn positions around the argument.** -/
noncomputable def game : Game (Option (R.CoinTranscript Ds E)) :=
  S.gameWith A.argument

/-- **The game around the argument whose first message carries a list of queries.** -/
noncomputable def loggedGame : Game (Option (R.CoinTranscript Ds E)) :=
  S.withLog.gameWith A.logged

/-- The game after the first message `f`: the draw of the positions. -/
noncomputable def afterFirst (f : S.First) : Game (Option (R.CoinTranscript Ds E)) :=
  Pos.node A.game (some ⟨some f, none⟩)

/-- The game after the first message `f` and the drawn elements `x`. -/
noncomputable def afterSpot (f : S.First) (x : SpotCoins Ds) :
    Game (Option (R.CoinTranscript Ds E)) :=
  Pos.node A.game (some ⟨some f, some ⟨x, none⟩⟩)

/-- The game with the list after the first message `f`: the draw of the positions. -/
noncomputable def loggedAfterFirst (f : S.First × QueryLog q rt cp) :
    Game (Option (R.CoinTranscript Ds E)) :=
  Pos.node A.loggedGame (some ⟨some f, none⟩)

/-- The game with the list after the first message `f` and the drawn elements `x`. -/
noncomputable def loggedAfterSpot (f : S.First × QueryLog q rt cp) (x : SpotCoins Ds) :
    Game (Option (R.CoinTranscript Ds E)) :=
  Pos.node A.loggedGame (some ⟨some f, some ⟨x, none⟩⟩)

theorem afterFirst_eq (f : S.First) :
    A.afterFirst f = .draw (SpotCoins Ds) (S.spotExceptions f) (A.afterSpot f) := rfl

/-- Every end after a first message has that message's opening, and a main message. -/
theorem afterSpot_ends (f : S.First) (x : SpotCoins Ds) :
    (A.afterSpot f x).Ends fun b => ∀ T, b = some T →
      T.close.opening = S.opening f ∧ Nonempty S.Main := by
  intro point
  rintro (_ | m)
  · intro T h
    cases h
  intro batch
  show (Game.bind _ _).Ends _
  rw [ends_bind]
  refine Game.Ends.of_forall (fun ok => ?_) _
  intro T h
  split_ifs at h
  obtain rfl := Option.some.inj h
  exact ⟨rfl, ⟨m⟩⟩

/-- **The game after a first message opens with** a draw, a draw, a move of the prover and
three draws: the positions, the point, the main message, the batching challenge and the
first two draws of the argument. -/
theorem afterFirst_opens (f : S.First) (m : S.Main) :
    Opens [true, true, false, true, true, true] (A.afterFirst f) :=
  ⟨Classical.arbitrary _, Classical.arbitrary _, some m, Classical.arbitrary _,
    (opens_bind _ _ _ fun _ => ⟨_, rfl⟩).mpr (A.opens _ f _ m _)⟩

/-- **No draw after the positions opens as the game after a first message does.** So no node
below the positions' draw is the node of a positions' draw. -/
theorem afterSpot_free (f : S.First) (x : SpotCoins Ds) :
    (A.afterSpot f x).Free (Opens [true, true, false, true, true, true]) := by
  refine ⟨?_, fun point => ?_⟩
  · rintro ⟨point, ⟨⟩⟩
  rintro (_ | m)
  · trivial
  refine ⟨?_, fun batch => ?_⟩
  · rintro ⟨batch, opens⟩
    rw [opens_bind _ _ _ fun ok => ⟨_, rfl⟩] at opens
    exact A.closed _ f point m batch opens
  · rw [free_bind _ _ _ fun ok => ⟨_, rfl⟩]
    exact A.free _ f point m batch

/-! ## The word read from a list, in place of the declared word -/

/-- **The game with the list, after a first message and the positions, is the game without
it with the declared word replaced** by the word read from the list. -/
theorem logged_afterSpot (f : S.First) (L : QueryLog q rt cp) (x : SpotCoins Ds) :
    A.loggedAfterSpot (f, L) x = (A.afterSpot f x).map (reword L) := by
  show Game.draw _ _ _ = Game.map _ (Game.draw _ _ _)
  refine congrArg _ (funext fun point => ?_)
  show Game.recv _ _ = Game.map _ (Game.recv _ _)
  refine congrArg _ (funext fun m => ?_)
  cases m with
  | none => rfl
  | some m =>
      show Game.draw _ _ _ = Game.map _ (Game.draw _ _ _)
      refine congrArg _ (funext fun batch => ?_)
      show Game.bind _ _ = Game.map _ (Game.bind _ _)
      rw [map_bind, A.logged_eq]
      refine congrArg _ (funext fun ok => ?_)
      cases ok <;> rfl

/-- The positions' bad set of the game with the list reads the first message through its
opening alone. -/
theorem logged_afterFirst_congr {f f' : S.First} (L : QueryLog q rt cp)
    (opening : S.opening f = S.opening f') (below : A.afterSpot f = A.afterSpot f') :
    A.loggedAfterFirst (f, L) = A.loggedAfterFirst (f', L) := by
  have nexts : A.loggedAfterSpot (f, L) = A.loggedAfterSpot (f', L) :=
    funext fun x => (A.logged_afterSpot f L x).trans
      ((congrArg (fun g => (g x).map (reword L)) below).trans (A.logged_afterSpot f' L x).symm)
  have openings : S.withLog.opening (f, L) = S.withLog.opening (f', L) := opening
  have words : S.withLog.word (f, L) = S.withLog.word (f', L) := by
    show wordUnder (S.opening f) L = wordUnder (S.opening f') L
    rw [opening]
  have bads : S.withLog.spotExceptions (f, L) = S.withLog.spotExceptions (f', L) := by
    unfold spotExceptions kindSpotExceptions
    rw [openings, words]
  exact congrArg₂ (fun bad next => Game.draw (SpotCoins Ds) bad next) bads nexts

/-! ## The lift -/

/-- The first message of a position of the game, where the position has one. -/
def firstMessage (p : Pos A.game) : Option S.First :=
  match p with
  | some ⟨some f, _⟩ => some f
  | _ => none

/-- The first message of a position of the game with the list, where the position has one. -/
def firstOf (p : Pos A.loggedGame) : Option (S.First × QueryLog q rt cp) :=
  match p with
  | some ⟨some first, _⟩ => some first
  | _ => none

/-- **A legal position of the game with the list, at the queries `pre` asked so far**, as
`DirectCloseCoin.LogLegal`: the list of its first message is a prefix of `pre`, and each
accumulator's root of its opening is fixed on the list. -/
def LogLegal (pre : QueryLog q rt cp) (p : Pos A.loggedGame) : Prop :=
  ∀ f log, A.firstOf p = some (f, log) → log <+: pre ∧
    ∀ kind a, (S.opening f).first kind = some a → (R.steps kind).RootFixed log a.1.root

open Classical in
/-- **Before a position is named**: if it has a first message whose opening has no recorded
list, ask the queries that fix the opening's roots and record the queries asked so far for
that opening. Otherwise ask nothing. -/
noncomputable def prepare {α : Type} (p : Pos A.game) (pre : QueryLog q rt cp)
    (lists : R.CloseOpening → Option (QueryLog q rt cp))
    (k : QueryLog q rt cp → (R.CloseOpening → Option (QueryLog q rt cp)) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.loggedGame α) :
    Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.loggedGame α :=
  match A.firstMessage p with
  | none => k pre lists
  | some f =>
    match lists (S.opening f) with
    | some _ => k pre lists
    | none => Restorer.ask (rootTouches (S.opening f)) pre fun pre' =>
        k pre' (Function.update lists (S.opening f) (some pre'))

/-- A position below a first message, in the game with the list. -/
noncomputable def liftBelow (f : S.First) (L : QueryLog q rt cp) :
    Pos (A.afterFirst f) → Pos (A.loggedAfterFirst (f, L))
  | none => none
  | some ⟨x, p⟩ => some ⟨x, Pos.mapTo (A.logged_afterSpot f L x) p⟩

/-- **A position of the game, in the game with the list**: the same moves, with the first
message carrying the list recorded for its opening. -/
noncomputable def liftPos (lists : R.CloseOpening → Option (QueryLog q rt cp)) :
    Pos A.game → Pos A.loggedGame
  | none => none
  | some ⟨none, _⟩ => some ⟨none, ()⟩
  | some ⟨some f, p⟩ => some ⟨some (f, S.listOf lists f), A.liftBelow f (S.listOf lists f) p⟩

/-- One restoration at the lifted position, continuing as `next` on the coins drawn. -/
noncomputable def liftRestore {α : Type} (lists : R.CloseOpening → Option (QueryLog q rt cp)) :
    (p : Pos A.game) → ((Pos.node A.game p).Drawn →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.loggedGame α) →
    Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.loggedGame α
  | none, next => .restore none next
  | some ⟨none, _⟩, next => .restore (some ⟨none, ()⟩) next
  | some ⟨some f, none⟩, next => .restore (some ⟨some (f, S.listOf lists f), none⟩) next
  | some ⟨some f, some ⟨x, p⟩⟩, next =>
      .restore (some ⟨some (f, S.listOf lists f),
          some ⟨x, Pos.mapTo (A.logged_afterSpot f (S.listOf lists f) x) p⟩⟩)
        fun c => next (Drawn.back (A.logged_afterSpot f (S.listOf lists f) x) p c)

/-- **The lift of a prover from the queries `pre` and the recorded lists.** It asks the
prover's queries. Before each position it names, it asks the queries that fix the roots of a
first message's opening that has no list yet, and records the queries asked so far for that
opening. It names the prover's positions, each first message with the list of its opening. -/
noncomputable def liftFrom {α : Type} :
    Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.game α →
    QueryLog q rt cp → (R.CloseOpening → Option (QueryLog q rt cp)) →
    Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.loggedGame α
  | .query t k, pre, lists => .query t fun u => liftFrom (k u) (pre ++ [(t, u)]) lists
  | .restore p next, pre, lists => A.prepare p pre lists fun pre' lists' =>
      A.liftRestore lists' p fun c => liftFrom (next c) pre' lists'
  | .name p a, pre, lists => A.prepare p pre lists fun _ lists' => .name (A.liftPos lists' p) a

/-- **The lift of a state-restoration prover of the game to the game whose first message
carries a list of queries.** No list is asked of the prover: each first message carries the
queries that the lifted prover had asked when a first message with that opening was first
named, after the queries that fix the opening's roots. -/
noncomputable def lift {α : Type}
    (prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.game α) :
    Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.loggedGame α :=
  A.liftFrom prover [] fun _ => none

/-! ## What the lift keeps -/

open Classical in
theorem prepare_cases {α : Type} (p : Pos A.game) (pre : QueryLog q rt cp)
    (lists : R.CloseOpening → Option (QueryLog q rt cp))
    (k : QueryLog q rt cp → (R.CloseOpening → Option (QueryLog q rt cp)) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.loggedGame α) :
    (A.prepare p pre lists k = k pre lists ∧
        ∀ f, A.firstMessage p = some f → ∃ L, lists (S.opening f) = some L) ∨
      ∃ f, A.firstMessage p = some f ∧ lists (S.opening f) = none ∧
        A.prepare p pre lists k = Restorer.ask (rootTouches (S.opening f)) pre fun pre' =>
          k pre' (Function.update lists (S.opening f) (some pre')) := by
  unfold prepare
  rcases hf : A.firstMessage p with _ | f
  · exact Or.inl ⟨rfl, fun f h => by cases h⟩
  · rcases hl : lists (S.opening f) with _ | L
    · exact Or.inr ⟨f, rfl, hl, by simp only [hl]⟩
    · refine Or.inl ⟨by simp only [hl], fun f' h => ?_⟩
      obtain rfl := Option.some.inj h
      exact ⟨L, hl⟩

theorem prepare_rounds {α : Type} (p : Pos A.game) (pre : QueryLog q rt cp)
    (lists : R.CloseOpening → Option (QueryLog q rt cp))
    {k : QueryLog q rt cp → (R.CloseOpening → Option (QueryLog q rt cp)) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.loggedGame α}
    {n : ℕ} (each : ∀ pre' lists', (k pre' lists').Rounds n) :
    (A.prepare p pre lists k).Rounds n := by
  rcases A.prepare_cases p pre lists k with ⟨eq, _⟩ | ⟨f, _, _, eq⟩
  · rw [eq]
    exact each _ _
  · rw [eq]
    exact Restorer.rounds_ask _ (fun _ => each _ _) _

theorem prepare_asks {α : Type} (p : Pos A.game) (pre : QueryLog q rt cp)
    (lists : R.CloseOpening → Option (QueryLog q rt cp))
    {k : QueryLog q rt cp → (R.CloseOpening → Option (QueryLog q rt cp)) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.loggedGame α}
    {n : ℕ} (each : ∀ pre' lists', (k pre' lists').Asks n) :
    (A.prepare p pre lists k).Asks (n + 2) := by
  rcases A.prepare_cases p pre lists k with ⟨eq, _⟩ | ⟨f, _, _, eq⟩
  · rw [eq]
    exact (each _ _).mono (by omega)
  · rw [eq]
    exact (Restorer.asks_ask _ (fun _ => each _ _) _).mono
      (Nat.add_le_add_left (length_rootTouches _) _)

theorem firstOf_liftPos (lists : R.CloseOpening → Option (QueryLog q rt cp)) (p : Pos A.game) :
    A.firstOf (A.liftPos lists p) = (A.firstMessage p).map fun f => (f, S.listOf lists f) := by
  match p with
  | none => rfl
  | some ⟨none, _⟩ => rfl
  | some ⟨some f, _⟩ => rfl

/-- **A lifted position is legal** when the recorded lists are, and the position's first
message has one. -/
theorem logLegal_liftPos {lists : R.CloseOpening → Option (QueryLog q rt cp)}
    {pre : QueryLog q rt cp} (fixed : ListsFixed lists pre) (p : Pos A.game)
    (assigned : ∀ f, A.firstMessage p = some f → ∃ L, lists (S.opening f) = some L) :
    A.LogLegal pre (A.liftPos lists p) := by
  intro f L first
  rw [firstOf_liftPos] at first
  rcases hf : A.firstMessage p with _ | f₀
  · rw [hf] at first
    cases first
  · rw [hf] at first
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj first)
    obtain ⟨L, hL⟩ := assigned f₀ hf
    have listed : S.listOf lists f₀ = L := by simp [listOf, hL]
    rw [listed]
    exact fixed _ _ hL

theorem liftRestore_rounds {α : Type} (lists : R.CloseOpening → Option (QueryLog q rt cp))
    (p : Pos A.game) {next : (Pos.node A.game p).Drawn →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.loggedGame α}
    {n : ℕ} (each : ∀ c, (next c).Rounds n) : (A.liftRestore lists p next).Rounds (n + 1) := by
  match p, next, each with
  | none, next, each => exact .restore fun c => each c
  | some ⟨none, _⟩, next, each => exact .restore fun c => each c
  | some ⟨some f, none⟩, next, each => exact .restore fun c => each c
  | some ⟨some f, some ⟨x, p⟩⟩, next, each => exact .restore fun c => each _

theorem liftRestore_asks {α : Type} (lists : R.CloseOpening → Option (QueryLog q rt cp))
    (p : Pos A.game) {next : (Pos.node A.game p).Drawn →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.loggedGame α}
    {n : ℕ} (each : ∀ c, (next c).Asks n) : (A.liftRestore lists p next).Asks n := by
  match p, next, each with
  | none, next, each => exact .restore fun c => each c
  | some ⟨none, _⟩, next, each => exact .restore fun c => each c
  | some ⟨some f, none⟩, next, each => exact .restore fun c => each c
  | some ⟨some f, some ⟨x, p⟩⟩, next, each => exact .restore fun c => each _

theorem liftRestore_legalOn {α : Type}
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    (lists : R.CloseOpening → Option (QueryLog q rt cp)) (pre : QueryLog q rt cp)
    (p : Pos A.game) {next : (Pos.node A.game p).Drawn →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.loggedGame α}
    (legal : A.LogLegal pre (A.liftPos lists p))
    (each : ∀ c, (next c).LegalOn O' A.LogLegal pre) :
    (A.liftRestore lists p next).LegalOn O' A.LogLegal pre := by
  match p, next, legal, each with
  | none, next, legal, each => exact ⟨legal, fun c => each c⟩
  | some ⟨none, _⟩, next, legal, each => exact ⟨legal, fun c => each c⟩
  | some ⟨some f, none⟩, next, legal, each => exact ⟨legal, fun c => each c⟩
  | some ⟨some f, some ⟨x, p⟩⟩, next, legal, each => exact ⟨legal, fun c => each _⟩

/-- **The lift has the prover's restorations.** -/
theorem liftFrom_rounds {α : Type}
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.game α}
    {n : ℕ} (rounds : prover.Rounds n) :
    ∀ (pre : QueryLog q rt cp) (lists : R.CloseOpening → Option (QueryLog q rt cp)),
      (A.liftFrom prover pre lists).Rounds n := by
  induction rounds with
  | query h ih => exact fun pre lists => .query fun u => ih u _ _
  | restore h ih =>
      exact fun pre lists => A.prepare_rounds _ _ _ fun pre' lists' =>
        A.liftRestore_rounds _ _ fun c => ih c _ _
  | name p a => exact fun pre lists => A.prepare_rounds _ _ _ fun _ _ => .name _ _

/-- **The lift asks at most two queries more for each position named**: with `n`
restorations, `2 · (n + 1)` more than the prover. -/
theorem liftFrom_asks {α : Type}
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.game α}
    {m : ℕ} (asks : prover.Asks m) :
    ∀ {n : ℕ}, prover.Rounds n → ∀ (pre : QueryLog q rt cp)
      (lists : R.CloseOpening → Option (QueryLog q rt cp)),
      (A.liftFrom prover pre lists).Asks (m + 2 * (n + 1)) := by
  induction asks with
  | query h ih =>
      intro n rounds pre lists
      cases rounds with
      | query each =>
          exact (Restorer.Asks.query fun u => ih u (each u) _ _).mono (by omega)
  | restore h ih =>
      intro n rounds pre lists
      cases rounds with
      | restore each =>
          exact (A.prepare_asks _ _ _ fun pre' lists' =>
            A.liftRestore_asks _ _ fun c => ih c (each c) _ _).mono (by omega)
  | name p a m =>
      intro n rounds pre lists
      cases rounds with
      | name =>
          exact (A.prepare_asks _ _ _ fun _ _ => Restorer.Asks.name _ _ m).mono (by omega)

open Classical in
theorem prepare_legalOn {α : Type} (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp) (p : Pos A.game)
    {pre : QueryLog q rt cp} {lists : R.CloseOpening → Option (QueryLog q rt cp)}
    {k : QueryLog q rt cp → (R.CloseOpening → Option (QueryLog q rt cp)) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.loggedGame α}
    (fixed : ListsFixed lists pre)
    (each : ∀ pre' lists', ListsFixed lists' pre' →
      (∀ f, A.firstMessage p = some f → ∃ L, lists' (S.opening f) = some L) →
      (k pre' lists').LegalOn O' A.LogLegal pre') :
    (A.prepare p pre lists k).LegalOn O' A.LogLegal pre := by
  rcases A.prepare_cases p pre lists k with ⟨eq, assigned⟩ | ⟨f, first, absent, eq⟩
  · rw [eq]
    exact each pre lists fixed assigned
  · rw [eq]
    refine Restorer.legalOn_ask O' _ _ _ (each _ _ (fun o L recorded => ?_) fun f' first' => ?_)
    · by_cases same : o = S.opening f
      · subst same
        rw [Function.update_self] at recorded
        obtain rfl := Option.some.inj recorded
        exact ⟨List.prefix_refl _, fun kind a present =>
          rootTouches_fixed har hary O' pre _ kind a present⟩
      · rw [Function.update_of_ne same] at recorded
        exact ⟨(fixed o L recorded).1.trans (List.prefix_append _ _), (fixed o L recorded).2⟩
    · obtain rfl := Option.some.inj (first.symm.trans first')
      exact ⟨_, Function.update_self _ _ _⟩

/-- **The lift's named positions are legal on every oracle**, from recorded lists that are
legal: each first message carries queries that the lift has asked, on which each accumulator's
root of its opening is fixed. -/
theorem liftFrom_legalOn {α : Type} (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    (prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.game α) :
    ∀ (pre : QueryLog q rt cp) (lists : R.CloseOpening → Option (QueryLog q rt cp)),
      ListsFixed lists pre → (A.liftFrom prover pre lists).LegalOn O' A.LogLegal pre := by
  induction prover with
  | query t k ih =>
      exact fun pre lists fixed => ih (O' t) _ _ fun o L recorded =>
        ⟨(fixed o L recorded).1.trans (List.prefix_append _ _), (fixed o L recorded).2⟩
  | restore p next ih =>
      exact fun pre lists fixed => A.prepare_legalOn har hary O' p fixed
        fun pre' lists' fixed' assigned => A.liftRestore_legalOn O' lists' pre' p
          (A.logLegal_liftPos fixed' p assigned) fun c => ih c _ _ fixed'
  | name p a =>
      exact fun pre lists fixed => A.prepare_legalOn har hary O' p fixed
        fun pre' lists' fixed' assigned => A.logLegal_liftPos fixed' p assigned

/-! ## The same accepted transcripts -/

/-- **The answered draws of the lift are those of the prover**, in the game with the list.
Each draw `log` answered is the positions' draw of a first message whose draw with the
recorded list is answered in `log'`, or a draw below the positions of a first message whose
relabelling by the recorded list is answered in `log'`. -/
def Corresponds (lists : R.CloseOpening → Option (QueryLog q rt cp))
    (log log' : Log (Option (R.CoinTranscript Ds E))) : Prop :=
  ∀ e ∈ log,
    (∃ f x L, lists (S.opening f) = some L ∧ e = (A.afterFirst f, A.afterSpot f x) ∧
      (A.loggedAfterFirst (f, L), A.loggedAfterSpot (f, L) x) ∈ log') ∨
    (¬ Opens [true, true, false, true, true, true] e.1 ∧
      ∃ f L, lists (S.opening f) = some L ∧
        e.1.Ends (fun b => ∀ T, b = some T →
          T.close.opening = S.opening f ∧ Nonempty S.Main) ∧
        (e.1.map (reword L), e.2.map (reword L)) ∈ log')

variable {A}

theorem Corresponds.grow {lists lists' : R.CloseOpening → Option (QueryLog q rt cp)}
    {log log' : Log (Option (R.CoinTranscript Ds E))} (corr : A.Corresponds lists log log')
    (grows : ∀ o L, lists o = some L → lists' o = some L) : A.Corresponds lists' log log' := by
  intro e member
  rcases corr e member with ⟨f, x, L, recorded, entry, answered⟩ |
    ⟨closed, f, L, recorded, ends, answered⟩
  · exact Or.inl ⟨f, x, L, grows _ _ recorded, entry, answered⟩
  · exact Or.inr ⟨closed, f, L, grows _ _ recorded, ends, answered⟩

theorem Corresponds.cons {lists : R.CloseOpening → Option (QueryLog q rt cp)}
    {log log' : Log (Option (R.CoinTranscript Ds E))} (corr : A.Corresponds lists log log')
    (e e' : Game (Option (R.CoinTranscript Ds E)) × Game (Option (R.CoinTranscript Ds E)))
    (new : A.Corresponds lists [e] [e']) : A.Corresponds lists (e :: log) (e' :: log') := by
  intro entry member
  rcases List.mem_cons.mp member with rfl | old
  · rcases new entry List.mem_cons_self with ⟨f, x, L, recorded, entry, answered⟩ |
      ⟨closed, f, L, recorded, ends, answered⟩
    · exact Or.inl ⟨f, x, L, recorded, entry,
        List.mem_cons.mpr (Or.inl (List.mem_singleton.mp answered))⟩
    · exact Or.inr ⟨closed, f, L, recorded, ends,
        List.mem_cons.mpr (Or.inl (List.mem_singleton.mp answered))⟩
  · rcases corr entry old with ⟨f, x, L, recorded, entry, answered⟩ |
      ⟨closed, f, L, recorded, ends, answered⟩
    · exact Or.inl ⟨f, x, L, recorded, entry, List.mem_cons_of_mem _ answered⟩
    · exact Or.inr ⟨closed, f, L, recorded, ends, List.mem_cons_of_mem _ answered⟩

variable (A)

/-- **A path that the prover's answered draws count, and that ends in an accepted transcript,
is counted at the lifted position in the game with the list**, and ends in a transcript with
the same two tables and the same drawn elements. -/
theorem walk_liftPos {lists : R.CloseOpening → Option (QueryLog q rt cp)}
    {log log' : Log (Option (R.CoinTranscript Ds E))} (corr : A.Corresponds lists log log')
    (p : Pos A.game)
    (assigned : ∀ f, A.firstMessage p = some f → ∃ L, lists (S.opening f) = some L)
    (T : R.CoinTranscript Ds E) (walked : walk log A.game p = some (some T)) :
    ∃ T' : R.CoinTranscript Ds E, walk log' A.loggedGame (A.liftPos lists p) = some (some T') ∧
      T'.close = T.close ∧ T'.coins = T.coins := by
  classical
  match p with
  | none => simp [game, gameWith, walk] at walked
  | some ⟨none, p'⟩ =>
      have this : walk log (Game.pure none) p' = some (some T) := walked
      simp [walk] at this
  | some ⟨some f, none⟩ =>
      have this : walk log (Game.draw (SpotCoins Ds) (S.spotExceptions f) (A.afterSpot f)) none =
          some (some T) := walked
      simp [walk] at this
  | some ⟨some f, some ⟨x, p'⟩⟩ =>
      have walked' : (if (A.afterFirst f, A.afterSpot f x) ∈ log then
          walk log (A.afterSpot f x) p' else none) = some (some T) := walked
      split_ifs at walked' with logged
      obtain ⟨L, recorded⟩ := assigned f rfl
      obtain rfl : S.listOf lists f = L := by simp [listOf, recorded]
      obtain ⟨opening, ⟨m⟩⟩ := walk_ends (A.afterSpot f x) p' _ (A.afterSpot_ends f x) walked' T rfl
      have top : (A.loggedAfterFirst (f, S.listOf lists f),
          A.loggedAfterSpot (f, S.listOf lists f) x) ∈ log' := by
        rcases corr _ logged with ⟨f₁, x₁, L₁, recorded₁, entry, answered⟩ | ⟨closed, _⟩
        · obtain ⟨first, spot⟩ := Prod.mk.inj entry
          have ends₁ := A.afterSpot_ends f₁ x₁
          rw [← spot] at ends₁
          have same : S.opening f₁ = S.opening f :=
            (walk_ends (A.afterSpot f x) p' _ ends₁ walked' T rfl).1.symm.trans opening
          have lists_eq : L₁ = S.listOf lists f := by
            rw [same] at recorded₁
            exact Option.some.inj (recorded₁.symm.trans recorded)
          subst lists_eq
          have below : A.afterSpot f₁ = A.afterSpot f := by
            rw [afterFirst_eq, afterFirst_eq] at first
            simp only [Game.draw.injEq, heq_eq_eq, true_and] at first
            exact first.2.symm
          rw [A.logged_afterFirst_congr _ same below, A.logged_afterSpot, ← spot,
            ← A.logged_afterSpot] at answered
          exact answered
        · exact absurd (A.afterFirst_opens f m) closed
      have deep := walk_map (h := reword (S.listOf lists f)) (log := log) (log' := log')
        (Special := fun n => ∃ f₁, n = A.afterFirst f₁)
        (Target := fun b => ∃ T', b = some T' ∧ T'.close.opening = S.opening f)
        (fun e member => by
          rcases corr e member with ⟨f₁, x₁, L₁, recorded₁, entry, answered⟩ |
            ⟨closed, f₁, L₁, recorded₁, ends, answered⟩
          · exact Or.inl ⟨f₁, by rw [entry]⟩
          · refine Or.inr ⟨_, reword L₁, ends, fun a holds target => ?_, answered⟩
            obtain ⟨T', rfl, opening'⟩ := target
            have same : S.opening f₁ = S.opening f := (holds T' rfl).1.symm.trans opening'
            rw [same] at recorded₁
            rw [Option.some.inj (recorded₁.symm.trans recorded)])
        (A.afterSpot f x)
        ((A.afterSpot_free f x).mono fun n special => by
          obtain ⟨f₁, rfl⟩ := special
          exact A.afterFirst_opens f₁ m)
        p' (some T) ⟨T, rfl, opening⟩ walked'
      refine ⟨⟨T.close, T.coins, wordUnder T.close.opening (S.listOf lists f)⟩, ?_, rfl, rfl⟩
      show (if (A.loggedAfterFirst (f, S.listOf lists f),
          A.loggedAfterSpot (f, S.listOf lists f) x) ∈ log' then
          walk log' (A.loggedAfterSpot (f, S.listOf lists f) x)
            (Pos.mapTo (A.logged_afterSpot f (S.listOf lists f) x) p') else none) = _
      rw [ite_eq_left_of_eq_true _ _ (eq_true top)]
      exact (walk_mapTo (A.logged_afterSpot f (S.listOf lists f) x) log' p').trans deep

/-- **One restoration of the prover and of the lift.** If each continuation of the lift does
at least as well as the prover's on answered draws that correspond, so does the restoration:
the draws that it answers correspond. -/
theorem liftRestore_le {α : Type}
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    {lists : R.CloseOpening → Option (QueryLog q rt cp)}
    {log log' : Log (Option (R.CoinTranscript Ds E))} (corr : A.Corresponds lists log log')
    (p : Pos A.game)
    (assigned : ∀ f, A.firstMessage p = some f → ∃ L, lists (S.opening f) = some L)
    (was : (Pos.node A.game p).Drawn →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.game α)
    (now : (Pos.node A.game p).Drawn →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.loggedGame α)
    {Ev Ev' : QueryLog q rt cp → α × Option (Option (R.CoinTranscript Ds E)) → Prop}
    (each : ∀ c log₂, A.Corresponds lists (Drawn.log (Pos.node A.game p) c log) log₂ →
      prob O' ((was c).erase (Drawn.log (Pos.node A.game p) c log)) Ev ≤
        prob O' ((now c).erase log₂) Ev') :
    prob O' ((Restorer.restore p was).erase log) Ev ≤
      prob O' ((A.liftRestore lists p now).erase log') Ev' := by
  match p, assigned, was, now, each with
  | none, assigned, was, now, each => exact each () log' corr
  | some ⟨none, _⟩, assigned, was, now, each => exact each () log' corr
  | some ⟨some f, none⟩, assigned, was, now, each =>
      obtain ⟨L, recorded⟩ := assigned f rfl
      have listed : S.listOf lists f = L := by simp [listOf, recorded]
      refine Finset.expect_le_expect fun x _ => each x _ (corr.cons _ _ fun e member => ?_)
      obtain rfl := List.mem_singleton.mp member
      exact Or.inl ⟨f, x, L, recorded, rfl, by rw [listed]; exact List.mem_singleton_self _⟩
  | some ⟨some f, some ⟨x, p'⟩⟩, assigned, was, now, each =>
      obtain ⟨L, recorded⟩ := assigned f rfl
      obtain rfl : S.listOf lists f = L := by simp [listOf, recorded]
      refine Drawn.prob_into_back O' (A.logged_afterSpot f (S.listOf lists f) x) p' _ _
        fun c => each _ _ ?_
      show A.Corresponds lists
        (Drawn.log (Pos.node (A.afterSpot f x) p')
          (Drawn.back (A.logged_afterSpot f (S.listOf lists f) x) p' c) log)
        (Drawn.log (Pos.node (A.loggedAfterSpot (f, S.listOf lists f) x)
          (Pos.mapTo (A.logged_afterSpot f (S.listOf lists f) x) p')) c log')
      rcases Drawn.log_back (A.logged_afterSpot f (S.listOf lists f) x) log log' p' c with
        ⟨same, same'⟩ | ⟨child, new, new', C, _, _, bad, next, node⟩
      · rw [same, same']
        exact corr
      · rw [new, new']
        refine corr.cons _ _ fun e member => ?_
        obtain rfl := List.mem_singleton.mp member
        have free := (A.afterSpot_free f x).node p'
        rw [node] at free
        refine Or.inr ⟨by rw [node]; exact free.1, f, _, recorded,
          (A.afterSpot_ends f x).node p', List.mem_singleton_self _⟩

open Classical in
theorem prepare_prob {α : Type} (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    (p : Pos A.game) (pre : QueryLog q rt cp)
    (lists : R.CloseOpening → Option (QueryLog q rt cp))
    (k : QueryLog q rt cp → (R.CloseOpening → Option (QueryLog q rt cp)) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.loggedGame α)
    (log' : Log (Option (R.CoinTranscript Ds E)))
    (Ev : α × Option (Option (R.CoinTranscript Ds E)) → Prop) :
    ∃ pre' lists', (∀ o L, lists o = some L → lists' o = some L) ∧
      (∀ f, A.firstMessage p = some f → ∃ L, lists' (S.opening f) = some L) ∧
      prob O' ((A.prepare p pre lists k).erase log') (fun _ y => Ev y) =
        prob O' ((k pre' lists').erase log') fun _ y => Ev y := by
  rcases A.prepare_cases p pre lists k with ⟨eq, assigned⟩ | ⟨f, first, absent, eq⟩
  · exact ⟨pre, lists, fun _ _ recorded => recorded, assigned, by rw [eq]⟩
  · refine ⟨_, _, fun o L recorded => ?_, fun f' first' => ?_,
      by rw [eq]; exact Restorer.prob_erase_ask O' _ _ pre log' Ev⟩
    · have other : o ≠ S.opening f := fun same => by
        rw [same, absent] at recorded
        cases recorded
      rw [Function.update_of_ne other]
      exact recorded
    · obtain rfl := Option.some.inj (first.symm.trans first')
      exact ⟨_, Function.update_self _ _ _⟩

/-- **The lift is accepted at least as often as the prover, with the same two tables and the
same drawn elements**, on every oracle. For a property `W` of the prover's output and of an
accepted transcript's two tables and drawn elements: the probability that the prover's result
is an accepted transcript with `W` is at most the probability that the lift's result is. The
declared word is not among what `W` reads: the lift's transcript declares the word read from
its list. -/
theorem liftFrom_le {α : Type} (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    (W : α → R.CloseTranscript Ds E → SpotCoins Ds → Prop)
    (prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.game α) :
    ∀ (pre : QueryLog q rt cp) (lists : R.CloseOpening → Option (QueryLog q rt cp))
      (log log' : Log (Option (R.CoinTranscript Ds E))), A.Corresponds lists log log' →
      prob O' (prover.erase log)
          (fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins) ≤
        prob O' ((A.liftFrom prover pre lists).erase log')
          fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins := by
  induction prover with
  | query t k ih => exact fun pre lists log log' corr => ih (O' t) _ _ _ _ corr
  | restore p next ih =>
      intro pre lists log log' corr
      obtain ⟨pre', lists', grows, assigned, eq⟩ := A.prepare_prob O' p pre lists
        (fun pre' lists' => A.liftRestore lists' p fun c => A.liftFrom (next c) pre' lists') log'
        fun y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins
      refine le_of_le_of_eq ?_ eq.symm
      exact A.liftRestore_le O' (corr.grow grows) p assigned next _
        fun c log₂ corr₂ => ih c _ _ _ _ corr₂
  | name p a =>
      intro pre lists log log' corr
      obtain ⟨pre', lists', grows, assigned, eq⟩ := A.prepare_prob O' p pre lists
        (fun _ lists' => Restorer.name (A.liftPos lists' p) a) log'
        fun y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins
      refine le_of_le_of_eq ?_ eq.symm
      refine Restorer.prob_done_le O' ?_
      rintro ⟨T, walked, holds⟩
      obtain ⟨T', walked', close, coins⟩ := A.walk_liftPos (corr.grow grows) p assigned T walked
      exact ⟨T', walked', by rw [close, coins]; exact holds⟩

/-! ## The lift from no query -/

theorem lift_rounds {α : Type}
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.game α}
    {n : ℕ} (rounds : prover.Rounds n) : (A.lift prover).Rounds n :=
  A.liftFrom_rounds rounds _ _

theorem lift_asks {α : Type}
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.game α}
    {m n : ℕ} (asks : prover.Asks m) (rounds : prover.Rounds n) :
    (A.lift prover).Asks (m + 2 * (n + 1)) :=
  A.liftFrom_asks asks rounds _ _

/-- **The lift's experiment is a run with legal positions, on every oracle.** `har` says that
a digest fits the rate and `hary` that a node of the accumulators' tree has a child. -/
theorem lift_restores {α : Type} (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.game α}
    {n : ℕ} (rounds : prover.Rounds n) :
    Restores O' Prod.snd A.loggedGame A.LogLegal [] n [] ((A.lift prover).erase []) :=
  Restorer.restores (A.lift_rounds rounds) [] [] (A.liftFrom_legalOn har hary O' prover [] _
    fun _ _ recorded => by cases recorded)

/-- **The lift is accepted at least as often as the prover, with the same two tables and the
same drawn elements**, on every oracle: `liftFrom_le` from no query. -/
theorem lift_le {α : Type} (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    (W : α → R.CloseTranscript Ds E → SpotCoins Ds → Prop)
    (prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.game α) :
    prob O' (prover.erase [])
        (fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins) ≤
      prob O' ((A.lift prover).erase [])
        fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins :=
  A.liftFrom_le O' W prover [] _ [] [] fun _ member => by cases member

/-- **What the lift preserves.** For every state-restoration prover of the game with `n`
restorations and at most `m` queries, with no list and no condition on its positions, the
lift is a prover of the game whose first message carries a list, and:

* it has `n` restorations;
* it asks at most `m + 2 · (n + 1)` queries: one for each accumulator's root of an opening,
  before a first message with that opening is first named;
* on every oracle its experiment is a run of the state-restoration experiment whose named
  positions are `LogLegal`: each first message carries queries the lift has asked, on which
  each accumulator's root of the opening is fixed;
* on every oracle, for every property `W` of the output and of a transcript's two tables and
  drawn elements, its result is an accepted transcript with `W` at least as often as the
  prover's result is.

Not preserved: the queries, which gain the root queries, and the declared word, which is the
one read from the list. `har` says that a digest fits the rate and `hary` that a node of the
accumulators' tree has a child. -/
theorem lift_preserves {α : Type} (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) A.game α}
    {m n : ℕ} (asks : prover.Asks m) (rounds : prover.Rounds n) :
    (A.lift prover).Rounds n ∧ (A.lift prover).Asks (m + 2 * (n + 1)) ∧
      ((A.lift prover).erase []).QueryBound (m + 2 * (n + 1)) ∧
      ∀ O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp,
        Restores O' Prod.snd A.loggedGame A.LogLegal [] n [] ((A.lift prover).erase []) ∧
        ∀ W : α → R.CloseTranscript Ds E → SpotCoins Ds → Prop,
          prob O' (prover.erase [])
              (fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins) ≤
            prob O' ((A.lift prover).erase [])
              fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins :=
  ⟨A.lift_rounds rounds, A.lift_asks asks rounds,
    Restorer.asks_erase (A.lift_asks asks rounds) [],
    fun O' => ⟨A.lift_restores har hary O' rounds, fun W => A.lift_le O' W prover⟩⟩
