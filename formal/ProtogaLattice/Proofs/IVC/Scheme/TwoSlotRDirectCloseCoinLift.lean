import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinLogged
import ProtogaLattice.Proofs.Compression.Game.NamedRestoration
import ProtogaLattice.Proofs.Accumulation.Hash.SpotDecider.RootTouch

/-!
# Every prover of the game with drawn positions lifts to a run with legal positions

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 10.

`DirectCloseCoin.restores_anchored` covers a run of the game whose first message carries a
list of queries (`DirectCloseCoin.withLog`), with positions that are `LogLegal`: the list was
asked, and each accumulator's root is fixed on it. Here that class is reached from every
state-restoration prover of the game without the list. Nothing is asked of the prover.

The lift (`DirectCloseCoin.lift`) acts on a prover with its positions as data
(`Game.Restorer`). It asks the prover's queries and names the prover's positions. Before it
names a position whose first message has an opening that it has not named before, it asks one
forward query for each accumulator's root of the opening (`rootTouches`,
`CompiledStep.touch`), and records the queries asked so far for that opening. Each first
message then carries the list recorded for its opening. The list is recorded once for an
opening and reused, because the game's draws are answered at nodes compared as values, and the
word read from the list is inside the node.

* `DirectFresh.sharedGame_free`, `DirectCloseCoin.afterSpot_free`,
  `DirectCloseCoin.afterFirst_opens`: **no node below a positions' draw is a positions'
  draw.** The game after a first message opens with a draw, a draw, a move of the prover and
  three draws, and no draw below the positions does. It holds for every setup.
* `DirectCloseCoin.reword`, `withLog_afterSpot`: the game with the list is, below the
  positions, the game without it with the declared word replaced by the word read from the
  list.
* `DirectCloseCoin.rootTouches`, `rootTouches_fixed`: the queries that fix the roots of an
  opening, at most two.
* `DirectCloseCoin.liftPos`, `DirectCloseCoin.lift`: **the lift.**
* `DirectCloseCoin.lift_rounds`, `lift_asks`, `lift_restores`, `lift_le`,
  `lift_preserves`: **what the lift keeps.** The restorations; at most `2 · (restorations +
  1)` more queries; on every oracle the lift's experiment is a run with `LogLegal` positions;
  and its result is an accepted transcript with any property of the prover's output, the two
  tables and the drawn elements at least as often as the prover's is.

What the lift does not keep. The lift's queries are the prover's with the root queries
inserted, so an event that reads the queries is not the same event of the lift. The declared
word of the lift's transcript is the word read from its list, not the prover's.

Why the list is recorded for an opening and not for a first message. The positions' draw of
two first messages can be the same node of the game, and a draw answered at one is then
answered at the other. The lift records one list for both. Wherever a transcript is accepted
below them they have the same opening, so the one list has both roots fixed.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

section Shape

variable {E : Type} [Field E] [Fintype E] [DecidableEq E]

theorem not_opens_draw_codedSumcheck {β : Type} {d : ℕ} (codec : RoundCodec E d)
    (round : List E → E[X]) (s : List Bool) (K : List E × E → Game β)
    (closed : ∀ res, ¬ Opens (true :: s) (K res)) (rounds : ℕ) (point : List E) (claim : E) :
    ¬ Opens (true :: s) (Game.bind (codedSumcheck codec round rounds point claim) K) := by
  cases rounds with
  | zero => exact closed _
  | succ rounds => exact id

theorem free_codedSumcheck_bind {β : Type} {d : ℕ} (codec : RoundCodec E d)
    (round : List E → E[X]) (s : List Bool) (K : List E × E → Game β)
    (free : ∀ res, (K res).Free (Opens (true :: true :: s)))
    (closed : ∀ res, ¬ Opens (true :: s) (K res)) :
    ∀ (rounds : ℕ) (point : List E) (claim : E),
      (Game.bind (codedSumcheck codec round rounds point claim) K).Free
        (Opens (true :: true :: s)) := by
  intro rounds
  induction rounds with
  | zero => exact fun point claim => free _
  | succ rounds ih =>
      intro point claim m
      exact ⟨fun ⟨c, opens⟩ => not_opens_draw_codedSumcheck codec round s K closed _ _ _ opens,
        fun c => ih _ _⟩

theorem not_opens_recv_codedSumcheck {β : Type} {d : ℕ} (codec : RoundCodec E d)
    (round : List E → E[X]) (s : List Bool) (K : List E × E → Game β)
    (ended : ∀ res, ¬ Opens (false :: true :: true :: s) (K res))
    (closed : ∀ res, ¬ Opens (true :: s) (K res)) (rounds : ℕ) (point : List E) (claim : E) :
    ¬ Opens (false :: true :: true :: s)
      (Game.bind (codedSumcheck codec round rounds point claim) K) := by
  cases rounds with
  | zero => exact ended _
  | succ rounds =>
      rintro ⟨m, c, opens⟩
      exact not_opens_draw_codedSumcheck codec round s K closed _ _ _ opens

theorem compactMainGame_not_opens (wVars k eCount : ℕ) (W : ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) :
    ¬ Opens [true, true, true] (compactMainGame wVars k eCount W G v) := by
  rintro ⟨ω, μ, opens⟩
  exact not_opens_draw_codedSumcheck _ _ _ _ (fun _ => id) _ _ _ opens

/-- No draw of the scalar main sum-check opens as the game after a first message does. -/
theorem compactMainGame_free (wVars k eCount : ℕ) (W : ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) :
    (compactMainGame wVars k eCount W G v).Free
      (Opens [true, true, false, true, true, true]) := by
  refine ⟨?_, fun ω => ⟨?_, fun μ => ?_⟩⟩
  · rintro ⟨ω, μ, opens⟩
    exact not_opens_recv_codedSumcheck _ _ _ _ (fun _ => id) (fun _ => id) _ _ _ opens
  · rintro ⟨μ, opens⟩
    exact not_opens_draw_codedSumcheck _ _ _ _ (fun _ => id) _ _ _ opens
  · refine free_codedSumcheck_bind _ _ [false, true, true, true] _ (fun _ => ?_) (fun _ => ?_)
      _ _ _
    · trivial
    · exact id

variable {k eqs : ℕ} (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E) (W : ℕ → E)
  (w : ℕ)

/-- **No draw of the shared sum-check opens as the game after a first message does**: a draw,
a draw, a move of the prover, and three draws. -/
theorem sharedGame_free {D : ℕ} (codec : (Fin B.n → E) → RoundCodec E D) (S : SideClaim E)
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (Named : Type) [Nonempty Named] (named : Named → Fin k → Fin eqs → E) :
    (sharedGame B A W w codec S G finish Named named).Free
      (Opens [true, true, false, true, true, true]) := by
  have named_closed : ∀ (α : Fin B.n → E) (γ β mix : E) (res : List E × E),
      ¬ Opens [false, true, true, true] (Game.recv Named fun m =>
        if res.2 = terminal B (α, γ, β, res.1, res.2) (named m) + mix * finish res.1 (named m)
        then compactMainGame w k eqs W (G res.1) (named m) else Game.pure false) := by
    rintro α γ β mix res ⟨m, opens⟩
    beta_reduce at opens
    split_ifs at opens
    · exact compactMainGame_not_opens _ _ _ _ _ _ opens
    · exact opens
  refine ⟨?_, fun α => ⟨?_, fun γ => ⟨?_, fun β => ⟨?_, fun mix => ?_⟩⟩⟩⟩
  · rintro ⟨α, γ, ⟨⟩⟩
  · rintro ⟨γ, β, ⟨⟩⟩
  · rintro ⟨β, mix, opens⟩
    exact not_opens_recv_codedSumcheck _ _ _ _ (named_closed α γ β mix) (fun _ => id) _ _ _ opens
  · rintro ⟨mix, opens⟩
    exact not_opens_draw_codedSumcheck _ _ _ _ (fun _ => id) _ _ _ opens
  · refine free_codedSumcheck_bind _ _ [false, true, true, true] _ (fun res => ?_)
      (fun _ => ?_) _ _ _
    · intro m
      beta_reduce
      split_ifs
      · exact compactMainGame_free _ _ _ _ _ _
      · trivial
    · exact id

/-- The shared sum-check opens with a draw whose every next move is a draw. -/
theorem sharedGame_not_opens {D : ℕ} (codec : (Fin B.n → E) → RoundCodec E D) (S : SideClaim E)
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (Named : Type) [Nonempty Named] (named : Named → Fin k → Fin eqs → E) (s : List Bool) :
    ¬ Opens (true :: false :: s) (sharedGame B A W w codec S G finish Named named) := by
  rintro ⟨α, ⟨⟩⟩

/-- The shared sum-check does not open with a move of the prover. -/
theorem sharedGame_not_opens_move {D : ℕ} (codec : (Fin B.n → E) → RoundCodec E D)
    (S : SideClaim E) (G : List E → Fin k → Fin eqs → ℕ → E)
    (finish : List E → (Fin k → Fin eqs → E) → E) (Named : Type) [Nonempty Named]
    (named : Named → Fin k → Fin eqs → E) (s : List Bool) :
    ¬ Opens (false :: s) (sharedGame B A W w codec S G finish Named named) :=
  id

end Shape

end ProtogaLattice.Exec.IVC.DirectFresh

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
  (S : R.DirectCloseCoin Ds Shown O E Paths)

/-- The game after the first message `f`: the draw of the positions. -/
noncomputable def afterFirst (f : S.First) : Game (Option (R.CoinTranscript Ds E)) :=
  Pos.node S.game (some ⟨some f, none⟩)

/-- The game after the first message `f` and the drawn elements `x`. -/
noncomputable def afterSpot (f : S.First) (x : SpotCoins Ds) :
    Game (Option (R.CoinTranscript Ds E)) :=
  Pos.node S.game (some ⟨some f, some ⟨x, none⟩⟩)

theorem afterFirst_eq (f : S.First) :
    S.afterFirst f = .draw (SpotCoins Ds) (S.spotExceptions f) (S.afterSpot f) := rfl

/-- Every end after a first message has that message's opening, and a main message. -/
theorem afterSpot_ends (f : S.First) (x : SpotCoins Ds) :
    (S.afterSpot f x).Ends fun b => ∀ T, b = some T →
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
three draws: the positions, the point, the main message, the batching challenge, the mixing
challenge and the first challenge of the shared sum-check. -/
theorem afterFirst_opens (f : S.First) (m : S.Main) :
    Opens [true, true, false, true, true, true] (S.afterFirst f) :=
  ⟨Classical.arbitrary _, Classical.arbitrary _, some m, Classical.arbitrary _,
    Classical.arbitrary _, Classical.arbitrary _, trivial⟩

/-- **No draw after the positions opens as the game after a first message does.** So no node
below the positions' draw is the node of a positions' draw. -/
theorem afterSpot_free (f : S.First) (x : SpotCoins Ds) :
    (S.afterSpot f x).Free (Opens [true, true, false, true, true, true]) := by
  refine ⟨?_, fun point => ?_⟩
  · rintro ⟨point, ⟨⟩⟩
  rintro (_ | m)
  · trivial
  refine ⟨?_, fun batch => ?_⟩
  · rintro ⟨batch, opens⟩
    rw [opens_bind _ _ _ fun ok => ⟨_, rfl⟩] at opens
    obtain ⟨ζ, opens⟩ := opens
    exact sharedGame_not_opens_move _ _ _ _ _ _ _ _ _ _ _ opens
  · rw [free_bind _ _ _ fun ok => ⟨_, rfl⟩]
    refine ⟨?_, fun ζ => sharedGame_free _ _ _ _ _ _ _ _ _ _⟩
    rintro ⟨ζ, opens⟩
    exact sharedGame_not_opens _ _ _ _ _ _ _ _ _ _ _ opens

/-! ## The word read from a list, in place of the declared word -/

/-- A result of the game with its declared word replaced by the word read from the list `L`
under each accumulator's root of its opening. -/
def reword (L : QueryLog q rt cp) :
    Option (R.CoinTranscript Ds E) → Option (R.CoinTranscript Ds E) :=
  Option.map fun T => ⟨T.close, T.coins, wordUnder T.close.opening L⟩

/-- **The game with the list, after a first message and the positions, is the game without
it with the declared word replaced** by the word read from the list. -/
theorem withLog_afterSpot (f : S.First) (L : QueryLog q rt cp) (x : SpotCoins Ds) :
    S.withLog.afterSpot (f, L) x = (S.afterSpot f x).map (reword L) := by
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
      rw [map_bind]
      refine congrArg _ (funext fun ok => ?_)
      cases ok <;> rfl

/-- The positions' bad set of the game with the list reads the first message through its
opening alone. -/
theorem withLog_afterFirst_congr {f f' : S.First} (L : QueryLog q rt cp)
    (opening : S.opening f = S.opening f') (below : S.afterSpot f = S.afterSpot f') :
    S.withLog.afterFirst (f, L) = S.withLog.afterFirst (f', L) := by
  have nexts : S.withLog.afterSpot (f, L) = S.withLog.afterSpot (f', L) :=
    funext fun x => (S.withLog_afterSpot f L x).trans
      ((congrArg (fun g => (g x).map (reword L)) below).trans (S.withLog_afterSpot f' L x).symm)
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
def firstMessage (p : Pos S.game) : Option S.First :=
  match p with
  | some ⟨some f, _⟩ => some f
  | _ => none

/-- The list that a first message carries in the lift: the one recorded for its opening, and
the empty list for an opening with none. -/
def listOf (lists : R.CloseOpening → Option (QueryLog q rt cp)) (f : S.First) :
    QueryLog q rt cp :=
  (lists (S.opening f)).getD []

/-- **The queries that fix the roots of an opening**: for each kind with an accumulator, the
forward query that reads its root as a child (`CompiledStep.touch`). At most two. -/
def rootTouches (o : R.CloseOpening) : List (PermQuery (Block (ZMod q) rt cp)) :=
  [CircuitKind.light, CircuitKind.refresh].filterMap fun kind =>
    (o.first kind).map fun a => (R.steps kind).touch a.1.root

omit [NeZero q] [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] in
theorem length_rootTouches (o : R.CloseOpening) :
    (rootTouches (rt := rt) o).length ≤ 2 :=
  List.length_filterMap_le _ _

/-- **The recorded lists are legal at the queries `pre`**: each is a prefix of `pre`, and each
accumulator's root of its opening is fixed on it. -/
def ListsFixed (lists : R.CloseOpening → Option (QueryLog q rt cp)) (pre : QueryLog q rt cp) :
    Prop :=
  ∀ o L, lists o = some L → L <+: pre ∧
    ∀ kind a, o.first kind = some a → (R.steps kind).RootFixed L a.1.root

open Classical in
/-- **Before a position is named**: if it has a first message whose opening has no recorded
list, ask the queries that fix the opening's roots and record the queries asked so far for
that opening. Otherwise ask nothing. -/
noncomputable def prepare {α : Type} (p : Pos S.game) (pre : QueryLog q rt cp)
    (lists : R.CloseOpening → Option (QueryLog q rt cp))
    (k : QueryLog q rt cp → (R.CloseOpening → Option (QueryLog q rt cp)) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.withLog.game α) :
    Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.withLog.game α :=
  match S.firstMessage p with
  | none => k pre lists
  | some f =>
    match lists (S.opening f) with
    | some _ => k pre lists
    | none => Restorer.ask (rootTouches (S.opening f)) pre fun pre' =>
        k pre' (Function.update lists (S.opening f) (some pre'))

/-- A position below a first message, in the game with the list. -/
noncomputable def liftBelow (f : S.First) (L : QueryLog q rt cp) :
    Pos (S.afterFirst f) → Pos (S.withLog.afterFirst (f, L))
  | none => none
  | some ⟨x, p⟩ => some ⟨x, Pos.mapTo (S.withLog_afterSpot f L x) p⟩

/-- **A position of the game, in the game with the list**: the same moves, with the first
message carrying the list recorded for its opening. -/
noncomputable def liftPos (lists : R.CloseOpening → Option (QueryLog q rt cp)) :
    Pos S.game → Pos S.withLog.game
  | none => none
  | some ⟨none, _⟩ => some ⟨none, ()⟩
  | some ⟨some f, p⟩ => some ⟨some (f, S.listOf lists f), S.liftBelow f (S.listOf lists f) p⟩

/-- One restoration at the lifted position, continuing as `next` on the coins drawn. -/
noncomputable def liftRestore {α : Type} (lists : R.CloseOpening → Option (QueryLog q rt cp)) :
    (p : Pos S.game) → ((Pos.node S.game p).Drawn →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.withLog.game α) →
    Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.withLog.game α
  | none, next => .restore none next
  | some ⟨none, _⟩, next => .restore (some ⟨none, ()⟩) next
  | some ⟨some f, none⟩, next => .restore (some ⟨some (f, S.listOf lists f), none⟩) next
  | some ⟨some f, some ⟨x, p⟩⟩, next =>
      .restore (some ⟨some (f, S.listOf lists f),
          some ⟨x, Pos.mapTo (S.withLog_afterSpot f (S.listOf lists f) x) p⟩⟩)
        fun c => next (Drawn.back (S.withLog_afterSpot f (S.listOf lists f) x) p c)

/-- **The lift of a prover from the queries `pre` and the recorded lists.** It asks the
prover's queries. Before each position it names, it asks the queries that fix the roots of a
first message's opening that has no list yet, and records the queries asked so far for that
opening. It names the prover's positions, each first message with the list of its opening. -/
noncomputable def liftFrom {α : Type} :
    Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α →
    QueryLog q rt cp → (R.CloseOpening → Option (QueryLog q rt cp)) →
    Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.withLog.game α
  | .query t k, pre, lists => .query t fun u => liftFrom (k u) (pre ++ [(t, u)]) lists
  | .restore p next, pre, lists => S.prepare p pre lists fun pre' lists' =>
      S.liftRestore lists' p fun c => liftFrom (next c) pre' lists'
  | .name p a, pre, lists => S.prepare p pre lists fun _ lists' => .name (S.liftPos lists' p) a

/-- **The lift of a state-restoration prover of the game to the game whose first message
carries a list of queries.** No list is asked of the prover: each first message carries the
queries that the lifted prover had asked when a first message with that opening was first
named, after the queries that fix the opening's roots. -/
noncomputable def lift {α : Type}
    (prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α) :
    Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.withLog.game α :=
  S.liftFrom prover [] fun _ => none

/-! ## What the lift keeps -/

open Classical in
theorem prepare_cases {α : Type} (p : Pos S.game) (pre : QueryLog q rt cp)
    (lists : R.CloseOpening → Option (QueryLog q rt cp))
    (k : QueryLog q rt cp → (R.CloseOpening → Option (QueryLog q rt cp)) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.withLog.game α) :
    (S.prepare p pre lists k = k pre lists ∧
        ∀ f, S.firstMessage p = some f → ∃ L, lists (S.opening f) = some L) ∨
      ∃ f, S.firstMessage p = some f ∧ lists (S.opening f) = none ∧
        S.prepare p pre lists k = Restorer.ask (rootTouches (S.opening f)) pre fun pre' =>
          k pre' (Function.update lists (S.opening f) (some pre')) := by
  unfold prepare
  rcases hf : S.firstMessage p with _ | f
  · exact Or.inl ⟨rfl, fun f h => by cases h⟩
  · rcases hl : lists (S.opening f) with _ | L
    · exact Or.inr ⟨f, rfl, hl, by simp only [hl]⟩
    · refine Or.inl ⟨by simp only [hl], fun f' h => ?_⟩
      obtain rfl := Option.some.inj h
      exact ⟨L, hl⟩

theorem prepare_rounds {α : Type} (p : Pos S.game) (pre : QueryLog q rt cp)
    (lists : R.CloseOpening → Option (QueryLog q rt cp))
    {k : QueryLog q rt cp → (R.CloseOpening → Option (QueryLog q rt cp)) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.withLog.game α}
    {n : ℕ} (each : ∀ pre' lists', (k pre' lists').Rounds n) :
    (S.prepare p pre lists k).Rounds n := by
  rcases S.prepare_cases p pre lists k with ⟨eq, _⟩ | ⟨f, _, _, eq⟩
  · rw [eq]
    exact each _ _
  · rw [eq]
    exact Restorer.rounds_ask _ (fun _ => each _ _) _

theorem prepare_asks {α : Type} (p : Pos S.game) (pre : QueryLog q rt cp)
    (lists : R.CloseOpening → Option (QueryLog q rt cp))
    {k : QueryLog q rt cp → (R.CloseOpening → Option (QueryLog q rt cp)) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.withLog.game α}
    {n : ℕ} (each : ∀ pre' lists', (k pre' lists').Asks n) :
    (S.prepare p pre lists k).Asks (n + 2) := by
  rcases S.prepare_cases p pre lists k with ⟨eq, _⟩ | ⟨f, _, _, eq⟩
  · rw [eq]
    exact (each _ _).mono (by omega)
  · rw [eq]
    exact (Restorer.asks_ask _ (fun _ => each _ _) _).mono
      (Nat.add_le_add_left (length_rootTouches _) _)

omit [NeZero q] [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] in
/-- **After the queries that fix an opening's roots, each root is fixed.** `har` says that a
digest fits the rate and `hary` that a node of the accumulators' tree has a child. -/
theorem rootTouches_fixed (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp) (pre : QueryLog q rt cp)
    (o : R.CloseOpening) (kind : CircuitKind)
    (a : R.Acc kind × (Fin (2 ^ ℓz) → K) × (Fin (2 ^ ℓz) → K)) (present : o.first kind = some a) :
    (R.steps kind).RootFixed (pre ++ (rootTouches o).map fun t => (t, O' t)) a.1.root := by
  have member : (R.steps kind).touch a.1.root ∈ rootTouches (rt := rt) o :=
    List.mem_filterMap.mpr ⟨kind, by cases kind <;> simp, by rw [present]; rfl⟩
  obtain ⟨before, after, split⟩ := List.append_of_mem member
  rw [split, List.map_append, List.map_cons, ← List.append_assoc,
    ← List.singleton_append, ← List.append_assoc]
  exact ((R.steps kind).rootFixed_touch (har kind) (hary kind) a.1.root _ _).append _

theorem firstOf_liftPos (lists : R.CloseOpening → Option (QueryLog q rt cp)) (p : Pos S.game) :
    S.firstOf (S.liftPos lists p) = (S.firstMessage p).map fun f => (f, S.listOf lists f) := by
  match p with
  | none => rfl
  | some ⟨none, _⟩ => rfl
  | some ⟨some f, _⟩ => rfl

/-- **A lifted position is legal** when the recorded lists are, and the position's first
message has one. -/
theorem logLegal_liftPos {lists : R.CloseOpening → Option (QueryLog q rt cp)}
    {pre : QueryLog q rt cp} (fixed : ListsFixed lists pre) (p : Pos S.game)
    (assigned : ∀ f, S.firstMessage p = some f → ∃ L, lists (S.opening f) = some L) :
    S.LogLegal pre (S.liftPos lists p) := by
  intro f L first
  rw [firstOf_liftPos] at first
  rcases hf : S.firstMessage p with _ | f₀
  · rw [hf] at first
    cases first
  · rw [hf] at first
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj first)
    obtain ⟨L, hL⟩ := assigned f₀ hf
    have listed : S.listOf lists f₀ = L := by simp [listOf, hL]
    rw [listed]
    exact fixed _ _ hL

theorem liftRestore_rounds {α : Type} (lists : R.CloseOpening → Option (QueryLog q rt cp))
    (p : Pos S.game) {next : (Pos.node S.game p).Drawn →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.withLog.game α}
    {n : ℕ} (each : ∀ c, (next c).Rounds n) : (S.liftRestore lists p next).Rounds (n + 1) := by
  match p, next, each with
  | none, next, each => exact .restore fun c => each c
  | some ⟨none, _⟩, next, each => exact .restore fun c => each c
  | some ⟨some f, none⟩, next, each => exact .restore fun c => each c
  | some ⟨some f, some ⟨x, p⟩⟩, next, each => exact .restore fun c => each _

theorem liftRestore_asks {α : Type} (lists : R.CloseOpening → Option (QueryLog q rt cp))
    (p : Pos S.game) {next : (Pos.node S.game p).Drawn →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.withLog.game α}
    {n : ℕ} (each : ∀ c, (next c).Asks n) : (S.liftRestore lists p next).Asks n := by
  match p, next, each with
  | none, next, each => exact .restore fun c => each c
  | some ⟨none, _⟩, next, each => exact .restore fun c => each c
  | some ⟨some f, none⟩, next, each => exact .restore fun c => each c
  | some ⟨some f, some ⟨x, p⟩⟩, next, each => exact .restore fun c => each _

theorem liftRestore_legalOn {α : Type}
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    (lists : R.CloseOpening → Option (QueryLog q rt cp)) (pre : QueryLog q rt cp)
    (p : Pos S.game) {next : (Pos.node S.game p).Drawn →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.withLog.game α}
    (legal : S.LogLegal pre (S.liftPos lists p))
    (each : ∀ c, (next c).LegalOn O' S.LogLegal pre) :
    (S.liftRestore lists p next).LegalOn O' S.LogLegal pre := by
  match p, next, legal, each with
  | none, next, legal, each => exact ⟨legal, fun c => each c⟩
  | some ⟨none, _⟩, next, legal, each => exact ⟨legal, fun c => each c⟩
  | some ⟨some f, none⟩, next, legal, each => exact ⟨legal, fun c => each c⟩
  | some ⟨some f, some ⟨x, p⟩⟩, next, legal, each => exact ⟨legal, fun c => each _⟩

/-- **The lift has the prover's restorations.** -/
theorem liftFrom_rounds {α : Type}
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    {n : ℕ} (rounds : prover.Rounds n) :
    ∀ (pre : QueryLog q rt cp) (lists : R.CloseOpening → Option (QueryLog q rt cp)),
      (S.liftFrom prover pre lists).Rounds n := by
  induction rounds with
  | query h ih => exact fun pre lists => .query fun u => ih u _ _
  | restore h ih =>
      exact fun pre lists => S.prepare_rounds _ _ _ fun pre' lists' =>
        S.liftRestore_rounds _ _ fun c => ih c _ _
  | name p a => exact fun pre lists => S.prepare_rounds _ _ _ fun _ _ => .name _ _

/-- **The lift asks at most two queries more for each position named**: with `n`
restorations, `2 · (n + 1)` more than the prover. -/
theorem liftFrom_asks {α : Type}
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    {m : ℕ} (asks : prover.Asks m) :
    ∀ {n : ℕ}, prover.Rounds n → ∀ (pre : QueryLog q rt cp)
      (lists : R.CloseOpening → Option (QueryLog q rt cp)),
      (S.liftFrom prover pre lists).Asks (m + 2 * (n + 1)) := by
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
          exact (S.prepare_asks _ _ _ fun pre' lists' =>
            S.liftRestore_asks _ _ fun c => ih c (each c) _ _).mono (by omega)
  | name p a m =>
      intro n rounds pre lists
      cases rounds with
      | name =>
          exact (S.prepare_asks _ _ _ fun _ _ => Restorer.Asks.name _ _ m).mono (by omega)

open Classical in
theorem prepare_legalOn {α : Type} (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp) (p : Pos S.game)
    {pre : QueryLog q rt cp} {lists : R.CloseOpening → Option (QueryLog q rt cp)}
    {k : QueryLog q rt cp → (R.CloseOpening → Option (QueryLog q rt cp)) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.withLog.game α}
    (fixed : ListsFixed lists pre)
    (each : ∀ pre' lists', ListsFixed lists' pre' →
      (∀ f, S.firstMessage p = some f → ∃ L, lists' (S.opening f) = some L) →
      (k pre' lists').LegalOn O' S.LogLegal pre') :
    (S.prepare p pre lists k).LegalOn O' S.LogLegal pre := by
  rcases S.prepare_cases p pre lists k with ⟨eq, assigned⟩ | ⟨f, first, absent, eq⟩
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
    (prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α) :
    ∀ (pre : QueryLog q rt cp) (lists : R.CloseOpening → Option (QueryLog q rt cp)),
      ListsFixed lists pre → (S.liftFrom prover pre lists).LegalOn O' S.LogLegal pre := by
  induction prover with
  | query t k ih =>
      exact fun pre lists fixed => ih (O' t) _ _ fun o L recorded =>
        ⟨(fixed o L recorded).1.trans (List.prefix_append _ _), (fixed o L recorded).2⟩
  | restore p next ih =>
      exact fun pre lists fixed => S.prepare_legalOn har hary O' p fixed
        fun pre' lists' fixed' assigned => S.liftRestore_legalOn O' lists' pre' p
          (S.logLegal_liftPos fixed' p assigned) fun c => ih c _ _ fixed'
  | name p a =>
      exact fun pre lists fixed => S.prepare_legalOn har hary O' p fixed
        fun pre' lists' fixed' assigned => S.logLegal_liftPos fixed' p assigned

/-! ## The same accepted transcripts -/

/-- **The answered draws of the lift are those of the prover**, in the game with the list.
Each draw `log` answered is the positions' draw of a first message whose draw with the
recorded list is answered in `log'`, or a draw below the positions of a first message whose
relabelling by the recorded list is answered in `log'`. -/
def Corresponds (lists : R.CloseOpening → Option (QueryLog q rt cp))
    (log log' : Log (Option (R.CoinTranscript Ds E))) : Prop :=
  ∀ e ∈ log,
    (∃ f x L, lists (S.opening f) = some L ∧ e = (S.afterFirst f, S.afterSpot f x) ∧
      (S.withLog.afterFirst (f, L), S.withLog.afterSpot (f, L) x) ∈ log') ∨
    (¬ Opens [true, true, false, true, true, true] e.1 ∧
      ∃ f L, lists (S.opening f) = some L ∧
        e.1.Ends (fun b => ∀ T, b = some T →
          T.close.opening = S.opening f ∧ Nonempty S.Main) ∧
        (e.1.map (reword L), e.2.map (reword L)) ∈ log')

variable {S}

theorem Corresponds.grow {lists lists' : R.CloseOpening → Option (QueryLog q rt cp)}
    {log log' : Log (Option (R.CoinTranscript Ds E))} (corr : S.Corresponds lists log log')
    (grows : ∀ o L, lists o = some L → lists' o = some L) : S.Corresponds lists' log log' := by
  intro e member
  rcases corr e member with ⟨f, x, L, recorded, entry, answered⟩ |
    ⟨closed, f, L, recorded, ends, answered⟩
  · exact Or.inl ⟨f, x, L, grows _ _ recorded, entry, answered⟩
  · exact Or.inr ⟨closed, f, L, grows _ _ recorded, ends, answered⟩

theorem Corresponds.cons {lists : R.CloseOpening → Option (QueryLog q rt cp)}
    {log log' : Log (Option (R.CoinTranscript Ds E))} (corr : S.Corresponds lists log log')
    (e e' : Game (Option (R.CoinTranscript Ds E)) × Game (Option (R.CoinTranscript Ds E)))
    (new : S.Corresponds lists [e] [e']) : S.Corresponds lists (e :: log) (e' :: log') := by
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

variable (S)

/-- **A path that the prover's answered draws count, and that ends in an accepted transcript,
is counted at the lifted position in the game with the list**, and ends in a transcript with
the same two tables and the same drawn elements. -/
theorem walk_liftPos {lists : R.CloseOpening → Option (QueryLog q rt cp)}
    {log log' : Log (Option (R.CoinTranscript Ds E))} (corr : S.Corresponds lists log log')
    (p : Pos S.game)
    (assigned : ∀ f, S.firstMessage p = some f → ∃ L, lists (S.opening f) = some L)
    (T : R.CoinTranscript Ds E) (walked : walk log S.game p = some (some T)) :
    ∃ T' : R.CoinTranscript Ds E, walk log' S.withLog.game (S.liftPos lists p) = some (some T') ∧
      T'.close = T.close ∧ T'.coins = T.coins := by
  classical
  match p with
  | none => simp [game, walk] at walked
  | some ⟨none, p'⟩ =>
      have this : walk log (Game.pure none) p' = some (some T) := walked
      simp [walk] at this
  | some ⟨some f, none⟩ =>
      have this : walk log (Game.draw (SpotCoins Ds) (S.spotExceptions f) (S.afterSpot f)) none =
          some (some T) := walked
      simp [walk] at this
  | some ⟨some f, some ⟨x, p'⟩⟩ =>
      have walked' : (if (S.afterFirst f, S.afterSpot f x) ∈ log then
          walk log (S.afterSpot f x) p' else none) = some (some T) := walked
      split_ifs at walked' with logged
      obtain ⟨L, recorded⟩ := assigned f rfl
      obtain rfl : S.listOf lists f = L := by simp [listOf, recorded]
      obtain ⟨opening, ⟨m⟩⟩ := walk_ends (S.afterSpot f x) p' _ (S.afterSpot_ends f x) walked' T rfl
      have top : (S.withLog.afterFirst (f, S.listOf lists f),
          S.withLog.afterSpot (f, S.listOf lists f) x) ∈ log' := by
        rcases corr _ logged with ⟨f₁, x₁, L₁, recorded₁, entry, answered⟩ | ⟨closed, _⟩
        · obtain ⟨first, spot⟩ := Prod.mk.inj entry
          have ends₁ := S.afterSpot_ends f₁ x₁
          rw [← spot] at ends₁
          have same : S.opening f₁ = S.opening f :=
            (walk_ends (S.afterSpot f x) p' _ ends₁ walked' T rfl).1.symm.trans opening
          have lists_eq : L₁ = S.listOf lists f := by
            rw [same] at recorded₁
            exact Option.some.inj (recorded₁.symm.trans recorded)
          subst lists_eq
          have below : S.afterSpot f₁ = S.afterSpot f := by
            rw [afterFirst_eq, afterFirst_eq] at first
            simp only [Game.draw.injEq, heq_eq_eq, true_and] at first
            exact first.2.symm
          rw [S.withLog_afterFirst_congr _ same below, S.withLog_afterSpot, ← spot,
            ← S.withLog_afterSpot] at answered
          exact answered
        · exact absurd (S.afterFirst_opens f m) closed
      have deep := walk_map (h := reword (S.listOf lists f)) (log := log) (log' := log')
        (Special := fun n => ∃ f₁, n = S.afterFirst f₁)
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
        (S.afterSpot f x)
        ((S.afterSpot_free f x).mono fun n special => by
          obtain ⟨f₁, rfl⟩ := special
          exact S.afterFirst_opens f₁ m)
        p' (some T) ⟨T, rfl, opening⟩ walked'
      refine ⟨⟨T.close, T.coins, wordUnder T.close.opening (S.listOf lists f)⟩, ?_, rfl, rfl⟩
      show (if (S.withLog.afterFirst (f, S.listOf lists f),
          S.withLog.afterSpot (f, S.listOf lists f) x) ∈ log' then
          walk log' (S.withLog.afterSpot (f, S.listOf lists f) x)
            (Pos.mapTo (S.withLog_afterSpot f (S.listOf lists f) x) p') else none) = _
      rw [ite_eq_left_of_eq_true _ _ (eq_true top)]
      exact (walk_mapTo (S.withLog_afterSpot f (S.listOf lists f) x) log' p').trans deep

/-- **One restoration of the prover and of the lift.** If each continuation of the lift does
at least as well as the prover's on answered draws that correspond, so does the restoration:
the draws that it answers correspond. -/
theorem liftRestore_le {α : Type}
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    {lists : R.CloseOpening → Option (QueryLog q rt cp)}
    {log log' : Log (Option (R.CoinTranscript Ds E))} (corr : S.Corresponds lists log log')
    (p : Pos S.game)
    (assigned : ∀ f, S.firstMessage p = some f → ∃ L, lists (S.opening f) = some L)
    (A : (Pos.node S.game p).Drawn →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α)
    (B : (Pos.node S.game p).Drawn →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.withLog.game α)
    {Ev Ev' : QueryLog q rt cp → α × Option (Option (R.CoinTranscript Ds E)) → Prop}
    (each : ∀ c log₂, S.Corresponds lists (Drawn.log (Pos.node S.game p) c log) log₂ →
      prob O' ((A c).erase (Drawn.log (Pos.node S.game p) c log)) Ev ≤
        prob O' ((B c).erase log₂) Ev') :
    prob O' ((Restorer.restore p A).erase log) Ev ≤
      prob O' ((S.liftRestore lists p B).erase log') Ev' := by
  match p, assigned, A, B, each with
  | none, assigned, A, B, each => exact each () log' corr
  | some ⟨none, _⟩, assigned, A, B, each => exact each () log' corr
  | some ⟨some f, none⟩, assigned, A, B, each =>
      obtain ⟨L, recorded⟩ := assigned f rfl
      have listed : S.listOf lists f = L := by simp [listOf, recorded]
      refine Finset.expect_le_expect fun x _ => each x _ (corr.cons _ _ fun e member => ?_)
      obtain rfl := List.mem_singleton.mp member
      exact Or.inl ⟨f, x, L, recorded, rfl, by rw [listed]; exact List.mem_singleton_self _⟩
  | some ⟨some f, some ⟨x, p'⟩⟩, assigned, A, B, each =>
      obtain ⟨L, recorded⟩ := assigned f rfl
      obtain rfl : S.listOf lists f = L := by simp [listOf, recorded]
      refine Drawn.prob_into_back O' (S.withLog_afterSpot f (S.listOf lists f) x) p' _ _
        fun c => each _ _ ?_
      show S.Corresponds lists
        (Drawn.log (Pos.node (S.afterSpot f x) p')
          (Drawn.back (S.withLog_afterSpot f (S.listOf lists f) x) p' c) log)
        (Drawn.log (Pos.node (S.withLog.afterSpot (f, S.listOf lists f) x)
          (Pos.mapTo (S.withLog_afterSpot f (S.listOf lists f) x) p')) c log')
      rcases Drawn.log_back (S.withLog_afterSpot f (S.listOf lists f) x) log log' p' c with
        ⟨same, same'⟩ | ⟨child, new, new', C, _, _, bad, next, node⟩
      · rw [same, same']
        exact corr
      · rw [new, new']
        refine corr.cons _ _ fun e member => ?_
        obtain rfl := List.mem_singleton.mp member
        have free := (S.afterSpot_free f x).node p'
        rw [node] at free
        refine Or.inr ⟨by rw [node]; exact free.1, f, _, recorded,
          (S.afterSpot_ends f x).node p', List.mem_singleton_self _⟩

open Classical in
theorem prepare_prob {α : Type} (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    (p : Pos S.game) (pre : QueryLog q rt cp)
    (lists : R.CloseOpening → Option (QueryLog q rt cp))
    (k : QueryLog q rt cp → (R.CloseOpening → Option (QueryLog q rt cp)) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.withLog.game α)
    (log' : Log (Option (R.CoinTranscript Ds E)))
    (Ev : α × Option (Option (R.CoinTranscript Ds E)) → Prop) :
    ∃ pre' lists', (∀ o L, lists o = some L → lists' o = some L) ∧
      (∀ f, S.firstMessage p = some f → ∃ L, lists' (S.opening f) = some L) ∧
      prob O' ((S.prepare p pre lists k).erase log') (fun _ y => Ev y) =
        prob O' ((k pre' lists').erase log') fun _ y => Ev y := by
  rcases S.prepare_cases p pre lists k with ⟨eq, assigned⟩ | ⟨f, first, absent, eq⟩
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
    (prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α) :
    ∀ (pre : QueryLog q rt cp) (lists : R.CloseOpening → Option (QueryLog q rt cp))
      (log log' : Log (Option (R.CoinTranscript Ds E))), S.Corresponds lists log log' →
      prob O' (prover.erase log)
          (fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins) ≤
        prob O' ((S.liftFrom prover pre lists).erase log')
          fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins := by
  induction prover with
  | query t k ih => exact fun pre lists log log' corr => ih (O' t) _ _ _ _ corr
  | restore p next ih =>
      intro pre lists log log' corr
      obtain ⟨pre', lists', grows, assigned, eq⟩ := S.prepare_prob O' p pre lists
        (fun pre' lists' => S.liftRestore lists' p fun c => S.liftFrom (next c) pre' lists') log'
        fun y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins
      refine le_of_le_of_eq ?_ eq.symm
      exact S.liftRestore_le O' (corr.grow grows) p assigned next _
        fun c log₂ corr₂ => ih c _ _ _ _ corr₂
  | name p a =>
      intro pre lists log log' corr
      obtain ⟨pre', lists', grows, assigned, eq⟩ := S.prepare_prob O' p pre lists
        (fun _ lists' => Restorer.name (S.liftPos lists' p) a) log'
        fun y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins
      refine le_of_le_of_eq ?_ eq.symm
      refine Restorer.prob_done_le O' ?_
      rintro ⟨T, walked, holds⟩
      obtain ⟨T', walked', close, coins⟩ := S.walk_liftPos (corr.grow grows) p assigned T walked
      exact ⟨T', walked', by rw [close, coins]; exact holds⟩

/-! ## The lift from no query -/

theorem lift_rounds {α : Type}
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    {n : ℕ} (rounds : prover.Rounds n) : (S.lift prover).Rounds n :=
  S.liftFrom_rounds rounds _ _

theorem lift_asks {α : Type}
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    {m n : ℕ} (asks : prover.Asks m) (rounds : prover.Rounds n) :
    (S.lift prover).Asks (m + 2 * (n + 1)) :=
  S.liftFrom_asks asks rounds _ _

/-- **The lift's experiment is a run with legal positions, on every oracle.** `har` says that
a digest fits the rate and `hary` that a node of the accumulators' tree has a child. -/
theorem lift_restores {α : Type} (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    {n : ℕ} (rounds : prover.Rounds n) :
    Restores O' Prod.snd S.withLog.game S.LogLegal [] n [] ((S.lift prover).erase []) :=
  Restorer.restores (S.lift_rounds rounds) [] [] (S.liftFrom_legalOn har hary O' prover [] _
    fun _ _ recorded => by cases recorded)

/-- **The lift is accepted at least as often as the prover, with the same two tables and the
same drawn elements**, on every oracle: `liftFrom_le` from no query. -/
theorem lift_le {α : Type} (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    (W : α → R.CloseTranscript Ds E → SpotCoins Ds → Prop)
    (prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α) :
    prob O' (prover.erase [])
        (fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins) ≤
      prob O' ((S.lift prover).erase [])
        fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins :=
  S.liftFrom_le O' W prover [] _ [] [] fun _ member => by cases member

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
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    {m n : ℕ} (asks : prover.Asks m) (rounds : prover.Rounds n) :
    (S.lift prover).Rounds n ∧ (S.lift prover).Asks (m + 2 * (n + 1)) ∧
      ((S.lift prover).erase []).QueryBound (m + 2 * (n + 1)) ∧
      ∀ O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp,
        Restores O' Prod.snd S.withLog.game S.LogLegal [] n [] ((S.lift prover).erase []) ∧
        ∀ W : α → R.CloseTranscript Ds E → SpotCoins Ds → Prop,
          prob O' (prover.erase [])
              (fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins) ≤
            prob O' ((S.lift prover).erase [])
              fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins :=
  ⟨S.lift_rounds rounds, S.lift_asks asks rounds,
    Restorer.asks_erase (S.lift_asks asks rounds) [],
    fun O' => ⟨S.lift_restores har hary O' rounds, fun W => S.lift_le O' W prover⟩⟩

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
