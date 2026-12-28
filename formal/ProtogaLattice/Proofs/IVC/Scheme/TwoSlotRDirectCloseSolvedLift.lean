import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseShellLift
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolved
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinEvery

/-!
# Every prover of the game of a register with a reduced message lifts to a run with legal positions

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 19.

`Solved.restores_le_add_on` and `Solved.extraction_at_on` take a run with legal positions of
the register's game whose first message carries a list of queries. Here that class is reached
from every state-restoration prover of the register's game without the list, as
`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinLift` reaches it for the first register. The
argument of a register `Solved` is the mixing challenge, four draws, the sum-check in two
phases with one element between them, the message of values and the main sum-check on two
committed tables. It has the shape that the lift reads (`DirectCloseCoin.Shaped`), so the
lift is the general one.

* `Game.bind_bind`: a game followed by two continuations.
* `DirectFresh.pairMainGame_free`, `splitSumcheck_bind_shape`, `solvedSplitGame_free`,
  `solvedSplitGame_not_opens`, `solvedSplitGame_not_opens_move`: **no draw of the sum-check
  in two phases, of the message of values or of the main sum-check on two tables opens as the
  game after a first message does**, for every batch, every number of rounds of each phase
  and every main sum-check with that property.
* `Solved.shaped`: **the register's argument has the shape that the lift reads.**
* `Solved.lift`: **the lift** of a prover of `D.game` to `D.withLog.game`.
* `Solved.logLegal_iff`: the register's legal positions are those of the general lift.
* `Solved.lift_rounds`, `Solved.lift_asks`, `Solved.lift_restores`, `Solved.lift_le`,
  `Solved.lift_preserves`: **what the lift keeps**, with the statements of
  `DirectCloseCoin.lift_preserves`.
* `Solved.lift_certified`: the lift is accepted with valid certificates at least as often as
  the prover.
* `Solved.lifted_extraction_at`: **the game half on one permutation, for the lift of any
  prover.**
-/

namespace ProtogaLattice.Compression.Game

variable {α β γ : Type}

/-- **A game followed by two continuations.** -/
theorem bind_bind (g : Game α) (f : α → Game β) (k : β → Game γ) :
    bind (bind g f) k = bind g fun a => bind (f a) k := by
  induction g with
  | pure a => rfl
  | draw C bad next ih => exact congrArg (draw C bad) (funext ih)
  | recv M next ih => exact congrArg (recv M) (funext ih)

end ProtogaLattice.Compression.Game

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

section Shape

variable {E : Type} [Field E] [Fintype E] [DecidableEq E]

/-- No draw of the main sum-check on two committed tables opens as the game after a first
message does. -/
theorem pairMainGame_free (wVars k eCount : ℕ) (early : ℕ → Bool) (F M : ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) :
    (pairMainGame wVars k eCount early F M G v).Free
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

/-- **The sum-check in two phases followed by a game that opens with no draw.** No draw of it
opens as the game after a first message does, and it opens neither with a move of the prover
and three draws nor with a draw, a move of the prover and three draws. -/
theorem splitSumcheck_bind_shape {β : Type} {d : ℕ} (head : RoundCodec E d)
    (tail : E → RoundCodec E d) (round : List E → E[X]) (first rest : ℕ) (claim : E)
    (K : List E × E → Game β)
    (free : ∀ res, (K res).Free (Opens [true, true, false, true, true, true]))
    (closed : ∀ res s, ¬ Opens (true :: s) (K res)) :
    (Game.bind (splitSumcheck head tail round first rest claim) K).Free
        (Opens [true, true, false, true, true, true]) ∧
      ¬ Opens [false, true, true, true]
        (Game.bind (splitSumcheck head tail round first rest claim) K) ∧
      ¬ Opens [true, false, true, true, true]
        (Game.bind (splitSumcheck head tail round first rest claim) K) := by
  have phases : Game.bind (splitSumcheck head tail round first rest claim) K =
      Game.bind (codedSumcheck head round first [] claim) fun mid =>
        .recv E fun hint => Game.bind (codedSumcheck (tail hint) round rest mid.1 mid.2) K := by
    unfold splitSumcheck
    rw [bind_bind]
    rfl
  rw [phases]
  refine ⟨free_codedSumcheck_bind _ _ [false, true, true, true] _ ?_ (fun _ => id) _ _ _,
    not_opens_recv_codedSumcheck _ _ [true] _ ?_ (fun _ => id) _ _ _,
    not_opens_draw_codedSumcheck _ _ [false, true, true, true] _ (fun _ => id) _ _ _⟩
  · intro mid hint
    exact free_codedSumcheck_bind _ _ [false, true, true, true] _ free (fun res => closed res _)
      _ _ _
  · rintro mid ⟨hint, opens⟩
    exact not_opens_draw_codedSumcheck _ _ [true, true] _ (fun res => closed res _) _ _ _ opens

variable {k eqs : ℕ} (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E) (W : ℕ → E)
  (w : ℕ)

/-- **No draw of the register's sum-check in two phases opens as the game after a first
message does**, when no draw of its main sum-check does: after four draws the game is a
sum-check in two phases, a move of the prover and the main sum-check. -/
theorem solvedSplitGame_free {D : ℕ}
    (main : (Fin k → Fin eqs → ℕ → E) → (Fin k → Fin eqs → E) → Game Bool)
    (main_free : ∀ G' v, (main G' v).Free (Opens [true, true, false, true, true, true]))
    (head : (Fin B.n → E) → RoundCodec E D) (tail : (Fin B.n → E) → E → RoundCodec E D)
    (S : SideClaim E) (G : List E → Fin k → Fin eqs → ℕ → E)
    (finish : List E → (Fin k → Fin eqs → E) → E) (free : Fin k → Fin eqs → Bool)
    (pivot : Fin k × Fin eqs) (Sent : Type) [Nonempty Sent]
    (sent : Sent → Fin k → Fin eqs → E) :
    (solvedSplitGame B A W w main head tail S G finish free pivot Sent sent).Free
      (Opens [true, true, false, true, true, true]) := by
  refine ⟨?_, fun α => ⟨?_, fun γ => ⟨?_, fun β => ⟨?_, fun mix => ?_⟩⟩⟩⟩
  · rintro ⟨α, γ, ⟨⟩⟩
  · rintro ⟨γ, β, ⟨⟩⟩
  · rintro ⟨β, mix, opens⟩
    exact (splitSumcheck_bind_shape _ _ _ _ _ _ _ (by intro _ _; exact main_free _ _)
      (by intro _ _; exact id)).2.1 opens
  · rintro ⟨mix, opens⟩
    exact (splitSumcheck_bind_shape _ _ _ _ _ _ _ (by intro _ _; exact main_free _ _)
      (by intro _ _; exact id)).2.2 opens
  · exact (splitSumcheck_bind_shape _ _ _ _ _ _ _ (by intro _ _; exact main_free _ _)
      (by intro _ _; exact id)).1

/-- The register's sum-check in two phases opens with a draw whose every next move is a
draw. -/
theorem solvedSplitGame_not_opens {D : ℕ}
    (main : (Fin k → Fin eqs → ℕ → E) → (Fin k → Fin eqs → E) → Game Bool)
    (head : (Fin B.n → E) → RoundCodec E D) (tail : (Fin B.n → E) → E → RoundCodec E D)
    (S : SideClaim E) (G : List E → Fin k → Fin eqs → ℕ → E)
    (finish : List E → (Fin k → Fin eqs → E) → E) (free : Fin k → Fin eqs → Bool)
    (pivot : Fin k × Fin eqs) (Sent : Type) [Nonempty Sent]
    (sent : Sent → Fin k → Fin eqs → E) (s : List Bool) :
    ¬ Opens (true :: false :: s)
      (solvedSplitGame B A W w main head tail S G finish free pivot Sent sent) := by
  rintro ⟨α, ⟨⟩⟩

/-- The register's sum-check in two phases does not open with a move of the prover. -/
theorem solvedSplitGame_not_opens_move {D : ℕ}
    (main : (Fin k → Fin eqs → ℕ → E) → (Fin k → Fin eqs → E) → Game Bool)
    (head : (Fin B.n → E) → RoundCodec E D) (tail : (Fin B.n → E) → E → RoundCodec E D)
    (S : SideClaim E) (G : List E → Fin k → Fin eqs → ℕ → E)
    (finish : List E → (Fin k → Fin eqs → E) → E) (free : Fin k → Fin eqs → Bool)
    (pivot : Fin k × Fin eqs) (Sent : Type) [Nonempty Sent]
    (sent : Sent → Fin k → Fin eqs → E) (s : List Bool) :
    ¬ Opens (false :: s)
      (solvedSplitGame B A W w main head tail S G finish free pivot Sent sent) :=
  id

end Shape

end ProtogaLattice.Exec.IVC.DirectFresh

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.DirectFresh

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type}
  [Field E] [Algebra E K] [Fintype E] [DecidableEq E] [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K] {Y : Type}

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}

namespace Solved

variable {S : R.DirectCloseCoin Ds Shown O E Paths} (D : S.Solved)

/-- **The register's argument has the shape that the lift reads.** It opens with the mixing
challenge and the first draw of the sum-check; its second move is a draw; and no draw of it
opens with a draw, a draw, a move of the prover and three draws. -/
noncomputable def shaped : S.Shaped where
  argument := D.argument
  logged := D.withLog.argument
  logged_eq _ _ _ _ _ _ := rfl
  opens _ _ _ _ _ := ⟨Classical.arbitrary _, Classical.arbitrary _, trivial⟩
  closed _ _ _ _ _ := fun ⟨_, opens⟩ =>
    solvedSplitGame_not_opens_move _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ opens
  free _ _ _ _ _ := ⟨fun ⟨_, opens⟩ =>
      solvedSplitGame_not_opens _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ opens,
    fun _ => solvedSplitGame_free _ _ _ _ _ (fun _ _ => pairMainGame_free _ _ _ _ _ _ _ _)
      _ _ _ _ _ _ _ _ _⟩

/-- **The lift of a state-restoration prover of the register's game to the register's game
whose first message carries a list of queries**: `Shaped.lift` at the register's argument. No
list is asked of the prover. -/
noncomputable def lift {α : Type}
    (prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α) :
    Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.withLog.game α :=
  D.shaped.lift prover

/-- The register's legal positions are those of the general lift at its argument. -/
theorem logLegal_iff (pre : QueryLog q rt cp) (p : Pos D.withLog.game) :
    D.LogLegal pre p ↔ D.shaped.LogLegal pre p := by
  match p with
  | none => exact Iff.rfl
  | some ⟨none, _⟩ => exact Iff.rfl
  | some ⟨some _, _⟩ => exact Iff.rfl

theorem lift_rounds {α : Type}
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    {n : ℕ} (rounds : prover.Rounds n) : (D.lift prover).Rounds n :=
  D.shaped.lift_rounds rounds

theorem lift_asks {α : Type}
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    {m n : ℕ} (asks : prover.Asks m) (rounds : prover.Rounds n) :
    (D.lift prover).Asks (m + 2 * (n + 1)) :=
  D.shaped.lift_asks asks rounds

/-- **The lift's experiment is a run with legal positions of the register's game with the
list, on every oracle.** `har` says that a digest fits the rate and `hary` that a node of
the accumulators' tree has a child. -/
theorem lift_restores {α : Type} (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    {n : ℕ} (rounds : prover.Rounds n) :
    Restores O' Prod.snd D.withLog.game D.LogLegal [] n [] ((D.lift prover).erase []) := by
  have legal : D.LogLegal = D.shaped.LogLegal :=
    funext fun pre => funext fun p => propext (D.logLegal_iff pre p)
  rw [legal]
  exact D.shaped.lift_restores har hary O' rounds

/-- **The lift is accepted at least as often as the prover, with the same two tables and the
same drawn elements**, on every oracle. -/
theorem lift_le {α : Type} (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    (W : α → R.CloseTranscript Ds E → SpotCoins Ds → Prop)
    (prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α) :
    prob O' (prover.erase [])
        (fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins) ≤
      prob O' ((D.lift prover).erase [])
        fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins :=
  D.shaped.lift_le O' W prover

/-- **What the lift preserves, for the register's game.** For every state-restoration prover
of `D.game` with `n` restorations and at most `m` queries, with no list and no condition on
its positions, the lift is a prover of `D.withLog.game`, and:

* it has `n` restorations;
* it asks at most `m + 2 · (n + 1)` queries;
* on every oracle its experiment is a run of the state-restoration experiment whose named
  positions are `D.LogLegal`;
* on every oracle, for every property `W` of the output and of a transcript's two tables and
  drawn elements, its result is an accepted transcript with `W` at least as often as the
  prover's result is.

Not preserved: the queries, which gain the root queries, and the declared word, which is the
one read from the list. -/
theorem lift_preserves {α : Type} (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    {m n : ℕ} (asks : prover.Asks m) (rounds : prover.Rounds n) :
    (D.lift prover).Rounds n ∧ (D.lift prover).Asks (m + 2 * (n + 1)) ∧
      ((D.lift prover).erase []).QueryBound (m + 2 * (n + 1)) ∧
      ∀ O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp,
        Restores O' Prod.snd D.withLog.game D.LogLegal [] n [] ((D.lift prover).erase []) ∧
        ∀ W : α → R.CloseTranscript Ds E → SpotCoins Ds → Prop,
          prob O' (prover.erase [])
              (fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins) ≤
            prob O' ((D.lift prover).erase [])
              fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins :=
  ⟨D.lift_rounds rounds, D.lift_asks asks rounds,
    Restorer.asks_erase (D.lift_asks asks rounds) [],
    fun O' => ⟨D.lift_restores har hary O' rounds, fun W => D.lift_le O' W prover⟩⟩

/-- **The lift is accepted with valid certificates at least as often as the prover**, on
every oracle and for the certificates on any permutation. -/
theorem lift_certified {α : Type}
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp) (bound : CircuitKind → ℕ)
    (claimOf : α → R.DirectCloseIdealClaim Ds) (σ : Perm (Block (ZMod q) rt cp))
    (prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α) :
    prob O' (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y) ≤
      prob O' ((D.lift prover).erase [])
        fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y :=
  D.lift_le O' (fun a close _ => (claimOf a).1 = close.claim ∧
    ∀ p, close.claim.proof = some p →
      (∀ kind, ((claimOf a).2 kind).length ≤ bound kind) ∧
      (∀ kind, ∀ C ∈ (claimOf a).2 kind, R.Verified σ kind C) ∧
      ∀ kind, chainDigest (R.expHash kind) (((claimOf a).2 kind).map R.stmt) =
        p.running.2.exp.get kind) prover

/-- **The game half on one permutation, for the lift of any prover of the register's game.**
Let the register's paths open on the permutation `σ` and its draws fit `ε`, and take any
state-restoration prover of `D.game` with `n` restorations: no list, and no condition on its
positions. Its lift has `CoinExtractionFails` with probability at most `n · ε` plus the
probability of `AnchoredExtractionFails`, over the coins, on `σ` queried forwards and
backwards. No permutation is sampled, and nothing bounds the second term here. The events are
the lift's: its queries are the prover's with at most `2 · (n + 1)` root queries inserted. -/
theorem lifted_extraction_at {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    {n : ℕ} (rounds : prover.Rounds n) :
    prob (answer σ) ((D.lift prover).erase [])
        (R.CoinExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) ≤
      n * ε + prob (answer σ) ((D.lift prover).erase [])
        (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) :=
  D.extraction_at_on bound opens fits hval hlt Prod.snd (claimOf ∘ Prod.fst)
    (D.lift_restores har hary (answer σ) rounds)

end Solved

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
