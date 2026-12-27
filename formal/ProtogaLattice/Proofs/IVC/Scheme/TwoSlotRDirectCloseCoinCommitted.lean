import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinEvery
import ProtogaLattice.Proofs.Compression.Commit.IdealProver
import ProtogaLattice.Spec.Compression.Commit.Protocol

/-!
# Variant R: the game with drawn positions is the ideal game of a committed protocol

Decision record: `paper/decisions/DR-047-opening-argument-assumption.md`.

`DirectCloseCoin.committed` is a `CommitProtocol` whose ideal game is `DirectCloseCoin.game`
with the verifier's view added to the result (`DirectCloseCoin.game_eq_ideal`). Its two
messages that hold a table are the game's two messages. The first is committed before the
positions and the consistency point are drawn, and the second after them, before the batching
challenge.

What the protocol fixes and what it leaves free. The tables, the draws, their bad sets and the
ideal check are those of the game. The clear part of each message, the commitments and the
opening argument are parameters: no verifier of the committed game is defined in Lean, so the
committed game of this protocol is a game for each choice of them, and nothing here says which
choice the deployed verifier is. The ideal check is the game's whole argument on the two
tables, from the mixing challenge to the last sum-check. In the committed game those moves are
therefore inside the parameter `argue`, with the opening argument.

* `Game.map_bind_pure`: a game with its result paired and then projected is the game.
* `DirectCloseCoin.PublicPath`: the verifier's view, the clear parts and the coins.
* `DirectCloseCoin.committed`: **the protocol.**
* `DirectCloseCoin.game_eq_ideal`: **the game is the protocol's ideal game**, up to dropping
  the view.
* `DirectCloseCoin.ideal_no_run`: **the bound for every prover of the game, for a prover of
  the protocol's ideal game.** The two terms on the right read the queries of the lift of the
  ideal prover. The event on the left reads the two tables through the accepted transcript:
  it asks that the claim of the prover's output is the clear claim of the two tables, which
  is no function of the verifier's view.
-/

namespace ProtogaLattice.Compression.Game

variable {α β : Type}

theorem map_bind_pure (b : β) (g : Game α) :
    (Game.bind g fun a => .pure (b, a)).map Prod.snd = g := by
  induction g with
  | pure a => rfl
  | draw C bad next ih => exact congrArg (Game.draw C bad) (funext ih)
  | recv M next ih => exact congrArg (Game.recv M) (funext ih)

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
  (S : R.DirectCloseCoin Ds Shown O E)

variable (Ds ℓz E) in
/-- **The verifier's view of the committed game**: nothing if the first message is absent,
and otherwise the first clear part, the drawn positions and the consistency point, with the
second clear part and the batching challenge unless the second message is absent. -/
abbrev PublicPath (X₁ X₂ : Type) : Type :=
  Option (X₁ × SpotCoins Ds × (Fin ℓz → E) × Option (X₂ × E))

variable {Key X₁ X₂ Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]

/-- **The committed protocol of the game with drawn positions.** The first message is the
game's first message, with the clear part `clear₁` and the commitment `commit₁`. The verifier
draws the positions and the consistency point. The second message is the game's main message,
with the clear part `clear₂` and the commitment `commit₂`. The verifier draws the batching
challenge. The ideal check is the game's argument on the two tables, and the committed check
is `argue` on the key, the two commitments and the view. -/
noncomputable def committed (clear₁ : S.First → X₁) (clear₂ : S.First → S.Main → X₂)
    (commit₁ : Key → Option S.First → Com₁) (commit₂ : Key → Option S.Main → Com₂)
    (argue : Key → Com₁ → Com₂ → X₁ → SpotCoins Ds → (Fin ℓz → E) → X₂ → E → Game Bool) :
    CommitProtocol Key (PublicPath ℓz Ds E X₁ X₂) (R.CoinTranscript Ds E) Unit Unit :=
  .send (Option S.First) (Option X₁) Com₁ (fun _ f => f.map clear₁) commit₁ fun
    | none => .close none (fun _ => .pure none) fun _ _ => .pure false
    | some x₁ =>
      .draw (SpotCoins Ds) (fun ts => match ts.2 with
          | none => ∅
          | some f => S.spotExceptions f) fun x =>
        .draw (Fin ℓz → E) (fun ts => match ts.2 with
            | none => ∅
            | some f => pointExceptions S.generator (S.opening f)) fun point =>
          .send (Option S.Main) (Option X₂) Com₂ (fun ts m => match ts.2 with
              | none => none
              | some f => m.map (clear₂ f)) commit₂ fun
            | none => .close (some (x₁, x, point, none)) (fun _ => .pure none)
                fun _ _ => .pure false
            | some x₂ =>
              .draw E (fun ts => match ts.1.2, ts.2 with
                  | some f, some m => batchExceptionsAt S.generator (R.placesAt Ds x.lists)
                      (S.opening f) point (S.body f m)
                  | _, _ => ∅) fun batch =>
                .close (some (x₁, x, point, some (x₂, batch)))
                  (fun ts => match ts.1.2, ts.2 with
                    | some f, some m =>
                      Game.bind (S.argument (R.placesAt Ds x.lists) f point m batch) fun ok =>
                        .pure (if ok then some ⟨S.transcript f point m batch, x, S.word f⟩
                          else none)
                    | _, _ => .pure none)
                  fun key cs => argue key cs.1.2 cs.2 x₁ x point x₂ batch

/-- **The game with drawn positions is the ideal game of its committed protocol**, with the
view dropped from the result, for every choice of the clear parts, the commitments and the
opening argument. -/
theorem game_eq_ideal (clear₁ : S.First → X₁) (clear₂ : S.First → S.Main → X₂)
    (commit₁ : Key → Option S.First → Com₁) (commit₂ : Key → Option S.Main → Com₂)
    (argue : Key → Com₁ → Com₂ → X₁ → SpotCoins Ds → (Fin ℓz → E) → X₂ → E → Game Bool) :
    S.game = ((S.committed clear₁ clear₂ commit₁ commit₂ argue).ideal ()).map Prod.snd := by
  refine congrArg (Game.recv (Option S.First)) (funext fun f => ?_)
  cases f with
  | none => rfl
  | some f =>
    refine congrArg (Game.draw _ _) (funext fun x => congrArg (Game.draw _ _) (funext fun point =>
      congrArg (Game.recv (Option S.Main)) (funext fun m => ?_)))
    cases m with
    | none => rfl
    | some m =>
      exact congrArg (Game.draw _ _) (funext fun batch => (map_bind_pure _ _).symm)

/-- **A prover of the ideal game, at a statement with no valid run of the application.** Let
`S` be a setup on the permutation `σ` whose draws fit `ε`, and take a state-restoration prover
of the ideal game of `S.committed` with at most `n` restorations. The probability that the
ideal verifier accepts it with valid certificates (`CoinCertified`, read on the accepted
transcript) for a claim with no valid run of the application is at most `n · ε`, plus the
probability of `AnchoredExtractionFails` and that of `CoinCollisionExtracted` for the lift of
the prover with the same moves in `S.game`, padded to `n` restorations
(`every_prover_no_run_atMost`). -/
theorem ideal_no_run {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Equiv.Perm (Block (ZMod q) rt cp)}
    (S : R.DirectCloseCoin Ds Shown σ E) (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    (clear₁ : S.First → X₁) (clear₂ : S.First → S.Main → X₂)
    (commit₁ : Key → Option S.First → Com₁) (commit₂ : Key → Option S.Main → Com₂)
    (argue : Key → Com₁ → Com₂ → X₁ → SpotCoins Ds → (Fin ℓz → E) → X₂ → E → Game Bool)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      ((S.committed clear₁ clear₂ commit₁ commit₂ argue).ideal ()) α}
    {n : ℕ} (atMost : prover.AtMost n) :
    prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound (fun y => y.2.map Prod.snd) (claimOf ∘ Prod.fst)
            σ y ∧ R.NoValidRun (claimOf y.1).1.statement) ≤
      n * ε +
        prob (answer σ) ((S.lift ((prover.mapTo
            (S.game_eq_ideal clear₁ clear₂ commit₁ commit₂ argue)).padTo n)).erase [])
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
        prob (answer σ) ((S.lift ((prover.mapTo
            (S.game_eq_ideal clear₁ clear₂ commit₁ commit₂ argue)).padTo n)).erase [])
          (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) := by
  let e := S.game_eq_ideal clear₁ clear₂ commit₁ commit₂ argue
  let cert : α → R.CoinTranscript Ds E → Prop := fun a T =>
    R.CoinCertified Ds bound (fun y : α × R.CoinTranscript Ds E => some (some y.2))
      (claimOf ∘ Prod.fst) σ (a, T) ∧ R.NoValidRun (claimOf a).1.statement
  have first : prob (answer σ) (prover.erase [])
      (fun _ y => R.CoinCertified Ds bound (fun y => y.2.map Prod.snd) (claimOf ∘ Prod.fst)
          σ y ∧ R.NoValidRun (claimOf y.1).1.statement) ≤
      prob (answer σ) (prover.erase [])
        fun _ y => ∃ b, y.2 = some b ∧ ∃ T, b.2 = some T ∧ cert y.1 T :=
    Interaction.prob_mono _ _ fun _ y ⟨⟨T, res, same, certs⟩, noRun⟩ => by
      obtain ⟨b, at', snd⟩ := Option.map_eq_some_iff.mp res
      exact ⟨b, at', T, snd, ⟨T, rfl, same, certs⟩, noRun⟩
  have moved := Restorer.prob_erase_le_mapTo (answer σ) e
    (Game.Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) prover
    (fun _ a b => ∃ T, b.2 = some T ∧ cert a T) (fun _ a c => ∃ T, c = some T ∧ cert a T)
    fun _ _ _ _ holds => holds
  have last : prob (answer σ) ((prover.mapTo e).erase [])
      (fun _ y => ∃ c, y.2 = some c ∧ ∃ T, c = some T ∧ cert y.1 T) ≤
      prob (answer σ) ((prover.mapTo e).erase [])
        fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧
          R.NoValidRun (claimOf y.1).1.statement :=
    Interaction.prob_mono _ _ fun _ y ⟨c, at', T, some', ⟨T', res, same, certs⟩, noRun⟩ => by
      obtain rfl : T = T' := Option.some.inj (Option.some.inj res)
      exact ⟨⟨T, by rw [at', some'], same, certs⟩, noRun⟩
  exact (first.trans (moved.trans last)).trans
    (every_prover_no_run_atMost (lay := lay) (C₀ := C₀) (ec := ec) bound S fits hval hlt har
      hary claimOf (Restorer.atMost_mapTo e atMost))

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
