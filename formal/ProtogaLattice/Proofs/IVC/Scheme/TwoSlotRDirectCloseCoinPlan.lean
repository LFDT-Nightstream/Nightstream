import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinComplete
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedClaimPlan

/-!
# Variant R: the honest prover's messages in the game with drawn positions

Decision record: `paper/decisions/DR-050-final-composition.md`, section 9.

`DirectCloseCoin.game_complete` says that the prover has a message at each move of the game
with drawn positions. Here the messages are named, and the plan of the game is an object
(`Game.Plan`). The first message is a table `f`. The main message is a function `main` of
the drawn positions and the consistency point. The round messages and the named values are
the functions of `Sends`.

* `DirectCloseCoin.Sends`: **the prover's messages in the argument**, as functions: the
  round message that decodes to each true round polynomial, and the named message that
  holds the table's true named values. It is `Lossless` with the messages as data.
* `DirectCloseCoin.Sends.lossless`: the setup's encodings lose nothing where it has them.
* `DirectCloseCoin.argumentPlan`: the plan of the argument on a table that clears the batch.
* `DirectCloseCoin.gamePlan`: **the plan of the game.**
* `DirectCloseCoin.coinsPlan`: the same with a property of the drawn positions and the
  declared words.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type}
  [Field E] [Algebra E K] [Fintype E] [DecidableEq E] [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K]

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  (S : R.DirectCloseCoin Ds Shown O E Paths)

/-- **The prover's messages in the argument.** `send` is the round message at the positions,
the two tables, the challenges and the point so far, and it decodes to the true round
polynomial of the batch and the side claim. `name` is the named message at the point, and
it holds the table's true named values. -/
structure Sends where
  send : ∀ pl f point m batch' (_ : E) α (_ _ _ : E) (_ : List E),
    (S.codec (S.view pl f point m batch') α).Msg
  name : ∀ (_ : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (_ : S.First) (_ : Fin ℓz → E)
    (_ : S.Main) (_ : E) (_ : List E), S.Named
  encodes : ∀ pl f point m batch' ζ α γ β mix (at' : List E),
    at'.length < (S.batch (S.view pl f point m batch')).n →
    (S.codec (S.view pl f point m batch') α).decode at'
        ((S.batch (S.view pl f point m batch')).truth
            ((S.batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
              (S.weights (S.view pl f point m batch'))) α γ β at' +
          mix * padTruth (S.toCompact.side (S.transcript f point m batch') ζ).rounds
            (S.batch (S.view pl f point m batch')).n
            (S.toCompact.side (S.transcript f point m batch') ζ).truth at')
        (send pl f point m batch' ζ α γ β mix at') =
      (S.batch (S.view pl f point m batch')).rounds
          ((S.batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
            (S.weights (S.view pl f point m batch'))) α γ β at' +
        C mix * padRound (S.toCompact.side (S.transcript f point m batch') ζ).rounds
          (S.batch (S.view pl f point m batch')).n
          (S.toCompact.side (S.transcript f point m batch') ζ).truth
          (S.toCompact.side (S.transcript f point m batch') ζ).round at'
  names : ∀ pl f point m batch' (at' : List E),
    S.named (S.view pl f point m batch') (name pl f point m batch' at') = fun c e =>
      cubeSum S.wVars fun x =>
        S.table f m x * S.forms (S.view pl f point m batch') at' c e x

variable {S}

omit [DecidableEq K] in
/-- **The setup's encodings lose nothing** where the prover's messages are given. -/
theorem Sends.lossless (sends : S.Sends) : S.Lossless :=
  ⟨fun pl f point m batch' ζ α γ β mix at' inside =>
      ⟨_, sends.encodes pl f point m batch' ζ α γ β mix at' inside⟩,
    fun pl f point m batch' at' => ⟨_, sends.names pl f point m batch' at'⟩⟩

omit [DecidableEq K] in
/-- **The plan of the argument on a table that clears the batch and whose bundled claims
are true**: the round messages `send`, the named message `name`, and the rounds of the
scalar main sum-check (`DirectFresh.sharedPlan`). -/
noncomputable def argumentPlan (sends : S.Sends)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) (cleared : S.Clears pl f point m batch)
    (bundled : Bundled (S.transcript f point m batch)) :
    Plan (S.argument pl f point m batch) fun ok => ok = true := by
  intro ζ
  have ends : ∀ at' : List E, at'.length = (S.batch (S.view pl f point m batch)).n →
      (S.toCompact.side (S.transcript f point m batch) ζ).truth
          (at'.take (S.toCompact.side (S.transcript f point m batch) ζ).rounds) =
        S.finish (S.view pl f point m batch) ζ at' fun c e =>
          cubeSum S.wVars fun x =>
            S.table f m x * S.forms (S.view pl f point m batch) at' c e x := by
    intro at' full
    unfold finish DirectCloseCompact.side
    dsimp only
    congr 1
    funext kind
    have ended := S.bundle_end pl f point m batch kind at' full
    have accs : (S.view pl f point m batch).accs kind = ((S.opening f).first kind).map fun a =>
        (⟨a.1.claim.α, a.1.claim.τ, a.1.claim.η⟩ : AccShown K (ℓ₀ + ℓ₁) ν) := rfl
    rw [accs]
    change (match (S.opening f).first kind with
      | none => fun _ => (0 : K)
      | some _ => S.bundleTruth (S.transcript f point m batch) kind) _ = _
    rcases h : (S.opening f).first kind with _ | a
    · rfl
    · exact ended (by rw [h]; rfl)
  have claimed : (S.toCompact.side (S.transcript f point m batch) ζ).claim =
      (S.toCompact.side (S.transcript f point m batch) ζ).truth [] := by
    unfold DirectCloseCompact.side
    dsimp only
    congr 1
    funext kind
    unfold claimedOf DirectCloseCompact.truthOf
    rcases h : (S.transcript f point m batch).opening.first kind with _ | ⟨a, w, c⟩
    · rfl
    · dsimp only
      rw [show embed (K := K) ([] : List E) = [] from rfl]
      exact (bundled _ a w c h).symm.trans (S.bundle_start _ _ a w c h).symm
  exact sharedPlan (S.degrees _) (S.fits _)
    (S.toCompact.side_truth (S.transcript f point m batch) ζ) (S.rounds _)
    (S.forms_lanes _) ends cleared claimed
    (sends.send pl f point m batch ζ) (sends.encodes pl f point m batch ζ)
    (sends.name pl f point m batch) (sends.names pl f point m batch)

/-- **The plan of the game.** The prover sends the first message `f`, at the drawn
positions `x` and the consistency point the main message `main x point`, and then plays
`argumentPlan`. The main message's table clears the batch at every batching challenge, with
true bundled claims and a property `Good` of the two tables. Every end of the plan is an
accepted transcript with `Good`. -/
noncomputable def gamePlan (sends : S.Sends) (f : S.First)
    (Good : R.CloseTranscript Ds E → Prop) (main : SpotCoins Ds → (Fin ℓz → E) → S.Main)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E) (batch : E),
      S.Clears (R.placesAt Ds x.lists) f point (main x point) batch ∧
        Bundled (S.transcript f point (main x point) batch) ∧
        Good (S.transcript f point (main x point) batch)) :
    Plan S.game fun res => ∃ T, res = some T ∧ Good T.close := by
  refine Plan.send (some f) ?_
  intro x point
  refine Plan.send (some (main x point)) ?_
  intro batch
  refine (argumentPlan sends _ f point (main x point) batch (honest x point batch).1
    (honest x point batch).2.1).bind _ ?_
  rintro _ rfl
  exact Plan.done ⟨_, rfl, (honest x point batch).2.2⟩

/-- **The plan of the game, with a property of the drawn elements.** It is `gamePlan` with a
property `Good` of the two tables, the draw `x` and the declared words. -/
noncomputable def coinsPlan (sends : S.Sends) (f : S.First)
    (Good : R.CoinTranscript Ds E → Prop) (main : SpotCoins Ds → (Fin ℓz → E) → S.Main)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E) (batch : E),
      S.Clears (R.placesAt Ds x.lists) f point (main x point) batch ∧
        Bundled (S.transcript f point (main x point) batch) ∧
        Good ⟨S.transcript f point (main x point) batch, x, S.word f⟩) :
    Plan S.game fun res => ∃ T, res = some T ∧ Good T := by
  refine Plan.send (some f) ?_
  intro x point
  refine Plan.send (some (main x point)) ?_
  intro batch
  refine (argumentPlan sends _ f point (main x point) batch (honest x point batch).1
    (honest x point batch).2.1).bind _ ?_
  rintro _ rfl
  exact Plan.done ⟨_, rfl, (honest x point batch).2.2⟩

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
