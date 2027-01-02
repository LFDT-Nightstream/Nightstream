import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoin
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedClaimComplete

/-!
# Variant R: the game with drawn positions accepts a prover whose table clears the register

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 11.
`DirectCloseCoin.honest_complete` is completeness at the level of the claims. Here the game's
run accepts: the prover has a message at each move with which the verifier accepts at every
draw of the positions and every challenge.

The compact game's `DirectCloseCompact.RegisterComplete` asks that every main message whose
decoded table has the checks clears the batch. A register with cells that the decoded table
does not read has no such property: the prover fills those cells. Here the hypothesis is on the
prover's message, `Clears`, which a register's completeness theorem gives for the table that
the honest prover fills.

* `DirectCloseCompact.side_absent`: two tables with no hash accumulator have no side claim.
* `DirectCloseCoin.Clears`: a main message's table clears the batch of the view at given
  positions and challenges.
* `DirectCloseCoin.Lossless`: the round encoding has a message for each true round polynomial,
  and the named message can hold the true named values at each point, at every positions.
* `DirectCloseCoin.argument_complete`: the argument accepts a table that clears the batch and
  whose bundled claims are true.
* `DirectCloseCoin.game_complete`, `game_complete_prob`: **the game accepts**, with
  probability 1 under the strategy `ensuring`, a prover who has, at each draw of the positions
  and the consistency point, a main message that clears the batch at every batching challenge.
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

namespace DirectCloseCompact

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : R.CloseTranscript Ds E → Prop} (S : R.DirectCloseCompact Ds Shown O E Paths)

omit [DecidableEq K] in
/-- **Two tables with no hash accumulator have no side claim**: its sum and its round
polynomials are zero at every point. -/
theorem side_absent (T : R.CloseTranscript Ds E) (absent : ∀ kind, T.opening.first kind = none)
    (ζ : E) (point : List E) :
    (S.side T ζ).truth point = 0 ∧ (S.side T ζ).round point = 0 := by
  have truth : ∀ kind, S.truthOf T kind = fun _ => 0 := fun kind => by
    unfold truthOf
    rw [absent kind]
  have round : ∀ kind, S.roundOf T kind = fun _ => 0 := fun kind => by
    unfold roundOf
    rw [absent kind]
  constructor
  · change ∑ j : Fin (S.coords + S.coords), ζ ^ (j : ℕ) *
      S.coord (S.slot j).2 (S.truthOf T (S.slot j).1 (embed point)) = 0
    refine Finset.sum_eq_zero fun j _ => ?_
    rw [truth, map_zero, mul_zero]
  · change ∑ j : Fin (S.coords + S.coords), C (ζ ^ (j : ℕ)) *
      mapCoeffs (S.coord (S.slot j).2) (S.roundOf T (S.slot j).1 (embed point)) = 0
    refine Finset.sum_eq_zero fun j _ => ?_
    rw [round]
    unfold mapCoeffs
    simp
end DirectCloseCompact

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  (S : R.DirectCloseCoin Ds Shown O E Paths)

/-- **A main message's table clears the batch** of the view at the positions `pl` and the two
challenges: every residual of every member vanishes on the packed table. It is the hypothesis
of the setup's field `binds`. -/
def Clears (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch' : E) : Prop :=
  ∀ j, (∀ i < 2 ^ (S.batch (S.view pl f point m batch')).n,
      (S.batch (S.view pl f point m batch')).residual
        ((S.batch (S.view pl f point m batch')).lane j)
        ((S.batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
          (S.weights (S.view pl f point m batch'))) i = 0) ∧
    ∀ i < 2 ^ (S.batch (S.view pl f point m batch')).n,
      (S.batch (S.view pl f point m batch')).residual
        ((S.batch (S.view pl f point m batch')).ccs j)
        ((S.batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
          (S.weights (S.view pl f point m batch'))) i = 0

/-- **The setup's encodings lose nothing of the prover's messages**, at every positions. The
round encoding has a message for each true round polynomial of the batch and the side claim,
and the named message can hold the table's true named values at each point. -/
structure Lossless : Prop where
  encodes : ∀ pl f point m batch' ζ α γ β mix (at' : List E),
    at'.length < (S.batch (S.view pl f point m batch')).n →
    ∃ msg, (S.codec (S.view pl f point m batch') α).decode at'
        ((S.batch (S.view pl f point m batch')).truth
            ((S.batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
              (S.weights (S.view pl f point m batch'))) α γ β at' +
          mix * padTruth (S.toCompact.side (S.transcript f point m batch') ζ).rounds
            (S.batch (S.view pl f point m batch')).n
            (S.toCompact.side (S.transcript f point m batch') ζ).truth at') msg =
      (S.batch (S.view pl f point m batch')).rounds
          ((S.batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
            (S.weights (S.view pl f point m batch'))) α γ β at' +
        C mix * padRound (S.toCompact.side (S.transcript f point m batch') ζ).rounds
          (S.batch (S.view pl f point m batch')).n
          (S.toCompact.side (S.transcript f point m batch') ζ).truth
          (S.toCompact.side (S.transcript f point m batch') ζ).round at'
  names : ∀ pl f point m batch' (at' : List E), ∃ msg,
    S.named (S.view pl f point m batch') msg = fun c e => cubeSum S.wVars fun x =>
      S.table f m x * S.forms (S.view pl f point m batch') at' c e x

omit [DecidableEq K] in
/-- **The argument accepts a table that clears the batch and whose bundled claims are true**,
for lossless encodings: the one sum-check and the scalar main sum-check accept at every
challenge. -/
theorem argument_complete (lossless : S.Lossless)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) (cleared : S.Clears pl f point m batch)
    (bundled : Bundled (S.transcript f point m batch)) :
    CanEnsure (S.argument pl f point m batch) fun ok => ok = true := by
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
  exact sharedGame_complete (S.degrees _) (S.fits _)
    (S.toCompact.side_truth (S.transcript f point m batch) ζ) (S.rounds _)
    (S.forms_lanes _) ends cleared claimed
    (lossless.encodes pl f point m batch ζ) (lossless.names pl f point m batch)

/-- **The game accepts a prover whose table clears the register.** The prover names the first
message `f`. At each draw of the positions and each consistency point it has a main message
whose table clears the batch at every batching challenge, with true bundled claims and a
property `Good` of the two tables. Then it has a message at each move of the argument with
which the verifier accepts at every challenge, and the accepted transcript has `Good`. -/
theorem game_complete (lossless : S.Lossless) (f : S.First)
    (Good : R.CloseTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      S.Clears (R.placesAt Ds x.lists) f point m batch ∧
        Bundled (S.transcript f point m batch) ∧ Good (S.transcript f point m batch)) :
    CanEnsure S.game fun res => ∃ T, res = some T ∧ Good T.close := by
  refine ⟨some f, fun x point => ?_⟩
  obtain ⟨m, each⟩ := honest x point
  refine ⟨some m, fun batch => ?_⟩
  obtain ⟨cleared, bundled, good⟩ := each batch
  refine (S.argument_complete lossless _ f point m batch cleared bundled).bind _ ?_
  rintro _ rfl
  exact ⟨_, rfl, good⟩

/-- **The game accepts that prover with probability 1**, under the strategy `ensuring`. -/
theorem game_complete_prob (lossless : S.Lossless) (f : S.First)
    (Good : R.CloseTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      S.Clears (R.placesAt Ds x.lists) f point m batch ∧
        Bundled (S.transcript f point m batch) ∧ Good (S.transcript f point m batch)) :
    prob (ensuring fun res => ∃ T, res = some T ∧ Good T.close) S.game
      (fun res => ∃ T, res = some T ∧ Good T.close) = 1 :=
  (S.game_complete lossless f Good honest).prob_one

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
