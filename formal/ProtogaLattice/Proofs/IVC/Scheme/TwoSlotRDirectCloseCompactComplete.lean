import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCompact
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedClaimComplete

/-!
# Variant R: the compact compression game of the direct close accepts the honest prover

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 9 and
limitation 3. `DirectCloseCompact.honest_complete` is completeness at the level of the claims.
Here the game's run accepts: the prover has a message at each move with which the verifier
accepts at every challenge.

The setup's field `binds` goes from a cleared batch to the checks of the two tables. The run
needs the converse, `RegisterComplete`, and that the setup's encodings lose nothing of the
honest prover's messages, `Lossless`. Both are properties of a register's layout and are
hypotheses here.

* `DirectCloseCompact.RegisterComplete`: **the register is complete**: two tables with the
  lanes' checks, the paths and the joint check clear the batch.
* `DirectCloseCompact.Lossless`: the round encoding has a message for each true round
  polynomial, and the named message can hold the true named values at each point.
* `DirectCloseCompact.argument_complete`: the argument accepts two tables with the five parts.
* `DirectCloseCompact.game_complete`, `game_complete_prob`: **the game accepts the honest
  prover**, with probability 1 under the strategy `ensuring`.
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
  (S : R.DirectCloseCompact Ds Shown O E)

/-- **The register is complete.** For two messages whose tables pass the uncertified steps' and
the closing lane's checks, whose paths open, and whose joint check accepts at the challenges,
every residual of the batch vanishes on the packed table. It is the converse of the setup's
field `binds`. -/
def RegisterComplete : Prop :=
  ∀ f point m batch', LaneChecked (S.transcript f point m batch') →
    PathsOpen O (S.transcript f point m batch') →
    JointAccepted S.generator O (S.transcript f point m batch') →
    ∀ j, (∀ i < 2 ^ (S.batch (S.view f point m batch')).n,
        (S.batch (S.view f point m batch')).residual ((S.batch (S.view f point m batch')).lane j)
          ((S.batch (S.view f point m batch')).columns S.wVars (S.table f m)
            (S.weights (S.view f point m batch'))) i = 0) ∧
      ∀ i < 2 ^ (S.batch (S.view f point m batch')).n,
        (S.batch (S.view f point m batch')).residual ((S.batch (S.view f point m batch')).ccs j)
          ((S.batch (S.view f point m batch')).columns S.wVars (S.table f m)
            (S.weights (S.view f point m batch'))) i = 0

/-- **The setup's encodings lose nothing of the honest prover's messages.** The round encoding
has a message for each true round polynomial of the batch and the side claim, and the named
message can hold the table's true named values at each point. -/
structure Lossless : Prop where
  encodes : ∀ f point m batch' ζ α γ β mix (at' : List E),
    at'.length < (S.batch (S.view f point m batch')).n →
    ∃ msg, (S.codec (S.view f point m batch') α).decode at'
        ((S.batch (S.view f point m batch')).truth
            ((S.batch (S.view f point m batch')).columns S.wVars (S.table f m)
              (S.weights (S.view f point m batch'))) α γ β at' +
          mix * padTruth (S.side (S.transcript f point m batch') ζ).rounds
            (S.batch (S.view f point m batch')).n
            (S.side (S.transcript f point m batch') ζ).truth at') msg =
      (S.batch (S.view f point m batch')).rounds
          ((S.batch (S.view f point m batch')).columns S.wVars (S.table f m)
            (S.weights (S.view f point m batch'))) α γ β at' +
        C mix * padRound (S.side (S.transcript f point m batch') ζ).rounds
          (S.batch (S.view f point m batch')).n
          (S.side (S.transcript f point m batch') ζ).truth
          (S.side (S.transcript f point m batch') ζ).round at'
  names : ∀ f point m batch' (at' : List E), ∃ msg,
    S.named (S.view f point m batch') msg = fun c e => cubeSum S.wVars fun x =>
      S.table f m x * S.forms (S.view f point m batch') at' c e x

omit [DecidableEq K] in
/-- **The argument accepts two tables with the five parts**, for a complete register with
lossless encodings: the register is cleared, each bundled claim is true, and the one sum-check
and the scalar main sum-check accept at every challenge. -/
theorem argument_complete (complete : S.RegisterComplete) (lossless : S.Lossless)
    (f : S.First) (point : Fin ℓz → E) (m : S.Main) (batch : E)
    (lanes : LaneChecked (S.transcript f point m batch))
    (paths : PathsOpen O (S.transcript f point m batch))
    (bundled : Bundled (S.transcript f point m batch))
    (joint : JointAccepted S.generator O (S.transcript f point m batch)) :
    CanEnsure (S.argument f point m batch) fun ok => ok = true := by
  intro ζ
  have ends : ∀ at' : List E, at'.length = (S.batch (S.view f point m batch)).n →
      (S.side (S.transcript f point m batch) ζ).truth
          (at'.take (S.side (S.transcript f point m batch) ζ).rounds) =
        S.finish (S.view f point m batch) ζ at' fun c e =>
          cubeSum S.wVars fun x => S.table f m x * S.forms (S.view f point m batch) at' c e x := by
    intro at' full
    unfold finish side
    dsimp only
    congr 1
    funext kind
    have ended := S.bundle_end f point m batch kind at' full
    have accs : (S.view f point m batch).accs kind = ((S.opening f).first kind).map fun a =>
        (⟨a.1.claim.α, a.1.claim.τ, a.1.claim.η⟩ : AccShown K (ℓ₀ + ℓ₁) ν) := rfl
    rw [accs]
    change (match (S.opening f).first kind with
      | none => fun _ => (0 : K)
      | some _ => S.bundleTruth (S.transcript f point m batch) kind) _ = _
    rcases h : (S.opening f).first kind with _ | a
    · rfl
    · exact ended (by rw [h]; rfl)
  have claimed : (S.side (S.transcript f point m batch) ζ).claim =
      (S.side (S.transcript f point m batch) ζ).truth [] := by
    unfold side
    dsimp only
    congr 1
    funext kind
    unfold claimedOf truthOf
    rcases h : (S.transcript f point m batch).opening.first kind with _ | ⟨a, w, c⟩
    · rfl
    · dsimp only
      rw [show embed (K := K) ([] : List E) = [] from rfl, S.bundle_start _ _ a w c h,
        bundled _ a w c h]
  exact sharedGame_complete (S.degrees _) (S.fits _) (S.side_truth _ ζ) (S.rounds _)
    (S.forms_lanes _) ends (complete f point m batch lanes paths joint) claimed
    (lossless.encodes f point m batch ζ) (lossless.names f point m batch)

omit [DecidableEq K] in
/-- **The game accepts the honest prover.** For a clear claim that `DirectCloseAccepts` accepts
on `O`, coefficients of which each accumulator's message is the systematic message, messages of
the setup that hold the honest two tables, and a complete register with lossless encodings: the
prover names those messages and then has a message at each move of the argument with which the
verifier accepts at every consistency point, batching challenge, mixing challenge and sum-check
challenge. The accepted transcript's clear claim is the claim. -/
theorem game_complete (complete : S.RegisterComplete) (lossless : S.Lossless)
    {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    {coeffs : CircuitKind → Fin (2 ^ ℓz) → K} {steps : ℕ} {z0 zn : R.types.State}
    (accepts : R.DirectCloseAccepts Ds O ⟨steps, z0, zn, some p⟩)
    (systematic : ∀ kind a W, p.close.acc kind = some (a, W) →
      W.msg = sysMessage S.generator (coeffs kind))
    {f : S.First} {m : S.Main} (first : S.opening f = honestOpening p coeffs steps z0 zn)
    (main : S.body f m = honestBody O p) :
    CanEnsure S.game fun res => ∃ T, res = some T ∧ T.claim = ⟨steps, z0, zn, some p⟩ := by
  refine ⟨some f, fun point => ⟨some m, fun batch => ?_⟩⟩
  obtain ⟨held, ⟨lanes, paths, bundled, -, joint⟩, -⟩ :=
    S.honest_complete accepts systematic first main point batch
  refine (S.argument_complete complete lossless f point m batch lanes paths bundled joint).bind
    _ ?_
  rintro _ rfl
  exact ⟨_, rfl, held⟩

omit [DecidableEq K] in
/-- **The game accepts the honest prover with probability 1**, under the strategy
`ensuring`. -/
theorem game_complete_prob (complete : S.RegisterComplete) (lossless : S.Lossless)
    {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    {coeffs : CircuitKind → Fin (2 ^ ℓz) → K} {steps : ℕ} {z0 zn : R.types.State}
    (accepts : R.DirectCloseAccepts Ds O ⟨steps, z0, zn, some p⟩)
    (systematic : ∀ kind a W, p.close.acc kind = some (a, W) →
      W.msg = sysMessage S.generator (coeffs kind))
    {f : S.First} {m : S.Main} (first : S.opening f = honestOpening p coeffs steps z0 zn)
    (main : S.body f m = honestBody O p) :
    prob (ensuring fun res => ∃ T, res = some T ∧ T.claim = ⟨steps, z0, zn, some p⟩) S.game
      (fun res => ∃ T, res = some T ∧ T.claim = ⟨steps, z0, zn, some p⟩) = 1 :=
  (S.game_complete complete lossless accepts systematic first main).prob_one

end DirectCloseCompact

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
