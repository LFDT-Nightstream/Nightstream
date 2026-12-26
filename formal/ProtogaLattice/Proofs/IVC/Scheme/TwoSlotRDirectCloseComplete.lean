import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCompression
import ProtogaLattice.Proofs.Compression.Fresh.Direct.Complete

/-!
# Variant R: the compression game of the direct close accepts the honest prover

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 4 and
limitation 3. `honest_complete` of `Proofs.IVC.Scheme.TwoSlotRDirectCloseCompression` is
completeness at the level of the claims: the honest tables have the five parts that the
argument shows. Here is the statement about the game's run: the prover has a message at each
move with which the verifier of `DirectCloseCompression.game` accepts at every challenge and
ends in the honest claim. No challenge fails the honest prover.

The setup's field `binds` says that a cleared register gives the checks. The game's run needs
the converse, which no field of the setup states: `RegisterComplete`. It is a hypothesis on the
register's layout, as `binds` is, and not on the prover.

* `DirectCloseCompression.NamedTrue`: what the honest prover's bundled sum-check ends in.
* `DirectCloseCompression.RegisterComplete`: **the register is complete**: tables with the
  lanes' checks, the paths and the joint check, and true named values, clear every batch.
* `DirectCloseCompression.bundlePart_complete`: a true bundled-system claim passes its
  sum-check and ends in the true named values.
* `DirectCloseCompression.argument_complete`: the argument accepts tables with the five parts.
* `DirectCloseCompression.game_complete`, `game_complete_prob`: **the game accepts the honest
  prover of an accepted clear claim**, with probability 1 under the strategy `ensuring`.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type} [Field E] [Algebra E K]
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K]

namespace DirectCloseCompression

variable {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} [Fintype E] [DecidableEq E]
  (S : R.DirectCloseCompression Ds O E)

/-- **What the honest prover's bundled sum-check of a kind ends in**: no point and no value for
a kind with no accumulator, and otherwise a point of `ℓ₀ + ℓ₁` coordinates with the true named
values at it. -/
def NamedTrue (T : R.CloseTranscript Ds E) (kind : CircuitKind)
    (β : List E × (Fin S.named → K)) : Prop :=
  (T.opening.first kind = none → β = ([], 0)) ∧
    (T.opening.first kind ≠ none →
      β.1.length = ℓ₀ + ℓ₁ ∧ β.2 = S.bundleNamed T kind β.1)

/-- **The register is complete.** For two tables whose uncertified steps and closing lane pass
their checks, whose paths open, and whose joint check accepts at the transcript's challenges,
and for bundled sum-checks that end in the true named values, every batch's residuals vanish
on the packed table. It is the converse of the setup's field `binds`, on the results that the
honest prover reaches. It is a property of the register's layout and is not proved for any
setup, as no setup is constructed. -/
def RegisterComplete : Prop :=
  ∀ (T : R.CloseTranscript Ds E) (β : CircuitKind → List E × (Fin S.named → K)),
    LaneChecked T → PathsOpen O T → JointAccepted S.generator O T →
    (∀ kind, S.NamedTrue T kind (β kind)) →
    Cleared (S.batches (T.view O) β) (S.weights (T.view O) β) (S.table T.opening T.body)
      S.wVars

/-- **A true bundled-system claim passes its sum-check.** The true round polynomials are
accepted at every challenge, the prover names the true values, and the verifier's final check
passes. -/
theorem bundlePart_complete (T : R.CloseTranscript Ds E) (bundled : Bundled T)
    (kind : CircuitKind) :
    CanEnsure (S.bundlePart T kind) fun res => ∃ β, res = some β ∧ S.NamedTrue T kind β := by
  unfold bundlePart
  rcases hfirst : T.opening.first kind with _ | f
  · exact ⟨_, rfl, fun _ => rfl, fun present => absurd hfirst present⟩
  · dsimp only
    have start : f.1.claim.η = S.bundleTruth T kind (embed ([] : List E)) := by
      rw [show embed (K := K) ([] : List E) = [] from rfl,
        S.bundle_start T kind f.1 f.2.1 f.2.2 hfirst]
      exact (bundled kind f.1 f.2.1 f.2.2 hfirst).symm
    have rounds := subfieldSumcheck_complete (E := E) (S.bundle_rounds T kind) (ℓ₀ + ℓ₁) []
      (by simp)
    rw [← start] at rounds
    refine rounds.bind _ ?_
    rintro _ ⟨p, rfl, length⟩
    refine ⟨S.bundleNamed T kind p, ?_⟩
    change ∃ β, (if S.bundleTruth T kind (embed p) =
        S.bundleEnd (T.view O) kind p (S.bundleNamed T kind p) then
      some (p, S.bundleNamed T kind p) else none) = some β ∧ S.NamedTrue T kind β
    rw [ite_eq_left (S.bundle_end T kind p length)]
    exact ⟨_, rfl, fun absent => absurd (hfirst.symm.trans absent) (Option.some_ne_none f),
      fun _ => ⟨length, rfl⟩⟩

/-- **The argument accepts two tables with the five parts**, for a complete register: each
bundled sum-check ends in the true named values, the register is cleared, and the direct fresh
game accepts. -/
theorem argument_complete (complete : S.RegisterComplete) (T : R.CloseTranscript Ds E)
    (lanes : LaneChecked T) (paths : PathsOpen O T) (bundled : Bundled T)
    (joint : JointAccepted S.generator O T) :
    CanEnsure (S.argument T) fun ok => ok = true := by
  unfold argument
  refine (S.bundlePart_complete T bundled .light).bind _ ?_
  rintro _ ⟨light, rfl, hl⟩
  refine (S.bundlePart_complete T bundled .refresh).bind _ ?_
  rintro _ ⟨refresh, rfl, hr⟩
  refine jointGame_complete _ S.owner _ _ (S.degrees _ _) (S.routing _ _)
    (complete T (bundles light refresh) lanes paths joint fun kind => ?_)
  cases kind
  · exact hl
  · exact hr

/-- **The game accepts the honest prover.** For a clear claim that `DirectCloseAccepts`
accepts on `O`, coefficients of which each accumulator's message is the systematic message, and
a complete register: the prover names the honest first table and the honest main table, and
then has a message at each move of the argument with which the verifier accepts at every
consistency point, batching challenge and sum-check challenge. The accepted transcript's clear
claim is the claim. -/
theorem game_complete (complete : S.RegisterComplete)
    {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    {coeffs : CircuitKind → Fin (2 ^ ℓz) → K} {steps : ℕ} {z0 zn : R.types.State}
    (accepts : R.DirectCloseAccepts Ds O ⟨steps, z0, zn, some p⟩)
    (systematic : ∀ kind a W, p.close.acc kind = some (a, W) →
      W.msg = sysMessage S.generator (coeffs kind)) :
    CanEnsure S.game fun res => ∃ T, res = some T ∧ T.claim = ⟨steps, z0, zn, some p⟩ := by
  refine ⟨some (honestOpening p coeffs steps z0 zn), fun point =>
    ⟨some (honestBody O p), fun batch => ?_⟩⟩
  obtain ⟨lanes, paths, bundled, -, joint⟩ :=
    honest_checks (E := E) S.evaluates accepts systematic point batch
  refine (S.argument_complete complete (honest O p coeffs steps z0 zn point batch) lanes paths
    bundled joint).bind _ ?_
  rintro _ rfl
  exact ⟨_, rfl, honest_claim O p coeffs steps z0 zn point batch⟩

/-- **The game accepts the honest prover with probability 1**, under the strategy
`ensuring`. -/
theorem game_complete_prob (complete : S.RegisterComplete)
    {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    {coeffs : CircuitKind → Fin (2 ^ ℓz) → K} {steps : ℕ} {z0 zn : R.types.State}
    (accepts : R.DirectCloseAccepts Ds O ⟨steps, z0, zn, some p⟩)
    (systematic : ∀ kind a W, p.close.acc kind = some (a, W) →
      W.msg = sysMessage S.generator (coeffs kind)) :
    prob (ensuring fun res => ∃ T, res = some T ∧ T.claim = ⟨steps, z0, zn, some p⟩) S.game
      (fun res => ∃ T, res = some T ∧ T.claim = ⟨steps, z0, zn, some p⟩) = 1 :=
  (S.game_complete complete accepts systematic).prob_one

end DirectCloseCompression

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
