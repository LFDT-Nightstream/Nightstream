import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseComplete
import ProtogaLattice.Proofs.Compression.Verifier.GameComplete
import tests.V1R.TwoSlotRDirectCloseCompression
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the direct close's game accepts the honest prover

Decision record: `paper/decisions/DR-045-direct-close-compression.md`. Completeness of the
games as runs: the direct game `DirectFresh.jointGame`, the game of a registered opening, the
compression verifier's game with its error, and the direct close's game at the deployed
instance of variant R.

* `RDirectCloseGameComplete`, `V1RDirectCloseGameComplete`, `V1RDirectCloseGameCompleteTen`:
  **the direct close's game accepts the honest prover with probability 1** at the deployed
  instance with 9 and with 10 children, for a complete register.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseGameComplete

open ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance
  ProtogaLattice.Tests.TwoSlotRSteps ProtogaLattice.Tests.TwoSlotRRun
  ProtogaLattice.Tests.TwoSlotRIdeal ProtogaLattice.Tests.TwoSlotRTransferPremises
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseTransfer
  ProtogaLattice.Tests.TwoSlotRTen

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **The compression game of the direct close of variant R accepts the honest prover**, at
`children` children. At a parameter list, a seed and five tags, take any circuits, block, side
gadgets, lane layouts and lane words, variant R over them, a permutation `O` and a setup `S` of
the game on `O` with challenges in `F_q[u]/(u^2 − 2)` whose register is complete
(`DirectCloseCompression.RegisterComplete`). For a clear claim that the clear final verifier
`DirectCloseAccepts` accepts on `O` and coefficients of which each accumulator's message is the
systematic message, the strategy `ensuring` makes the verifier of `S.game` accept, at every
challenge, a transcript whose clear claim is the claim: the probability is 1.

`RegisterComplete` is a hypothesis on the setup, as its field `binds` is: no setup is
constructed here. -/
def RDirectCloseGameComplete (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)),
    let R := rScheme children hK params seed circuits B T Ms lays words
    ∀ (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4)
      (S : R.DirectCloseCompression (rSpot params) O (Fq2 Q 2)), S.RegisterComplete →
    ∀ (p : DirectCloseProof R.types R.shape (SpotOpenings R.steps (rSpot params)))
      (coeffs : CircuitKind → Fin (2 ^ 21) → RField) (steps : ℕ) (z0 zn : R.types.State),
      R.DirectCloseAccepts (rSpot params) O ⟨steps, z0, zn, some p⟩ →
      (∀ kind a W, p.close.acc kind = some (a, W) →
        W.msg = sysMessage S.generator (coeffs kind)) →
      prob (ensuring fun res => ∃ t, res = some t ∧ t.claim = ⟨steps, z0, zn, some p⟩) S.game
        (fun res => ∃ t, res = some t ∧ t.claim = ⟨steps, z0, zn, some p⟩) = 1

theorem rDirectCloseGameComplete_of (children : ℕ) (hK : children + 1 < 2 ^ 32)
    (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    RDirectCloseGameComplete children hK params seed T :=
  fun _ _ _ _ _ _ S complete _ _ _ _ _ accepts systematic =>
    S.game_complete_prob complete accepts systematic

/-- **The direct close's game accepts the honest prover, with 9 children.** -/
def V1RDirectCloseGameComplete : Prop :=
  AtDeployed (RDirectCloseGameComplete 9 nine_children)

theorem v1RDirectCloseGameComplete : V1RDirectCloseGameComplete := fun _ _ =>
  rDirectCloseGameComplete_of 9 nine_children _ _ _

/-- **The direct close's game accepts the honest prover, with 10 children.** -/
def V1RDirectCloseGameCompleteTen : Prop :=
  AtDeployed (RDirectCloseGameComplete 10 ten_children)

theorem v1RDirectCloseGameCompleteTen : V1RDirectCloseGameCompleteTen := fun _ _ =>
  rDirectCloseGameComplete_of 10 ten_children _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseGameComplete

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseGameComplete.rDirectCloseGameComplete_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseGameComplete.v1RDirectCloseGameComplete
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseGameComplete.v1RDirectCloseGameCompleteTen
#audit_axioms ProtogaLattice.Compression.Game.prob_nonneg
#audit_axioms ProtogaLattice.Compression.Game.improve_ge
#audit_axioms ProtogaLattice.Compression.Game.improve_root
#audit_axioms ProtogaLattice.Compression.Game.best_ge
#audit_axioms ProtogaLattice.Compression.Game.EnsuresOff.nonneg
#audit_axioms ProtogaLattice.Compression.Game.EnsuresOff.mono
#audit_axioms ProtogaLattice.Compression.Game.EnsuresOff.weaken
#audit_axioms ProtogaLattice.Compression.Game.CanEnsure.ensuresOff
#audit_axioms ProtogaLattice.Compression.Game.EnsuresOff.bind
#audit_axioms ProtogaLattice.Compression.Game.EnsuresOff.exists_strategy
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.collect_canEnsure
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.batchedFreshGame_complete
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.scalarMainGame_complete
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.jointGame_complete
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.jointGame_complete_prob
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.openingGame_complete
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.gameFor_complete
#audit_axioms ProtogaLattice.Compression.Verifier.honestInverses_spec
#audit_axioms ProtogaLattice.Compression.Verifier.game_complete
#audit_axioms ProtogaLattice.Compression.Verifier.game_complete_prob
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.bundlePart_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.argument_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.game_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.game_complete_prob
