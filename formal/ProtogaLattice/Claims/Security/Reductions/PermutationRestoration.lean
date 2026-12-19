import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RestoredVisit

/-! # Initial challenge restoration at the original accepted file -/

namespace ProtogaLattice.Claims.Security

open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Restoration (Test Returns score uniform)
open CheckpointBlockChosen (World Producer escape)
open CheckpointInitialBlock (rawInput)
open CheckpointInitialWalk (FreshProfile profile)
open CheckpointInitialAverage (Worlds capLoss)
open CheckpointBlockLeaf (leafOracle)
open CheckpointRoundCausal (ch)
open CheckpointGamma (E)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (p : World) (r : Submission a seed)

theorem permutation_restoration_retain (hit : result A (environment a seed p) = some r) (clean : ¬escape a seed A p) :
    RoK.Agrees p (visitKey a seed A p (rawInput a seed r.1 p)).2 ∧ (rawInput a seed r.1 p) ∉ ((visitKey a seed A p (rawInput a seed r.1 p)).2).map Prod.fst ∧
      ∀ q : World, RoK.Agrees q (visitKey a seed A p (rawInput a seed r.1 p)).2 →
        rawInput a seed r.1 q = (rawInput a seed r.1 p) ∧ visitKey a seed A p (rawInput a seed r.1 p) = visitKey a seed A q (rawInput a seed r.1 p) :=
  Restoration.retain a seed A p r hit clean

theorem permutation_restoration_joint (hit : result A (environment a seed p) = some r) (clean : ¬escape a seed A p)
    (test : Test) (cs) (good : FreshProfile (visitKey a seed A p (rawInput a seed r.1 p)).2 (rawInput a seed r.1 p) cs) (inh : Nonempty (CheckpointInitialResample.Completion (visitKey a seed A p (rawInput a seed r.1 p)).2 (rawInput a seed r.1 p) cs)) :
    (𝔼 q : CheckpointInitialResample.Completion (visitKey a seed A p (rawInput a seed r.1 p)).2 (rawInput a seed r.1 p) cs, score a seed r test q.val) = uniform test :=
  Restoration.joint a seed A p r hit clean test cs good inh

theorem permutation_restoration_distance (hit : result A (environment a seed p) = some r) (clean : ¬escape a seed A p)
    (N : ℕ) (size : ((visitKey a seed A p (rawInput a seed r.1 p)).2).length ≤ N) (room : N+6 ≤ Params.v1Modulus^12)
    (test : Test) (bounds : ∀ α β γ, test α β γ ∈ Set.Icc (0:ℝ) 1) :
    |(𝔼 q : Worlds (visitKey a seed A p (rawInput a seed r.1 p)).2, score a seed r test q.val) - uniform test| ≤ capLoss N :=
  Restoration.distance a seed A p r hit clean N size room test bounds

theorem permutation_restoration_gamma (hit : result A (environment a seed p) = some r) (clean : ¬escape a seed A p)
    (good : FreshProfile (visitKey a seed A p (rawInput a seed r.1 p)).2 (rawInput a seed r.1 p) (profile p (rawInput a seed r.1 p))) :
    ∃ rerun : E → World, rerun (ch a seed (leafOracle a seed p) r.1).γ = p ∧
      (𝔼 g : E, indicator (Returns a seed A (rawInput a seed r.1 p) (rerun g) ∧ g ≠ (ch a seed (leafOracle a seed p) r.1).γ)) =
        (𝔼 g : E, indicator (Returns a seed A (rawInput a seed r.1 p) (rerun g))) - 1/(Params.v1Modulus:ℝ)^2 ∧
      ∀ g, let q := rerun g; RoK.Agrees q (visitKey a seed A p (rawInput a seed r.1 p)).2 ∧ visitKey a seed A p (rawInput a seed r.1 p) = visitKey a seed A q (rawInput a seed r.1 p) ∧
      (∀ i : Fin 5, CheckpointInitialWalk.path q (rawInput a seed r.1 p) i.castSucc = CheckpointInitialWalk.path p (rawInput a seed r.1 p) i.castSucc) ∧
      (let c := ch a seed (leafOracle a seed p) r.1
       let d := ch a seed (leafOracle a seed q) r.1
       d.α = c.α ∧ d.βlo = c.βlo ∧ d.γ = g) ∧
      ∀ t : Submission a seed, result A (environment a seed q) = some t →
        ¬escape a seed A q → rawInput a seed t.1 q = (rawInput a seed r.1 p) →
        let c := ch a seed (leafOracle a seed p) r.1
        let d := ch a seed (leafOracle a seed q) t.1
        d.α = c.α ∧ d.βlo = c.βlo ∧ d.γ = g ∧
          (statement a seed r.1 = statement a seed t.1 ∨
            CheckpointTerminalRows.DigestCollision a seed r.1 t.1) :=
  Restoration.gamma a seed A p r hit clean good

theorem permutation_restoration_cap_at_target : capLoss (2^100) < 1/2^152 :=
  Restoration.cap_at_target

end ProtogaLattice.Claims.Security
