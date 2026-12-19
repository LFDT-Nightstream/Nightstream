import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RandomProfile

/-! # Both returns refer to the same original verified submission -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open Lazy (Word Source)
open Restoration (GammaWords decodeTape gammaLimit gammaClock finiteLoss)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d L B s h : ℕ)
open HistoryFoldCollision
open CheckpointBlockChosen (escape)
open CheckpointInitialBlock (rawInput)
open CheckpointRoundCausal (ch)
open CheckpointBlockLeaf (leafOracle)
attribute [local irreducible] result Finset.expect randomRun compact Restoration.program randomSplit

theorem random_guarded (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) (2^20)) :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - 1/2^100 ≤
      𝔼 p : World, 𝔼 w, indicator (∃ g e, randomRun a seed A 16 (2^142) (2^142) (2^20)
        3 (2^147) (2^158+2^151) 16 (2^136) p w (2^161) = some (some g,some (some e))) :=
  (sub_le_sub le_rfl random_guarded_loss.le).trans
    (random_success a seed A 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
      budget (by decide +kernel) (2^161) random_limits.2.1.le)

theorem random_parts (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (p : World) (w : Word (randomWidth B s h)) (ticks : ℕ) (g : E) (e : ReturnProof a seed)
    (hit : randomRun a seed A slack m n N d L B s h p w ticks = some (some g,some (some e))) :
    let parts := randomSplit B s h w
    ((Restoration.program a seed A h (decodeTape s h parts.1)).run p).1 = some g ∧
      compact a seed A slack m n N d L p B parts.2 = some (some e) := by
  obtain ⟨u,_,eq⟩ := random_cutoff a seed A slack m n N d L B s h budget p w
  rw [eq] at hit
  split at hit
  · exact Prod.mk.inj (Option.some.inj hit)
  · exact nomatch hit

theorem random_return (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (p : World) (w : Word (randomWidth B s h)) (ticks : ℕ) (g : E) (e : ReturnProof a seed)
    (hit : randomRun a seed A slack m n N d L B s h p w ticks = some (some g,some (some e))) :
    ∃ r, result A (environment a seed p) = some r ∧ ¬escape a seed A p ∧ Proves (statement a seed r.1) e ∧
      let x := rawInput a seed r.1 p
      let q := Restoration.edit x p g
      ∃ z, result A (environment a seed q) = some z ∧ ¬escape a seed A q ∧
        RoK.Agrees q (visitKey a seed A p x).2 ∧ rawInput a seed z.1 q = x ∧
        visitKey a seed A q (rawInput a seed z.1 q) = visitKey a seed A p x ∧
        (let c := ch a seed (leafOracle a seed p) r.1
         let d := ch a seed (leafOracle a seed q) z.1
         d.α = c.α ∧ d.βlo = c.βlo ∧ d.γ = g ∧ c.γ ≠ g) ∧
        (statement a seed r.1 = statement a seed z.1 ∨
          CheckpointTerminalRows.DigestCollision a seed r.1 z.1) := by
  obtain ⟨gamma,out⟩ := random_parts a seed A slack m n N d L B s h budget p w ticks g e hit
  obtain ⟨r,ok,clean,other⟩ := Restoration.program_return a seed A h p _ g gamma
  obtain ⟨y,hits,proof⟩ := compact_original a seed A slack m n N d L p B _ e out
  have same := Option.some.inj (hits.symm.trans ok)
  subst y
  exact ⟨r,ok,clean,proof,other⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
