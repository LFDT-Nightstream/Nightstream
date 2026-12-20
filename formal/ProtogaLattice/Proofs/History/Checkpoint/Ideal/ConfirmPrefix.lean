import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaPrefix
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SamplerPrefix
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmPlan

/-! # Replaying confirmation from tested gamma proposals and consumed sampler bits -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype HistoryFoldCollision
open CheckpointBlockChosen (World Producer escape)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open CheckpointInitialBlock (rawInput)
open Lazy (Word)
open Restoration (confirmLimit confirmClock prioritize edit)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d L B s h : ℕ)
open CheckpointPermutation (Block trace_bound)
open CheckpointNestedBlock (Coin)
open Lazy (Demand Source firstCoins)
open RoK (OracleComp)
open Restoration (GammaWords decodeTape gammaTicks)

open Restoration (fillGamma tested program_prefix)
variable (p : World)

noncomputable def sampled (t : Word B) :=
  (requests a seed A slack m n N d L p).consumed (Equiv.refl (Coin slack)) (Source.packetBits 1024 d) B t

theorem sampler_prefix (t : Word B) :
    let P := samplerReading a seed A slack m n N d L B
    let u := Source.pad B (sampled a seed A slack m n N d L B p t)
    (P u).run p = (P t).run p ∧ (P u).trace p = (P t).trace p := by
  constructor
  · rw [sampler_reading,sampler_reading]
    exact Source.consume_pad _ _ (requests a seed A slack m n N d L p) B t
  · unfold samplerReading sampled requests
    apply Demand.forward_prefix

theorem gamma_prefix (t : GammaWords s h) :
    let P := gammaReading a seed A s h
    let u := fillGamma s h (tested s h t p a seed A)
    (P u).run p = (P t).run p ∧ (P u).trace p = (P t).trace p := by
  have eq := program_prefix s h t p a seed A
  simp only [(gamma_reading a seed A s h p _).1,(gamma_reading a seed A s h p _).2,eq.1,eq.2,and_self]

def refillWord (B s h : ℕ) (g r : List Bool) : Word (randomWidth B s h) :=
  (randomSplit B s h).symm (fillGamma s h g,Source.pad B r)

variable (w : Word (randomWidth B s h))
local notation "parts" => randomSplit B s h w

noncomputable def prefixes :=
  (tested s h (parts).1 p a seed A,sampled a seed A slack m n N d L B p (parts).2)

attribute [local irreducible] gammaReading samplerReading Restoration.confirm randomSplit

theorem plan_prefix :
    let P := confirmPlan a seed A slack m n N d L B s h
    let xs := prefixes a seed A slack m n N d L B s h p w
    let u := refillWord B s h xs.1 xs.2
    (P u).run p = (P w).run p ∧ (P u).trace p = (P w).trace p := by
  have g := gamma_prefix a seed A s h p (parts).1
  have r := sampler_prefix a seed A slack m n N d L B p (parts).2
  simp only [prefixes,refillWord,confirmPlan,Equiv.apply_symm_apply,OracleComp.run_bind,OracleComp.trace_bind,
    g.1,g.2,r.1,r.2,and_self]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
