import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ForwardBits

/-! # Preserve the verified submission in the gamma trace and count public sampler calls -/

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

open Restoration (selection setup resume)
variable (p : World)

noncomputable def gammaReading (t : GammaWords s h) :=
  (Restoration.observed a seed A).bind fun r =>
    (fun z => (r.1,z.1)) <$> (match r.2 with
      | none => (OracleComp.pure (none,0) : OracleComp Block Block (Option E × ℕ))
      | some k => (setup k.1).bind (resume a seed A h (decodeTape s h t) k))

theorem gamma_reading (t : GammaWords s h) :
    let P := Restoration.program a seed A h (decodeTape s h t)
    (gammaReading a seed A s h t).run p = (result A (environment a seed p),(P.run p).1) ∧
      (gammaReading a seed A s h t).trace p = P.trace p := by
  have log : (Restoration.observed a seed A).trace p = (selection a seed A).trace p := by
    rw [Restoration.observed,selection,OracleComp.trace_map,OracleComp.trace_map]
  simp only [gammaReading,Restoration.program,OracleComp.run_bind,OracleComp.trace_bind,
    log,Restoration.observed_run,Restoration.selection_run,OracleComp.run_map,OracleComp.trace_map]
  cases Restoration.selected a seed A p <;> exact ⟨rfl,rfl⟩

noncomputable def samplerReading (t : Word B) : OracleComp Block Block (Option (Option (ReturnProof a seed))) :=
  Demand.forwardBits (Equiv.refl (Coin slack)) (Source.packetBits 1024 d)
    (fun
      | some (some (k,r),left) => attempts a seed A slack m N d k r n left
      | _ => .finish none)
    (originalPlan a seed A slack m) L B t

theorem sampler_reading (t : Word B) :
    (samplerReading a seed A slack m n N d L B t).run p = compact a seed A slack m n N d L p B t := by
  rw [samplerReading,Demand.forward_value]
  rfl

theorem sampler_queries (t : Word B)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) :
    ((samplerReading a seed A slack m n N d L B t).trace p).length ≤
      min L (N + pairCalls a seed A slack m (p,firstCoins slack m t)) := by
  rw [samplerReading]
  refine le_trans (Demand.forward_queries _ _ _ _ _ _ _ _ (Lazy.blankCoins slack m)) ?_
  rw [original_plan,start,OracleComp.trace_bind,List.length_append]
  refine min_le_min le_rfl (Nat.add_le_add (trace_bound p (Restoration.selection_bound a seed A N budget)) ?_)
  cases (selection a seed A).run p with
  | none => exact Nat.zero_le _
  | some k =>
    simp only [OracleComp.trace_map,Restoration.reading]
    exact le_rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
