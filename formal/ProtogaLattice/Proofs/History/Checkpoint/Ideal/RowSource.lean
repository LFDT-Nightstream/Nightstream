import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowRequests

/-! # Public replay and conditional private requests on one stream -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointPermutation (Block)
open Lazy (Demand Source BitSource)
open Lazy.Source (stream)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d : ℕ)
local notation "u" => 320+slack
local notation "v" => 1024*d
local notation "coins" => Coins slack m N d
local notation "report" => Option (ReturnProof a seed)
open CheckpointPairFuel (cutoff cutoff_value)
open CheckpointReplayCache (record)
open RoK (OracleComp)
variable (L : ℕ) (p : World)

def reserve (slack m d L : ℕ) := (320+slack)*m + 1024*d*L + (320+slack)*m

noncomputable def requests : BitSource slack d report :=
  (stream (Demand.publicRows p (originalPlan a seed A slack m) L)).bind fun
    | some (some (k,r),left) => attempts a seed A slack m N d k r n left
    | _ => .finish none

local notation "tree" => requests a seed A slack m n N d L p

theorem requests_fit : Source.Fits u v (tree) (reserve slack m d L) := by
  refine Demand.public_fits _ _ p _ L (u*m) _ _ ?_ (fun _ => trivial) (le_refl _)
  intro x left i room
  cases x with
  | none => trivial
  | some z => exact attempts_fit a seed A slack m n N d z.1 z.2 left i room

attribute [local irreducible] Finset.expect start originalPlan attempts retry finish

theorem requests_law (g : report → ℝ) :
    (tree).law u v (fun e _ => g e) =
      𝔼 b : Bits slack m, 𝔼 t : Retry.Tape coins n, g ((program a seed A slack m n N d L b t).run p) := by
  rw [requests,Source.law_bind,Source.stream_law]
  refine expect_congr rfl fun b _ => ?_
  have unit (f : Retry.Tape (Lazy.Packet 1024 d) 0 → ℝ) : (𝔼 s, f s) = f () := by
    have h (s : Retry.Tape (Lazy.Packet 1024 d) 0) : f s = f () := by cases s; rfl
    simp only [h,Fintype.expect_const]
  erw [unit,Demand.public_value,original_plan]
  dsimp only
  let c := start a seed A slack m b
  let log := (some <$> record c : OracleComp Block Block _)
  have size : (log.trace p).length = (c.trace p).length := by
    rw [OracleComp.trace_map,(CheckpointReplayCache.recorded p c).2]
  by_cases ok : (c.trace p).length ≤ L
  · have eq := cutoff_value p L log (size.trans_le ok)
    unfold log at eq
    rw [OracleComp.run_map,(CheckpointReplayCache.recorded p c).1] at eq
    unfold c at eq ok
    simp only [ite_eq_left ok,program,OracleComp.run_map,eq,Option.bind_some]
    cases (start a seed A slack m b).run p with
    | none => simp [Source.law]
    | some z => exact attempts_law a seed A slack m n N d z.1 z.2 _ g
  · have eq := CheckpointCappedStage.exhausted p L log (by rw [size]; omega)
    unfold log c at eq
    unfold c at ok
    simp [ok,program,eq,Source.law]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
