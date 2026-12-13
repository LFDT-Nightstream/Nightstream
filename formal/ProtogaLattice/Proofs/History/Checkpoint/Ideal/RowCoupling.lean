import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowSampler

/-! # Lifting a finite report to a legal completion tape of the same selected visit -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointPermutation (Block)
open CheckpointPairFuel (limit)
open CheckpointFullOutput (blockCodec)
open HistoryFoldCollision FinalResponse
open Restoration (selection reading)
open Lazy (Saved joinSaved)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d : ℕ)
local notation "V" => visited a seed A slack m
local notation "P" => pick a seed A slack m
local notation "front" => scan a seed A slack m
local notation "back" => replay a seed A slack m
local notation "readAt" => read a seed A slack m
variable (k : VisitKey) (i : Sample slack m)
local notation "obs" => snapshot a seed A slack m k
local notation "coins" => Coins slack m N d
local notation "privateDraw" => draw a seed A slack m N d k
local notation "searchAt" => seek V P n k
local notation "T" => ReturnTape a seed A slack m n k
open Lazy (walkRows withAbort)
attribute [local irreducible] result within Finset.expect
variable (L : ℕ) (u : Retry.Tape (Coins slack m N d) n)
local notation "driver" => program a seed A slack m n N d L

theorem lift_report (e : ReturnProof a seed) (out : ((driver) i.2 u).run i.1 = some e) :
    ∃ h, P i = some h ∧ ∃ t : ReturnTape a seed A slack m n h,
      within a seed A slack m n h i L t = some e := by
  cases hit : P i with
  | none => rw [program_none a seed A slack m n N d i L u hit] at out; contradiction
  | some h =>
    rw [program_eq a seed A slack m n N d h i L u hit] at out
    split at out
    next fits =>
      have live := active_pool V h i (cover a seed A slack m i h hit)
      let obs' := snapshot a seed A slack m h
      let probe' := draw a seed A slack m N d h
      cases found : walkRows probe' n u (L-(front i + back i)) with
      | none => rw [found] at out; contradiction
      | some v =>
        obtain ⟨t,same⟩ := walk_support n probe' obs'
          (in_pool a seed A slack m N d h i hit) u _ v found
        refine ⟨h,rfl,t,?_⟩
        rw [← ideal_eq a seed A slack m n h i t L fits,same]
        rw [found] at out
        exact out
    next => contradiction

theorem original (e : ReturnProof a seed) (out : ((driver) i.2 u).run i.1 = some e) :
    ∃ r, result A (environment a seed i.1) = some r ∧ Proves (statement a seed r.1) e := by
  obtain ⟨h,hit,t,eq⟩ := lift_report a seed A slack m n N d i L u e out
  exact (delivered a seed A slack m n h i L t hit e eq).2

noncomputable def miss (r : Reply a seed) (v : Reply a seed) :=
  indicator (finish r (some v) = none)

theorem miss_eq (r : Reply a seed) (v : Option (Reply a seed)) :
    withAbort (miss a seed r) v = indicator (finish r v = none) := by
  cases v with
  | none => simp [withAbort,finish,indicator]
  | some => rfl

theorem finite_miss (hit : P i = some k) (fits : front i + back i ≤ L)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) :
    (𝔼 t, indicator (((driver) i.2 t).run i.1 = none)) ≤
      (𝔼 t, indicator (within a seed A slack m n k i L t = none)) +
      fee N m d * 𝔼 t, (spent a seed A slack m n k t:ℝ) := by
  have live := active_pool V k i (cover a seed A slack m i k hit)
  have cost := Lazy.walk_transfer privateDraw (obs) (miss a seed (readAt i)) (fee N m d)
    (fee_nonneg m N d) (draw_bound a seed A slack m N d k i hit budget)
    (fun r => by unfold miss indicator; split <;> norm_num) n (L - (front i + back i))
  have test : (fun j => ((obs) j).1.isSome) = returns V P k :=
    funext (selects a seed A slack m k)
  rw [test] at cost
  simp_rw [miss_eq,ideal_eq a seed A slack m n k i _ L fits] at cost
  simp_rw [program_eq a seed A slack m n N d k i L _ hit,ite_eq_left fits]
  exact cost

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
