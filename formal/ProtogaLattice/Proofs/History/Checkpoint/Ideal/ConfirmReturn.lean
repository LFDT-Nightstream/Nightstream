import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmClock

/-! # Statement agreement or a checked report on the actual original and edited accumulators -/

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
local notation "base" => randomRun a seed A slack m n N d L B s h
open CheckpointRoundCausal (ch)
open CheckpointBlockLeaf (leafOracle)
open Lazy.Delivery (left_running digest_at report_checked reportBytes DigestAt ValidPair)
open CheckpointPhysicalReport (checkBytes)
attribute [local irreducible] result randomRun confirmedRun checkBytes Proves

theorem keep_report (r z : Submission a seed) (e : ReturnProof a seed)
    (same : statement a seed r.1 = statement a seed z.1) :
    prioritize a seed r z e = e := by
  rw [prioritize,ite_eq_left (congrArg laneAccBytes (left_running r.1 z.1 same))]

theorem replace_report (r z : Submission a seed) (e : ReturnProof a seed)
    (ne : r.1.running ≠ z.1.running) :
    prioritize a seed r z e = .inr (r.1,z.1) := by
  rw [prioritize,ite_eq_right (fun eq => ne (LaneCost.VerifierCompact.acc_injective eq))]

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (p : World) (w : Word (randomWidth B s h)) (ticks : ℕ) (g : E)
include budget
local notation "checked" => confirmedRun a seed A slack m n N d L B s h p w

theorem confirmed_return (e : ReturnProof a seed) (out : checked ticks = some (some (g,e))) :
    ∃ r, result A (environment a seed p) = some r ∧ ¬escape a seed A p ∧
      Proves (statement a seed r.1) e ∧
      let x := rawInput a seed r.1 p
      let q := edit x p g
      ∃ z, result A (environment a seed q) = some z ∧ ¬escape a seed A q ∧
        RoK.Agrees q (visitKey a seed A p x).2 ∧ rawInput a seed z.1 q = x ∧
        visitKey a seed A q (rawInput a seed z.1 q) = visitKey a seed A p x ∧
        (let c := ch a seed (leafOracle a seed p) r.1
         let d := ch a seed (leafOracle a seed q) z.1
         d.α = c.α ∧ d.βlo = c.βlo ∧ d.γ = g ∧ c.γ ≠ g) ∧
        (statement a seed r.1 = statement a seed z.1 ∨
          e = .inr (r.1,z.1) ∧ DigestAt a seed r.1.running (reportBytes (some e)) ∧
          ∃ bs, reportBytes (some e) = some bs ∧ checkBytes a seed bs = true) := by
  obtain ⟨room,old,hit⟩ := confirmed_source a seed A slack m n N d L B s h p w ticks g e budget out
  obtain ⟨r,ok,clean,valid,z,other,clear,agree,raw,key,coin,branch⟩ :=
    random_return a seed A slack m n N d L B s h budget p w _ g old hit
  have got := confirmed_hit a seed A slack m n N d L B s h p w _ g old budget hit r z ok clean other
  rw [Nat.add_sub_of_le room,out] at got
  have eq := (Prod.mk.inj (Option.some.inj (Option.some.inj got))).2
  subst e
  rcases branch with same | col
  · rw [keep_report a seed r z old same]
    exact ⟨r,ok,clean,valid,z,other,clear,agree,raw,key,coin,.inl same⟩
  · rw [replace_report a seed r z old col.1]
    have proof : Proves (statement a seed r.1) (.inr (r.1,z.1)) := by
      rw [Proves]
      exact ⟨rfl,col⟩
    exact ⟨r,ok,clean,proof,z,other,clear,agree,raw,key,coin,
      .inr ⟨rfl,digest_at a seed r.1 z.1 r.1 proof,_,rfl,report_checked r.1 _ proof _ rfl⟩⟩

theorem confirmed_opening (pair : Lazy.Delivery.Pair)
    (out : checked ticks = some (some (g,.inl (.inl pair)))) :
    ∃ r, result A (environment a seed p) = some r ∧ ValidPair a seed r.1 pair ∧
      let q := edit (rawInput a seed r.1 p) p g
      ∃ z, result A (environment a seed q) = some z ∧
        statement a seed r.1 = statement a seed z.1 ∧ ValidPair a seed z.1 pair := by
  obtain ⟨r,ok,_,valid,z,other,_,_,_,_,_,branch⟩ :=
    confirmed_return a seed A slack m n N d L B s h budget p w ticks g _ out
  rcases branch with same | ⟨bad,_⟩
  · refine ⟨r,ok,Lazy.Delivery.opening_valid r.1 (.inl pair) valid,z,other,same,?_⟩
    rw [same] at valid
    exact Lazy.Delivery.opening_valid z.1 (.inl pair) valid
  · cases bad

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
