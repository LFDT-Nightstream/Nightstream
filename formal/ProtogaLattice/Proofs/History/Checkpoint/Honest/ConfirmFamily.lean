import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmReduction

/-! # A reference family may choose its four inputs after setup and private coins -/

namespace ProtogaLattice.Exec.IVC.HistoryHonest
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  InteractiveGame InteractiveGame.Checkpoint InteractiveGame.Checkpoint.Ideal.Byte
  InteractiveGame.Checkpoint.Ideal.Byte.Lazy Kind14Verifier CheckpointBlockWork CheckpointVerifierBudget
open CheckpointBlockChosen (World)
open SeededRecursiveUpdate (Seed)
open Rows.Sampler (confirmedRun confirmedRate confirmedLimit randomWidth limitedLoss)
open Delivery (Family ProducerBound acceptedMass average witnesses Opens)
open Delivery.Confirmed (openings)
open Finset Fintype
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
attribute [local irreducible] result confirmedRun Finset.expect limitedLoss Restoration.finiteLoss
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (ps : (a.lane seed).ProverState)
local notation "A" => producer a seed ps

theorem exact_confirmed (m n d L B h ticks : ℕ) (p : World) (w : Word (randomWidth B 16 h))
    (g : CheckpointGamma.E) (e : ReturnProof a seed)
    (out : confirmedRun a seed A 16 m n (2^20) d L B 16 h p w ticks = some (some (g,e))) :
    e = .inl (.inl (ps.run.w,ps.w)) := by
  have guard := profile_budget a seed ps
  obtain ⟨room,old,hit⟩ := Rows.Sampler.confirmed_source a seed A 16 m n (2^20) d L B 16 h p w ticks g e guard out
  obtain ⟨r,first,clean,_,z,second,_⟩ :=
    Rows.Sampler.random_return a seed A 16 m n (2^20) d L B 16 h guard p w _ g old hit
  have got := Rows.Sampler.confirmed_hit a seed A 16 m n (2^20) d L B 16 h p w _ g old guard hit r z first clean second
  rw [result] at first second
  change Returned a seed (environment a seed p) A r at first
  change Returned a seed (environment a seed (Restoration.edit (CheckpointInitialBlock.rawInput a seed r.1 p) p g)) A z at second
  rw [Nat.add_sub_of_le room,out,Rows.Sampler.keep_report a seed r z old
    (same_statement a seed ps _ _ r z first second)] at got
  have same := (Prod.mk.inj (Option.some.inj (Option.some.inj got))).2
  exact same.trans (evidence a seed ps 16 m n (2^20) d L p B _ _
    (Rows.Sampler.random_parts a seed A 16 m n (2^20) d L B 16 h guard p w _ g old hit).2)

theorem confirmed_opens (m n d L B h ticks : ℕ) (δ : ℝ)
    (enough : confirmedLimit (2^20) n L B 16 h ≤ ticks)
    (price : limitedLoss (2^20) 16 m n d L B + Restoration.finiteLoss (2^20) 16 h ≤ δ)
    (ok : ∀ p : World, (result A (environment a seed p)).isSome = true) :
    1 - δ ≤ confirmedRate a seed A 16 m n (2^20) d L B 16 h ticks
      (fun r e => Opens r (witnesses e)) := by
  have guard := profile_budget a seed ps
  have bound := Rows.Sampler.confirmed_success a seed A 16 m n (2^20) d L B 16 h ticks guard
    (by decide +kernel) enough
  simp only [ok,indicator,ite_true,Fintype.expect_const] at bound
  unfold confirmedRate
  refine le_trans ((sub_le_sub le_rfl price).trans bound) ?_
  refine expect_le_expect fun p _ => expect_le_expect fun w _ => ?_
  unfold indicator
  split
  next success =>
    obtain ⟨g,e,out⟩ := success
    rw [exact_confirmed a seed ps m n d L B h ticks p w g e out] at out
    obtain ⟨r,hit,pair,_⟩ := Rows.Sampler.confirmed_opening a seed A 16 m n (2^20) d L B 16 h
      guard p w ticks g _ out
    rw [out,ite_eq_left (by exact ⟨r,_,hit,rfl,pair⟩)]
  · split <;> norm_num

variable {b : ℕ} (input : Seed → Word b → Fin 4 → Fin Params.v1Modulus) (i : ℕ)

noncomputable def afterSetup : Family b := fun z t =>
  ⟨reference,producer reference (List.ofFn z) (stateAfter z (input z t) i)⟩

theorem setup_budget : ProducerBound (afterSetup input i) 978961 := by
  intro z t
  have h := producer_bound reference (List.ofFn z) (stateAfter z (input z t) i)
  have width : (reference.lane (List.ofFn z)).dk.cs.w = 4 := rfl
  simp only [rowCost,width] at h
  exact monoBudget _ h (by decide +kernel)

variable (hi : i < 64)
include hi

theorem setup_accept : average (afterSetup input i) acceptedMass = 1 := by
  unfold average acceptedMass
  simp only [afterSetup,selected_accept _ _ i hi,indicator,ite_true,Fintype.expect_const]

theorem setup_openings (m n d L B h ticks : ℕ) (δ : ℝ)
    (enough : confirmedLimit (2^20) n L B 16 h ≤ ticks)
    (price : limitedLoss (2^20) 16 m n d L B + Restoration.finiteLoss (2^20) 16 h < δ) :
    1 - δ < openings (afterSetup input i) 16 m n (2^20) d L B 16 h ticks := by
  unfold openings average
  refine lt_of_lt_of_le (sub_lt_sub_left price 1) ?_
  refine le_expect univ_nonempty fun z _ => le_expect univ_nonempty fun t _ => ?_
  exact confirmed_opens reference (List.ofFn z) (stateAfter z (input z t) i) m n d L B h ticks _
    enough le_rfl (selected_accept z _ i hi)

theorem setup_reference :
    let F := afterSetup input i
    ProducerBound F 978961 ∧ average F acceptedMass = 1 ∧
      1 - 3/2000 < openings F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^68) ∧
      1 - 1/2^100 < openings F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^161) :=
  ⟨HistoryHonest.setup_budget input i,HistoryHonest.setup_accept input i hi,
    HistoryHonest.setup_openings input i hi _ _ _ _ _ _ _ _
      Rows.Sampler.observed_limits.2.1.le Rows.Sampler.packet_margin.2,
    HistoryHonest.setup_openings input i hi _ _ _ _ _ _ _ _
      HistoryHonest.confirmed_limits.1.le Rows.Sampler.random_guarded_loss⟩

end ProtogaLattice.Exec.IVC.HistoryHonest
