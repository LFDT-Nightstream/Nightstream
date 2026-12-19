import ProtogaLattice.Proofs.History.Checkpoint.Replay.SharedProbe

/-! # Iterating the shared opening search with the original claim -/

namespace ProtogaLattice.Exec.IVC.CheckpointReplayCache
open AdaptiveFoldGame CheckpointBlockWork CheckpointReachedPair CheckpointHistoryReplay LaneCost
  HistoryChainSoundness Protocols.IVC CheckpointBlockChosen
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "world" => CheckpointDeployedWorld.world

variable (k : KeyInput) (c : Limits) (L : ℕ)
abbrev BatchTape (d : ℕ) := CheckpointCheckedHistory.Coins (fun _ => c) (fun _ => 7) d

noncomputable def drive : (d : ℕ) → Stage k → BatchTape c d → Stage k
  | 0,stage,_ => stage
  | d+1,stage,(b,rest) => drive d (advance k stage c L 7 b) rest

theorem drive_bound (d : ℕ) (stage : Stage k) (t : BatchTape c d) (S : ℕ) (h : MixedBound stage S) :
    MixedBound (drive k c L d stage t) (S + d * (7*L)) := by
  induction d generalizing stage S with
  | zero => simpa [drive] using h
  | succ d ih =>
    obtain ⟨b,rest⟩ := t
    rw [drive,Nat.succ_mul,← Nat.add_assoc,Nat.add_right_comm]
    exact ih _ rest _ (advance_bound k stage c L S h 7 b)

attribute [local irreducible] advance
theorem drive_safe (d : ℕ) (stage : Stage k) (t : BatchTape c d)
    (inv : Invariant 64 (stateAt k stage world)) :
    let final := stateAt k (drive k c L d stage t) world
    Invariant 64 final ∧ final.2.1 = (stateAt k stage world).2.1 := by
  induction d generalizing stage with
  | zero => exact ⟨inv,rfl⟩
  | succ d ih =>
    obtain ⟨b,rest⟩ := t
    have same := advance_value k stage c L world 7 b
    have valid : Invariant 64 (stateAt k (advance k stage c L 7 b) world) := by
      rw [same]
      exact CheckpointCheckedStage.safe_step k stage c _ 64 7 b inv
    have child := ih _ rest valid
    refine ⟨child.1,child.2.trans ?_⟩
    exact (congrArg Prod.fst (eq_of_heq (Sigma.mk.inj same).2)).trans
      (CheckpointCheckedStage.same_claim k stage c (allowance k stage L world) 7 b)

variable (A : CheckpointClearHistory.Producer k)
local notation "first" => CheckpointClearHistory.start k A
local notation "claim" => CheckpointClearHistory.original k A world
local notation "seed" => List.ofFn k.seed

attribute [local irreducible] drive
theorem history (S : ℕ) (h : MixedBound A S) (accepted : clearAccepts k.app seed claim)
    (t : BatchTape c 64) :
    let last := drive k c L 64 first t
    let final := stateAt k last world
    MixedBound last (S + 448 * L) ∧ final.2.1 = claim ∧
      ∀ e, final.2.2 = .done e →
        e.Valid k.lane.scheme (k.app.relation seed) claim ∧ Reached k.app seed claim (.done e) := by
  let final := stateAt k (drive k c L 64 first t) world
  have origin := CheckpointClearHistory.start_value k A world
  have init : Invariant 64 (stateAt k first world) := by
    rw [origin]
    exact initial _ (ClearVerifierDepth.accepted_steps _ _ _ accepted) accepted
  obtain ⟨inv,same⟩ := drive_safe k c L 64 first t init
  have root := same.trans (congrArg Prod.fst (eq_of_heq (Sigma.mk.inj origin).2))
  change final.2.1 = claim at root
  have calls := drive_bound k c L 64 first t S (CheckpointClearHistory.start_budget k A S h)
  rw [← Nat.mul_assoc] at calls
  refine ⟨calls,root,?_⟩
  intro e done
  have good := inv.2
  have reached := inv.1
  change final.2.2.Good k.lane.scheme (k.app.relation seed) 64 final.2.1 at good
  change Reached k.app seed final.2.1 final.2.2 at reached
  change final.2.2 = .done e at done
  rw [root,done] at good reached
  exact ⟨good,reached⟩

end ProtogaLattice.Exec.IVC.CheckpointReplayCache
