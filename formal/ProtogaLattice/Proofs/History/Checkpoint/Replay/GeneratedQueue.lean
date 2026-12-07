import ProtogaLattice.Proofs.History.Checkpoint.Replay.Retry.Driver

/-! # Size and generation cost of a retry queue with shared producer coins -/

namespace ProtogaLattice.Exec.IVC.CheckpointGeneratedQueue
open AdaptiveFoldGame Protocols.IVC Kind14History HistoryAdaptiveFork.ChosenFile
open CheckpointArgumentStateRecord CheckpointRetryDriver Finset Fintype
open scoped BigOperators Classical

variable {bits : ℕ → ℕ} (A : AdaptiveFoldGame.Run bits) {budget : Polynomial ℕ} (S : ExpectedTime budget bits A)

def calls (t : Fin (bits 256) → Bool) (seeds : List Seed) := (seeds.map (generationSteps A S t)).sum

def wire (t : Fin (bits 256) → Bool) (seeds : List Seed) :=
  queue (seeds.map fun z => (z,produced A t z))

theorem generation (seeds : List Seed) :
    (𝔼 t, (calls A S t seeds : ℝ)) ≤ seeds.length * ((budget.eval 256 : ℕ) : ℝ) := by
  induction seeds with
  | nil => simp [calls]
  | cons z zs ih =>
    simp only [calls,List.map_cons,List.sum_cons,Nat.cast_add,expect_add_distrib,List.length_cons,Nat.cast_succ,
      add_mul,one_mul]
    exact (add_le_add (generation_mean A S z) ih).trans_eq (add_comm ..)

theorem wire_size (t : Fin (bits 256) → Bool) (seeds : List Seed) :
    (wire A t seeds).length ≤ 1027*seeds.length + 2*controlSize S.machine.tm*calls A S t seeds := by
  induction seeds with
  | nil => simp [wire,queue,calls]
  | cons z zs ih =>
    obtain ⟨h⟩ := S.computes (seedBits (List.ofFn z)) (producerCoins bits z t)
    have size : (produced A t z).length ≤ controlSize S.machine.tm * generationSteps A S t z := by
      simpa only [produced,generationSteps,Nat.mul_comm,List.length_map] using binary_output_length_le S.machine h
    change (FoldProjectionMachine.frame (refTape (z,produced A t z)) (wire A t zs)).length ≤ _
    simp only [refTape,FramedMSIS.frame_length,seedBits_length,List.length_ofFn,List.length_cons,calls,
      List.map_cons,List.sum_cons,Nat.mul_add,Nat.mul_one,Nat.mul_assoc] at ih ⊢
    omega

theorem width_loss (seeds : List Seed) (extra : ℕ) :
    (𝔼 t, if 1027*seeds.length+extra < (wire A t seeds).length then (1:ℝ) else 0) ≤
      ((2*controlSize S.machine.tm*seeds.length*budget.eval 256 : ℕ) : ℝ)/(extra+1) := by
  let c := 2*controlSize S.machine.tm
  have point (t : Fin (bits 256) → Bool) :
      (if 1027*seeds.length+extra < (wire A t seeds).length then (1:ℝ) else 0)*(extra+1) ≤
        (c : ℝ)*(calls A S t seeds : ℝ) := by
    split
    next large =>
      have h := wire_size A S t seeds
      change _ ≤ 1027*seeds.length+c*_ at h
      rw [one_mul]
      exact_mod_cast (by omega : extra+1 ≤ c*calls A S t seeds)
    next => rw [zero_mul]; positivity
  apply (le_div_iff₀ (by positivity)).mpr
  have avg := expect_le_expect (s := univ) fun t _ => point t
  rw [←expect_mul,←mul_expect] at avg
  exact avg.trans ((mul_le_mul_of_nonneg_left (generation A S seeds) (Nat.cast_nonneg c)).trans_eq
    (by push_cast; dsimp [c]; push_cast; ring))

open CheckpointArgumentKeyRequest (Checked argument)

def disagreement (run check : List Bool → List Bool) (z : Seed) (seeds : List Seed) (t : Fin (bits 256) → Bool) : Prop :=
  ∃ s : Checked, argument s = produced A t z ∧
    check (wire A t (z::seeds)) ≠ result run (s,z) (seeds.map fun w => (w,produced A t w))

theorem clocked (profile : MachineProfile) (run : List Bool → List Bool)
    (admitted : profile.Admits (fun _ => 0) (fun x _ => run x)) :
    ∃ (control : ℕ) (time : Polynomial ℕ), ∀ n extra : ℕ, ∃ check : List Bool → List Bool,
      (ClockedOutput.profile control ((n+1)*time.eval (1027*(n+1)+extra)) 0).Admits
        (fun _ => 0) (fun x _ => check x) ∧
      ∀ (z : Seed) (seeds : List Seed), seeds.length = n →
      (𝔼 t, if disagreement A run check z seeds t then (1:ℝ) else 0) ≤
        ((2*controlSize S.machine.tm*(n+1)*budget.eval 256 : ℕ) : ℝ)/(extra+1) := by
  obtain ⟨m,p,finite,exec⟩ := driver profile run admitted
  refine ⟨controlSize m.tm,per p,fun n extra => ?_⟩
  let width := 1027*(n+1)+extra
  let limit := (n+1)*(per p).eval width
  let check x := ClockedOutput.output m limit (machineInput x [])
  refine ⟨check,?_,?_⟩
  · simpa only [List.ofFn_zero] using ClockedOutput.admits m (controlSize m.tm) limit 0 (fun _ => 0)
      le_rfl finite (fun _ => Nat.zero_le _)
  intro z seeds count
  have chargeBound (t : Fin (bits 256) → Bool) (room : (wire A t (z::seeds)).length ≤ width) :
      ¬disagreement A run check z seeds t := by
    rintro ⟨s,eqn,miss⟩
    let rs := seeds.map fun w => (w,produced A t w)
    have input : source ((s,z),rs) = wire A t (z::seeds) := by
      change FoldProjectionMachine.frame (FoldProjectionMachine.frame _ (argument s)) _ =
        FoldProjectionMachine.frame (FoldProjectionMachine.frame _ (produced A t z)) _
      rw [eqn]
    have bound := charge_le p run (s,z) rs
    have fit := BytePipeline.monotone_eval (per p) (input ▸ room : (source ((s,z),rs)).length ≤ width)
    have size : rs.length = n := by simp [rs,count]
    rw [size] at bound
    obtain ⟨actual⟩ := exec (s,z) rs
    apply miss
    rw [← input]
    exact ClockedOutput.agrees m actual (bound.trans (Nat.mul_le_mul_left _ fit))
  have compare : (𝔼 t, if disagreement A run check z seeds t then (1:ℝ) else 0) ≤
      𝔼 t, if width < (wire A t (z::seeds)).length then (1:ℝ) else 0 := by
    apply expect_le_expect fun t _ => ?_
    by_cases room : (wire A t (z::seeds)).length ≤ width
    · simp [chargeBound t room,Nat.not_lt_of_ge room]
    · simp [Nat.lt_of_not_ge room]; split <;> norm_num
  exact compare.trans (by simpa only [width,List.length_cons,count] using width_loss A S (z::seeds) extra)

end ProtogaLattice.Exec.IVC.CheckpointGeneratedQueue
