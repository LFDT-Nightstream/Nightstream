import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Producer
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.TabulatedPrice

/-! # Charging repeated machine calls on adaptive permutation replies -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Producer

open Protocols.IVC Kind14History CheckpointChosenApplication CheckpointChosenTape
open CheckpointPermutation (Block)
open CheckpointBlockChosen (World)
open scoped Classical BigOperators
local notation "fixed" => CheckpointDeployedWorld.world

open TabulatedControl

def reserve (p : MachineProfile) : ℕ → ℕ → ℕ
  | 0, _ => 0
  | q+1, n =>
    let m := n + 1024
    1 + p.tape.eval m + p.time.eval m * 2 ^ p.tape.eval m + reserve p q m

def cost (p : MachineProfile) (q : ℕ) := price p + reserve p q 256

variable {p : MachineProfile} {bits : ℕ → ℕ} {A : Run bits}

def steps (C : ExpectedTime p.time bits A) {n : ℕ} (r : Fin n → Bool) :
    ℕ → List Bool → (Block → Block) → ℕ
  | 0, x, _ => C.steps x (reuse r _)
  | q+1, x, P =>
    C.steps x (reuse r _) +
      match read (A x (reuse r _)) with
      | none => 0
      | some ask =>
        let y := x ++ word (P ask)
        1 + bits y.length + steps C r q y P

variable (C : ExpectedTime p.time bits A) {n : ℕ} (r : Fin n → Bool) (q : ℕ)
  (x : List Bool) (P : Block → Block)

theorem steps_le (tape : ∀ n, bits n ≤ p.tape.eval n) :
    steps C r q x P ≤ C.steps x (reuse r _) + reserve p q x.length := by
  induction q generalizing x with
  | zero => simp only [steps,reserve,Nat.add_zero,le_refl]
  | succ q ih =>
    rw [steps,reserve]
    apply Nat.add_le_add_left
    split
    · exact Nat.zero_le _
    next ask _ =>
      let y := x ++ word (P ask)
      have len : y.length = x.length + 1024 := by simp [y,word_length]
      have hard := (Finset.single_le_sum (f := C.steps y) (fun _ _ => Nat.zero_le _)
        (Finset.mem_univ (reuse r (bits y.length)))).trans (C.expected y)
      have time := hard.trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide : 0 < 2) (tape y.length)))
      have h := ih y
      change 1 + bits y.length + steps C r q y P ≤ _
      rw [←len]
      have := tape y.length
      omega

theorem emits (size : TabulatedControl.size C.machine.tm ≤ p.control) :
    ((play A r q x).run P).length ≤ steps C r q x P * outputRate p.control := by
  have localSize (y : List Bool) :
      (A y (reuse r _)).length ≤ C.steps y (reuse r _) * outputRate p.control := by
    obtain ⟨h⟩ := C.computes y (reuse r _)
    have bound := output_length_le C.machine (states_ge_two C) h
    rw [List.length_map] at bound
    exact bound.trans (Nat.mul_le_mul_left _ (by unfold outputRate; omega))
  induction q generalizing x with
  | zero => exact localSize x
  | succ q ih =>
    rw [play,steps]
    split
    · exact (localSize x).trans (Nat.mul_le_mul_right _ (Nat.le_add_right _ _))
    next ask eq =>
      simp only [RoK.OracleComp.run,eq]
      exact (ih (x ++ word (P ask))).trans (Nat.mul_le_mul_right _ ((Nat.le_add_left _ _).trans (Nat.le_add_left _ _)))

theorem expected_steps (tape : ∀ n, bits n ≤ p.tape.eval n) :
    ∑ t : Fin (bits x.length) → Bool, steps C t q x P ≤
      (p.time.eval x.length + reserve p q x.length) * 2 ^ bits x.length := by
  refine (Finset.sum_le_sum (fun t _ => steps_le C t q x P tape)).trans ?_
  simp only [reuse_self,Finset.sum_add_distrib,Finset.sum_const,Finset.card_univ,Fintype.card_fun,
    Fintype.card_fin,Fintype.card_bool,smul_eq_mul,Nat.add_mul]
  rw [Nat.mul_comm _ (reserve p q x.length)]
  exact Nat.add_le_add_right (C.expected x) _

theorem total_work (adm : TabulatedControl.Admits p bits A) :
    ∃ cert : ExpectedTime p.time bits A,
      TabulatedControl.size cert.machine.tm ≤ p.control ∧
      ∀ (seed : List Bool), seed.length = 256 → ∀ O : Block → Block,
        (TabulatedControl.size cert.machine.tm + bits 256) * 2 ^ bits 256 +
          ∑ t : Fin (bits seed.length) → Bool, steps cert t q seed O ≤ cost p q * 2 ^ bits 256 := by
  obtain ⟨tape,cert,size⟩ := adm
  refine ⟨cert,size,fun seed len O => ?_⟩
  have h := expected_steps cert q seed O tape
  rw [len] at h ⊢
  unfold cost price
  rw [Nat.add_assoc (p.control + p.tape.eval 256), Nat.add_mul (p.control + p.tape.eval 256)]
  exact Nat.add_le_add (Nat.mul_le_mul_right _ (Nat.add_le_add size (tape 256))) h

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Producer
