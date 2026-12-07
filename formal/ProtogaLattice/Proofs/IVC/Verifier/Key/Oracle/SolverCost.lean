import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Tape
import ProtogaLattice.Implementation.Machines.Tapes.ConstantOutput
import ProtogaLattice.Implementation.Machines.Bytecode.MachineOutput

/-! # Solver work under the deployed and programmed word oracles -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleSolverCost

open IdealDR011 KeyOracleGame KeyOracleSimulator KeyOracleWordSolver OracleComp KeyOracleProgramming Protocols.IVC

private def otherSeed (s : SetupSeed) : SetupSeed := fun _ => if s 0 = 0 then 1 else 0
private def address (s : SetupSeed) : OracleInput := oracleInput (otherSeed s) (0,0)

private theorem off_domain (s : SetupSeed) : decode s (address s) = none := by
  cases h : decode s (address s) with
  | none => rfl
  | some e =>
    have eqn := oracleInput_joint_injective (a₁ := (s,e)) (a₂ := (otherSeed s,(0,0))) ((decode_entry ..).mp h)
    have first := congrArg (fun p : SetupSeed × Entry => p.1 0) eqn
    change s 0 = (if s 0 = 0 then 1 else 0) at first
    split at first
    next hz => rw [hz] at first; contradiction
    next hn => exact (hn first).elim

attribute [local irreducible] shakeWords address

private def solver (n : ℕ) : Family (fun _ => 0) := fun s _ =>
  .queryBind (address s) fun r => pure (if r 0 = shakeWords (address s) 0 then [] else List.replicate n true)

private theorem same (n : ℕ) : represents (solver n) (fun _ _ => []) := by
  intro s r
  change (if shakeWords (address s) 0 = shakeWords (address s) 0 then [] else _) = _
  simp

private theorem calls (n : ℕ) : rawCalls (solver n) 1 := by
  intro s r t
  change (runLog ⟨t⟩ (.queryBind (address s) _)).length ≤ 1
  exact le_rfl

private theorem output (n : ℕ) (s : SetupSeed) (r : KeyOracleSolution.Tapes (fun _ => 0) s)
    (key : KeyCoefficients) (w : Stream) :
    KeyOracleTape.tapeRun s key (KeyOracleTape.limit 1 (solver n s r)) (fun _ : Fin 1 => w) =
      (if w 0 = shakeWords (address s) 0 then [] else List.replicate n true) := by
  change (if (match decode s (address s) with
    | some e => replaceWords w (key e)
    | none => w) 0 = shakeWords (address s) 0 then [] else _) = _
  rw [off_domain]


private theorem mean_length (n : ℕ) (s : SetupSeed) (r : KeyOracleSolution.Tapes (fun _ => 0) s)
    (key : KeyCoefficients) :
    Fintype.card Stream * n ≤ 2 * ∑ w : Stream,
      (KeyOracleTape.tapeRun s key (KeyOracleTape.limit 1 (solver n s r)) (fun _ : Fin 1 => w)).length := by
  let cost := fun w : Stream =>
    (KeyOracleTape.tapeRun s key (KeyOracleTape.limit 1 (solver n s r)) (fun _ : Fin 1 => w)).length
  let shift := Equiv.addRight (fun _ : Position => (1 : Word))
  have pair (w : Stream) : n ≤ cost w + cost (shift w) := by
    dsimp only [cost]
    rw [output,output]
    by_cases h : w 0 = shakeWords (address s) 0
    · have ne : shift w 0 ≠ shakeWords (address s) 0 := by
        rw [← h]
        change w 0 + 1 ≠ w 0
        intro eqn
        have bad : (1 : Word) = 0 := add_left_cancel (eqn.trans (add_zero _).symm)
        exact (by decide : (1 : Word) ≠ 0) bad
      simp [h,ne]
    · simp [h]
  change Fintype.card Stream * n ≤ 2 * ∑ w, cost w
  calc
    _ = ∑ _ : Stream, n := (Finset.sum_const _).symm
    _ ≤ ∑ w, (cost w + cost (shift w)) := Finset.sum_le_sum fun w _ => pair w
    _ = _ := Finset.sum_add_distrib
    _ = (∑ w, cost w) + ∑ w, cost w := congrArg ((∑ w, cost w) + ·) (Equiv.sum_comp shift cost)
    _ = _ := (two_mul _).symm

open Turing in
def WithinBudget (inputSize control time : ℕ) (f : Stream → List Bool) : Prop :=
  ∃ (m : TM2ComputableAux (Option Bool) Bool) (input : Stream → List (Option Bool)) (steps : Stream → ℕ),
    controlSize m.tm ≤ control ∧ (∀ w, (input w).length ≤ inputSize) ∧
    (∀ w, Nonempty (TM2OutputsInTime m.tm ((input w).map m.inputAlphabet.symm)
      (some ((f w).map m.outputAlphabet.symm)) (steps w))) ∧
    (∑ w, steps w) ≤ Fintype.card Stream * time

private theorem sum_allowance {ι : Type} [Fintype ι] (steps : ι → ℕ) (inputSize control : ℕ) :
    (∑ w, (inputSize + steps w*control)) = Fintype.card ι * inputSize + (∑ w, steps w)*control := by
  rw [Finset.sum_add_distrib,Finset.sum_const,Finset.card_univ,nsmul_eq_mul,Finset.sum_mul]
  rfl

theorem written {inputSize control time : ℕ} {f : Stream → List Bool}
    (bounded : WithinBudget inputSize control time f) :
    ∑ w, (f w).length ≤ Fintype.card Stream * (inputSize+time*control) := by
  obtain ⟨m,input,steps,hc,hlen,run,avg⟩ := bounded
  have each (w : Stream) : (f w).length ≤ inputSize + steps w*control := by
    obtain ⟨hw⟩ := run w
    have size := outputs_length_le m.tm hw
    simp only [List.length_map] at size
    exact size.trans (Nat.add_le_add (hlen w) (Nat.mul_le_mul_left _ hc))
  calc
    _ ≤ ∑ w, (inputSize + steps w*control) := Finset.sum_le_sum fun w _ => each w
    _ = _ := sum_allowance steps inputSize control
    _ ≤ _ := by
      rw [Nat.mul_add,←Nat.mul_assoc]
      exact Nat.add_le_add_left (Nat.mul_le_mul_right _ avg) _

theorem separation (inputSize control time : ℕ) :
    (ConstantOutput.profile 0).Admits (fun _ => 0) (fun _ _ => []) ∧
    ∃ B : Family (fun _ => 0), represents B (fun _ _ => []) ∧ rawCalls B 1 ∧
      ∀ s r key, ¬ WithinBudget inputSize control time (fun w =>
        KeyOracleTape.tapeRun s key (KeyOracleTape.limit 1 (B s r)) (fun _ : Fin 1 => w)) := by
  let n := 2*(inputSize+time*control)+1
  refine ⟨ConstantOutput.admitted [],solver n,same n,calls n,?_⟩
  intro s r key small
  have h := (mean_length n s r key).trans (Nat.mul_le_mul_left 2 (written small))
  have pos : 0 < Fintype.card Stream := Fintype.card_pos
  have large : Fintype.card Stream * (2*(inputSize+time*control)) < Fintype.card Stream * n :=
    Nat.mul_lt_mul_of_pos_left (Nat.lt_succ_self _) pos
  rw [Nat.mul_left_comm 2 (Fintype.card Stream)] at h
  exact (Nat.not_lt_of_ge h) large

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleSolverCost
