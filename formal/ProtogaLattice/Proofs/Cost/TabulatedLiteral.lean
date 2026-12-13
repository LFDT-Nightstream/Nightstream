import ProtogaLattice.Implementation.Machines.Tapes.ConstantOutput
import ProtogaLattice.Implementation.Machines.Bytecode.TabulatedControl

/-! # Pricing a finite-control machine that writes a preset bit string -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ConstantOutput

open Protocols.IVC TabulatedControl Turing ZeroDepth

private theorem push_bits (out bs : List Bool) (k : eraseMachine.Stmt) :
    statementBits (machine out) (push bs k) = 2 * bs.length + statementBits (machine out) k := by
  induction bs generalizing k with
  | nil => simp [push]
  | cons b bs ih =>
    rw [push,ih (.push true (fun _ => b) k)]
    have cost : tableBits (Nat.card (machine out).σ) (Nat.card ((machine out).Γ true)) = 2 := by
      change tableBits (Nat.card Bool) (Nat.card Bool) = 2
      simp only [Nat.card_eq_fintype_card,Fintype.card_bool]
      decide
    simp only [statementBits,cost,List.length_cons]
    omega

theorem table_size (bs : List Bool) : size (machine bs) = 3 * bs.length + 32 := by
  unfold size
  rw [control]
  change bs.length + 14 + (∑ _ : Unit, statementBits (machine bs)
    (.pop false (fun _ s => s.isSome) (.branch id (.goto fun _ => ()) (push bs .halt)))) + 8 = _
  rw [Finset.sum_const,Finset.card_univ,Fintype.card_unit,one_smul]
  simp only [statementBits]
  with_unfolding_all rw [push_bits bs bs .halt]
  change bs.length + 14 + (tableBits (Nat.card Bool * (Nat.card (Option Bool) + 1)) (Nat.card Bool) +
    (Nat.card Bool + tableBits (Nat.card Bool) (Nat.card Unit) + (2 * bs.length + 0))) + 8 = _
  simp only [Nat.card_eq_fintype_card,Fintype.card_bool,Fintype.card_unit,Fintype.card_option,
    tableBits,show Nat.clog 2 2 = 1 by decide,show Nat.clog 2 1 = 0 by decide]
  omega

noncomputable def tabulated (n : ℕ) : MachineProfile := ⟨3*n+32,0,Polynomial.X+2⟩

noncomputable def certificate (bs : List Bool) :
    ExpectedTime (Polynomial.X+2) (fun _ => 0) (fun _ _ => bs) := by
  refine { machine := ⟨machine bs,Equiv.refl _,Equiv.refl _⟩
           finiteAlphabet := fun k => ?_
           steps := fun x _ => x.length+2
           computes := fun x r => ?_
           expected := fun x => ?_ }
  · cases k
    · exact (inferInstance : Finite (Option Bool))
    · exact (inferInstance : Finite Bool)
  · let s := machineInput x (List.ofFn r)
    have start : initList (machine bs) s = erasing s false := by
      unfold initList erasing
      congr 1
      funext j
      cases j <;> rfl
    refine ⟨TM2TraceGolf.fromIterate (k := s.length+1) ?_ (by simp [s,machineInput])⟩
    change (flip bind (machine bs).step)^[s.length+1] (some (initList (machine bs) (s.map id))) =
      some (haltList (machine bs) (bs.map id))
    erw [List.map_id,List.map_id,start]
    exact steps bs s false
  · simp [Polynomial.eval_add]

theorem preset_admitted (bs : List Bool) :
    TabulatedControl.Admits (tabulated bs.length) (fun _ => 0) (fun _ _ => bs) :=
  ⟨fun _ => Nat.zero_le _,certificate bs,(table_size bs).le⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ConstantOutput
