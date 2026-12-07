import ProtogaLattice.Implementation.Machines.Tapes.ConstantOutput

/-! # A fixed two-report extractor for the recursive closure game

HyperNova Lemma 18 and DR-018 A4. The machine reads the last private bit of the
standard framed input. Increasing the number of private bits leaves its finite
control unchanged.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageCoinReporter

open Protocols.IVC Turing ZeroDepth

def scan (out : List Bool) : eraseMachine.Stmt :=
  .peek false (fun _ x => x.isSome) (.branch id
    (.pop false (fun _ x => x.join.getD false) (.goto fun _ => ()))
    (ConstantOutput.push out .halt))

def machine (lo hi : List Bool) : FinTM2 :=
  {eraseMachine with m := fun _ => .branch id (scan hi) (scan lo)}

theorem read_bit (lo hi : List Bool) (v : Bool) (b : Option Bool) (xs : List (Option Bool)) :
    (machine lo hi).step (erasing (b::xs) v) = some (erasing xs (b.getD false)) := by
  cases v <;> simp [machine,scan,erasing,eraseMachine,FinTM2.step,TM2.step,TM2.stepAux]
  all_goals congr 2; funext j; cases j <;> rfl

theorem finish (lo hi : List Bool) (v : Bool) :
    (machine lo hi).step (erasing [] v) = some (haltList (machine lo hi) (if v then hi else lo)) := by
  have stop (bs : List Bool) :
      some (TM2.stepAux (ConstantOutput.push bs .halt) false (ConstantOutput.stackPair [] [])) =
        some (haltList (machine lo hi) bs) := by
    apply (congrArg some (ConstantOutput.push_step bs .halt false [] [])).trans
    simp only [List.append_nil]
    change some (⟨none,false,ConstantOutput.stackPair [] bs⟩ : (machine lo hi).Cfg) = _
    unfold haltList
    congr 2
    funext j; cases j <;> rfl
  cases v
  · exact stop lo
  · exact stop hi

theorem run (lo hi : List Bool) (xs : List (Option Bool)) (b v : Bool) :
    (flip bind (machine lo hi).step)^[xs.length+2] (some (erasing (xs ++ [some b]) v)) =
      some (haltList (machine lo hi) (if b then hi else lo)) := by
  induction xs generalizing v with
  | nil =>
    change ((machine lo hi).step (erasing [some b] v)).bind (machine lo hi).step = _
    rw [read_bit]
    exact finish lo hi b
  | cons x xs ih =>
    rw [List.length_cons,Function.iterate_succ_apply]
    change (flip bind (machine lo hi).step)^[xs.length+2] ((machine lo hi).step (erasing (_ :: _) v)) = _
    rw [read_bit]
    exact ih _

theorem push_size (lo hi out : List Bool) (code : eraseMachine.Stmt) :
    statementSize (machine lo hi) (ConstantOutput.push out code) = out.length + statementSize (machine lo hi) code := by
  induction out generalizing code with
  | nil => simp [ConstantOutput.push]
  | cons b bs ih =>
    with_unfolding_all rw [ConstantOutput.push,ih (.push true (fun _ => b) code)]
    simp only [statementSize,List.length_cons]
    omega

theorem control (lo hi : List Bool) : controlSize (machine lo hi) = lo.length + hi.length + 21 := by
  have size (bs : List Bool) : statementSize (machine lo hi) (scan bs) = bs.length+5 := by
    change 1+(1+(1+1)+statementSize (machine lo hi) (ConstantOutput.push bs .halt)) = _
    rw [push_size lo hi bs .halt]
    simp [statementSize]
    omega
  change Nat.card Bool + Nat.card Unit + Nat.card Bool +
    (∑ b : Bool, Nat.card (bif b then Bool else Option Bool)) +
    (∑ _ : Unit, 1 + statementSize (machine lo hi) (scan hi) + statementSize (machine lo hi) (scan lo)) = _
  simp [size]
  omega

noncomputable def profile (k : ℕ) (lo hi : List Bool) : MachineProfile :=
  ⟨lo.length + hi.length + 21,Polynomial.C (k+1),Polynomial.X + Polynomial.C (k+3)⟩

theorem admitted (k : ℕ) (lo hi : List Bool) :
    (profile k lo hi).Admits (fun _ => k+1) (fun _ t => if t (Fin.last k) then hi else lo) := by
  refine ⟨fun _ => by simp [profile], ?_⟩
  refine ⟨{ machine := ⟨machine lo hi,Equiv.refl _,Equiv.refl _⟩
            finiteAlphabet := fun j => ?_
            steps := fun x _ => x.length+k+3
            computes := fun x r => ?_
            expected := fun x => ?_ },(control lo hi).le⟩
  · cases j
    · exact (inferInstance : Finite (Option Bool))
    · exact (inferInstance : Finite Bool)
  · let before := x.map some ++ [none] ++ (List.ofFn (fun i : Fin k => r i.castSucc)).map some
    let src := machineInput x (List.ofFn r)
    have bytes : src = before ++ [some (r (Fin.last k))] := by
      simp only [src,machineInput,List.ofFn_succ' (f := r),List.concat_eq_append,List.map_append,
        List.map_cons,List.map_nil,before,List.append_assoc]
    have start : initList (machine lo hi) src = erasing src false := by
      unfold initList erasing
      congr 1
      funext j; cases j <;> rfl
    refine ⟨{steps:=before.length+2,evals_in_steps:=?_,steps_le_m:=?_}⟩
    · change (flip bind (machine lo hi).step)^[before.length+2] (some (initList (machine lo hi) (src.map id))) =
        some (haltList (machine lo hi) ((if r (Fin.last k) then hi else lo).map id))
      erw [List.map_id,List.map_id,start,bytes]
      exact run lo hi before _ false
    · simp [before,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm]
  · simp [profile,Nat.mul_comm,Nat.add_assoc]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageCoinReporter
