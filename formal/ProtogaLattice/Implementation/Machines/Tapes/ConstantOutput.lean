import ProtogaLattice.Proofs.History.Extraction.ZeroDepth
import ProtogaLattice.Implementation.Machines.Cost.TM2Trace

/-!
# Finite-control and transition costs of a constant binary output
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ConstantOutput

open Protocols.IVC Turing ZeroDepth

def push : List Bool → eraseMachine.Stmt → eraseMachine.Stmt
  | [], k => k
  | b :: bs, k => push bs (.push true (fun _ => b) k)

abbrev machine (bs : List Bool) : FinTM2 :=
  { eraseMachine with
    m := fun _ => .pop false (fun _ s => s.isSome) (.branch id (.goto fun _ => ()) (push bs .halt)) }

def stackPair (xs : List (Option Bool)) (ys : List Bool) : (b : Bool) → List (eraseMachine.Γ b)
  | false => xs
  | true => ys

theorem push_step (bs : List Bool) (k : eraseMachine.Stmt) (v : Bool) (xs : List (Option Bool)) (ys : List Bool) :
    TM2.stepAux (push bs k) v (stackPair xs ys) = TM2.stepAux k v (stackPair xs (bs ++ ys)) := by
  induction bs generalizing k ys with
  | nil => rfl
  | cons b bs ih =>
    rw [push]
    with_unfolding_all rw [ih (.push true (fun _ => b) k) ys]
    change TM2.stepAux k v _ = TM2.stepAux k v _
    congr 1
    funext j
    cases j <;> rfl

theorem steps (bs : List Bool) (xs : List (Option Bool)) (v : Bool) :
    (flip bind (machine bs).step)^[xs.length+1] (some (erasing xs v)) = some (haltList (machine bs) bs) := by
  induction xs generalizing v with
  | nil =>
    change (machine bs).step (erasing [] v) = _
    have popEmpty : Function.update (stackPair [] []) false [] = stackPair [] [] := by
      funext j
      cases j <;> rfl
    change some (TM2.stepAux (push bs .halt) false (Function.update (stackPair [] []) false [])) = _
    have prepare := congrArg (fun memory => some (TM2.stepAux (push bs .halt) false memory)) popEmpty
    refine prepare.trans ?_
    have execute := push_step bs .halt false [] []
    refine (congrArg some execute).trans ?_
    rw [List.append_nil]
    change some (⟨none, false, stackPair [] bs⟩ : (machine bs).Cfg) = _
    unfold haltList
    congr 2
    funext j
    cases j <;> rfl
  | cons x xs ih =>
    have step : (machine bs).step (erasing (x::xs) v) = some (erasing xs true) := by
      simp [erasing,machine,eraseMachine,FinTM2.step,TM2.step,TM2.stepAux]
      congr 2
      funext j
      cases j <;> rfl
    rw [List.length_cons,Function.iterate_succ_apply]
    change (flip bind (machine bs).step)^[xs.length+1] ((machine bs).step (erasing (x::xs) v)) = _
    rw [step]
    exact ih true

theorem push_size (out : List Bool) (bs : List Bool) (k : eraseMachine.Stmt) :
    statementSize (machine out) (push bs k) = bs.length + statementSize (machine out) k := by
  induction bs generalizing k with
  | nil => simp [push]
  | cons b bs ih => rw [push,ih (.push true (fun _ => b) k)]; simp only [statementSize,List.length_cons]; omega

theorem control (bs : List Bool) : controlSize (machine bs) = bs.length+14 := by
  change Nat.card Bool + Nat.card Unit + Nat.card Bool +
    (∑ b : Bool, Nat.card (bif b then Bool else Option Bool)) +
    (∑ _ : Unit, statementSize (machine bs) (.pop false (fun _ s => s.isSome)
      (.branch id (.goto fun _ => ()) (push bs .halt)))) = _
  simp [statementSize]
  with_unfolding_all rw [push_size bs bs .halt]
  simp [statementSize]
  omega

noncomputable def profile (n : ℕ) : MachineProfile := ⟨n+14,0,Polynomial.X+2⟩

theorem admitted (bs : List Bool) : (profile bs.length).Admits (fun _ => 0) (fun _ _ => bs) := by
  refine ⟨fun _ => Nat.zero_le _,⟨{ machine := ⟨machine bs,Equiv.refl _,Equiv.refl _⟩
                                    finiteAlphabet := fun k => ?_
                                    steps := fun x _ => x.length+2
                                    computes := fun x r => ?_
                                    expected := fun x => ?_ },(control bs).le⟩⟩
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
  · simp [profile,Polynomial.eval_add]

theorem admitted_within (bs : List Bool) (p : MachineProfile) (space : bs.length+14 ≤ p.control)
    (time : ∀ n, n+2 ≤ p.time.eval n) : p.Admits (fun _ => 0) (fun _ _ => bs) := by
  obtain ⟨_,⟨cert,small⟩⟩ := admitted bs
  refine ⟨fun _ => Nat.zero_le _,⟨{cert with expected := ?_},small.trans space⟩⟩
  intro x
  have h := cert.expected x
  simpa only [pow_zero,mul_one] using (h.trans (Nat.mul_le_mul_right _ (by
    simpa only [profile,Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_ofNat] using time x.length)))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ConstantOutput
