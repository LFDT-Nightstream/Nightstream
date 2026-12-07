import ProtogaLattice.Proofs.History.Recovery.Evidence.Length

/-!
# Comparing two framed bit strings on a finite machine
-/

namespace ProtogaLattice.Exec.IVC.FramedEqual
open Turing Protocols.IVC Protocols.IVC.FoldProjectionMachine

inductive Stack | input | left | right | out deriving DecidableEq
inductive Phase | prefix | suffix | compare deriving DecidableEq
instance : Fintype Stack := ⟨{.input,.left,.right,.out}, by intro k; cases k <;> decide⟩
instance : Fintype Phase := ⟨{.prefix,.suffix,.compare}, by intro k; cases k <;> decide⟩
abbrev Γ : Stack → Type | .input => Option Bool | _ => Bool
abbrev Reg := Bool × Option Bool × Bool
abbrev Code := TM2.Stmt Γ Phase Reg

def initial : Reg := (true,none,false)
def jump (l : Phase) : Code := .goto fun _ => l

def code : Phase → Code
 | .prefix => .pop .input (fun _ x => (true,x.join,false)) (.branch (fun s => s.2.1.getD false)
     (.pop .input (fun _ x => (true,x.join,false)) (.push .left (fun s => s.2.1.getD false) (jump .prefix)))
     (jump .suffix))
 | .suffix => .pop .input (fun _ x => (true,x.join,false)) (.branch (fun s => s.2.1.isSome)
     (.push .right (fun s => s.2.1.getD false) (jump .suffix)) (jump .compare))
 | .compare => .pop .left (fun s b => (s.1,b,false))
     (.pop .right (fun s b => (s.1 && (s.2.1 == b),none,s.2.1.isSome || b.isSome))
       (.branch (fun s => s.2.2) (jump .compare) (.push .out Prod.fst (.load (fun _ => initial) .halt))))

abbrev machine : TM2ComputableAux (Option Bool) Bool where
  tm := { K := Stack, k₀ := .input, k₁ := .out, Γ := Γ, Γk₀Fin := inferInstanceAs (Fintype (Option Bool)),
          Λ := Phase, main := .prefix, σ := Reg, initialState := initial, m := code }
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _

def mem (x : List (Option Bool)) (a b out : List Bool) : ∀ k, List (Γ k)
  | .input => x | .left => a | .right => b | .out => out

def cfg (l : Phase) (s : Reg) (x : List (Option Bool)) (a b : List Bool) : machine.tm.Cfg :=
  ⟨some l,s,mem x a b []⟩

abbrev Steps (n : ℕ) (from_ to_ : machine.tm.Cfg) :=
  (flip bind machine.tm.step)^[n] (some from_) = some to_

theorem updateIn (x y : List (Option Bool)) (a b o : List Bool) :
    Function.update (mem x a b o) .input y = mem y a b o := by funext k; cases k <;> rfl
theorem updateLeft (x : List (Option Bool)) (a aa b o : List Bool) :
    Function.update (mem x a b o) .left aa = mem x aa b o := by funext k; cases k <;> rfl
theorem updateRight (x : List (Option Bool)) (a b bb o : List Bool) :
    Function.update (mem x a b o) .right bb = mem x a bb o := by funext k; cases k <;> rfl
theorem updateOut (x : List (Option Bool)) (a b o oo : List Bool) :
    Function.update (mem x a b o) .out oo = mem x a b oo := by funext k; cases k <;> rfl

theorem prefixBit (v : Reg) (h : Bool) (xs : List (Option Bool)) (a : List Bool) :
    machine.tm.step (cfg .prefix v (some true :: some h :: xs) a []) =
      some (cfg .prefix (true,some h,false) xs (h::a) []) := by
  change some (TM2.stepAux (code .prefix) _ _) = _
  simp only [code, TM2.stepAux,mem, updateIn, updateLeft, List.head?_cons,List.tail_cons,
    Option.join_some, Option.getD_some, Bool.cond_true, jump]
  rfl

theorem prefix_run (xs ys acc : List Bool) (v : Reg) :
    Steps (xs.length+1) (cfg .prefix v (machineInput (frame xs ys) []) acc [])
      (cfg .suffix (true,some false,false) (machineInput ys []) (xs.reverse ++ acc) []) := by
  induction xs generalizing acc v with
  | nil =>
    change some (TM2.stepAux (code .prefix) _ _) = _
    simp only [code,TM2.stepAux,frame,machineInput,List.map_cons,mem,
      updateIn,jump]
    rfl
  | cons b xs ih =>
    unfold Steps
    rw [List.length_cons,Function.iterate_succ_apply]
    change (flip bind machine.tm.step)^[xs.length+1]
      (machine.tm.step (cfg .prefix v (some true :: some b :: machineInput (frame xs ys) []) acc [])) = _
    rw [prefixBit]
    simpa only [List.reverse_cons,List.append_assoc,List.singleton_append] using ih (b::acc) (true,some b,false)

theorem suffix_run (ys a acc : List Bool) (v : Reg) :
    Steps (ys.length+1) (cfg .suffix v (machineInput ys []) a acc)
      (cfg .compare initial [] a (ys.reverse ++ acc)) := by
  induction ys generalizing acc v with
  | nil =>
    change some (TM2.stepAux (code .suffix) _ _) = _
    simp only [code,TM2.stepAux,mem,
      updateIn,jump]
    rfl
  | cons b ys ih =>
    unfold Steps
    rw [List.length_cons,Function.iterate_succ_apply]
    have step : machine.tm.step (cfg .suffix v (machineInput (b::ys) []) a acc) =
        some (cfg .suffix (true,some b,false) (machineInput ys []) a (b::acc)) := by
      change some (TM2.stepAux (code .suffix) _ _) = _
      simp only [code,TM2.stepAux,machineInput,List.map_cons,mem,
        updateIn,updateRight,jump]
      rfl
    change (flip bind machine.tm.step)^[ys.length+1] (machine.tm.step (cfg .suffix v (machineInput (b::ys) []) a acc)) = _
    rw [step]
    simpa only [List.reverse_cons,List.append_assoc,List.singleton_append] using ih (b::acc) (true,some b,false)

def tally (a b : List Bool) : ℕ := max a.length b.length + 1

theorem compare_step (a b : List Bool) (v : Reg) (more : a ≠ [] ∨ b ≠ []) :
    machine.tm.step (cfg .compare v [] a b) =
      some (cfg .compare (v.1 && (a.head? == b.head?),none,true) [] a.tail b.tail) := by
  have present : (a.head?.isSome || b.head?.isSome) = true := by
    cases a <;> cases b <;> simp_all
  change some (TM2.stepAux (code .compare) _ _) = _
  simp only [code,TM2.stepAux,mem,updateLeft,updateRight,present,Bool.cond_true,jump]
  rfl

theorem compare_done (v : Reg) :
    machine.tm.step (cfg .compare v [] [] []) = some (haltList machine.tm [v.1]) := by
  change some (TM2.stepAux (code .compare) _ _) = _
  simp only [code,TM2.stepAux,mem,updateLeft,updateRight,updateOut,List.head?_nil,List.tail_nil,
    beq_self_eq_true,Bool.and_true,Option.isSome_none,Bool.or_self,Bool.cond_false]
  congr 2
  funext k
  cases k <;> rfl

theorem compare_run (a b : List Bool) (v : Reg) :
    Steps (tally a b) (cfg .compare v [] a b) (haltList machine.tm [v.1 && decide (a=b)]) := by
  by_cases more : a ≠ [] ∨ b ≠ []
  · have tally_step : tally a b = tally a.tail b.tail + 1 := by
      cases a <;> cases b <;> simp_all [tally]
    unfold Steps
    rw [tally_step,Function.iterate_succ_apply]
    change (flip bind machine.tm.step)^[tally a.tail b.tail] (machine.tm.step (cfg .compare v [] a b)) = _
    rw [compare_step a b v more]
    have eq : ((a.head? == b.head?) && decide (a.tail = b.tail)) = decide (a=b) := by
      cases a <;> cases b <;> simp [List.cons.injEq, Bool.beq_eq_decide_eq]
      rfl
    simpa only [Steps,Bool.and_assoc,eq] using compare_run a.tail b.tail (v.1 && (a.head? == b.head?),none,true)
  · have aa : a = [] := by tauto
    have bb : b = [] := by tauto
    subst a; subst b
    change machine.tm.step (cfg .compare v [] [] []) = some (haltList machine.tm [_])
    simpa using compare_done v
termination_by max a.length b.length
decreasing_by cases a <;> cases b <;> simp_all

theorem from_input (bs : List (Option Bool)) :
    initList machine.tm bs = cfg .prefix initial bs [] [] := by
  unfold initList cfg
  congr 1
  funext k
  cases k <;> rfl

theorem steps (x y : List Bool) :
    Steps ((tally x.reverse y.reverse + (y.length+1)) + (x.length+1))
      (initList machine.tm (machineInput (frame x y) [])) (haltList machine.tm [decide (x=y)]) := by
  unfold Steps
  rw [from_input]
  rw [Function.iterate_add_apply,Function.iterate_add_apply]
  have hp := prefix_run x y [] initial
  have hs := suffix_run y x.reverse [] (true,some false,false)
  simp only [Steps,List.append_nil] at hp hs
  rw [hp,hs]
  simpa only [Steps,initial,Bool.true_and,List.reverse_inj] using compare_run x.reverse y.reverse initial

theorem outputs (x y : List Bool) :
    Nonempty (TM2OutputsInTime machine.tm (machineInput (frame x y) []) (some [decide (x=y)])
      (2*(frame x y).length+1)) := by
  refine ⟨{steps := _, evals_in_steps := steps x y, steps_le_m := ?_}⟩
  unfold tally
  rw [AdaptiveFoldGame.FramedMSIS.frame_length]
  simp only [List.length_reverse]
  omega

end ProtogaLattice.Exec.IVC.FramedEqual
