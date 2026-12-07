import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.Tape

/-!
# Scanning canonical records with a finite bit transducer
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalBitFilter

open Protocols.IVC Turing PhysicalTapeUpdate

variable {Q : Type} [Fintype Q] (start : Q) (transition : Q → Bool → Q × Option Bool)

def output (δ : Q → Bool → Q × Option Bool) (q : Q) : List Bool → List Bool
  | [] => []
  | x :: xs => (δ q x).2.toList ++ output δ (δ q x).1 xs

omit [Fintype Q] in
theorem size (q : Q) (xs : List Bool) : (output transition q xs).length ≤ xs.length := by
  induction xs generalizing q with
  | nil => rfl
  | cons b xs ih =>
    have h := ih (transition q b).1
    cases he : (transition q b).2 <;> simp [output,he] <;> omega

inductive Stack | input | saved | out deriving DecidableEq
instance : Fintype Stack := ⟨{.input,.saved,.out}, by intro k; cases k <;> decide⟩
abbrev Γ : Stack → Type | .input => Option Bool | _ => Bool
abbrev Reg (Q : Type) := Q × Option Bool
abbrev Code (Q : Type) := TM2.Stmt Γ Bool (Reg Q)

def code : Bool → Code Q
  | false => .pop .input (fun v b => (v.1,b.join))
      (.branch (fun v => v.2.isSome)
        (.load (fun v => transition v.1 (v.2.getD false))
          (.branch (fun v => v.2.isSome)
            (.push .saved (fun v => v.2.getD false) (.goto fun _ => false))
            (.goto fun _ => false)))
        (.goto fun _ => true))
  | true => .pop .saved (fun v b => (v.1,b))
      (.branch (fun v => v.2.isSome)
        (.push .out (fun v => v.2.getD false) (.goto fun _ => true))
        (.load (fun _ => (start,none)) .halt))

abbrev machine : TM2ComputableAux (Option Bool) Bool where
  tm := { K := Stack, k₀ := .input, k₁ := .out, Γ := Γ, Γk₀Fin := inferInstanceAs (Fintype (Option Bool)),
          Λ := Bool, main := false, σ := Reg Q, initialState := (start,none), m := code start transition }
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _

def mem (xs : List (Option Bool)) (saved out : List Bool) : ∀ k, List (Γ k)
  | .input => xs | .saved => saved | .out => out

def cfg (phase : Bool) (v : Reg Q) (xs : List (Option Bool)) (saved out : List Bool) :
    (machine start transition).tm.Cfg := ⟨some phase,v,mem xs saved out⟩

theorem updateIn (xs ys : List (Option Bool)) (s o : List Bool) :
    Function.update (mem xs s o) .input ys = mem ys s o := by funext k; cases k <;> rfl
theorem updateSaved (xs : List (Option Bool)) (s t o : List Bool) :
    Function.update (mem xs s o) .saved t = mem xs t o := by funext k; cases k <;> rfl
theorem updateOut (xs : List (Option Bool)) (s o p : List Bool) :
    Function.update (mem xs s o) .out p = mem xs s p := by funext k; cases k <;> rfl

local notation "state" => cfg start transition
abbrev Steps (n : ℕ) (from_ to_ : (machine start transition).tm.Cfg) :=
  (flip bind (machine start transition).tm.step)^[n] (some from_) = some to_

theorem scan (q : Q) (prev : Option Bool) (xs acc : List Bool) :
    ∃ last, Steps start transition (xs.length+1)
      (state false (q,prev) (machineInput xs []) acc [])
      (state true (last,none) [] ((output transition q xs).reverse ++ acc) []) := by
  induction xs generalizing q prev acc with
  | nil =>
    refine ⟨q,?_⟩
    change some (TM2.stepAux (code start transition false) _ _) = _
    simp [output,code,TM2.stepAux,machineInput,mem,updateIn,cfg]
    rfl
  | cons b xs ih =>
    let v := transition q b
    obtain ⟨last,rest⟩ := ih v.1 v.2 (v.2.toList ++ acc)
    refine ⟨last,?_⟩
    have step : (machine start transition).tm.step (state false (q,prev) (machineInput (b::xs) []) acc []) =
        some (state false v (machineInput xs []) (v.2.toList ++ acc) []) := by
      change some (TM2.stepAux (code start transition false) _ _) = _
      cases hv : transition q b with
      | mk q' opt =>
        cases opt <;> simp [code,TM2.stepAux,cfg,machineInput,mem,updateIn,updateSaved,v,hv] <;> rfl
    unfold Steps
    rw [List.length_cons,Function.iterate_succ_apply]
    change (flip bind (machine start transition).tm.step)^[xs.length+1] ((machine start transition).tm.step (state false (q,prev) (machineInput (b::xs) []) acc [])) = _
    rw [step]
    have rev (o : Option Bool) : o.toList.reverse = o.toList := by cases o <;> rfl
    simpa only [output,List.reverse_append,List.append_assoc,rev,v,Prod.mk.eta] using rest

theorem drain (q : Q) (prev : Option Bool) (saved out : List Bool) :
    Steps start transition (saved.length+1) (state true (q,prev) [] saved out)
      (haltList (machine start transition).tm (saved.reverse ++ out)) := by
  induction saved generalizing prev out with
  | nil =>
    change some (TM2.stepAux (code start transition true) _ _) = _
    simp only [code,TM2.stepAux,mem,updateSaved,List.head?_nil,List.tail_nil,Option.isSome_none,Bool.cond_false]
    congr 2
    funext k
    cases k <;> rfl
  | cons b bs ih =>
    have step : (machine start transition).tm.step (state true (q,prev) [] (b::bs) out) = some (state true (q,some b) [] bs (b::out)) := by
      change some (TM2.stepAux (code start transition true) _ _) = _
      simp [code,TM2.stepAux,cfg,mem,updateSaved,updateOut]
      rfl
    unfold Steps
    rw [List.length_cons,Function.iterate_succ_apply]
    change (flip bind (machine start transition).tm.step)^[bs.length+1] ((machine start transition).tm.step (state true (q,prev) [] (b::bs) out)) = _
    rw [step]
    simpa [Steps,List.append_assoc] using ih (some b) (b::out)

theorem computes_exact_bound (xs : List Bool) :
    Nonempty (TM2OutputsInTime (machine start transition).tm (machineInput xs []) (some (output transition start xs)) (xs.length+(output transition start xs).length+2)) := by
  let ys := output transition start xs
  obtain ⟨last,first⟩ := scan start transition start none xs []
  have init : initList (machine start transition).tm (machineInput xs []) = state false (start,none) (machineInput xs []) [] [] := by
    unfold initList cfg; congr 1; funext k; cases k <;> rfl
  refine ⟨{steps := (ys.reverse.length+1)+(xs.length+1), evals_in_steps := ?_, steps_le_m := ?_}⟩
  · change (flip bind (machine start transition).tm.step)^[_] (some (initList (machine start transition).tm _)) = some (haltList (machine start transition).tm _)
    rw [init,Function.iterate_add_apply]
    simp only [Steps,List.append_nil] at first
    rw [first]
    simpa [Steps,ys] using drain start transition last none ys.reverse []
  · simp only [List.length_reverse,ys]; omega

theorem computes (xs : List Bool) :
    Nonempty (TM2OutputsInTime (machine start transition).tm (machineInput xs []) (some (output transition start xs)) (2*xs.length+2)) := by
  obtain ⟨run⟩ := computes_exact_bound start transition xs
  exact ⟨{run with steps_le_m := run.steps_le_m.trans (by have := size transition start xs; omega)}⟩

theorem affine {α β : Type} (input : Encoding α) (result : Encoding β) (f : α → β)
    (correct : ∀ a, output transition start (input.encode a) = result.encode (f a)) :
    Nonempty (AffineMachine (controlSize (machine start transition).tm) 2 2 input result f) := by
  refine ⟨⟨machine start transition, ?_, le_rfl, ?_⟩⟩
  · intro k; cases k <;> dsimp [Γ] <;> infer_instance
  · intro a
    simpa only [Equiv.refl_symm,Equiv.coe_refl,List.map_id,correct] using computes start transition (input.encode a)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalBitFilter
