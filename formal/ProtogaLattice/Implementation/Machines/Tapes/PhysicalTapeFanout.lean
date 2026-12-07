import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fin.VecNotation
import ProtogaLattice.Implementation.Machines.Bytecode.TypedSubroutine
import ProtogaLattice.Implementation.Machines.Bytecode.FanoutScan
import ProtogaLattice.Implementation.Machines.Bytecode.MachineOutput
import ProtogaLattice.Implementation.IVC.Scheme.FoldProjectionMachine

/-!
# Running two machines on one tape and framing their outputs
-/

namespace ProtogaLattice.Protocols.IVC.PhysicalTapeFanout

open Turing TypedSubroutine FanoutScan
variable (P Q : TM2ComputableAux (Option Bool) Bool)

abbrev K := P.tm.K ⊕ (Q.tm.K ⊕ Fin 4)
abbrev L := P.tm.Λ ⊕ (Q.tm.Λ ⊕ Fin 7)
abbrev V := P.tm.σ ⊕ (Q.tm.σ ⊕ Option (Option Bool))

abbrev Γ : K P Q → Type
  | .inl k => P.tm.Γ k
  | .inr (.inl k) => Q.tm.Γ k
  | .inr (.inr k) => if (k : ℕ) < 2 then Option Bool else Bool

abbrev input : K P Q := .inr (.inr 0)
abbrev reverseInput : K P Q := .inr (.inr 1)
abbrev reverseOutput : K P Q := .inr (.inr 2)
abbrev output : K P Q := .inr (.inr 3)
abbrev phase (i : Fin 7) : L P Q := .inr (.inr i)

def tag (x : Option (Option Bool)) : V P Q := .inr (.inr x)

def raw : V P Q → Option (Option Bool)
  | .inr (.inr x) => x
  | _ => none

def rawBool (v : V P Q) := (raw P Q v).join

def initial := tag P Q none

def leftCall : Call P.tm.K (Γ P Q) P.tm.Λ P.tm.σ (L P Q) (V P Q) where
  stack := Sum.inl
  label := Sum.inl
  resume := phase P Q 2
  state := Sum.inl
  localState := Sum.elim id (fun _ => P.tm.initialState)
  local_state := fun _ => rfl

def rightCall : Call Q.tm.K (Γ P Q) Q.tm.Λ Q.tm.σ (L P Q) (V P Q) where
  stack := Sum.inr ∘ Sum.inl
  label := Sum.inr ∘ Sum.inl
  resume := phase P Q 3
  state := Sum.inr ∘ Sum.inl
  localState := Sum.elim (fun _ => Q.tm.initialState) (Sum.elim id (fun _ => Q.tm.initialState))
  local_state := fun _ => rfl

abbrev Stmt := TM2.Stmt (Γ P Q) (L P Q) (V P Q)

def jump (i : Fin 7) : Stmt P Q := .goto fun _ => phase P Q i

def enterLeft : Stmt P Q :=
  .load (fun _ => .inl P.tm.initialState) (.goto fun _ => .inl P.tm.main)

def enterRight : Stmt P Q :=
  .load (fun _ => .inr (.inl Q.tm.initialState)) (.goto fun _ => .inr (.inl Q.tm.main))

def prepare : Stmt P Q :=
  transfer (input P Q) (tag P Q) (raw P Q)
    (collectEmit (input P Q) (reverseInput P Q) (fun v => (raw P Q v).getD none)
      id none (phase P Q 0))
    (jump P Q 1)

def copy : Stmt P Q :=
  transfer (reverseInput P Q) (tag P Q) (raw P Q)
    (duplicateEmit (reverseInput P Q) (.inl P.tm.k₀) (.inr (.inl Q.tm.k₀))
      (fun v => (raw P Q v).getD none) P.inputAlphabet.symm Q.inputAlphabet.symm (phase P Q 1))
    (enterLeft P Q)

def reverseBits (src : K P Q) (codec : Γ P Q src ≃ Bool) (i j : Fin 7) : Stmt P Q :=
  transfer src (fun x => tag P Q (some (x.map codec)))
    (fun v => (rawBool P Q v).map codec.symm)
    (collectEmit src (reverseOutput P Q) (fun v => codec.symm ((rawBool P Q v).getD false))
      codec none (phase P Q i))
    (jump P Q j)

def restore (i : Fin 7) (marker : Option Bool) (done : Stmt P Q) : Stmt P Q :=
  transfer (reverseOutput P Q) (fun x => tag P Q (some x)) (rawBool P Q)
    (collectEmit (reverseOutput P Q) (output P Q) (fun v => (rawBool P Q v).getD false)
      id marker (phase P Q i)) done

def code : L P Q → Stmt P Q
  | .inl l => (leftCall P Q).code (P.tm.m l)
  | .inr (.inl l) => (rightCall P Q).code (Q.tm.m l)
  | .inr (.inr i) => ![prepare P Q, copy P Q, enterRight P Q,
      reverseBits P Q (.inr (.inl Q.tm.k₁)) Q.outputAlphabet 3 4,
      restore P Q 4 none (.push (output P Q) (fun _ => false) (jump P Q 5)),
      reverseBits P Q (.inl P.tm.k₁) P.outputAlphabet 5 6,
      restore P Q 6 (some true) (.load (fun _ => initial P Q) .halt)] i

abbrev machine : TM2ComputableAux (Option Bool) Bool where
  tm := by
    letI := P.tm.kFin
    letI := Q.tm.kFin
    letI := P.tm.ΛFin
    letI := Q.tm.ΛFin
    letI := P.tm.σFin
    letI := Q.tm.σFin
    exact {
      K := K P Q
      k₀ := input P Q
      k₁ := output P Q
      Γ := Γ P Q
      Γk₀Fin := inferInstanceAs (Fintype (Option Bool))
      Λ := L P Q
      ΛFin := inferInstance
      σ := V P Q
      σFin := inferInstance
      initialState := initial P Q
      main := phase P Q 0
      m := code P Q }
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _

abbrev LocalLeft := ∀ k, List (P.tm.Γ k)
abbrev LocalRight := ∀ k, List (Q.tm.Γ k)

def wireMem (x y : List (Option Bool)) (a b : List Bool) :
    ∀ k : Fin 4, List (Γ P Q (.inr (.inr k))) :=
  Fin.cases x (Fin.cases y (Fin.cases a (Fin.cases b (fun i => False.elim (Nat.not_lt_zero _ i.isLt)))))

def mem (p : LocalLeft P) (q : LocalRight Q) (x y : List (Option Bool))
    (a b : List Bool) : ∀ k, List (Γ P Q k)
  | .inl k => p k
  | .inr (.inl k) => q k
  | .inr (.inr k) => wireMem P Q x y a b k

private def rightMemory (p : LocalLeft P) (x y : List (Option Bool)) (a b : List Bool) :
    (rightCall P Q).Memory := by
  refine ⟨fun q => mem P Q p q x y a b, fun _ _ => rfl, ?_⟩
  intro q k w
  funext i
  rcases i with j | (j | j)
  · simp [mem,rightCall,Function.update]
  · by_cases h : j = k
    · subst j
      simp [mem,rightCall,Function.update]; rfl
    · simp [mem,rightCall,Function.update,h]; rfl
  · simp [mem,rightCall,Function.update]

abbrev cfg (i : Fin 7) (v : V P Q) (p : LocalLeft P) (q : LocalRight Q)
    (x y : List (Option Bool)) (a b : List Bool) :=
  point (phase P Q i) v (mem P Q p q x y a b)

theorem prepareMem (p : LocalLeft P) (q : LocalRight Q)
    (x y : List (Option Bool)) :
    collectMemory (input P Q) (reverseInput P Q) (mem P Q p q [] [] [] []) x y =
      mem P Q p q x y [] [] := by
  funext k
  rcases k with k | (k | k)
  · simp [collectMemory,Function.update,mem]
  · simp [collectMemory,Function.update,mem]
  · fin_cases k <;> rfl

theorem prepare_run (p : LocalLeft P) (q : LocalRight Q) (x : List (Option Bool)) :
    (flip bind (machine P Q).tm.step)^[x.length+1]
      (some (cfg P Q 0 (initial P Q) p q x [] [] [])) =
      some (cfg P Q 1 (initial P Q) p q [] x.reverse [] []) := by
  have h := collect (input P Q) (reverseInput P Q) (code P Q) (phase P Q 0) (jump P Q 1)
    (tag P Q) (raw P Q) (fun _ => rfl) (fun v => (raw P Q v).getD none)
    (fun _ => rfl) id none (show input P Q ≠ reverseInput P Q by intro h; cases h) rfl
    (mem P Q p q [] [] [] []) x [] (initial P Q)
  simp only [prepareMem,Option.toList_none,List.nil_append,List.append_nil]
    at h
  change (flip bind (TM2.step (code P Q)))^[x.length+1] _ = some (cfg P Q 1 (initial P Q) p q [] x.reverse [] [])
  simp only [id_eq,List.flatMap_singleton'] at h
  exact h

def inMem (tm : FinTM2) (xs : List (tm.Γ tm.k₀)) := (initList tm xs).stk

theorem copyMem (x : List (Option Bool)) (a : List (P.tm.Γ P.tm.k₀))
    (b : List (Q.tm.Γ Q.tm.k₀)) :
    routingMemory (reverseInput P Q) (.inl P.tm.k₀) (.inr (.inl Q.tm.k₀))
      (mem P Q (fun _ => []) (fun _ => []) [] [] [] []) x (a,b) =
      mem P Q (inMem P.tm a) (inMem Q.tm b) [] x [] [] := by
  funext k
  rcases k with k | (k | k)
  · by_cases h : k = P.tm.k₀
    · subst k; simp [routingMemory,Function.update,mem,inMem,initList]
    · simp [routingMemory,Function.update,mem,inMem,initList,h]
  · by_cases h : k = Q.tm.k₀
    · subst k; simp [routingMemory,Function.update,mem,inMem,initList]
    · simp [routingMemory,Function.update,mem,inMem,initList,h]
  · fin_cases k <;> rfl

theorem copy_run (x : List (Option Bool)) :
    (flip bind (machine P Q).tm.step)^[x.length+1]
      (some (cfg P Q 1 (initial P Q) (inMem P.tm []) (inMem Q.tm []) [] x.reverse [] [])) =
      some (point (.inl P.tm.main) (.inl P.tm.initialState)
        (mem P Q (inMem P.tm (x.map P.inputAlphabet.symm))
          (inMem Q.tm (x.map Q.inputAlphabet.symm)) [] [] [] [])) := by
  have h := duplicate (reverseInput P Q) (.inl P.tm.k₀) (.inr (.inl Q.tm.k₀))
    (code P Q) (phase P Q 1) (enterLeft P Q) (tag P Q) (raw P Q)
    (fun _ => rfl) (fun v => (raw P Q v).getD none) (fun _ => rfl)
    P.inputAlphabet.symm Q.inputAlphabet.symm (by intro eq; cases eq) (by intro eq; cases eq)
    (by intro eq; cases eq) rfl (mem P Q (fun _ => []) (fun _ => []) [] [] [] [])
    x.reverse ([],[]) (initial P Q)
  simp only [List.length_reverse,← List.map_reverse,List.reverse_reverse,List.append_nil] at h
  rw [copyMem P Q x.reverse [] [],copyMem P Q [] (x.map P.inputAlphabet.symm) (x.map Q.inputAlphabet.symm)] at h
  exact h

theorem reverse_run (src : K P Q) (codec : Γ P Q src ≃ Bool) (i j : Fin 7)
    (distinct : src ≠ reverseOutput P Q)
    (linked : code P Q (phase P Q i) = reverseBits P Q src codec i j)
    (saved : ∀ k, List (Γ P Q k)) (xs : List Bool) (b : List Bool) (v : V P Q) :
    (flip bind (machine P Q).tm.step)^[xs.length+1] (some (point (phase P Q i) v
      (collectMemory src (reverseOutput P Q) saved (xs.map codec.symm) b))) =
    some (point (phase P Q j) (tag P Q (some none))
      (collectMemory src (reverseOutput P Q) saved [] (xs.reverse ++ b))) := by
  have h := collect src (reverseOutput P Q) (code P Q) (phase P Q i) (jump P Q j)
    (fun x => tag P Q (some (x.map codec))) (fun v => (rawBool P Q v).map codec.symm)
    (fun x => by cases x <;> simp [rawBool,raw,tag])
    (fun v => codec.symm ((rawBool P Q v).getD false))
    (fun _ => by simp [rawBool,raw,tag]) codec none distinct linked
    saved (xs.map codec.symm) b v
  simp only [List.length_map,Option.toList_none,List.nil_append,← List.map_reverse,
    List.flatMap_map,Equiv.apply_symm_apply,List.flatMap_singleton'] at h
  exact h

theorem restore_run (i : Fin 7) (marker : Option Bool) (done : Stmt P Q)
    (linked : code P Q (phase P Q i) = restore P Q i marker done)
    (saved : ∀ k, List (Γ P Q k)) (xs ys : List Bool) (v : V P Q) :
    (flip bind (machine P Q).tm.step)^[xs.length+1] (some (point (phase P Q i) v
      (collectMemory (reverseOutput P Q) (output P Q) saved xs ys))) =
    some (TM2.stepAux done (tag P Q (some none))
      (collectMemory (reverseOutput P Q) (output P Q) saved []
        (xs.reverse.flatMap (fun bit => marker.toList ++ [bit]) ++ ys))) := by
  exact collect (reverseOutput P Q) (output P Q) (code P Q) (phase P Q i) done
    (fun x => tag P Q (some x)) (rawBool P Q) (fun _ => rfl)
    (fun v => (rawBool P Q v).getD false) (fun _ => rfl) id marker
    (by intro h; cases h) linked saved xs ys v

def outMem (tm : FinTM2) (xs : List (tm.Γ tm.k₁)) := (haltList tm xs).stk

private def leftStorage (q : LocalRight Q) : (leftCall P Q).Memory := by
  refine ⟨fun p => mem P Q p q [] [] [] [], fun _ _ => rfl, ?_⟩
  intro p k w
  funext i
  rcases i with j | (j | j)
  · by_cases h : j = k
    · subst j
      simp [mem,leftCall,Function.update]; rfl
    · simp [mem,leftCall,Function.update,h]; rfl
  · simp [mem,leftCall,Function.update]
  · simp [mem,leftCall,Function.update]

theorem leftSimulation {x : List (Option Bool)} {a : List Bool} {n : ℕ}
    (run : TM2OutputsInTime P.tm (x.map P.inputAlphabet.symm)
      (some (a.map P.outputAlphabet.symm)) n) :
    (flip bind (machine P Q).tm.step)^[run.steps]
      (some (point (.inl P.tm.main) (.inl P.tm.initialState)
        (mem P Q (inMem P.tm (x.map P.inputAlphabet.symm))
          (inMem Q.tm (x.map Q.inputAlphabet.symm)) [] [] [] []))) =
      some (cfg P Q 2 (.inl P.tm.initialState) (outMem P.tm (a.map P.outputAlphabet.symm))
        (inMem Q.tm (x.map Q.inputAlphabet.symm)) [] [] [] []) := by
  exact (leftCall P Q).run
    (leftStorage P Q (inMem Q.tm (x.map Q.inputAlphabet.symm)))
    P.tm.m (code P Q) (fun _ => rfl)
    run.steps run.evals_in_steps

theorem rightSimulation {x : List (Option Bool)} {b : List Bool} {n : ℕ}
    (p : LocalLeft P)
    (run : TM2OutputsInTime Q.tm (x.map Q.inputAlphabet.symm)
      (some (b.map Q.outputAlphabet.symm)) n) :
    (flip bind (machine P Q).tm.step)^[run.steps]
      (some (point (.inr (.inl Q.tm.main)) (.inr (.inl Q.tm.initialState))
        (mem P Q p (inMem Q.tm (x.map Q.inputAlphabet.symm)) [] [] [] []))) =
      some (cfg P Q 3 (.inr (.inl Q.tm.initialState)) p
        (outMem Q.tm (b.map Q.outputAlphabet.symm)) [] [] [] []) := by
  exact (rightCall P Q).run (rightMemory P Q p [] [] [] []) Q.tm.m (code P Q) (fun _ => rfl)
    run.steps run.evals_in_steps

theorem fromInput (xs : List (Option Bool)) :
    initList (machine P Q).tm xs =
      cfg P Q 0 (initial P Q) (inMem P.tm []) (inMem Q.tm []) xs [] [] [] := by
  apply congrArg (fun stk => TM2.Cfg.mk (some (phase P Q 0)) (initial P Q) stk)
  funext k
  rcases k with k | (k | k)
  · simp [initList,inMem,mem,machine,input]; intro h; subst k; rfl
  · simp [initList,inMem,mem,machine,input]; intro h; subst k; rfl
  · fin_cases k <;> rfl

theorem toOutput (xs : List Bool) :
    haltList (machine P Q).tm xs =
      ⟨none, initial P Q, mem P Q (fun _ => []) (fun _ => []) [] [] [] xs⟩ := by
  apply congrArg (fun stk => TM2.Cfg.mk none (initial P Q) stk)
  funext k
  rcases k with k | (k | k)
  · simp [mem,machine,output]
  · simp [mem,machine,output]
  · fin_cases k <;> rfl

theorem rightCollectMem (p : LocalLeft P) (xs : List (Q.tm.Γ Q.tm.k₁))
    (a b : List Bool) :
    collectMemory (Γ := Γ P Q) (.inr (.inl Q.tm.k₁)) (reverseOutput P Q)
      (mem P Q p (fun _ => []) [] [] [] b) xs a =
    mem P Q p (outMem Q.tm xs) [] [] a b := by
  funext k
  rcases k with k | (k | k)
  · simp [collectMemory,Function.update,mem]
  · by_cases h : k = Q.tm.k₁
    · subst k; simp [collectMemory,Function.update,mem,outMem,haltList]
    · simp [collectMemory,Function.update,mem,outMem,haltList,h]
  · fin_cases k <;> rfl

theorem leftCollectMem (xs : List (P.tm.Γ P.tm.k₁)) (a b : List Bool) :
    collectMemory (Γ := Γ P Q) (.inl P.tm.k₁) (reverseOutput P Q)
      (mem P Q (fun _ => []) (fun _ => []) [] [] [] b) xs a =
    mem P Q (outMem P.tm xs) (fun _ => []) [] [] a b := by
  funext k
  rcases k with k | (k | k)
  · by_cases h : k = P.tm.k₁
    · subst k; simp [collectMemory,Function.update,mem,outMem,haltList]
    · simp [collectMemory,Function.update,mem,outMem,haltList,h]
  · simp [collectMemory,Function.update,mem]
  · fin_cases k <;> rfl

theorem restoreMem (p : LocalLeft P) (a b : List Bool) :
    collectMemory (reverseOutput P Q) (output P Q)
      (mem P Q p (fun _ => []) [] [] [] []) a b =
    mem P Q p (fun _ => []) [] [] a b := by
  funext k
  rcases k with k | (k | k)
  · simp [collectMemory,Function.update,mem]
  · simp [collectMemory,Function.update,mem]
  · fin_cases k <;> rfl

theorem emptyOutput (tm : FinTM2) :
    outMem tm [] = fun _ => [] := by
  funext k
  by_cases h : k = tm.k₁
  · subst k; simp [outMem,haltList]
  · simp [outMem,haltList,h]

theorem pushSeparator (p : LocalLeft P) (b : List Bool) :
    Function.update (mem P Q p (fun _ => []) [] [] [] b) (output P Q) (false :: b) =
    mem P Q p (fun _ => []) [] [] [] (false :: b) := by
  funext k
  rcases k with k | (k | k)
  · simp [Function.update,mem]
  · simp [Function.update,mem]
  · fin_cases k <;> rfl

theorem collectRight (p : LocalLeft P) (b : List Bool) :
    (flip bind (machine P Q).tm.step)^[b.length+1 + (b.length+1)]
      (some (cfg P Q 3 (.inr (.inl Q.tm.initialState)) p
        (outMem Q.tm (b.map Q.outputAlphabet.symm)) [] [] [] [])) =
    some (cfg P Q 5 (tag P Q (some none)) p (fun _ => []) [] [] [] (false :: b)) := by
  rw [Function.iterate_add_apply]
  have h := reverse_run P Q (.inr (.inl Q.tm.k₁)) Q.outputAlphabet 3 4
    (by intro eq; cases eq) rfl (mem P Q p (fun _ => []) [] [] [] []) b [] (.inr (.inl Q.tm.initialState))
  erw [List.append_nil,rightCollectMem P Q p (b.map Q.outputAlphabet.symm) [] [],rightCollectMem P Q p [] b.reverse [],emptyOutput] at h
  erw [h]
  have t := restore_run P Q 4 none (.push (output P Q) (fun _ => false) (jump P Q 5))
    rfl (mem P Q p (fun _ => []) [] [] [] []) b.reverse [] (tag P Q (some none))
  simp only [List.length_reverse,List.reverse_reverse,Option.toList_none,List.nil_append,
    List.flatMap_singleton',List.append_nil] at t
  erw [restoreMem P Q p _ _,restoreMem P Q p _ _] at t
  change _ = some (point (phase P Q 5) (tag P Q (some none))
    (Function.update (mem P Q p (fun _ => []) [] [] [] b) (output P Q) (false :: b))) at t
  rw [pushSeparator P Q] at t
  exact t

theorem collectLeft (a b : List Bool) :
    (flip bind (machine P Q).tm.step)^[a.length+1 + (a.length+1)]
      (some (cfg P Q 5 (tag P Q (some none)) (outMem P.tm (a.map P.outputAlphabet.symm))
        (fun _ => []) [] [] [] (false :: b))) =
    some (haltList (machine P Q).tm (FoldProjectionMachine.frame a b)) := by
  rw [Function.iterate_add_apply]
  have h := reverse_run P Q (.inl P.tm.k₁) P.outputAlphabet 5 6
    (by intro eq; cases eq) rfl (mem P Q (fun _ => []) (fun _ => []) [] [] [] (false :: b))
    a [] (tag P Q (some none))
  erw [List.append_nil,leftCollectMem P Q (a.map P.outputAlphabet.symm) [] (false :: b),leftCollectMem P Q [] a.reverse (false :: b),emptyOutput] at h
  erw [h]
  have t := restore_run P Q 6 (some true) (.load (fun _ => initial P Q) .halt)
    rfl (mem P Q (fun _ => []) (fun _ => []) [] [] [] []) a.reverse (false :: b) (tag P Q (some none))
  simp only [List.length_reverse,List.reverse_reverse,Option.toList_some,List.singleton_append] at t
  erw [restoreMem P Q (fun _ => []) _ _,restoreMem P Q (fun _ => []) _ _] at t
  rw [toOutput]
  have frame : FoldProjectionMachine.frame a b = a.flatMap (fun bit => [true,bit]) ++ false :: b := by
    clear h t
    induction a with
    | nil => rfl
    | cons x xs ih => simpa [FoldProjectionMachine.frame,List.cons_append] using congrArg (fun zs => true :: x :: zs) ih
  rw [frame]
  exact t

theorem outputs {xs : List (Option Bool)} {a b : List Bool} {np nq : ℕ}
    (left : TM2OutputsInTime P.tm (xs.map P.inputAlphabet.symm)
      (some (a.map P.outputAlphabet.symm)) np)
    (right : TM2OutputsInTime Q.tm (xs.map Q.inputAlphabet.symm)
      (some (b.map Q.outputAlphabet.symm)) nq) :
    Nonempty (TM2OutputsInTime (machine P Q).tm xs
      (some (FoldProjectionMachine.frame a b))
      (np + nq + 2*xs.length + 2*a.length + 2*b.length + 7)) := by
  let steps := (a.length+1 + (a.length+1)) + (b.length+1 + (b.length+1)) +
    right.steps + 1 + left.steps + (xs.length+1) + (xs.length+1)
  refine ⟨{steps := steps, steps_le_m := ?_, evals_in_steps := ?_}⟩
  · change (flip bind (machine P Q).tm.step)^[steps]
      (some (initList (machine P Q).tm xs)) =
      some (haltList (machine P Q).tm (FoldProjectionMachine.frame a b))
    rw [fromInput]
    dsimp only [steps]
    rw [Function.iterate_add_apply,Function.iterate_add_apply,Function.iterate_add_apply,
      Function.iterate_add_apply,Function.iterate_add_apply,Function.iterate_add_apply]
    erw [prepare_run P Q,copy_run P Q,leftSimulation P Q left]
    have enter :
        (flip bind (machine P Q).tm.step)^[1]
          (some (cfg P Q 2 (.inl P.tm.initialState)
            (outMem P.tm (a.map P.outputAlphabet.symm))
            (inMem Q.tm (xs.map Q.inputAlphabet.symm)) [] [] [] [])) =
          some (point (.inr (.inl Q.tm.main)) (.inr (.inl Q.tm.initialState))
            (mem P Q (outMem P.tm (a.map P.outputAlphabet.symm))
              (inMem Q.tm (xs.map Q.inputAlphabet.symm)) [] [] [] [])) := rfl
    erw [enter,rightSimulation P Q _ right,collectRight P Q]
    exact collectLeft P Q a b
  · dsimp [steps]
    have l := left.steps_le_m
    have r := right.steps_le_m
    omega

theorem leftSize (r : P.tm.Stmt) :
    statementSize (machine P Q).tm ((leftCall P Q).code r) = statementSize P.tm r := by
  induction r <;> simp_all [TypedSubroutine.Call.code,statementSize]

theorem rightSize (r : Q.tm.Stmt) :
    statementSize (machine P Q).tm ((rightCall P Q).code r) = statementSize Q.tm r := by
  induction r <;> simp_all [TypedSubroutine.Call.code,statementSize]

set_option maxHeartbeats 1000000 in
theorem control :
    controlSize (machine P Q).tm = controlSize P.tm + controlSize Q.tm + 62 := by
  let _ := P.tm.kFin
  let _ := Q.tm.kFin
  let _ := P.tm.ΛFin
  let _ := Q.tm.ΛFin
  let _ := P.tm.σFin
  let _ := Q.tm.σFin
  unfold controlSize
  change Nat.card (V P Q) + Nat.card (L P Q) + Nat.card (K P Q) +
    (∑ k : K P Q, Nat.card (Γ P Q k)) +
    (∑ l : L P Q, statementSize (machine P Q).tm (code P Q l)) = _
  simp only [Nat.card_sum,Fintype.sum_sum_type]
  have left (l : P.tm.Λ) := leftSize P Q (P.tm.m l)
  have right (l : Q.tm.Λ) := rightSize P Q (Q.tm.m l)
  have scan : (∑ i : Fin 7, statementSize (machine P Q).tm (code P Q (phase P Q i))) = 37 := by
    simp only [Fin.sum_univ_succ,Fin.sum_univ_zero]
    rfl
  have alphabet : (∑ k : Fin 4, Nat.card (Γ P Q (.inr (.inr k)))) = 10 := by
    rw [Fin.sum_univ_succ,Fin.sum_univ_succ,Fin.sum_univ_succ,Fin.sum_univ_succ,Fin.sum_univ_zero]
    change Nat.card (Option Bool) + (Nat.card (Option Bool) + (Nat.card Bool + (Nat.card Bool + 0))) = 10
    simp [Nat.card_eq_fintype_card]
  change _ + (_ + (_ + (∑ k : Fin 4, Nat.card (Γ P Q (.inr (.inr k)))))) +
    ((∑ l : P.tm.Λ, statementSize (machine P Q).tm ((leftCall P Q).code (P.tm.m l))) +
    ((∑ l : Q.tm.Λ, statementSize (machine P Q).tm ((rightCall P Q).code (Q.tm.m l))) +
    (∑ i : Fin 7, statementSize (machine P Q).tm (code P Q (phase P Q i))))) = _
  have leftAlpha : (∑ k : P.tm.K, Nat.card (Γ P Q (.inl k))) = ∑ k : P.tm.K, Nat.card (P.tm.Γ k) := rfl
  have rightAlpha : (∑ k : Q.tm.K, Nat.card (Γ P Q (.inr (.inl k)))) = ∑ k : Q.tm.K, Nat.card (Q.tm.Γ k) := rfl
  simp only [alphabet,scan,left,right,leftAlpha,rightAlpha,Nat.card_fin,show Nat.card (Option (Option Bool)) = 4 by
    simp [Nat.card_eq_fintype_card]]
  omega

end ProtogaLattice.Protocols.IVC.PhysicalTapeFanout
