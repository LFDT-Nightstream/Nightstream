import Mathlib.Data.Fin.VecNotation
import ProtogaLattice.Implementation.Machines.Tapes.PhysicalTapeFanout

/-!
# Running a second machine on the first output
-/

namespace ProtogaLattice.Protocols.IVC.PhysicalTapeSequence
open Turing TypedSubroutine FanoutScan
open PhysicalTapeFanout hiding code machine outputs control

variable (P Q : TM2ComputableAux (Option Bool) Bool)

def sendMiddle : Stmt P Q :=
  transfer (reverseOutput P Q) (fun x => tag P Q (some x)) (rawBool P Q)
    (collectEmit (reverseOutput P Q) (.inr (.inl Q.tm.k₀))
      (fun v => (rawBool P Q v).getD false) (fun b => Q.inputAlphabet.symm (some b))
      none (phase P Q 4))
    (enterRight P Q)

def finish : Stmt P Q := .load (fun _ => .inl P.tm.initialState) .halt

def code : L P Q → Stmt P Q
  | .inl l => (leftCall P Q).code (P.tm.m l)
  | .inr (.inl l) => (rightCall P Q).code (Q.tm.m l)
  | .inr (.inr i) => ![.halt, .halt,
      reverseBits P Q (.inl P.tm.k₁) P.outputAlphabet 2 6,
      finish P Q, sendMiddle P Q, .halt,
      .push (.inr (.inl Q.tm.k₀)) (fun _ => Q.inputAlphabet.symm none) (jump P Q 4)] i

abbrev machine : TM2ComputableAux (Option Bool) Bool where
  tm := { (PhysicalTapeFanout.machine P Q).tm with
    k₀ := .inl P.tm.k₀
    k₁ := .inr (.inl Q.tm.k₁)
    Γk₀Fin := P.tm.Γk₀Fin
    initialState := .inl P.tm.initialState
    main := .inl P.tm.main
    m := code P Q }
  inputAlphabet := P.inputAlphabet
  outputAlphabet := Q.outputAlphabet

def rightMemory (p : LocalLeft P) (x y : List (Option Bool)) (a b : List Bool) :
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

def leftStorage (q : LocalRight Q) : (leftCall P Q).Memory := by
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
          (fun _ => []) [] [] [] []))) =
      some (cfg P Q 2 (.inl P.tm.initialState) (outMem P.tm (a.map P.outputAlphabet.symm))
        (fun _ => []) [] [] [] []) := by
  exact (leftCall P Q).run
    (leftStorage P Q (fun _ => []))
    P.tm.m (code P Q) (fun _ => rfl)
    run.steps run.evals_in_steps

theorem rightSimulation {x : List Bool} {b : List Bool} {n : ℕ}
    (p : LocalLeft P)
    (run : TM2OutputsInTime Q.tm ((machineInput x []).map Q.inputAlphabet.symm)
      (some (b.map Q.outputAlphabet.symm)) n) :
    (flip bind (machine P Q).tm.step)^[run.steps]
      (some (point (.inr (.inl Q.tm.main)) (.inr (.inl Q.tm.initialState))
        (mem P Q p (inMem Q.tm ((machineInput x []).map Q.inputAlphabet.symm)) [] [] [] []))) =
      some (cfg P Q 3 (.inr (.inl Q.tm.initialState)) p
        (outMem Q.tm (b.map Q.outputAlphabet.symm)) [] [] [] []) := by
  exact (rightCall P Q).run (rightMemory P Q p [] [] [] []) Q.tm.m (code P Q) (fun _ => rfl)
    run.steps run.evals_in_steps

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

theorem sendMem (xs : List Bool) (ys : List (Q.tm.Γ Q.tm.k₀)) :
    collectMemory (Γ := Γ P Q) (reverseOutput P Q) (.inr (.inl Q.tm.k₀))
      (mem P Q (fun _ => []) (fun _ => []) [] [] [] []) xs ys =
      mem P Q (fun _ => []) (inMem Q.tm ys) [] [] xs [] := by
  funext k
  rcases k with k | (k | k)
  · simp [collectMemory,Function.update,mem]
  · by_cases h : k = Q.tm.k₀
    · subst k; simp [collectMemory,Function.update,mem,inMem,initList]
    · simp [collectMemory,Function.update,mem,inMem,initList,h]
  · fin_cases k <;> rfl

theorem separator (xs : List Bool) :
    Function.update (mem P Q (fun _ => []) (fun _ => []) [] [] xs [])
      (.inr (.inl Q.tm.k₀)) [Q.inputAlphabet.symm none] =
    mem P Q (fun _ => []) (inMem Q.tm [Q.inputAlphabet.symm none]) [] [] xs [] := by
  funext k
  rcases k with k | (k | k)
  · simp [Function.update,mem]
  · by_cases h : k = Q.tm.k₀
    · subst k; simp [Function.update,mem,inMem,initList]
    · simp [Function.update,mem,inMem,initList,h]
  · rfl

theorem send_run (a : List Bool) :
    (flip bind (machine P Q).tm.step)^[a.length+1] (some (cfg P Q 4 (tag P Q (some none))
      (fun _ => []) (inMem Q.tm [Q.inputAlphabet.symm none]) [] [] a.reverse [])) =
    some (point (.inr (.inl Q.tm.main)) (.inr (.inl Q.tm.initialState))
      (mem P Q (fun _ => []) (inMem Q.tm ((machineInput a []).map Q.inputAlphabet.symm))
        [] [] [] [])) := by
  have h := collect (reverseOutput P Q) (.inr (.inl Q.tm.k₀))
    (code P Q) (phase P Q 4) (enterRight P Q)
    (fun x => tag P Q (some x)) (rawBool P Q) (fun _ => rfl)
    (fun v => (rawBool P Q v).getD false) (fun _ => rfl)
    (fun b => Q.inputAlphabet.symm (some b)) none (by intro eq; cases eq) rfl
    (mem P Q (fun _ => []) (fun _ => []) [] [] [] []) a.reverse
    [Q.inputAlphabet.symm none] (tag P Q (some none))
  simp only [List.length_reverse,List.reverse_reverse,Option.toList_none,List.nil_append] at h
  have pack : a.flatMap (fun b => [Q.inputAlphabet.symm (some b)]) ++ [Q.inputAlphabet.symm none] =
      (machineInput a []).map Q.inputAlphabet.symm := by
    rw [← List.map_eq_flatMap]
    simp [machineInput,List.map_map,Function.comp_def]
  erw [pack] at h
  erw [sendMem P Q a.reverse [Q.inputAlphabet.symm none],
    sendMem P Q [] ((machineInput a []).map Q.inputAlphabet.symm)] at h
  exact h

theorem fromInput (xs : List (P.tm.Γ P.tm.k₀)) :
    initList (machine P Q).tm xs =
      point (.inl P.tm.main) (.inl P.tm.initialState)
        (mem P Q (inMem P.tm xs) (fun _ => []) [] [] [] []) := by
  apply congrArg (fun (stk : ∀ k, List (Γ P Q k)) => (TM2.Cfg.mk (some (.inl P.tm.main)) (.inl P.tm.initialState) stk : Cfg (Γ P Q) (L P Q) (V P Q)))
  funext k
  rcases k with k | (k | k)
  · by_cases h : k = P.tm.k₀
    · subst k; simp [initList,inMem,mem,machine]
    · simp [initList,inMem,mem,machine,h]
  · simp [mem,machine]
  · fin_cases k <;> rfl

theorem toOutput (xs : List (Q.tm.Γ Q.tm.k₁)) :
    haltList (machine P Q).tm xs =
      ⟨none, .inl P.tm.initialState,
        mem P Q (fun _ => []) (outMem Q.tm xs) [] [] [] []⟩ := by
  apply congrArg (fun (stk : ∀ k, List (Γ P Q k)) => (TM2.Cfg.mk none (.inl P.tm.initialState) stk : Cfg (Γ P Q) (L P Q) (V P Q)))
  funext k
  rcases k with k | (k | k)
  · simp [mem,machine]
  · by_cases h : k = Q.tm.k₁
    · subst k; simp [haltList,outMem,mem,machine]
    · simp [haltList,outMem,mem,machine,h]
  · fin_cases k <;> rfl

theorem outputs {xs : List (Option Bool)} {a b : List Bool} {np nq : ℕ}
    (left : TM2OutputsInTime P.tm (xs.map P.inputAlphabet.symm)
      (some (a.map P.outputAlphabet.symm)) np)
    (right : TM2OutputsInTime Q.tm ((machineInput a []).map Q.inputAlphabet.symm)
      (some (b.map Q.outputAlphabet.symm)) nq) :
    Nonempty (TM2OutputsInTime (machine P Q).tm (xs.map P.inputAlphabet.symm)
      (some (b.map Q.outputAlphabet.symm)) (np+nq+2*a.length+4)) := by
  let steps := 1 + right.steps + (a.length+1) + 1 + (a.length+1) + left.steps
  refine ⟨{steps := steps, steps_le_m := ?_, evals_in_steps := ?_}⟩
  · change (flip bind (machine P Q).tm.step)^[steps]
      (some (initList (machine P Q).tm (xs.map P.inputAlphabet.symm))) =
      some (haltList (machine P Q).tm (b.map Q.outputAlphabet.symm))
    rw [fromInput]
    dsimp only [steps]
    rw [Function.iterate_add_apply,Function.iterate_add_apply,Function.iterate_add_apply,
      Function.iterate_add_apply,Function.iterate_add_apply]
    erw [leftSimulation P Q left]
    have rev := reverse_run P Q (.inl P.tm.k₁) P.outputAlphabet 2 6
      (by intro eq; cases eq) rfl
      (mem P Q (fun _ => []) (fun _ => []) [] [] [] []) a [] (.inl P.tm.initialState)
    erw [List.append_nil,leftCollectMem P Q (a.map P.outputAlphabet.symm) [] [],
      leftCollectMem P Q [] a.reverse [],emptyOutput] at rev
    erw [rev]
    have sep :
        (flip bind (machine P Q).tm.step)^[1]
          (some (cfg P Q 6 (tag P Q (some none)) (fun _ => []) (fun _ => []) [] [] a.reverse [])) =
        some (cfg P Q 4 (tag P Q (some none)) (fun _ => [])
          (inMem Q.tm [Q.inputAlphabet.symm none]) [] [] a.reverse []) := by
      change some (point (phase P Q 4) (tag P Q (some none))
        (Function.update (mem P Q (fun _ => []) (fun _ => []) [] [] a.reverse [])
          (.inr (.inl Q.tm.k₀)) (Q.inputAlphabet.symm none ::
            mem P Q (fun _ => []) (fun _ => []) [] [] a.reverse [] (.inr (.inl Q.tm.k₀))))) = _
      erw [separator P Q]
    erw [sep,send_run P Q a,rightSimulation P Q (fun _ => []) right,toOutput]; rfl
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
    controlSize (machine P Q).tm = controlSize P.tm + controlSize Q.tm + 43 := by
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
  have scan : (∑ i : Fin 7, statementSize (machine P Q).tm (code P Q (phase P Q i))) = 18 := by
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

theorem finiteAlphabet
    (p : ∀ k, Finite (P.tm.Γ k)) (q : ∀ k, Finite (Q.tm.Γ k)) :
    ∀ k, Finite ((machine P Q).tm.Γ k) := by
  rintro (k | k | k)
  · exact p k
  · exact q k
  · change Finite (if k.val < 2 then Option Bool else Bool)
    split <;> infer_instance

end ProtogaLattice.Protocols.IVC.PhysicalTapeSequence
