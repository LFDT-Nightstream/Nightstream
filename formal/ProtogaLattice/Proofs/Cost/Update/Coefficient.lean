import ProtogaLattice.Proofs.Cost.Update.Affine

/-!
# Affine evaluation of sparse coefficients on the original update request
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateCount

open Turing Protocols.IVC BytePipeline ByteTime CompilerModel CompilerCCS

namespace WeightedMap

open ByteSubroutine PrefixMap
open BlockMap (Slots St main drain present call acc mem doneBlock Runs runs_join runs_step put_local put_acc)

variable {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]

theorem many {α : Type} (a : Program K L V) (z extra : ℕ) (src dst : α → List UInt8)
    (pos : ∀ x, src x ≠ []) (width : ∀ x, (dst x).length=z)
    (each : ∀ x (tail : List UInt8), Nonempty (TM2OutputsInTime a.tm (src x++tail) (some (dst x++tail)) ((src x).length+extra)))
    (xs : List α) (saved : List UInt8) :
    ∃ n ≤ (xs.flatMap src).length+xs.length*(extra+2), Runs (program a z).tm (cfg a z main (.inr none) (xs.flatMap src) saved)
      (cfg a z main (.inr none) [] ((xs.flatMap dst).reverse++saved)) n := by
  induction xs generalizing saved with
  | nil => exact ⟨0,by simp,rfl⟩
  | cons x xs ih =>
    obtain ⟨n,hn,h⟩ := one a (src x) (dst x) (xs.flatMap src) saved (pos x) (each x _)
    rw [width x] at h
    obtain ⟨m,hm,k⟩ := ih ((dst x).reverse++saved)
    refine ⟨n+m,by simp only [List.flatMap_cons,List.length_append,List.length_cons,Nat.succ_mul]; omega,?_⟩
    simpa only [List.flatMap_cons,List.reverse_append,List.append_assoc] using runs_join h k

theorem time {α : Type} (a : Program K L V) (z extra : ℕ) (src dst : α → List UInt8)
    (pos : ∀ x, src x ≠ []) (width : ∀ x, (dst x).length=z)
    (each : ∀ x (tail : List UInt8), Nonempty (TM2OutputsInTime a.tm (src x++tail) (some (dst x++tail)) ((src x).length+extra))) (xs : List α) :
    Nonempty (TM2OutputsInTime (program a z).tm (xs.flatMap src) (some (xs.flatMap dst)) ((xs.flatMap src).length+xs.length*(extra+2)+(xs.flatMap dst).length+2)) := by
  obtain ⟨n,hn,h⟩ := WeightedMap.many a z extra src dst pos width each xs []
  rw [List.append_nil] at h
  let rev := (xs.flatMap dst).reverse
  have first : (program a z).tm.step (cfg a z main (.inr none) [] rev) = some (cfg a z drain (.inr none) [] rev) := by
    simp [program,cfg,Program.tm,FinTM2.step,TM2.step,TM2.stepAux,main,mem,present]; rfl
  have last := release a z rev [] (.inr none)
  simp only [rev,List.reverse_reverse,List.append_nil] at last
  have init : initList (program a z).tm (xs.flatMap src) = cfg a z main (.inr none) (xs.flatMap src) [] := by
    apply congrArg (TM2.Cfg.mk _ _); funext j; rcases j with k|(b|u)
    · by_cases h : k=a.io <;> simp [mem,Program.tm,program,h]; rfl
    · cases b <;> rfl
    · rfl
  refine ⟨{steps:=n+1+(rev.length+1),steps_le_m:=by simp only [rev,List.length_reverse]; omega,evals_in_steps:=?_}⟩
  rw [init]; exact runs_join (runs_join h (runs_step first)) last

end WeightedMap

open KeyFormCoefficient (Form terms)

theorem column_stream (c : ℕ) :
    Affine (fun xs : List KeyTermHeader.Pair => xs.flatMap KeyTermHeader.record)
      (fun xs => xs.flatMap fun p => FieldMachine.packed (KeyColumnTerms.chosen c p)) := by
  refine ⟨_,265,2,⟨KeyColumnTerms.machine c⟩,le_rfl,fun xs => ?_⟩
  let dst (p : KeyTermHeader.Pair) := FieldMachine.packed (KeyColumnTerms.chosen c p)
  have h := WeightedMap.time (KeyColumnTerms.reader c) 64 198 KeyTermHeader.record dst
    (fun _ => by simp [KeyTermHeader.record,MatrixReader.word]) (fun _ => List.length_ofFn) (KeyColumnTerms.one c) xs
  obtain ⟨r⟩ := h
  refine ⟨{r with steps_le_m:=r.steps_le_m.trans ?_}⟩
  have count := (KeyColumnTerms.record_bounds xs).1
  have bytes : (xs.flatMap dst).length = xs.length*64 := SeededKeyMatrix.uniform_length _ _ 64 fun _ => List.length_ofFn
  rw [bytes]
  dsimp only
  omega

theorem field_sum : Affine (fun xs : List F => FieldMachine.packed 0 ++ xs.flatMap FieldMachine.packed)
    (fun xs => FieldMachine.packed xs.sum) := by
  obtain ⟨a,_,run⟩ := KeyDigestRate.scalar
  let := a.kDec
  let := a.kFin
  let := a.lFin
  let := a.vFin
  refine ⟨_,1,3,⟨BlockFold.program a.program 64 64⟩,le_rfl,fun xs => ?_⟩
  have h := BlockFold.fold_time a.program 64 64 1 FieldMachine.packed FieldMachine.packed (fun b x => x+b)
    (fun _ => List.length_ofFn) (by decide) (fun _ => List.length_ofFn) (fun b x => run (x,b)) xs 0
  have folded (ys : List F) (v : F) : ys.foldl (fun b x => x+b) v = ys.sum+v := by
    induction ys generalizing v with
    | nil => simp
    | cons x ys ih => simp only [List.foldl_cons,ih,List.sum_cons]; ac_rfl
  rw [folded,add_zero] at h
  obtain ⟨r⟩ := h
  refine ⟨{r with steps_le_m:=r.steps_le_m.trans ?_}⟩
  have size := SeededKeyMatrix.uniform_length xs FieldMachine.packed 64 fun _ => List.length_ofFn
  simp only [List.length_append,size,Nat.one_mul]
  omega

theorem coefficient (c : ℕ) : Affine KeyFormCoefficient.input (fun f => FieldMachine.packed (f.coeffAt c)) := by
  have header : Affine KeyFormCoefficient.input (fun f => (KeyTermHeader.records f).flatMap KeyTermHeader.record) :=
    ⟨_,3,3,⟨KeyTermHeader.header⟩,le_rfl,KeyTermHeader.run⟩
  have selected : Affine KeyFormCoefficient.input (fun f => (terms f c).flatMap FieldMachine.packed) := by
    simpa only [terms,List.flatMap_map] using header.follow ((column_stream c).on KeyTermHeader.records)
  have pre := ByteProgram.feasible KeyFormCoefficient.zeroBytes le_rfl (fun _ : List F => []) (fun xs => xs.flatMap FieldMachine.packed)
    (fun _ => FieldMachine.packed 0) (fun _ => rfl) (fun _ => by simp only [KeyFormCoefficient.zeroBytes,List.map_map]; rfl)
  have padded := Affine.fixed pre
  simp only [List.nil_append] at padded
  have all := selected.follow ((padded.follow field_sum).on (fun f => terms f c))
  simpa only [KeyFormCoefficient.value] using all

abbrev AcceptedUpdate := {u : Update // u.Accepted}

theorem original_form (l : Fin 4) (i : ℕ) : Affine (fun u : AcceptedUpdate => u.val.inputBytes)
    (fun u => KeyRowParser.formBytes (formAt l i u.val)) := by
  let r : Routine := ⟨formProgram l i⟩
  exact ⟨controlSize r.machine,24,14,r,le_rfl,fun u => form_time l i u.val u.property⟩

theorem update_coefficient (l : Fin 4) (i c : ℕ) :
    Affine (fun u : AcceptedUpdate => u.val.inputBytes) (fun u => FieldMachine.packed ((formAt l i u.val).coeffAt c)) := by
  exact (original_form l i).follow ((coefficient c).on (fun u : AcceptedUpdate => formAt l i u.val))

end ProtogaLattice.Exec.IVC.LaneCost.UpdateCount
