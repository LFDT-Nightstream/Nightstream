import ProtogaLattice.Implementation.IVC.Compiler.Cutoff
import ProtogaLattice.Proofs.Compiler.Framing.MatrixReader
import ProtogaLattice.Implementation.Machines.Bytecode.BytePipeline

/-!
# Prefixing a sparse matrix payload with its binary cell count
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.MatrixFrame

open Turing Protocols.IVC.ByteSubroutine
open CellReader (Byte digits)
open MatrixReader (word cellBytes)

inductive Stack | main | saved | count (side : Bool)
  deriving DecidableEq
instance : Fintype Stack := ⟨{.main,.saved,.count false,.count true},by
  intro i; cases i with | main | saved => decide | count b => cases b <;> decide⟩

inductive Label | copy (phase : Fin 3) | restore | halve (side odd : Bool) | test (side : Bool)
  deriving DecidableEq, Fintype

def jump (l : Label) : Code Stack Label (Option Byte) := .load (fun _ => none) (.goto fun _ => l)

def machine : FinTM2 where
  K := Stack
  k₀ := .main
  k₁ := .main
  Γ _ := Byte
  Λ := Label
  main := .copy 0
  σ := Option Byte
  initialState := none
  m
    | .copy f => .pop .main (fun _ b => b) <| .branch Option.isSome
      (.push .saved (·.getD 0) <| .branch (· == some 44)
        (if f=2 then .push (.count false) (fun _ => 0) (jump (.copy 0)) else jump (.copy (f+1)))
        (jump (.copy f))) (jump .restore)
    | .restore => .pop .saved (fun _ b => b) <| .branch Option.isSome
      (.push .main (·.getD 0) (jump .restore)) (.push .main (fun _ => 44) (jump (.halve false false)))
    | .halve side odd => .pop (.count side) (fun _ b => b) <| .branch Option.isSome
      (if odd then .push (.count (!side)) (fun _ => 0) (jump (.halve side false)) else jump (.halve side true))
      (.push .main (fun _ => if odd then 49 else 48) (jump (.test (!side))))
    | .test side => .peek (.count side) (fun _ b => b) <| .branch Option.isSome
      (jump (.halve side false)) (.load (fun _ => none) .halt)

def mem (out saved : List Byte) (jobs : Bool → ℕ) : Stack → List Byte
  | .main => out | .saved => saved | .count b => List.replicate (jobs b) 0

def jobs (side : Bool) (n k : ℕ) (i : Bool) := if i = side then n else k

def cfg (l : Label) (out saved : List Byte) (j : Bool → ℕ) : machine.Cfg := ⟨some l,none,mem out saved j⟩

abbrev Steps (n : ℕ) (s t : machine.Cfg) := (flip bind machine.step)^[n] (some s) = some t

theorem next {n : ℕ} {s t u : machine.Cfg} (h : machine.step s = some t) (run : Steps n t u) :
    Steps (n+1) s u := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]
  exact Eq.trans (congrArg ((flip bind machine.step)^[n]) h) run

theorem trans {n m : ℕ} {s t u : machine.Cfg} (h : Steps n s t) (g : Steps m t u) : Steps (n+m) s u := by
  unfold Steps at *
  rw [Nat.add_comm,Function.iterate_add_apply,h,g]

macro "frame_io" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,machine,cfg,mem,jobs,jump,List.replicate_succ,haltList, *]
   <;> congr 2 <;> funext i <;> cases i with
   | main | saved => rfl
   | count b => cases b <;> simp [Function.update,mem,jobs,List.replicate_succ]))

def low (odd : Bool) : Byte := if odd then 49 else 48

theorem halve (side odd : Bool) (n k : ℕ) (out : List Byte) :
    Steps (n+1) (cfg (.halve side odd) out [] (jobs side n k))
      (cfg (.test (!side)) (low (decide ((n+odd.toNat)%2=1))::out) []
        (jobs (!side) (k+(n+odd.toNat)/2) 0)) := by
  induction n generalizing k odd with
  | zero =>
    apply next (run := (rfl : Steps 0 _ _))
    cases side <;> cases odd <;> simp [low] <;> frame_io
  | succ n ih =>
    cases odd with
    | false =>
      have rest := ih true k
      apply next (t := cfg (.halve side true) out [] (jobs side n k))
      · cases side <;> frame_io
      · simpa [Nat.add_assoc] using rest
    | true =>
      have rest := ih false (k+1)
      apply next (t := cfg (.halve side false) out [] (jobs side n (k+1)))
      · cases side <;> frame_io
      · simp only [Bool.toNat_true, Bool.toNat_false, Nat.add_zero] at rest ⊢
        simpa only [show (n+1+1)%2 = n%2 by omega, show k+(n+1+1)/2 = k+1+n/2 by omega] using rest

theorem count_digits (n : ℕ) (side : Bool) (out : List Byte) :
    ∃ m ≤ 4*n+3, Steps m (cfg (.halve side false) out [] (jobs side n 0)) (haltList machine (digits n ++ out)) := by
  induction n using Nat.strong_induction_on generalizing side out with
  | ind n ih =>
    have lowbit : low (decide (n%2=1)) = CompilerCutoff.digit n := by
      rcases (show n%2=0 ∨ n%2=1 by omega) with h | h <;> simp [low,CompilerCutoff.digit,h]
    have first := halve side false n 0 out
    simp only [Bool.toNat_false,Nat.add_zero,Nat.zero_add,lowbit] at first
    by_cases small : n < 2
    · have stop : Steps 1 (cfg (.test (!side)) (CompilerCutoff.digit n::out) [] (jobs (!side) (n/2) 0))
          (haltList machine (digits n ++ out)) := by
        apply next (run := (rfl : Steps 0 _ _))
        interval_cases n <;> cases side <;> frame_io
      exact ⟨n+1+1,by omega,trans first stop⟩
    · let q := n/2
      have positive : 0 < q := by dsimp [q]; omega
      let b : Fin 2 := ⟨n%2,Nat.mod_lt _ (by decide)⟩
      have ds := CompilerCutoff.digits_split positive b
      rw [show 2*q+b.val=n by dsimp [q,b]; omega] at ds
      have bitEq : CompilerCutoff.digit b.val = CompilerCutoff.digit n := by simp [b,CompilerCutoff.digit]
      have step : machine.step (cfg (.test (!side)) (CompilerCutoff.digit n::out) [] (jobs (!side) q 0)) =
          some (cfg (.halve (!side) false) (CompilerCutoff.digit n::out) [] (jobs (!side) q 0)) := by
        obtain ⟨v,hv⟩ := Nat.exists_eq_succ_of_ne_zero positive.ne'
        rw [hv]
        cases side <;> frame_io
      obtain ⟨m,limit,rest⟩ := ih q (Nat.div_lt_self (by omega) (by decide)) (!side) (CompilerCutoff.digit n::out)
      refine ⟨(n+1)+(m+1), by dsimp [q] at limit; omega, ?_⟩
      rw [ds,bitEq,List.append_assoc,List.singleton_append]
      exact trans first (next step rest)

theorem copy_digits (f : Fin 3) (ds tail rev : List Byte) (n : ℕ) (safe : 44 ∉ ds) :
    Steps (ds.length+1) (cfg (.copy f) (ds++44::tail) rev (jobs false n 0))
      (cfg (.copy (f+1)) tail (44::ds.reverse++rev) (jobs false (n+if f=2 then 1 else 0) 0)) := by
  induction ds generalizing rev with
  | nil =>
    apply next (run := (rfl : Steps 0 _ _))
    fin_cases f <;> frame_io
  | cons x xs ih =>
    have hx : (44 : Byte) ≠ x := fun h => safe (List.mem_cons.mpr (.inl h))
    have hs : (44 : Byte) ∉ xs := fun h => safe (List.mem_cons_of_mem x h)
    have neq : x ≠ 44 := Ne.symm hx
    simp only [List.length_cons,List.reverse_cons,List.cons_append,List.append_assoc]
    apply next (t := cfg (.copy f) (xs++44::tail) (x::rev) (jobs false n 0))
    · simp [FinTM2.step,TM2.step,TM2.stepAux,machine,cfg,mem,jump,neq]
      congr 2; funext k; cases k <;> rfl
    · exact ih (x::rev) hs

theorem copy_word (f : Fin 3) (v : ℕ) (tail rev : List Byte) (n : ℕ) :
    Steps (word v).length (cfg (.copy f) (word v++tail) rev (jobs false n 0))
      (cfg (.copy (f+1)) tail ((word v).reverse++rev) (jobs false (n+if f=2 then 1 else 0) 0)) := by
  simpa [word,List.append_assoc] using copy_digits f (digits v) tail rev n (CellReader.comma_not_mem v)

theorem copy_cell {r c : ℕ} (v : FqCell Params.v1Modulus r c) (tail rev : List Byte) (n : ℕ) :
    Steps (cellBytes v).length (cfg (.copy 0) (cellBytes v++tail) rev (jobs false n 0))
      (cfg (.copy 0) tail ((cellBytes v).reverse++rev) (jobs false (n+1) 0)) := by
  have first := copy_word 0 v.row.val (word v.col.val++word v.val.val++tail) rev n
  have second := copy_word 1 v.col.val (word v.val.val++tail) ((word v.row.val).reverse++rev) n
  have third := copy_word 2 v.val.val tail ((word v.col.val).reverse++(word v.row.val).reverse++rev) n
  simp only [show (0+1 : Fin 3)=1 by decide,show (1+1 : Fin 3)=2 by decide,
    show (2+1 : Fin 3)=0 by decide,show (0 : Fin 3) ≠ 2 by decide,show (1 : Fin 3) ≠ 2 by decide,
    ite_false,ite_true,Nat.add_zero,List.append_assoc] at first second third
  simpa [cellBytes,List.append_assoc,Nat.add_assoc] using trans (trans first second) third

theorem copy_cells {r c : ℕ} (vs : List (FqCell Params.v1Modulus r c)) (tail rev : List Byte) (n : ℕ) :
    Steps (vs.flatMap cellBytes).length (cfg (.copy 0) (vs.flatMap cellBytes++tail) rev (jobs false n 0))
      (cfg (.copy 0) tail ((vs.flatMap cellBytes).reverse++rev) (jobs false (n+vs.length) 0)) := by
  induction vs generalizing rev n with
  | nil => rfl
  | cons v vs ih =>
    have first := copy_cell v (vs.flatMap cellBytes++tail) rev n
    have rest := ih ((cellBytes v).reverse++rev) (n+1)
    simpa [List.append_assoc, Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using trans first rest

theorem restore (saved out : List Byte) (n : ℕ) :
    Steps (saved.length+1) (cfg .restore out saved (jobs false n 0))
      (cfg (.halve false false) (44::saved.reverse++out) [] (jobs false n 0)) := by
  induction saved generalizing out with
  | nil =>
    apply next (run := (rfl : Steps 0 _ _))
    frame_io
  | cons v vs ih =>
    simp only [List.length_cons,List.reverse_cons,List.cons_append,List.append_assoc]
    apply next (run := ih (v::out)); frame_io

def program : Protocols.IVC.BytePipeline.Program Stack Label (Option Byte) :=
  ⟨.main,.copy 0,none,machine.m⟩

theorem cell_count_bound {r c : ℕ} (vs : List (FqCell Params.v1Modulus r c)) :
    vs.length ≤ (vs.flatMap cellBytes).length := by
  induction vs with
  | nil => rfl
  | cons v vs ih =>
    simp only [List.length_cons,List.flatMap_cons,cellBytes,List.length_append,MatrixReader.word_length]
    omega

theorem frame_time {r c : ℕ} (vs : List (FqCell Params.v1Modulus r c)) :
    Nonempty (TM2OutputsInTime program.tm (vs.flatMap cellBytes) (some (word vs.length ++ vs.flatMap cellBytes))
      (6*(vs.flatMap cellBytes).length+5)) := by
  let payload := vs.flatMap cellBytes
  have copy := copy_cells vs [] [] 0
  simp only [List.append_nil,Nat.zero_add] at copy
  have switch : machine.step (cfg (.copy 0) [] payload.reverse (jobs false vs.length 0)) =
      some (cfg .restore [] payload.reverse (jobs false vs.length 0)) := by frame_io
  have move := restore payload.reverse [] vs.length
  simp only [List.reverse_reverse,List.append_nil,List.length_reverse] at move
  obtain ⟨m,bnd,out⟩ := count_digits vs.length false (44::payload)
  have all := trans copy (next switch (trans move out))
  have start : initList machine payload = cfg (.copy 0) payload [] (jobs false 0 0) := by
    unfold initList cfg
    congr 1; funext s; cases s with
    | main | saved => rfl
    | count b => cases b <;> rfl
  refine ⟨{ steps := payload.length + (payload.length + 1 + m + 1), evals_in_steps := ?_, steps_le_m := ?_ }⟩
  · change (flip bind machine.step)^[_] (some (initList machine payload)) = some (haltList machine _)
    rw [start]
    simpa only [word,List.append_assoc,List.singleton_append] using all
  · have size := cell_count_bound vs
    dsimp only [payload] at *
    omega

theorem computes {α : Type} {r c : α → ℕ} (entries : (x : α) → List (FqCell Params.v1Modulus (r x) (c x))) :
    program.Computes (fun x => (entries x).flatMap cellBytes)
      (fun x => word (entries x).length ++ (entries x).flatMap cellBytes) := by
  refine ⟨Polynomial.C 6*Polynomial.X+5,fun x => ?_⟩
  simp only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_C,Polynomial.eval_X,Polynomial.eval_ofNat]
  exact frame_time (entries x)

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.MatrixFrame
