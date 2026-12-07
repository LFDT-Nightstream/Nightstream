import ProtogaLattice.Implementation.Machines.Bytecode.BytePolynomial
import ProtogaLattice.Proofs.IVC.Verifier.Key.Input.Layout

/-!
# Separating the setup request from the honest prover state
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.FoldProverInput

open Turing Protocols.IVC BytePipeline CompilerModel.CompilerCCS
open CompilerModel (bits fieldWords)
open BlockMap (Runs runs_join runs_step)
open KeyLayoutReader (Stack State Label jump mem)

def slice (keepBody : Bool) : Program Stack Label State where
  io := none
  main := 0
  init := none
  code
    | 0 => .pop none (fun _ b => b) (.branch (· == some 0)
        (.push (some false) (fun _ => 0) (jump 0)) (jump 1))
    | 1 => .pop (some false) (fun _ b => b) (.branch Option.isSome
        (.pop none (fun _ b => b) (if keepBody then .push (some true) (·.getD 0) (jump 1) else jump 1))
        (if keepBody then jump 2 else .halt))
    | 2 => .pop none (fun _ b => b) (.branch Option.isSome (jump 2) (jump 3))
    | 3 => .pop (some true) (fun _ b => b) (.branch Option.isSome (.push none (·.getD 0) (jump 3)) .halt)

def cfg (keep : Bool) (l : Label) (xs rev : List UInt8) (n : ℕ) : (slice keep).tm.Cfg :=
  ⟨some l,none,mem xs rev n⟩

theorem cons {keep : Bool} {a b c : (slice keep).tm.Cfg} {n : ℕ}
    (enter : (slice keep).tm.step a = some b) (rest : Runs (slice keep).tm b c n) :
    Runs (slice keep).tm a c (n+1) := by simpa only [Nat.one_add] using runs_join (runs_step enter) rest

macro "frame_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,slice,cfg,jump,Function.update,mem,List.replicate_succ,haltList, *]
   try (congr 2; funext k; cases k with | none => rfl | some b => cases b <;> rfl)))

theorem count (keep : Bool) (n used : ℕ) (xs : List UInt8) :
    Runs (slice keep).tm (cfg keep 0 (List.replicate n 0 ++ 1 :: xs) [] used)
      (cfg keep 1 xs [] (used+n)) (n+1) := by
  induction n generalizing used with
  | zero => apply runs_step; frame_step
  | succ n ih =>
    rw [List.replicate_succ,List.cons_append]
    apply cons (b := cfg keep 0 (List.replicate n 0 ++ 1 :: xs) [] (used+1))
    · frame_step
    · simpa only [Nat.add_right_comm,Nat.add_assoc] using ih (used+1)

theorem skip_body (body tail : List UInt8) :
    Runs (slice false).tm (cfg false 1 (body++tail) [] body.length) (haltList (slice false).tm tail) (body.length+1) := by
  induction body with
  | nil => apply runs_step; frame_step
  | cons x xs ih => apply cons (b := cfg false 1 (xs++tail) [] xs.length) _ ih; frame_step

theorem keep_body (body tail rev : List UInt8) :
    Runs (slice true).tm (cfg true 1 (body++tail) rev body.length) (cfg true 2 tail (body.reverse++rev) 0) (body.length+1) := by
  induction body generalizing rev with
  | nil => apply runs_step; frame_step
  | cons x xs ih =>
    apply cons (b := cfg true 1 (xs++tail) (x::rev) xs.length)
    · frame_step
    · simpa only [List.reverse_cons,List.singleton_append,List.append_assoc,List.length_cons] using ih (x::rev)

theorem clear_tail (tail rev : List UInt8) : Runs (slice true).tm (cfg true 2 tail rev 0) (cfg true 3 [] rev 0) (tail.length+1) := by
  induction tail with
  | nil => apply runs_step; frame_step
  | cons x xs ih => apply cons (b := cfg true 2 xs rev 0) _ ih; frame_step

theorem restore (xs out : List UInt8) :
    Runs (slice true).tm (cfg true 3 out xs 0) (haltList (slice true).tm (xs.reverse++out)) (xs.length+1) := by
  induction xs generalizing out with
  | nil => apply runs_step; frame_step
  | cons x xs ih =>
    apply cons (b := cfg true 3 (x::out) xs 0)
    · frame_step
    · simpa only [List.reverse_cons,List.singleton_append,List.append_assoc,List.length_cons] using ih (x::out)

def unary (body tail : List UInt8) := List.replicate body.length (0 : UInt8) ++ 1 :: (body++tail)

theorem slice_time (keep : Bool) (body tail : List UInt8) :
    Nonempty (TM2OutputsInTime (slice keep).tm (unary body tail) (some (if keep then body else tail))
      (3*body.length+tail.length+4)) := by
  have start : initList (slice keep).tm (unary body tail) = cfg keep 0 (unary body tail) [] 0 := by
    apply congrArg (TM2.Cfg.mk _ _); funext k; cases k with | none => rfl | some b => cases b <;> rfl
  have pre := count keep body.length 0 (body++tail)
  simp only [Nat.zero_add] at pre
  change Runs (slice keep).tm (cfg keep 0 (unary body tail) [] 0) _ _ at pre
  rw [← start] at pre
  cases keep
  · have done := runs_join pre (skip_body body tail)
    exact ⟨{steps:=_,evals_in_steps:=done,steps_le_m:=by omega}⟩
  · have select := keep_body body tail []
    simp only [List.append_nil] at select
    have done := runs_join (runs_join (runs_join pre select) (clear_tail tail body.reverse)) (restore body.reverse [])
    simp only [List.reverse_reverse,List.append_nil,List.length_reverse] at done
    exact ⟨{steps:=_,evals_in_steps:=done,steps_le_m:=by omega}⟩

def program (keepBody : Bool) := thenRun KeyInputLayout.count (slice keepBody)

def source (body tail : List UInt8) := framed body ++ tail

theorem frame_time (keep : Bool) (body tail : List UInt8) :
    let N := (source body tail).length
    Nonempty (TM2OutputsInTime (program keep).tm (source body tail) (some (if keep then body else tail))
      (3*N^2+8*N+8)) := by
  let n := body.length
  let d := (CellReader.digits n).length
  let N := (source body tail).length
  have read := RecordCount.read_count n (body++tail)
  have input : bits [n] ++ (body++tail) = source body tail := by simp only [source,framed,n,List.append_assoc]
  rw [input] at read
  have run := thenRun_time KeyInputLayout.count (slice keep) (source body tail) (unary body tail) (if keep then body else tail)
    (d*(3*n+4)+n+2) (3*body.length+tail.length+4) read (slice_time keep body tail)
  have size : N = d+1+n+tail.length := by
    simp only [N,source,framed,List.length_append,d,n,CellReader.digits,bits,List.flatMap_cons,List.flatMap_nil,
      List.append_nil,List.length_singleton,List.length_map]
  have bound := Nat.mul_le_mul (show d≤N by omega) (show 3*n+4 ≤ 3*N+4 by omega)
  obtain ⟨r⟩ := run
  exact ⟨{r with steps_le_m := r.steps_le_m.trans (by change _ ≤ 3*N^2+8*N+8; dsimp only [n] at *; nlinarith)}⟩

theorem control (keep : Bool) : controlSize (program keep).tm ≤ 2206 := by
  have bytes : Fintype.card UInt8 = 256 := by
    simpa using Fintype.card_congr (Equiv.ofBijective UInt8.toFin ⟨fun _ _ => UInt8.toFin_inj.mp,fun i => ⟨UInt8.ofFin i,rfl⟩⟩)
  have first : controlSize KeyInputLayout.count.tm ≤ 1100 := by
    rw [program_control]
    simp only [RecordCount.Lab,Fintype.card_prod,Fintype.card_option,Fintype.card_bool,bytes]
    decide
  have second : controlSize (slice keep).tm ≤ 1100 := by
    rw [program_control]
    simp only [Stack,State,Label,Fintype.card_fin,Fintype.card_option,Fintype.card_bool,bytes]
    cases keep <;> decide
  exact (thenRun_control _ _).trans (Nat.add_le_add_right (Nat.add_le_add first second) 6)

theorem frame (keep : Bool) : BytePolynomial.Computes (fun x : List UInt8 × List UInt8 => source x.1 x.2)
    (fun x => if keep then x.1 else x.2) := by
  let f (x : List UInt8 × List UInt8) := source x.1 x.2
  have timed : ByteTime.Timed 2206 (fun x => 3*(f x).length^2+8*(f x).length+8) f
      (fun x => if keep then x.1 else x.2) := ⟨⟨program keep⟩,control keep,fun x => frame_time keep x.1 x.2⟩
  exact BytePolynomial.fromTime timed (3*Polynomial.X^2+8*Polynomial.X+8) (by intro x; simp [f])

def dynamic (p : ProverInput) :=
  let s := p.state
  bits (s.run.index :: fieldWords s.zi ++ fieldWords s.fresh.2) ++ laneAccBytes s.run.acc ++
    RqC.encodeVec s.run.w ++ RqC.encodeVec s.fresh.1 ++ RqC.encodeVec s.w

theorem bytes (p : ProverInput) : source p.setup.bytes (dynamic p) = p.bytes := by
  simp only [source,dynamic,ProverInput.bytes,List.append_assoc]

/-- The two projections recover the setup and the remaining prover request with any trailing bytes,
including when its binary setup word or dynamic index takes more than one byte. -/
theorem projections (keep : Bool) : BytePolynomial.Computes (fun x : ProverInput × List UInt8 => x.1.bytes ++ x.2)
    (fun x => if keep then x.1.setup.bytes else dynamic x.1 ++ x.2) := by
  have run := (frame keep).on (fun x : ProverInput × List UInt8 => (x.1.setup.bytes,dynamic x.1++x.2))
  have eqv (p : ProverInput) (tail : List UInt8) : source p.setup.bytes (dynamic p++tail) = p.bytes++tail := by
    rw [← bytes p]; simp only [source,List.append_assoc]
  simpa only [eqv] using run

theorem setup : BytePolynomial.Computes ProverInput.bytes (fun p => p.setup.bytes) := by
  simpa only [bytes,ite_true] using (frame true).on (fun p : ProverInput => (p.setup.bytes,dynamic p))

theorem remainder : BytePolynomial.Computes ProverInput.bytes dynamic := by
  simpa only [bytes,Bool.false_eq_true,ite_false] using (frame false).on (fun p : ProverInput => (p.setup.bytes,dynamic p))

end ProtogaLattice.Exec.IVC.LaneCost.FoldProverInput
