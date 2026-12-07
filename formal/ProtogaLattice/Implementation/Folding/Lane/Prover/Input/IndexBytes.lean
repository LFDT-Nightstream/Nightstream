import ProtogaLattice.Implementation.Folding.Lane.Prover.Input.Index
import ProtogaLattice.Implementation.IVC.Verifier.Key.Words.Stream

/-!
# Serializing the honest fold index for the Fiat–Shamir transcript
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.FoldProverInput.IndexBytes

open Turing Protocols.IVC BytePipeline ByteSubroutine CompilerModel.CompilerCCS
open CompilerModel (bits)
open CellReader (digits)
open BlockMap (Runs runs_join runs_step)
open KeyLayoutReader (Stack State Label jump)
open FieldCodec (mem)

attribute [local instance] Circuit.fact_nonSquare_v1

def low : ℕ → List UInt8 → List UInt8
  | 0,_ => []
  | k+1,xs => xs.head?.getD 48 :: low k xs.tail

theorem low_nil (k : ℕ) : low k [] = List.replicate k 48 := by
  induction k with
  | zero => rfl
  | succ k ih => rw [low,List.replicate_succ]; exact congrArg (48 :: ·) ih

theorem low_digits (n k : ℕ) : low k (digits n).reverse = FieldBits.fixed n k := by
  induction k generalizing n with
  | zero => simp [low,FieldBits.fixed]
  | succ k ih =>
    rw [FieldBits.fixed_succ]
    rcases lt_or_ge n 2 with small | large
    · interval_cases n
      · change 48 :: low k [] = 48 :: FieldBits.fixed 0 k
        rw [low_nil,FieldBits.fixed_zero]
      · change 49 :: low k [] = 49 :: FieldBits.fixed 0 k
        rw [low_nil,FieldBits.fixed_zero]
    · rw [FieldBits.digit_succ n large,List.reverse_append]
      change _ :: low k (digits (n/2)).reverse = _ :: _
      rw [ih]; rfl

def fill : ℕ → Code Stack Label State → Code Stack Label State
  | 0,k => k
  | n+1,k => .pop (some false) (fun _ b => b) (.push (some true) (·.getD 48) (fill n k))

def program : Program Stack Label State where
  io := none
  main := 0
  init := none
  code
    | 0 => .pop none (fun _ b => b) (.branch (· == some 44) (jump 1)
        (.push (some false) (·.getD 0) (jump 0)))
    | 1 => fill 64 (jump 2)
    | 2 => .pop (some false) (fun _ b => b) (.branch Option.isSome (jump 2) (jump 3))
    | 3 => .pop (some true) (fun _ b => b) (.branch Option.isSome (.push none (·.getD 0) (jump 3)) .halt)

def cfg (l : Label) (xs rev out : List UInt8) : program.tm.Cfg := ⟨some l,none,mem xs rev out⟩

theorem cons {a b c : program.tm.Cfg} {n : ℕ} (step : program.tm.step a=some b) (rest : Runs program.tm b c n) :
    Runs program.tm a c (n+1) := by simpa only [Nat.one_add] using runs_join (runs_step step) rest

macro "index_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,jump,Function.update,mem,haltList, *]
   try (congr 2; funext k; cases k with | none => rfl | some b => cases b <;> rfl)))

theorem reverse (ds rev : List UInt8) (safe : 44 ∉ ds) :
    Runs program.tm (cfg 0 (ds++[44]) rev []) (cfg 1 [] (ds.reverse++rev) []) (ds.length+1) := by
  induction ds generalizing rev with
  | nil => apply runs_step; index_step
  | cons x xs ih =>
    have ne : x≠44 := fun eq => safe (by simp [eq])
    apply cons (b := cfg 0 (xs++[44]) (x::rev) [])
    · index_step
    · simpa only [List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons] using
        ih (x::rev) (fun m => safe (.tail _ m))

theorem pop_rev (xs r rs out : List UInt8) : Function.update (mem xs r out) (some false) rs = mem xs rs out := by
  funext k; cases k with | none => rfl | some b => cases b <;> rfl

theorem push_out (xs r out t : List UInt8) : Function.update (mem xs r out) (some true) t = mem xs r t := by
  funext k; cases k with | none => rfl | some b => cases b <;> rfl

theorem filled (n : ℕ) (xs rev out : List UInt8) (state : State) :
    TM2.stepAux (fill n (jump 2)) state (mem xs rev out) =
      TM2.stepAux (jump 2) none (mem xs (rev.drop n) ((low n rev).reverse++out)) := by
  induction n generalizing rev out state with
  | zero => simp [fill,low,jump,TM2.stepAux]
  | succ n ih =>
    simp only [fill,TM2.stepAux,show mem xs rev out (some false)=rev from rfl,pop_rev,
      show mem xs rev.tail out (some true)=out from rfl,push_out,ih,low,List.reverse_cons,
      List.append_assoc,List.singleton_append]
    cases rev with
    | nil => simp only [List.tail_nil,List.drop_nil]
    | cons b bs => rfl

theorem clear (xs rev out : List UInt8) :
    Runs program.tm (cfg 2 xs rev out) (cfg 3 xs [] out) (rev.length+1) := by
  induction rev with
  | nil => apply runs_step; index_step
  | cons x rev ih => apply cons (b := cfg 2 xs rev out) _ ih; index_step

theorem restore (xs out : List UInt8) :
    Runs program.tm (cfg 3 xs [] out) (haltList program.tm (out.reverse++xs)) (out.length+1) := by
  induction out generalizing xs with
  | nil => apply runs_step; index_step
  | cons b out ih =>
    apply cons (b := cfg 3 (b::xs) [] out)
    · index_step
    · simpa only [List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons] using ih (b::xs)

theorem time (n : ℕ) : Nonempty (TM2OutputsInTime program.tm (bits [n])
    (some (FieldBits.fixed n 64)) (2*(bits [n]).length+67)) := by
  let ds := digits n
  let r := ds.reverse
  let out := (low 64 r).reverse
  have start : initList program.tm (bits [n]) = cfg 0 (ds++[44]) [] [] := by
    have eqv : bits [n] = ds++[44] := by simp only [bits,ds,digits,List.flatMap_cons,List.flatMap_nil,List.append_nil]
    rw [eqv]; apply congrArg (TM2.Cfg.mk _ _); funext k; cases k with | none => rfl | some b => cases b <;> rfl
  have read := reverse ds [] (CellReader.comma_not_mem n)
  simp only [List.append_nil] at read
  have choose : program.tm.step (cfg 1 [] r []) = some (cfg 2 [] (r.drop 64) out) := by
    change some (TM2.stepAux (fill 64 (jump 2)) none (mem [] r [])) = _
    rw [filled,List.append_nil]; rfl
  have all := runs_join (runs_join (runs_join read (runs_step choose)) (clear [] (r.drop 64) out)) (restore [] out)
  have result : out.reverse ++ [] = FieldBits.fixed n 64 := by simp only [out,r,ds,List.reverse_reverse,List.append_nil,low_digits]
  rw [result,←start] at all
  have size : (bits [n]).length = ds.length+1 := by simp [bits,ds,digits]
  have outLen : out.length = 64 := by rw [show out.length=(low 64 (digits n).reverse).length from List.length_reverse,low_digits,FieldBits.fixed,List.length_ofFn]
  have short : (r.drop 64).length ≤ ds.length := by simp [r]
  exact ⟨{steps:=_,evals_in_steps:=all,steps_le_m:=by omega}⟩

theorem word_bits (n : ℕ) : (wordBytes 8 n).flatMap KeyDigestWire.bits = FieldBits.fixed n 64 := by
  have bytes : wordBytes 8 n = List.ofFn (fun i : Fin 8 => UInt8.ofNat (n/256^i.val)) := by
    apply List.ext_getElem?; intro i; by_cases h : i<8
    · rw [getElem?_wordBytes _ h,List.getElem?_ofFn,dite_eq_left h]
    · rw [List.getElem?_eq_none (by rw [length_wordBytes]; omega),List.getElem?_eq_none (by rw [List.length_ofFn]; omega)]
  rw [bytes,List.flatMap_def,List.map_ofFn,FieldBits.fixed,List.ofFn_mul (m:=8) (n:=8)]
  apply congrArg List.flatten; apply congrArg List.ofFn; funext i
  apply congrArg List.ofFn; funext j
  simp only [UInt8.toNat_ofNat',show (256:ℕ)=2^8 by rfl,←pow_mul,Nat.testBit_mod_two_pow,
    j.isLt,decide_true,Bool.true_and,Nat.testBit_div_two_pow,Nat.add_comm,Nat.mul_comm]

set_option maxRecDepth 2048 in
theorem control : controlSize program.tm ≤ 1200 := by
  have bytes : Fintype.card UInt8 = 256 := by
    simpa using Fintype.card_congr (Equiv.ofBijective UInt8.toFin ⟨fun _ _ => UInt8.toFin_inj.mp,fun i => ⟨UInt8.ofFin i,rfl⟩⟩)
  rw [program_control]
  simp only [Stack,State,Label,Fintype.card_fin,Fintype.card_option,Fintype.card_bool,bytes]
  decide

theorem text_to_bytes : BytePolynomial.Computes (fun n : ℕ => bits [n]) (wordBytes 8) := by
  have scan : ByteTime.Timed 1200 (fun n => 2*(bits [n]).length+67)
      (fun n : ℕ => bits [n]) (fun n => FieldBits.fixed n 64) := ⟨⟨program⟩,control,time⟩
  have pack := KeyWordStream.pack_bytes
  obtain ⟨a,bound,run⟩ := pack
  have bytes : ByteTime.Timed KeyWordStream.byteCost (fun _ : ℕ => 42)
      (fun n => FieldBits.fixed n 64) (wordBytes 8) := by
    refine ⟨a,bound,fun n => ?_⟩
    have out := run (wordBytes 8 n)
    simpa only [word_bits,length_wordBytes,id_eq] using out
  exact (BytePolynomial.fromTime scan (2*Polynomial.X+67) (by intro n; simp)).follow (BytePolynomial.fromFixed bytes)

/-- The payload of DR-008's pgl/index absorb is the low eight bytes of the original index,
even if the unbounded textual index exceeds 64 bits. -/
theorem absorbed_index : BytePolynomial.Computes ProverInput.bytes (fun p => wordBytes 8 p.state.run.index) :=
  index.follow (text_to_bytes.on fun p : ProverInput => p.state.run.index)

theorem honest_absorb (p : ProverInput) :
    let X := p.setup.lane
    let st := (laneHonestStep X.xof X.dk.cs X.b X.lay X.idx X.bits X.key X.pp p.state.run p.state.fresh.2 p.state.w).1
    (laneStatementAbsorbs X.xof.digest st)[1]? = some ("pgl/index",wordBytes 8 p.state.run.index) := rfl

end ProtogaLattice.Exec.IVC.LaneCost.FoldProverInput.IndexBytes
