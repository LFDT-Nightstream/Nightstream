import ProtogaLattice.Implementation.Machines.Bytecode.ByteTime
import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockMap
import ProtogaLattice.Proofs.Compiler.Field.Bits

/-!
# Scanning the update wire for its tagged prior proof
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateInput

open Turing Protocols.IVC BytePipeline CompilerModel.CompilerCCS
open CompilerModel (Update bits optionalBytes fieldWords)
open BlockMap (Runs runs_step runs_join)

def prior (u : Update) := optionalBytes u.1.lane.clearProofBytes u.2.prior

def words (u : Update) :=
  [u.1.ℓz,u.1.seed.length] ++ u.1.seed.map UInt8.toNat ++ u.blockWords ++
    u.1.spans.length :: u.1.spans.map Span.word ++ [u.2.i] ++ fieldWords u.2.z0 ++ fieldWords u.2.zi ++ fieldWords u.2.advice

def tagged (b : UInt8) : Bool := b==0 || b==1

def priorProgram : Program Unit Unit Bool where
  io := ()
  main := ()
  init := false
  code _ := .peek () (fun _ b => b.any tagged) (.branch id (.load (fun _ => false) .halt)
    (.pop () (fun _ _ => false) (.goto fun _ => ())))

def start (xs : List UInt8) : priorProgram.tm.Cfg := ⟨some (),false,fun _ => xs⟩

theorem digit_is_text (n : ℕ) (b : UInt8) (mem : b ∈ CellReader.digits n) : tagged b = false := by
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    rcases lt_or_ge n 2 with small | large
    · interval_cases n
      · change b ∈ [48] at mem; simp only [List.mem_singleton] at mem; subst b; rfl
      · change b ∈ [49] at mem; simp only [List.mem_singleton] at mem; subst b; rfl
    · rw [FieldBits.digit_succ n large,List.mem_append,List.mem_singleton] at mem
      rcases mem with before | rfl
      · exact ih _ (Nat.div_lt_self (by omega) (by decide)) before
      · cases n.testBit 0 <;> rfl

theorem before_tag (ws : List ℕ) (b : UInt8) (mem : b ∈ bits ws) : tagged b = false := by
  change b ∈ ws.flatMap (fun n => CellReader.digits n ++ [44]) at mem
  obtain ⟨n,_,h⟩ := List.mem_flatMap.mp mem
  rcases List.mem_append.mp h with digit | comma
  · exact digit_is_text n b digit
  · simp only [List.mem_singleton] at comma; subst b; rfl

theorem stop (xs : List UInt8) (b : UInt8) (tail : List UInt8) (safe : ∀ c ∈ xs, tagged c = false) (tag : tagged b=true) :
    Runs priorProgram.tm (start (xs++b::tail)) (haltList priorProgram.tm (b::tail)) (xs.length+1) := by
  induction xs with
  | nil =>
    apply runs_step
    simp [priorProgram,Program.tm,FinTM2.step,TM2.step,TM2.stepAux,start,tag,haltList]
    rfl
  | cons x xs ih =>
    have skip : priorProgram.tm.step (start (x::(xs++b::tail))) = some (start (xs++b::tail)) := by
      simp [priorProgram,Program.tm,FinTM2.step,TM2.step,TM2.stepAux,start,safe x (by simp)]
      congr 2
    simpa only [List.cons_append,List.length_cons,Nat.one_add] using
      runs_join (runs_step skip) (ih (fun c hc => safe c (.tail _ hc)))

theorem prior_time (u : Update) : Nonempty (TM2OutputsInTime priorProgram.tm u.inputBytes (some (prior u)) ((bits (words u)).length+1)) := by
  let xs := bits (words u)
  have init (bs : List UInt8) : initList priorProgram.tm bs = start bs := by
    apply congrArg (TM2.Cfg.mk _ _); funext k; cases k; rfl
  have form : u.inputBytes = xs ++ prior u := rfl
  obtain ⟨tag,tail,raw,ok⟩ : ∃ t ts, prior u=t::ts ∧ tagged t=true := by
    unfold prior
    cases u.2.prior with
    | none => exact ⟨0,[],rfl,rfl⟩
    | some p => exact ⟨1,_,rfl,rfl⟩
  refine ⟨{steps:=_,steps_le_m:=le_rfl,evals_in_steps:=?_}⟩
  rw [form,raw,init]; exact stop xs tag tail (before_tag _) ok

theorem prior_control : controlSize priorProgram.tm = 266 := by
  rw [program_control]
  simp only [Fintype.card_bool,Fintype.card_unit,Fintype.sum_unique]
  rfl

/-- The prior tag is the first raw zero or one byte after canonical ASCII words. The scanner
halts on that byte and preserves the entire clear proof, including its embedded tag bytes. -/
theorem prior_affine : ByteTime.Timed 266 (fun u => u.inputBytes.length+1) Update.inputBytes prior := by
  refine ⟨⟨priorProgram⟩,prior_control.le,fun u => ?_⟩
  obtain ⟨r⟩ := prior_time u
  have len : u.inputBytes.length = (bits (words u)).length+(prior u).length := List.length_append
  exact ⟨{r with steps_le_m:=r.steps_le_m.trans (by change _ ≤ u.inputBytes.length+1; omega)}⟩

end ProtogaLattice.Exec.IVC.LaneCost.UpdateInput
