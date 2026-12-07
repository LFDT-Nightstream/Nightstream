import ProtogaLattice.Implementation.IVC.Scheme.Update.Cost.Input

/-!
# Affine extraction of the suffix after the application rows
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateCount

open Circuit CompilerModel CompilerCCS KeyRowParser
open Protocols.IVC BytePipeline ByteSubroutine Turing
open CellReader (Byte digits)
open MatrixReader (word)
open BlockMap (Runs runs_step runs_join)

private abbrev base := KeyRowParser.parser false 0

def postRows : Program Stack KeyRowParser.Label (Option Byte) :=
  { base with main := Label.count .rows, code := fun p =>
      if p=.discard then pop .output (.branch Option.isSome (jump .discard) (.load (fun _ => none) .halt))
      else base.code p }

def live (c : base.tm.Cfg) := c.l ≠ some .discard ∧ c.l ≠ some .flush ∧ c.l ≠ none

theorem step_live {x y : base.tm.Cfg} (step : base.tm.step x = some y) (hy : live y) : live x := by
  rcases x with ⟨label,v,st⟩
  rcases label with _|label
  · contradiction
  simp only [live,ne_eq,reduceCtorEq,not_false_eq_true,and_true]
  constructor
  · intro eq
    cases Option.some.inj eq
    simp [FinTM2.step,TM2.step,Program.tm,base,parser,pop,TM2.stepAux,jump] at step
    have eqy := Option.some.inj step
    split at eqy <;> subst y
    · exact hy.1 rfl
    · exact hy.2.1 rfl
  · intro eq
    cases Option.some.inj eq
    simp [FinTM2.step,TM2.step,Program.tm,base,parser,pop,carry,TM2.stepAux,jump] at step
    have eqy := Option.some.inj step
    split at eqy <;> subst y
    · exact hy.2.1 rfl
    · exact hy.2.2 rfl

theorem same_step (x : base.tm.Cfg) (h : live x) : postRows.tm.step x = base.tm.step x := by
  rcases x with ⟨label,v,st⟩
  cases label with
  | none => rfl
  | some l =>
    change KeyRowParser.Label at l
    have good : l≠.discard := fun eq => h.1 (congrArg some eq)
    have code : postRows.code l = base.code l := by simp only [postRows,ite_eq_right good]
    exact congrArg (fun cmd : Code Stack KeyRowParser.Label (Option Byte) => some (TM2.stepAux cmd v st)) code

theorem until_live {x y : base.tm.Cfg} {n : ℕ} (run : Runs base.tm x y n) (good : live y) :
    Runs postRows.tm x y n := by
  induction n generalizing y with
  | zero => exact run
  | succ n ih =>
    unfold Runs at run
    rw [Function.iterate_succ_apply'] at run
    cases previous : (flip bind base.tm.step)^[n] (some x) with
    | none => rw [previous] at run; contradiction
    | some mid =>
      rw [previous] at run
      have last : base.tm.step mid = some y := run
      have before := step_live last good
      exact runs_join (ih previous before) (runs_step ((same_step mid before).trans last))

theorem ready (rs : List (Row Params.v1Modulus)) (tail out : List Byte) :
    Within false 0 (5*(rs.flatMap rowBytes).length+9*rs.length)
      (cfg false 0 .row (rs.flatMap rowBytes++tail) out rs.length 0 0)
      (cfg false 0 .row tail ((selected false 0 rs).reverse++out) 0 0 0) := by
  induction rs generalizing out with
  | nil => exact ⟨0,le_rfl,rfl⟩
  | cons r rs ih =>
    have first := row_affine false 0 r (rs.flatMap rowBytes++tail) out rs.length
    have rest := ih ((frame false ++ formBytes (KeyCCSAssembly.select 0 r)).reverse++out)
    have h := first.add rest
    simp only [selected,List.flatMap_cons,List.reverse_append,List.append_assoc,List.length_cons] at h ⊢
    apply h.enlarge
    simp only [List.length_append]; omega

theorem erase (xs out : List Byte) :
    Runs postRows.tm (cfg false 0 .discard xs out 0 0 0) (haltList postRows.tm xs) (out.length+1) := by
  induction out with
  | nil =>
    apply runs_step
    simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,postRows,cfg,pop,mem,haltList]
    congr 2; funext k; cases k <;> rfl
  | cons a out ih =>
    have step : postRows.tm.step (cfg false 0 .discard xs (a::out) 0 0 0) = some (cfg false 0 .discard xs out 0 0 0) := by
      simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,postRows,cfg,pop,mem,jump]
      congr 2; funext k; cases k <;> rfl
    simpa only [Nat.one_add,List.length_cons] using runs_join (runs_step step) ih

theorem live_row (tail out : List Byte) : live (cfg false 0 .row tail out 0 0 0) := by
  change (some Label.row : Option KeyRowParser.Label) ≠ some .discard ∧ some Label.row ≠ some .flush ∧ some Label.row ≠ none
  decide

theorem record_suffix (rs : List (Row Params.v1Modulus)) (tail : List Byte) :
    Nonempty (TM2OutputsInTime postRows.tm (record rs tail) (some tail) (20*(record rs tail).length+5)) := by
  let w := word rs.length
  let xs := rs.flatMap rowBytes
  let out := (selected false 0 rs).reverse ++ (w.reverse++[])
  have count := word_affine false 0 .rows rs.length (xs++tail) [] 0
  change Within false 0 _ (cfg false 0 (.count .rows) (record rs tail) [] 0 0 0)
    (cfg false 0 .row (xs++tail) (w.reverse++[]) rs.length 0 0) at count
  obtain ⟨steps,bound,run⟩ := count.add (ready rs tail (w.reverse++[]))
  have h := until_live run (live_row ..)
  have fin : postRows.tm.step (cfg false 0 .row tail out 0 0 0) = some (cfg false 0 .discard tail out 0 0 0) := by
    rw [same_step _ (live_row ..)]
    parser_step
  have done := runs_join (runs_join h (runs_step fin)) (erase tail out)
  have start : initList postRows.tm (record rs tail) = cfg false 0 (.count .rows) (record rs tail) [] 0 0 0 := by
    apply congrArg (TM2.Cfg.mk _ _); funext k; cases k <;> rfl
  rw [← start] at done
  refine ⟨{steps:=_,evals_in_steps:=done,steps_le_m:=?_}⟩
  have rowBound := row_count rs
  have selectedBound := selected_length false 0 rs
  simp only [out,w,record,word,List.length_append,List.length_reverse,List.length_nil,List.length_singleton] at bound ⊢
  omega

def header (u : Update) := [u.1.ℓz,u.1.seed.length] ++ u.1.seed.map UInt8.toNat ++ [u.1.block.k]

def suffix (u : Update) := bits (u.1.spans.length :: u.1.spans.map Span.word ++
    [u.2.i] ++ fieldWords u.2.z0 ++ fieldWords u.2.zi ++ fieldWords u.2.advice) ++
  optionalBytes u.1.lane.clearProofBytes u.2.prior

theorem input (u : Update) :
    u.inputBytes = bits (header u) ++ record u.1.block.rows (suffix u) := by
  simp only [Update.inputBytes,Update.blockWords,header,record,suffix,List.cons_append,List.nil_append,
    ShapeMatrix.bits_cons,ShapeMatrix.bits_append,rows_encoding,List.append_assoc,show bits []=[] from rfl]

def suffixProgram := thenRun (Header.program 35) postRows

theorem suffix_time (u : Update) (accepted : u.Accepted) :
    Nonempty (TM2OutputsInTime suffixProgram.tm u.inputBytes (some (suffix u)) (20*u.inputBytes.length+8)) := by
  have size : (header u).length=35 := by simp only [header,List.length_append,List.length_cons,List.length_nil,List.length_map,accepted.1]
  let mid := record u.1.block.rows (suffix u)
  have strip := Header.time (header u) size mid
  have read := record_suffix u.1.block.rows (suffix u)
  have both := thenRun_time (Header.program 35) postRows _ mid (suffix u) _ _ strip read
  rw [input]
  obtain ⟨r⟩ := both
  refine ⟨{r with steps_le_m:=r.steps_le_m.trans ?_}⟩
  simp only [List.length_append]
  omega

end ProtogaLattice.Exec.IVC.LaneCost.UpdateCount
