import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CoinBytes
import ProtogaLattice.Implementation.Machines.Bytecode.BitByteCall
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheRead

/-! # Preparing the raw-oracle cache from the auxiliary fair-bit tape -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCoinLoader

open Turing Protocols.IVC BytePipeline ByteSubroutine
open BlockMap (Runs runs_join runs_step)
open IdealDR011 AdaptiveFoldGame ModuleSISCoins
open KeyOracleRawMachine (serialize)
open KeyOracleCacheLookup (rawWidth)

private abbrev Reg := TransferState Unit
private abbrev Op := Code Bool Bool Reg
private def jump (b : Bool) : Op := .load (fun _ => .inr none) (.goto fun _ => b)
private def stop : Op := .load (fun _ => .inr none) .halt

def program : Program Bool Bool Reg where
  io := false
  main := false
  init := .inr none
  code
    | false => .peek false (fun _ b => .inr b) (.branch BlockMap.present
        (.push true (fun _ => 1) (move false true 672 (jump false)))
        (.push false (fun _ => 0) (jump true)))
    | true => .peek true (fun _ b => .inr b) (.branch BlockMap.present
        (move true false 673 (jump true)) (.push false (fun _ => 0) stop))

private def mem (xs rev : List UInt8) (k : Bool) := if k then rev else xs
private abbrev cfg (l : Bool) (xs rev : List UInt8) : program.tm.Cfg := ⟨some l,.inr none,mem xs rev⟩

private theorem put (xs rev bytes : List UInt8) (b : Bool) :
    Function.update (mem xs rev) b bytes = if b then mem xs bytes else mem bytes rev := by
  funext k; cases b <;> cases k <;> rfl

private def row (r : Stream) := 1 :: serialize r

private theorem collect (rs : List Stream) (saved : List UInt8) :
    Runs program.tm (cfg false (rs.flatMap serialize) saved)
      (cfg true [0] ((rs.flatMap row).reverse ++ saved)) (rs.length+1) := by
  induction rs generalizing saved with
  | nil =>
    apply runs_step
    apply congrArg some
    change TM2.stepAux (jump true) (.inr none) (Function.update (mem [] saved) false [0]) = _
    rw [put]; rfl
  | cons r rs ih =>
    let raw := serialize r
    let tail := rs.flatMap serialize
    have present : (raw++tail).head?.isSome = true := by
      have width := rawWidth r; change raw.length = 672 at width
      cases h : raw <;> simp_all
    have step : program.tm.step (cfg false (raw++tail) saved) =
        some (cfg false tail ((row r).reverse++saved)) := by
      apply congrArg some
      change TM2.stepAux (program.code false) _ _ = _
      simp only [program,TM2.stepAux,mem,BlockMap.present,Sum.elim_inr,Bool.false_eq_true,ite_false,ite_true,present,Bool.cond_true,put]
      have h := move_bytes false true (by decide) raw tail (mem (raw++tail) (1::saved)) rfl
        (.inr (raw++tail).head?) (jump false) (fun _ _ _ => rfl)
      have width : raw.length = 672 := rawWidth r
      rw [width] at h
      simp only [put,Bool.false_eq_true,ite_false,ite_true] at h
      refine h.trans ?_
      simp [jump,TM2.stepAux,cfg,mem,row,raw]
      rfl
    simpa only [List.flatMap_cons,List.reverse_append,List.append_assoc,List.length_cons,Nat.one_add,raw,tail] using
      runs_join (runs_step step) (ih ((row r).reverse++saved))

private theorem restore (rs : List Stream) (tail : List UInt8) :
    Runs program.tm (cfg true tail (rs.flatMap fun r => (row r).reverse))
      (haltList program.tm ((0 : UInt8) :: (rs.reverse.flatMap row ++ tail))) (rs.length+1) := by
  induction rs generalizing tail with
  | nil =>
    apply runs_step; apply congrArg some
    change TM2.stepAux stop (.inr none) (Function.update (mem tail []) false (0::tail)) = _
    rw [put]; apply congrArg (TM2.Cfg.mk _ _); funext k; cases k <;> rfl
  | cons r rs ih =>
    let bytes := (row r).reverse
    let more := rs.flatMap fun t => (row t).reverse
    have len : bytes.length = 673 := by simp [bytes,row,rawWidth]
    have present : (bytes++more).head?.isSome = true := by cases h : bytes <;> simp_all
    have step : program.tm.step (cfg true tail (bytes++more)) = some (cfg true (row r ++ tail) more) := by
      apply congrArg some
      change TM2.stepAux (program.code true) _ _ = _
      simp only [program,TM2.stepAux,mem,BlockMap.present,Sum.elim_inr,ite_true,present,Bool.cond_true]
      have h := move_bytes true false (by decide) bytes more (mem tail (bytes++more)) rfl
        (.inr (bytes++more).head?) (jump true) (fun _ _ _ => rfl)
      rw [len] at h
      simp only [put,Bool.false_eq_true,ite_false,ite_true] at h
      refine h.trans ?_
      simp [jump,TM2.stepAux,cfg,mem,bytes]
      rfl
    simpa only [List.flatMap_cons,List.reverse_cons,List.flatMap_append,List.flatMap_nil,List.nil_append,
      List.append_assoc,List.length_cons,Nat.one_add,bytes,more] using
      runs_join (runs_step step) (ih (row r ++ tail))

theorem framed (rs : List Stream) :
    Runs program.tm (initList program.tm (rs.flatMap serialize))
      (haltList program.tm (KeyOracleCacheRead.state [] rs)) (2*rs.length+2) := by
  have init (xs) : initList program.tm xs = cfg false xs [] := by
    apply congrArg (TM2.Cfg.mk _ _); funext k; cases k <;> rfl
  have f := collect rs []
  have back := restore rs.reverse [0]
  rw [List.reverse_reverse,List.length_reverse] at back
  have reverse : (rs.flatMap row).reverse = rs.reverse.flatMap (fun r => (row r).reverse) := by
    simp [List.flatMap_def,List.reverse_flatten,List.map_reverse,List.map_map,Function.comp_def]
  rw [List.append_nil,reverse] at f
  rw [init,show 2*rs.length+2 = (rs.length+1)+(rs.length+1) by omega]
  unfold row at back
  unfold row at f
  have state : KeyOracleCacheRead.state [] rs =
      (0 : UInt8) :: (rs.flatMap (fun r => (1 : UInt8) :: serialize r) ++ [0]) := by
    simp [KeyOracleCacheRead.state,KeyOracleCacheLookup.stored,KeyOracleCacheFresh.freshBytes,
      RetainByteRecords.frame,List.flatMap_map]
  rw [state]
  exact runs_join f back

abbrev machine := BitByteCall.machine program

def ready (rs : List Stream) := BitByteCall.cfg program .collect (.inl program.init)
  (KeyOracleCacheRead.state [] rs) [] [] []

theorem load {q : ℕ} (bits : Bits (q*5376)) :
    Runs machine.tm (initList machine.tm (machineInput (List.ofFn bits) []))
      (ready (List.ofFn (streams q bits))) (6050*q+4) := by
  let xs := KeyOracleCoinBytes.bytes bits
  let rs := List.ofFn (streams q bits)
  have wire : seedBits xs = List.ofFn bits := KeyOracleCoinBytes.tape_bits bits
  have count := congrArg List.length wire
  simp only [seedBits_length,List.length_ofFn] at count
  have input := BitByteCall.load_input program xs []
  have sim := (BitByteCall.localCall program).run (BitByteCall.memory program) program.code
    (BitByteCall.code program) (fun _ => rfl) _ (framed rs)
  change Runs machine.tm ((BitByteCall.localCall program).config (BitByteCall.memory program)
    (initList program.tm xs)) ((BitByteCall.localCall program).config (BitByteCall.memory program)
    (haltList program.tm (KeyOracleCacheRead.state [] rs))) _ at sim
  erw [BitByteCall.local_input,BitByteCall.local_output] at sim
  have ran := runs_join input sim
  rw [wire] at ran
  simp only [List.length_ofFn,rs] at ran
  rw [show 6050*q+4 = 9*xs.length+2+(2*q+2) by omega]
  exact ran

theorem control : controlSize machine.tm = 3780 := by
  rw [BitByteCall.control,program_control]
  simp only [Reg,TransferState,Fintype.card_sum,Fintype.card_option,Fintype.card_unit,
    Fintype.card_bool,Fintype.sum_bool]
  have bytes : Fintype.card UInt8 = 256 := by
    simpa using Fintype.card_congr (Equiv.ofBijective UInt8.toFin
      ⟨fun _ _ => UInt8.toFin_inj.mp, fun v => ⟨UInt8.ofFin v,rfl⟩⟩)
  rw [bytes]
  decide +kernel

theorem timed {q : ℕ} (bits : Bits (q*5376)) :
    controlSize machine.tm = 3780 ∧
    Runs machine.tm (initList machine.tm (machineInput (List.ofFn bits) []))
      (ready (List.ofFn (streams q bits))) (6050*q+4) :=
  ⟨control,load bits⟩

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCoinLoader
