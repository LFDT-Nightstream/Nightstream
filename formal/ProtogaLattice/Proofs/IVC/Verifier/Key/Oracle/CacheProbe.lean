import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Address
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ByteCache
import ProtogaLattice.Implementation.Machines.Bytecode.AfterBytePrefix

/-! # Comparing a query address with a serialized raw-cache record on a byte machine -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheProbe

open IdealDR011 Protocols.IVC BytePipeline ByteProgram
open KeyOracleAddress (equalBytes equalBytes_eval flag)

private def addresses (p : OracleInput × OracleInput) := List.ofFn p.1 ++ List.ofFn p.2

private theorem width (x : OracleInput) : (List.ofFn x).length = 85 := (KeyOracleAddress.sizes (default,x)).1

private theorem size (p : OracleInput × OracleInput) : (addresses p).length = 170 := by
  simp only [addresses,List.length_append,width]

private def probe := equalBytes (window 170 0 85 (by decide)) (window 170 85 85 (by decide)) ::
  window 170 0 170 (by decide)

def decision (p : OracleInput × OracleInput) := flag (decide (p.1=p.2))

private theorem correct (p : OracleInput × OracleInput) :
    probe.map (eval (registers (addresses p) (size p))) = decision p :: addresses p := by
  simp only [probe,List.map_cons,equalBytes_eval,window_bytes,registers_bytes,List.drop_zero,
    List.take_of_length_le (size p).le]
  congr 1
  rw [addresses,List.take_left' (width p.1),List.drop_left' (width p.1),List.take_of_length_le (width p.2).le]
  exact congrArg flag (decide_eq_decide.mpr List.ofFn_injective.eq_iff)

set_option maxRecDepth 2048 in
private theorem budget : controlSize (machine probe) ≤ 47000 := by
  rw [control_size]
  simp only [probe,List.map_cons,List.sum_cons,window_nodes]
  decide

theorem inspect {α : Type} (asked stored : α → OracleInput) (tail : α → List UInt8) :
    Feasible 47000 1 (fun x => (List.ofFn (asked x) ++ List.ofFn (stored x)) ++ tail x)
      (fun x => decision (asked x,stored x) :: ((List.ofFn (asked x) ++ List.ofFn (stored x)) ++ tail x)) :=
  feasible probe budget (fun x => addresses (asked x,stored x)) tail
    (fun x => decision (asked x,stored x) :: addresses (asked x,stored x))
    (fun x => size (asked x,stored x)) (fun x => correct (asked x,stored x))

open AdaptiveFoldGame.KeyOracleByteCache
open IdealDR011.KeyOracleGame

private def nextRecord := window 842 85 757 (by decide) ++ window 842 0 85 (by decide)

private theorem recordWidth (y : OracleInput) (r : Stream) : (record y r).length = 757 := by
  rw [record,List.length_append,width,KeyOracleRawMachine.serialize,
    SeededKeyMatrix.uniform_length _ _ 8 (length_wordBytes 8),words,List.length_ofFn]

private theorem advance {α : Type} (x y : α → OracleInput) (r : α → Stream) (tail : α → List UInt8) :
    Feasible 225000 1 (fun i => (List.ofFn (x i) ++ record (y i) (r i)) ++ tail i)
      (fun i => (record (y i) (r i) ++ List.ofFn (x i)) ++ tail i) := by
  let src := fun i => List.ofFn (x i) ++ record (y i) (r i)
  have size (i) : (src i).length = 842 := by simp only [src,List.length_append,width,recordWidth]
  have budget : controlSize (machine nextRecord) ≤ 225000 := by
    rw [control_size]
    simp only [nextRecord,List.map_append,List.sum_append,window_nodes]
    decide
  apply feasible nextRecord budget src tail _ size
  intro i
  simp only [nextRecord,List.map_append,window_bytes,registers_bytes,src,List.drop_zero,
      List.drop_left' (width _),List.take_of_length_le (recordWidth _ _).le,List.take_left' (width _)]

def marked (x : OracleInput) (p : OracleInput × Stream) :=
  decision (x,p.1) :: record p.1 p.2

def firstMarked : List UInt8 → Option (List UInt8)
  | [] => none
  | tag :: bs => if tag = 1 then some ((bs.drop 85).take 672) else firstMarked (bs.drop 757)
termination_by bs => bs.length
decreasing_by simp

theorem firstMarked_cache (x : OracleInput) (rs : Records) :
    firstMarked (rs.flatMap (marked x)) = ((cache rs) x).map KeyOracleRawMachine.serialize := by
  induction rs with
  | nil => exact firstMarked.eq_1
  | cons p rs ih =>
    rcases p with ⟨y,r⟩
    simp only [List.flatMap_cons,marked,List.cons_append,firstMarked.eq_2]
    by_cases h : x = y
    · subst y
      have rawWidth : (KeyOracleRawMachine.serialize r).length = 672 := by
        have n := recordWidth x r
        rw [record,List.length_append,width] at n
        omega
      simp only [decision,decide_true,flag,ite_true,record,List.append_assoc,List.drop_left' (width x),
        List.take_left' rawWidth,cache]
      simp
    · simp only [decision,h,decide_false,flag,Bool.false_eq_true,ite_false,
        List.drop_left' (recordWidth y r),ih,cache,OracleSpec.QueryCache.cacheQuery_of_ne _ _ h]
      rfl

theorem markAll {α : Type} (n : ℕ) (x : α → OracleInput) (rs : α → Records)
    (count : ∀ i, (rs i).length = n) (tail : α → List UInt8) :
    Feasible (24000 + n*276088) (1+n*10)
      (fun i => List.ofFn (x i) ++ (encode (rs i) []).1 ++ tail i)
      (fun i => (rs i).flatMap (marked (x i)) ++ List.ofFn (x i) ++ tail i) := by
  induction n generalizing rs with
  | zero =>
    have empty (i) := List.length_eq_zero_iff.mp (count i)
    have id := feasible (window 85 0 85 (by decide))
      (show controlSize (machine (window 85 0 85 (by decide))) ≤ 24000 by
        rw [control_size,window_nodes]; decide)
      (fun i => List.ofFn (x i)) tail (fun i => List.ofFn (x i)) (fun i => width (x i))
      (fun i => by simp only [window_bytes,registers_bytes,List.drop_zero,List.take_of_length_le (width _).le])
    simpa [empty,encode] using id
  | succ n ih =>
    let p := fun i => (rs i).head (by intro h; have eqn := count i; simp [h] at eqn)
    let rest := fun i => (rs i).tail
    have split (i) : rs i = p i :: rest i := (List.cons_head_tail _).symm
    have len (i) : (rest i).length = n := by have h := count i; rw [split,List.length_cons] at h; omega
    let suffix := fun i => (encode (rest i) []).1 ++ tail i
    have probeRun := inspect x (fun i => (p i).1) (fun i => KeyOracleRawMachine.serialize (p i).2 ++ suffix i)
    have advanceRun := AfterBytePrefix.feasible (advance x (fun i => (p i).1) (fun i => (p i).2) suffix)
      (fun i => [decision (x i,(p i).1)]) (fun _ => rfl)
    simp only [List.singleton_append,record,List.append_assoc] at probeRun advanceRun
    have one := probeRun.thenRun advanceRun
    have more := AfterBytePrefix.feasible (ih rest len) (fun i => marked (x i) (p i))
      (fun i => show (marked (x i) (p i)).length = 758 by simp [marked,recordWidth])
    simp only [marked,List.cons_append,List.append_assoc,record,suffix] at one more
    have all := one.thenRun more
    have cost : 47000+(225000+4*1+520)+6+(24000+n*276088+4*758+520)+6 = 24000+(n+1)*276088 := by omega
    have time : 1+(1+2)+2+(1+n*10+2)+2 = 1+(n+1)*10 := by omega
    rw [cost,time] at all
    simpa only [split,encode,List.flatMap_cons,marked,record,List.cons_append,List.append_assoc] using all

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheProbe
