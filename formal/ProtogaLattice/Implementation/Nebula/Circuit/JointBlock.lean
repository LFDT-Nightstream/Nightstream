import ProtogaLattice.Implementation.Nebula.Circuit.JointEncoding
import ProtogaLattice.Implementation.Nebula.Circuit.JointBundle

/-!
# Compiled joint memory block

DR-038. The routing and application equations share their assignment with the ROM
and boundary hash circuits. The four public coordinates at each end are the joint digest.
-/

namespace ProtogaLattice.Exec.Memory.Joint

open ProtogaLattice.Protocols.Memory Unified
open Fin.CommRing

local notation "K" => ZMod fieldModulus

variable {p : Geometry} {a : AppShape} {prog : Program}

theorem Inputs.same_rom (x : Inputs p a) : romDigest p x.after = romDigest p x.before := by
  have same : (List.ofFn (image p x.after)).take p.romSize =
      (List.ofFn (image p x.before)).take p.romSize := by
    rw [x.image_before,x.image_after]
    apply List.ext_getElem (by simp)
    intro i hi _
    have h : i < p.romSize := by simp at hi; omega
    simp only [List.getElem_take,List.getElem_ofFn,finalValue,dite_eq_left h]
  rw [romDigest,romDigest,same]

theorem Inputs.Opens.eq {x : Inputs p a} (h : x.Opens) :
    List.ofFn x.programRoot = romDigest p x.before := by
  have length : (romDigest p x.before).length = 4 := digest_length _ _
  exact (congrArg List.ofFn (funext h)).symm.trans (WholeRun.RunHonest.ofFn_getD _ 0 length)

def Inputs.machine (x : Inputs p a) (last : Bool) := if last then x.after else x.before

def Inputs.state (x : Inputs p a) (last : Bool) := if last then x.app.appOut else x.app.appIn

def Inputs.point (x : Inputs p a) (last : Bool) := (x.state last,image p (x.machine last))

namespace Layout

variable (p prog)

def imageWords (a : AppShape) (last : Bool) : List Expr :=
  List.ofFn fun i => Expr.bits (if last then finalValue p a i else initial p a i)

def stateWords (last : Bool) : List Expr :=
  let a := prog.toAppShape
  [p.romSize,p.ramSize,p.bOps,prog.width,prog.inputWidth].map (Expr.const ∘ natWord) ++
  (List.ofFn fun i : Fin 4 => Expr.var (rootBase p a + i.val)) ++
  (imageWords p a last).drop p.romSize ++
  (List.ofFn fun i : Fin a.width => Expr.var (if last then a.width + i.val else i.val))

def romCheck : HashCheck :=
  ⟨0x50474c52414d02, (imageWords p prog.toAppShape false).take p.romSize,
    fun k => 9 + (rootBase p prog.toAppShape + k.val)⟩

def stateCheck (last : Bool) : HashCheck :=
  ⟨0x50474c52414d03, stateWords p prog last, fun k => (if last then 5 else 1) + k.val⟩

def bundle : Bundle :=
  ⟨columnCount p prog.toAppShape, equations p prog,
    [romCheck p prog, stateCheck p prog false, stateCheck p prog true]⟩

theorem root_column (k : Fin 4) :
    rootBase p prog.toAppShape + k.val < (bundle p prog).count := by
  have lt : rootBase p prog.toAppShape + k.val < switchBase p prog.toAppShape :=
    Nat.add_lt_add_left k.isLt _
  exact lt.trans_le (Nat.le_add_right _ _)

theorem targets_below : ∀ h ∈ (bundle p prog).hashes, ∀ k, h.target k < 9 + (bundle p prog).count := by
  intro h hh k
  simp only [bundle,List.mem_cons,List.not_mem_nil,or_false] at hh
  rcases hh with rfl|rfl|rfl
  · exact Nat.add_lt_add_left (root_column p prog k) _
  · change 1 + k.val < 9 + _; omega
  · change 5 + k.val < 9 + _; omega

variable {p prog}

theorem imageWords_eval (last : Bool) {v : Env} (bits : (values p a v).Bits) :
    (imageWords p a last).map (Expr.eval v) =
      (List.ofFn (image p ((values p a v).machine last))).map natWord := by
  rw [imageWords,List.map_ofFn,List.map_ofFn]
  apply congrArg List.ofFn
  funext i
  cases last
  · simp only [Function.comp_apply,Bool.false_eq_true,ite_false,Inputs.machine,
      Inputs.image_before,Expr.eval_bits]
    exact bitsWord_eq (bits.initial i)
  · simp only [Function.comp_apply,ite_true,Inputs.machine,Inputs.image_after,Expr.eval_bits,
      finalValue_values]
    exact bitsWord_eq (bits.finalValue i)

theorem romCheck_eval (prog : Program) {v : Env} (bits : (values p prog.toAppShape v).Bits) :
    digest (romCheck p prog).domain ((romCheck p prog).words.map (Expr.eval v)) =
      romDigest p (values p prog.toAppShape v).before := by
  simp only [romCheck,List.map_take,imageWords_eval false bits]
  rw [← List.map_take]
  rfl

theorem stateCheck_eval (prog : Program) {v : Env} (last : Bool)
    (bits : (values p prog.toAppShape v).Bits) (opens : (values p prog.toAppShape v).Opens) (k : Fin 4) :
    (digest (stateCheck p prog last).domain ((stateCheck p prog last).words.map (Expr.eval v))).getD
      k.val 0 = boundary p prog.inputWidth ((values p prog.toAppShape v).point last) k := by
  set x := values p prog.toAppShape v
  let ws := List.ofFn (image p (x.machine last))
  have size : ws.length = p.romSize + p.ramSize := List.length_ofFn
  have rlen : (ws.take p.romSize).length = p.romSize := by simp [size]
  have mlen : (ws.drop p.romSize).length = p.ramSize := by simp [size]
  have rom : List.ofFn x.programRoot = digest 0x50474c52414d02 ((ws.take p.romSize).map natWord) := by
    change _ = romDigest p (x.machine last)
    cases last
    · exact opens.eq
    · exact opens.eq.trans x.same_rom.symm
  have app : (List.ofFn fun i : Fin prog.width =>
      Expr.var (if last then prog.width + i.val else i.val)).map (Expr.eval v) =
        List.ofFn (x.state last) := by cases last <;> rw [List.map_ofFn] <;> rfl
  simp only [stateCheck,stateWords,List.map_append,List.map_drop,imageWords_eval last bits,app]
  rw [← List.map_drop]
  change (digest _ (_ ++ (List.ofFn fun i : Fin 4 => Expr.var _).map (Expr.eval v) ++
    (ws.drop p.romSize).map natWord ++ List.ofFn (x.state last))).getD k.val 0 =
    (root p.bOps prog.inputWidth (ws.take p.romSize) (ws.drop p.romSize)
      (List.ofFn (x.state last))).getD k.val 0
  rw [List.map_ofFn,root,rlen,mlen,List.length_ofFn,← rom]
  rfl

theorem holds_iff {v : Env} {z z' : Fin 4 → F} {prog : Program} (bounds : GeometryBounds p) :
    (bundle p prog).Holds z z' v ↔
      let x := values p prog.toAppShape v
      ConstraintsHold v (equations p prog) ∧ x.Opens ∧
        z = boundary p prog.inputWidth (x.point false) ∧
        z' = boundary p prog.inputWidth (x.point true) := by
  let x := values p prog.toAppShape v
  let b := bundle p prog
  let columns := List.ofFn fun i : Fin b.count => v i.val
  let hash := fun h : HashCheck => ∀ k : Fin 4,
    (digest h.domain (h.words.map (Expr.eval v))).getD k.val 0 =
      MemoryApp.startEnv z z' columns (h.target k)
  have rom (bits : x.Bits) : hash (romCheck p prog) ↔ x.Opens := by
    refine forall_congr' fun k => ?_
    rw [romCheck_eval prog bits]
    have lt : rootBase p prog.toAppShape + k.val < columns.length := by
      rw [List.length_ofFn]; exact root_column _ _ _
    change _ = MemoryApp.startEnv z z' columns (9 + (rootBase p prog.toAppShape + k.val)) ↔ _
    rw [MemoryApp.startEnv_word, List.getD_eq_getElem columns 0 lt, List.getElem_ofFn]
    rfl
  have state (bits : x.Bits) (opens : x.Opens) (last : Bool) :
      hash (stateCheck p prog last) ↔
        (if last then z' else z) = boundary p prog.inputWidth (x.point last) := by
    rw [funext_iff]
    refine forall_congr' fun k => ?_
    rw [stateCheck_eval prog last bits opens]
    cases last
    · change _ = MemoryApp.startEnv z z' columns (1+k.val) ↔ _
      rw [MemoryApp.startEnv_state]; exact eq_comm
    · change _ = MemoryApp.startEnv z z' columns (5+k.val) ↔ _
      rw [MemoryApp.startEnv_next]; exact eq_comm
  change ConstraintsHold v (equations p prog) ∧ (∀ h ∈ b.hashes, hash h) ↔ _
  simp only [b,bundle,List.forall_mem_cons,List.not_mem_nil,false_implies,implies_true,and_true]
  refine and_congr_right fun eq => ?_
  have valid := (equations_sound p prog v bounds eq).1
  constructor
  · rintro ⟨h,i,o⟩
    have r := (rom valid.bits).mp h
    exact ⟨r,(state valid.bits r false).mp i,(state valid.bits r true).mp o⟩
  · rintro ⟨r,i,o⟩
    exact ⟨(rom valid.bits).mpr r,(state valid.bits r false).mpr i,(state valid.bits r true).mpr o⟩

end Layout
open Layout

def block (p : Geometry) (prog : Program) : Circuit.Block fieldModulus 4 :=
  (bundle p prog).block

def read (p : Geometry) (prog : Program) (ω : Fin (4 + (block p prog).k) → F) :
    Step (Fin prog.width → F) :=
  (values p prog.toAppShape ((bundle p prog).values ω)).decode

theorem block_sound {z : Fin 4 → F} {ω : Fin (4 + (block p prog).k) → F}
    (bounds : GeometryBounds p) (valid : (block p prog).valid z ω) :
    Holds K p (prog.step p) (read p prog ω) ∧
      z = boundary p prog.inputWidth ((read p prog ω).input,image p (read p prog ω).before) ∧
      (block p prog).step z ω = boundary p prog.inputWidth
        ((read p prog ω).output,image p (read p prog ω).after) := by
  obtain ⟨eq,_,start,last⟩ := (holds_iff bounds).mp
    ((bundle p prog).sound (targets_below _ _) valid)
  obtain ⟨h,route⟩ := equations_sound p prog _ bounds eq
  exact ⟨h.holds bounds route,start,last⟩

theorem block_complete {w : Step (Fin prog.width → F)} (bounds : GeometryBounds p)
    (fits : p.FitsWord fieldModulus) (h : Holds K p (prog.step p) w) :
    let z := boundary p prog.inputWidth (w.input,image p w.before)
    ∃ ω, (block p prog).valid z ω ∧
      (block p prog).step z ω = boundary p prog.inputWidth (w.output,image p w.after) ∧
      (read p prog ω).ports = w.ports := by
  obtain ⟨x,e,valid,route,opens⟩ := encode_step bounds fits h
  obtain ⟨v,zero,values_eq,eq⟩ := equations_complete p bounds valid route
  have checks : (bundle p prog).Holds
      (boundary p prog.inputWidth (w.input,image p w.before))
      (boundary p prog.inputWidth (w.output,image p w.after)) v := by
    rw [holds_iff bounds]
    simp only [values_eq]
    refine ⟨eq,opens,?_,?_⟩
    · rw [← e.input, ← e.initial]
      rfl
    · rw [← e.output, ← e.last]
      rfl
  obtain ⟨ω,sat,last,words⟩ := (bundle p prog).complete (targets_below _ _) zero checks
  refine ⟨ω,sat,last,?_⟩
  change (values p prog.toAppShape ((bundle p prog).values ω)).decode.ports = _
  rw [words,values_eq]
  exact e.ports

end ProtogaLattice.Exec.Memory.Joint
