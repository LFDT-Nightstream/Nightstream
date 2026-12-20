import ProtogaLattice.Implementation.Nebula.Circuit.JointRom
import ProtogaLattice.Implementation.Nebula.Circuit.JointBundle

/-!
# Compiled joint memory block

DR-038. The routing equations and both boundary hashes use the same fixed ROM.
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

def stateCheck (last : Bool) : HashCheck :=
  ⟨0x50474c52414d03, stateWords p prog last, fun k => (if last then 5 else 1) + k.val⟩

def boundaryCheck (rom : Rom p) (last : Bool) : HashCheck :=
  let h := stateCheck p prog last
  { h with words := h.words.map (Expr.subst (compactWire prog.toAppShape rom)) }

def bundle (rom : Rom p) : Bundle :=
  ⟨compactCount p prog.toAppShape, compactRows p prog rom,
    [boundaryCheck p prog rom false, boundaryCheck p prog rom true]⟩

theorem targets_below (rom : Rom p) :
    ∀ h ∈ (bundle p prog rom).hashes, ∀ k, h.target k < 9 + (bundle p prog rom).count := by
  intro h hh k
  simp only [bundle,List.mem_cons,List.not_mem_nil,or_false] at hh
  rcases hh with rfl|rfl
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

variable {rom : Rom p}

theorem holds_iff {v : Env} {z z' : Fin 4 → F} (bounds : GeometryBounds p) :
    (bundle p prog rom).Holds z z' v ↔
      let u := expand prog.toAppShape rom v
      let x := values p prog.toAppShape u
      ConstraintsHold u (equations p prog) ∧
        z = boundary p prog.inputWidth (x.point false) ∧
        z' = boundary p prog.inputWidth (x.point true) := by
  let u := expand prog.toAppShape rom v
  let x := values p prog.toAppShape u
  let b := bundle p prog rom
  let columns := List.ofFn fun i : Fin b.count => v i.val
  let hash := fun h : HashCheck => ∀ k : Fin 4,
    (digest h.domain (h.words.map (Expr.eval v))).getD k.val 0 =
      MemoryApp.startEnv z z' columns (h.target k)
  have state (bits : x.Bits) (last : Bool) :
      hash (boundaryCheck p prog rom last) ↔
        (if last then z' else z) = boundary p prog.inputWidth (x.point last) := by
    rw [funext_iff]
    refine forall_congr' fun k => ?_
    have words : (boundaryCheck p prog rom last).words.map (Expr.eval v) =
        (stateCheck p prog last).words.map (Expr.eval u) := by
      simp only [boundaryCheck,List.map_map,Function.comp_def,Expr.eval_subst]
      rfl
    rw [words]
    have eq := stateCheck_eval prog last bits (expand_opens _ rom v) k
    change (digest (stateCheck p prog last).domain _).getD k.val 0 = _ ↔ _
    rw [eq]
    cases last
    · change _ = MemoryApp.startEnv z z' columns (1+k.val) ↔ _
      rw [MemoryApp.startEnv_state]; exact eq_comm
    · change _ = MemoryApp.startEnv z z' columns (5+k.val) ↔ _
      rw [MemoryApp.startEnv_next]; exact eq_comm
  change ConstraintsHold v (compactRows p prog rom) ∧ (∀ h ∈ b.hashes, hash h) ↔ _
  rw [compactRows_iff]
  refine and_congr_right fun eq => ?_
  have valid := (equations_sound p prog u bounds eq).1
  simp only [b,bundle,List.forall_mem_cons,List.not_mem_nil,false_implies,implies_true,and_true,
    state valid.bits,Bool.false_eq_true,ite_false,ite_true]
  rfl

end Layout
open Layout

structure Presentation (p : Geometry) (prog : Program) (rom : Rom p) where
  block : Circuit.Block fieldModulus 4
  decode : (Fin (4 + block.k) → F) → Memory.Env
  sound : ∀ {z ω}, block.valid z ω → (bundle p prog rom).Holds z (block.step z ω) (decode ω)

namespace Presentation

variable {rom : Rom p} (P : Presentation p prog rom)

def Complete : Prop :=
  ∀ {z z' : Fin 4 → F} {v : Memory.Env}, (∀ i, (bundle p prog rom).count ≤ i → v i = 0) →
    (bundle p prog rom).Holds z z' v →
    ∃ ω, P.block.valid z ω ∧ P.block.step z ω = z' ∧ P.decode ω = v

def reference (p : Geometry) (prog : Program) (rom : Rom p) : Presentation p prog rom where
  block := (bundle p prog rom).block
  decode := (bundle p prog rom).values
  sound := (bundle p prog rom).sound (targets_below _ _ _)

theorem reference_complete (p : Geometry) (prog : Program) (rom : Rom p) :
    (reference p prog rom).Complete :=
  fun zero holds => (bundle p prog rom).complete (targets_below _ _ _) zero holds

def read (ω : Fin (4 + P.block.k) → F) :
    Step (Fin prog.width → F) :=
  (values p prog.toAppShape (expand prog.toAppShape rom (P.decode ω))).decode

theorem block_matches
    (ω : Fin (4 + P.block.k) → F) :
    Matches rom (P.read ω).before :=
  expand_matches prog.toAppShape rom (P.decode ω)

theorem block_sound {z : Fin 4 → F} {ω : Fin (4 + P.block.k) → F}
    (bounds : GeometryBounds p) (valid : P.block.valid z ω) :
    Covered K p (prog.step p) (P.read ω) ∧
      z = boundary p prog.inputWidth ((P.read ω).input,image p (P.read ω).before) ∧
      P.block.step z ω = boundary p prog.inputWidth
        ((P.read ω).output,image p (P.read ω).after) := by
  obtain ⟨eq,start,last⟩ := (holds_iff bounds).mp (P.sound valid)
  obtain ⟨h,route⟩ := equations_sound p prog _ bounds eq
  exact ⟨h.covered bounds route,start,last⟩

theorem block_complete (complete : P.Complete) {w : Step (Fin prog.width → F)} (bounds : GeometryBounds p)
    (fits : p.FitsWord fieldModulus) (h : Holds K p (prog.step p) w) (same : Matches rom w.before) :
    let z := boundary p prog.inputWidth (w.input,image p w.before)
    ∃ ω, P.block.valid z ω ∧
      P.block.step z ω = boundary p prog.inputWidth (w.output,image p w.after) ∧
      (P.read ω).ports = w.ports := by
  obtain ⟨x,e,valid,route,opens⟩ := encode_step bounds fits h
  obtain ⟨v,zero,cleared,values_eq,eq⟩ := equations_complete p bounds valid route
  have fixed : Matches rom x.before := by
    intro i
    have lt : i.val < p.cells := i.isLt.trans_le (Nat.le_add_right _ _)
    exact (congrFun e.initial ⟨i,lt⟩).trans (same i)
  have recover : expand prog.toAppShape rom (project p prog.toAppShape v) = v := by
    apply expand_project _ _ _ cleared <;> rw [values_eq]
    · exact valid.clearRomStamps.bits
    · exact opens
    · exact fixed
  have checks : (bundle p prog rom).Holds
      (boundary p prog.inputWidth (w.input,image p w.before))
      (boundary p prog.inputWidth (w.output,image p w.after)) (project p prog.toAppShape v) := by
    rw [holds_iff bounds]
    simp only [recover,values_eq]
    refine ⟨eq,?_,?_⟩
    · rw [← e.input, ← e.initial]
      rfl
    · rw [← e.output, ← e.last, ← x.clear_image]
      rfl
  obtain ⟨ω,sat,last,words⟩ := complete (project_zero zero) checks
  refine ⟨ω,sat,last,?_⟩
  unfold read
  rw [words,recover,values_eq]
  exact e.ports

end Presentation

def block (p : Geometry) (prog : Program) (rom : Rom p) : Circuit.Block fieldModulus 4 :=
  (Presentation.reference p prog rom).block

def read (p : Geometry) (prog : Program) (rom : Rom p) (ω : Fin (4 + (block p prog rom).k) → F) :
    Step (Fin prog.width → F) :=
  (Presentation.reference p prog rom).read ω

theorem block_matches (p : Geometry) (prog : Program) (rom : Rom p)
    (ω : Fin (4 + (block p prog rom).k) → F) :
    Matches rom (read p prog rom ω).before :=
  (Presentation.reference p prog rom).block_matches ω

variable {rom : Rom p}

theorem block_sound {z : Fin 4 → F} {ω : Fin (4 + (block p prog rom).k) → F}
    (bounds : GeometryBounds p) (valid : (block p prog rom).valid z ω) :
    Covered K p (prog.step p) (read p prog rom ω) ∧
      z = boundary p prog.inputWidth ((read p prog rom ω).input,image p (read p prog rom ω).before) ∧
      (block p prog rom).step z ω = boundary p prog.inputWidth
        ((read p prog rom ω).output,image p (read p prog rom ω).after) :=
  (Presentation.reference p prog rom).block_sound bounds valid

theorem block_complete {w : Step (Fin prog.width → F)} (bounds : GeometryBounds p)
    (fits : p.FitsWord fieldModulus) (h : Holds K p (prog.step p) w) (same : Matches rom w.before) :
    let z := boundary p prog.inputWidth (w.input,image p w.before)
    ∃ ω, (block p prog rom).valid z ω ∧
      (block p prog rom).step z ω = boundary p prog.inputWidth (w.output,image p w.after) ∧
      (read p prog rom ω).ports = w.ports :=
  (Presentation.reference p prog rom).block_complete (Presentation.reference_complete p prog rom)
    bounds fits h same

end ProtogaLattice.Exec.Memory.Joint
