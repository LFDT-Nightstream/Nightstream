import ProtogaLattice.Implementation.Nebula.Circuit.JointEndpoints

/-! # DR-040. Joint memory with committed RAM at both boundaries -/

namespace ProtogaLattice.Exec.Memory.Joint.Committed

open ProtogaLattice.Protocols.Memory Unified Layout Endpoints

variable {p : Geometry} (prog : Program) (rom : Rom p)

def ramWords (p : Geometry) (im : Image p) : List F :=
  ((List.ofFn im).drop p.romSize).map natWord

theorem ramWords_length (im : Image p) : (ramWords p im).length = p.ramSize := by
  rw [ramWords,List.length_map,List.length_drop,List.length_ofFn,Geometry.cells,Nat.add_sub_cancel_left]

def commitment (p : Geometry) (im : Image p) : Root :=
  Endpoints.hash 0x50474c52414d05 (ramWords p im)

def header : List F :=
  [p.romSize,p.ramSize,p.bOps,prog.width,prog.inputWidth].map natWord ++ programDigest rom

def opening (ram : Root) (app : Fin prog.width → F) : Root :=
  Endpoints.hash 0x50474c52414d06 (header prog rom ++ List.ofFn ram ++ List.ofFn app)

def commit (x : (Fin prog.width → F) × Image p) : Root :=
  opening prog rom (commitment p x.2) x.1

private def offset (last : Bool) : ℕ := if last then 4 else 0

private def inner (last : Bool) : HashCheck :=
  let words := (imageWords p prog.toAppShape last).drop p.romSize
  ⟨0x50474c52414d05, shift 8 (words.map (Expr.subst (compactWire prog.toAppShape rom))),
    fun k => 9 + (offset last + k.val)⟩

private def outer (last : Bool) : HashCheck :=
  let state := List.ofFn fun i : Fin prog.width =>
    compactWire prog.toAppShape rom (if last then prog.width + i.val else i.val)
  ⟨0x50474c52414d06, (header prog rom).map Expr.const ++ vars 4 (offset last) ++ shift 8 state,
    fun k => (if last then 5 else 1) + k.val⟩

private def bundle : Bundle :=
  ⟨8 + compactCount p prog.toAppShape, shift 8 (compactRows p prog rom),
    [inner prog rom false,outer prog rom false,inner prog rom true,outer prog rom true]⟩

private theorem targets :
    ∀ h ∈ (bundle prog rom).hashes, ∀ k, h.target k < 9 + (bundle prog rom).count := by
  intro h hh k
  simp only [bundle,List.mem_cons,List.not_mem_nil,or_false] at hh
  rcases hh with rfl|rfl|rfl|rfl <;> simp only [inner,outer,offset,Bool.false_eq_true,
    ite_true,ite_false,bundle] <;> omega

private theorem inner_iff (z z' : Root) (v : Env) (last : Bool)
    (bits : (inputs prog rom (rest 8 v)).Bits) :
    check (bundle prog rom).count z z' v (inner prog rom last) ↔
      commitment p ((inputs prog rom (rest 8 v)).point last).2 = segment 4 (offset last) v := by
  have lt : offset last + 4 ≤ (bundle prog rom).count := by
    unfold offset bundle
    simp only
    split <;> omega
  simp only [check,inner,check_private lt,shift_eval,List.map_map,Function.comp_def,Expr.eval_subst]
  change Endpoints.hash 0x50474c52414d05 (((imageWords p prog.toAppShape last).drop p.romSize).map
    (Expr.eval (expand prog.toAppShape rom (rest 8 v)))) = _ ↔ _
  rw [List.map_drop,imageWords_eval last bits,← List.map_drop]
  rfl

private theorem outer_iff (z z' : Root) (v : Env) (last : Bool) :
    check (bundle prog rom).count z z' v (outer prog rom last) ↔
      (if last then z' else z) = opening prog rom (segment 4 (offset last) v)
        ((inputs prog rom (rest 8 v)).state last) := by
  simp only [check,outer,List.map_append,vars_eval,shift_eval,List.map_map,Function.comp_def,
    Expr.eval_const,List.map_ofFn]
  rw [show (header prog rom).map (fun x => x) = header prog rom from List.map_id _]
  cases last
  · simp only [Bool.false_eq_true,ite_false,MemoryApp.startEnv_state]
    exact eq_comm
  · simp only [ite_true,MemoryApp.startEnv_next]
    exact eq_comm

variable {prog rom}

private theorem holds_iff {v : Env} {z z' : Root} (bounds : GeometryBounds p) :
    (bundle prog rom).Holds z z' v ↔
      let u := rest 8 v
      let x := inputs prog rom u
      ConstraintsHold (expand prog.toAppShape rom u) (equations p prog) ∧
        commitment p (x.point false).2 = segment 4 0 v ∧
        z = commit prog rom (x.point false) ∧
        commitment p (x.point true).2 = segment 4 4 v ∧
        z' = commit prog rom (x.point true) := by
  rw [checks]
  simp only [bundle,equations_iff,List.forall_mem_cons,List.not_mem_nil,false_implies,implies_true,and_true]
  refine and_congr_right fun eq => ?_
  have bits := (equations_sound p prog _ bounds eq).1.bits
  erw [inner_iff prog rom z z' v false bits,outer_iff prog rom z z' v false,
    inner_iff prog rom z z' v true bits,outer_iff prog rom z z' v true]
  refine and_congr_right fun first => ?_
  rw [← first]
  refine and_congr_right fun _ => and_congr_right fun last => ?_
  rw [← last]
  rfl

def block (prog : Program) (rom : Rom p) := (bundle prog rom).block

def read (prog : Program) (rom : Rom p) (ω : Fin (4 + (block prog rom).k) → F) :=
  (inputs prog rom (rest 8 ((bundle prog rom).values ω))).decode

theorem matches_rom (ω : Fin (4 + (block prog rom).k) → F) :
    Matches rom (read prog rom ω).before :=
  expand_matches prog.toAppShape rom _

theorem block_sound {z : Root} {ω : Fin (4 + (block prog rom).k) → F}
    (bounds : GeometryBounds p) (valid : (block prog rom).valid z ω) :
    Covered (ZMod fieldModulus) p (prog.step p) (read prog rom ω) ∧
      z = commit prog rom ((read prog rom ω).input,image p (read prog rom ω).before) ∧
      (block prog rom).step z ω = commit prog rom
        ((read prog rom ω).output,image p (read prog rom ω).after) := by
  obtain ⟨eq,_,first,_,last⟩ := (holds_iff bounds).mp
    ((bundle prog rom).sound (targets _ _) valid)
  obtain ⟨h,route⟩ := equations_sound p prog _ bounds eq
  exact ⟨h.covered bounds route,first,last⟩

theorem block_complete {w : Step (Fin prog.width → F)} (bounds : GeometryBounds p)
    (fits : p.FitsWord fieldModulus) (h : Holds (ZMod fieldModulus) p (prog.step p) w)
    (same : Matches rom w.before) :
    let z := commit prog rom (w.input,image p w.before)
    ∃ ω, (block prog rom).valid z ω ∧
      (block prog rom).step z ω = commit prog rom (w.output,image p w.after) ∧
      (read prog rom ω).ports = w.ports := by
  obtain ⟨v,zero,eq,first,last,ports⟩ := honest bounds fits h same
  let start := commitment p (image p w.before)
  let finish := commitment p (image p w.after)
  let u := prepend start (prepend finish v)
  have tail : rest 8 u = v := by
    rw [rest_add 4 4]
    exact (congrArg (rest 4) (rest_prepend start _)).trans (rest_prepend finish _)
  have sat : (bundle prog rom).Holds (commit prog rom (w.input,image p w.before))
      (commit prog rom (w.output,image p w.after)) u := by
    rw [holds_iff bounds]
    simp only [tail,first,last]
    exact ⟨eq,(segment_prepend start _).symm,trivial,(segment_at start v 4 finish).symm,trivial⟩
  have bounded : ∀ i, (bundle prog rom).count ≤ i → u i = 0 := by
    simp only [bundle,show 8 = 4 + 4 from rfl,Nat.add_assoc]
    exact prepend_zero start (prepend_zero finish zero)
  obtain ⟨ω,valid,out,words⟩ := (bundle prog rom).complete (targets _ _) bounded sat
  refine ⟨ω,valid,out,?_⟩
  unfold read
  rw [words,tail]
  exact ports

end ProtogaLattice.Exec.Memory.Joint.Committed
