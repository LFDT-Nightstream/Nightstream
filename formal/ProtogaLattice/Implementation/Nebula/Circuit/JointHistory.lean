import ProtogaLattice.Implementation.Nebula.Circuit.JointEndpoints

/-! # DR-039. One invocation in an ordered joint memory history -/

namespace ProtogaLattice.Exec.Memory.Joint.History

open ProtogaLattice.Protocols.Memory Unified Layout Endpoints

variable {p : Geometry} (prog : Program) (rom : Rom p)

abbrev Id := Fin 8 → F

def advance (prior : Root) (tx : Id) (initial terminal : Root) : Root :=
  Endpoints.hash 0x50474c52414d04
    (List.ofFn prior ++ List.ofFn tx ++ List.ofFn initial ++ List.ofFn terminal)

private def offset (last : Bool) : ℕ := if last then 8 else 4

private def endpoint (last : Bool) : HashCheck :=
  let h := boundaryCheck p prog rom last
  ⟨h.domain, shift 20 h.words, fun k => 9 + (offset last + k.val)⟩

private def appendFrame : HashCheck :=
  ⟨0x50474c52414d04,vars 4 0 ++ vars 8 12 ++ vars 4 4 ++ vars 4 8, fun k => 5 + k.val⟩

private def bundle : Bundle :=
  ⟨20 + compactCount p prog.toAppShape, shift 20 (compactRows p prog rom),
    [endpoint prog rom false,endpoint prog rom true,appendFrame]⟩

private theorem targets :
    ∀ h ∈ (bundle prog rom).hashes, ∀ k, h.target k < 9 + (bundle prog rom).count := by
  intro h hh k
  simp only [bundle,List.mem_cons,List.not_mem_nil,or_false] at hh
  rcases hh with rfl|rfl|rfl <;> simp only [endpoint,appendFrame,offset,Bool.false_eq_true,
    ite_true,ite_false,bundle] <;> omega

private theorem endpoint_iff (z z' : Root) (v : Env) (last : Bool)
    (bits : (inputs prog rom (rest 20 v)).Bits) :
    check (bundle prog rom).count z z' v (endpoint prog rom last) ↔
      boundary p prog.inputWidth ((inputs prog rom (rest 20 v)).point last) =
        segment 4 (offset last) v := by
  have lt : offset last + 4 ≤ (bundle prog rom).count := by
    simp only [offset,bundle]
    split <;> omega
  simp only [check,endpoint,check_private lt,shift_eval,boundaryCheck,List.map_map,
    Function.comp_def,Expr.eval_subst]
  have same := funext (stateCheck_eval prog last bits (expand_opens _ rom (rest 20 v)))
  exact iff_of_eq (congrArg (fun r => r = segment 4 (offset last) v) same)

private theorem appendFrame_iff (count : ℕ) (z z' : Root) (v : Env) :
    check count z z' v appendFrame ↔
      z' = advance (segment 4 0 v) (segment 8 12 v) (segment 4 4 v) (segment 4 8 v) := by
  simp only [check,appendFrame,List.map_append,vars_eval,MemoryApp.startEnv_next]
  exact eq_comm

variable {prog rom}

private theorem holds_iff {v : Env} {z z' : Root} (bounds : GeometryBounds p) :
    (bundle prog rom).Holds z z' v ↔
      let u := rest 20 v
      let x := inputs prog rom u
      ConstraintsHold (expand prog.toAppShape rom u) (equations p prog) ∧
        boundary p prog.inputWidth (x.point false) = segment 4 4 v ∧
        boundary p prog.inputWidth (x.point true) = segment 4 8 v ∧
        z' = advance (segment 4 0 v) (segment 8 12 v)
          (boundary p prog.inputWidth (x.point false)) (boundary p prog.inputWidth (x.point true)) := by
  rw [checks]
  simp only [bundle,equations_iff,List.forall_mem_cons,List.not_mem_nil,false_implies,implies_true,and_true]
  refine and_congr_right fun eq => ?_
  have bits := (equations_sound p prog _ bounds eq).1.bits
  erw [endpoint_iff prog rom z z' v false bits,endpoint_iff prog rom z z' v true bits,
    appendFrame_iff]
  refine and_congr_right fun first => and_congr_right fun last => ?_
  rw [first,last]
  rfl

private def link : List (Circuit.Row fieldModulus) :=
  List.ofFn fun i : Fin 4 => Circuit.Row.equal (.var (1 + i.val)) (.var (9 + i.val))

def block (prog : Program) (rom : Rom p) : Circuit.Block fieldModulus 4 :=
  let b := (bundle prog rom).block
  ⟨b.k,link ++ b.rows⟩

private theorem link_iff (b : Bundle) (size : 4 ≤ b.count) (z : Root)
    (ω : Fin (4 + b.block.k) → F) :
    Circuit.RowsHold (b.block.env z ω) link ↔ z = segment 4 0 (b.values ω) := by
  rw [Circuit.RowsHold,link,List.forall_mem_ofFn_iff,funext_iff]
  refine forall_congr' fun k => ?_
  rw [Circuit.Row.equal_holds,Circuit.Lin.eval_var,Circuit.Lin.eval_var,Circuit.Block.env_state]
  have lt : k.val < b.count := k.isLt.trans_le size
  have h := b.block.env_witness z ω ⟨4+k.val, by simp only [Bundle.block]; omega⟩
  rw [show 1 + 4 + (4+k.val) = 9 + k.val by omega] at h
  rw [h,Endpoints.segment,Nat.zero_add,Bundle.values,dite_eq_left lt]

private theorem valid_iff (z : Root) (ω : Fin (4 + (block prog rom).k) → F) :
    (block prog rom).valid z ω ↔
      z = segment 4 0 ((bundle prog rom).values ω) ∧ (bundle prog rom).block.valid z ω := by
  let b := bundle prog rom
  change Circuit.RowsHold (b.block.env z ω) (link ++ b.block.rows) ↔ _
  rw [Circuit.rowsHold_append]
  exact and_congr (link_iff b (by simp only [b,bundle]; omega) z ω) Iff.rfl

def read (prog : Program) (rom : Rom p) (ω : Fin (4 + (block prog rom).k) → F) :=
  (inputs prog rom (rest 20 ((bundle prog rom).values ω))).decode

def tx (prog : Program) (rom : Rom p) (ω : Fin (4 + (block prog rom).k) → F) : Id :=
  segment 8 12 ((bundle prog rom).values ω)

theorem matches_rom (ω : Fin (4 + (block prog rom).k) → F) :
    Matches rom (read prog rom ω).before :=
  expand_matches prog.toAppShape rom _

theorem block_sound {z : Root} {ω : Fin (4 + (block prog rom).k) → F}
    (bounds : GeometryBounds p) (valid : (block prog rom).valid z ω) :
    let w := read prog rom ω
    Covered (ZMod fieldModulus) p (prog.step p) w ∧
      (block prog rom).step z ω = advance z (tx prog rom ω)
        (boundary p prog.inputWidth (w.input,image p w.before))
        (boundary p prog.inputWidth (w.output,image p w.after)) := by
  obtain ⟨prior,sat⟩ := (valid_iff z ω).mp valid
  obtain ⟨eq,_,_,out⟩ := (holds_iff bounds).mp ((bundle prog rom).sound (targets _ _) sat)
  obtain ⟨h,route⟩ := equations_sound p prog _ bounds eq
  rw [← prior] at out
  exact ⟨h.covered bounds route,out⟩

theorem block_complete (z : Root) (id : Id) {w : Step (Fin prog.width → F)}
    (bounds : GeometryBounds p) (fits : p.FitsWord fieldModulus)
    (h : Holds (ZMod fieldModulus) p (prog.step p) w) (same : Matches rom w.before) :
    ∃ ω, (block prog rom).valid z ω ∧ tx prog rom ω = id ∧
      (block prog rom).step z ω = advance z id
        (boundary p prog.inputWidth (w.input,image p w.before))
        (boundary p prog.inputWidth (w.output,image p w.after)) ∧
      (read prog rom ω).ports = w.ports ∧
      ((read prog rom ω).input,image p (read prog rom ω).before) = (w.input,image p w.before) ∧
      ((read prog rom ω).output,image p (read prog rom ω).after) = (w.output,image p w.after) := by
  obtain ⟨v,zero,eq,first,last,ports⟩ := honest bounds fits h same
  let a := boundary p prog.inputWidth (w.input,image p w.before)
  let b := boundary p prog.inputWidth (w.output,image p w.after)
  let u := prepend z (prepend a (prepend b (prepend id v)))
  have tail : rest 20 u = v := by
    change rest (4+(4+(4+8))) _ = _
    rw [rest_add,rest_add,rest_add]
    simp only [u,rest_prepend]
  have prior : segment 4 0 u = z := segment_prepend _ _
  have tid : segment 8 12 u = id := by
    change segment 8 (4+(4+4)) _ = _
    rw [segment_rest,segment_rest]
    simp only [u,rest_prepend,segment_at]
  have final : segment 4 8 u = b := by
    change segment 4 (4+4) _ = _
    rw [segment_rest]
    simp only [u,rest_prepend,segment_at]
  have sat : (bundle prog rom).Holds z (advance z id a b) u := by
    rw [holds_iff bounds]
    simp only [tail,first,last,tid,prior]
    exact ⟨eq,(segment_at z _ 4 a).symm,final.symm,rfl⟩
  have bounded : ∀ i, (bundle prog rom).count ≤ i → u i = 0 := by
    simp only [bundle,show 20 = 4+(4+(4+8)) from rfl,Nat.add_assoc]
    exact prepend_zero z (prepend_zero a (prepend_zero b (prepend_zero id zero)))
  obtain ⟨ω,valid,out,words⟩ := (bundle prog rom).complete (targets _ _) bounded sat
  refine ⟨ω,(valid_iff z ω).mpr ⟨?_,valid⟩,?_,out,?_⟩
  · rw [words,prior]
  · unfold tx
    rw [words,tid]
  · unfold read
    rw [words,tail]
    exact ⟨ports,first,last⟩

end ProtogaLattice.Exec.Memory.Joint.History
