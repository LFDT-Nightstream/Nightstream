import CompileTemplate
import CompilerPush
import CanonicalPort

open Aeneas Aeneas.Std Result CompressionTrace
open compiler_template package.matrix_program package.matrix_program.template
open NightstreamFPrime.Spec NightstreamFPrime.Export.BoundedDepth
open scoped NightstreamFPrime.Spec.Compression.Production

namespace Nightstream.TemplateSubstitution

abbrev Entry := Usize × U64
abbrev Entries := alloc.vec.Vec Entry
abbrev Inputs := Slice Entries

def instantiate (inputs : List Entries) : List Entry → Option (List Entry)
  | [] => some []
  | (index, c) :: rest => do
    if c.val = 0 then instantiate inputs rest else
      let src ← inputs[index.val]?
      let tail ← instantiate inputs rest
      return src.val.map (CompilerPush.scale c) ++ tail

private theorem scaled {buf out : Entries} {xs : Slice Entry} {factor : U64}
    (run : append_scaled buf xs factor = .ok out) :
    out.val = buf.val ++ xs.val.map (CompilerPush.scale factor) := by
  have core : append_scaled = compiler_delivery.nightstream_fprime.package.matrix_program.append_scaled := by
    unfold append_scaled compiler_delivery.nightstream_fprime.package.matrix_program.append_scaled
      append_scaled_loop compiler_delivery.nightstream_fprime.package.matrix_program.append_scaled_loop
      append_scaled_loop.body compiler_delivery.nightstream_fprime.package.matrix_program.append_scaled_loop.body
      neo_math.field.Fq.Insts.CoreOpsArithMulFqFq.mul compiler_delivery.neo_math.field.Fq.Insts.CoreOpsArithMulFqFq.mul
      neo_math.field.Fq.reduce128 compiler_delivery.neo_math.field.Fq.reduce128
      neo_math.field.TWO_POW_64_MOD_Q compiler_delivery.neo_math.field.TWO_POW_64_MOD_Q
      neo_math.field.Q compiler_delivery.neo_math.field.Q
      neo_params.nightstream_p64_k14.Q compiler_delivery.neo_params.nightstream_p64_k14.Q
    rfl
  rw [core] at run
  exact CompilerPush.scaled run

private theorem entriesLoop (it : core.slice.iter.Iter Entry) {inputs : Inputs} {buf out : Entries}
    (run : substitute_into_loop it inputs buf = .ok out) :
    ∃ cells, instantiate inputs.val (it.slice.val.drop it.i) = some cells ∧ out.val = buf.val ++ cells := by
  unfold substitute_into_loop loop at run
  obtain ⟨result,tick,rest⟩ := returned run
  change substitute_into_loop.body inputs it buf = .ok result at tick
  unfold substitute_into_loop.body core.slice.iter.IteratorSliceIter.next at tick
  by_cases room : it.i < it.slice.val.length
  · rw [dite_eq_left (show it.i < it.slice.len from room)] at tick
    obtain ⟨index,coef,current⟩ : ∃ index coef, it.slice.val[it.i] = (index,coef) :=
      ⟨_,_,Prod.eta _⟩
    have native : it.slice[it.i] = (index,coef) := current
    simp [neo_math.field.Fq.canonical_word] at tick
    rw (config := { transparency := .all }) [native] at tick
    change (if coef.val = 0 then Result.ok (ControlFlow.cont ({it with i := it.i+1},buf)) else do
      let xs ← inputs.index_usize index
      let next ← append_scaled buf xs.deref coef
      Result.ok (ControlFlow.cont ({it with i := it.i+1},next))) = .ok result at tick
    rw [List.drop_eq_getElem_cons room,current]
    by_cases zero : coef.val = 0
    · rw [ite_eq_left zero] at tick
      cases Result.ok.injEq.mp tick
      obtain ⟨tail,interpreted,final⟩ := entriesLoop {it with i := it.i+1} rest
      exact ⟨tail, by simpa [instantiate,zero] using interpreted,final⟩
    · rw [ite_eq_right zero] at tick
      obtain ⟨xs,read,tick⟩ := returned tick
      obtain ⟨next,added,tick⟩ := returned tick
      cases Result.ok.injEq.mp tick
      obtain ⟨tail,interpreted,final⟩ := entriesLoop {it with i := it.i+1} rest
      have got : inputs.val[index.val]? = some xs := by
        unfold Slice.index_usize at read
        cases eq : inputs.val[index.val]? <;> simp_all
      refine ⟨xs.val.map (CompilerPush.scale coef) ++ tail,?_,?_⟩
      · simp [instantiate,zero,got,interpreted]
      · simpa [scaled added,alloc.vec.Vec.deref,List.append_assoc] using final
  · rw [dite_eq_right (show ¬ it.i < it.slice.len from room)] at tick
    simp at tick
    subst result
    cases Result.ok.injEq.mp rest
    exact ⟨[],by simp [instantiate,List.drop_eq_nil_of_le (by omega : it.slice.val.length ≤ it.i)],by simp⟩
termination_by it.slice.val.length - it.i

attribute [local simp] core.result.Result.Insts.CoreOpsTry.branch
  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual

theorem port {form : components.SparseForm} {inputs : Inputs} {buffer out : Entries}
    (run : substitute_into form inputs buffer = .ok (.Ok (),out)) :
    instantiate inputs.val form.entries.val = some out.val := by
  unfold substitute_into at run
  obtain ⟨⟨r,buf⟩, _, run⟩ := returned run
  cases r with
  | Err e => simp at run
  | Ok u =>
    cases u
    simp at run
    obtain ⟨zero,_,run⟩ := returned run
    obtain ⟨empty,resize,run⟩ := returned run
    simp only [components.SparseForm.terms,SharedSlice.Insts.CoreIterTraitsCollectIntoIteratorSharedIter.into_iter,
      bind_ok] at run
    obtain ⟨final,loopRun,run⟩ := returned run
    cases Result.ok.injEq.mp run
    have spec := alloc.vec.Vec.resize_spec (BuiltinClone Entry) buf 0#usize (0#usize,zero) rfl
    rw [resize,WP.spec_ok] at spec
    have clear : empty.val = [] := by simpa [List.resize] using spec
    obtain ⟨cells,hc,hout⟩ := entriesLoop ⟨form.entries.deref,0⟩ loopRun
    simpa [alloc.vec.Vec.deref,hout,clear] using hc

private theorem fourLists {α} (arr : Array α 4#usize) :
    ∃ a b c d, arr.val = [a,b,c,d] := List.length_eq_four.mp arr.property

theorem fourPorts {row : components.MatrixRow} {inputs : Inputs} {old out : Array Entries 4#usize}
    (run : substitute_row row inputs old = .ok (.Ok (),out)) :
    List.Forall₂ (fun f v => instantiate inputs.val f.entries.val = some v.val) row.ports.val out.val := by
  obtain ⟨a,b,c,d,forms⟩ := fourLists row.ports
  obtain ⟨w,x,y,z,buffers⟩ := fourLists old
  have n0 : (0#usize).val = 0 := rfl
  have n1 : (1#usize).val = 1 := rfl
  have n2 : (2#usize).val = 2 := rfl
  have n3 : (3#usize).val = 3 := rfl
  simp [substitute_row, components.MatrixRow.impl.ports, Array.index_usize, Array.index_mut_usize,
    Array.getElem?_Usize_eq, Array.set_val_eq, forms, buffers,n0,n1,n2,n3] at run
  obtain ⟨⟨r,oa⟩,ha,run⟩ := returned run
  cases r with
  | Err => simp at run
  | Ok u =>
    cases u
    simp at run
    obtain ⟨⟨r,ob⟩,hb,run⟩ := returned run
    cases r with
    | Err => simp at run
    | Ok u =>
      cases u
      simp at run
      obtain ⟨⟨r,oc⟩,hc,run⟩ := returned run
      cases r with
      | Err => simp at run
      | Ok u =>
        cases u
        simp at run
        obtain ⟨⟨r,od⟩,hd,run⟩ := returned run
        cases Result.ok.injEq.mp run
        rw [forms]
        simp only [Array.set_val_eq,buffers,n0,n1,n2,n3]
        exact .cons (port ha) (.cons (port hb) (.cons (port hc) (.cons (port hd) .nil)))

private theorem checkedIndices {inputs : List Entries} (terms : List Entry) {cells}
    (h : instantiate inputs terms = some cells) :
    ∀ e ∈ terms, e.2.val ≠ 0 → e.1.val < inputs.length := by
  induction terms generalizing cells with
  | nil => simp
  | cons e rest ih =>
    obtain ⟨i,c⟩ := e
    by_cases zero : c.val = 0
    · simp [instantiate,zero] at h
      simpa [zero] using ih h
    · cases idx : inputs[i.val]? with
      | none => simp [instantiate,zero,idx] at h
      | some xs =>
        cases tail : instantiate inputs rest with
        | none => simp [instantiate,zero,idx,tail] at h
        | some y =>
          intro e member nz
          rcases List.mem_cons.mp member with same | he
          · subst e
            exact (List.getElem?_eq_some_iff.mp idx).choose
          · exact ih tail _ he nz

theorem portReads {form : components.SparseForm} {inputs : Inputs} {buffer out : Entries}
    (run : substitute_into form inputs buffer = .ok (.Ok (),out)) :
    ∀ e ∈ form.entries.val, e.2.val ≠ 0 → e.1.val < inputs.val.length :=
  checkedIndices _ (port run)

private theorem fieldScale (c x : U64) :
    (((CompilerPush.scale c (0#usize,x)).2.val : Nat) : F) = (c.val : F) * (x.val : F) := by
  have reduce : (((x.val*c.val % fieldModulus : Nat) : F)) = ((x.val*c.val : Nat) : F) :=
    Fin.ext (Nat.mod_mod _ _)
  exact reduce.trans (by rw [Nat.cast_mul,mul_comm])

private theorem scaledDot (xs : List Entry) (c : U64) (w : Nat → F) :
    ReferenceSbox.dot (CanonicalPort.input (xs.map (CompilerPush.scale c))) w =
      (c.val : F) * ReferenceSbox.dot (CanonicalPort.input xs) w := by
  induction xs with
  | nil => simp [CanonicalPort.input,ReferenceSbox.dot]
  | cons e rest ih =>
    obtain ⟨i,x⟩ := e
    change ((CompilerPush.scale c (i,x)).2.val : F) * w i +
      ReferenceSbox.dot (CanonicalPort.input (rest.map (CompilerPush.scale c))) w =
      (c.val : F) * ((x.val : F) * w i + ReferenceSbox.dot (CanonicalPort.input rest) w)
    rw [show ((CompilerPush.scale c (i,x)).2.val : F) = (c.val : F) * (x.val : F) from fieldScale c x,
      ih,mul_add,mul_assoc]

def inputValue (inputs : List Entries) (w : Nat → F) (i : Nat) : F :=
  ReferenceSbox.dot (CanonicalPort.input ((inputs[i]?.map (·.val)).getD [])) w

private theorem substitutedDot {inputs : List Entries} (terms : List Entry) {cells}
    (h : instantiate inputs terms = some cells) (w : Nat → F) :
    ReferenceSbox.dot (CanonicalPort.input cells) w =
      ReferenceSbox.dot (CanonicalPort.input terms) (inputValue inputs w) := by
  induction terms generalizing cells with
  | nil =>
    simp [instantiate] at h
    subst cells
    rfl
  | cons e rest ih =>
    obtain ⟨i,c⟩ := e
    by_cases zero : c.val = 0
    · simp [instantiate,zero] at h
      simpa [CanonicalPort.input,ReferenceSbox.dot,zero] using ih h
    · cases idx : inputs[i.val]? with
      | none => simp [instantiate,zero,idx] at h
      | some xs =>
        cases tail : instantiate inputs rest with
        | none => simp [instantiate,zero,idx,tail] at h
        | some y =>
          simp [instantiate,zero,idx,tail] at h
          subst cells
          have append (x y : List Entry) : ReferenceSbox.dot (CanonicalPort.input (x ++ y)) w =
              ReferenceSbox.dot (CanonicalPort.input x) w + ReferenceSbox.dot (CanonicalPort.input y) w := by
            simp [CanonicalPort.input,ReferenceSbox.dot]
          rw [append,scaledDot,ih tail]
          simp [CanonicalPort.input,ReferenceSbox.dot,inputValue,idx]

theorem rowEvaluation {row : components.MatrixRow} {inputs : Inputs} {old out : Array Entries 4#usize}
    (run : substitute_row row inputs old = .ok (.Ok (),out)) (w : Nat → F) :
    List.Forall₂ (fun f v => ReferenceSbox.dot (CanonicalPort.input v.val) w =
      ReferenceSbox.dot (CanonicalPort.input f.entries.val) (inputValue inputs.val w)) row.ports.val out.val :=
  (fourPorts run).imp (fun _ _ h => substitutedDot _ h w)

open Lean Elab Command in
run_cmd do
  let allowed := [``propext, ``Classical.choice, ``Quot.sound, ``compiler_template.package.PackageError,
    ``compiler_template.package.matrix_program.template.reserve]
  for thm in [``port, ``portReads, ``fourPorts, ``rowEvaluation] do
    let deps ← liftCoreM <| collectAxioms thm
    let extra := deps.toList.filter fun dep => !allowed.contains dep
    unless extra.isEmpty do throwError "{thm} has unexpected axiom dependencies {extra}"

end Nightstream.TemplateSubstitution
