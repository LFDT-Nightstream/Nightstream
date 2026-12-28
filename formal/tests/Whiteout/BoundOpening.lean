import tests.Whiteout.BindingPCS

/-! # Recovering the two singleton openings from an Akita root trace -/

namespace Whiteout.BoundOpening
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPCS `Whiteout.BindingPCS
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

local notation "B" => ZMod ProtogaLattice.Params.v1Modulus
open Finset
noncomputable section

-- BindingPCS.profile, z at radix 1024 with two digits and aux with one digit.
private structure Digits where
  aux : Fin (2^21) → B
  low : Fin (2^21) → B
  high : Fin (2^21) → B

private def columnsOf (d : Digits) : Sources :=
  Sources.mk (fun j => d.low j + 1024*d.high j) d.aux

private abbrev Read := (Fin 2 → Native.Payload) → Digits

private def source (read : Read) (q : Query) := columnsOf (read (Query.payloads q))

private def recover (k : PCS) (read : Read) : PCS :=
  PCS.mk (PCS.verify k) (PCS.commit k) (fun _ q => some (Sources.flat (source read q)))

private theorem unchanged (k : PCS) (read : Read) (p : Opening.Payload)
    (point : Chunk 21) (tag : Chunk 2) :
    pcsCheck (recover k read) p point tag = pcsCheck k p point tag := by
  delta pcsCheck
  cases prepare p point tag <;> rfl

private theorem fixed_source (read : Read) {p p' : Opening.Payload}
    {pt pt' : Chunk 21} {tag tag' : Chunk 2} {q q' : Query}
    (a : prepare p pt tag = some q) (b : prepare p' pt' tag' = some q')
    (same : roots p = roots p') : source read q = source read q' := by
  have eq (i : Fin 2) : (Query.rows q) i = (Query.rows q') i := by
    have h := Prepared.root (prepared a) i
    rw [same] at h
    exact Option.some.inj (((decodeRoot_iff ..).mpr h).symm.trans
      ((decodeRoot_iff ..).mpr (Prepared.root (prepared b) i)))
  have payloads : (Query.payloads q) = (Query.payloads q') := by
    funext i
    fin_cases i
    · exact eq 1
    · exact eq 0
  delta source
  rw [payloads]

-- akita-verifier/src/stages/opening_claims/mod.rs::finalize_claims, Lagrange basis.
private def traceSum (q : Query) (g : Chunk 2) (d : Digits) : E :=
  ∑ j : Fin (2^21),
    (g 1 * eqAt (List.ofFn (Query.points q 1)) j.val * algebraMap B E (d.aux j) +
    g 0 * eqAt (List.ofFn (Query.points q 0)) j.val * algebraMap B E (d.low j) +
    (1024 * g 0) * eqAt (List.ofFn (Query.points q 0)) j.val * algebraMap B E (d.high j))

private structure RootRelation (k : PCS) (q : Query) (g : Chunk 2) (d : Digits) : Prop where
  aux : PCS.commit k 1 d.aux = some (Query.payloads q 0)
  z : PCS.commit k 0 (fun j => d.low j + 1024*d.high j) = some (Query.payloads q 1)
  trace : traceSum q g d = g 0 * Query.claims q 0 + g 1 * Query.claims q 1

private theorem trace_eq (q : Query) (g : Chunk 2) (d : Digits) :
    traceSum q g d =
      batch g (fun i => lagrange (Query.points q i) (Sources.flat (columnsOf d) i)) := by
  rw [batch_eq]
  change traceSum q g d = g 0 * lagrange (Query.points q 0) (fun j => d.low j + 1024*d.high j) +
    g 1 * lagrange (Query.points q 1) d.aux
  delta lagrange traceSum
  rw [mul_sum,mul_sum,← sum_add_distrib]
  apply sum_congr rfl
  intro j _
  rw [map_add,map_mul,map_ofNat]
  ring

variable {k : PCS} {read : Read} {q : Query} {g : Chunk 2}
  {p : Opening.Payload} {pt : Chunk 21} {tag : Chunk 2}

private theorem root_recovery (h : RootRelation k q g (read (Query.payloads q))) :
    ¬Break (recover k read) q g := by
  apply not_not.mpr
  refine ⟨Sources.flat (source read q),rfl,?_,?_⟩
  · intro i
    fin_cases i
    · exact h.z
    · exact h.aux
  · rw [batch_eq g (Query.claims q)]
    exact (trace_eq q g (read (Query.payloads q))).symm.trans h.trace

private theorem cancellation {d : Digits} (h : RootRelation k q g d) :
    0 + ∑ i, g i * error q (columnsOf d) i = 0 := by
  have eq := (trace_eq q g d).symm.trans h.trace
  rw [batch_eq] at eq
  rw [zero_add,Fin.sum_univ_two]
  delta error
  linear_combination eq

private def Knowledge (k : PCS) (read : Read) (p : Opening.Payload) (pt : Chunk 21)
    (tag : Chunk 2) : Prop :=
  ∀ q, prepare p pt tag = some q → ∀ g, weights pcsDescriptor q = some g →
    PCS.verify k pcsDescriptor q = true → RootRelation k q g (read (Query.payloads q))

private def Missed (read : Read) (p : Opening.Payload) (pt : Chunk 21) (tag : Chunk 2) :=
  ∃ q, prepare p pt tag = some q ∧ ∃ g, weights pcsDescriptor q = some g ∧
    Completion.LinearMiss 0 (error q (source read q)) g

private theorem reliable (h : Knowledge k read p pt tag) (outside : ¬Missed read p pt tag) :
    Reliable (recover k read) p pt tag := by
  intro u hu v hv ok
  refine ⟨root_recovery (h u hu v hv ok),?_⟩
  intro x hx
  have same : x = source read u := by
    have eq : Sources.flat x = Sources.flat (source read u) := (Option.some.inj hx).symm
    exact congrArg₂ Sources.mk (congrFun eq 0) (congrFun eq 1)
  subst x
  exact fun miss => outside ⟨u,hu,v,hv,miss⟩

private theorem two_rows {g' : Chunk 2} {d : Digits}
    (a : RootRelation k q g d) (b : RootRelation k q g' d)
    (independent : g 0 * g' 1 ≠ g 1 * g' 0) :
    ∀ i, error q (columnsOf d) i = 0 := by
  have r := cancellation a
  have s := cancellation b
  rw [zero_add,Fin.sum_univ_two] at r s
  intro i
  apply (mul_eq_zero.mp (show (g 0*g' 1 - g 1*g' 0) * error q (columnsOf d) i = 0 from ?_)).resolve_left
    (sub_ne_zero.mpr independent)
  fin_cases i
  · change _ * error q (columnsOf d) 0 = 0
    linear_combination g' 1 * r - g 1 * s
  · change _ * error q (columnsOf d) 1 = 0
    linear_combination g 0 * s - g' 0 * r

private theorem reliable_of_fork (h : Knowledge k read p pt tag)
    (fork : ∀ u, prepare p pt tag = some u → ∀ v, weights pcsDescriptor u = some v →
      PCS.verify k pcsDescriptor u = true → ∃ w : Chunk 2, RootRelation k u w (read (Query.payloads u)) ∧
        v 0*w 1 ≠ v 1*w 0) : Reliable (recover k read) p pt tag := by
  intro u hu v hv ok
  have first := h u hu v hv ok
  obtain ⟨w,second,independent⟩ := fork u hu v hv ok
  refine ⟨root_recovery first,?_⟩
  intro x hx miss
  have eq : Sources.flat x = Sources.flat (source read u) := (Option.some.inj hx).symm
  have same : x = source read u :=
    congrArg₂ Sources.mk (congrFun eq 0) (congrFun eq 1)
  subst x
  exact miss.2 ⟨rfl,two_rows first second independent⟩

end
end Whiteout.BoundOpening
