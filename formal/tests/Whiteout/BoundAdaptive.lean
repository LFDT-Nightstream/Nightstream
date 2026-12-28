import tests.Whiteout.BoundDraw

/-! # Adaptive selection of a transcript with the original PCS extractor -/

namespace Whiteout.BoundAdaptive
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPCS `Whiteout.BindingPCS
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundOpening `Whiteout.BoundOpening
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundSampler `Whiteout.BoundSampler
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundDraw `Whiteout.BoundDraw
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open Finset
open scoped Classical
noncomputable section

private def Exact (k : PCS) (p : Opening.Payload) (pt : Chunk 21) (tag : Chunk 2) :=
  ∀ q, prepare p pt tag = some q → ∀ g, weights pcsDescriptor q = some g →
    PCS.verify k pcsDescriptor q = true → ∃ x : Sources,
    PCS.extract k pcsDescriptor q = some (Sources.flat x) ∧
    (∀ i, PCS.commit k i (Sources.flat x i) = some (Query.rows q i)) ∧
    ∀ i, lagrange (Query.points q i) (Sources.flat x i) = Query.claims q i

private theorem reliable_iff (k : PCS) (p : Opening.Payload) (pt : Chunk 21) (tag : Chunk 2) :
    Reliable k p pt tag ↔ Exact k p pt tag := by
  constructor
  · intro reliable q prep g hg ok
    obtain ⟨x,bound,sec⟩ := sources_exist (checked_iff.mpr ⟨q,prep,g,hg,ok⟩) reliable
    obtain ⟨sound,binding,safe⟩ := sec q prep g hg ok
    have h := prepared prep
    refine ⟨x,(extracted h bound sound binding).1,Prepared.committed h bound,?_⟩
    intro i
    rw [Prepared.same h i,Prepared.values h]
    exact split_claims h bound sound binding safe i
  · intro h q prep g hg ok
    obtain ⟨x,hx,commit,eq⟩ := h q prep g hg ok
    refine ⟨not_not.mpr ⟨_,hx,commit,?_⟩,?_⟩
    · rw [funext eq]
    · intro y hy miss
      have same := Option.some.inj (hy.symm.trans hx)
      apply miss.2
      refine ⟨rfl,fun i => ?_⟩
      delta error
      rw [same,eq,sub_self]

private theorem acceptance_alone {k : PCS} {p : Opening.Payload} {pt : Chunk 21} {tag : Chunk 2}
    (ok : pcsCheck k p pt tag = true) :
    ∃ other : PCS, PCS.verify other = PCS.verify k ∧ PCS.commit other = PCS.commit k ∧
      pcsCheck other p pt tag = true ∧ ¬Reliable other p pt tag := by
  let other := PCS.mk (PCS.verify k) (PCS.commit k) (fun _ _ => none)
  obtain ⟨q,hp,g,hg,h⟩ := checked_iff.mp ok
  refine ⟨other,rfl,rfl,checked_iff.mpr ⟨q,hp,g,hg,h⟩,?_⟩
  intro good
  obtain ⟨x,bad,_⟩ := (reliable_iff ..).mp good q hp g hg h
  change none = some (Sources.flat x) at bad
  cases bad

private structure Attempt where
  q : Query
  g : Chunk 2
  d : Digits

private def Reached (k : PCS) (p : Opening.Payload) (pt : Chunk 21) (tag : Chunk 2)
    (a : Attempt) :=
  prepare p pt tag = some a.q ∧ weights pcsDescriptor a.q = some a.g ∧
  PCS.verify k pcsDescriptor a.q = true ∧ RootRelation k a.q a.g a.d ∧
  PCS.extract k pcsDescriptor a.q = some (Sources.flat (columnsOf a.d))

private theorem fails (k : PCS) (p : Opening.Payload) (pt : Chunk 21) (tag : Chunk 2)
    (fail : ¬Reliable k p pt tag) : pcsCheck k p pt tag = true := by
  delta Reliable at fail
  push Not at fail
  obtain ⟨q,hq,g,hg,h,_⟩ := fail
  exact checked_iff.mpr ⟨q,hq,g,hg,h⟩

private theorem selected_miss {k : PCS} {p : Opening.Payload} {pt : Chunk 21} {tag : Chunk 2}
    {a : Attempt} (hit : Reached k p pt tag a) (fail : ¬Reliable k p pt tag) :
    Completion.LinearMiss 0 (error a.q (columnsOf a.d)) a.g := by
  obtain ⟨hp,hg,_,rel,extract⟩ := hit
  by_contra outside
  apply fail
  intro q h g weights_ok _
  have eq := Option.some.inj (h.symm.trans hp)
  subst q
  have eq := Option.some.inj (weights_ok.symm.trans hg)
  subst g
  refine ⟨not_not.mpr ⟨_,extract,?_,?_⟩,?_⟩
  · intro i
    fin_cases i
    · exact (RootRelation.z rel)
    · exact (RootRelation.aux rel)
  · rw [batch_eq a.g (Query.claims a.q)]
    exact (trace_eq a.q a.g a.d).symm.trans (RootRelation.trace rel)
  · intro x hx
    have common := Option.some.inj (hx.symm.trans extract)
    have same : x = columnsOf a.d := congrArg₂ Sources.mk (congrFun common 0) (congrFun common 1)
    subst x
    exact outside

private def SameInput (q r : Query) :=
  Query.payloads q = Query.payloads r ∧ Query.points q = Query.points r ∧
    Query.claims q = Query.claims r

private def Clash (k : PCS) (x y : Sources) :=
  ∃ i, Sources.flat x i ≠ Sources.flat y i ∧
    PCS.commit k i (Sources.flat x i) = PCS.commit k i (Sources.flat y i)

private theorem fixed_error {k : PCS} {a b : Attempt}
    (ha : RootRelation k a.q a.g a.d) (hb : RootRelation k b.q b.g b.d)
    (same : SameInput a.q b.q)
    (binding : ¬Clash k (columnsOf a.d) (columnsOf b.d)) :
    error a.q (columnsOf a.d) = error b.q (columnsOf b.d) := by
  obtain ⟨payload,pt,claims⟩ := same
  have eq (i : Fin 2) : Sources.flat (columnsOf a.d) i = Sources.flat (columnsOf b.d) i := by
    by_contra ne
    refine binding ⟨i,ne,?_⟩
    fin_cases i
    · exact (RootRelation.z ha).trans ((congrArg (fun v : Fin 2 → Native.Payload => some (v 1)) payload).trans (RootRelation.z hb).symm)
    · exact (RootRelation.aux ha).trans ((congrArg (fun v : Fin 2 → Native.Payload => some (v 0)) payload).trans (RootRelation.aux hb).symm)
  funext i
  delta error
  rw [eq,pt,claims]

variable {Ω P : Type} [Fintype Ω] [Fintype P] [Nonempty P] {n : ℕ}

private abbrev Schedule (Ω P : Type) (n : ℕ) := Fin n → Ω ≃ Tape × P

private def CoveredAt (s : Schedule Ω P n) (addr : Fin n → P → Query) (o : Ω)
    (a : Attempt) (i : Fin n) :=
  draw a.q = some ((s i o).1) ∧ SameInput a.q (addr i (s i o).2)

private def InFiber (k : PCS) (s : Schedule Ω P n) (addr : Fin n → P → Query)
    (p : Ω → Opening.Payload) (pt : Ω → Chunk 21) (tag : Ω → Chunk 2)
    (i : Fin n) (v : P) (a : Attempt) :=
  ∃ o, (s i o).2 = v ∧ CoveredAt s addr o a i ∧ Reached k (p o) (pt o) (tag o) a

private def Exceptions (k : PCS) (s : Schedule Ω P n) (addr : Fin n → P → Query)
    (p : Ω → Opening.Payload) (pt : Ω → Chunk 21) (tag : Ω → Chunk 2) (o : Ω) :=
  pcsCheck k (p o) (pt o) (tag o) = true ∧
    ¬∃ a, Reached k (p o) (pt o) (tag o) a ∧ ∃ i, CoveredAt s addr o a i ∧
      ∀ b, InFiber k s addr p pt tag i (s i o).2 b → ¬Clash k (columnsOf a.d) (columnsOf b.d)

private theorem adaptive_reliability (k : PCS) (s : Schedule Ω P n)
    (addr : Fin n → P → Query) (p : Ω → Opening.Payload)
    (pt : Ω → Chunk 21) (tag : Ω → Chunk 2) :
    density (univ.filter fun o => ¬Reliable k (p o) (pt o) (tag o)) ≤
      density (univ.filter (Exceptions k s addr p pt tag)) + (n:ℝ) / Fintype.card E := by
  let F := InFiber k s addr p pt tag
  let err (i : Fin n) (v : P) : Chunk 2 :=
    if h : ∃ b, F i v b then error h.choose.q (columnsOf h.choose.d) else 0
  let t (i : Fin n) := Trial.mk (s i) (err i)
  refine (density_mono ?_).trans ((density_union_le _ _).trans
    (add_le_add le_rfl (attempts badset sampler_bound t)))
  intro o ho
  apply mem_union.mpr
  have fail := (mem_filter.mp ho).2
  by_cases h : Exceptions k s addr p pt tag o
  · exact Or.inl (mem_filter.mpr ⟨mem_univ _,h⟩)
  right
  obtain ⟨a,reached,i,⟨drawn,input⟩,bind⟩ := not_not.mp (fun g => h ⟨fails _ _ _ _ fail,g⟩)
  have some : ∃ b, F i (s i o).2 b := ⟨a,o,rfl,⟨drawn,input⟩,reached⟩
  obtain ⟨o',matchP,⟨_,input'⟩,taken⟩ := some.choose_spec
  rw [matchP] at input'
  have same : SameInput a.q some.choose.q :=
    ⟨input.1.trans input'.1.symm,input.2.1.trans input'.2.1.symm,input.2.2.trans input'.2.2.symm⟩
  have he : err i (s i o).2 = error a.q (columnsOf a.d) := by
    rw [show err i (s i o).2 = _ from dite_eq_left some]
    exact (fixed_error (a := a) (b := some.choose) reached.2.2.2.1 taken.2.2.2.1 same
      (bind _ some.choose_spec)).symm
  have weight := reached.2.1
  rw [exact_draw,drawn,Option.bind_some] at weight
  refine mem_filter.mpr ⟨mem_univ _,i,?_⟩
  change (s i o).1 ∈ badset (err i (s i o).2)
  rw [he]
  delta badset
  rw [mem_filter,and_iff_right (mem_univ _)]
  exact ⟨a.g,weight,selected_miss reached fail⟩

end
end Whiteout.BoundAdaptive
