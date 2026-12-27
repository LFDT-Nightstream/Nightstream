import tests.Whiteout.SetupLayout

/-! # Direct quotient-lift matrix weights for the three masked levels -/

namespace Whiteout.SetupRelation
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SetupLayout `Whiteout.SetupLayout
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open AkitaCompressionLinear (sumRange column)
open AkitaRecursiveCompression (mle_rangeSum)
open AkitaSetupQuery (joinTable mle_joinTable basis mle_basis)
open AkitaRecursiveGroups (Support)
open CompressedPrefix

private def lanes (g : Shape) (alpha : E) (atLane : ℕ → E) (start size : ℕ) :=
  sumRange (size/subring g) fun i => alpha^(i*subring g) * atLane (start/subring g+i)

-- akita-types/src/setup_contribution/plan/{setup_index_weight,physical_b}.rs
private def inner (g : Shape) (m : Array Field) (a : E) (tau : List E) (w : ℕ → E) :=
  sumRange (Shape.rank g) fun r => eqAt tau (1+r) * sumRange (width g) fun c =>
    column m a (dim g) (r*width g+c) * sumRange (Shape.depth g) fun k =>
      -((8:E)^k) * lanes g a w ((c*(Shape.depth g)+k)*dim g) (dim g)

private def outer (g : Shape) (m : Array Field) (a : E) (tau : List E) (w : ℕ → E) :=
  sumRange (Shape.slices g) fun s => eqAt tau (bRow g+s) *
    (sumRange (bWidth g) (fun i => column m a 128 i *
      lanes g a w (tStart g+128*(s*bWidth g+i)) 128) +
     sumRange 23 (fun i => column m a 128 (bWidth g+i) *
      lanes g a w (blindB g+128*(s*23+i)) 128))

private def opening (g : Shape) (m : Array Field) (a : E) (tau : List E) (w : ℕ → E) :=
  eqAt tau (dRow g) *
    (sumRange (eCols g) (fun i => column m a 128 i * lanes g a w (eStart g+128*i) 128) +
     sumRange 23 (fun i => column m a 128 (eCols g+i) * lanes g a w (blindD g+128*i) 128))

-- akita-verifier/src/setup_contribution/structured.rs::evaluate_structured_group_cached
private def structured (g : Shape) (cs : List Support) (a : E) (tau : List E) (w : ℕ → E) :=
  (cs.zipIdx.map fun (c,b) =>
    AkitaRecursivePacking.supportAt a ((group g).ambient c) *
      sumRange (Shape.rank g) fun r => eqAt tau (1+r) *
        sumRange (dim g/128) fun k => a^(k*128) * sumRange 22 fun d =>
          (8:E)^d * lanes g a w
            (tStart g+128*((((b*(Shape.rank g)+r)*(dim g/128))+k)*22+d)) 128).sum

-- akita-verifier/src/relation/evaluation.rs::evaluate_quotient_tail
private def quotients (g : Shape) (a : E) (tau : List E) (w : ℕ → E) :=
  let rows := fun (n first q size : ℕ) =>
    -(a^size+1) * sumRange n fun r => eqAt tau (first+r) * sumRange 22 fun k =>
      (8:E)^k * lanes g a w (q+(22*r+k)*size) size
  rows (Shape.rank g) 1 (innerQ g) (dim g) + rows ((Shape.slices g)+1) (bRow g) (outerQ g) 128

private def relation (g : Shape) (m : Array Field) (cs : List Support)
    (a : E) (tau : List E) (w : ℕ → E) :=
  structured g cs a tau w + quotients g a tau w +
    (inner g m a tau w + outer g m a tau w + opening g m a tau w)

private def direct (g : Shape) (m : Array Field) (cs : List Support)
    (a : E) (tau point : List E) :=
  mle (point.take (Shape.tailBits g)) (fun i => a^i) *
    relation g m cs a tau (AkitaRelationMatrix.selector (point.drop (Shape.tailBits g))).get

private def table (g : Shape) (m : Array Field) (cs : List Support)
    (a : E) (tau : List E) (vars : ℕ) :=
  joinTable (Shape.tailBits g) (fun i => a^i) fun high =>
    relation g m cs a tau (fun i => basis (vars-(Shape.tailBits g)) i high)

private theorem mle_high (g : Shape) (m : Array Field) (cs : List Support)
    (a : E) (tau high : List E) :
    mle high (fun j => relation g m cs a tau (fun i => basis high.length i j)) =
      relation g m cs a tau (eqAt high) := by
  simp only [relation,structured,quotients,inner,outer,opening,lanes,mle_add,mle_mul_left,
    mle_rangeSum,AkitaSetupQuery.mle_list_sum,mle_basis]

private theorem direct_eq (g : Shape) (m : Array Field) (cs : List Support)
    (a : E) (tau p : List E) (fit : (Shape.tailBits g) ≤ p.length) :
    direct g m cs a tau p = mle p (table g m cs a tau p.length) := by
  let lo := p.take (Shape.tailBits g)
  let hi := p.drop (Shape.tailBits g)
  have split : lo ++ hi = p := List.take_append_drop ..
  have low : lo.length = (Shape.tailBits g) := by simp [lo,fit]
  have high : hi.length = p.length-(Shape.tailBits g) := by simp [hi]
  have index : (AkitaRelationMatrix.selector hi).get = eqAt hi :=
    funext (AkitaRelationMatrix.selector_eq hi)
  unfold table direct
  conv_rhs => arg 1; rw [←split]
  rw [←low,mle_joinTable,low,←high,mle_high,index]

end Whiteout.SetupRelation
