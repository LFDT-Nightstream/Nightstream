import ProtogaLattice.Spec.Compression.Akita.Recursive.Matrix.Relation
import ProtogaLattice.Proofs.Compression.Akita.Recursive.Matrix.Setup

/-! # Direct public matrix scan at the first recursive cubic endpoint

Akita d50f700 `setup_contribution/plan/setup_index_weight.rs::build_group_role_tensors`,
`setup_contribution/setup_index_weight.rs::build_group_b_setup_tensors`, and
`akita-params/src/witness/chunk_partition.rs::dyadic_block_ranges`.
D covers both packed E intervals. Each B slice restarts its matrix at column zero.
A uses the inner commitment dimension and the negative fold-digit coefficients.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveScan

open CompressedArgument CompressedPrefix Compression.Lib AkitaCompressionLinear
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev wordCount := AkitaRecursiveMatrixSetup.words

def baseColumns (matrix : Array Field) (alpha : E) : Option (Array E) := do
  guard (wordCount ≤ matrix.size)
  return Array.ofFn fun i : Fin (wordCount/256) => column matrix alpha 256 i.val

def roleColumn (base : Array E) (alpha : E) (dimension i : Nat) : E :=
  let n := dimension/256
  sumRange n fun k => (alpha^256)^k * base[i*n+k]?.getD 0

structure Role where
  cols : Array E
  powers : Array E
  low : Nat

def prepareRole (base : Array E) (alpha : E) (low dimension : Nat) : Role :=
  let span := dimension/low
  let powers := ((List.range span).map fun k => alpha^(low*k)).toArray
  let cols := if dimension = 256 then base else
    Array.ofFn fun i : Fin (wordCount/dimension) => roleColumn base alpha dimension i.val
  ⟨cols,powers,low⟩

def Role.window (r : Role) (select : Nat → E) (offset : Nat) : E :=
  (r.powers.toList.zipIdx.map fun (v,k) => v*select (offset/r.low+k)).sum

def dWidth (layout : AkitaRecursivePacking.Layout) (u : AkitaRecursivePacking.Unit) :=
  u.liveBlocks*layout.opening.depth*2*2^layout.tailBits/256

def dValue (d : Role) (select : Nat → E) (u : AkitaRecursivePacking.Unit)
    (start width : Nat) : E :=
  sumRange width fun i => d.cols[start+i]?.getD 0 * d.window select (u.eStart+256*i)

def bValue (b : Role) (layout : AkitaRecursivePacking.Layout) (u : AkitaRecursivePacking.Unit)
    (g : AkitaRecursiveMatrix.Group) (tau : List E) (select : Nat → E) : E :=
  let stride := g.rank*layout.opening.depth*(g.innerDimension/256)
  sumRange g.outerCount fun slice =>
    let first := u.liveBlocks*slice/g.outerCount
    let last := u.liveBlocks*(slice+1)/g.outerCount
    eqAt tau (g.outerRow+slice) * sumRange ((last-first)*stride) fun i =>
      b.cols[i]?.getD 0 * b.window select (g.tStart+256*(first*stride+i))

def aValue (a : Role) (layout : AkitaRecursivePacking.Layout) (u : AkitaRecursivePacking.Unit)
    (g : AkitaRecursiveMatrix.Group) (tau : List E) (select : Nat → E) : E :=
  let width := 2^u.positionBits*u.witness.depth
  sumRange g.rank fun row => eqAt tau (g.innerRow+row) * sumRange width fun i =>
    a.cols[row*width+i]?.getD 0 * sumRange u.foldDepth fun f =>
      -(layout.opening.weight f) * a.window select (u.zStart+(i*u.foldDepth+f)*g.innerDimension)

def contract (layout : AkitaRecursivePacking.Layout) (s : AkitaRecursiveMatrix.Shape)
    (base : Array E) (alpha : E) (tau : List E) (select : Nat → E) : E :=
  let low := 2^layout.tailBits
  let b := prepareRole base alpha low 256
  let a := prepareRole base alpha low s.setup.innerDimension
  let w := dWidth layout layout.witness
  let d := dValue b select layout.witness 0 w + dValue b select layout.setup w (dWidth layout layout.setup)
  let group := fun u g => aValue a layout u g tau select + bValue b layout u g tau select
  eqAt tau (s.setup.outerRow+s.setup.outerCount)*d + group layout.witness s.witness + group layout.setup s.setup

def fromColumns (row : Nat × Nat) (base : Array E) (alpha : E) (tau point : List E) : Option E := do
  let layout ← AkitaRecursivePacking.layout row
  let s ← AkitaRecursiveMatrix.shape row
  let rg ← AkitaRecursiveSwitch.Shape.forLevel row 1
  guard (base.size = wordCount/256 ∧ tau.length = rg.tau1Vars ∧ point.length = rg.tau0Vars)
  return contract layout s base alpha tau (AkitaRelationMatrix.selector (point.drop layout.tailBits)).get

def scan (row : Nat × Nat) (matrix : Array Field) (alpha : E) (tau point : List E) : Option E := do
  fromColumns row (← baseColumns matrix alpha) alpha tau point

open AkitaSetupQuery AkitaRecursiveCompression

theorem mle_contract (l : AkitaRecursivePacking.Layout) (s : AkitaRecursiveMatrix.Shape)
    (base : Array E) (alpha : E) (tau high : List E) :
    mle high (fun j => contract l s base alpha tau (fun i => basis high.length i j)) =
      contract l s base alpha tau (eqAt high) := by
  simp only [contract,dValue,aValue,bValue,Role.window,mle_add,mle_mul_left,mle_rangeSum,mle_list_sum,mle_basis]

def physicalTable (l : AkitaRecursivePacking.Layout) (s : AkitaRecursiveMatrix.Shape)
    (vars : Nat) (base : Array E) (alpha : E) (tau : List E) : Nat → E :=
  joinTable l.tailBits (fun i => alpha^i) fun address =>
    contract l s base alpha tau (fun i => basis (vars-l.tailBits) i address)

theorem mle_table (l : AkitaRecursivePacking.Layout) (s : AkitaRecursiveMatrix.Shape)
    (base : Array E) (alpha : E) (tau point : List E) (fit : l.tailBits ≤ point.length) :
    mle point (physicalTable l s point.length base alpha tau) = mle (point.take l.tailBits) (fun i => alpha^i) *
      contract l s base alpha tau (AkitaRelationMatrix.selector (point.drop l.tailBits)).get := by
  let lo := point.take l.tailBits
  let hi := point.drop l.tailBits
  have parts : lo ++ hi = point := List.take_append_drop ..
  have nl : lo.length = l.tailBits := by simp [lo,fit]
  have nh : hi.length = point.length-l.tailBits := by simp [hi]
  unfold physicalTable
  conv_lhs => arg 1; rw [←parts]
  rw [←nl,mle_joinTable,nl,←nh,mle_contract]
  have target : (AkitaRelationMatrix.selector hi).get = eqAt hi := funext (AkitaRelationMatrix.selector_eq hi)
  rw [←target]

def groupWords (l : AkitaRecursivePacking.Layout) (u : AkitaRecursivePacking.Unit) (g : AkitaRecursiveMatrix.Group) : Nat :=
  let a := g.rank * 2^u.positionBits*u.witness.depth*g.innerDimension
  let b := ((u.liveBlocks+g.outerCount-1)/g.outerCount)*g.rank*l.opening.depth*g.innerDimension
  max a b

def groupFits (l : AkitaRecursivePacking.Layout) (u : AkitaRecursivePacking.Unit) (g : AkitaRecursiveMatrix.Group)
    (vars : Nat) : Prop :=
  let low := 2^l.tailBits
  0 < g.outerCount ∧ low ∣ 256 ∧ 256 ∣ g.innerDimension ∧ low ∣ u.eStart ∧ low ∣ g.tStart ∧ low ∣ u.zStart ∧
    u.eStart+dWidth l u*256 ≤ 2^vars ∧ u.zStart+(2^u.positionBits*u.witness.depth)*u.foldDepth*g.innerDimension ≤ 2^vars ∧
    g.tStart+u.liveBlocks*g.rank*l.opening.depth*g.innerDimension ≤ 2^vars

instance (l : AkitaRecursivePacking.Layout) (u : AkitaRecursivePacking.Unit) (g : AkitaRecursiveMatrix.Group)
    (vars : Nat) : Decidable (groupFits l u g vars) := by unfold groupFits; infer_instance

theorem registered : CompressedSchedule.rows.all (fun row => (AkitaRecursivePacking.layout row).any fun l =>
    (AkitaRecursiveMatrix.shape row).any fun s => (AkitaRecursiveSwitch.Shape.forLevel row 1).any fun g =>
      decide (l.tailBits = s.lowBits ∧ l.tailBits ≤ g.tau0Vars ∧ s.setup.innerDimension = s.witness.innerDimension ∧
        groupFits l l.setup s.setup g.tau0Vars ∧ groupFits l l.witness s.witness g.tau0Vars ∧
        max (256*(dWidth l l.setup+dWidth l l.witness))
          (max (groupWords l l.setup s.setup) (groupWords l l.witness s.witness)) = wordCount)) := by decide

theorem scan_iff (row : Nat × Nat) (matrix : Array Field) (alpha : E) (tau point : List E) (v : E) :
    scan row matrix alpha tau point = some v ↔ ∃ base l s rg,
      baseColumns matrix alpha = some base ∧ AkitaRecursivePacking.layout row = some l ∧ AkitaRecursiveMatrix.shape row = some s ∧
      AkitaRecursiveSwitch.Shape.forLevel row 1 = some rg ∧ base.size = wordCount/256 ∧ tau.length = rg.tau1Vars ∧
      point.length = rg.tau0Vars ∧ contract l s base alpha tau (AkitaRelationMatrix.selector (point.drop l.tailBits)).get = v := by
  simp [scan,fromColumns,Option.bind_eq_some_iff,and_assoc]

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveScan
