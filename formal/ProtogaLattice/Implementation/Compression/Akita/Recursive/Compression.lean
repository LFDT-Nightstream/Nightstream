import ProtogaLattice.Implementation.Compression.Akita.Recursive.Cubic
import ProtogaLattice.Implementation.Compression.Akita.Cubic.CompressionLinear

/-! # Quotient-lift compression at the first recursive cubic endpoint

Akita d50f700 `proof/compression_relation_weights.rs::build_compression_relation_weights`
and `::push_initial_recompositions`. The first compression layer takes the two outer
commitment row ranges and the opening row range. The second layer takes the
first layer's three row images. Each matrix starts at coefficient zero of the shared setup.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveCompression

open CompressedArgument CompressedPrefix AkitaCompressionLinear
attribute [local instance] Circuit.fact_nonSquare_v1

def gadgets : AkitaRecursiveStageOne.Route → Nat × Nat
  | .basis8 => (22,8)
  | .basis16 => (16,16)

def sources : Nat × Nat → List Source
  | (26,27) => [⟨4,2,256⟩,⟨11,1,256⟩,⟨12,1,256⟩]
  | (27,28) | (29,30) => [⟨3,2,256⟩,⟨8,1,256⟩,⟨9,1,256⟩]
  | (28,29) | (29,29) => [⟨2,2,256⟩,⟨6,1,256⟩,⟨7,1,256⟩]
  | (30,30) => [⟨3,4,256⟩,⟨10,1,256⟩,⟨11,1,256⟩]
  | _ => []

def rows (row : Nat × Nat) (support : AkitaBinaryWeight.Support) (levels firstImage : Nat) : List Row :=
  let src := sources row
  let firstRow := firstImage - 3
  let first := src.zipIdx.map fun (source,i) =>
    ⟨firstRow+i,support.firstStart + 64*((src.take i).map Source.width).sum,
      support.firstEnd+i*levels*64,6,source⟩
  let second := (List.range 3).map fun i =>
    ⟨firstImage+i,support.secondStart+i*4096,support.secondEnd+i*levels*32,5,⟨firstRow+i,1,64⟩⟩
  first ++ second

structure Layout where
  shape : AkitaRecursiveSwitch.Shape
  levels : Nat
  basis : Nat
  rows : List Row
  deriving DecidableEq

def layout (row : Nat × Nat) : Option Layout := do
  let shape ← AkitaRecursiveSwitch.Shape.forLevel row 1
  let route ← AkitaRecursiveStageOne.route row
  let support ← AkitaRecursiveCubic.supports.lookup row
  let firstImage ← AkitaRecursiveRelation.rows.lookup row
  let (levels,basis) := gadgets route
  return ⟨shape,levels,basis,rows row support levels firstImage⟩

def Layout.Fits (l : Layout) : Prop := l.rows.length = 6 ∧
  ∀ r ∈ l.rows, r.ringBits ≤ l.shape.tau0Vars ∧ r.columns*r.dimension ≤ matrixLength ∧ r.first % r.dimension = 0 ∧
    r.quotient % r.dimension = 0 ∧ r.first+r.columns*r.dimension ≤ 2^l.shape.tau0Vars ∧
    r.quotient+l.levels*r.dimension ≤ 2^l.shape.tau0Vars ∧ r.source.dimension % r.dimension = 0 ∧
    r.index < 2^l.shape.tau1Vars ∧ r.source.firstRow+r.source.count ≤ 2^l.shape.tau1Vars

instance (l : Layout) : Decidable l.Fits := by unfold Layout.Fits; infer_instance

theorem registered (row : Nat × Nat) (l : Layout) (selected : layout row = some l) : l.Fits := by
  obtain ⟨_,_,next⟩ := Option.bind_eq_some_iff.mp selected
  obtain ⟨_,_,next⟩ := Option.bind_eq_some_iff.mp next
  obtain ⟨s,hs,_⟩ := Option.bind_eq_some_iff.mp next
  obtain ⟨pre,post,eq,_⟩ := List.lookup_eq_some_iff.mp hs
  have mem : (row,s) ∈ AkitaRecursiveCubic.supports := by rw [eq]; simp
  have hr : row ∈ CompressedSchedule.rows := AkitaRecursiveCubic.registered_supports.1 ▸ List.mem_map_of_mem mem
  have all : CompressedSchedule.rows.all (fun k => (layout k).any fun v => decide v.Fits) := by decide
  simpa only [selected,Option.any_some,decide_eq_true_eq] using List.all_eq_true.mp all row hr

def weight (row : Nat × Nat) (matrix : Array Field) (alpha : E) (tau1 point : List E) : Option E := do
  let l ← layout row
  guard (matrixLength ≤ matrix.size ∧ tau1.length = l.shape.tau1Vars ∧ point.length = l.shape.tau0Vars)
  return (l.rows.map fun r => r.evaluateGadget l.levels l.basis matrix alpha tau1 point).sum

theorem weight_iff (row : Nat × Nat) (matrix : Array Field) (alpha : E) (tau1 point : List E) (v : E) :
    weight row matrix alpha tau1 point = some v ↔ ∃ l, layout row = some l ∧
      matrixLength ≤ matrix.size ∧ tau1.length = l.shape.tau1Vars ∧ point.length = l.shape.tau0Vars ∧
      (l.rows.map fun r => r.evaluateGadget l.levels l.basis matrix alpha tau1 point).sum = v := by
  constructor
  · intro ok
    obtain ⟨l,hl,ok⟩ := Option.bind_eq_some_iff.mp ok
    by_cases h : matrixLength ≤ matrix.size ∧ tau1.length = l.shape.tau1Vars ∧ point.length = l.shape.tau0Vars
    · exact ⟨l,hl,h.1,h.2.1,h.2.2,by simpa [guard,h] using ok⟩
    · simp [guard,h] at ok
  · rintro ⟨l,hl,hm,ht,hp,rfl⟩
    simp [weight,hl,hm,ht,hp]

open AkitaSetupQuery Compression.Lib

theorem mle_rangeSum (point : List E) (n : Nat) (f : Nat → Nat → E) :
    mle point (fun a => sumRange n (fun i => f i a)) = sumRange n (fun i => mle point (f i)) :=
  mle_list_sum point (List.range n) f

theorem mle_contract (r : Row) (levels b : Nat) (matrix : Array Field) (alpha : E) (tau high : List E) :
    mle high (fun address => r.contract levels b matrix alpha tau (fun i => basis high.length i address)) =
      r.contract levels b matrix alpha tau (eqAt high) := by
  simp only [Row.contract,mle_sub,mle_mul_left,mle_rangeSum,mle_basis]

def rowTable (r : Row) (dims levels b : Nat) (matrix : Array Field) (alpha : E) (tau : List E) : Nat → E :=
  joinTable r.ringBits (fun i => alpha^i) fun address =>
    r.contract levels b matrix alpha tau (fun i => basis (dims-r.ringBits) i address)

theorem mle_rowTable (r : Row) (levels b : Nat) (matrix : Array Field) (alpha : E) (tau point : List E)
    (fits : r.ringBits ≤ point.length) :
    mle point (rowTable r point.length levels b matrix alpha tau) = r.evaluateGadget levels b matrix alpha tau point := by
  let low := point.take r.ringBits
  let high := point.drop r.ringBits
  have parts : low ++ high = point := List.take_append_drop ..
  have n : low.length = r.ringBits := by simp [low,fits]
  have m : high.length = point.length-r.ringBits := by simp [high]
  unfold rowTable
  conv_lhs => arg 1; rw [←parts]
  rw [←n,mle_joinTable,n,←m,mle_contract]
  rfl

def physicalTable (l : Layout) (matrix : Array Field) (alpha : E) (tau : List E) : Nat → E :=
  fun i => (l.rows.map fun r => rowTable r l.shape.tau0Vars l.levels l.basis matrix alpha tau i).sum

theorem weight_mle (row : Nat × Nat) (matrix : Array Field) (alpha : E) (tau point : List E) (v : E)
    (computed : weight row matrix alpha tau point = some v) :
    ∃ l, layout row = some l ∧ v = mle point (physicalTable l matrix alpha tau) := by
  obtain ⟨l,selected,_,_,n,hv⟩ := (weight_iff ..).mp computed
  refine ⟨l,selected,?_⟩
  change v = mle point (fun i => (l.rows.map (fun r => rowTable r l.shape.tau0Vars l.levels l.basis matrix alpha tau i)).sum)
  rw [←hv,mle_list_sum,←n]
  apply congrArg List.sum
  exact List.map_congr_left fun r hr => (mle_rowTable r _ _ _ _ _ _ (n ▸ ((registered row l selected).2 r hr).1)).symm

/-- The remaining suffix checks the child opening and supplies the child relation-matrix
and coefficient-packing weights at the cubic point. -/
abbrev Resolve := CompressedTranscript.Key → (Nat × Nat) → AkitaOrdinaryChild.Checkpoint → AkitaRecursiveFold.Checkpoint →
  ((g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) → AkitaRecursiveStageOne.Checkpoint →
  AkitaRecursiveRelation.Base → AkitaRecursiveStageTwo.Checkpoint → AkitaRecursiveCubic.Checkpoint → Option (E × E)

def linear (matrix : Array Field) (remaining : Resolve) : AkitaRecursiveCubic.Resolve :=
  fun key row batch response sw one p mix c => do
    let compression ← weight row matrix sw.2.alpha sw.2.tau1.point c.point
    let (relation,packing) ← remaining key row batch response sw one p mix c
    return relation + packing + compression

theorem linear_iff (matrix : Array Field) (remaining : Resolve) (key : CompressedTranscript.Key) (row : Nat × Nat)
    (batch : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (p : AkitaRecursiveRelation.Base) (mix : AkitaRecursiveStageTwo.Checkpoint) (c : AkitaRecursiveCubic.Checkpoint) (v : E) :
    linear matrix remaining key row batch response sw one p mix c = some v ↔ ∃ compression relation packing,
      weight row matrix sw.2.alpha sw.2.tau1.point c.point = some compression ∧
      remaining key row batch response sw one p mix c = some (relation,packing) ∧
      relation + packing + compression = v := by
  cases hc : weight row matrix sw.2.alpha sw.2.tau1.point c.point <;>
    cases hr : remaining key row batch response sw one p mix c <;> simp [linear,hc,hr]
  rename_i pair
  rcases pair with ⟨r,w⟩
  simp

def fixed (remaining : Resolve) : AkitaRecursiveCubic.Resolve := fun key row batch response sw one p mix c => do
  let matrix ← AkitaSetupPage.deployed 4096
  linear matrix remaining key row batch response sw one p mix c

theorem fixed_iff (remaining : Resolve) (key : CompressedTranscript.Key) (row : Nat × Nat)
    (batch : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (p : AkitaRecursiveRelation.Base) (mix : AkitaRecursiveStageTwo.Checkpoint) (c : AkitaRecursiveCubic.Checkpoint) (v : E) :
    fixed remaining key row batch response sw one p mix c = some v ↔ ∃ matrix compression relation packing,
      AkitaSetupPage.deployed 4096 = some matrix ∧ weight row matrix sw.2.alpha sw.2.tau1.point c.point = some compression ∧
      remaining key row batch response sw one p mix c = some (relation,packing) ∧
      relation + packing + compression = v := by
  cases matrix : AkitaSetupPage.deployed 4096 <;> simp [fixed,matrix,linear_iff]

theorem fixed_evaluation (remaining : Resolve) (key : CompressedTranscript.Key) (row : Nat × Nat)
    (batch : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (p : AkitaRecursiveRelation.Base) (mix : AkitaRecursiveStageTwo.Checkpoint) (c : AkitaRecursiveCubic.Checkpoint) (v : E)
    (ok : fixed remaining key row batch response sw one p mix c = some v) :
    ∃ matrix l relation packing, AkitaSetupPage.deployed 4096 = some matrix ∧ layout row = some l ∧
      remaining key row batch response sw one p mix c = some (relation,packing) ∧
      v = relation + packing + Compression.Lib.mle c.point (physicalTable l matrix sw.2.alpha sw.2.tau1.point) := by
  obtain ⟨matrix,compression,relation,packing,seed,weight,rest,rfl⟩ := (fixed_iff ..).mp ok
  obtain ⟨l,hl,rfl⟩ := weight_mle _ _ _ _ _ _ weight
  exact ⟨matrix,l,relation,packing,seed,hl,rest,rfl⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveCompression
