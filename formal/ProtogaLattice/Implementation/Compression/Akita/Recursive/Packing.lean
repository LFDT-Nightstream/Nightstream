import ProtogaLattice.Implementation.Compression.Akita.Recursive.Compression
import ProtogaLattice.Implementation.Compression.Akita.StageTwo.Packing

/-! # First recursive child's coefficient-packing weight

Akita d50f700 `coefficient_packing_relation/compact.rs::{evaluate_relation_at_point,evaluate_stage2_at_point}`
and `akita-params/src/witness.rs::{e_coefficient_index,r_coefficient_index,z_coefficient_index}`.
Both groups occupy one witness unit starting at block zero. E uses 256-word physical roles.
When the subring has dimension 256, each extension plane occupies a separate role. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursivePacking

open CompressedArgument
open AkitaCompressionLinear (sumRange)
open Compression.Lib AkitaSetupQuery
attribute [local instance] Circuit.fact_nonSquare_v1

structure Unit where
  eStart : Nat
  zStart : Nat
  qStart : Nat
  consistencyRow : Nat
  pointBits : Nat
  positionBits : Nat
  liveBlocks : Nat
  witness : AkitaStageTwoPacking.Gadget
  foldDepth : Nat

structure Layout where
  packBits : Nat
  tailBits : Nat
  opening : AkitaStageTwoPacking.Gadget
  setup : Unit
  witness : Unit

def layout : Nat × Nat → Option Layout
  | (26,27) => some ⟨1,7,⟨16,4⟩,⟨8454144,6356992,11100160,6,23,8,128,⟨8,8⟩,4⟩,
      ⟨1572864,0,11075584,0,28,11,292,⟨1,3⟩,3⟩⟩
  | (27,28) => some ⟨2,7,⟨16,4⟩,⟨8663040,6565888,11313152,5,23,7,128,⟨8,8⟩,4⟩,
      ⟨3145728,0,11284480,0,28,11,167,⟨1,3⟩,3⟩⟩
  | (28,29) => some ⟨2,8,⟨22,3⟩,⟨16925696,12207104,19133440,4,23,7,64,⟨6,11⟩,6⟩,
      ⟨8388608,0,19088384,0,28,11,113,⟨1,3⟩,4⟩⟩
  | (29,29) => some ⟨2,8,⟨22,3⟩,⟨17229824,12511232,19437568,4,23,7,64,⟨6,11⟩,6⟩,
      ⟨8388608,0,19392512,0,28,11,122,⟨1,3⟩,4⟩⟩
  | (29,30) => some ⟨2,7,⟨16,4⟩,⟨12193792,7999488,14843904,5,24,8,128,⟨8,8⟩,4⟩,
      ⟨3145728,0,14815232,0,28,11,237,⟨1,3⟩,3⟩⟩
  | (30,30) => some ⟨2,7,⟨16,4⟩,⟨12931072,8736768,15589376,7,24,8,128,⟨8,8⟩,4⟩,
      ⟨3145728,0,15552512,0,29,11,273,⟨1,3⟩,3⟩⟩
  | _ => none

def Unit.shape (u : Unit) (g : Layout) : AkitaCoefficientPacking.Shape :=
  ⟨g.packBits,g.tailBits,u.positionBits,Nat.clog 2 u.liveBlocks⟩

def Unit.matches (u : Unit) (g : Layout) (d : AkitaRecursiveFold.Drawn) (p : List E) : Bool :=
  d.group.count == u.liveBlocks && d.group.shell.dimension == 2^g.tailBits &&
    d.group.ambientDimension == 2^(g.packBits + g.tailBits) && p.length == u.pointBits

def Unit.Fits (u : Unit) (g : Layout) (vars scalar : Nat) : Prop :=
  let s := 2^g.tailBits
  let d := 2^(g.packBits+g.tailBits)
  u.pointBits = (u.shape g).bits ∧ u.consistencyRow < scalar ∧
  u.eStart % s = 0 ∧ u.qStart % s = 0 ∧ u.zStart % d = 0 ∧
  u.eStart + u.liveBlocks*g.opening.depth*2*s ≤ 2^vars ∧
  u.qStart + g.opening.depth*2*s ≤ 2^vars ∧
  u.zStart + 2^u.positionBits*u.witness.depth*u.foldDepth*d ≤ 2^vars

instance (u : Unit) (g : Layout) (vars scalar : Nat) : Decidable (u.Fits g vars scalar) := by
  unfold Unit.Fits; infer_instance

theorem registered : CompressedSchedule.rows.all (fun row => (layout row).any fun g =>
    (AkitaRecursiveSwitch.Shape.forLevel row 1).any fun s => (AkitaRecursiveRelation.rows.lookup row).any fun first =>
      decide (g.setup.Fits g s.tau0Vars (first+3) ∧ g.witness.Fits g s.tau0Vars (first+3) ∧
        (g.tailBits = 7 ∨ g.tailBits = 8) ∧ g.packBits+g.tailBits ≤ s.tau0Vars ∧ first+3 < 2^s.tau1Vars)) :=
  by decide

def supportAt (alpha : E) (s : AkitaRecursiveGroups.Support) : E :=
  (s.map fun (i,k) => (k : E) * alpha^i).sum

inductive Part where | consistencyE | openingE | quotient | packingZ

def Part.bits (g : Layout) : Part → Nat
  | .packingZ => g.packBits + g.tailBits
  | _ => g.tailBits

def Part.low (g : Layout) (axes : AkitaCoefficientPacking.Axes) (alpha : E) (t : Part) (i : Nat) : E :=
  match t with
  | .consistencyE | .quotient => alpha^i
  | .openingE => eqAt axes.tail i
  | .packingZ => eqAt axes.pack (i % 2^g.packBits) * alpha^(i / 2^g.packBits)

def extensionPlane (p : Nat) : E := if p = 0 then 1 else ⟨0,1⟩

def Unit.eIndex (u : Unit) (g : Layout) (block d plane : Nat) : Nat :=
  let perRole := 256 / 2^g.tailBits
  u.eStart / 2^g.tailBits + 2*block*g.opening.depth +
    (plane/perRole*g.opening.depth + d)*perRole + plane%perRole

def Unit.eDigits (u : Unit) (g : Layout) (atIndex : Nat → E) (block : Nat) : E :=
  sumRange g.opening.depth fun d => g.opening.weight d * sumRange 2 fun plane =>
    extensionPlane plane * atIndex (u.eIndex g block d plane)

def Unit.high (u : Unit) (g : Layout) (t : Part) (axes : AkitaCoefficientPacking.Axes)
    (alpha consistency opening : E) (supports : List AkitaRecursiveGroups.Support) (atIndex : Nat → E) : E :=
  match t with
  | .consistencyE => consistency * (supports.zipIdx.map fun (s,i) =>
      supportAt alpha s * u.eDigits g atIndex i).sum
  | .openingE => opening * sumRange u.liveBlocks fun i => eqAt axes.block i * u.eDigits g atIndex i
  | .quotient => -(consistency*(alpha^(2^g.tailBits)+1)) * sumRange g.opening.depth fun d =>
      g.opening.weight d * sumRange 2 fun plane =>
        extensionPlane plane * atIndex (u.qStart / 2^g.tailBits + 2*d + plane)
  | .packingZ => -consistency * sumRange (2^u.positionBits) fun pos => eqAt axes.position pos *
      sumRange u.witness.depth fun w => u.witness.weight w * sumRange u.foldDepth fun f =>
        g.opening.weight f * atIndex (u.zStart / 2^(g.packBits+g.tailBits) + (pos*u.witness.depth+w)*u.foldDepth+f)

def parts : List Part := [.consistencyE,.openingE,.quotient,.packingZ]

def Unit.eval (u : Unit) (g : Layout) (alpha scalar : E) (tau p point : List E) (draw : AkitaRecursiveFold.Drawn) : E :=
  let axes := (u.shape g).prepare p
  (parts.map fun t =>
    mle (point.take (t.bits g)) (t.low g axes alpha) *
      u.high g t axes alpha (eqAt tau u.consistencyRow) scalar draw.supports.toArray.toList (eqAt (point.drop (t.bits g)))).sum

theorem Unit.mle_high (u : Unit) (g : Layout) (t : Part) (axes : AkitaCoefficientPacking.Axes)
    (alpha consistency opening : E) (supports : List AkitaRecursiveGroups.Support) (point : List E) :
    mle point (fun a => u.high g t axes alpha consistency opening supports (fun i => basis point.length i a)) =
      u.high g t axes alpha consistency opening supports (eqAt point) := by
  cases t <;> simp only [Unit.high,Unit.eDigits,mle_mul_left,AkitaRecursiveCompression.mle_rangeSum,
    mle_list_sum,mle_basis]

def Unit.physicalTable (u : Unit) (g : Layout) (vars : Nat) (alpha scalar : E) (tau p : List E)
    (draw : AkitaRecursiveFold.Drawn) (a : Nat) : E :=
  let axes := (u.shape g).prepare p
  (parts.map fun t => joinTable (t.bits g) (t.low g axes alpha)
    (fun high => u.high g t axes alpha (eqAt tau u.consistencyRow) scalar draw.supports.toArray.toList
      (fun i => basis (vars - t.bits g) i high)) a).sum

theorem Unit.mle_table (u : Unit) (g : Layout) (alpha scalar : E) (tau p point : List E)
    (draw : AkitaRecursiveFold.Drawn) (fits : g.packBits+g.tailBits ≤ point.length) :
    mle point (u.physicalTable g point.length alpha scalar tau p draw) = u.eval g alpha scalar tau p point draw := by
  unfold Unit.physicalTable Unit.eval
  rw [mle_list_sum]
  apply congrArg List.sum
  apply List.map_congr_left
  intro t _
  let low := point.take (t.bits g)
  let high := point.drop (t.bits g)
  have fit : t.bits g ≤ point.length := by cases t <;> simp only [Part.bits] <;> omega
  have width : low.length = t.bits g := by simp [low,fit]
  have len : high.length = point.length - t.bits g := by simp [high]
  have split : low ++ high = point := List.take_append_drop ..
  conv_lhs => arg 1; rw [←split]
  rw [←width,mle_joinTable,width,←len,Unit.mle_high]

def weight (row : Nat × Nat) (batch : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    {shape : AkitaRecursiveSwitch.Shape} (sw : AkitaRecursiveSwitch.Checkpoint shape)
    (c : AkitaRecursiveCubic.Checkpoint) : Option E := do
  let g ← layout row
  let first ← AkitaRecursiveRelation.rows.lookup row
  let [s,w] := response.draws | none
  guard (g.setup.matches g s batch.groups.setup.point && g.witness.matches g w batch.groups.witness.point &&
    decide (shape.tau0Vars = c.point.length ∧ shape.tau1Vars = sw.tau1.point.length ∧ g.packBits+g.tailBits ≤ c.point.length))
  let scalar := eqAt sw.tau1.point (first+3)
  return g.setup.eval g sw.alpha (scalar*batch.weights.1) sw.tau1.point batch.groups.setup.point c.point s +
    g.witness.eval g sw.alpha (scalar*batch.weights.2) sw.tau1.point batch.groups.witness.point c.point w

theorem weight_mle (row : Nat × Nat) (batch : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    {shape : AkitaRecursiveSwitch.Shape} (sw : AkitaRecursiveSwitch.Checkpoint shape)
    (c : AkitaRecursiveCubic.Checkpoint) (v : E) (computed : weight row batch response sw c = some v) :
    ∃ g first s w, layout row = some g ∧ AkitaRecursiveRelation.rows.lookup row = some first ∧
      response.draws = [s,w] ∧ g.setup.matches g s batch.groups.setup.point = true ∧
      g.witness.matches g w batch.groups.witness.point = true ∧
      let scalar := eqAt sw.tau1.point (first+3)
      v = mle c.point (fun i =>
        g.setup.physicalTable g shape.tau0Vars sw.alpha (scalar*batch.weights.1) sw.tau1.point batch.groups.setup.point s i +
        g.witness.physicalTable g shape.tau0Vars sw.alpha (scalar*batch.weights.2) sw.tau1.point batch.groups.witness.point w i) := by
  obtain ⟨g,hg,ok⟩ := Option.bind_eq_some_iff.mp computed
  obtain ⟨first,hf,ok⟩ := Option.bind_eq_some_iff.mp ok
  split at ok
  next s w hs =>
    obtain ⟨_,valid,eq⟩ := Option.bind_eq_some_iff.mp ok
    have h : (g.setup.matches g s batch.groups.setup.point && g.witness.matches g w batch.groups.witness.point &&
      decide (shape.tau0Vars = c.point.length ∧ shape.tau1Vars = sw.tau1.point.length ∧ g.packBits+g.tailBits ≤ c.point.length)) = true := by
      simpa [guard,and_assoc] using valid
    simp only [Bool.and_eq_true,decide_eq_true_eq] at h
    cases eq
    exact ⟨g,first,s,w,hg,hf,hs,h.1.1,h.1.2,by dsimp only; rw [mle_add,h.2.1,Unit.mle_table _ _ _ _ _ _ _ _ h.2.2.2,
      Unit.mle_table _ _ _ _ _ _ _ _ h.2.2.2]⟩
  next => contradiction

/-- The remaining resolver checks the suffix and supplies the relation matrix at the first child's cubic point. -/
def resolve (relation : AkitaRecursiveCubic.Resolve) : AkitaRecursiveCompression.Resolve :=
  fun key row batch response sw one p mix c => do
    let packing ← weight row batch response sw.2 c
    let matrix ← relation key row batch response sw one p mix c
    return (matrix,packing)

theorem resolve_iff (relation : AkitaRecursiveCubic.Resolve) (key : CompressedTranscript.Key) (row : Nat × Nat)
    (batch : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (p : AkitaRecursiveRelation.Base) (mix : AkitaRecursiveStageTwo.Checkpoint) (c : AkitaRecursiveCubic.Checkpoint)
    (m b : E) : resolve relation key row batch response sw one p mix c = some (m,b) ↔
      relation key row batch response sw one p mix c = some m ∧ weight row batch response sw.2 c = some b := by
  simp [resolve,Option.bind_eq_some_iff,and_comm]

theorem fixed_linear (relation : AkitaRecursiveCubic.Resolve) (key : CompressedTranscript.Key) (row : Nat × Nat)
    (batch : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (p : AkitaRecursiveRelation.Base) (mix : AkitaRecursiveStageTwo.Checkpoint) (c : AkitaRecursiveCubic.Checkpoint) (v : E)
    (ok : AkitaRecursiveCompression.fixed (resolve relation) key row batch response sw one p mix c = some v) :
    ∃ matrix l r b, AkitaSetupPage.deployed 4096 = some matrix ∧ AkitaRecursiveCompression.layout row = some l ∧
      relation key row batch response sw one p mix c = some r ∧ weight row batch response sw.2 c = some b ∧
      v = r + b + mle c.point (AkitaRecursiveCompression.physicalTable l matrix sw.2.alpha sw.2.tau1.point) := by
  obtain ⟨matrix,l,r,b,hm,hl,hr,hv⟩ := AkitaRecursiveCompression.fixed_evaluation _ _ _ _ _ _ _ _ _ _ _ ok
  exact ⟨matrix,l,r,b,hm,hl,((resolve_iff ..).mp hr).1,((resolve_iff ..).mp hr).2,hv⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursivePacking
