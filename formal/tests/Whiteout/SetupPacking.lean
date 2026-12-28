import tests.Whiteout.SetupLayout

/-! # Packing and compression on the 128-coefficient opening ring -/

namespace Whiteout.SetupPacking
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SetupLayout `Whiteout.SetupLayout
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open AkitaRecursivePacking AkitaSetupQuery
open AkitaCompressionLinear (sumRange)
open AkitaRecursiveCompression (mle_rangeSum mle_rowTable rowTable)
open CompressedPrefix (Field)

private def unit (g : Shape) : AkitaRecursivePacking.Unit :=
  ⟨eStart g,0,qStart g,0,0,Shape.positionBits g,Shape.blocks g,Shape.witness g,Shape.depth g⟩

private def layout (g : Shape) : AkitaRecursivePacking.Layout :=
  ⟨Shape.ringBits g-Shape.tailBits g,Shape.tailBits g,⟨22,3⟩,unit g,unit g⟩

private theorem packing_size (i : Fin 3) :
    let g := shape i
    ((unit g).shape (layout g)).bits = priorArity i ∧
    (compressors g).all (fun r => decide (r.dimension * r.columns ≤ 1639680 ∧
      r.index < scalar g ∧ r.first + r.dimension * r.columns ≤ live g ∧
      r.quotient + 22 * r.dimension ≤ live g)) = true := by
  fin_cases i <;> decide

-- akita-params/src/witness.rs::e_coefficient_index and projected_coefficient_index.
private def digits (g : Shape) (select : ℕ → E) (block : ℕ) :=
  let n := 128 / subring g
  sumRange 22 fun d => (8:E)^d * sumRange 2 fun plane =>
    extensionPlane plane * select (eStart g / subring g + 44*block +
      (plane/n*22+d)*n + plane%n)

private def factor (g : Shape) (t : Part) (axes : AkitaCoefficientPacking.Axes)
    (alpha consistency value : E) (cs : List AkitaRecursiveGroups.Support) (atIndex : ℕ → E) :=
  match t with
  | .consistencyE => consistency * (cs.zipIdx.map fun (s,i) =>
      supportAt alpha s * digits g atIndex i).sum
  | .openingE => value * sumRange (Shape.blocks g) fun i => eqAt axes.block i * digits g atIndex i
  | .quotient | .packingZ =>
    (unit g).high (layout g) t axes alpha consistency value cs atIndex

private theorem mle_factor (g : Shape) (t : Part) (axes : AkitaCoefficientPacking.Axes)
    (alpha consistency value : E) (cs : List AkitaRecursiveGroups.Support) (point : List E) :
    mle point (fun j => factor g t axes alpha consistency value cs (fun i => basis point.length i j)) =
      factor g t axes alpha consistency value cs (eqAt point) := by
  cases t
  · simp only [factor,digits,mle_mul_left,mle_rangeSum,mle_list_sum,mle_basis]
  · simp only [factor,digits,mle_mul_left,mle_rangeSum,mle_basis]
  · exact AkitaRecursivePacking.Unit.mle_high (unit g) (layout g) .quotient axes alpha consistency value cs point
  · exact AkitaRecursivePacking.Unit.mle_high (unit g) (layout g) .packingZ axes alpha consistency value cs point

-- akita-verifier/src/coefficient_packing_relation/compact.rs::evaluate_stage2_at_point.
private def packing (g : Shape) (a : E) (tau p point : List E) (d : AkitaRecursiveFold.Drawn) :=
  let axes := ((unit g).shape (layout g)).prepare p
  (parts.map fun t =>
    mle (point.take (t.bits (layout g))) (t.low (layout g) axes a) *
      factor g t axes a (eqAt tau 0) (eqAt tau (scalar g)) d.supports.toList
        (eqAt (point.drop (t.bits (layout g))))).sum

private def packedTable (g : Shape) (a : E) (tau p : List E) (d : AkitaRecursiveFold.Drawn)
    (vars j : ℕ) :=
  let axes := ((unit g).shape (layout g)).prepare p
  (parts.map fun t =>
    joinTable (t.bits (layout g)) (t.low (layout g) axes a)
      (fun addr => factor g t axes a (eqAt tau 0) (eqAt tau (scalar g)) d.supports.toList
        (fun i => basis (vars-t.bits (layout g)) i addr)) j).sum

private theorem packing_eq (g : Shape) (a : E) (tau p point : List E) (d : AkitaRecursiveFold.Drawn)
    (fits : Shape.tailBits g ≤ Shape.ringBits g) (bound : Shape.ringBits g ≤ point.length) :
    packing g a tau p point d = mle point (packedTable g a tau p d point.length) := by
  unfold packing packedTable
  rw [mle_list_sum]
  apply congrArg List.sum
  apply List.map_congr_left
  intro t _
  let low := point.take (t.bits (layout g))
  let high := point.drop (t.bits (layout g))
  have fit : t.bits (layout g) ≤ point.length := by cases t <;> simp only [Part.bits,layout] <;> omega
  have width : low.length = t.bits (layout g) := by simp [low,fit]
  have len : high.length = point.length - t.bits (layout g) := by simp [high]
  have split : low ++ high = point := List.take_append_drop ..
  conv_rhs => arg 1; rw [← split]
  rw [←width,mle_joinTable,width,←len,mle_factor]

private def compression (g : Shape) (m : Array Field) (a : E) (tau point : List E) :=
  ((compressors g).map fun r => r.evaluate m a tau point).sum

private def compressionTable (g : Shape) (m : Array Field) (a : E) (tau : List E) (vars j : ℕ) :=
  ((compressors g).map fun r => rowTable r vars 22 8 m a tau j).sum

private theorem compression_eq (g : Shape) (m : Array Field) (a : E) (tau point : List E)
    (bound : 6 ≤ point.length) :
    compression g m a tau point = mle point (compressionTable g m a tau point.length) := by
  unfold compression compressionTable
  rw [mle_list_sum]
  apply congrArg List.sum
  apply List.map_congr_left
  intro r hr
  refine (mle_rowTable r 22 8 m a tau point ?_).symm
  exact le_trans (compression_width g r hr) bound

end Whiteout.SetupPacking
