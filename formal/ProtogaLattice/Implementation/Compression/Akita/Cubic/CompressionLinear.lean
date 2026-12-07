import ProtogaLattice.Implementation.Compression.Akita.Packing.BinaryWeight
import ProtogaLattice.Implementation.Compression.Verifier.Slice

/-!
# Linear compression term of the quotient-lift root

Akita d50f700, `compression_relation_weights.rs::{build_compression_relation_weights,
push_initial_recompositions,push_recomposition_canonical}` and `factored.rs::push_columns_canonical`.
The four source intervals below are the three outer commitment row ranges and the opening row range
of `RelationWitnessGeometry::for_level` on each registered schedule. Each of the two compression
maps uses the same public matrix from coefficient zero.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaCompressionLinear

open CompressedArgument CompressedPrefix Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1

structure Source where
  firstRow : ℕ
  count : ℕ
  dimension : ℕ
  deriving DecidableEq

def Source.width (s : Source) := s.count * s.dimension

def sources (row : ℕ × ℕ) : List Source :=
  if row = (26,27) then [⟨6,2,256⟩,⟨10,4,256⟩,⟨16,8,128⟩,⟨24,1,256⟩]
  else if row = (27,28) ∨ row = (29,30) then [⟨4,4,256⟩,⟨10,4,256⟩,⟨16,8,128⟩,⟨24,1,256⟩]
  else if row = (30,30) then [⟨4,4,256⟩,⟨10,4,256⟩,⟨16,4,256⟩,⟨20,1,256⟩]
  else [⟨2,2,256⟩,⟨6,4,256⟩,⟨12,8,128⟩,⟨20,1,256⟩]

structure Row where
  index : ℕ
  first : ℕ
  quotient : ℕ
  ringBits : ℕ
  source : Source
  deriving DecidableEq

def Row.dimension (r : Row) := 2 ^ r.ringBits
def Row.columns (r : Row) := 64 * r.source.width / r.dimension

def rows (row : ℕ × ℕ) (s : AkitaBinaryWeight.Support) (g : AkitaRingSwitch.Shape) : List Row :=
  let src := sources row
  let firstRow := g.relationRows - 9
  let first := src.zipIdx.map fun (source,i) =>
    ⟨firstRow+i,s.firstStart + 64*((src.take i).map Source.width).sum,
      s.firstEnd + i*22*64,6,source⟩
  let second := (List.range 4).map fun i =>
    ⟨firstRow+4+i,s.secondStart + i*4096,s.secondEnd + i*22*32,5,⟨firstRow+i,1,64⟩⟩
  first ++ second

/-- Each column is a degree-bounded polynomial in ascending coefficient order. -/
def column (matrix : Array Field) (alpha : E) (dimension c : ℕ) : E :=
  (List.range dimension).foldr (fun k acc => ⟨matrix[c*dimension+k]?.getD 0,0⟩ + alpha*acc) 0

def sumRange (n : ℕ) (f : ℕ → E) : E := ((List.range n).map f).sum

/-- The aligned coefficient interval used by every column, recomposition chunk and quotient digit
contributes its scalar times the shifted power polynomial on that interval. -/
theorem aligned_event (slice : Compression.Verifier.Slice) (point : List E) (alpha scalar : E)
    (exponent : ℕ) (fits : slice.Fits point.length) :
    mle point (slice.place fun i => scalar * alpha^(exponent+i)) =
      mle (point.take slice.vars) (fun i => alpha^i) * (scalar * alpha^exponent) *
        eqAt (point.drop slice.vars) (slice.offset / 2^slice.vars) := by
  rw [slice.mle_place _ point fits]
  simp only [pow_add, ← mul_assoc, mle_mul_left, Compression.Verifier.Slice.selector]
  ring

def Row.contract (r : Row) (levels basis : ℕ) (matrix : Array Field) (alpha : E)
    (tau1 : List E) (select : ℕ → E) : E :=
  let d := r.dimension
  let rowWeight := eqAt tau1 r.index
  let columns := sumRange r.columns fun c => column matrix alpha d c * select ((r.first+c*d)/d)
  let recompose := sumRange r.source.count fun j =>
    eqAt tau1 (r.source.firstRow+j) * sumRange 64 fun bit =>
      (2:E)^bit * sumRange (r.source.dimension/d) fun k =>
        alpha^(k*d) * select ((r.first+bit*r.source.width+j*r.source.dimension+k*d)/d)
  let quotient := sumRange levels fun k => (basis:E)^k * select ((r.quotient+k*d)/d)
  rowWeight*columns - recompose - rowWeight*(alpha^d+1)*quotient

def Row.evaluateGadget (r : Row) (levels basis : ℕ) (matrix : Array Field) (alpha : E) (tau1 point : List E) : E :=
  mle (point.take r.ringBits) (fun i => alpha^i) *
    r.contract levels basis matrix alpha tau1 (eqAt (point.drop r.ringBits))

def Row.evaluate (r : Row) (matrix : Array Field) (alpha : E) (tau1 point : List E) : E :=
  r.evaluateGadget 22 8 matrix alpha tau1 point

def matrixLength := 65536

def weight (row : ℕ × ℕ) (matrix : Array Field) (alpha : E) (tau1 point : List E) : Option E := do
  let s ← AkitaBinaryWeight.catalog.lookup row
  let g ← AkitaRingSwitch.shape row
  guard (matrixLength ≤ matrix.size ∧ tau1.length = g.tau1Vars ∧ point.length = g.tau0Vars)
  return ((rows row s g).map fun r => r.evaluate matrix alpha tau1 point).sum

theorem weight_iff (row : ℕ × ℕ) (matrix : Array Field) (alpha : E) (tau1 point : List E) (v : E) :
    weight row matrix alpha tau1 point = some v ↔ ∃ s g,
      AkitaBinaryWeight.catalog.lookup row = some s ∧ AkitaRingSwitch.shape row = some g ∧
      matrixLength ≤ matrix.size ∧ tau1.length = g.tau1Vars ∧ point.length = g.tau0Vars ∧
      ((rows row s g).map fun r => r.evaluate matrix alpha tau1 point).sum = v := by
  constructor
  · intro ok
    obtain ⟨s,hs,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨g,hg,ok⟩ := Option.bind_eq_some_iff.mp ok
    by_cases h : matrixLength ≤ matrix.size ∧ tau1.length = g.tau1Vars ∧ point.length = g.tau0Vars
    · exact ⟨s,g,hs,hg,h.1,h.2.1,h.2.2,by simpa [guard,h] using ok⟩
    · simp [guard,h] at ok
  · rintro ⟨s,g,hs,hg,hm,ht,hp,rfl⟩
    simp [weight,hs,hg,hm,ht,hp,guard]

theorem registered_geometry (row : ℕ × ℕ) (s : AkitaBinaryWeight.Support) (g : AkitaRingSwitch.Shape)
    (hs : AkitaBinaryWeight.catalog.lookup row = some s) (hg : AkitaRingSwitch.shape row = some g) :
    (rows row s g).length = 8 ∧ ∀ r ∈ rows row s g,
      r.columns*r.dimension ≤ matrixLength ∧ r.first % r.dimension = 0 ∧ r.quotient % r.dimension = 0 ∧
      r.first+r.columns*r.dimension ≤ g.liveCoefficients ∧ r.quotient+22*r.dimension ≤ g.liveCoefficients ∧
      r.source.dimension % r.dimension = 0 ∧ r.index < g.relationRows ∧
      r.source.firstRow+r.source.count ≤ g.relationRows := by
  have all : AkitaBinaryWeight.catalog.all (fun e => (AkitaRingSwitch.shape e.1).any fun geom =>
    decide ((rows e.1 e.2 geom).length = 8 ∧ ∀ r ∈ rows e.1 e.2 geom,
      r.columns*r.dimension ≤ matrixLength ∧ r.first % r.dimension = 0 ∧ r.quotient % r.dimension = 0 ∧
      r.first+r.columns*r.dimension ≤ geom.liveCoefficients ∧ r.quotient+22*r.dimension ≤ geom.liveCoefficients ∧
      r.source.dimension % r.dimension = 0 ∧ r.index < geom.relationRows ∧
      r.source.firstRow+r.source.count ≤ geom.relationRows)) = true := by decide
  obtain ⟨pre,post,h,_⟩ := List.lookup_eq_some_iff.mp hs
  have mem : (row,s) ∈ AkitaBinaryWeight.catalog := by rw [h]; simp
  simpa only [hg,Option.any_some, decide_eq_true_eq] using List.all_eq_true.mp all (row,s) mem

end ProtogaLattice.Exec.IVC.Lane.AkitaCompressionLinear
