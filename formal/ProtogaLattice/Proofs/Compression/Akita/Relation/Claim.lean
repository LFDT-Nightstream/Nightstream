import ProtogaLattice.Implementation.Compression.Akita.Relation.Images
import ProtogaLattice.Proofs.Compression.Akita.Relation.Density

/-!
# The scalar of the registered Akita root relation

Akita d50f700, `layout/relation_rows.rs::for_each_row_run` and
`proof/relation.rs::relation_claim_from_compressed_rhs_extension`.
Only the four final compression rows carry public coefficients. Within each row,
coefficient zero multiplies one. The first coordinate of tau1 indexes the low row bit.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRelationClaim

open CompressedArgument CompressedProfile AkitaRelationImages
attribute [local instance] Circuit.fact_nonSquare_v1

def groupRows (p : Profile) : ℕ := 1 + p.inner.rank + p.outer.rank * p.geometry.slices

def start (w v : Profile) : ℕ := groupRows v + groupRows key30 + groupRows w + 1 + 4

def imageRow (xs : Images) : Fin 4 → Fin 32 → CompressedPrefix.Field :=
  ![xs.inverse,xs.key,xs.witness,xs.opening]

def table (first : ℕ) (xs : Images) (j k : ℕ) : E :=
  if inside : first ≤ j ∧ j < first + 4 ∧ k < 32 then
    ⟨imageRow xs ⟨j-first, by omega⟩ ⟨k,inside.2.2⟩,0⟩
  else 0

theorem table_at (first : ℕ) (xs : Images) (i : Fin 4) (k : Fin 32) :
    table first xs (first + i.val) k.val = ⟨imageRow xs i k,0⟩ := by
  have := i.isLt
  simp [table,k.isLt,show first + i.val < first + 4 by omega]

theorem table_rhs (first zeros : ℕ) (xs : Images) :
    xs.rhs zeros = List.replicate zeros 0 ++ (List.finRange 4).flatMap fun i =>
      List.ofFn fun k : Fin 32 => (table first xs (first+i.val) k.val).re := by
  simp only [table_at]
  simp [Images.rhs,List.finRange_succ,imageRow]

theorem table_zero (first : ℕ) (xs : Images) (j k : ℕ)
    (outside : j < first ∨ first + 4 ≤ j ∨ 32 ≤ k) : table first xs j k = 0 := by
  unfold table
  split
  · omega
  · rfl

theorem image_difference (xs ys : Images) (diff : xs ≠ ys) :
    ∃ i : Fin 4, ∃ k : Fin 32, imageRow xs i k ≠ imageRow ys i k := by
  by_contra! equal
  apply diff
  obtain ⟨v,k,w,d⟩ := xs
  obtain ⟨v',k',w',d'⟩ := ys
  have hv : v = v' := funext (equal 0)
  have hk : k = k' := funext (equal 1)
  have hw : w = w' := funext (equal 2)
  have hd : d = d' := funext (equal 3)
  congr

theorem table_difference (first vars : ℕ) (fits : first + 4 ≤ 2^vars)
    (xs ys : Images) (diff : xs ≠ ys) :
    ∃ j < 2^vars, ∃ k < 32, table first xs j k ≠ table first ys j k := by
  obtain ⟨i,k,ne⟩ := image_difference xs ys diff
  refine ⟨first + i.val, by have := i.isLt; omega, k.val, k.isLt, ?_⟩
  rw [table_at,table_at]
  exact fun h => ne (congrArg (·.re) h)

def evaluate (first : ℕ) (xs : Images) (alpha : E) (tau1 : List E) : E :=
  AkitaRelationDensity.scalar 32 (table first xs) alpha tau1

theorem weighted (first : ℕ) (xs : Images) (alpha : E) (tau1 : List E) :
    evaluate first xs alpha tau1 = ∑ j ∈ Finset.range (2^tau1.length),
      Compression.Lib.eqAt tau1 j * (∑ k ∈ Finset.range 32, table first xs j k * alpha^k) := by
  simp only [evaluate, AkitaRelationDensity.scalar, Compression.Lib.mle_eq_cubeSum,
    Compression.Lib.cubeSum_eq_sum_range, Compression.Algebra.value]

theorem registered_rows (row : ℕ × ℕ) (w v : Profile) (registered : catalog.lookup row = some (w,v)) :
    start w v = (if row ∈ [(26,27),(27,28),(29,30)] then 29 else 25) := by
  have all : catalog.all (fun e => start e.2.1 e.2.2 ==
    if e.1 ∈ [(26,27),(27,28),(29,30)] then 29 else 25) = true := by decide
  obtain ⟨pre,post,eq,_⟩ := List.lookup_eq_some_iff.mp registered
  have mem : (row,w,v) ∈ catalog := by rw [eq]; exact List.mem_append_right _ (List.mem_cons_self ..)
  exact beq_iff_eq.mp (List.all_eq_true.mp all (row,w,v) mem)

end ProtogaLattice.Exec.IVC.Lane.AkitaRelationClaim
