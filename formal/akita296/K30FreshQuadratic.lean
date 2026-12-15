import K30FreshReadings

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Math
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Polynomial

namespace Arithmetic

private def rows (g : Grid) : PCS.Rows Width where
  polynomials i := Lagrange.interpolate Finset.univ node (g i)
  small i := by
    by_cases hz : Lagrange.interpolate Finset.univ node (g i) = 0
    · rw [hz, natDegree_zero]
      decide
    apply (natDegree_lt_iff_degree_lt hz).mpr
    simpa only [Finset.card_univ, Fintype.card_fin] using
      Lagrange.degree_interpolate_lt (s := Finset.univ) (g i) node.injective.injOn

private theorem grid_rows (g : Grid) : (rows g).grid = g := by
  funext i j
  change (Lagrange.interpolate Finset.univ node (g i)).eval (node j) = g i j
  exact Lagrange.eval_interpolate_at_node (g i) node.injective.injOn (Finset.mem_univ j)

private theorem rows_grid (w : PCS.Rows Width) : rows w.grid = w := by
  have h : w.polynomials = (rows w.grid).polynomials := by
    funext i
    refine Lagrange.eq_interpolate_of_eval_eq (w.grid i) node.injective.injOn ?_ (fun _ _ => rfl)
    rw [Finset.card_univ, Fintype.card_fin]
    exact degree_le_natDegree.trans_lt (WithBot.coe_lt_coe.mpr (w.small i))
  have ext : ∀ a b : PCS.Rows Width, a.polynomials = b.polynomials → a = b := by
    rintro ⟨a, ha⟩ ⟨b, hb⟩ e
    cases e
    rfl
  exact ext _ _ h.symm

private def positions : Fin (2 ^ 24) × Fin 2 ≃ Fin Height × Fin Width :=
  finProdFinEquiv.trans (@finProdFinEquiv Height Width).symm

variable {K : Type} [Field K] {m : ℕ}

private theorem fit_lt {n : ℕ} (samples : Fin (n + 1) ↪ K) (y : Fin (n + 1) → K) :
    (Curve.fit samples y).degree < ↑(n + 1 : ℕ) := by
  simpa only [Curve.fit, Finset.card_univ, Fintype.card_fin] using
    Lagrange.degree_interpolate_lt (s := Finset.univ) y samples.injective.injOn

private def padded (fits : 32 * m + 1 ≤ 2 ^ 24) (samples : Fin (32 * m + 1) ↪ K)
    (y : Curve.Hint K m) : degreeLT K (2 ^ 24) :=
  ⟨Curve.fit samples y, mem_degreeLT.mpr
    ((fit_lt samples y).trans_le (WithBot.coe_le_coe.mpr fits))⟩

variable [Algebra F K] (coords : K ≃ₗ[F] (Fin 2 → F))

private def unpack : Grid ≃ₗ[F] degreeLT K (2 ^ 24) :=
  (LinearEquiv.curry F F (Fin Height) (Fin Width)).symm ≪≫ₗ
    LinearEquiv.funCongrLeft F F positions ≪≫ₗ
    LinearEquiv.curry F F (Fin (2 ^ 24)) (Fin 2) ≪≫ₗ
    LinearEquiv.piCongrRight (fun _ => coords.symm) ≪≫ₗ
    ((degreeLTEquiv K (2 ^ 24)).restrictScalars F).symm

private def readAt (x : K) : Grid →ₗ[F] K :=
  (((leval x).comp (degreeLT K (2 ^ 24)).subtype).restrictScalars F).comp
    (unpack coords).toLinearMap

private def lane : K →ₗ[F] R :=
  (Nega.cf F 64).symm.toLinearMap.comp (LinearMap.pi fun i : Fin 64 =>
    if h : i.val < 2 then (LinearMap.proj (⟨i.val, h⟩ : Fin 2)).comp coords.toLinearMap else 0)

private theorem lane_injective : Function.Injective (lane coords) := by
  intro a b h
  apply coords.injective
  funext i
  have e := congrFun (congrArg (Nega.cf F 64) h) (i.castLE (by decide : 2 ≤ 64))
  simpa only [lane, LinearMap.comp_apply, LinearEquiv.coe_coe,
    LinearEquiv.apply_symm_apply, LinearMap.pi_apply, Fin.val_castLE, dite_eq_left i.isLt,
    LinearMap.proj_apply] using e

private def packedVector : (Fin 17 → K) →ₗ[F] Image :=
  LinearMap.pi fun i => (lane coords).comp (LinearMap.proj i)

private def packedScalar : K →ₗ[F] Image :=
  LinearMap.pi fun _ => lane coords

private theorem packedScalar_injective : Function.Injective (packedScalar coords) :=
  fun _ _ h => lane_injective coords (congrFun h 0)

private theorem readAt_eq (g : Grid) (x : K) :
    readAt coords x g = (unpack coords g).val.eval x := by
  simp only [readAt, LinearMap.comp_apply, LinearEquiv.coe_coe, LinearMap.restrictScalars_apply,
    Submodule.subtype_apply, leval_apply]

private theorem read_rows (p : degreeLT K (2 ^ 24)) (x : K) :
    readAt coords x (rows ((unpack coords).symm p)).grid = p.val.eval x := by
  rw [grid_rows, readAt_eq, LinearEquiv.apply_symm_apply]

private theorem sparse (w v : PCS.Rows Width) (hne : w ≠ v) (xs : Finset K)
    (same : ∀ x ∈ xs, readAt coords x w.grid = readAt coords x v.grid) :
    xs.card < 2 ^ 24 := by
  by_contra! large
  apply hne
  have eq : unpack coords w.grid = unpack coords v.grid := by
    apply Subtype.ext
    apply eq_of_degrees_lt_of_eval_finset_eq xs
    · exact (mem_degreeLT.mp (unpack coords w.grid).property).trans_le (WithBot.coe_le_coe.mpr large)
    · exact (mem_degreeLT.mp (unpack coords v.grid).property).trans_le (WithBot.coe_le_coe.mpr large)
    · simpa only [readAt_eq] using same
  exact Function.LeftInverse.injective rows_grid ((unpack coords).injective eq)

def quadraticReadings (fits : 32 * m + 1 ≤ 2 ^ 24)
    (nodes : Fin 17 ↪ K) (samples : Fin (32 * m + 1) ↪ K) : Readings K m nodes samples where
  table y := rows ((unpack coords).symm (padded fits samples y))
  fixed := (packedVector coords).comp (LinearMap.pi fun i => readAt coords (nodes i))
  single x := (packedScalar coords).comp (readAt coords x)
  vector := packedVector coords
  scalar := packedScalar coords
  vector_injective := by
    intro a b h
    funext i
    exact lane_injective coords (congrFun h i)
  scalar_injective := packedScalar_injective coords
  fixed_eq y := by
    rw [LinearMap.comp_apply]
    apply congrArg (packedVector coords)
    funext i
    rw [LinearMap.pi_apply, read_rows]
    rfl
  single_eq y x := by
    rw [LinearMap.comp_apply, read_rows]
    rfl
  sparse w y hne xs same :=
    sparse coords w _ hne xs fun x hx => packedScalar_injective coords (same x hx)

local notation "E" => Fq2 Memory.fieldModulus 2
local instance : Algebra F E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)

def v1Readings (fits : 32 * m + 1 ≤ 2 ^ 24) (nodes : Fin 17 ↪ E)
    (samples : Fin (32 * m + 1) ↪ E) : Readings E m nodes samples :=
  quadraticReadings Fq2.coordEquiv fits nodes samples

end Arithmetic
end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.quadraticReadings
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.v1Readings
