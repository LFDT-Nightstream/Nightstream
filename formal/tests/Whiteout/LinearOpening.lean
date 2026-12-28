import tests.Whiteout.Sigma
import tests.Whiteout.ResidualLabels

/-! # A shared opening of the pads and witness table -/

namespace Whiteout.LinearOpening
open ProtogaLattice.Compression.Lib

noncomputable section

variable {K V T : Type} [Field K] [AddCommGroup V] [Module K V] [AddCommGroup T] [Module K T]

structure View (K V T : Type) [Field K] [AddCommGroup V] [Module K V]
    [AddCommGroup T] [Module K T] where
  matrix : V →ₗ[K] T
  target : T
  pads : V →ₗ[K] Slots K
  table : V →ₗ[K] (ℕ → K)
  blind : V →ₗ[K] K

structure Query (K : Type) where
  rows : Residual.Relation K
  point : Fin 22 → K
  masked : K

def evaluation (point : Fin 22 → K) : (ℕ → K) →ₗ[K] K where
  toFun := mle (List.ofFn point)
  map_add' := mle_add _
  map_smul' := mle_mul_left _

variable (a : View K V T) (q : Query K) (labels : ℕ → K)

def system : Sigma.Relation K V (T × K) :=
  let endpoint := ((evaluation q.point).comp a.table) + (LinearMap.proj 358).comp a.pads
  let lift := (LinearMap.id : K →ₗ[K] K).prodMap a.pads
  ⟨a.matrix.prod endpoint, (a.target, q.masked), a.blind,
    (Residual.aggregate q.rows labels).compl₁₂ lift lift, (· = 0)⟩

theorem valid_iff (s : V) :
    Sigma.Valid (system a q labels) s ↔
    a.matrix s = a.target ∧ q.masked - a.pads s 358 = mle (List.ofFn q.point) (a.table s) ∧
      Residual.aggregate q.rows labels (1,a.pads s) (1,a.pads s) = 0 := by
  change ((a.matrix s, mle (List.ofFn q.point) (a.table s) + a.pads s 358) =
    (a.target, q.masked) ∧ _) ↔ _
  rw [Prod.mk.injEq, and_assoc, sub_eq_iff_eq_add, eq_comm (a := q.masked)]
  rfl

def Opened [DecidableEq K] (s : V) :=
  a.matrix s = a.target ∧ q.rows.check (a.pads s) = true ∧
    q.masked - a.pads s 358 = mle (List.ofFn q.point) (a.table s)

theorem valid_of_opened [DecidableEq K] {s : V} (ok : Opened a q s) :
    Sigma.Valid (system a q labels) s := by
  refine (valid_iff ..).mpr ⟨ok.1, ok.2.2, ?_⟩
  rw [Residual.aggregate_apply]
  have all := (Residual.forms_iff ..).mpr ok.2.1
  apply Finset.sum_eq_zero
  intro i _
  rw [Residual.value, all _ (List.get_mem ..), mul_zero]

theorem opened_of_valid [DecidableEq K] {s : V} (h : Sigma.Valid (system a q labels) s)
    (good : ¬Residual.cancelled q.rows (a.pads s) labels) : Opened a q s := by
  obtain ⟨bound, last, zero⟩ := (valid_iff ..).mp h
  exact ⟨bound, (Residual.forms_iff ..).mp (Residual.vanish _ _ _ good zero), last⟩

variable (b : Sigma.Bounds K V)

structure Fork where
  first : Sigma.First K (T × K)
  c : K
  d : K
  e : K
  x : V
  y : V
  z : V
  firstOK : Sigma.Accepted (system a q labels) b first c x
  secondOK : Sigma.Accepted (system a q labels) b first d y
  thirdOK : Sigma.Accepted (system a q labels) b first e z
  cd : c ≠ d
  ce : c ≠ e
  de : d ≠ e

def Fork.recover (f : Fork a q labels b) := (f.c-f.d)⁻¹ • (f.x-f.y)

theorem extracted [DecidableEq K] (f : Fork a q labels b)
    (binding : Sigma.Binding (system a q labels) b)
    (good : ¬Residual.cancelled q.rows (a.pads (f.recover a q labels b)) labels) :
    Opened a q (f.recover a q labels b) ∧
      b.size ((f.c-f.d) • f.recover a q labels b) ≤ 2 * b.H := by
  have cd := sub_ne_zero.mpr f.cd
  obtain ⟨s, valid, _, diff, small⟩ := Sigma.extract _ _ f.firstOK f.secondOK f.thirdOK
    (isUnit_iff_ne_zero.mpr cd) (isUnit_iff_ne_zero.mpr (sub_ne_zero.mpr f.ce))
    (isUnit_iff_ne_zero.mpr (sub_ne_zero.mpr f.de)) binding
  have same : f.recover a q labels b = s := by
    rw [Fork.recover, ← diff, inv_smul_smul₀ cd]
  rw [same] at good ⊢
  exact ⟨opened_of_valid a q labels valid good, small⟩

end
end Whiteout.LinearOpening
