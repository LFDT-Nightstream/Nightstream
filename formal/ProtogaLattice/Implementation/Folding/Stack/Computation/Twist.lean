import ProtogaLattice.Implementation.Folding.Range.Computation.Rq
import ProtogaLattice.Implementation.Folding.Stack.Nega

/-!
# The stacked step's ring twist, executable

Decision records: `paper/decisions/DR-015-merged-sumcheck.md`,
`paper/decisions/DR-022-field-ring.md` and DR-027, the stacked step's (being written). This is the
stacked step's executable side. The spec is `Implementation.Folding.Stack.Twist` (`twR`, `ctR`, `mulCoord`) with v1's twist `negaRingTwist`
(`Implementation.Folding.Stack.Nega`, whose `negaTwR` is `Foundations.Ring.Nega.Twist`'s), at `E = Fq2 q r` with the basis
`1, u`, `R_q = RqC q N` through `RqC.toRq` and its representative `negaCoeffRep`, the instance of
`Implementation.Folding.Merged.Computation.Verifier`.

* `negaTwRC c` is the twist `tw(c) = ∑_{i<N} t_i X^i` with `t_0 = c_0` and `t_i = −c_{N−i}` for
  `0 < i < N` (`negaTwRC_eq`), for which `ct(tw(c) · p) = ∑_{t<N} c_t p_t`.
* `twRC C a` is coordinate `a` of the multiplier `G_C = tw(coord_0 ∘ C) + tw(coord_1 ∘ C) u` of
  `C ∈ E^N` (`twRC_eq`).
* `ctRC y = ct(y_0) + ct(y_1) u` for `y = y_0 + y_1 u ∈ R_q ⊗ E` (`ctRC_eq`).
* `mulCoordC C y` is the product `G_C · y`, by `u^2 = r`: `(G_0 y_0 + r G_1 y_1) + (G_0 y_1 +
  G_1 y_0) u` (`mulCoordC_eq`).
-/

namespace ProtogaLattice.Exec

open Finset ProtogaLattice.Math ProtogaLattice.Protocols

variable {q r N : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

/-- DR-003's basis `bE` of `E = F_q[u]/(u^2 − r)`: `1, u`. -/
local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))

/-- The representative of `R_q` (`Protocols.negaCoeffRep`). -/
local notation "crT" => negaCoeffRep q N

/-- The ring twist of `X^N + 1` (`Protocols.negaRingTwist`). -/
local notation "rtT" => negaRingTwist q N

/-- The twist `tw(c) = ∑_{i<N} t_i X^i`, with `t_0 = c_0` and `t_i = −c_{N−i}` for `0 < i < N`. -/
def negaTwRC (c : Fin N → Fin q) : RqC q N :=
  RqC.ofFn fun i => if h : i.val = 0 then c i else -c ⟨N - i.val, by have := i.isLt; omega⟩

theorem negaTwRC_eq (c : Fin N → Fin q) :
    RqC.toRq (negaTwRC c) = negaTwR fun t => toZ (c t) := by
  rw [RqC.toRq_eq_iff, negaTwRC, RqC.zcoeff_ofFn]
  funext i
  rw [negaTwR, Nega.cf_mk_of_natDegree_lt (natDegree_negaTwist_lt (NeZero.pos N) _),
    coeff_negaTwist, ite_eq_left i.isLt, negaTwistCoeff]
  by_cases h : i.val = 0
  · rw [dite_eq_left h, ite_eq_left h, dite_eq_left (NeZero.pos N)]
    exact congrArg (fun j => toZ (c j)) (Fin.ext h)
  · rw [dite_eq_right h, ite_eq_right h, dite_eq_left (by omega), toZ_neg]

/-- Coordinate `a` of the multiplier `G_C = tw(coord_0 ∘ C) + tw(coord_1 ∘ C) u`. -/
def twRC (C : Fin N → Fq2 q r) (a : Fin 2) : RqC q N :=
  negaTwRC fun t => (C t).coord a

theorem twRC_eq (C : Fin N → Fq2 q r) (a : Fin 2) :
    RqC.toRq (twRC C a) = twR bF rtT C a := by
  simp only [twRC, negaTwRC_eq, twR, Fq2.basis_repr]
  rfl

/-- The constant term `ct(y_0) + ct(y_1) u` of `y = y_0 + y_1 u`. -/
def ctRC (y : Fin 2 → RqC q N) : Fq2 q r :=
  liftCoeff y 0

theorem ctRC_eq (y : Fin 2 → RqC q N) : ctRC y = ctR crT bF fun a => RqC.toRq (y a) := by
  rw [ctRC, ctR, ← coeff_liftE_toRq, Fin.val_zero]

/-- The product `G_C · y` for `y = y_0 + y_1 u`: `(G_0 y_0 + r G_1 y_1) + (G_0 y_1 + G_1 y_0) u`. -/
def mulCoordC (C : Fin N → Fq2 q r) (y : Fin 2 → RqC q N) (a : Fin 2) : RqC q N :=
  if a.val = 0 then twRC C 0 * y 0 + RqC.scale (Fin.ofNat q r) (twRC C 1 * y 1)
  else twRC C 0 * y 1 + twRC C 1 * y 0

theorem mulCoordC_eq (C : Fin N → Fq2 q r) (y : Fin 2 → RqC q N) :
    (fun a => RqC.toRq (mulCoordC C y a)) = mulCoord bF rtT C fun b => RqC.toRq (y b) := by
  have h00 : (bF 0 * bF 0 : Fq2 q r) = bF 0 := by rw [Fq2.basis_zero, one_mul]
  have h01 : (bF 0 * bF 1 : Fq2 q r) = bF 1 := by rw [Fq2.basis_zero, one_mul]
  have h10 : (bF 1 * bF 0 : Fq2 q r) = bF 1 := by rw [Fq2.basis_zero, mul_one]
  have h11 : (bF 1 * bF 1 : Fq2 q r) = (r : ZMod q) • bF 0 := by
    rw [Fq2.basis_one, Fq2.basis_zero, Algebra.smul_def, mul_one, Fq2.algebraMap_eq, Fq2.mul_def]
    refine Fq2.ext' (toZ_injective ?_) (toZ_injective ?_)
    · show toZ (0 * 0 + Fin.ofNat q r * (1 * 1)) = toZ (ofZ (r : ZMod q))
      rw [toZ_ofZ, toZ_add, toZ_mul, toZ_mul, toZ_mul, toZ_zero, toZ_one, toZ_ofNat]
      ring
    · show toZ (0 * 1 + 1 * 0) = toZ 0
      rw [toZ_add, toZ_mul, toZ_mul, toZ_zero, toZ_one]
      ring
  funext a
  simp only [mulCoord, Fin.sum_univ_two, h00, h01, h10, h11, map_smul, Module.Basis.repr_self,
    Finsupp.smul_apply, ← twRC_eq]
  fin_cases a
  · simp only [mulCoordC, Fin.zero_eta, Fin.isValue, ite_true, RqC.toRq_add, RqC.toRq_mul,
      RqC.toRq_scale, toZ_ofNat, Finsupp.single_apply]
    simp
  · simp only [mulCoordC, Fin.mk_one, Fin.isValue, one_ne_zero, ite_false, RqC.toRq_add,
      RqC.toRq_mul, Finsupp.single_apply]
    simp

end ProtogaLattice.Exec
