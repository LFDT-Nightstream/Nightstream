import ProtogaLattice.Implementation.Transcript.FiatShamir.Rounds
import ProtogaLattice.Implementation.CCS.Computation.Prover
import ProtogaLattice.Implementation.Folding.SlackFold.Computation.Basic
import ProtogaLattice.Foundations.Polynomials.Computation.Tabulate
import ProtogaLattice.Proofs.Folding.Merged.Count
import ProtogaLattice.Proofs.Folding.Merged.Fold
import ProtogaLattice.Proofs.Folding.Merged.Extractor
import ProtogaLattice.Proofs.Folding.Stack.Reads

/-!
# DR-015's merged verifier, executable: the final check by its closed forms

Decision record: `paper/decisions/DR-015-merged-sumcheck.md`, section 2 items 3 to 5. The spec is
`Spec.Folding.Merged.FrontEnd` (`mergedAcceptsL`, `mergedFinalL`), `Proofs.Folding.Merged.Batch` (`vAccL`,
`kVecL`, `eCoord`) and `Proofs.Folding.Stack.Reads` (`accWt`), at `E = Fq2 q r` with the basis `1, u`,
`R_q = RqC q μ` through `RqC.toRq`, its representative `negaCoeffRep` and constant-term identity
`negaCtTwist`, and a layout `idx` of `M ≥ 2μ` coefficient slots. Each definition below with the
suffix `L` is for any linear accumulator equation `L = (r, ω, c_0, u)` (`AccLin`). DR-015's
accumulator `(cm, r, Y, β, e, u)` is the case `L = toLin`: each of its definitions is its `L`
version there (`vAccC_eq_lin`, `kTildeC_eq_lin`, `mergedFinalC_eq_lin`, `mergedHolds_eq_lin`), and
each of its theorems follows from its `L` version.

* `toRqAcc` reads an executable accumulator over `RqC q μ` as one over `R_q`, and `toRqLin` an
  executable `AccLin`; reading commutes with `toLin` (`toRqLin_toLin`).
* `ctAtC x p` is `ct(ê(x) · p)` for `p ∈ R_q` (`ctAtC_eq`), and `vAccLC` is
  `v_acc = ct(ê(β_lo) · c_0)` (`vAccLC_eq`); DR-015's `vAccC` takes `c_0 = e + ∑_i pow_i(β) Y_i`
  (`vAccC_eq`).
* `kTildeLC c` is `K̃(x) = ct(ê(β_lo) · c · a(x))` for a weight `c`, where `eqLoEltC x b` is
  coordinate `b` of `a(x)`, the element with coefficient `k` equal to `eq(idx⁻¹(k), x)`
  (`kTildeLC_eq`, by `eval_mle_kVecL`); DR-015's `kTildeC` takes `c = pow_i(β)` (`kTildeC_eq`).
* `eTildeC` is `ẽ_0(x) = (eq(r, x) + eq(r̄, x))/2` and `ẽ_1(x) = (eq(r, x) − eq(r̄, x))/(2u)`, with
  the conjugate `r̄` (`eTildeC_eq`, by `eval_mle_eCoord_zero` and `_one` with `Fq2.conjAlgHom`).
* `mergedFinalLC` is the verifier's final value; `mergedFinalLC_eq`: it is `mergedFinalL`
  (`mergedFinalC_eq` for DR-015's `mergedFinalC`). `accWtC` is the accumulator's weights
  `μ_l = ∑_a K̃_{2l+a}(r'_lo) ẽ_a(r'_hi)`; `accWtC_eq`: it is `accWt`.
* The rounds. A message is a round polynomial's coefficients other than the linear one, the
  constant first, as a list; `roundPoly` recovers the polynomial from it and the round's claim, and
  `roundClaim` runs the claims from the claimed sum `c₀`. On nonempty
  messages the recovered polynomials pass `RoundChecksAt` with the messages' lengths as the degree
  bounds (`roundChecksAt_roundPolys`), so the verifier checks the final value only
  (`mergedHoldsL`). `mergedHoldsL_iff`: it accepts exactly when `mergedAcceptsL` does on the
  recovered polynomials (`mergedHolds_iff` for DR-015's `mergedHolds` and `mergedAccepts`).
  `toPoly_roundPolys`: on the messages of polynomials that pass the round checks, the recovered
  polynomials are those polynomials.
-/

namespace ProtogaLattice.Exec

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols

variable {q r μ M : ℕ}

/-! ## Round messages as lists -/

section Rounds

variable [NeZero q]

/-- The claims from the claimed sum `c₀`: `c₀` before the first round, then each recovered round
polynomial at its challenge. -/
def roundClaim {ℓ : ℕ} (ms : Fin ℓ → List (Fq2 q r)) (ρ : Fin ℓ → Fq2 q r) (c₀ : Fq2 q r) :
    (i : ℕ) → i ≤ ℓ → Fq2 q r
  | 0, _ => c₀
  | i + 1, h =>
    (roundPoly (ms ⟨i, h⟩) (roundClaim ms ρ c₀ i (Nat.le_of_succ_le h))).eval (ρ ⟨i, h⟩)

/-- The round polynomials recovered from the messages `ms` at the challenges `ρ`, from the claimed
sum `c₀`. -/
def roundPolys {ℓ : ℕ} (ms : Fin ℓ → List (Fq2 q r)) (ρ : Fin ℓ → Fq2 q r) (c₀ : Fq2 q r) :
    Fin ℓ → UPoly (Fq2 q r) :=
  fun i => roundPoly (ms i) (roundClaim ms ρ c₀ i i.isLt.le)

variable [Fact q.Prime] [Fact (NonSquare q r)]

/-- A recovered round polynomial sums to its claim over `{0, 1}`. -/
theorem eval_zero_add_eval_one_roundPoly {ms : List (Fq2 q r)} (h : ms ≠ []) (c : Fq2 q r) :
    (roundPoly ms c).eval 0 + (roundPoly ms c).eval 1 = c := by
  obtain ⟨c₀, rest, rfl⟩ := List.exists_cons_of_ne_nil h
  simp only [roundPoly, UPoly.eval, List.foldr_cons, zero_mul, add_zero, one_mul]
  ring

/-- A recovered round polynomial has degree at most the message's length. -/
theorem natDegree_roundPoly (ms : List (Fq2 q r)) (c : Fq2 q r) :
    (roundPoly ms c).toPoly.natDegree ≤ ms.length := by
  rw [Polynomial.natDegree_le_iff_coeff_eq_zero]
  intro n hn
  rw [UPoly.coeff_toPoly, UPoly.coeff]
  refine List.getD_eq_default _ _ ?_
  cases ms with
  | nil => simp [roundPoly]
  | cons c₀ rest =>
    simp only [roundPoly, List.length_cons] at hn ⊢
    omega

theorem claims_roundPolys {ℓ : ℕ} (ms : Fin ℓ → List (Fq2 q r)) (ρ : Fin ℓ → Fq2 q r)
    (c₀ : Fq2 q r) :
    ∀ (i : ℕ) (hi : i ≤ ℓ), claims c₀ (fun j => (roundPolys ms ρ c₀ j).toPoly) ρ ⟨i, by omega⟩ =
      roundClaim ms ρ c₀ i hi
  | 0, _ => rfl
  | i + 1, hi => by
    show claims c₀ (fun j => (roundPolys ms ρ c₀ j).toPoly) ρ (Fin.succ ⟨i, hi⟩) = _
    rw [claims, Fin.cons_succ, UPoly.eval_toPoly]
    rfl

/-- The recovered round polynomials pass the round checks for the claimed sum `c₀`, with each
message's length as its round's degree bound. -/
theorem roundChecksAt_roundPolys {ℓ : ℕ} {D : Fin ℓ → ℕ} {ms : Fin ℓ → List (Fq2 q r)}
    (hms : ∀ i, (ms i).length = D i ∧ 0 < D i) (ρ : Fin ℓ → Fq2 q r) (c₀ : Fq2 q r) :
    RoundChecksAt D c₀ (fun i => (roundPolys ms ρ c₀ i).toPoly) ρ := by
  intro i
  have hne : ms i ≠ [] := fun h => by
    have := hms i
    rw [h, List.length_nil] at this
    omega
  refine ⟨(hms i).1 ▸ natDegree_roundPoly _ _, ?_⟩
  rw [UPoly.eval_toPoly, UPoly.eval_toPoly, roundPolys, eval_zero_add_eval_one_roundPoly hne,
    show i.castSucc = ⟨i, by omega⟩ from rfl, claims_roundPolys ms ρ c₀ i i.isLt.le]

theorem reducedClaim_roundPolys {ℓ : ℕ} (ms : Fin ℓ → List (Fq2 q r)) (ρ : Fin ℓ → Fq2 q r)
    (c₀ : Fq2 q r) :
    reducedClaim c₀ (fun i => (roundPolys ms ρ c₀ i).toPoly) ρ = roundClaim ms ρ c₀ ℓ le_rfl :=
  claims_roundPolys ms ρ c₀ ℓ le_rfl

theorem roundClaim_compress {ℓ : ℕ} {K : Fin ℓ → ℕ} (hK : ∀ i, 1 ≤ K i)
    {g : Fin ℓ → UPoly (Fq2 q r)} {ρ : Fin ℓ → Fq2 q r} {c₀ : Fq2 q r}
    (h : RoundChecksAt K c₀ (fun i => (g i).toPoly) ρ) :
    ∀ (i : ℕ) (hi : i ≤ ℓ), roundClaim (fun j => List.ofFn (compress (K j) (g j))) ρ c₀ i hi =
      claims c₀ (fun j => (g j).toPoly) ρ ⟨i, by omega⟩
  | 0, _ => rfl
  | i + 1, hi => by
    have hc := h ⟨i, hi⟩
    rw [UPoly.eval_toPoly, UPoly.eval_toPoly,
      show (⟨i, hi⟩ : Fin ℓ).castSucc = ⟨i, by omega⟩ from rfl] at hc
    rw [roundClaim, roundClaim_compress hK h i (Nat.le_of_succ_le hi),
      ← UPoly.eval_toPoly, toPoly_roundPoly_compress (hK _) _ _ hc.1 hc.2]
    show _ = claims c₀ (fun j => (g j).toPoly) ρ (Fin.succ ⟨i, hi⟩)
    rw [claims, Fin.cons_succ]

/-- On the messages of round polynomials that pass the round checks with the bounds `K i ≥ 1`,
the recovered polynomials are those polynomials. -/
theorem toPoly_roundPolys {ℓ : ℕ} {K : Fin ℓ → ℕ} (hK : ∀ i, 1 ≤ K i)
    {g : Fin ℓ → UPoly (Fq2 q r)} {ρ : Fin ℓ → Fq2 q r} {c₀ : Fq2 q r}
    (h : RoundChecksAt K c₀ (fun i => (g i).toPoly) ρ) (i : Fin ℓ) :
    (roundPolys (fun j => List.ofFn (compress (K j) (g j))) ρ c₀ i).toPoly = (g i).toPoly := by
  have hc := h i
  rw [UPoly.eval_toPoly, UPoly.eval_toPoly] at hc
  rw [roundPolys, roundClaim_compress hK h i i.isLt.le]
  exact toPoly_roundPoly_compress (hK i) _ _ hc.1 hc.2

end Rounds

/-! ## The closed forms -/

variable [Fact q.Prime] [Fact (NonSquare q r)] [NeZero μ] {ℓ₀ ℓ₁ s κ n t : ℕ}

/-- DR-003's basis `bE` of `E = F_q[u]/(u^2 − r)`: `1, u`. -/
local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))

/-- The representative of `R_q` (`Protocols.negaCoeffRep`). -/
local notation "crT" => negaCoeffRep q μ

/-- The constant-term identity of `X^μ + 1` over `E` (`Protocols.negaCtTwist`). -/
local notation "ctwT" => negaCtTwist (Fq2 q r) μ

/-- An executable accumulator `(cm, r, Y, β, e, u)` read over `R_q`. -/
noncomputable def toRqAcc (inst : PointAccInst (RqC q μ) (Fq2 q r) κ ℓ₁ n t) :
    PointAccInst (NegaQ q μ) (Fq2 q r) κ ℓ₁ n t :=
  ⟨fun i => RqC.toRq (inst.cm i), inst.r, fun i => RqC.toRq (inst.Y i),
    fun i => RqC.toRq (inst.β i), RqC.toRq inst.e, RqC.toRq inst.u⟩

/-- An executable linear accumulator equation `(r, ω, c_0, u)` read over `R_q`. -/
noncomputable def toRqLin (L : AccLin (RqC q μ) (Fq2 q r) ℓ₁ n) :
    AccLin (NegaQ q μ) (Fq2 q r) ℓ₁ n :=
  ⟨L.r, fun i => RqC.toRq (L.ω i), RqC.toRq L.c0, RqC.toRq L.u⟩

theorem toRq_pow (β : Fin t → RqC q μ) (i : ℕ) :
    RqC.toRq (pow β i) = pow (fun l => RqC.toRq (β l)) i :=
  pow_map (RqC.equivRq (q := q) (N := μ)).toRingHom β i

/-- `e + ∑_i pow_i(β) Y_i` read over `R_q`. -/
theorem toRq_add_sum_pow (β : Fin t → RqC q μ) (e : RqC q μ) (Y : Fin n → RqC q μ) :
    RqC.toRq (e + ∑ i : Fin n, pow β i * Y i) =
      RqC.toRq e + ∑ i : Fin n, pow (fun l => RqC.toRq (β l)) i * RqC.toRq (Y i) := by
  have hs : RqC.toRq (∑ i : Fin n, pow β i * Y i) =
      ∑ i : Fin n, pow (fun l => RqC.toRq (β l)) i * RqC.toRq (Y i) := by
    rw [← RqC.equivRq_apply, map_sum]
    simp only [map_mul, RqC.equivRq_apply, toRq_pow]
  rw [RqC.toRq_add, hs]

omit [Fact (NonSquare q r)] in
/-- Reading over `R_q` commutes with `toLin`. -/
theorem toRqLin_toLin (inst : PointAccInst (RqC q μ) (Fq2 q r) κ ℓ₁ n t) :
    toRqLin inst.toLin = (toRqAcc inst).toLin := by
  simp only [toRqLin, PointAccInst.toLin, toRqAcc, toRq_pow, toRq_add_sum_pow]

/-- The element of `R_q` with the coefficients `f`. -/
theorem toRq_ofFn (f : Fin μ → Fin q) :
    RqC.toRq (RqC.ofFn f) = (negaCoeffRep q μ).ofCoeffs fun k => toZ (f k) := by
  refine (negaCoeffRep q μ).injective (AddMonoidAlgebra.ext <| Finsupp.ext fun k => ?_)
  by_cases hk : k < μ
  · have h1 := coeff_rep_toRq (RqC.ofFn f) ⟨k, hk⟩
    have h2 := (negaCoeffRep q μ).coeff_rep_ofCoeffs (fun k => toZ (f k)) ⟨k, hk⟩
    simp only at h1 h2
    rw [h1, h2, RqC.coeff_ofFn]
  · rw [Polynomial.coeff_eq_zero_of_natDegree_lt (((negaCoeffRep q μ).natDegree_lt _).trans_le
      (not_lt.mp hk)), Polynomial.coeff_eq_zero_of_natDegree_lt
      (((negaCoeffRep q μ).natDegree_lt _).trans_le (not_lt.mp hk))]

/-- `ct(ê(x) · p)` for `p ∈ R_q`: `∑_{t<2μ} eq(x, idx⁻¹ t) p_t`. -/
def ctAtC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (x : Fin ℓ₀ → Fq2 q r) (p : RqC q μ) : Fq2 q r :=
  derivedClaim idx x fun a => if a = 0 then p else 0

theorem liftECoeff_fst (p : NegaQ q μ) :
    liftECoeff crT bF (fun a : Fin 2 => if a = 0 then p else 0) =
      ((negaCoeffRep q μ).rep p).map (algebraMap (ZMod q) (Fq2 q r)) := by
  rw [liftECoeff, Fin.sum_univ_two, Fq2.basis_zero]
  simp

theorem ctAtC_eq (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (x : Fin ℓ₀ → Fq2 q r) (p : RqC q μ) :
    ctAtC idx x p = ctAt crT ctwT (eqLo idx x) (RqC.toRq p) := by
  rw [ctAtC, derivedClaim_eq, ctAt]
  congr 2
  have h : (fun a : Fin 2 => RqC.toRq (if a = 0 then p else 0)) =
      fun a => if a = 0 then RqC.toRq p else 0 := funext fun a => by
    split_ifs
    · rfl
    · exact RqC.toRq_zero
  rw [h, liftECoeff_fst]

/-- `v_acc = ct(ê(β_lo) · (e + ∑_i pow_i(β) Y_i))`. -/
def vAccC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (β : Fin t → RqC q μ) (βlo : Fin ℓ₀ → Fq2 q r)
    (e : RqC q μ) (Y : Fin n → RqC q μ) : Fq2 q r :=
  ctAtC idx βlo (e + ∑ i : Fin n, pow β i * Y i)

/-- `v_acc = ct(ê(β_lo) · c_0)`. -/
def vAccLC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (βlo : Fin ℓ₀ → Fq2 q r) (c0 : RqC q μ) : Fq2 q r :=
  ctAtC idx βlo c0

/-- DR-015's `v_acc` is `vAccLC` at `c_0 = e + ∑_i pow_i(β) Y_i`. -/
theorem vAccC_eq_lin (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (β : Fin t → RqC q μ)
    (βlo : Fin ℓ₀ → Fq2 q r) (e : RqC q μ) (Y : Fin n → RqC q μ) :
    vAccC idx β βlo e Y = vAccLC idx βlo (e + ∑ i : Fin n, pow β i * Y i) :=
  rfl

theorem vAccLC_eq (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (βlo : Fin ℓ₀ → Fq2 q r) (c0 : RqC q μ) :
    vAccLC idx βlo c0 = vAccL crT ctwT idx βlo (RqC.toRq c0) :=
  ctAtC_eq idx βlo c0

theorem vAccC_eq (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (β : Fin t → RqC q μ) (βlo : Fin ℓ₀ → Fq2 q r)
    (e : RqC q μ) (Y : Fin n → RqC q μ) :
    vAccC idx β βlo e Y = vAcc crT ctwT idx (fun l => RqC.toRq (β l)) βlo (RqC.toRq e)
      fun i => RqC.toRq (Y i) := by
  rw [vAccC_eq_lin, vAccLC_eq, toRq_add_sum_pow]
  rfl

/-- Coordinate `b` of `a(x)`, the element of `R_q ⊗ E` with coefficient `k` equal to
`eq(idx⁻¹(k), x)`. -/
def eqLoEltC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (x : Fin ℓ₀ → Fq2 q r) (b : Fin 2) : RqC q μ :=
  RqC.ofFn fun k => (if h : k.val < M then eqVal (cube (idx.symm ⟨k, h⟩)) x else 0).coord b

theorem toRq_eqLoEltC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (x : Fin ℓ₀ → Fq2 q r) (b : Fin 2) :
    RqC.toRq (eqLoEltC (μ := μ) idx x b) = eqLoElt crT idx bF x b := by
  rw [eqLoEltC, toRq_ofFn, eqLoElt]
  congr 1

/-- `K̃_i(x) = ct(ê(β_lo) · pow_i(β) · a(x))`. The two coordinates of `pow_i(β) · a(x)` are
computed once (`withTab`), not once per coefficient. -/
def kTildeC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (β : Fin t → RqC q μ) (βlo x : Fin ℓ₀ → Fq2 q r)
    (i : ℕ) : Fq2 q r :=
  let p := pow β i
  withTab (fun b => p * eqLoEltC (μ := μ) idx x b) (derivedClaim idx βlo)

/-- `K̃(x) = ct(ê(β_lo) · c · a(x))` for the weight `c`. The two coordinates of `c · a(x)` are
computed once (`withTab`), not once per coefficient. -/
def kTildeLC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (c : RqC q μ) (βlo x : Fin ℓ₀ → Fq2 q r) :
    Fq2 q r :=
  withTab (fun b => c * eqLoEltC (μ := μ) idx x b) (derivedClaim idx βlo)

/-- DR-015's `K̃_i` is `kTildeLC` at the weight `pow_i(β)`. -/
theorem kTildeC_eq_lin (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (β : Fin t → RqC q μ)
    (βlo x : Fin ℓ₀ → Fq2 q r) (i : ℕ) :
    kTildeC idx β βlo x i = kTildeLC idx (pow β i) βlo x :=
  rfl

theorem kTildeLC_eq (hM : μ ≤ M) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (c : RqC q μ)
    (βlo x : Fin ℓ₀ → Fq2 q r) :
    kTildeLC idx c βlo x = eval x (mle (K := Fq2 q r) (kVecL crT ctwT idx (RqC.toRq c) βlo)) := by
  rw [eval_mle_kVecL crT ctwT idx bF one_le_two_mul hM, kTildeLC, withTab, derivedClaim_eq]
  congr 3
  funext b
  rw [RqC.toRq_mul, toRq_eqLoEltC]

theorem kTildeC_eq (hM : μ ≤ M) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (β : Fin t → RqC q μ)
    (βlo x : Fin ℓ₀ → Fq2 q r) (i : ℕ) :
    kTildeC idx β βlo x i =
      eval x (mle (K := Fq2 q r) (kVec crT ctwT idx (fun l => RqC.toRq (β l)) βlo i)) := by
  rw [kTildeC_eq_lin, kTildeLC_eq hM, toRq_pow]
  rfl

/-- `2 ≠ 0` in `E`: a field of characteristic `2` has no non-square. -/
theorem two_ne_zero_fq2 : (2 : Fq2 q r) ≠ 0 := by
  intro h
  have h2 : ((2 : ℕ) : ZMod q) = 0 := by
    rw [Nat.cast_ofNat]
    exact (algebraMap (ZMod q) (Fq2 q r)).injective (by rw [map_ofNat, map_zero]; exact h)
  have hq : q = 2 := by
    have hdvd := (ZMod.natCast_eq_zero_iff 2 q).mp h2
    exact ((Nat.prime_dvd_prime_iff_eq (Fact.out : q.Prime) Nat.prime_two).mp hdvd)
  subst hq
  have hns : NonSquare 2 r := Fact.out
  exact hns (r : ZMod 2) (by
    generalize (r : ZMod 2) = x
    revert x
    decide)

/-- `ẽ_a(x)` for the carried point `r_c`: `(eq(r_c, x) + eq(r̄_c, x))/2` at `a = 0` and
`(eq(r_c, x) − eq(r̄_c, x))/(2u)` at `a = 1`. -/
def eTildeC (rc x : Fin ℓ₁ → Fq2 q r) (a : Fin 2) : Fq2 q r :=
  if a = 0 then (eqVal rc x + eqVal (fun s => Fq2.conj (rc s)) x) / 2
  else (eqVal rc x - eqVal (fun s => Fq2.conj (rc s)) x) / (2 * ⟨0, 1⟩)

theorem eTildeC_eq (rc x : Fin ℓ₁ → Fq2 q r) (a : Fin 2) :
    eTildeC rc x a = eval x (mle (eCoord bF rc a)) := by
  have hb0 : (bF 0 : Fq2 q r) = 1 := Fq2.basis_zero
  have hσ : Fq2.conjAlgHom (bF 1) = -bF 1 := Fq2.conjAlgHom_basis_one
  have hc : (fun s => Fq2.conj (rc s)) = fun s => Fq2.conjAlgHom (rc s) :=
    funext fun s => (Fq2.conjAlgHom_apply (rc s)).symm
  rw [eTildeC, hc]
  obtain rfl | rfl : a = 0 ∨ a = 1 := by
    rcases a with ⟨_ | _ | a, ha⟩
    · exact Or.inl rfl
    · exact Or.inr rfl
    · omega
  · rw [ite_eq_left rfl, eval_mle_eCoord_zero bF _ hb0 hσ two_ne_zero_fq2]
  · rw [ite_eq_right (by decide), eval_mle_eCoord_one bF _ hb0 hσ two_ne_zero_fq2, Fq2.basis_one]

/-- The verifier's final value at `r'` from the claims `Y'_1` and `Y'_0`, for the CCS `cs` with
the public values `x`: `eq(r', α)(NC(ỹ) + γ ∑_j c_j ∏_{l ∈ S_j} (θ(D'_l) + P_l(r'_hi))) +
γ² ∑_i K̃_i(r'_lo) ẽ_a(r'_hi) ct(ê(r'_lo) · Y'_{0,l})`, with `ỹ = ct(ê(r'_lo) · ŷ'_1)`. -/
def mergedFinalC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (b : ℕ) (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s)
    (x : Fin (cs.w + cs.w) → Fin q) (inst : PointAccInst (RqC q μ) (Fq2 q r) κ ℓ₁ ((s + 1) * 2) t)
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (Y1 Y0 : Fin ((s + 1) * 2) → RqC q μ) : Fq2 q r :=
  eqVal α ρ * (ncTheta b 1 (fun _ : Fin 1 =>
      derivedClaim idx (fun j => ρ (Fin.castAdd ℓ₁ j)) (claimOf Y1 0)) +
    γ * combineC cs fun l => claimValC (claimOf Y1 l.succ) +
      pubValC cs x (fun j => ρ (Fin.natAdd ℓ₀ j)) l) +
  γ ^ 2 * ∑ i : Fin ((s + 1) * 2),
    kTildeC idx inst.β βlo (fun j => ρ (Fin.castAdd ℓ₁ j)) i *
      eTildeC inst.r (fun j => ρ (Fin.natAdd ℓ₀ j)) (finProdFinEquiv.symm i).2 *
      derivedClaim idx (fun j => ρ (Fin.castAdd ℓ₁ j)) (claimOf Y0 (finProdFinEquiv.symm i).1)

/-- The verifier's final value at `r'` from the claims `Y'_1` and `Y'_0`, for the CCS `cs` with
the public values `x` and the accumulator's linear equation `L`:
`eq(r', α)(NC(ỹ) + γ ∑_j c_j ∏_{l ∈ S_j} (θ(D'_l) + P_l(r'_hi))) +
γ² ∑_i K̃_i(r'_lo) ẽ_a(r'_hi) ct(ê(r'_lo) · Y'_{0,l})`, with `ỹ = ct(ê(r'_lo) · ŷ'_1)`, `K_i` the
vector of the weight `ω_i` and `ẽ_a` at `L.r`. -/
def mergedFinalLC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (b : ℕ) (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s)
    (x : Fin (cs.w + cs.w) → Fin q) (L : AccLin (RqC q μ) (Fq2 q r) ℓ₁ ((s + 1) * 2))
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (Y1 Y0 : Fin ((s + 1) * 2) → RqC q μ) : Fq2 q r :=
  eqVal α ρ * (ncTheta b 1 (fun _ : Fin 1 =>
      derivedClaim idx (fun j => ρ (Fin.castAdd ℓ₁ j)) (claimOf Y1 0)) +
    γ * combineC cs fun l => claimValC (claimOf Y1 l.succ) +
      pubValC cs x (fun j => ρ (Fin.natAdd ℓ₀ j)) l) +
  γ ^ 2 * ∑ i : Fin ((s + 1) * 2),
    kTildeLC idx (L.ω i) βlo (fun j => ρ (Fin.castAdd ℓ₁ j)) *
      eTildeC L.r (fun j => ρ (Fin.natAdd ℓ₀ j)) (finProdFinEquiv.symm i).2 *
      derivedClaim idx (fun j => ρ (Fin.castAdd ℓ₁ j)) (claimOf Y0 (finProdFinEquiv.symm i).1)

/-- DR-015's final value is `mergedFinalLC` at `toLin`. -/
theorem mergedFinalC_eq_lin (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (b : ℕ)
    (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (x : Fin (cs.w + cs.w) → Fin q)
    (inst : PointAccInst (RqC q μ) (Fq2 q r) κ ℓ₁ ((s + 1) * 2) t) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r) (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (Y1 Y0 : Fin ((s + 1) * 2) → RqC q μ) :
    mergedFinalC idx b cs x inst α βlo γ ρ Y1 Y0 =
      mergedFinalLC idx b cs x inst.toLin α βlo γ ρ Y1 Y0 :=
  rfl

theorem mergedFinalLC_eq (hM : μ ≤ M) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (b : ℕ)
    (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (x : Fin (cs.w + cs.w) → Fin q)
    (L : AccLin (RqC q μ) (Fq2 q r) ℓ₁ ((s + 1) * 2)) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r) (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (Y1 Y0 : Fin ((s + 1) * 2) → RqC q μ) :
    mergedFinalLC idx b cs x L α βlo γ ρ Y1 Y0 =
      mergedFinalL crT ctwT idx bF b cs.toSpec cs.pubSet (cs.pubVals x) (toRqLin L) α βlo γ ρ
        (fun i => RqC.toRq (Y1 i)) (fun i => RqC.toRq (Y0 i)) := by
  have hct : ∀ (z : Fin ℓ₀ → Fq2 q r) (y : Fin 2 → RqC q μ),
      derivedClaim idx z y = ctE crT ctwT idx bF z fun a => RqC.toRq (y a) :=
    fun z y => derivedClaim_eq idx z y
  simp only [mergedFinalLC, mergedFinalL, hct, combineC_eq, claimValC_eq, pubValC_eq,
    kTildeLC_eq hM, eTildeC_eq]
  rfl

theorem mergedFinalC_eq (hM : μ ≤ M) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (b : ℕ)
    (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (x : Fin (cs.w + cs.w) → Fin q)
    (inst : PointAccInst (RqC q μ) (Fq2 q r) κ ℓ₁ ((s + 1) * 2) t) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r) (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (Y1 Y0 : Fin ((s + 1) * 2) → RqC q μ) :
    mergedFinalC idx b cs x inst α βlo γ ρ Y1 Y0 =
      mergedFinal crT ctwT idx bF b cs.toSpec cs.pubSet (cs.pubVals x) (toRqAcc inst) α βlo γ ρ
        (fun i => RqC.toRq (Y1 i)) (fun i => RqC.toRq (Y0 i)) := by
  rw [mergedFinalC_eq_lin, mergedFinalLC_eq hM, toRqLin_toLin]
  rfl

/-- The accumulator's weights `μ_l = ∑_a K̃_{2l+a}(r'_lo) ẽ_a(r'_hi)`, with `K_i` the vector of the
weight `ω_i` and `ẽ_a` at `L.r`. -/
def accWtC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (L : AccLin (RqC q μ) (Fq2 q r) ℓ₁ ((s + 1) * 2))
    (βlo : Fin ℓ₀ → Fq2 q r) (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (l : Fin (s + 1)) : Fq2 q r :=
  ∑ a : Fin 2, kTildeLC idx (L.ω (finProdFinEquiv (l, a))) βlo (fun j => ρ (Fin.castAdd ℓ₁ j)) *
    eTildeC L.r (fun j => ρ (Fin.natAdd ℓ₀ j)) a

theorem accWtC_eq (hM : μ ≤ M) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (L : AccLin (RqC q μ) (Fq2 q r) ℓ₁ ((s + 1) * 2)) (βlo : Fin ℓ₀ → Fq2 q r)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (l : Fin (s + 1)) :
    accWtC idx L βlo ρ l = accWt crT ctwT idx bF (toRqLin L) βlo ρ l := by
  simp only [accWtC, accWt, kTildeLC_eq hM, eTildeC_eq]
  rfl

/-! ## The final check -/

/-- The verifier's check on the messages `ms` at the challenges `(α, β_lo, γ, ρ)`: the claims run
from `γ² v_acc`, and the last one is the final value. The round checks hold on every nonempty
message (`roundChecksAt_roundPolys`), so this is the only check. -/
def mergedHolds (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (b : ℕ) (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s)
    (x : Fin (cs.w + cs.w) → Fin q) (inst : PointAccInst (RqC q μ) (Fq2 q r) κ ℓ₁ ((s + 1) * 2) t)
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (ms : Fin (ℓ₀ + ℓ₁) → List (Fq2 q r))
    (Y1 Y0 : Fin ((s + 1) * 2) → RqC q μ) : Bool :=
  decide (roundClaim ms ρ (γ ^ 2 * vAccC idx inst.β βlo inst.e inst.Y) (ℓ₀ + ℓ₁) le_rfl =
    mergedFinalC idx b cs x inst α βlo γ ρ Y1 Y0)

/-- The verifier's check on the messages `ms` at the challenges `(α, β_lo, γ, ρ)`, for the
accumulator's linear equation `L`: the claims run from `γ² v_acc`, `v_acc = ct(ê(β_lo) · c_0)`, and
the last one is the final value. -/
def mergedHoldsL (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (b : ℕ) (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s)
    (x : Fin (cs.w + cs.w) → Fin q) (L : AccLin (RqC q μ) (Fq2 q r) ℓ₁ ((s + 1) * 2))
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (ms : Fin (ℓ₀ + ℓ₁) → List (Fq2 q r))
    (Y1 Y0 : Fin ((s + 1) * 2) → RqC q μ) : Bool :=
  decide (roundClaim ms ρ (γ ^ 2 * vAccLC idx βlo L.c0) (ℓ₀ + ℓ₁) le_rfl =
    mergedFinalLC idx b cs x L α βlo γ ρ Y1 Y0)

/-- DR-015's check is `mergedHoldsL` at `toLin`. -/
theorem mergedHolds_eq_lin (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (b : ℕ)
    (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (x : Fin (cs.w + cs.w) → Fin q)
    (inst : PointAccInst (RqC q μ) (Fq2 q r) κ ℓ₁ ((s + 1) * 2) t) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r) (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (ms : Fin (ℓ₀ + ℓ₁) → List (Fq2 q r)) (Y1 Y0 : Fin ((s + 1) * 2) → RqC q μ) :
    mergedHolds idx b cs x inst α βlo γ ρ ms Y1 Y0 =
      mergedHoldsL idx b cs x inst.toLin α βlo γ ρ ms Y1 Y0 :=
  rfl

/-- The executable check accepts exactly when the spec's verifier on one path, `mergedAcceptsL`,
accepts the recovered round polynomials, for messages of the lengths `mergedDeg` with `b ≥ 1`. -/
theorem mergedHoldsL_iff (hM : μ ≤ M) {b : ℕ} (hb : 1 ≤ b) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (x : Fin (cs.w + cs.w) → Fin q)
    (L : AccLin (RqC q μ) (Fq2 q r) ℓ₁ ((s + 1) * 2)) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r) (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    {ms : Fin (ℓ₀ + ℓ₁) → List (Fq2 q r)}
    (hms : ∀ i, (ms i).length = mergedDeg ℓ₀ ℓ₁ b cs.degree i)
    (Y1 Y0 : Fin ((s + 1) * 2) → RqC q μ) :
    mergedHoldsL idx b cs x L α βlo γ ρ ms Y1 Y0 = true ↔
      mergedAcceptsL crT ctwT idx bF b cs.toSpec cs.pubSet (cs.pubVals x) (toRqLin L) α βlo γ ρ
        (fun i => (roundPolys ms ρ (γ ^ 2 * vAccLC idx βlo L.c0) i).toPoly)
        (fun i => RqC.toRq (Y1 i)) (fun i => RqC.toRq (Y0 i)) := by
  have hpos : ∀ i, 0 < mergedDeg ℓ₀ ℓ₁ b cs.degree i := fun i => by
    refine Fin.addCases (fun j => ?_) (fun j => ?_) i <;>
      simp only [mergedDeg, Fin.append_left, Fin.append_right] <;> omega
  have hv : vAccLC idx βlo L.c0 = vAccL crT ctwT idx βlo (toRqLin L).c0 :=
    vAccLC_eq idx βlo L.c0
  rw [mergedHoldsL, decide_eq_true_iff, mergedAcceptsL, FqCCS.degree_toSpec, ← hv,
    reducedClaim_roundPolys, mergedFinalLC_eq hM]
  exact ⟨fun h => ⟨roundChecksAt_roundPolys (fun i => ⟨hms i, hpos i⟩) ρ _, h⟩, fun h => h.2⟩

/-- The executable check accepts exactly when the spec's verifier on one path, `mergedAccepts`,
accepts the recovered round polynomials, for messages of the lengths `mergedDeg` with `b ≥ 1`. -/
theorem mergedHolds_iff (hM : μ ≤ M) {b : ℕ} (hb : 1 ≤ b) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (x : Fin (cs.w + cs.w) → Fin q)
    (inst : PointAccInst (RqC q μ) (Fq2 q r) κ ℓ₁ ((s + 1) * 2) t) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r) (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    {ms : Fin (ℓ₀ + ℓ₁) → List (Fq2 q r)}
    (hms : ∀ i, (ms i).length = mergedDeg ℓ₀ ℓ₁ b cs.degree i)
    (Y1 Y0 : Fin ((s + 1) * 2) → RqC q μ) :
    mergedHolds idx b cs x inst α βlo γ ρ ms Y1 Y0 = true ↔
      mergedAccepts crT ctwT idx bF b cs.toSpec cs.pubSet (cs.pubVals x) (toRqAcc inst) α βlo γ ρ
        (fun i => (roundPolys ms ρ (γ ^ 2 * vAccC idx inst.β βlo inst.e inst.Y) i).toPoly)
        (fun i => RqC.toRq (Y1 i)) (fun i => RqC.toRq (Y0 i)) := by
  rw [mergedHolds_eq_lin, mergedHoldsL_iff hM hb idx cs x inst.toLin α βlo γ ρ hms, toRqLin_toLin]
  exact Iff.rfl

end ProtogaLattice.Exec
