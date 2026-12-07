import ProtogaLattice.Implementation.Folding.Range.Computation.NC
import ProtogaLattice.Foundations.Field.Fq2.Field
import ProtogaLattice.Foundations.Ring.Rq.Norm
import ProtogaLattice.Proofs.Folding.V1.Gated
import ProtogaLattice.Proofs.Folding.Range.Nega

/-!
# DR-003's range proof over `R_q`, executable

Decision records: `paper/decisions/DR-003-range-proof-embedding.md` (items 1–3),
`paper/decisions/DR-004-boot-composition.md` (item 3, the selector) and
`paper/decisions/DR-022-field-ring.md`. The spec is `Proofs.Folding.Range.Coeff`
(`ncCoeffVerifier`, `ncCoeffHonest`, `ncX`, `ncFRP`) and `Proofs.Folding.V1.Gated`, instantiated at
`E = Fq2 q r = F_q[u]/(u^2 − r)` with the basis `1, u` (`bF`, `ν = 2`), the ring
`R_q = RqC q N = ℤ_q[X]/(X^N + 1)` through `RqC.toRq`, its representative `negaCoeffRep`
and constant-term identity `negaCtTwist`, and a layout `idx : {0,1}^{ℓ₀} ≃ Fin M` of `M ≥ N`
slots. v1 has `N = M = 64` and `ℓ₀ = 6`.

A prover (`NCRqProverC`) sends the sumcheck messages as coefficient lists after `α, γ`, and
`ŷ_0, ŷ_1 ∈ R_q` after the sumcheck challenges `r'`. `toSpec` reads it as the spec's
`NCCoeffProver`.

* The verifier `ncRqVerify` runs `ncAcceptsC` with `y' = ∑_{t<N} eq(r'_lo, idx⁻¹ t) ŷ_t`, where
  `ŷ_t = (ŷ_0)_t + (ŷ_1)_t u` (`derivedClaim`). That is DR-003's `ct(tw(ê(r'_lo)) · ŷ)` by the
  constant-term identity (`derivedClaim_eq`): the slots `N, …, M − 1` hold no coefficient. Its
  output `x_RP = ((coord_a(r'_hi,s))_{s,a}, ŷ_0, ŷ_1)` holds each coordinate as a constant of `R_q`
  (`ncXC`).
* `accepts_iff` and `toRq_xRP`: on every path the executable verifier accepts iff the spec's does,
  and its `x_RP` is the spec's. `toRq_xRPSel` adds DR-004's selector entry (`withSel`).
* `ncRqHonestC`: the sumcheck prover of `ncVPoly` on the zero-padded coefficient table `cfTab`,
  stored once as a vector (`cfTabVec`) and run by `TExpr.prover`, then
  `ŷ_a = ∑_j coord_a(eq(r'_hi, j)) w_{pos j}` (`ringEvalC`). `toSpec_ncRqHonestC`: it is
  `ncCoeffHonest`.
* `rowsHold` decides DR-003's rows `f_RP` at the verifier's `x_RP` (`rowsHold_iff`).
* Completeness by transfer: `ncRqC_complete` from `ncCoeff_complete`, and `ncRqC_fresh` and
  `ncRqC_digit` for DR-004's gated system with selector `1` and `0`.
* Soundness by transfer: `ncRqC_sound` from `ncCoeff_sound`. `ncRqC_rejects` restates it for one
  witness: if some coefficient of `w` has centred absolute value at least `b`, then every
  executable prover fails the verifier or the rows on some path of the grid.
-/

namespace ProtogaLattice.Exec

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols
open scoped Matrix

variable {q r N M : ℕ}

/-! ## Scalars and constants of `R_q` -/

namespace RqC

section

variable [NeZero q]

/-- `c x`, coefficientwise. -/
def scale (c : Fin q) (x : RqC q N) : RqC q N :=
  ofFn fun i => c * x.coeff i

/-- The constant `c`. -/
def constC (c : Fin q) : RqC q N :=
  ofFn fun i => if i.val = 0 then c else 0

end

variable [Fact (1 < q)] [NeZero N]

theorem toRq_scale (c : Fin q) (x : RqC q N) :
    toRq (scale c x) = algebraMap (ZMod q) (NegaQ q N) (toZ c) * toRq x := by
  rw [toRq_eq_iff, ← Algebra.smul_def, map_smul, cf_toRq, scale, zcoeff_ofFn]
  funext i
  rw [toZ_mul, Pi.smul_apply, smul_eq_mul]
  rfl

theorem toRq_constC (c : Fin q) :
    toRq (constC c : RqC q N) = algebraMap (ZMod q) (NegaQ q N) (toZ c) := by
  rw [toRq_eq_iff, cf_algebraMap, constC, zcoeff_ofFn]
  funext i
  split_ifs
  · rfl
  · exact toZ_zero

end RqC

variable [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] {ℓ₀ ℓ₁ m : ℕ}

/-- DR-003's basis `bE` of `E = F_q[u]/(u^2 − r)`: `1, u`. -/
local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))

/-- The representative of `R_q` (`Protocols.negaCoeffRep`). -/
local notation "crT" => negaCoeffRep q N

/-- The constant-term identity of `X^N + 1` over `E` (`Protocols.negaCtTwist`). -/
local notation "ctwT" => negaCtTwist (Fq2 q r) N

theorem coeff_rep_toRq (x : RqC q N) (t : Fin N) :
    ((negaCoeffRep q N).rep (RqC.toRq x)).coeff t = toZ (x.coeff t) := by
  rw [negaCoeffRep_coeff, RqC.cf_toRq]
  rfl

/-! ## The verifier -/

/-- Coefficient `t` of `ŷ = ŷ_0 + ŷ_1 u ∈ E[X]`: `(ŷ_0)_t + (ŷ_1)_t u`. -/
def liftCoeff (y : Fin 2 → RqC q N) (t : Fin N) : Fq2 q r :=
  ⟨(y 0).coeff t, (y 1).coeff t⟩

/-- DR-003's `y' = ∑_{t<N} eq(r_lo, idx⁻¹ t) ŷ_t`, over the slots that hold a coefficient. -/
def derivedClaim (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (r₀ : Fin ℓ₀ → Fq2 q r) (y : Fin 2 → RqC q N) :
    Fq2 q r :=
  ∑ t : Fin N,
    (if ht : (t : ℕ) < M then eqVal (cube (idx.symm ⟨t, ht⟩)) r₀ else 0) * liftCoeff y t

theorem coeff_liftE_toRq (y : Fin 2 → RqC q N) (t : Fin N) :
    (liftECoeff crT bF fun a => RqC.toRq (y a)).coeff t = liftCoeff (r := r) y t := by
  rw [coeff_liftECoeff, Fin.sum_univ_two, coeff_rep_toRq, coeff_rep_toRq, Fq2.basis_zero,
    Fq2.basis_one]
  refine Fq2.toQA_injective ?_
  rw [Fq2.toQA_add, Fq2.toQA_smul, Fq2.toQA_smul]
  ext
  · show toZ ((y 0).coeff t) * toZ 1 + toZ ((y 1).coeff t) * toZ 0 = toZ ((y 0).coeff t)
    rw [toZ_one, toZ_zero, mul_one, mul_zero, add_zero]
  · show toZ ((y 0).coeff t) * toZ 0 + toZ ((y 1).coeff t) * toZ 1 = toZ ((y 1).coeff t)
    rw [toZ_one, toZ_zero, mul_one, mul_zero, zero_add]

theorem natDegree_liftE_lt (y : Fin 2 → RqC q N) :
    (liftECoeff crT bF fun a => RqC.toRq (y a)).natDegree < N :=
  lt_of_le_of_lt (Polynomial.natDegree_sum_le_of_forall_le _ _ fun a _ =>
    (Polynomial.natDegree_C_mul_le _ _).trans (Polynomial.natDegree_map_le.trans
      (Nat.le_sub_one_of_lt ((negaCoeffRep q N).natDegree_lt _))))
    (by have := NeZero.pos N; omega)

/-- `derivedClaim` is DR-003's `ct(tw(ê(r_lo)) · ŷ)` for the lifted `ŷ`. -/
theorem derivedClaim_eq (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (r₀ : Fin ℓ₀ → Fq2 q r)
    (y : Fin 2 → RqC q N) :
    derivedClaim idx r₀ y =
      (ctwT).ct ((ctwT).tw (eqLo idx r₀) * liftECoeff crT bF fun a => RqC.toRq (y a)) := by
  rw [(ctwT).ct_tw_mul _ (natDegree_liftE_lt y), Finset.sum_range, derivedClaim]
  refine sum_congr rfl fun t _ => ?_
  rw [eqLo, coeff_liftE_toRq]

/-- DR-003's verifier on a transcript: Π_NC's checks on the path `ρ = (α, γ, r')` and the
sumcheck messages `g`, with `y'` derived from `ŷ_0, ŷ_1`. -/
def ncRqVerify (b : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (ρ : NCPath (Fq2 q r) (ℓ₀ + ℓ₁))
    (g : Fin (ℓ₀ + ℓ₁) → UPoly (Fq2 q r)) (y : Fin 2 → RqC q N) : Bool :=
  ncAcceptsC b ρ.1 ρ.2.1 g ρ.2.2 fun _ : Fin 1 =>
    derivedClaim idx (fun t => ρ.2.2 (Fin.castAdd ℓ₁ t)) y

/-- `x_RP = ((coord_a(r_hi,s))_{s,a}, ŷ_0, ŷ_1)`, each coordinate a constant of `R_q`. -/
def ncXC (r₁ : Fin ℓ₁ → Fq2 q r) (y : Fin 2 → RqC q N) : Fin (ℓ₁ * 2 + 2) → RqC q N :=
  Fin.append (fun i => RqC.constC ((r₁ (finProdFinEquiv.symm i).1).coord
    (finProdFinEquiv.symm i).2)) y

theorem toRq_ncXC (r₁ : Fin ℓ₁ → Fq2 q r) (y : Fin 2 → RqC q N) :
    (fun i => RqC.toRq (ncXC r₁ y i)) = ncX bF r₁ fun a => RqC.toRq (y a) := by
  funext i
  refine Fin.addCases (fun i => ?_) (fun a => ?_) i
  · rw [ncXC, ncX, Fin.append_left, Fin.append_left, RqC.toRq_constC, Fq2.basis_repr]
  · rw [ncXC, ncX, Fin.append_right, Fin.append_right]

/-! ## Provers -/

/-- An executable prover for DR-003's range proof with `E = F_q[u]/(u^2 − r)`: the sumcheck
messages after `α, γ`, and `ŷ_0, ŷ_1 ∈ R_q` after the sumcheck challenges. -/
structure NCRqProverC (q r N ℓ : ℕ) where
  sc : (Fin ℓ → Fq2 q r) → Fq2 q r → SumcheckProverC (Fq2 q r) ℓ
  yhat : (Fin ℓ → Fq2 q r) → Fq2 q r → (Fin ℓ → Fq2 q r) → Fin 2 → RqC q N

namespace NCRqProverC

/-- The spec's prover that `P` denotes. -/
noncomputable def toSpec {ℓ : ℕ} (P : NCRqProverC q r N ℓ) :
    NCCoeffProver (NegaQ q N) (Fq2 q r) ℓ 2 where
  sc α γ := (P.sc α γ).toSpec
  yhat α γ ρ a := RqC.toRq (P.yhat α γ ρ a)

/-- The verifier on `P`'s transcript along `ρ`. -/
def accepts (b : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (P : NCRqProverC q r N (ℓ₀ + ℓ₁))
    (ρ : NCPath (Fq2 q r) (ℓ₀ + ℓ₁)) : Bool :=
  ncRqVerify b idx ρ ((P.sc ρ.1 ρ.2.1).msgs ρ.2.2) (P.yhat ρ.1 ρ.2.1 ρ.2.2)

/-- The verifier's output `x_RP` on `P`'s transcript along `ρ`. -/
def xRP (P : NCRqProverC q r N (ℓ₀ + ℓ₁)) (ρ : NCPath (Fq2 q r) (ℓ₀ + ℓ₁)) :
    Fin (ℓ₁ * 2 + 2) → RqC q N :=
  ncXC (fun s => ρ.2.2 (Fin.natAdd ℓ₀ s)) (P.yhat ρ.1 ρ.2.1 ρ.2.2)

/-- `x_RP` followed by DR-004's selector `v`. -/
def xRPSel (v : RqC q N) (P : NCRqProverC q r N (ℓ₀ + ℓ₁)) (ρ : NCPath (Fq2 q r) (ℓ₀ + ℓ₁)) :
    Fin (ℓ₁ * 2 + 2 + 1) → RqC q N :=
  Fin.snoc (P.xRP ρ) v

variable {κ : ℕ} (b : ℕ) (S : Finset (Fq2 q r)) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
  (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (cm : Fin κ → NegaQ q N) (P : NCRqProverC q r N (ℓ₀ + ℓ₁))
  (ρ : NCPath (Fq2 q r) (ℓ₀ + ℓ₁))

theorem toSpec_sc {ℓ : ℕ} (P : NCRqProverC q r N ℓ) (α : Fin ℓ → Fq2 q r) (γ : Fq2 q r) :
    P.toSpec.sc α γ = (P.sc α γ).toSpec :=
  rfl

theorem toSpec_yhat {ℓ : ℕ} (P : NCRqProverC q r N ℓ) (α : Fin ℓ → Fq2 q r) (γ : Fq2 q r)
    (ρr : Fin ℓ → Fq2 q r) : P.toSpec.yhat α γ ρr = fun a => RqC.toRq (P.yhat α γ ρr a) :=
  rfl

/-- The executable verifier accepts iff the spec's does. -/
theorem accepts_iff :
    P.accepts b idx ρ = true ↔ (ncCoeffVerifier (κ := κ) crT bF ctwT b S idx pos).accepts cm P.toSpec ρ := by
  rw [accepts, ncRqVerify, ncAcceptsC_iff, derivedClaim_eq]
  show _ ↔ ncAccepts b ρ.1 ρ.2.1 ((P.toSpec.sc ρ.1 ρ.2.1).msgs ρ.2.2) ρ.2.2 fun _ : Fin 1 =>
    (ctwT).ct ((ctwT).tw (eqLo idx fun t => ρ.2.2 (Fin.castAdd ℓ₁ t)) *
      liftECoeff crT bF (P.toSpec.yhat ρ.1 ρ.2.1 ρ.2.2))
  rw [toSpec_sc, toSpec_yhat, SumcheckProverC.toSpec_msgs]

/-- The executable `x_RP` is the spec's. -/
theorem toRq_xRP :
    (fun i => RqC.toRq (P.xRP ρ i)) = (ncCoeffVerifier (κ := κ) crT bF ctwT b S idx pos).xRP cm P.toSpec ρ :=
  toRq_ncXC _ _

/-- With DR-004's selector `v`, the executable `x_RP` is the spec's `withSel`. -/
theorem toRq_xRPSel (v : RqC q N) :
    (fun i => RqC.toRq (P.xRPSel v ρ i)) =
      ((ncCoeffVerifier (κ := κ) crT bF ctwT b S idx pos).withSel (RqC.toRq v)).xRP cm P.toSpec ρ := by
  show _ = Fin.snoc (α := fun _ => NegaQ q N)
    ((ncCoeffVerifier (κ := κ) crT bF ctwT b S idx pos).xRP cm P.toSpec ρ) (RqC.toRq v)
  rw [← toRq_xRP b S idx pos cm P ρ, xRPSel]
  exact Fin.comp_snoc RqC.toRq (P.xRP ρ) v

end NCRqProverC

/-! ## The honest prover -/

/-- The coefficient table: at `(x_lo, x_hi)`, coefficient `idx x_lo` of `w_{pos x_hi}` in `E`, and
`0` in the slots past `N`. -/
def cfTab (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (w : Fin m → RqC q N) :
    (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r :=
  fun x => Fq2.ofBase
    (if ht : ((idx fun t => x (Fin.castAdd ℓ₁ t)) : ℕ) < N then
      (w (pos fun s => x (Fin.natAdd ℓ₀ s))).coeff ⟨_, ht⟩ else 0)

omit [Fact (NonSquare q r)] in
theorem cfTab_eq (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
    (w : Fin m → RqC q N) :
    cfTab (r := r) idx pos w = fun x => algebraMap (ZMod q) (Fq2 q r)
      (cfVec idx (fun j => (negaCoeffRep q N).rep (RqC.toRq (w (pos j)))) x) := by
  funext x
  rw [cfVec, Fq2.algebraMap_eq, cfTab]
  congr 1
  split_ifs with ht
  · have h := coeff_rep_toRq (w (pos fun s => x (Fin.natAdd ℓ₀ s))) ⟨_, ht⟩
    rw [h, ofZ_toZ]
  · rw [Polynomial.coeff_eq_zero_of_natDegree_lt (((negaCoeffRep q N).natDegree_lt _).trans_le
      (Nat.le_of_not_lt ht))]
    exact Fin.ext (by simp [ofZ])

/-- `cfTab` stored in the binary order of `{0,1}^{ℓ₀+ℓ₁}`. -/
def cfTabVec (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
    (w : Fin m → RqC q N) : Vector (Fq2 q r) (2 ^ (ℓ₀ + ℓ₁)) :=
  Vector.ofFn fun j => cfTab idx pos w ((binEquiv _).symm j)

/-- Coordinate `a` of the ring-level evaluation `∑_j eq(r_hi, j) w_{pos j}`. -/
def ringEvalC (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (w : Fin m → RqC q N) (r₁ : Fin ℓ₁ → Fq2 q r)
    (a : Fin 2) : RqC q N :=
  sumCube ℓ₁ fun j => RqC.scale ((eqVal (cube j) r₁).coord a) (w (pos j))

theorem toRq_ringEvalC (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (w : Fin m → RqC q N)
    (r₁ : Fin ℓ₁ → Fq2 q r) (a : Fin 2) :
    RqC.toRq (ringEvalC pos w r₁ a) = ∑ j, algebraMap (ZMod q) (NegaQ q N)
      ((bF).repr (eqVal (cube j) r₁) a) * RqC.toRq (w (pos j)) := by
  rw [ringEvalC, map_sumCube RqC.toRq RqC.toRq_add]
  exact sum_congr rfl fun j _ => by rw [RqC.toRq_scale, Fq2.basis_repr]

/-- DR-003's honest prover on `w ∈ R_q^m`: the sumcheck prover of `ncVPoly` on the coefficient
table, computed once, then `ŷ_a = ∑_j coord_a(eq(r'_hi, j)) w_{pos j}`. -/
def ncRqHonestC (b : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
    (w : Fin m → RqC q N) : NCRqProverC q r N (ℓ₀ + ℓ₁) :=
  let T := cfTabVec (r := r) idx pos w
  { sc := fun α γ => TExpr.prover (eqTabs α fun _ : Fin 1 => T) (ncTExpr b γ 1)
    yhat := fun _ _ ρr => ringEvalC pos w fun s => ρr (Fin.natAdd ℓ₀ s) }

/-- The executable honest prover is the spec's `ncCoeffHonest`. -/
theorem toSpec_ncRqHonestC (b : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (w : Fin m → RqC q N) :
    (ncRqHonestC (r := r) b idx pos w).toSpec =
      ncCoeffHonest crT bF b idx pos fun j => RqC.toRq (w j) := by
  have hsc : ∀ α γ, ((ncRqHonestC (r := r) b idx pos w).sc α γ).toSpec =
      (ncCoeffHonest crT bF b idx pos fun j => RqC.toRq (w j)).sc α γ := fun α γ => by
    show SumcheckProverC.toSpec
      (TExpr.prover (eqTabs α fun _ : Fin 1 => cfTabVec idx pos w) (ncTExpr b γ 1)) = _
    rw [TExpr.toSpec_prover, toV_ncTExpr, cfTabVec, cubeGet_ofFn, cfTab_eq, toSpec_ncVPoly]
    rfl
  have hy : ∀ α γ ρr a, RqC.toRq ((ncRqHonestC (r := r) b idx pos w).yhat α γ ρr a) =
      (ncCoeffHonest crT bF b idx pos fun j => RqC.toRq (w j)).yhat α γ ρr a := fun _ _ _ a =>
    toRq_ringEvalC (r := r) pos w _ a
  simp only [NCRqProverC.toSpec, hsc, hy]

/-- DR-003's rows `f_RP,a = ŷ_a − ∑_j coord_a(eq(r_hi, j)) w_{pos j}` vanish at `(x_RP, w)`. -/
def rowsHold (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (w : Fin m → RqC q N) (r₁ : Fin ℓ₁ → Fq2 q r)
    (y : Fin 2 → RqC q N) : Bool :=
  decide (∀ a : Fin 2, y a = ringEvalC pos w r₁ a)

theorem rowsHold_iff (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (w : Fin m → RqC q N)
    (r₁ : Fin ℓ₁ → Fq2 q r) (y : Fin 2 → RqC q N) :
    rowsHold pos w r₁ y = true ↔ ∀ a, eval (Sum.elim (ncX bF r₁ fun a => RqC.toRq (y a))
      fun j => RqC.toRq (w j)) (ncFRP bF pos a) = 0 := by
  rw [rowsHold, decide_eq_true_iff]
  refine forall_congr' fun a => ?_
  rw [eval_ncFRP, sub_eq_zero, ← toRq_ringEvalC]
  exact RqC.toRq_injective.eq_iff.symm

/-! ## Completeness and soundness by transfer -/

section Transfer

variable {κ n b : ℕ} (hM : N ≤ M) (hb : 1 ≤ b) (S : Finset (Fq2 q r))
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (A : Matrix (Fin κ) (Fin m) (NegaQ q N)) (f : Fin n → MvPolynomial (Fin m) (NegaQ q N))

omit [Fact (NonSquare q r)] in
theorem one_le_two_mul : 1 ≤ N := by
  have := NeZero.pos N
  omega

include hM hb in
/-- Completeness (`ncCoeff_complete`): for `(t; w) ∈ Ξ_{f,n,b−1}` and every path, the executable
honest prover passes the executable verifier, and `((t, x_RP); (w, 1)) ∈ Ξ^fold` of `(f, f_RP)`. -/
theorem ncRqC_complete {cm : Fin κ → NegaQ q N} {w : Fin m → RqC q N}
    (hw : FreshRel (negaNorm q N) A f (b - 1) cm fun j => RqC.toRq (w j))
    (ρ : NCPath (Fq2 q r) (ℓ₀ + ℓ₁)) :
    (ncRqHonestC b idx pos w).accepts b idx ρ = true ∧
      FoldRel (negaNorm q N) A (withRP f (ncFRP bF pos)) (b - 1) 1
        ⟨cm, fun i => RqC.toRq ((ncRqHonestC b idx pos w).xRP ρ i)⟩
        ⟨fun j => RqC.toRq (w j), 1⟩ := by
  have h := ncCoeff_complete (κ := κ) crT bF ctwT one_le_two_mul hM negaNorm_norm_le_iff hb ∅ idx pos A f cm _ hw ρ
  dsimp only at h
  rw [← toSpec_ncRqHonestC] at h
  rw [NCRqProverC.accepts_iff b ∅ idx pos cm, NCRqProverC.toRq_xRP b ∅ idx pos cm]
  exact h

include hM hb in
/-- Completeness on fresh inputs (`ncCoeffGated_fresh`): with selector `1`, the honest run lands in
`Ξ^fold` of DR-004's gated system. -/
theorem ncRqC_fresh {cm : Fin κ → NegaQ q N} {w : Fin m → RqC q N}
    (hw : FreshRel (negaNorm q N) A f (b - 1) cm fun j => RqC.toRq (w j))
    (ρ : NCPath (Fq2 q r) (ℓ₀ + ℓ₁)) :
    (ncRqHonestC b idx pos w).accepts b idx ρ = true ∧
      FoldRel (negaNorm q N) A ((ncCoeffVerifier (κ := κ) crT bF ctwT b S idx pos).gated f) (b - 1) 1
        ⟨cm, fun i => RqC.toRq ((ncRqHonestC b idx pos w).xRPSel 1 ρ i)⟩
        ⟨fun j => RqC.toRq (w j), 1⟩ := by
  have h := RangeVerifier.completeFor_withSel_one _
    (ncCoeff_complete (κ := κ) crT bF ctwT one_le_two_mul hM negaNorm_norm_le_iff hb S idx pos A f) cm _ hw ρ
  rw [← toSpec_ncRqHonestC] at h
  rw [NCRqProverC.accepts_iff b S idx pos cm, NCRqProverC.toRq_xRPSel b S idx pos cm,
    RqC.toRq_one]
  exact h

include hM hb in
/-- Completeness on sub-digit claims (`ncCoeffGated_digit`): for `A w = t` and `‖w‖ ≤ b − 1`, with
selector `0`, the honest run lands in `Ξ^fold` of DR-004's gated system of any `f`. -/
theorem ncRqC_digit {cm : Fin κ → NegaQ q N} {w : Fin m → RqC q N}
    (hw : FreshRel (negaNorm q N) A ![] (b - 1) cm fun j => RqC.toRq (w j))
    (ρ : NCPath (Fq2 q r) (ℓ₀ + ℓ₁)) :
    (ncRqHonestC b idx pos w).accepts b idx ρ = true ∧
      FoldRel (negaNorm q N) A ((ncCoeffVerifier (κ := κ) crT bF ctwT b S idx pos).gated f) (b - 1) 1
        ⟨cm, fun i => RqC.toRq ((ncRqHonestC b idx pos w).xRPSel 0 ρ i)⟩
        ⟨fun j => RqC.toRq (w j), 1⟩ := by
  have h := RangeVerifier.completeFor_withSel_zero _
    (ncCoeff_complete (κ := κ) crT bF ctwT one_le_two_mul hM negaNorm_norm_le_iff hb S idx pos A ![]) (f := f) cm _ hw ρ
  rw [← toSpec_ncRqHonestC] at h
  rw [NCRqProverC.accepts_iff b S idx pos cm, NCRqProverC.toRq_xRPSel b S idx pos cm,
    RqC.toRq_zero]
  exact h

include hM hb in
/-- Soundness (`ncCoeff_sound`): let `2b < |S|`. If an executable prover passes the executable
verifier on every path of the grid and one relaxed opening `(w̄, s)` lies in `Ξ^fold_{B_ext,ϱ}` of
`(f, f_RP)` for `(t, x_RP)` on each, then `(t; w̄) ∈ Ξ_{f,n,b−1}`. -/
theorem ncRqC_sound {S : Finset (Fq2 q r)} (hcard : 2 * b < S.card) (Bext ϱ : ℕ)
    (cm : Fin κ → NegaQ q N) (P : NCRqProverC q r N (ℓ₀ + ℓ₁)) (wbar : Fin m → NegaQ q N) (s : NegaQ q N)
    (h : ∀ ρ ∈ (ncCoeffVerifier (κ := κ) crT bF ctwT b S idx pos).grid, P.accepts b idx ρ = true ∧
      FoldRel (negaNorm q N) A (withRP f (ncFRP bF pos)) Bext ϱ
        ⟨cm, fun i => RqC.toRq (P.xRP ρ i)⟩ ⟨wbar, s⟩) :
    FreshRel (negaNorm q N) A f (b - 1) cm wbar :=
  ncCoeff_sound crT bF ctwT one_le_two_mul hM negaNorm_norm_le_iff hb hcard idx pos A f Bext ϱ cm P.toSpec wbar s fun ρ hρ => by
    obtain ⟨hacc, hrel⟩ := h ρ hρ
    rw [NCRqProverC.accepts_iff b S idx pos cm, NCRqProverC.toRq_xRP b S idx pos cm] at *
    exact ⟨hacc, hrel⟩

include hM hb in
/-- Soundness for one witness: if a coefficient of `w` has centred absolute value at least `b`,
every executable prover fails the verifier or the rows `f_RP` on some path of the grid. -/
theorem ncRqC_rejects {S : Finset (Fq2 q r)} (hcard : 2 * b < S.card)
    (P : NCRqProverC q r N (ℓ₀ + ℓ₁)) {w : Fin m → RqC q N}
    (hw : ¬ ∀ j, RqC.infNorm (w j) ≤ b - 1) :
    ∃ ρ ∈ (ncCoeffVerifier (κ := 0) crT bF ctwT b S idx pos).grid,
      (P.accepts b idx ρ && rowsHold pos w (fun s => ρ.2.2 (Fin.natAdd ℓ₀ s))
        (P.yhat ρ.1 ρ.2.1 ρ.2.2)) = false := by
  by_contra hne
  refine hw fun j => ?_
  have hfresh := ncRqC_sound hM hb idx pos (κ := 0) (0 : Matrix (Fin 0) (Fin m) (NegaQ q N)) ![] hcard
    ((negaNorm q N).vecNorm fun j => RqC.toRq (w j)) 1 Fin.elim0 P (fun j => RqC.toRq (w j)) 1
    fun ρ hρ => by
      have hρ' : (P.accepts b idx ρ && rowsHold pos w (fun s => ρ.2.2 (Fin.natAdd ℓ₀ s))
          (P.yhat ρ.1 ρ.2.1 ρ.2.2)) = true := by
        by_contra h
        exact hne ⟨ρ, hρ, Bool.eq_false_iff.mpr h⟩
      rw [Bool.and_eq_true, rowsHold_iff] at hρ'
      refine ⟨hρ'.1, (negaNorm q N).opNorm_one_le, funext fun i => i.elim0, by rw [one_smul],
        eval_withRP_eq_zero_iff.mpr ⟨fun i => i.elim0, fun a => ?_⟩⟩
      rw [← toRq_ncXC] at hρ'
      exact hρ'.2 a
  rw [RqC.infNorm_eq_negaInfNorm, ← negaNorm_norm]
  exact ((negaNorm q N).vecNorm_le_iff.mp hfresh.2.1) j

end Transfer

end ProtogaLattice.Exec
