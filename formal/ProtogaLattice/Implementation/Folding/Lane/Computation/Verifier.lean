import ProtogaLattice.Implementation.Folding.Stack.Computation.Acc
import ProtogaLattice.Spec.Folding.Stack.FrontEnd
import ProtogaLattice.Spec.Folding.Lane.FrontEnd

/-!
# DR-030: the accumulator, the readings and the verifier on the lane cube, executable

Decision record: `paper/decisions/DR-030-hybrid-encoding.md`, section 3. The spec is
`Spec.Folding.Lane.Acc` and `Spec.Folding.Lane.FrontEnd`, at the instance of `Implementation.Folding.Stack.Computation.Reads`
(`E = Fq2 q r` with the basis `1, u`, `R_q = RqC q N` through `RqC.toRq`, the twists of
`X^N + 1`), a layout `idx` of `M ≥ N` coefficient slots, and the readings' points `bits`.

* `LaneAccC` is the accumulator `(cm, r, λ⃗, μ_0, K, Ŷ, β, e, u)`. The carried point `r` has
  `ℓ₀ + ℓ₁` coordinates, and the multipliers are given by their generators: `r_lo`, `λ⃗`, the
  witness claim's weight `μ_0` and the matrix claims' vectors `K_l ∈ E^N`, dense since DR-030's
  readings of the matrix claims are whole functionals. `toLaneAcc` reads it over `R_q` as the
  spec's `(cm, r, G, Ŷ, β, e, u)` with `G = stackCf bits (laneCfOf idx r_lo μ_0 K) λ⃗`.
* `laneCfOfC` is `laneCfOf` (`laneCfOfC_eq`), and `laneToLinC` is the accumulator's linear
  equation, the spec's read over `R_q` (`toRqLin_laneToLinC`).
* `kCoeffLC`, `laneWt0C`, `laneWtKC` compute the readings' weights `kCoeffL`, `laneWt0` and
  `laneWtK` (`kCoeffLC_eq`, `laneWt0C_eq`, `laneWtKC_eq`), and `laneCfOf` at them is the spec's
  `laneCf` (`laneCfOf_wtC`).
* `laneFinalVC` is the final check on values, `laneFinalV` (`laneFinalVC_eq`), with the public
  term at the whole point.
* `laneHolds`: the verifier's check on one path. It accepts exactly when `laneAccepts` does at the
  accumulator read over `R_q`, for messages of the lengths `laneDeg` (`laneHolds_iff`).
-/

namespace ProtogaLattice.Exec

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK ProtogaLattice.Protocols

/-- The accumulator on the lane cube in generator form `(cm, r, λ⃗, μ_0, K, Ŷ, β, e, u)`: the
carried point `r` of `ℓ₀ + ℓ₁` coordinates, the generators `λ⃗`, `μ_0` and `K` of its
multipliers, and the claim `Ŷ` by its two coordinates. -/
structure LaneAccC (R E : Type) (κ ℓ₀ ℓ₁ s ℓ₂ t N : ℕ) where
  cm : Fin κ → R
  r : Fin (ℓ₀ + ℓ₁) → E
  lam : Fin ℓ₂ → E
  μ0 : E
  K : Fin s → Fin N → E
  Y : Fin 2 → R
  β : Fin t → R
  e : R
  u : R

variable {q r N M : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] {κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

/-- DR-003's basis `bE` of `E = F_q[u]/(u^2 − r)`: `1, u`. -/
local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))

/-- The representative of `R_q` (`Protocols.negaCoeffRep`). -/
local notation "crT" => negaCoeffRep q N

/-- The constant-term identity of `X^N + 1` over `E` (`Protocols.negaCtTwist`). -/
local notation "ctwT" => negaCtTwist (Fq2 q r) N

/-- The ring twist of `X^N + 1` (`Protocols.negaRingTwist`). -/
local notation "rtT" => negaRingTwist q N

/-! ## The accumulator -/

/-- The readings' vectors from their generators, `laneCfOf` with `ê` computed by `eqLoC`. -/
def laneCfOfC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (rlo : Fin ℓ₀ → Fq2 q r) (μ0 : Fq2 q r)
    (K : Fin s → Fin N → Fq2 q r) : Fin (s + 2) → Fin (s + 1) → Fin N → Fq2 q r :=
  Fin.snoc (α := fun _ => Fin (s + 1) → Fin N → Fq2 q r)
    (fun k => Pi.single k (Fin.cases (motive := fun _ => Fin N → Fq2 q r) (eqLoC idx rlo)
      (fun _ t => if (t : ℕ) = 0 then 1 else 0) k))
    (Fin.cases (motive := fun _ => Fin N → Fq2 q r) (fun t => μ0 * eqLoC idx rlo t) K)

omit [NeZero N] in
theorem laneCfOfC_eq (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (rlo : Fin ℓ₀ → Fq2 q r) (μ0 : Fq2 q r)
    (K : Fin s → Fin N → Fq2 q r) : laneCfOfC idx rlo μ0 K = laneCfOf idx rlo μ0 K :=
  rfl

theorem laneMultiplier_coeff (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (lam : Fin ℓ₂ → Fq2 q r)
    (rlo : Fin ℓ₀ → Fq2 q r) (μ0 : Fq2 q r) (K : Fin s → Fin N → Fq2 q r)
    (l : Fin (s + 1)) (t : Fin N) :
    let weight := fun i => eqVal lam (cube (bits i))
    let last := weight (Fin.last (s + 1))
    stackCfC bits (laneCfOfC idx rlo μ0 K) lam l t =
      Fin.cases ((weight 0 + last * μ0) * eqLoC idx rlo t)
        (fun j => last * K j t + if t.val = 0 then weight j.succ.castSucc else 0) l := by
  dsimp only
  rw [stackCfC, Fin.sum_univ_castSucc]
  simp only [laneCfOfC, Fin.snoc_castSucc, Fin.snoc_last]
  rw [Finset.sum_eq_single l (fun k _ hk => by rw [Pi.single_eq_of_ne hk.symm, Pi.zero_apply, mul_zero])
    (fun h => absurd (Finset.mem_univ l) h), Pi.single_eq_same]
  cases l using Fin.cases with
  | zero => simp; ring
  | succ j =>
    by_cases ht : t = 0
    · subst t; simp [add_comm]
    · have hv : t.val ≠ 0 := fun h => ht (Fin.ext h)
      simp [ht, hv]

/-- An executable accumulator read over `R_q`, with the multipliers
`G = stackCf bits (laneCfOf idx r_lo μ_0 K) λ⃗` of its generators. -/
noncomputable def toLaneAcc (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    StackAccInst (NegaQ q N) (Fq2 q r) κ (ℓ₀ + ℓ₁) s N 2 t :=
  ⟨fun i => RqC.toRq (a.cm i), a.r,
    stackCf bits (laneCfOf idx (fun j => a.r (Fin.castAdd ℓ₁ j)) a.μ0 a.K) a.lam,
    fun c => RqC.toRq (a.Y c), fun l => RqC.toRq (a.β l), RqC.toRq a.e, RqC.toRq a.u⟩

/-- The accumulator's linear equation: `ω_{2l+b} = ∑_a pow_a(β) mulCoordCoeff(G_l, b, a)` and
`c_0 = e + ∑_a pow_a(β) Ŷ_a`, with `G` computed from the generators. The `(s + 1) · 2` ring
elements `ω` are tabulated once (`withTab`). -/
def laneToLinC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2) :=
  let G := stackCfC bits (laneCfOfC idx (fun j => a.r (Fin.castAdd ℓ₁ j)) a.μ0 a.K) a.lam
  withTab (fun i => ∑ c : Fin 2, pow a.β c *
      mulCoordCoeffC (G (finProdFinEquiv.symm i).1) (finProdFinEquiv.symm i).2 c) fun ω =>
  ⟨a.r, ω, a.e + ∑ c : Fin 2, pow a.β c * a.Y c, a.u⟩

/-- Reading the linear equation over `R_q` gives the spec's equation of the accumulator read over
`R_q`. -/
theorem toRqLin_laneToLinC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    toRqLin (laneToLinC idx bits a) = (toLaneAcc idx bits a).toLin bF rtT := by
  have hω : ∀ i : Fin ((s + 1) * 2), RqC.toRq ((laneToLinC idx bits a).ω i) =
      ∑ c : Fin 2, pow (fun l => RqC.toRq (a.β l)) c * mulCoordCoeff bF rtT
        (stackCf bits (laneCfOf idx (fun j => a.r (Fin.castAdd ℓ₁ j)) a.μ0 a.K) a.lam
          (finProdFinEquiv.symm i).1) (finProdFinEquiv.symm i).2 c := fun i => by
    show RqC.toRq (∑ c : Fin 2, pow a.β c * mulCoordCoeffC (stackCfC bits
      (laneCfOfC idx (fun j => a.r (Fin.castAdd ℓ₁ j)) a.μ0 a.K) a.lam
        (finProdFinEquiv.symm i).1) (finProdFinEquiv.symm i).2 c) = _
    rw [← RqC.equivRq_apply, map_sum]
    refine sum_congr rfl fun c _ => ?_
    rw [map_mul, RqC.equivRq_apply, RqC.equivRq_apply, toRq_pow, mulCoordCoeffC_eq, stackCfC_eq,
      laneCfOfC_eq]
  simp only [toRqLin, StackAccInst.toLin, hω]
  rw [show (laneToLinC idx bits a).c0 = a.e + ∑ c : Fin 2, pow a.β c * a.Y c from rfl,
    toRq_add_sum_pow]
  rfl

/-! ## The readings' weights -/

/-- Coefficient `t` of the map `p ↦ ct(ê(β_lo) · c · p)`: its value on `X^t`. -/
def kCoeffLC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (c : RqC q N) (βlo : Fin ℓ₀ → Fq2 q r)
    (t : Fin N) : Fq2 q r :=
  ctAtC idx βlo (c * RqC.ofFn fun i => if i = t then 1 else 0)

theorem kCoeffLC_eq (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (c : RqC q N) (βlo : Fin ℓ₀ → Fq2 q r)
    (t : Fin N) : kCoeffLC idx c βlo t = kCoeffL crT ctwT idx (RqC.toRq c) βlo t := by
  have hb : RqC.toRq (RqC.ofFn fun i : Fin N => if i = t then (1 : Fin q) else 0) =
      (negaCoeffRep q N).basisElt t := by
    rw [toRq_ofFn, CoeffRep.basisElt]
    congr 1
    funext k
    by_cases hk : k = t
    · subst hk
      simp [toZ]
    · simp [hk, toZ]
  rw [kCoeffLC, ctAtC_eq, RqC.toRq_mul, hb, kCoeffL, dite_eq_left t.isLt]

/-- `ct(ê(β_lo) · c · p) = ∑_t K_t(c) cf(p)_t`: the reading is the multipliers `kCoeffLC c` on
`p`'s coefficients, one product in `E` a coefficient in place of one in `R_q`. -/
theorem ctAtC_mul_eq_sum (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (c p : RqC q N)
    (βlo : Fin ℓ₀ → Fq2 q r) :
    ctAtC idx βlo (c * p) = ∑ t : Fin N, kCoeffLC idx c βlo t * Fq2.ofBase (p.coeff t) := by
  rw [ctAtC_eq, RqC.toRq_mul, ← sum_kCoeffL_mul crT ctwT idx]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [kCoeffLC_eq, coeff_rep_toRq, ofBase_eq_algebraMap]

/-- The twisted read of `y`: coefficient `0` of `y X^t`, which is `y_0` at `t = 0` and `−y_{N−t}`
after. -/
def twReadC (y : RqC q N) (t : Fin N) : Fin q :=
  if h : t.val = 0 then y.coeff ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩
  else -y.coeff ⟨N - t.val, by have := t.isLt; omega⟩

omit [Fact (NonSquare q r)] in
theorem zcoeff_mul_mono_zero (y : RqC q N) (t : Fin N) :
    RqC.zcoeff (y * RqC.ofFn fun i => if i = t then 1 else 0)
        ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩ = toZ (twReadC y t) := by
  have hm : ∀ j, RqC.zcoeff (RqC.ofFn fun i : Fin N => if i = t then (1 : Fin q) else 0) j =
      if j = t then 1 else 0 := fun j => by
    rw [RqC.zcoeff_ofFn]
    beta_reduce
    by_cases h : j = t
    · rw [ite_eq_left h, ite_eq_left h, toZ_one]
    · rw [ite_eq_right h, ite_eq_right h, toZ_zero]
  rw [RqC.zcoeff_mul]
  simp only [hm, mul_ite, mul_one, mul_zero]
  simp only [ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  unfold twReadC
  by_cases ht : t.val = 0
  · rw [dite_eq_left ht, Finset.sum_eq_single ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩]
    · rw [negaSign_zero (Nat.pos_of_ne_zero (NeZero.ne N)), ht]
      simp only [add_zero, ite_true, show (0 : ℕ) ≠ N from (NeZero.ne N).symm, ite_false,
        Int.cast_one, sub_zero, mul_one]
      rfl
    · intro i _ hi
      rw [negaSign_zero i.isLt, ht, add_zero, ite_eq_right (fun h => hi (Fin.ext h)),
        ite_eq_right (by have := i.isLt; omega), sub_zero, Int.cast_zero, mul_zero]
    · exact fun h => absurd (Finset.mem_univ _) h
  · rw [dite_eq_right ht, Finset.sum_eq_single ⟨N - t.val, by have := t.isLt; omega⟩]
    · rw [negaSign_zero (by have := t.isLt; omega), ite_eq_right (by omega),
        ite_eq_left (by have := t.isLt; simp only; omega), zero_sub, toZ_neg]
      simp only [Int.cast_neg, Int.cast_one, mul_neg, mul_one]
      rfl
    · intro i _ hi
      rw [negaSign_zero i.isLt, ite_eq_right (by omega),
        ite_eq_right (fun h => hi (Fin.ext (by simp only; omega))), sub_zero, Int.cast_zero,
        mul_zero]
    · exact fun h => absurd (Finset.mem_univ _) h

/-- `K_t(c) = ct(ê(β_lo) · c · X^t)` is the twisted read of `tw(a) · c` in each coordinate, for
`a` the coordinate's vector of `ê(β_lo)`: two products in `R_q` give `K(c)` at every `t`. -/
theorem kCoeffLC_eq_twRead (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (c : RqC q N) (βlo : Fin ℓ₀ → Fq2 q r)
    (t : Fin N) :
    kCoeffLC idx c βlo t =
      ⟨twReadC (negaTwRC (fun j => (eqLoC idx βlo j).re) * c) t,
        twReadC (negaTwRC (fun j => (eqLoC idx βlo j).im) * c) t⟩ := by
  have hk : kCoeffLC idx c βlo t = ∑ j : Fin N, eqLoC idx βlo j *
      Fq2.ofBase ((c * RqC.ofFn fun i : Fin N => if i = t then (1 : Fin q) else 0).coeff j) := by
    rw [kCoeffLC, ctAtC, derivedClaim]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [liftCoeff]
    congr 1
    refine Fq2.ext' rfl ?_
    show (0 : RqC q N).coeff j = 0
    exact RqC.coeff_ofFn _ _
  -- `∑_j a_j p_j` is coefficient `0` of `tw(a) · p`, and `tw(a) · p = (tw(a) · c) X^t`.
  have hread : ∀ a : Fin N → Fin q, ∑ j : Fin N, toZ (a j) *
      toZ ((c * RqC.ofFn fun i : Fin N => if i = t then (1 : Fin q) else 0).coeff j) =
      toZ (twReadC (negaTwRC a * c) t) := fun a => by
    rw [← zcoeff_mul_mono_zero, mul_assoc,
      (RqC.toRq_eq_iff (x := negaTwRC a * (c * RqC.ofFn fun i : Fin N =>
        if i = t then (1 : Fin q) else 0))).mp rfl, RqC.toRq_mul, negaTwRC_eq,
      show (⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩ : Fin N) = 0 from rfl, Math.cf_negaTwR_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [RqC.cf_toRq]
    rfl
  apply Fq2.toQA_injective
  rw [hk, ← Fq2.equivQA_apply, map_sum]
  ext
  · rw [← QuadraticAlgebra.reₗ_apply, map_sum, Fq2.re_toQA, ← hread]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [QuadraticAlgebra.reₗ_apply, map_mul, Fq2.equivQA_apply, Fq2.equivQA_apply,
      QuadraticAlgebra.re_mul]
    simp [Fq2.ofBase, toZ_zero]
  · rw [← QuadraticAlgebra.imₗ_apply, map_sum, Fq2.im_toQA, ← hread]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [QuadraticAlgebra.imₗ_apply, map_mul, Fq2.equivQA_apply, Fq2.equivQA_apply,
      QuadraticAlgebra.im_mul]
    simp [Fq2.ofBase, toZ_zero]

/-- The accumulator's weight on the witness claim at `ρ`,
`μ_0 = ∑_a K̃_{0,a}(ρ_lo) ẽ_a(ρ_hi)` with `ẽ_a` at `r_hi`. -/
def laneWt0C (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (L : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (βlo : Fin ℓ₀ → Fq2 q r)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) : Fq2 q r :=
  ∑ a : Fin 2, kTildeLC idx (L.ω (finProdFinEquiv (0, a))) βlo (fun j => ρ (Fin.castAdd ℓ₁ j)) *
    eTildeC (fun k => L.r (Fin.natAdd ℓ₀ k)) (fun j => ρ (Fin.natAdd ℓ₀ j)) a

theorem laneWt0C_eq (hM : N ≤ M) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (L : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (βlo : Fin ℓ₀ → Fq2 q r)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) :
    laneWt0C idx L βlo ρ = laneWt0 crT ctwT idx bF (toRqLin L) βlo ρ := by
  simp only [laneWt0C, laneWt0, kTildeLC_eq hM, eTildeC_eq]
  rfl

/-- The accumulator's vector on matrix claim `l + 1` at `ρ`,
`K_{l,t} = ∑_a ẽ_a(ρ) kCoeffL(ω_{l+1,a}, β_lo)_t` with `ẽ_a` at `r`. -/
def laneWtKC (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (L : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (βlo : Fin ℓ₀ → Fq2 q r)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (l : Fin s) (t : Fin N) : Fq2 q r :=
  ∑ a : Fin 2, eTildeC L.r ρ a * kCoeffLC idx (L.ω (finProdFinEquiv (l.succ, a))) βlo t

theorem laneWtKC_eq (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (L : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (βlo : Fin ℓ₀ → Fq2 q r)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) :
    laneWtKC idx L βlo ρ = laneWtK crT ctwT idx bF (toRqLin L) βlo ρ := by
  funext l t
  simp only [laneWtKC, laneWtK, eTildeC_eq, kCoeffLC_eq]
  rfl

/-- The output multipliers' generators at `ρ`, `ρ_lo`, `μ_0 = laneWt0C` and `K = laneWtKC` of the
input's linear equation, give the spec's readings `laneCf`, for a layout of `M ≥ N` slots. -/
theorem laneCfOf_wtC (hM : N ≤ M) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (βlo : Fin ℓ₀ → Fq2 q r) (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) :
    laneCfOf idx (fun j => ρ (Fin.castAdd ℓ₁ j)) (laneWt0C idx (laneToLinC idx bits a) βlo ρ)
        (laneWtKC idx (laneToLinC idx bits a) βlo ρ) =
      laneCf crT ctwT idx bF ((toLaneAcc idx bits a).toLin bF rtT) βlo ρ := by
  rw [laneWt0C_eq hM, laneWtKC_eq, toRqLin_laneToLinC]
  rfl

/-! ## The final check and the verifier -/

/-- The final check on the values `v_1` of the fresh input's readings and `v_0` of the
accumulator's: `eq(ρ, α)(NC(v_{1,0}) + γ ∑_j c_j ∏_{l ∈ S_j} (v_{1,l} + P_l(ρ))) + γ² v_0`, for
the CCS `cs` on the lane cube with the public values `x`. -/
def laneFinalVC (b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (γ : Fq2 q r)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (v1 : Fin (s + 1) → Fq2 q r) (v0 : Fq2 q r) : Fq2 q r :=
  eqVal α ρ * (ncTheta b 1 (fun _ : Fin 1 => v1 0) +
    γ * combineC cs fun l => v1 l.succ + pubValC cs x ρ l) +
  γ ^ 2 * v0

omit [NeZero N] in
theorem laneFinalVC_eq (b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (γ : Fq2 q r)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (v1 : Fin (s + 1) → Fq2 q r) (v0 : Fq2 q r) :
    laneFinalVC b cs x α γ ρ v1 v0 = laneFinalV b cs.toSpec cs.pubSet (cs.pubVals x) α γ ρ v1 v0 := by
  simp only [laneFinalVC, laneFinalV, combineC_eq, pubValC_eq]

/-- The verifier's check on the messages `ms`, the values `v_1`, `v_0` and the claims `Ŷ_1`,
`Ŷ_0` at the challenges `(α, β_lo, γ, ρ, λ⃗)`, for the input accumulator `a` and the CCS `cs` on
the lane cube with the public values `x`: the claims run from `γ² v_acc`, the last one is
`laneFinalVC` on `v_{1,0}, …, v_{1,s}` and `v_{0,s+1}`, and
`ct(Ŷ_i) = ∑_k eq(λ⃗, bits(k)) v_{i,k}` for both instances. -/
def laneHolds (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (b : ℕ)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r) (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (lam : Fin ℓ₂ → Fq2 q r)
    (ms : Fin (ℓ₀ + ℓ₁) → List (Fq2 q r)) (v1 v0 : Fin (s + 2) → Fq2 q r)
    (Y1 Y0 : Fin 2 → RqC q N) : Bool :=
  decide (roundClaim ms ρ (γ ^ 2 * vAccLC idx βlo (laneToLinC idx bits a).c0) (ℓ₀ + ℓ₁) le_rfl =
      laneFinalVC b cs x α γ ρ (fun l => v1 l.castSucc) (v0 (Fin.last _))) &&
    decide (ctRC Y1 = ∑ k, eqVal lam (cube (bits k)) * v1 k) &&
    decide (ctRC Y0 = ∑ k, eqVal lam (cube (bits k)) * v0 k)

/-- The executable check accepts exactly when the spec's verifier on one path, `laneAccepts` at
the input accumulator read over `R_q`, accepts the recovered round polynomials, for messages of
the lengths `laneDeg`. -/
theorem laneHolds_iff {b : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q) (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (lam : Fin ℓ₂ → Fq2 q r) {ms : Fin (ℓ₀ + ℓ₁) → List (Fq2 q r)}
    (hms : ∀ i, (ms i).length = laneDeg (ℓ₀ + ℓ₁) b cs.degree i) (v1 v0 : Fin (s + 2) → Fq2 q r)
    (Y1 Y0 : Fin 2 → RqC q N) :
    laneHolds idx bits b cs x a α βlo γ ρ lam ms v1 v0 Y1 Y0 = true ↔
      laneAccepts crT ctwT idx bF rtT bits b cs.toSpec cs.pubSet (cs.pubVals x)
        (toLaneAcc idx bits a) α βlo γ ρ lam
        (fun i => (roundPolys ms ρ (γ ^ 2 * vAccLC idx βlo (laneToLinC idx bits a).c0) i).toPoly)
        v1 v0 (fun c => RqC.toRq (Y1 c)) (fun c => RqC.toRq (Y0 c)) := by
  have hpos : ∀ i, 0 < laneDeg (ℓ₀ + ℓ₁) b cs.degree i := fun i => by
    simp only [laneDeg]
    omega
  have hv : vAccL crT ctwT idx βlo ((toLaneAcc idx bits a).toLin bF rtT).c0 =
      vAccLC idx βlo (laneToLinC idx bits a).c0 := by
    rw [← toRqLin_laneToLinC, vAccLC_eq]
    rfl
  rw [laneHolds, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_iff, decide_eq_true_iff,
    decide_eq_true_iff, laneAccepts, FqCCS.degree_toSpec, hv, reducedClaim_roundPolys,
    laneFinalVC_eq, ctRC_eq, ctRC_eq]
  exact ⟨fun ⟨⟨h1, h2⟩, h3⟩ => ⟨roundChecksAt_roundPolys (fun i => ⟨hms i, hpos i⟩) ρ _, h1, h2, h3⟩,
    fun ⟨_, h1, h2, h3⟩ => ⟨⟨h1, h2⟩, h3⟩⟩

end ProtogaLattice.Exec
