import ProtogaLattice.Implementation.FPrime.TwoSlot.AccVerifier
import ProtogaLattice.Proofs.Circuits.Gadgets.KExpr
import ProtogaLattice.Proofs.Accumulation.Hash.FirstRound
import ProtogaLattice.Proofs.Accumulation.Hash.Family

/-!
# The decision's formulas are the specification's decision

Roadmap of variant R, unit U5b. The differences `accChecks` of
`Implementation.FPrime.TwoSlot.AccVerifier` vanish exactly when the new claim is the step's output
claim and `HashAccumulation.StepAccepts` holds, at any values of the formulas' names that read a
statement, a new instance, a proof and challenges. No circuit appears here.

* `sum_cube_pad`, `sum_cube_points`: a sum over the cube of a padded family, and of the
  `1 + s + t` evaluation claims, by index.
* `KExpr.eval_sumE`, `eval_prodE`, `eval_hornerE`, `KExpr.roundChecks_zero_iff`: the values of
  sums, products and Horner's rule, and `roundChecks` against `roundsAccept`.
* `AccReads`: the values of the names read `x`, `new`, `π` and `ch`, with the tables `eqTab` of
  `γ`, `τ` and `ξ`.
* `AccReads.accChecks_zero_iff`: under `AccReads`, every difference is `0` exactly when
  `new.claim = outClaim …` and `StepAccepts` holds on `CompiledStep.opened`.
-/

namespace ProtogaLattice.Exec.Circuit

open FormalCircuit RoK RoK.Code RoK.HashTree Protocols Protocols.HashAccumulation Compression.Lib Finset

local notation "Q" => Params.v1Modulus

/-! ## Sums on the cube -/

section Cube

variable {M α : Type*} [AddCommMonoid M]

theorem sum_cube_binEquiv (n : ℕ) (G : ℕ → M) :
    ∑ i : Fin n → Bool, G (binEquiv n i).val = ∑ j : Fin (2 ^ n), G j :=
  Equiv.sum_comp (binEquiv n) fun j => G j.val

theorem sum_fin_dite {N l : ℕ} (hl : l ≤ N) (G : ℕ → α → M) (fill : α) (v : Fin l → α) :
    ∑ j : Fin N, G j (if h : j.val < l then v ⟨j.val, h⟩ else fill) =
      ∑ j : Fin l, G j (v j) + ∑ n : Fin (N - l), G (l + n) fill := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hl
  rw [Fin.sum_univ_add, Nat.add_sub_cancel_left]
  congr 1
  · refine sum_congr rfl fun j _ => ?_
    rw [dite_eq_left (by simp)]
    rfl
  · refine sum_congr rfl fun j _ => ?_
    rw [dite_eq_right (by simp)]
    rfl

/-- A sum over the cube of a family padded from `l₁ + l₂` values: the first `l₁`, the next `l₂`,
and the padding. -/
theorem sum_cube_pad {l₁ l₂ lam : ℕ} (h : l₁ + l₂ ≤ 2 ^ lam) (G : ℕ → α → M) (fill : α)
    (a : Fin l₁ → α) (b : Fin l₂ → α) :
    ∑ i : Fin lam → Bool, G (binEquiv lam i).val (padCube fill (Fin.append a b) i) =
      ∑ j : Fin l₁, G j (a j) + ∑ j : Fin l₂, G (l₁ + j) (b j) +
        ∑ n : Fin (2 ^ lam - (l₁ + l₂)), G (l₁ + l₂ + n) fill := by
  have h₁ := sum_cube_binEquiv lam fun j =>
    G j (if h : j < l₁ + l₂ then Fin.append a b ⟨j, h⟩ else fill)
  rw [show (∑ i : Fin lam → Bool, G (binEquiv lam i).val (padCube fill (Fin.append a b) i)) = _
    from h₁, sum_fin_dite h G fill (Fin.append a b), Fin.sum_univ_add]
  simp only [Fin.append_left, Fin.append_right, Fin.val_castAdd, Fin.val_natAdd]

/-- A sum over the cube of `1 + s + t` values in the binary order: the first `1 + s` and the
last `t`. -/
theorem sum_cube_points {s t ρ : ℕ} (h : 1 + s + t = 2 ^ ρ) (G : ℕ → α → M) (a : Fin (1 + s) → α)
    (b : Fin t → α) :
    ∑ i : Fin ρ → Bool, G (binEquiv ρ i).val (Fin.append a b (Fin.cast h.symm (binEquiv ρ i))) =
      ∑ n : Fin (1 + s), G n (a n) + ∑ j : Fin t, G (1 + s + j) (b j) := by
  have key : ∀ (N : ℕ) (hN : N = 2 ^ ρ) (v : Fin N → α),
      ∑ i : Fin ρ → Bool, G (binEquiv ρ i).val (v (Fin.cast hN.symm (binEquiv ρ i))) =
        ∑ j : Fin N, G j (v j) := by
    intro N hN v
    subst hN
    exact Equiv.sum_comp (binEquiv ρ) fun j => G j.val (v j)
  rw [key _ h, Fin.sum_univ_add]
  simp only [Fin.append_left, Fin.append_right, Fin.val_castAdd, Fin.val_natAdd]

theorem append_const {β : Type*} (c : β) (a b : ℕ) :
    Fin.append (fun _ : Fin a => c) (fun _ : Fin b => c) = fun _ => c :=
  funext fun i => Fin.addCases (fun j => by rw [Fin.append_left]) (fun j => by rw [Fin.append_right]) i

end Cube

/-! ## Values of formulas -/

namespace KExpr

variable {r : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] {ι σ : Type}
  (vK : ι → Fq4 Q r) (vF : σ → Fin Q)

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem eval_sumE (l : List (KExpr ι σ)) : (sumE l).eval vK vF = (l.map (eval vK vF)).sum := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [List.map_cons, List.sum_cons, ← ih]
    rfl

theorem eval_sumE_ofFn {n : ℕ} (f : Fin n → KExpr ι σ) :
    (sumE (List.ofFn f)).eval vK vF = ∑ i, (f i).eval vK vF := by
  rw [eval_sumE, List.map_ofFn, List.sum_ofFn]
  rfl

theorem eval_prodE {one : KExpr ι σ} (hone : one.eval vK vF = 1) :
    ∀ l : List (KExpr ι σ), (prodE one l).eval vK vF = (l.map (eval vK vF)).prod
  | [] => hone
  | [a] => by simp [prodE]
  | a :: b :: l => by
    simp only [prodE, eval, eval_prodE hone (b :: l), List.map_cons, List.prod_cons]

theorem eval_prodE_ofFn {one : KExpr ι σ} (hone : one.eval vK vF = 1) {n : ℕ}
    (f : Fin n → KExpr ι σ) : (prodE one (List.ofFn f)).eval vK vF = ∏ i, (f i).eval vK vF := by
  rw [eval_prodE vK vF hone, List.map_ofFn, List.prod_ofFn]
  rfl

theorem eval_hornerE (x : KExpr ι σ) : ∀ l : List (KExpr ι σ),
    (hornerE x l).eval vK vF =
      (l.map (eval vK vF)).foldr (fun a acc => a + x.eval vK vF * acc) 0
  | [] => rfl
  | [a] => by simp [hornerE]
  | a :: b :: l => by
    rw [hornerE, eval, eval, eval_hornerE x (b :: l)]
    rfl

theorem foldr_horner {K : Type*} [CommSemiring K] (c : K) : ∀ {n : ℕ} (f : Fin n → K),
    (List.ofFn f).foldr (fun a acc => a + c * acc) 0 = ∑ i : Fin n, f i * c ^ (i : ℕ)
  | 0, _ => by simp
  | n + 1, f => by
    rw [List.ofFn_succ, List.foldr_cons, foldr_horner c, Fin.sum_univ_succ, Finset.mul_sum]
    simp only [Fin.val_zero, pow_zero, mul_one, Fin.val_succ, pow_succ]
    congr 1
    exact sum_congr rfl fun i _ => by ring

/-- **The differences of a sum-check's decision vanish exactly when `roundsAccept` holds** of
the formulas' values. -/
theorem roundChecks_zero_iff {D : ℕ} : ∀ (n : ℕ) (msgs : Fin n → Fin (D + 1) → KExpr ι σ)
    (pt : Fin n → KExpr ι σ) (claim final : KExpr ι σ),
    (∀ e ∈ roundChecks n msgs pt claim final, e.eval vK vF = 0) ↔
      roundsAccept n (fun j d => (msgs j d).eval vK vF) (fun j => (pt j).eval vK vF)
        (claim.eval vK vF) (final.eval vK vF)
  | 0, _, _, claim, final => by
    simp only [roundChecks, List.mem_singleton, forall_eq, eval, sub_eq_zero, roundsAccept]
  | n + 1, msgs, pt, claim, final => by
    rw [roundChecks, List.forall_mem_cons, roundChecks_zero_iff n, roundsAccept]
    refine and_congr ?_ ?_
    · rw [coeffPoly_check]
      simp only [eval, eval_sumE_ofFn, sub_eq_zero]
    · rw [eval_hornerE, List.map_ofFn, foldr_horner, coeffPoly_eval]
      rfl

end KExpr

/-! ## The decision -/

section Decision

variable {r m κ k ν lam l₂ s t ρ : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 m κ k ν lam l₂ s t ρ)

/-- **The values `vK` and `vF` of the decision's names read** the statement `x`, the new
instance `new`, the proof `π` and the challenges `ch`, with the three tables of `eq`. -/
structure AccReads (x : Z.Statement) (new : AccInstance Z.acc.Digest (Fq4 Q r) m κ ν)
    (π : Z.Proof)
    (ch : (Fin Z.fresh.width → Fin m → Fq4 Q r) × StepChallenges (Fq4 Q r) lam ν t ρ)
    (vK : AccK Z.fresh.width m κ ν lam l₂ t ρ Z.step.roundDegree → Fq4 Q r)
    (vF : AccF Z.fresh.width κ ν t → Fin Q) : Prop where
  one : vK .one = 1
  eta0 : vK .eta0 = (dummyClaim Z.step.system : Claim (Fq4 Q r) m κ ν).η
  oα : ∀ i c, vK (.oα i c) = (x.olds i).claim.α c
  oμ : ∀ i, vK (.oμ i) = (x.olds i).claim.μ
  oτ : ∀ i c, vK (.oτ i c) = (x.olds i).claim.τ c
  ox : ∀ i c, vK (.ox i c) = (x.olds i).claim.x c
  oη : ∀ i, vK (.oη i) = (x.olds i).claim.η
  nα : ∀ c, vK (.nα c) = new.claim.α c
  nμ : vK .nμ = new.claim.μ
  nτ : ∀ c, vK (.nτ c) = new.claim.τ c
  nx : ∀ c, vK (.nx c) = new.claim.x c
  nη : vK .nη = new.claim.η
  μs : ∀ j, vK (.μs j) = π.μs j
  first : ∀ j d, vK (.first j d) = π.first j d
  ν₀ : vK .ν₀ = π.ν₀
  second : ∀ j d, vK (.second j d) = π.second j d
  sym : ∀ j i, vK (.sym j i) = Z.coords.symm (π.oldOpen j i).1
  τs : ∀ j c, vK (.τs j c) = ch.1 j c
  τ : ∀ i, vK (.τ i) = ch.2.τ i
  ω : vK .ω = ch.2.ω
  γ : ∀ i, vK (.γ i) = ch.2.γ i
  ξ : ∀ i, vK (.ξ i) = ch.2.ξ i
  α : ∀ c, vK (.α c) = ch.2.α c
  eγ : ∀ n, vK (.eγ n) = (eqTab lam ch.2.γ).getD n 0
  eτ : ∀ n, vK (.eτ n) = (eqTab lam ch.2.τ).getD n 0
  eξ : ∀ n, vK (.eξ n) = (eqTab ρ ch.2.ξ).getD n 0
  pub : ∀ j c, toZ (vF (.pub j c)) = x.xs j c
  leaf : ∀ j i, toZ (vF (.leaf j i)) = (π.freshOpen j).1 i
  bit : ∀ j c, vF (.bit j c) = if ch.2.shift j c then 1 else 0

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem scale_eq_algebraMap (c : Fin Q) (y : Fq4 Q r) :
    Fq4.scale c y = algebraMap (ZMod Q) (Fq4 Q r) (toZ c) * y := by
  rw [Fq4.algebraMap_toZ, Fq4.ofBase_mul]

theorem outClaim_eq_iff (c : Claim (Fq4 Q r) m κ ν)
    (cs : (Fin lam → Bool) → Claim (Fq4 Q r) m κ ν) (γ : Fin lam → Fq4 Q r)
    (α : Fin ν → Fq4 Q r) :
    c = outClaim cs γ α c.μ c.η ↔
      c.α = α ∧ c.τ = (mlFold γ fun i => (cs i).τ) ∧ c.x = mlFold γ fun i => (cs i).x := by
  cases c
  simp [outClaim]

variable {Z} {x : Z.Statement} {new : AccInstance Z.acc.Digest (Fq4 Q r) m κ ν} {π : Z.Proof}
  {ch : (Fin Z.fresh.width → Fin m → Fq4 Q r) × StepChallenges (Fq4 Q r) lam ν t ρ}
  {vK : AccK Z.fresh.width m κ ν lam l₂ t ρ Z.step.roundDegree → Fq4 Q r}
  {vF : AccF Z.fresh.width κ ν t → Fin Q} (R : AccReads Z x new π ch vK vF)

include R

open KExpr

/-- A fold by `γ` of a coordinate of the step's claims: the fresh claims, the old claims and the
dummy claims. -/
theorem AccReads.fold_claims (f : Claim (Fq4 Q r) m κ ν → Fq4 Q r) :
    ∑ i, eqVal (cube i) ch.2.γ * f (Z.claims x π.μs ch.1 i) =
      ∑ j : Fin Z.fresh.width,
          vK (.eγ j) * f ⟨0, π.μs j, ch.1 j, liftWord (Fq4 Q r) (x.xs j), 0⟩ +
        ∑ i : Fin l₂, vK (.eγ (Z.fresh.width + i)) * f (x.olds i).claim +
        ∑ n : Fin (2 ^ lam - (Z.fresh.width + l₂)),
          vK (.eγ (Z.fresh.width + l₂ + n)) * f (dummyClaim Z.step.system) := by
  rw [← sum_cube_pad Z.step.fits (fun n c => vK (.eγ n) * f c)]
  exact sum_congr rfl fun i _ => by rw [R.eγ, eqTab_getD]; rfl

theorem AccReads.chkAlpha_iff :
    (∀ e ∈ chkAlpha Z.fresh.width m κ ν lam l₂ t ρ Z.step.roundDegree, e.eval vK vF = 0) ↔
      new.claim.α = ch.2.α := by
  simp only [chkAlpha, List.forall_mem_ofFn_iff, eval, R.nα, R.α, sub_eq_zero]
  exact funext_iff.symm

theorem AccReads.chkTau_iff :
    (∀ e ∈ chkTau Z.fresh.width m κ ν lam l₂ t ρ Z.step.roundDegree, e.eval vK vF = 0) ↔
      new.claim.τ = mlFold ch.2.γ fun i => (Z.claims x π.μs ch.1 i).τ := by
  simp only [chkTau, List.forall_mem_ofFn_iff, eval, eval_sumE_ofFn, R.nτ, R.τs, R.oτ,
    sub_eq_zero, funext_iff, mlFold_apply]
  refine forall_congr' fun c => ?_
  rw [R.fold_claims fun cl => cl.τ c]
  simp [dummyClaim]

theorem AccReads.chkX_iff :
    (∀ e ∈ chkX Z.fresh.width m κ ν lam l₂ t ρ Z.step.roundDegree, e.eval vK vF = 0) ↔
      new.claim.x = mlFold ch.2.γ fun i => (Z.claims x π.μs ch.1 i).x := by
  simp only [chkX, List.forall_mem_ofFn_iff, eval, eval_sumE_ofFn, R.nx, R.ox, R.pub,
    scale_eq_algebraMap, sub_eq_zero, funext_iff, mlFold_apply]
  refine forall_congr' fun c => ?_
  rw [R.fold_claims fun cl => cl.x c]
  simp [dummyClaim, liftWord, mul_comm]

theorem AccReads.eval_target₁ :
    (target₁ Z.fresh.width m κ ν lam l₂ t ρ Z.step.roundDegree).eval vK vF =
      firstTarget ch.2.τ ch.2.ω (Z.claims x π.μs ch.1) := by
  have h := sum_cube_pad Z.step.fits (fun n (c : Claim (Fq4 Q r) m κ ν) =>
    vK (.eτ n) * (c.μ + ch.2.ω * c.η)) (dummyClaim Z.step.system)
    (fun j => (⟨0, π.μs j, ch.1 j, liftWord (Fq4 Q r) (x.xs j), 0⟩ : Claim (Fq4 Q r) m κ ν))
    fun j => (x.olds j).claim
  have h' : firstTarget ch.2.τ ch.2.ω (Z.claims x π.μs ch.1) = _ :=
    (sum_congr rfl fun i _ => by rw [R.eτ, eqTab_getD, eqVal_comm]; rfl).trans h
  rw [h']
  simp only [target₁, eval, eval_sumE_ofFn, R.μs, R.oμ, R.ω, R.oη, R.eta0, dummyClaim,
    Finset.sum_mul, mul_zero, add_zero, zero_add]

theorem AccReads.eval_eqValE {n : ℕ}
    (a b : Fin n → KExpr (AccK Z.fresh.width m κ ν lam l₂ t ρ Z.step.roundDegree)
      (AccF Z.fresh.width κ ν t)) :
    (eqValE Z.fresh.width m κ ν lam l₂ t ρ Z.step.roundDegree a b).eval vK vF =
      eqVal (fun c => (a c).eval vK vF) fun c => (b c).eval vK vF := by
  rw [eqValE, eval_prodE_ofFn vK vF (one := KExpr.leaf AccK.one) R.one, eqVal]
  refine prod_congr rfl fun c _ => ?_
  simp only [eval, R.one]
  ring

theorem AccReads.eval_final₁ :
    (final₁ Z.fresh.width m κ ν lam l₂ t ρ Z.step.roundDegree).eval vK vF =
      eqVal ch.2.τ ch.2.γ * (π.ν₀ + ch.2.ω * new.claim.η) := by
  rw [final₁, eval, R.eval_eqValE]
  simp only [eval, R.τ, R.γ, R.ν₀, R.ω, R.nη]

theorem AccReads.eval_openedE (j : Fin t) :
    (openedE Z.fresh.width m κ ν lam l₂ t ρ Z.step.roundDegree j).eval vK vF =
      mlFold ch.2.γ (Z.opened π j) := by
  have h := sum_cube_pad Z.step.fits (fun n (c : Fq4 Q r) => vK (.eγ n) * c) 0
    (fun i => algebraMap (ZMod Q) (Fq4 Q r) ((π.freshOpen j).1 i))
    fun i => Z.coords.symm (π.oldOpen j i).1
  have h' : mlFold ch.2.γ (Z.opened π j) = _ :=
    (sum_congr rfl fun i _ => by rw [R.eγ, eqTab_getD, smul_eq_mul]; rfl).trans h
  rw [h']
  simp only [openedE, eval, eval_sumE_ofFn, R.leaf, R.sym, scale_eq_algebraMap, mul_zero,
    sum_const_zero, add_zero]
  congr 1
  exact sum_congr rfl fun i _ => mul_comm _ _

theorem AccReads.eval_target₂ :
    (target₂ Z.fresh.width m κ ν lam l₂ s t ρ Z.step.roundDegree).eval vK vF =
      secondTarget ch.2.ξ
        (evalValues Z.step.points π.ν₀ fun j => mlFold ch.2.γ (Z.opened π j)) := by
  have h := sum_cube_points Z.step.points (fun n (c : Fq4 Q r) => vK (.eξ n) * c)
    (fun _ => π.ν₀) fun j => mlFold ch.2.γ (Z.opened π j)
  have h' : secondTarget ch.2.ξ
      (evalValues Z.step.points π.ν₀ fun j => mlFold ch.2.γ (Z.opened π j)) = _ :=
    (sum_congr rfl fun i _ => by
      rw [R.eξ, eqTab_getD, evalValues, append_const]).trans h
  rw [h']
  simp only [target₂, headξ, eval, eval_sumE_ofFn, R.ν₀, R.eval_openedE, Finset.sum_mul]

theorem AccReads.eval_zeta0 (c : Fin ν) :
    (zeta0 Z.fresh.width m κ ν lam l₂ t ρ Z.step.roundDegree c).eval vK vF =
      foldPoint ch.2.γ (Z.claims x π.μs ch.1) c := by
  rw [foldPoint, mlFold_apply, R.fold_claims fun cl => cl.α c]
  simp [zeta0, eval, eval_sumE_ofFn, R.oα, dummyClaim]

theorem AccReads.eval_bitEqE (j : Fin t) :
    (bitEqE Z.fresh.width m κ ν lam l₂ t ρ Z.step.roundDegree j).eval vK vF =
      eqVal (cube (ch.2.shift j)) ch.2.α := by
  rw [bitEqE, eval_prodE_ofFn vK vF (one := KExpr.leaf AccK.one) R.one, eqVal_cube]
  refine prod_congr rfl fun c _ => ?_
  simp only [eval, R.one, R.α, R.bit, scale_eq_algebraMap]
  cases ch.2.shift j c <;> simp [toZ_zero, toZ_one]

theorem AccReads.eval_final₂ :
    (final₂ Z.fresh.width m κ ν lam l₂ s t ρ Z.step.roundDegree).eval vK vF =
      new.claim.μ * eqStar ch.2.ξ
        (stepPoints Z.step.points (Z.claims x π.μs ch.1) ch.2.γ ch.2.shift) ch.2.α := by
  have h := sum_cube_points Z.step.points
    (fun n (p : Fin ν → Fq4 Q r) => vK (.eξ n) * eqVal p ch.2.α)
    (fun _ => foldPoint ch.2.γ (Z.claims x π.μs ch.1)) fun j => cube (ch.2.shift j)
  have h' : eqStar ch.2.ξ
      (stepPoints Z.step.points (Z.claims x π.μs ch.1) ch.2.γ ch.2.shift) ch.2.α = _ :=
    (sum_congr rfl fun i _ => by
      rw [R.eξ, eqTab_getD, stepPoints, evalPoints, append_const]).trans h
  rw [h']
  simp only [final₂, headξ, eval, eval_sumE_ofFn, R.nμ, R.eval_eqValE, R.α, R.eval_zeta0,
    R.eval_bitEqE, Finset.sum_mul]

/-- **The decision's differences vanish exactly when the specification decides**: the new claim
is the step's output claim and `StepAccepts` holds on the opened symbols. -/
theorem AccReads.accChecks_zero_iff :
    (∀ e ∈ accChecks Z.fresh.width m κ ν lam l₂ s t ρ Z.step.roundDegree, e.eval vK vF = 0) ↔
      new.claim = outClaim (Z.claims x π.μs ch.1) ch.2.γ ch.2.α new.claim.μ new.claim.η ∧
        HashAccumulation.StepAccepts Z.step (Z.claims x π.μs ch.1)
          ⟨π.first, 0, π.ν₀, new.claim.η, π.second, new.claim.μ⟩ ch.2 (Z.opened π) := by
  have hfirst : (fun (j : Fin lam) (d : Fin (Z.step.roundDegree + 1)) =>
      (KExpr.leaf (AccK.first j d) : KExpr _ (AccF Z.fresh.width κ ν t)).eval vK vF) = π.first :=
    funext fun j => funext fun d => R.first j d
  have hsecond : (fun (j : Fin ν) (d : Fin 3) =>
      (KExpr.leaf (AccK.second j d) : KExpr (AccK Z.fresh.width m κ ν lam l₂ t ρ Z.step.roundDegree)
        (AccF Z.fresh.width κ ν t)).eval vK vF) = π.second :=
    funext fun j => funext fun d => R.second j d
  have hγ : (fun j : Fin lam => (KExpr.leaf (AccK.γ j) : KExpr
      (AccK Z.fresh.width m κ ν lam l₂ t ρ Z.step.roundDegree)
        (AccF Z.fresh.width κ ν t)).eval vK vF) = ch.2.γ := funext R.γ
  have hα : (fun j : Fin ν => (KExpr.leaf (AccK.α j) : KExpr
      (AccK Z.fresh.width m κ ν lam l₂ t ρ Z.step.roundDegree)
        (AccF Z.fresh.width κ ν t)).eval vK vF) = ch.2.α := funext R.α
  rw [outClaim_eq_iff, HashAccumulation.StepAccepts, accChecks]
  simp only [List.forall_mem_append]
  rw [R.chkAlpha_iff, R.chkTau_iff, R.chkX_iff, roundChecks_zero_iff, roundChecks_zero_iff,
    R.eval_target₁, R.eval_final₁, R.eval_target₂, R.eval_final₂, hfirst, hsecond, hγ, hα]
  exact ⟨fun ⟨⟨⟨⟨a, b⟩, c⟩, r₁⟩, r₂⟩ => ⟨⟨a, b, c⟩, r₁, r₂⟩,
    fun ⟨⟨a, b, c⟩, r₁, r₂⟩ => ⟨⟨⟨⟨a, b⟩, c⟩, r₁⟩, r₂⟩⟩

end Decision

end ProtogaLattice.Exec.Circuit
