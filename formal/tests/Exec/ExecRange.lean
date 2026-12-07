import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# DR-003's range proof as an executable reference

DR-002 item 5 (`paper/decisions/DR-002-v1-scope.md`) asks for an executable reference with proofs
that it computes the specified verifier and honest prover. The spec is DR-003's range proof over
v1's ring `ℤ_q[X]/(X^N + 1)` (`Proofs.Folding.Range.Coeff` at `Proofs.Folding.Range.Nega`:
`ncCoeffVerifier`, `ncCoeffHonest`, with a layout of `M ≥ N` coefficient slots) with DR-004's
selector
(`Proofs.Folding.V1.Gated`), on the sumcheck of `Foundations.Sumcheck.Protocol` and Π_NC of `Proofs.Folding.Range.NC`,
stated in Mathlib terms by `tests/Paper/RangeProof.lean` and `tests/V1/Corollary1.lean`. The
executable side is `Exec.Fq2`, `Foundations.Sumcheck.Computation.SumCheck` and `Implementation/Folding/Range/Computation/`.

Each `def … : Prop` states one claim and the `theorem` after it proves it. Π_NC's challenges lie
in `E = F_q[u]/(u^2 − r)` (`ν = 2`), the executable `Fq2 q r`, for a prime `q` and a non-square
`r`. Its basis over `ZMod q` is `1, u`. A ring element of the executable side enters `R_q` by
`RqC.toRq`, and a coefficient list enters `Polynomial` by `UPoly.toPoly`.

The kernel checks a toy with `decide`: `q = 13`, `r = 2`, `μ = 2` (the ring
`ℤ_13[X]/(X^2 + 1)`, two coefficients in two slots), `m = 2` and `b = 2`, so `ℓ = 2` sumcheck
rounds. The `#guard` lines run v1's ring, `q = 2^64 − 59` and `X^64 + 1` in 64 slots,
with `r = 2` and `m = 2`, at the fresh range `b = 2` and the sub-digit range `b = 20`. They are
tests, not proofs.
-/

namespace ProtogaLattice.Tests.ExecRange

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols ProtogaLattice.Exec
open scoped Matrix

universe u

/-! ## The field `F_{q^2}` -/

/-- DR-003's `E = F_{q^2}`. For a prime `q` and `r` not a square modulo `q`, `Fq2 q r` is a field:
`(a, b) ↦ a + b ω` is a ring isomorphism onto Mathlib's quadratic algebra `ℤ_q[ω]`, `ω^2 = r`.
The product is `(a + b u)(c + d u) = (a c + r b d) + (a d + b c) u`, and the inverse is
`(a − b u) n^{q−2}` with `n = a^2 − r b^2`, where `powFin` computes powers in `ℤ_q`. -/
def Fq2IsField : Prop :=
  ∀ (q r : ℕ) [Fact q.Prime] [Fact (∀ x : ZMod q, x ^ (2 : ℕ) ≠ (r : ZMod q))],
    (∃ e : Fq2 q r ≃+* QuadraticAlgebra (ZMod q) (r : ZMod q) 0,
      ∀ x : Fq2 q r, e x = ⟨(x.re.val : ZMod q), (x.im.val : ZMod q)⟩) ∧
    (∀ x y : Fq2 q r,
      x * y = ⟨x.re * y.re + Fin.ofNat q r * (x.im * y.im), x.re * y.im + x.im * y.re⟩) ∧
    (∀ x : Fq2 q r, x⁻¹ =
      ⟨x.re * powFin (x.re * x.re - Fin.ofNat q r * (x.im * x.im)) (q - 2),
        -(x.im * powFin (x.re * x.re - Fin.ofNat q r * (x.im * x.im)) (q - 2))⟩) ∧
    ∀ (a : Fin q) (e : ℕ), ((powFin a e).val : ZMod q) = (a.val : ZMod q) ^ e

theorem fq2IsField : Fq2IsField := by
  intro q r _ _
  exact ⟨⟨Fq2.equivQA, fun _ => rfl⟩, fun _ _ => rfl, fun _ => rfl, toZ_powFin⟩

/-- `Fq2 q r` as a `ZMod q`-algebra by `c ↦ c + 0 u`, with the basis `1, u` (DR-003's `bE`,
`ν = 2`), whose coordinates of `a + b u` are `(a, b)`. -/
def Fq2Basis : Prop :=
  ∀ (q r : ℕ) [Fact q.Prime] [Fact (∀ x : ZMod q, x ^ (2 : ℕ) ≠ (r : ZMod q))],
    (∀ c : ZMod q, algebraMap (ZMod q) (Fq2 q r) c = ⟨⟨c.val, ZMod.val_lt c⟩, 0⟩) ∧
    (Fq2.basis 0 : Fq2 q r) = 1 ∧ (Fq2.basis 1 : Fq2 q r) = ⟨0, 1⟩ ∧
    ∀ x : Fq2 q r, Fq2.basis.repr x 0 = (x.re.val : ZMod q) ∧
      Fq2.basis.repr x 1 = (x.im.val : ZMod q)

theorem fq2Basis : Fq2Basis := by
  intro q r _ _
  exact ⟨fun _ => rfl, Fq2.basis_zero, Fq2.basis_one,
    fun x => ⟨Fq2.basis_repr x 0, Fq2.basis_repr x 1⟩⟩

/-- v1's `E`: `q = 2^64 − 59` is `5` modulo `8`, so `2` is not a square modulo `q`. -/
def V1NonResidue : Prop :=
  (2 ^ 64 - 59) % 8 = 5 ∧ ∀ x : ZMod (2 ^ 64 - 59), x ^ 2 ≠ 2

theorem v1NonResidue : V1NonResidue := by
  rw [V1NonResidue, ← Params.v1Modulus_eq]
  exact ⟨Params.v1Modulus_mod_eight, fun x hx => nonSquare_v1 x (hx.trans Nat.cast_ofNat.symm)⟩

/-! ## The sumcheck -/

/-- What a `VPoly` denotes. A table `T` denotes its multilinear extension
`∑_x T(x) ∏_j (X_j if x_j, else 1 − X_j)`, constants, `+` and `·` denote theirs. `evalAt z` is the
value at `z`, `fold a` fixes the first variable to `a`, and `line y` is the coefficient list of
`X ↦ e(X, y)`. -/
def VPolySemantics : Prop :=
  ∀ (R : Type u) [CommRing R] (n : ℕ),
    (∀ T : (Fin n → Bool) → R,
      VPoly.toMv (.tab T) = ∑ x, C (T x) * ∏ j, (if x j then X j else 1 - X j)) ∧
    (∀ c : R, VPoly.toMv (.const c : VPoly R n) = C c) ∧
    (∀ e f : VPoly R n, VPoly.toMv (.add e f) = VPoly.toMv e + VPoly.toMv f ∧
      VPoly.toMv (.mul e f) = VPoly.toMv e * VPoly.toMv f) ∧
    (∀ (e : VPoly R n) (z : Fin n → R), VPoly.evalAt z e = eval z (VPoly.toMv e)) ∧
    (∀ (e : VPoly R (n + 1)) (a : R),
      VPoly.toMv (VPoly.fold a e) = (finSuccEquiv R n (VPoly.toMv e)).eval (C a)) ∧
    ∀ (e : VPoly R (n + 1)) (y : Fin n → Bool), UPoly.toPoly (VPoly.line y e) =
      (finSuccEquiv R n (VPoly.toMv e)).map (eval fun j => if y j then 1 else 0)

theorem vPolySemantics : VPolySemantics.{u} := by
  intro R _ n
  refine ⟨fun _ => rfl, fun _ => rfl, fun _ _ => ⟨rfl, rfl⟩,
    fun e z => (VPoly.eval_toMv z e).symm, fun e a => VPoly.toMv_fold a e, fun e y => ?_⟩
  rw [VPoly.toPoly_line, aeval_cons_X]
  rfl

/-- The executable sumcheck is the spec's (`Foundations.Sumcheck.Protocol`). The prover's round-`i` message on the
challenges `r_0, …, r_{i−1}` denotes `honest (toMv e)`'s. On every list of messages, the executable
round checks and output claim are `RoundChecks` and `reducedClaim` on the denoted polynomials; the
degree check reads `deg ≤ D` off the coefficients. If `e` has degree at most `D` in each variable,
the prover passes for the true claim `∑_x e(x)` on every path, with output `e(r)`. -/
def ExecSumcheckAgrees : Prop :=
  ∀ (R : Type u) [CommRing R] [DecidableEq R] (n D : ℕ),
    (∀ (e : VPoly R n) (i : Fin n) (pre : Fin i → R),
      UPoly.toPoly (VPoly.prover e i pre) = honest (VPoly.toMv e) i pre) ∧
    (∀ (c : R) (g : Fin n → UPoly R) (r : Fin n → R),
      (roundChecksC D c g r = true ↔ RoundChecks D c (fun i => UPoly.toPoly (g i)) r) ∧
        reducedClaimC c g r = reducedClaim c (fun i => UPoly.toPoly (g i)) r) ∧
    (∀ p : UPoly R, degLe D p = true ↔ (UPoly.toPoly p).natDegree ≤ D) ∧
    ∀ e : VPoly R n, (∀ i, (VPoly.toMv e).degreeOf i ≤ D) → ∀ r : Fin n → R,
      let g := fun i : Fin n => VPoly.prover e i (Fin.take i i.isLt.le r)
      roundChecksC D (∑ x : Fin n → Bool, eval (cube x) (VPoly.toMv e)) g r = true ∧
        reducedClaimC (∑ x : Fin n → Bool, eval (cube x) (VPoly.toMv e)) g r =
          eval r (VPoly.toMv e)

theorem execSumcheckAgrees : ExecSumcheckAgrees.{u} := by
  intro R _ _ n D
  refine ⟨VPoly.toPoly_prover, fun c g r => ⟨roundChecksC_iff D c g r, reducedClaimC_eq c g r⟩,
    degLe_iff D, fun e hD r => ?_⟩
  rw [VPoly.eval_toMv]
  exact prover_complete hD r

/-- The sumcheck prover on stored tables (`Foundations.Sumcheck.Computation.SumCheckTab`) sends `VPoly.prover`'s messages:
on tables `T` stored in the binary order of `{0,1}^n` (entry `x` at `∑_s x_s 2^s`), the round-`i`
message of `TExpr.prover T e` is the polynomial of `VPoly.prover (toV T e)`'s, on every challenge
prefix. Π_NC's `ncTExpr`, on the tables `eq(·, α)` and `T_i`, denotes `ncVPoly`. -/
def TabProverAgrees : Prop :=
  (∀ (R : Type u) [CommRing R] (k n : ℕ) (T : Vector (Vector R (2 ^ n)) k) (e : TExpr R k)
      (i : Fin n) (pre : Fin i → R),
      UPoly.toPoly (TExpr.prover T e i pre) = UPoly.toPoly (VPoly.prover (TExpr.toV T e) i pre)) ∧
  (∀ (R : Type u) [CommRing R] (n : ℕ) (T : Vector R (2 ^ n)) (x : Fin n → Bool),
      cubeGet T x = T[(∑ s, if x s then 2 ^ (s : ℕ) else 0 : ℕ)]'(by
        rw [← val_binEquiv]; exact (binEquiv n x).isLt)) ∧
  ∀ (E : Type u) [Field E] (ℓ k b : ℕ) (α : Fin ℓ → E) (γ : E) (T : Fin k → Vector E (2 ^ ℓ)),
    TExpr.toV (eqTabs α T) (ncTExpr b γ k) = ncVPoly b α γ fun i => cubeGet (T i)

theorem tabProverAgrees : TabProverAgrees.{u} :=
  ⟨fun _ _ _ _ T e i pre => TExpr.toPoly_prover T e i pre,
    fun _ _ n T x => by simp only [cubeGet, val_binEquiv],
    fun _ _ _ _ b α γ T => toV_ncTExpr b α γ T⟩

/-! ## Π_NC -/

/-- Π_NC's polynomial and verifier, executable. On the tables of `w`, `ncVPoly` denotes step 2's
`Q(X) = eq(X, α) ∑_i γ^i ∏_{a=−b+1}^{b−1} (w̃_i(X) − a)` (`ncQ`), so its prover is the honest
sumcheck prover of `ncHonest`; and `ncAcceptsC` is `ncAccepts` on the denoted messages. -/
def ExecNCAgrees : Prop :=
  ∀ (K E : Type u) [Field K] [Field E] [Algebra K E] [DecidableEq E] (ℓ k b : ℕ)
    (α : Fin ℓ → E) (γ : E) (w : Fin k → (Fin ℓ → Bool) → K),
    VPoly.toMv (ncVPoly b α γ fun i x => algebraMap K E (w i x)) = ncQ b α γ w ∧
    (∀ (i : Fin ℓ) (pre : Fin i → E),
      UPoly.toPoly (VPoly.prover (ncVPoly b α γ fun i x => algebraMap K E (w i x)) i pre) =
        (ncHonest b w).sc α γ i pre) ∧
    ∀ (g : Fin ℓ → UPoly E) (r : Fin ℓ → E) (y : Fin k → E),
      ncAcceptsC b α γ g r y = true ↔ ncAccepts b α γ (fun i => UPoly.toPoly (g i)) r y

theorem execNCAgrees : ExecNCAgrees.{u} := by
  intro K E _ _ _ _ ℓ k b α γ w
  refine ⟨toMv_ncVPoly b α γ w, fun i pre => ?_, ncAcceptsC_iff b α γ⟩
  rw [← toSpec_ncVPoly b w α γ]
  rfl

/-! ## DR-003's range proof over v1's ring -/

/-- DR-003's verifier, executable (items 1–3), with `E = F_q[u]/(u^2 − r)` and `bE = (1, u)`, over
`ℤ_q[X]/(X^N + 1)` with `M` coefficient slots. An executable prover `P` denotes the spec's
prover with messages `toPoly` and ring elements `toRq`. On every path `ρ = (α, γ, r')`, the
executable verifier runs `ncAcceptsC` on `P`'s messages with
`y' = ∑_{t<N} eq(r'_lo, idx⁻¹ t) ŷ_t`, `ŷ_t = (ŷ_0)_t + (ŷ_1)_t u`, the slots `t ≥ M` reading
`0`, which is `ct(tw(ê(r'_lo)) · ŷ)` for this modulus; it accepts iff `ncCoeffVerifier` accepts the
denoted prover; its `x_RP` is the spec's; and with DR-004's selector `v` appended it is
`withSel v`'s. -/
def ExecNCRqVerifier : Prop :=
  ∀ (q r μ M : ℕ) [Fact q.Prime] [Fact (∀ x : ZMod q, x ^ (2 : ℕ) ≠ (r : ZMod q))] [NeZero μ]
    (ℓ₀ ℓ₁ m b κ : ℕ) (S : Finset (Fq2 q r)) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (cm : Fin κ → NegaQ q μ) (P : NCRqProverC q r μ (ℓ₀ + ℓ₁))
    (ρ : NCPath (Fq2 q r) (ℓ₀ + ℓ₁)) (v : RqC q μ),
    let bE : Module.Basis (Fin 2) (ZMod q) (Fq2 q r) := Fq2.basis
    let V := ncCoeffVerifier (κ := κ) (negaCoeffRep q μ) bE (negaCtTwist (Fq2 q r) μ) b S idx pos
    P.toSpec = ⟨fun α γ i pre => UPoly.toPoly (P.sc α γ i pre),
      fun α γ r' a => RqC.toRq (P.yhat α γ r' a)⟩ ∧
    P.accepts b idx ρ = ncAcceptsC b ρ.1 ρ.2.1
      (fun i => P.sc ρ.1 ρ.2.1 i (Fin.take i i.isLt.le ρ.2.2)) ρ.2.2
      (fun _ : Fin 1 => ∑ t : Fin μ,
        (if ht : (t : ℕ) < M then eqVal (cube (idx.symm ⟨t, ht⟩))
          (fun s => ρ.2.2 (Fin.castAdd ℓ₁ s)) else 0) *
        ⟨((P.yhat ρ.1 ρ.2.1 ρ.2.2) 0).coeff t, ((P.yhat ρ.1 ρ.2.1 ρ.2.2) 1).coeff t⟩) ∧
    (∀ (r₀ : Fin ℓ₀ → Fq2 q r) (y : Fin 2 → RqC q μ),
      ∑ t : Fin μ, (if ht : (t : ℕ) < M then eqVal (cube (idx.symm ⟨t, ht⟩)) r₀ else 0) *
          ⟨(y 0).coeff t, (y 1).coeff t⟩ =
        negaCt μ (negaTwist μ (eqLo idx r₀) *
          liftECoeff (negaCoeffRep q μ) bE fun a => RqC.toRq (y a))) ∧
    (P.accepts b idx ρ = true ↔ V.accepts cm P.toSpec ρ) ∧
    (fun i => RqC.toRq (P.xRP ρ i)) = V.xRP cm P.toSpec ρ ∧
    (fun i => RqC.toRq (P.xRPSel v ρ i)) = (V.withSel (RqC.toRq v)).xRP cm P.toSpec ρ

theorem execNCRqVerifier : ExecNCRqVerifier := by
  intro q r μ M _ _ _ ℓ₀ ℓ₁ m b κ S idx pos cm P ρ v bE V
  exact ⟨rfl, rfl, derivedClaim_eq idx, NCRqProverC.accepts_iff b S idx pos cm P ρ,
    NCRqProverC.toRq_xRP b S idx pos cm P ρ, NCRqProverC.toRq_xRPSel b S idx pos cm P ρ v⟩

/-- DR-003's honest prover, executable: the sumcheck prover of `ncVPoly` on the zero-padded
coefficient table of `w`, then `ŷ_a = ∑_j coord_a(eq(r'_hi, j)) w_{pos j}`. It denotes
`ncCoeffHonest` on `toRq ∘ w`. `rowsHold` decides DR-003's rows `f_RP,a(x_RP, w) = 0` at the
verifier's `x_RP`. -/
def ExecNCRqHonest : Prop :=
  ∀ (q r μ M : ℕ) [Fact q.Prime] [Fact (∀ x : ZMod q, x ^ (2 : ℕ) ≠ (r : ZMod q))] [NeZero μ]
    (ℓ₀ ℓ₁ m b : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
    (w : Fin m → RqC q μ),
    let bE : Module.Basis (Fin 2) (ZMod q) (Fq2 q r) := Fq2.basis
    (ncRqHonestC (r := r) b idx pos w).toSpec =
      ncCoeffHonest (negaCoeffRep q μ) bE b idx pos (fun j => RqC.toRq (w j)) ∧
    ∀ (r₁ : Fin ℓ₁ → Fq2 q r) (y : Fin 2 → RqC q μ),
      rowsHold pos w r₁ y = true ↔ ∀ a, eval (Sum.elim (ncX bE r₁ fun a => RqC.toRq (y a))
        fun j => RqC.toRq (w j)) (ncFRP bE pos a) = 0

theorem execNCRqHonest : ExecNCRqHonest := by
  intro q r μ M _ _ _ ℓ₀ ℓ₁ m b idx pos w bE
  exact ⟨toSpec_ncRqHonestC b idx pos w, rowsHold_iff pos w⟩

/-- Completeness of the executable pair (`ncCoeff_complete`, `ncCoeffGated_fresh`,
`ncCoeffGated_digit`), for `N ≤ M`, `1 ≤ b`, every path `ρ`, key `A`, constraints `f` and
sampling set `S`.
1. For `(t; w) ∈ Ξ_{f,n,b−1}`, the honest run passes and
   `((t, x_RP); (w, 1)) ∈ Ξ^fold_{(f,f_RP),b−1,1}`, and with selector `1` it lies in `Ξ^fold` of
   DR-004's gated system.
2. For a sub-digit claim, `A w = t` and `‖w‖ ≤ b − 1`, the honest run passes, and with selector
   `0` it lies in `Ξ^fold` of the gated system. -/
def ExecNCRqComplete : Prop :=
  ∀ (q r μ M : ℕ) [Fact q.Prime] [Fact (∀ x : ZMod q, x ^ (2 : ℕ) ≠ (r : ZMod q))] [NeZero μ]
    (ℓ₀ ℓ₁ m b κ n : ℕ) (S : Finset (Fq2 q r)) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (A : Matrix (Fin κ) (Fin m) (NegaQ q μ))
    (f : Fin n → MvPolynomial (Fin m) (NegaQ q μ)) (cm : Fin κ → NegaQ q μ) (w : Fin m → RqC q μ)
    (ρ : NCPath (Fq2 q r) (ℓ₀ + ℓ₁)),
    let bE : Module.Basis (Fin 2) (ZMod q) (Fq2 q r) := Fq2.basis
    let V := ncCoeffVerifier (κ := κ) (negaCoeffRep q μ) bE (negaCtTwist (Fq2 q r) μ) b S idx pos
    let P : NCRqProverC q r μ (ℓ₀ + ℓ₁) := ncRqHonestC b idx pos w
    let w' := fun j => RqC.toRq (w j)
    μ ≤ M → 1 ≤ b →
    (FreshRel (negaNorm q μ) A f (b - 1) cm w' →
      P.accepts b idx ρ = true ∧
      FoldRel (negaNorm q μ) A (withRP f (ncFRP bE pos)) (b - 1) 1
        ⟨cm, fun i => RqC.toRq (P.xRP ρ i)⟩ ⟨w', 1⟩ ∧
      FoldRel (negaNorm q μ) A (V.gated f) (b - 1) 1
        ⟨cm, fun i => RqC.toRq (P.xRPSel 1 ρ i)⟩ ⟨w', 1⟩) ∧
    (FreshRel (negaNorm q μ) A ![] (b - 1) cm w' →
      P.accepts b idx ρ = true ∧
      FoldRel (negaNorm q μ) A (V.gated f) (b - 1) 1
        ⟨cm, fun i => RqC.toRq (P.xRPSel 0 ρ i)⟩ ⟨w', 1⟩)

theorem execNCRqComplete : ExecNCRqComplete := by
  intro q r μ M _ _ _ ℓ₀ ℓ₁ m b κ n S idx pos A f cm w ρ bE V P w' hM hb
  refine ⟨fun hw => ⟨(ncRqC_complete hM hb idx pos A f hw ρ).1,
    (ncRqC_complete hM hb idx pos A f hw ρ).2, (ncRqC_fresh hM hb S idx pos A f hw ρ).2⟩,
    fun hw => ncRqC_digit hM hb S idx pos A f hw ρ⟩

/-- Soundness of the executable pair (`ncCoeff_sound`), for `N ≤ M`, `1 ≤ b` and `2b < |S|`. If an
executable prover passes the executable verifier on every path of `S^ℓ × S × S^ℓ` and one relaxed
opening `(w̄, s)` lies in `Ξ^fold_{(f,f_RP),B_ext,ϱ}` for `(t, x_RP)` on each, then
`(t; w̄) ∈ Ξ_{f,n,b−1}`. For one witness `w` with a coefficient of centred absolute value at least
`b`, every executable prover fails the verifier or the rows `f_RP` on some path of the grid. -/
def ExecNCRqSound : Prop :=
  ∀ (q r μ M : ℕ) [Fact q.Prime] [Fact (∀ x : ZMod q, x ^ (2 : ℕ) ≠ (r : ZMod q))] [NeZero μ]
    (ℓ₀ ℓ₁ m b κ n Bext ϱ : ℕ) (S : Finset (Fq2 q r)) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (A : Matrix (Fin κ) (Fin m) (NegaQ q μ))
    (f : Fin n → MvPolynomial (Fin m) (NegaQ q μ)) (cm : Fin κ → NegaQ q μ)
    (P : NCRqProverC q r μ (ℓ₀ + ℓ₁)),
    let bE : Module.Basis (Fin 2) (ZMod q) (Fq2 q r) := Fq2.basis
    let grid : NCPath (Fq2 q r) (ℓ₀ + ℓ₁) → Prop :=
      fun ρ => (∀ j, ρ.1 j ∈ S) ∧ ρ.2.1 ∈ S ∧ ∀ j, ρ.2.2 j ∈ S
    μ ≤ M → 1 ≤ b → 2 * b < S.card →
    (∀ (wbar : Fin m → NegaQ q μ) (s : NegaQ q μ), (∀ ρ, grid ρ → P.accepts b idx ρ = true ∧
      FoldRel (negaNorm q μ) A (withRP f (ncFRP bE pos)) Bext ϱ
        ⟨cm, fun i => RqC.toRq (P.xRP ρ i)⟩ ⟨wbar, s⟩) →
      FreshRel (negaNorm q μ) A f (b - 1) cm wbar) ∧
    ∀ w : Fin m → RqC q μ, (∃ j, b - 1 < RqC.infNorm (w j)) →
      ∃ ρ, grid ρ ∧ (P.accepts b idx ρ && rowsHold pos w (fun s => ρ.2.2 (Fin.natAdd ℓ₀ s))
        (P.yhat ρ.1 ρ.2.1 ρ.2.2)) = false

theorem execNCRqSound : ExecNCRqSound := by
  intro q r μ M _ _ _ ℓ₀ ℓ₁ m b κ n Bext ϱ S idx pos A f cm P bE grid hM hb hcard
  refine ⟨fun wbar s h => ncRqC_sound hM hb idx pos A f hcard Bext ϱ cm P wbar s h,
    fun w ⟨j, hj⟩ => ?_⟩
  obtain ⟨ρ, hρ, h⟩ := ncRqC_rejects hM hb idx pos hcard P (w := w)
    fun h => absurd (h j) (by omega)
  exact ⟨ρ, hρ, h⟩

/-! ## The toy: `q = 13`, `r = 2`, `μ = 2`, `m = 2`, `b = 2` -/

section Toy

local instance : Fact (Nat.Prime 13) := ⟨by norm_num⟩

local instance : Fact (∀ x : ZMod 13, x ^ (2 : ℕ) ≠ ((2 : ℕ) : ZMod 13)) := ⟨by decide⟩

/-- The binary layout `{0,1} ≃ Fin 2`, for both the coefficient bit and the position bit: the two
coefficients of `ℤ_13[X]/(X^2 + 1)` fill both slots. -/
def toyIdx : (Fin 1 → Bool) ≃ Fin 2 :=
  binEquiv 1

def toyEl (a c : Fin 13) : RqC 13 2 :=
  RqC.ofFn ![a, c]

/-- `w = (1 − X, X)`: every coefficient in `[−1, 1]`. -/
def wIn : Fin 2 → RqC 13 2 :=
  ![toyEl 1 12, toyEl 0 1]

/-- `w = (1 + 2X, X)`: the coefficient `2` is outside `[−1, 1]`. -/
def wOut : Fin 2 → RqC 13 2 :=
  ![toyEl 1 2, toyEl 0 1]

def toyP (w : Fin 2 → RqC 13 2) : NCRqProverC 13 2 2 (1 + 1) :=
  ncRqHonestC 2 toyIdx toyIdx w

/-- The path with `α = (a + u, b + 2u)`, `γ = c + 3u` and `r' = (d + 5u, e + 7u)`. -/
def toyPt (a b c d e : Fin 3) : NCPath (Fq2 13 2) (1 + 1) :=
  (![⟨a.castLE (by omega), 1⟩, ⟨b.castLE (by omega), 2⟩], ⟨c.castLE (by omega), 3⟩,
    ![⟨d.castLE (by omega), 5⟩, ⟨e.castLE (by omega), 7⟩])

/-- Five elements of `F_{13^2}`: `0, 1, 2, u, 1 + u`. -/
def toyS : Finset (Fq2 13 2) :=
  {⟨0, 0⟩, ⟨1, 0⟩, ⟨2, 0⟩, ⟨0, 1⟩, ⟨1, 1⟩}

/-- The toy field `F_{13^2} = ℤ_13[u]/(u^2 − 2)`: `2` is not a square modulo `13`, and the
executable inverse inverts each of the 168 nonzero elements. -/
def ToyField : Prop :=
  (∀ x : ZMod 13, x ^ 2 ≠ 2) ∧
    ∀ a c : Fin 13, (⟨a, c⟩ : Fq2 13 2) ≠ 0 → (⟨a, c⟩ : Fq2 13 2) * (⟨a, c⟩ : Fq2 13 2)⁻¹ = 1

theorem toyField : ToyField := by
  unfold ToyField
  decide

/-- An honest run on the toy, `w = (1 − X, X)`. On each of the `3^5` paths of `toyPt` the
executable prover passes the executable verifier and DR-003's rows hold (kernel). On every path,
with `A` and `f` empty, the run lies in `Ξ^fold` of the gated system with selector `1`
(`ncRqC_fresh`). -/
def ToyHonestRun : Prop :=
  (∀ a b c d e : Fin 3, ((toyP wIn).accepts 2 toyIdx (toyPt a b c d e) &&
    rowsHold toyIdx wIn (fun s => (toyPt a b c d e).2.2 (Fin.natAdd 1 s))
      ((toyP wIn).yhat (toyPt a b c d e).1 (toyPt a b c d e).2.1 (toyPt a b c d e).2.2)) = true) ∧
  ∀ ρ : NCPath (Fq2 13 2) (1 + 1),
    (toyP wIn).accepts 2 toyIdx ρ = true ∧
    FoldRel (negaNorm 13 2) (0 : Matrix (Fin 0) (Fin 2) (NegaQ 13 2))
      ((ncCoeffVerifier (κ := 0) (negaCoeffRep 13 2)
        (Fq2.basis : Module.Basis (Fin 2) (ZMod 13) (Fq2 13 2)) (negaCtTwist (Fq2 13 2) 2) 2 toyS
        toyIdx toyIdx).gated ![]) 1 1
      ⟨Fin.elim0, fun i => RqC.toRq ((toyP wIn).xRPSel 1 ρ i)⟩ ⟨fun j => RqC.toRq (wIn j), 1⟩

theorem toyHonestRun : ToyHonestRun := by
  refine ⟨by decide +kernel, fun ρ => ncRqC_fresh (b := 2) (by norm_num) (by norm_num) toyS toyIdx toyIdx
    0 ![] ⟨funext fun i => i.elim0, ?_, fun i => i.elim0⟩ ρ⟩
  refine (negaNorm 13 2).vecNorm_le_iff.mpr fun j => ?_
  rw [negaNorm_norm, ← RqC.infNorm_eq_negaInfNorm]
  revert j
  decide +kernel

/-- `nc_sound` for the executable pair on the toy. The witness `w = (1 + 2X, X)` is out of range,
and `|S| = 5 > 2b` for `S = {0, 1, 2, u, 1 + u}`. Every executable prover, whatever its messages,
fails the executable verifier or the rows `f_RP` on some path of the full grid
`S^2 × S × S^2`. The honest prover on this witness is rejected on some path of `toyPt` (kernel). -/
def ToyRejectsOutOfRange : Prop :=
  (∀ P : NCRqProverC 13 2 2 (1 + 1), ∃ α : Fin (1 + 1) → Fq2 13 2, (∀ j, α j ∈ toyS) ∧
    ∃ γ ∈ toyS, ∃ r : Fin (1 + 1) → Fq2 13 2, (∀ j, r j ∈ toyS) ∧
      (P.accepts 2 toyIdx (α, γ, r) &&
        rowsHold toyIdx wOut (fun s => r (Fin.natAdd 1 s)) (P.yhat α γ r)) = false) ∧
  ∃ a b c d e : Fin 3, (toyP wOut).accepts 2 toyIdx (toyPt a b c d e) = false

theorem toyRejectsOutOfRange : ToyRejectsOutOfRange := by
  refine ⟨fun P => ?_, by decide +kernel⟩
  have hcard : 2 * 2 < toyS.card := by decide
  have hw : ¬ ∀ j, RqC.infNorm (wOut j) ≤ 2 - 1 := by decide +kernel
  obtain ⟨⟨α, γ, r⟩, ⟨hα, hγ, hr⟩, h⟩ :=
    ncRqC_rejects (b := 2) (by norm_num) (by norm_num) toyIdx toyIdx hcard P hw
  exact ⟨α, hα, γ, hγ, r, hr, h⟩

end Toy

/-! ## v1's ring: `q = 2^64 − 59`, `X^64 + 1` in 64 slots, `E = F_q[u]/(u^2 − 2)`,
`m = 2` -/

section V1

open Export

/-- v1's non-residue: `E = F_q[u]/(u^2 − 2)`. -/
def nr : ℕ := 2

instance : Fact q.Prime := ⟨Params.v1_prime⟩

instance : Fact (NonSquare q nr) := ⟨nonSquare_v1⟩

/-- v1's extension field. -/
abbrev E := Fq2 q nr

/-- The coefficient layout `idx(x_lo) = ∑_t x_t 2^t`, 64 slots for the 64 coefficients. -/
def idx : (Fin 6 → Bool) ≃ Fin 64 :=
  binEquiv 6

/-- `w = (w_0, w_1)` with coefficient `i` of `w_j` equal to `((i + 7 j) mod (2B + 1)) − B`. -/
def v1W (B : ℕ) : Fin 2 → R :=
  fun j => RqC.ofFn fun i => ofInt (((i.val + 7 * j.val) % (2 * B + 1) : ℕ) - B)

def v1Path : NCPath E (6 + 1) :=
  (fun i => ⟨Fin.ofNat q (1234567891234567 * i.val + 99), Fin.ofNat q (98765432123 * i.val + 7)⟩,
    ⟨Fin.ofNat q 77, Fin.ofNat q (2 ^ 63)⟩,
    fun i => ⟨Fin.ofNat q (2 ^ 62 + 31 * i.val), Fin.ofNat q (2 ^ 61 * i.val + 3)⟩)

def v1P (b B : ℕ) : NCRqProverC q nr 64 (6 + 1) :=
  ncRqHonestC b idx (binEquiv 1) (v1W B)

/-- Whether the honest run at range `b` on `v1W B` passes and its rows hold. -/
def v1Run (b B : ℕ) : Bool :=
  (v1P b B).accepts b idx v1Path &&
    rowsHold (binEquiv 1) (v1W B) (fun s => v1Path.2.2 (Fin.natAdd 6 s))
      ((v1P b B).yhat v1Path.1 v1Path.2.1 v1Path.2.2)

#guard v1Run 2 1
#guard v1Run 20 19
#guard !v1Run 2 19
#guard !v1Run 20 20
#guard ((v1P 20 19).sc v1Path.1 v1Path.2.1 0 Fin.elim0).coeffs.length == 2 * 20 + 1
#guard (List.ofFn ((v1P 2 1).xRPSel 1 v1Path)).length == 1 * 2 + 2 + 1
#guard (v1P 2 1).xRPSel 1 v1Path (Fin.last _) == 1
#guard (v1P 20 19).xRPSel 0 v1Path (Fin.last _) == 0
#guard ((7 : E) * (7 : E)⁻¹) == 1
#guard ((⟨0, 1⟩ : E) * ⟨0, 1⟩) == 2
-- `E` on 64-bit words is `E` on `Fin q`, at the largest residues.
#guard let x : E := ⟨Fin.ofNat q (q - 1), Fin.ofNat q (q - 2)⟩
  let y : E := ⟨Fin.ofNat q (2 ^ 63 + 5), Fin.ofNat q (q - 1)⟩
  x * y == ⟨x.re * y.re + Fin.ofNat q nr * (x.im * y.im), x.re * y.im + x.im * y.re⟩ &&
    x + y == ⟨x.re + y.re, x.im + y.im⟩ && x - y == ⟨x.re - y.re, x.im - y.im⟩ &&
    y - x == ⟨y.re - x.re, y.im - x.im⟩
-- The prover on stored tables sends `VPoly.prover`'s coefficient lists, every round.
#guard (List.finRange (6 + 1)).all fun i =>
  (((v1P 20 19).sc v1Path.1 v1Path.2.1).msgs v1Path.2.2 i).coeffs ==
    ((VPoly.prover (ncVPoly 20 v1Path.1 v1Path.2.1 fun _ : Fin 1 =>
      cfTab idx (binEquiv 1) (v1W 19))).msgs v1Path.2.2 i).coeffs
end V1

/-! ## Axiom audit: targets and every theorem of the new `Exec` modules -/

#audit_axioms ProtogaLattice.Tests.ExecRange.fq2IsField
#audit_axioms ProtogaLattice.Tests.ExecRange.fq2Basis
#audit_axioms ProtogaLattice.Tests.ExecRange.v1NonResidue
#audit_axioms ProtogaLattice.Tests.ExecRange.vPolySemantics
#audit_axioms ProtogaLattice.Tests.ExecRange.execSumcheckAgrees
#audit_axioms ProtogaLattice.Tests.ExecRange.execNCAgrees
#audit_axioms ProtogaLattice.Tests.ExecRange.execNCRqVerifier
#audit_axioms ProtogaLattice.Tests.ExecRange.execNCRqHonest
#audit_axioms ProtogaLattice.Tests.ExecRange.execNCRqComplete
#audit_axioms ProtogaLattice.Tests.ExecRange.execNCRqSound
#audit_axioms ProtogaLattice.Tests.ExecRange.toyField
#audit_axioms ProtogaLattice.Tests.ExecRange.toyHonestRun
#audit_axioms ProtogaLattice.Tests.ExecRange.toyRejectsOutOfRange
#audit_axioms ProtogaLattice.Tests.ExecRange.tabProverAgrees
#audit_axioms ProtogaLattice.Exec.one_le_two_mul

-- Foundations.Field.Fq2.Basic
#audit_axioms ProtogaLattice.Exec.Fq2.toNat_word
#audit_axioms ProtogaLattice.Exec.Fq2.word_lt
#audit_axioms ProtogaLattice.Exec.Fq2.addNative_eq
#audit_axioms ProtogaLattice.Exec.Fq2.subNative_eq
#audit_axioms ProtogaLattice.Exec.Fq2.mulNative_eq
#audit_axioms ProtogaLattice.Exec.Fq2.add_eq_addFast
#audit_axioms ProtogaLattice.Exec.Fq2.sub_eq_subFast
#audit_axioms ProtogaLattice.Exec.Fq2.mul_eq_mulFast
-- Foundations.Field.Fq2.Field
#audit_axioms ProtogaLattice.Exec.toZ_powFinAux
#audit_axioms ProtogaLattice.Exec.toZ_powFin
#audit_axioms ProtogaLattice.Exec.toZ_invFin
#audit_axioms ProtogaLattice.Exec.nonSquare_v1
#audit_axioms ProtogaLattice.Exec.Fq2.re_toQA
#audit_axioms ProtogaLattice.Exec.Fq2.im_toQA
#audit_axioms ProtogaLattice.Exec.Fq2.ext'
#audit_axioms ProtogaLattice.Exec.Fq2.toQA_add
#audit_axioms ProtogaLattice.Exec.Fq2.toQA_neg
#audit_axioms ProtogaLattice.Exec.Fq2.toQA_sub
#audit_axioms ProtogaLattice.Exec.Fq2.toQA_injective
#audit_axioms ProtogaLattice.Exec.Fq2.toQA_zero
#audit_axioms ProtogaLattice.Exec.Fq2.toQA_one
#audit_axioms ProtogaLattice.Exec.Fq2.toQA_mul
#audit_axioms ProtogaLattice.Exec.Fq2.toQA_nsmul
#audit_axioms ProtogaLattice.Exec.Fq2.toQA_zsmul
#audit_axioms ProtogaLattice.Exec.Fq2.toQA_npow
#audit_axioms ProtogaLattice.Exec.Fq2.toQA_natCast
#audit_axioms ProtogaLattice.Exec.Fq2.toQA_intCast
#audit_axioms ProtogaLattice.Exec.Fq2.toQA_ofQA
#audit_axioms ProtogaLattice.Exec.Fq2.ofQA_toQA
#audit_axioms ProtogaLattice.Exec.Fq2.equivQA_apply
#audit_axioms ProtogaLattice.Exec.Fq2.mul_def
#audit_axioms ProtogaLattice.Exec.Fq2.toQA_ofBase
#audit_axioms ProtogaLattice.Exec.Fq2.algebraMap_eq
#audit_axioms ProtogaLattice.Exec.Fq2.toQA_smul
#audit_axioms ProtogaLattice.Exec.Fq2.basis_repr
#audit_axioms ProtogaLattice.Exec.Fq2.ofZ_one
#audit_axioms ProtogaLattice.Exec.Fq2.ofZ_zero
#audit_axioms ProtogaLattice.Exec.Fq2.basis_zero
#audit_axioms ProtogaLattice.Exec.Fq2.basis_one
#audit_axioms ProtogaLattice.Exec.Fq2.toZ_norm
#audit_axioms ProtogaLattice.Exec.Fq2.toQA_inv
#audit_axioms ProtogaLattice.Exec.Fq2.mul_inv_cancel'
#audit_axioms ProtogaLattice.Exec.Fq2.inv_zero'
#audit_axioms ProtogaLattice.Exec.Fq2.zero_ne_one'

-- Foundations.Sumcheck.Computation.SumCheck
#audit_axioms ProtogaLattice.Exec.map_sumCube
#audit_axioms ProtogaLattice.Exec.sumCube_eq
#audit_axioms ProtogaLattice.Exec.VPoly.toMv_const
#audit_axioms ProtogaLattice.Exec.VPoly.toMv_tab
#audit_axioms ProtogaLattice.Exec.VPoly.toMv_add
#audit_axioms ProtogaLattice.Exec.VPoly.toMv_mul
#audit_axioms ProtogaLattice.Exec.VPoly.aeval_tabPoly
#audit_axioms ProtogaLattice.Exec.VPoly.aeval_cons_tabPoly
#audit_axioms ProtogaLattice.Exec.VPoly.eval_toMv
#audit_axioms ProtogaLattice.Exec.VPoly.fixFirst_eq_aeval
#audit_axioms ProtogaLattice.Exec.VPoly.toMv_fold
#audit_axioms ProtogaLattice.Exec.VPoly.prod_cube_eq
#audit_axioms ProtogaLattice.Exec.VPoly.toPoly_line
#audit_axioms ProtogaLattice.Exec.VPoly.toPoly_firstMsg
#audit_axioms ProtogaLattice.Exec.VPoly.toPoly_prover
#audit_axioms ProtogaLattice.Exec.SumcheckProverC.toSpec_msgs
#audit_axioms ProtogaLattice.Exec.toSpec_prover
#audit_axioms ProtogaLattice.Exec.claimsC_eq
#audit_axioms ProtogaLattice.Exec.reducedClaimC_eq
#audit_axioms ProtogaLattice.Exec.degLe_iff
#audit_axioms ProtogaLattice.Exec.roundChecksC_iff
#audit_axioms ProtogaLattice.Exec.prover_complete
#audit_axioms ProtogaLattice.Exec.cubeFn_ofFn
#audit_axioms ProtogaLattice.Exec.withCubeTab_eq

-- Foundations.Sumcheck.Computation.SumCheckTab
#audit_axioms ProtogaLattice.Exec.binEquiv_cons
#audit_axioms ProtogaLattice.Exec.two_mul_lt
#audit_axioms ProtogaLattice.Exec.two_mul_add_one_lt
#audit_axioms ProtogaLattice.Exec.cubeGet_ofFn
#audit_axioms ProtogaLattice.Exec.cubeGet_cons_symm
#audit_axioms ProtogaLattice.Exec.cubeGet_foldVec
#audit_axioms ProtogaLattice.Exec.cubeGet_eqVec
#audit_axioms ProtogaLattice.Exec.TExpr.fold_toV
#audit_axioms ProtogaLattice.Exec.TExpr.line_eq
#audit_axioms ProtogaLattice.Exec.TExpr.toPoly_foldr_add
#audit_axioms ProtogaLattice.Exec.TExpr.toPoly_firstMsg
#audit_axioms ProtogaLattice.Exec.TExpr.toPoly_prover
#audit_axioms ProtogaLattice.Exec.TExpr.toSpec_prover

-- Implementation.Folding.Range.Computation.NC
#audit_axioms ProtogaLattice.Exec.getElem_eqTabs_succ
#audit_axioms ProtogaLattice.Exec.getElem_eqTabs_zero
#audit_axioms ProtogaLattice.Exec.TExpr.toV_sumList
#audit_axioms ProtogaLattice.Exec.TExpr.toV_prodList
#audit_axioms ProtogaLattice.Exec.cubeGet_eqVec_eqTab
#audit_axioms ProtogaLattice.Exec.toV_ncTExpr
#audit_axioms ProtogaLattice.Exec.rangeList_nodup
#audit_axioms ProtogaLattice.Exec.toFinset_rangeList
#audit_axioms ProtogaLattice.Exec.VPoly.toMv_sumList
#audit_axioms ProtogaLattice.Exec.VPoly.toMv_prodList
#audit_axioms ProtogaLattice.Exec.tabPoly_eqTab
#audit_axioms ProtogaLattice.Exec.tabPoly_algebraMap
#audit_axioms ProtogaLattice.Exec.toMv_ncVPoly
#audit_axioms ProtogaLattice.Exec.toSpec_ncVPoly
#audit_axioms ProtogaLattice.Exec.ncAcceptsC_iff

-- Implementation.Folding.Range.Computation.Rq
#audit_axioms ProtogaLattice.Exec.val_binEquiv
#audit_axioms ProtogaLattice.Exec.RqC.toRq_scale
#audit_axioms ProtogaLattice.Exec.RqC.toRq_constC
#audit_axioms ProtogaLattice.Exec.coeff_rep_toRq
#audit_axioms ProtogaLattice.Exec.coeff_liftE_toRq
#audit_axioms ProtogaLattice.Exec.natDegree_liftE_lt
#audit_axioms ProtogaLattice.Exec.derivedClaim_eq
#audit_axioms ProtogaLattice.Exec.toRq_ncXC
#audit_axioms ProtogaLattice.Exec.NCRqProverC.toSpec_sc
#audit_axioms ProtogaLattice.Exec.NCRqProverC.toSpec_yhat
#audit_axioms ProtogaLattice.Exec.NCRqProverC.accepts_iff
#audit_axioms ProtogaLattice.Exec.NCRqProverC.toRq_xRP
#audit_axioms ProtogaLattice.Exec.NCRqProverC.toRq_xRPSel
#audit_axioms ProtogaLattice.Exec.cfTab_eq
#audit_axioms ProtogaLattice.Exec.toRq_ringEvalC
#audit_axioms ProtogaLattice.Exec.toSpec_ncRqHonestC
#audit_axioms ProtogaLattice.Exec.rowsHold_iff
#audit_axioms ProtogaLattice.Exec.ncRqC_complete
#audit_axioms ProtogaLattice.Exec.ncRqC_fresh
#audit_axioms ProtogaLattice.Exec.ncRqC_digit
#audit_axioms ProtogaLattice.Exec.ncRqC_sound
#audit_axioms ProtogaLattice.Exec.ncRqC_rejects

end ProtogaLattice.Tests.ExecRange
