import ProtogaLattice.Implementation.Folding.Stack.Computation.Twist
import ProtogaLattice.Implementation.CCS.Computation.Prover
import ProtogaLattice.Proofs.Folding.Stack.Reads

/-!
# The step's readings and stacked claims, executable

Decision records: `paper/decisions/DR-015-merged-sumcheck.md` and
`paper/decisions/DR-027-stacked-claims.md`. The spec is `Proofs.Folding.Stack.Reads`, at the instance of
`Implementation.Folding.Stack.Computation.Twist` (`E = Fq2 q r` with the basis `1, u`, `R_q = RqC q N` through `RqC.toRq`, v1's
twist `negaRingTwist`) and a layout `idx : {0,1}^{ℓ₀} ≃ Fin M` of the coefficient slots. A claim
`Y_l ∈ R_q ⊗ E` is held by its two coordinates in `RqC q N`.

* `readCfC C Y = ∑_l ∑_{t<N} C_{l,t} Ŷ_{l,t}`, the reading of the vectors `C_l ∈ E^N`
  (`readCfC_eq`).
* `eqLoC x` is `ê(x)` on the `N` coefficients: `eq(idx⁻¹ t, x)` at a slot `t < M`, `0` past the
  slots.
* `stackCfC bits C λ` are the stacked vectors `G_l = ∑_k eq(λ, bits(k)) C_{k,l}` (`stackCfC_eq`),
  and `stackClaimC` is the stacked claim `∑_l G_l · Y_l` (`stackClaimC_eq`).
-/

namespace ProtogaLattice.Exec

open Finset ProtogaLattice.Math ProtogaLattice.RoK ProtogaLattice.Protocols

variable {q r N M : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] {ℓ₀ ℓ₁ s ℓ J n : ℕ}

/-- DR-003's basis `bE` of `E = F_q[u]/(u^2 − r)`: `1, u`. -/
local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))

/-- The representative of `R_q` (`Protocols.negaCoeffRep`). -/
local notation "crT" => negaCoeffRep q N

/-- The ring twist of `X^N + 1` (`Protocols.negaRingTwist`). -/
local notation "rtT" => negaRingTwist q N

/-- The reading `∑_l ∑_{t<N} C_{l,t} Ŷ_{l,t}` of the vectors `C_l ∈ E^N` on the claims `Y_l`. -/
def readCfC (C : Fin n → Fin N → Fq2 q r) (Y : Fin n → Fin 2 → RqC q N) : Fq2 q r :=
  ∑ l, ∑ t, C l t * liftCoeff (Y l) t

theorem readCfC_eq (C : Fin n → Fin N → Fq2 q r) (Y : Fin n → Fin 2 → RqC q N) :
    readCfC C Y = readCf crT bF C fun l a => RqC.toRq (Y l a) := by
  simp only [readCfC, readCf, coeff_liftE_toRq]

/-- `ê(x)` on the coefficients: `eq(idx⁻¹ t, x)` at a slot `t < M`, `0` past the slots. -/
def eqLoC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (x : Fin ℓ₀ → Fq2 q r) (t : Fin N) : Fq2 q r :=
  if h : t.val < M then eqVal (cube (idx.symm ⟨t, h⟩)) x else 0

/-- The stacked vectors `G_l = ∑_k eq(λ, bits(k)) C_{k,l}` of the readings `C_k`. -/
def stackCfC (bits : Fin J ↪ (Fin ℓ → Bool)) (C : Fin J → Fin n → Fin N → Fq2 q r)
    (lam : Fin ℓ → Fq2 q r) (l : Fin n) (t : Fin N) : Fq2 q r :=
  ∑ k, eqVal lam (cube (bits k)) * C k l t

omit [NeZero N] in
theorem stackCfC_eq (bits : Fin J ↪ (Fin ℓ → Bool)) (C : Fin J → Fin n → Fin N → Fq2 q r)
    (lam : Fin ℓ → Fq2 q r) : stackCfC bits C lam = stackCf bits C lam := by
  funext l t
  simp only [stackCfC, stackCf, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]

/-- The stacked claim `∑_l G_l · Y_l ∈ R_q ⊗ E`, by its two coordinates. -/
def stackClaimC (bits : Fin J ↪ (Fin ℓ → Bool)) (C : Fin J → Fin n → Fin N → Fq2 q r)
    (lam : Fin ℓ → Fq2 q r) (Y : Fin n → Fin 2 → RqC q N) : Fin 2 → RqC q N :=
  ∑ l, mulCoordC (stackCfC bits C lam l) (Y l)

theorem stackClaimC_eq (bits : Fin J ↪ (Fin ℓ → Bool)) (C : Fin J → Fin n → Fin N → Fq2 q r)
    (lam : Fin ℓ → Fq2 q r) (Y : Fin n → Fin 2 → RqC q N) :
    (fun a => RqC.toRq (stackClaimC bits C lam Y a)) =
      stackClaim bF rtT bits C lam fun l a => RqC.toRq (Y l a) := by
  funext a
  rw [stackClaimC, stackClaim, Finset.sum_apply, Finset.sum_apply, ← RqC.equivRq_apply, map_sum]
  refine sum_congr rfl fun l _ => ?_
  rw [RqC.equivRq_apply, ← stackCfC_eq, ← mulCoordC_eq]

end ProtogaLattice.Exec
