import ProtogaLattice.Foundations.Polynomials.Ideal
import ProtogaLattice.Foundations.Commitments.Defs

/-!
# PGL-Fold: the verifier of Figure 2

Paper: Section 5.2, Definition 10 and Figure 2 (lines 493–603), Theorem 2 (lines 507–511).

Figure 2 with ERR-PGL-001 and ERR-PGL-002 applied: the prover's quotients are `K_rs` for
`0 ≤ r ≤ s ≤ k`, with `Z_rs = Y_r (Y_s − 1)` in the `k + 1` variables `Y_0, …, Y_k`. The verifier
sets `y_0 ← 1` (Cyclo's trick) and samples `y_1, …, y_k`. Index conventions:

* `lagrange R (k + 1) j.castSucc` for `j ≤ k` is Definition 10's `L_j` (`L_0 = Y_0`,
  `L_j = Y_j − Y_{j−1}`). The ghost zero witness, with `L_{k+1} = 1 − Y_k`, contributes nothing
  and is omitted;
* inputs are numbered `0, …, k`, the accumulator first (`FoldInput.cms`, `FoldInput.xs`);
* `F i` for `i : Fin t` is the paper's `F_{i+1}`, and `δ⃗_ℓ = δ^{2^ℓ}` for `ℓ < t` (line 541).

`foldVerifier` is the verifier's output instance as a pure function of the input, the prover's
messages and the challenges. The verifier's degree check `deg K_rs ≤ d − 2` is stated where it is
used. `FoldProver` is a deterministic prover that has fixed its input instances.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial ProtogaLattice.Algebra ProtogaLattice.Relations

variable {R : Type*} [CommRing R]

/-- `∑_{j=0}^{k} L_j(y) w_j` at `y = (y_0, …, y_k)`: Figure 2's `w*`, `t*` and `x^{RP,*}`. -/
noncomputable def fig2Comb {k m : ℕ} (y : Fin (k + 1) → R) (w : Fin (k + 1) → Fin m → R) :
    Fin m → R :=
  fun c => ∑ j : Fin (k + 1), eval y (lagrange R (k + 1) j.castSucc) * w j c

/-- At `k = 1`, `w*(y) = y_0 w_0 + (y_1 - y_0) w_1`. -/
theorem fig2Comb_one {m : ℕ} (y : Fin 2 → R) (w : Fin 2 → Fin m → R) :
    fig2Comb y w = fun c => y 0 * w 0 c + (y 1 - y 0) * w 1 c := by
  funext c
  simp [fig2Comb, eval_lagrange, Fin.sum_univ_two]
  rfl

/-- Figure 2's challenge point with Cyclo's trick (line 587): `y_0 = 1`, then `y_1, …, y_k`. -/
def fig2Point {k : ℕ} (y : Fin k → R) : Fin (k + 1) → R :=
  Fin.cons 1 y

/-- Figure 2's verifier input: the accumulator instance and `k` fresh instances. -/
structure FoldInput (R : Type*) (κ mRP t k : ℕ) where
  acc : AccInst R κ mRP t
  fresh : Fin k → FoldInst R κ mRP

/-- The commitments `t_0, …, t_k`, accumulator first. -/
def FoldInput.cms {κ mRP t k : ℕ} (inp : FoldInput R κ mRP t k) : Fin (k + 1) → Fin κ → R :=
  Fin.cons inp.acc.cm fun j => (inp.fresh j).cm

/-- The range-proof instances `x_0^{RP}, …, x_k^{RP}`, accumulator first. -/
def FoldInput.xs {κ mRP t k : ℕ} (inp : FoldInput R κ mRP t k) : Fin (k + 1) → Fin mRP → R :=
  Fin.cons inp.acc.x fun j => (inp.fresh j).x

/-- Figure 2's verifier output `(t*, x^{RP,*}, β*, e*)` with `y_0 ← 1`, from the input, the
prover's messages `F_1, …, F_t` and `(K_rs)_{0 ≤ r ≤ s ≤ k}`, and the challenges
`δ, α, y_1, …, y_k`: `t* = ∑_j L_j(y) t_j`, `x^{RP,*} = ∑_j L_j(y) x_j^{RP}`,
`β*_ℓ = β_ℓ + α δ^{2^ℓ}` and `e* = F(α) + ∑_{r ≤ s} K_rs(y) Z_rs(y)`, where
`F(α) = e + ∑_{i=1}^t F_i α^i`. -/
noncomputable def foldVerifier {κ mRP t k : ℕ} (inp : FoldInput R κ mRP t k) (δ α : R)
    (F : Fin t → R) (K : Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R)
    (y : Fin k → R) : AccInst R κ mRP t where
  cm := fig2Comb (fig2Point y) inp.cms
  x := fig2Comb (fig2Point y) inp.xs
  β := fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)
  e := inp.acc.e + ∑ i : Fin t, F i * α ^ ((i : ℕ) + 1) +
    ∑ r, ∑ s, if r ≤ s then eval (fig2Point y) (K r s) * eval (fig2Point y) (zPoly R r s) else 0

/-- A deterministic prover for Figure 2 that has fixed its input instances. By its type, each
message depends only on the challenges sent before it: `F_1, …, F_t` on `δ`, the `K_rs` on `δ`
and `α`, and the output witness `(w*, s*)` on `δ`, `α` and `y_1, …, y_k`. -/
structure FoldProver (R : Type*) [CommRing R] (m t k : ℕ) where
  F : R → Fin t → R
  K : R → R → Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R
  out : R → R → (Fin k → R) → RelWit R m

end ProtogaLattice.Protocols
