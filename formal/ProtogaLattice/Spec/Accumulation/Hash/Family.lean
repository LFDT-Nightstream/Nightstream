import ProtogaLattice.Spec.Accumulation.Hash.EquationSystem
import ProtogaLattice.Foundations.Sumcheck.Computation.SumCheck

/-!
# Many instances of one system of polynomial equations, and padding to a power of two

Paper: ePrint 2025/753, Construction 10.4 (the `ℓ₁` pairs `(x_i, w_i)` that one accumulation
takes), Theorem 9.1 and Remark 9.3. Decision record:
`paper/decisions/DR-041-refresh-certificate.md`, section 2: a certificate batches the 65 step
instances of one circuit kind in a slot's pending set.

* `FamilySat xs ws`: `l` pairs of one system, each in the relation `R⊚` of Definition 5.2.
* `padCube fill v` extends `l` values to `{0,1}^λ` in the binary order of `binEquiv`, with `fill`
  at every index from `l` on. Theorem 9.1 takes the number `ℓ` of claims as a power of two, and
  Remark 9.3 lifts this with dummy claims. The paper does not say what a dummy claim is, nor which
  order of bits its `binary` is. The choice here is `binEquiv`, whose bit `s` weighs `2^s`.

Construction 10.4 pads claims of the accumulation relation, not pairs of the system: `ℓ` counts
the `ℓ₁` fresh claims with the `ℓ₂` old accumulators. `Spec.Accumulation.Hash.Relation` gives the
dummy claim. A family of pairs can also be padded, with any satisfying pair as `fill`
(`familySat_padCube_iff`). The zero pair does not satisfy this project's step circuits, which hold
`1` in column `0`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open ProtogaLattice.Exec

/-- `l` public inputs and witnesses of one system, each pair in the relation. -/
def EquationSystem.FamilySat {F K : Type*} [Field F] [Field K] [Algebra F K] {m κ k : ℕ}
    (S : EquationSystem F m κ k) {l : ℕ} (xs : Fin l → Fin κ → K)
    (ws : Fin l → Fin k → K) : Prop :=
  ∀ j, S.Sat (xs j) (ws j)

/-- `l` values extended to `{0,1}^λ` in the binary order, with `fill` from index `l` on. -/
def padCube {α : Type*} (fill : α) {l lam : ℕ} (v : Fin l → α) (i : Fin lam → Bool) : α :=
  if h : (binEquiv lam i).val < l then v ⟨(binEquiv lam i).val, h⟩ else fill

end ProtogaLattice.Protocols.HashAccumulation
