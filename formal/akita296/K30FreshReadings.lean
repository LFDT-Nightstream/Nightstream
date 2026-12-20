import K30FreshBinding
import K30FreshCurve

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

structure Readings (K : Type) [Field K] (m : ℕ) (nodes : Fin 17 ↪ K)
    (samples : Fin (32 * m + 1) ↪ K) where
  table : Curve.Hint K m → PCS.Rows Width
  fixed : Grid →ₗ[F] Image
  single : K → Grid →ₗ[F] Image
  vector : (Fin 17 → K) → Image
  scalar : K → Image
  vector_injective : Function.Injective vector
  scalar_injective : Function.Injective scalar
  fixed_eq : ∀ y, fixed (table y).grid =
    vector (fun i => (Curve.fit samples y).eval (nodes i))
  single_eq : ∀ y x, single x (table y).grid = scalar ((Curve.fit samples y).eval x)
  sparse : ∀ (w : PCS.Rows Width) y, w ≠ table y → ∀ xs : Finset K,
    (∀ x ∈ xs, single x w.grid = single x (table y).grid) → xs.card < 2 ^ 24

structure Seal (K : Type) [Field K] (m : ℕ) (nodes : Fin 17 ↪ K)
    (samples : Fin (32 * m + 1) ↪ K) where
  Root : Type
  Proof : Type
  Link : Type
  pcs : PCS.Commitment Root Proof Link
  readings : Readings K m nodes samples

namespace Seal

variable {K : Type} [Field K] {m : ℕ} {nodes : Fin 17 ↪ K} {samples : Fin (32 * m + 1) ↪ K}
    (P : Seal K m nodes samples)

structure Certificate where
  root : P.Root
  fixed : P.Link
  value : K
  opening : P.Link

def checks (x : K) (a : Fin 17 → K) (c : P.Certificate) : Prop :=
  P.pcs.verifyMap P.readings.fixed c.root (P.readings.vector a) c.fixed = true ∧
  P.pcs.verifyMap (P.readings.single x) c.root (P.readings.scalar c.value) c.opening = true

def commit (y : Curve.Hint K m) := P.pcs.commit (P.readings.table y)

def certify (x : K) (y : Curve.Hint K m) : P.Certificate :=
  ⟨P.commit y, P.pcs.link P.readings.fixed (P.readings.table y), (Curve.fit samples y).eval x,
    P.pcs.link (P.readings.single x) (P.readings.table y)⟩

theorem complete (x : K) (y : Curve.Hint K m) :
    P.checks x (fun i => (Curve.fit samples y).eval (nodes i)) (P.certify x y) := by
  have lhs := P.pcs.completeMap P.readings.fixed (P.readings.table y)
  have rhs := P.pcs.completeMap (P.readings.single x) (P.readings.table y)
  rw [P.readings.fixed_eq] at lhs
  rw [P.readings.single_eq] at rhs
  exact ⟨lhs, rhs⟩

end Seal

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Readings
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Seal
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Seal.Certificate
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Seal.checks
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Seal.commit
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Seal.certify
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Seal.complete
