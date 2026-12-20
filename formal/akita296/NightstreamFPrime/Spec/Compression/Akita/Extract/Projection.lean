import Mathlib.Logic.Equiv.Fin.Basic
import ProtogaLattice.Foundations.Field.Fq2.Basic

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Extract

open ProtogaLattice.Exec (Fq2)

namespace Projection

abbrev Group (K : Type) (l c s : ℕ) :=
  (K × K × K × K) × (Fin l → K) × ((Fin c → K) × (Fin c → K)) × (Fin s → K)

def width (l c s : ℕ) := 4 + (l + (c + c + s))

def group {K : Type} (l c s : ℕ) (x : Fin (width l c s) → K) : Group K l c s :=
  let first := (Fin.appendEquiv 4 (l + (c + c + s))).symm x
  let next := (Fin.appendEquiv l (c + c + s)).symm first.2
  let last := (Fin.appendEquiv (c + c) s).symm next.2
  ((first.1 0, first.1 1, first.1 2, first.1 3), next.1, (Fin.appendEquiv c c).symm last.1, last.2)

end Projection

inductive Projection : Type → Type → Type 1 where
  | scalar {K Tail : Type} {n : ℕ} :
      Projection (Fin (n + 1) → K × Tail) K
  | vector {K Tail : Type} {n k : ℕ} (fit : k ≤ n) :
      Projection (Fin n → K × Tail) (Fin k → K)
  | base {Tail : Type} {n k q r : ℕ} (fit : k ≤ n) :
      Projection (Fin n → Fq2 q r × Tail) (Fin k → Fin q)
  | lookup {K Tail : Type} {n l c s : ℕ} (fit : Projection.width l c s ≤ n) :
      Projection (Fin n → K × Tail) (Projection.Group K l c s)

def Projection.decode {R C : Type} : Projection R C → R → C
  | .scalar, r => (r 0).1
  | .vector fit, r => fun i => (r (Fin.castLE fit i)).1
  | .base fit, r => fun i => (r (Fin.castLE fit i)).1.re
  | @Projection.lookup _ _ _ l c s fit, r =>
    group l c s fun i => (r (Fin.castLE fit i)).1

end NightstreamFPrime.Spec.Compression.Akita.Extract
