import K30FreshStep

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

abbrev Cube (m : ℕ) := Fin m → Bool
abbrev Wire (K : Type) (m : ℕ) := Fin m → K
abbrev Mask (I K : Type) := I → I → K

variable {I K : Type} [Field K] {m : ℕ}

def embed (K : Type) [Field K] (b : Cube m) : Wire K m :=
  fun j => if b j then 1 else 0

def feature (z : Wire K m) (b : Cube m) : K :=
  ∏ j, if b j then z j else 1 - z j

def AlongCurves (m : ℕ) (V : Wire K m → K) : Prop :=
  ∀ p : Fin m → Polynomial K, (∀ j, (p j).natDegree ≤ 16) →
    ∃ g : Polynomial K, g.natDegree ≤ 32 * m ∧ ∀ x, g.eval x = V (fun j => (p j).eval x)

variable [Fintype I]

def dot (u v : I → K) : K := ∑ i, u i * v i

open Classical in
def row (M : Mask I K) (i j : I) : K := if i = j then 0 else M i j

def value (M : Mask I K) (d v : I → K) : K :=
  ∑ i, v i * (d i * v i + dot (row M i) v)

def evaluate (M : Mask (Cube m) K) (d : Cube m → K) (z : Wire K m) : K := value M d (feature z)

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.embed
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.feature
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.AlongCurves
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.dot
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.row
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.value
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.evaluate
