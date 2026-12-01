import NightstreamFPrime.Spec.Compression.Akita.SetupInstances
import NightstreamFPrime.Spec.Compression.Akita.CommonChallenge

/-! The instances of Module-SIS of the matrices of a level after the root (Akita, ePrint
2026/1983, revision of 2026-11-23, Definition 3.2, Table 3, Section 10.3 and Appendix G).

- `Covered.left` and `Covered.right`: a list that covers `first ++ second` covers each part.
- `levelViews` has the instance of each matrix of a level, with the norm and the bound of `A`.
  `Key30Instances.lean` uses it for `key30.aks`.

Lean has no statement on the hardness of an instance. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita

open Setup (Instance)

theorem Covered.left {list first second : List Instance} (covered : Covered list (first ++ second)) :
    Covered list first :=
  fun v member => covered v (List.mem_append_left _ member)

theorem Covered.right {list first second : List Instance}
    (covered : Covered list (first ++ second)) : Covered list second :=
  fun v member => covered v (List.mem_append_right _ member)

namespace Common

open Extract

/-- The instances of the matrices of a level after the root, with the norm and the bound of
`A`. -/
def levelViews (L : Level) (euclidean : Bool) (bound : ℕ) : List Instance :=
  L.shape.instances euclidean bound ++ L.opening.instances

end Common

end NightstreamFPrime.Spec.Compression.Akita
