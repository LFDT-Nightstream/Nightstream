import NightstreamFPrime.Spec.Compression.Akita.SetupInstances
import NightstreamFPrime.Spec.Compression.Akita.Key20Challenge

/-! The instances of Module-SIS of the opening of the schedule file
`crates/ns-compress/artifacts/key20.aks` (Akita, ePrint 2026/1983, revision of 2026-11-23,
Definition 3.2, Table 3, Section 10.3 and Appendix G).

- `views` has the instance of each matrix of the tower of `Extract/Tower.lean` for the numbers of
  `Key20.lean`, at the bound of the witness of `R_bind` of its level: 15 of the root, 7 of each
  of the levels 1 to 3, 3 of each of the levels 4 and 5, and 1 of the terminal.
- `instances` has the 13 instances that are not below another instance. A coefficient instance
  has the bound of its view. A Euclidean instance has the power of two that the file has in
  `collision_l2_sq`, which is the bound that the Akita code prices.
  `tests/AkitaSchedules.lean` compares the list with the file.
- `views_covered` states that each view is below an instance of the list, so each bound of a
  witness of `R_bind` is at most the bound that the file prices. `instances_exact` gives the
  numbers of the list, and that the list has no instance without a view and no two instances in
  the order `Instance.Below`.
- `reduced` and `reduced_key` state that the list is complete: each solution of a witness of
  `R_bind` of the tower, and each solution of the reduction `tableCollision` for the key
  commitment at a bound of at most `η_A`, gives a solution of an instance of the list
  (`Reduces`).
- `Shared S` states that each matrix of the opening is the view of the flat setup vector `S` with
  the degree, the rank and the width of its instance in `views`, and `shared_ofSetup` gives such
  keys. `reduced_shared` and `reduced_key_shared` are `reduced` and `reduced_key` for these keys:
  each solution gives a solution of Module-SIS for the view of `S` of an instance of `views`
  (`Setup.Solved`). So the list `views` is the list of the matrices that the verifier uses.
- `views_fit` states that each view reads at most `2^18` cells of `S`, and that `A` of the levels
  2 and 4 read `2^18` cells. `shared_setup` is Akita Lemma 10.20 (i) for the 43 views.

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

namespace Key20

open Extract

/-- The instances of the matrices of a level after the root, with the norm and the bound of
`A`. -/
def levelViews (L : Level) (euclidean : Bool) (bound : ℕ) : List Instance :=
  L.shape.instances euclidean bound ++ L.opening.instances

end Key20

end NightstreamFPrime.Spec.Compression.Akita
