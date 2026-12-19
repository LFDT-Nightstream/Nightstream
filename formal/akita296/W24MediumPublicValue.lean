import W24CreatePublicValue
import W24MediumFreshValue

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

open Exec Math
open Exec.Memory (fieldModulus)
open Exec.IVC.DirectFresh.ThreeRunCreate (linked512)
open Pieces.V2 (Registered)
open Pieces.V2.Linked (Draws)
open Wire.Native (cellColumns matrix_public publicContribution)
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 fieldModulus 2

noncomputable def publicColumns (st : Registered) (d : Draws)
    (c : Fin 5) (m : Fin 4) : Fin 9 → E :=
  cellColumns (List.ofFn (d.fresh (linked512.group c))) ((st.lane c).dk.cs.mats m)

theorem freshKnown_public (st : Registered) (d : Draws) (c : Fin 5) (m : Fin 4) :
    freshKnown st d c (some m.succ) =
      publicContribution (publicColumns st d c m) (List.ofFn (st.hdr c).state) := by
  exact matrix_public st.geom st.profile st.hdr linked512
    (List.ofFn (d.fresh (linked512.group c))) c m rfl

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.freshKnown_public
