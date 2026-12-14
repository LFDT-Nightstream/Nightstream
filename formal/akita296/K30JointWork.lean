import K30JointCut
import K30RecursiveWork

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 450000

namespace ProtogaLattice.Akita.K30.Joint.Stage

open Protocols.IVC Exec
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)

noncomputable section

variable (d : Deployment) {Msg Tape : Type} (parse : Reader Msg)
  (p : Family d Msg Tape) (plan : Plan d Msg Tape)
  (s : Supply) (z : Tape) (t : Coins d Msg)

noncomputable def measured (c : Fin 3) :=
  let a := App d c
  let statement := (original d (p s z) t).state.names c
  let witnesses := (W d parse s (p s z) t c, w d parse s (p s z) t c)
  let start := Pending.startSplit (P := Unit) (K30.Walk.Core.scheme a d.seed) (a.relation d.seed)
    (fun _ _ _ _ => witnesses) (statement.claim ())
  Recursive.measureLoop a d.seed (solver d p plan s z t c) (d.prior c) start

theorem measured_spec (c : Fin 3) :
    (measured d parse p plan s z t c).1 =
      outcome d parse p plan s z t c ∧
    (measured d parse p plan s z t c).2 ≤ d.prior c := by
  unfold measured outcome traverse Walk.run
  exact Recursive.measureLoop_spec _ _ _ _ _

theorem calls_le :
    (∑ c, (measured d parse p plan s z t c).2) ≤ ∑ c, d.prior c :=
  Finset.sum_le_sum fun c _ => (measured_spec d parse p plan s z t c).2

theorem limit : (∑ c, d.prior c) ≤ 189 := by
  have h : (∑ c, d.prior c) ≤ ∑ _ : Fin 3, 63 :=
    Finset.sum_le_sum fun c _ => by have := d.depth c; omega
  exact h.trans (by decide)

end
end ProtogaLattice.Akita.K30.Joint.Stage

#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.measured
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.measured_spec
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.calls_le
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.limit
