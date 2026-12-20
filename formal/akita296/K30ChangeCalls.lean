import K30ChangeSelection

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 850000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Fold

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

variable (r : Programs) {X Msg Tape Coin : Type} (parse : Reader Msg) (guard : Filter r X)
  (p : Producer r X Msg Tape) (P : Extractors r Msg Tape Coin) (x : Plan P)
  (d : Draw Coin) (a : Seed) (s : Supply) (z : Tape) (t : Coins (r.deploy a) Msg)
local notation "D" => r.deploy a
local notation "q" => p a s z
local notation "out" => original D q t

def complete (c : Fin 4) : Prop :=
  Walk.Recovered ((D).app c) (D).seed 2 ((out).state.names c) (result r parse p P x d a s z t c)

noncomputable def histories (c : Fin 4) : List (LaneTypes r c a).Witness :=
  Walk.history ((D).app c) (D).seed (result r parse p P x d a s z t c)

noncomputable def measured (c : Fin 4) :=
  Walk.measured ((D).app c) (D).seed 2 ((out).state.names c)
    (W D parse s q t c) (w D parse s q t c) (solver r p P x d a s z t c)

noncomputable def calls := ∑ c, (measured r parse p P x d a s z t c).2

theorem cost (c : Fin 4) :
    (measured r parse p P x d a s z t c).1 = result r parse p P x d a s z t c ∧
    (measured r parse p P x d a s z t c).2 ≤ 2 :=
  Walk.measured_spec ((D).app c) (D).seed 2 ((out).state.names c)
    (W D parse s q t c) (w D parse s q t c) (solver r p P x d a s z t c)

theorem calls_le : calls r parse p P x d a s z t ≤ 8 := by
  refine (Finset.sum_le_sum (s := Finset.univ) (g := fun _ : Fin 4 => 2)
    fun c _ => (cost r parse p P x d a s z t c).2).trans ?_
  decide

theorem calls_eq (done : ∀ c, complete r parse p P x d a s z t c) :
    calls r parse p P x d a s z t = 8 := by
  refine (Finset.sum_congr (s₁ := Finset.univ) (g := fun _ : Fin 4 => 2) rfl fun c _ =>
    Walk.successful_calls ((D).app c) (D).seed 2 ((out).state.names c)
      (W D parse s q t c) (w D parse s q t c) (solver r p P x d a s z t c) (done c)).trans ?_
  decide

end
end ProtogaLattice.Akita.K30.Change.Fold

#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.complete
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.histories
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.measured
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.cost
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.calls_le
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.calls_eq
