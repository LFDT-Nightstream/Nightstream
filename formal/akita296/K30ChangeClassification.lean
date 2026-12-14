import K30ChangeReportsAll
import K30ChangeCalls

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 850000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Fold

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

variable (r : Programs) {X Msg Tape Coin : Type} (parse : Reader Msg) (guard : Filter r X)
  (p : Producer r X Msg Tape) (P : Extractors r Msg Tape Coin) (x : Plan P)
  (d : Draw Coin) (a : Seed) (s : Supply) (z : Tape) (t : Coins (r.deploy a) Msg)
local notation "D" => r.deploy a
local notation "q" => p a s z
local notation "out" => original D q t

theorem requested (ok : Accepted D parse (guard a) s q t) (c : Fin 4)
    (rel : Relations D parse s q t c) (k : Fin 2) {f : FoldClaim (LaneTypes r c a)}
    (hit : request r parse guard p P x d a s z t c k = some f) :
    f.folds = k.val ∧ f.Accepted (((D).app c).scheme (D).seed) (((D).app c).relation (D).seed) := by
  have reached := (ite_eq_left ok).symm.trans hit
  obtain ⟨eq, _, accepted⟩ := Walk.reached_accepted ((D).app c) (D).seed 2 ((out).state.names c)
    (W D parse s q t c) (w D parse s q t c) (solver r p P x d a s z t c)
    rfl rel.1 rel.2.1 rel.2.2 (k := k.val) (f := f) reached
  exact ⟨eq, accepted⟩

theorem classify (ok : Accepted D parse (guard a) s q t) (success : Success D parse s q t) :
    (∀ c, complete r parse p P x d a s z t c) ∨ collision r parse p P x d a s z t ∨
      binding r parse p P x d a s z t ∨ anyFailure r parse guard p P x d a s z t := by
  by_cases good : ∀ c, complete r parse p P x d a s z t c
  · exact .inl good
  right
  obtain ⟨c, bad⟩ := not_forall.mp good
  have rel := success.2 c
  rcases Walk.classify ((D).app c) (D).seed 2 ((out).state.names c)
      (W D parse s q t c) (w D parse s q t c) (solver r p P x d a s z t c)
      rfl rel.1 rel.2.1 rel.2.2 with done | ⟨h, hit, _⟩ | ⟨f, eq, lt, _, accepted, failed⟩
  · exact (bad done).elim
  · exact (report r parse p P x d a s z t c hit).imp_right .inl
  · have reached := Walk.stopped_at ((D).app c) (D).seed 2 ((out).state.names c)
      (W D parse s q t c) (w D parse s q t c) (solver r p P x d a s z t c)
      rfl rel.1 rel.2.1 rel.2.2 eq
    let k : Fin 2 := ⟨f.folds, lt⟩
    refine .inr (.inr ⟨(c,k), f, ?_, accepted, ?_⟩)
    · unfold request
      exact (ite_eq_left ok).trans reached
    · intro ans agree
      apply failed ans
      unfold solver
      exact (dite_eq_left lt).trans agree

end
end ProtogaLattice.Akita.K30.Change.Fold

#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.requested
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.classify
