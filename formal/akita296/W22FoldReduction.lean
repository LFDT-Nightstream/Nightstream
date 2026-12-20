import W22FoldEvidence

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 600000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Ledger.Fold

open Exec Exec.IVC.Lane Exec.IVC.Lane.Live Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic

noncomputable section

variable (R : Registry) (v : Folded) {bytes : ℕ} {Tape Coin : Type}
  (parse : Reader (Body bytes)) (p : Family R bytes Tape) (pad : Padding R bytes)
  (P : Extractors R bytes Tape Coin) (x : Plan v P)
  (d : Draw v Coin) (a : Seed) (s : Supply) (z : Tape) (b : Bank R a bytes)

local notation "D" => deploy R a v
local notation "q" => arm R p pad a b (some v) s z
local notation "coins" => b (some v)

theorem requested (selected : chosen R p a s z b = some v)
    (ok : Automatic.accepted R parse p a s z b) (c : Fin 3)
    (rel : K30.Joint.Relations D parse s q coins c)
    (k : Fin (v.val c).val) {f : FoldClaim (LaneTypes R c a)}
    (hit : request R v parse p pad P x d a s z b c k = some f) :
    f.folds = k.val ∧ f.Accepted ((R.run c).app.scheme (List.ofFn a))
      ((R.run c).app.relation (List.ofFn a)) := by
  have reached := (ite_eq_left (show chosen R p a s z b = some v ∧
    Automatic.accepted R parse p a s z b from ⟨selected, ok⟩)).symm.trans hit
  obtain ⟨eq, _, accepted⟩ := K30.Joint.Walk.reached_accepted ((D).run c) (D).seed ((D).prior c)
    ((packet R v p pad a s z b).state.names c) (K30.Joint.W D parse s q coins c)
    (K30.Joint.w D parse s q coins c) (solver R v p P x d a s z b c)
    rfl rel.1 rel.2.1 rel.2.2 (k := k.val) (f := f) reached
  exact ⟨eq, accepted⟩

theorem stopped (selected : chosen R p a s z b = some v)
    (ok : Automatic.accepted R parse p a s z b) (c : Fin 3)
    (rel : K30.Joint.Relations D parse s q coins c)
    {f : FoldClaim (LaneTypes R c a)} (eq : result R v parse p pad P x d a s z b c = .inl f) :
    anyFailure R v parse p pad P x d a s z b := by
  obtain ⟨lt, _, accepted, failed⟩ := K30.Joint.Walk.failure ((D).run c) (D).seed ((D).prior c)
    ((packet R v p pad a s z b).state.names c) (K30.Joint.W D parse s q coins c)
    (K30.Joint.w D parse s q coins c) (solver R v p P x d a s z b c)
    rfl rel.1 rel.2.1 rel.2.2 eq
  have reached := K30.Joint.Walk.stopped_at ((D).run c) (D).seed ((D).prior c)
    ((packet R v p pad a s z b).state.names c) (K30.Joint.W D parse s q coins c)
    (K30.Joint.w D parse s q coins c) (solver R v p P x d a s z b c)
    rfl rel.1 rel.2.1 rel.2.2 eq
  let k : Fin (v.val c).val := ⟨f.folds, lt⟩
  refine ⟨⟨c, k⟩, f, ?_, accepted, ?_⟩
  · unfold request
    exact (ite_eq_left ⟨selected, ok⟩).trans reached
  · intro w agree
    apply failed w
    unfold solver
    exact (dite_eq_left lt).trans agree

theorem classify (r : LiveSchedule) (registered : Registered R r (some v))
    (selected : chosen R p a s z b = some v)
    (ok : Automatic.accepted R parse p a s z b)
    (success : K30.Joint.Success D parse s q coins)
    (bad : ¬Delivered R v parse p pad P x d a s z b r) :
    collision R v parse p pad P x d a s z b ∨ binding R v parse p pad P x d a s z b ∨
    anyFailure R v parse p pad P x d a s z b := by
  have verified := selected_accepts R v parse p pad a s z b selected ok
  have missing := mt (deliver R v parse p pad P x d a s z b r registered selected verified success) bad
  obtain ⟨c, failed⟩ := not_forall.mp missing
  have rel := success.2 c
  have linked := verified.1.1 c
  rcases K30.Joint.Walk.classify ((D).run c) (D).seed ((D).prior c)
      ((packet R v p pad a s z b).state.names c) ((packet R v p pad a s z b).state.output c)
      (K30.Joint.W D parse s q coins c) (K30.Joint.w D parse s q coins c)
      (solver R v p P x d a s z b c) rfl linked.2.1 linked.2.2 rel.1 rel.2.1 rel.2.2 with
    done | ⟨h, emitted, valid⟩ | ⟨h, emitted, valid⟩ | ⟨_, eq, _⟩
  · exact (failed done).elim
  · exact .inl (report_collision R v parse p pad P x d a s z b c h emitted valid)
  · exact .inr (.inl (report_kernel R v parse p pad P x d a s z b c h emitted valid))
  · exact .inr (.inr (stopped R v parse p pad P x d a s z b selected ok c rel eq))

theorem reduce (r : LiveSchedule) (registered : Registered R r (some v))
    (bad : failure R v parse p pad P x d r a s z b) :
    miss R parse p pad (some v) a s z b ∨ foldedHit R parse p pad a s z b ∨
    collision R v parse p pad P x d a s z b ∨ binding R v parse p pad P x d a s z b ∨
    anyFailure R v parse p pad P x d a s z b := by
  have selected := chosen_eq R r parse p (some v) a s z b registered bad.1
  obtain ⟨_, _, ok⟩ := bad.1
  by_cases good : K30.Joint.Success D parse s q coins
  · exact .inr (.inr (classify R v parse p pad P x d a s z b r registered selected ok good bad.2))
  have verified := selected_accepts R v parse p pad a s z b selected ok
  rcases K30.Joint.classify D parse s q coins ⟨verified, good⟩ with skipped | msis
  · exact .inl skipped
  · refine .inr (.inl ?_)
    unfold foldedHit foldedReport
    dsimp only
    rw [selected]
    exact (K30.Joint.solve_iff D parse s q coins).mpr msis

end
end ProtogaLattice.Akita.Automatic.Ledger.Fold

#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.requested
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.stopped
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.classify
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.reduce
