import W22FoldKnowledge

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

def packet : K30.Joint.Public.Proof D bytes := K30.Joint.original D q coins

theorem submitted_packet (h : chosen R p a s z b = some v) :
    submitted R p a s z b = ⟨some v, packet R v p pad a s z b⟩ := by
  have same := Automatic.result R p pad a s z b
  change (submitted R p a s z b).1 = some v at h
  unfold packet K30.Joint.original
  generalize submitted R p a s z b = out at same h ⊢
  obtain ⟨i, proof⟩ := out
  change i = some v at h
  subst i
  exact congrArg (Sigma.mk (some v)) same.symm

theorem selected_accepts (h : chosen R p a s z b = some v)
    (ok : Automatic.accepted R parse p a s z b) :
    K30.Joint.Accepted D parse s q coins := by
  have selected := (verify_selected R parse p pad a s z b).mp ok
  rw [h] at selected
  exact selected

def histories : Histories R :=
  fun c => K30.Joint.Walk.history (R.run c) (D).seed (result R v parse p pad P x d a s z b c)

def Delivered (r : LiveSchedule) : Prop :=
  K30.Joint.Openings D parse s q coins ∧
    Realizes R r (original R p a s z b) (histories R v parse p pad P x d a s z b)

def failure (r : LiveSchedule) : Event R bytes Tape := fun t u y w =>
  accepted R r parse p t u y w ∧ ¬Delivered R v parse p pad P x d t u y w r

theorem false_implies_failure (r : LiveSchedule) (bad : forgery R r parse p a s z b) :
    failure R v parse p pad P x d r a s z b :=
  ⟨bad.1, fun h => bad.2 ⟨_, h.2⟩⟩

theorem deliver (r : LiveSchedule) (registered : Registered R r (some v))
    (selected : chosen R p a s z b = some v)
    (ok : K30.Joint.Accepted D parse s q coins) (good : K30.Joint.Success D parse s q coins)
    (done : ∀ c, K30.Joint.Walk.Recovered (R.run c) (D).seed ((D).prior c)
      ((packet R v p pad a s z b).state.output c) (result R v parse p pad P x d a s z b c)) :
    Delivered R v parse p pad P x d a s z b r := by
  refine ⟨good.1, ?_⟩
  rw [original_eq R p pad a s z b (some v) selected]
  apply folded_realizes R r a v registered (packet R v p pad a s z b).state
  refine ⟨ok.1.1, ?_, (Fresh24.Transaction.check_iff _ _).mp ok.1.2⟩
  intro c
  refine ⟨rfl, rfl, ?_⟩
  erw [(ok.1.1 c).1]
  exact done c

def measured (c : Fin 3) :=
  let A := (R.run c).app
  let proof := (packet R v p pad a s z b).state.names c
  let start := Pending.startSplit (P := Unit) (K30.Walk.Core.scheme A (D).seed) (A.relation (D).seed)
    (fun _ _ _ _ => (K30.Joint.W D parse s q coins c, K30.Joint.w D parse s q coins c))
    (proof.claim ())
  K30.Recursive.measureLoop A (D).seed (solver R v p P x d a s z b c) ((D).prior c) start

theorem measured_spec (c : Fin 3) :
    (measured R v parse p pad P x d a s z b c).1 = result R v parse p pad P x d a s z b c ∧
      (measured R v parse p pad P x d a s z b c).2 ≤ (v.val c).val :=
  K30.Recursive.measureLoop_spec _ _ _ _ _

theorem calls_le : (∑ c, (measured R v parse p pad P x d a s z b c).2) ≤ count v :=
  Finset.sum_le_sum fun c _ => (measured_spec R v parse p pad P x d a s z b c).2

end
end ProtogaLattice.Akita.Automatic.Ledger.Fold

#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.submitted_packet
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.selected_accepts
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.Delivered
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.false_implies_failure
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.deliver
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.measured_spec
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.calls_le
