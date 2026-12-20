import W22SelectedProjection
import W22SelectedMSIS

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic

open Exec
open K30 (queries retries)
open K30.Joint (Deployment)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader Address)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (R : Registry) {bytes : ℕ} {Tape : Type} (parse : Reader (Body bytes))
  (p : Family R bytes Tape) (pad : Padding R bytes)
  (P : Programs R bytes Tape) (x : Schedule R P)
  (r : Seed) (s : Supply) (z : Tape) (b : Bank R r bytes)

def Receipt : Tag → Prop
  | none => W22.Public.Receipt (R.direct r) (R.shape r) R.tx parse s (arm R p pad r b none s z) (b none)
  | some v => K30.Joint.Public.Recovered (deploy R r v) parse (arm R p pad r b (some v))
      (plan R p P r b v x) s z (b (some v))

def collisionAt : Tag → Prop
  | none => W22.Public.Collision (R.direct r) (R.shape r) parse s (arm R p pad r b none s z) (b none)
  | some v => K30.Joint.digest (deploy R r v) parse (arm R p pad r b (some v))
      (plan R p P r b v x) s z (b (some v))

def bindingAt : Tag → Prop
  | none => False
  | some v => K30.Joint.binding (deploy R r v) parse (arm R p pad r b (some v))
      (plan R p P r b v x) s z (b (some v))

def targetAt : Tag → Prop
  | none => False
  | some v => K30.Joint.Stage.root (deploy R r v) parse (arm R p pad r b (some v))
      (plan R p P r b v x) s z (b (some v))

def active (e : ∀ a, Supply → Tape → Bank R a bytes → Tag → Prop) : Event R bytes Tape :=
  fun a t y u => e a t y u (chosen R p a t y u)

def failure : Event R bytes Tape := fun a t y u =>
  accepted R parse p a t y u ∧ ¬active R p (Receipt R parse p pad P x) a t y u

def collision := active R p (collisionAt R parse p pad P x)
def binding := active R p (bindingAt R parse p pad P x)
def target := active R p (targetAt R parse p pad P x)

theorem original_statement (i : Tag) (h : Receipt R parse p pad P x r s z b i) :
    Statement R r i ((arm R p pad r b i s z).run (oracle R r b i)) := by
  cases i with
  | none => exact ⟨_, h.2⟩
  | some _ => exact ⟨_, h.2⟩

theorem false_implies_failure (bad : forgery R parse p r s z b) :
    failure R parse p pad P x r s z b :=
  ⟨bad.1, fun got => ((forgery_selected R parse p pad r s z b).mp bad).2
    (original_statement R parse p pad P x r s z b (chosen R p r s z b) got)⟩

theorem reports_disjoint (hit : directHit R parse p pad r s z b) :
    ¬foldedHit R parse p pad r s z b := by
  unfold directHit directReport at hit
  unfold foldedHit foldedReport
  dsimp only at hit ⊢
  cases h : chosen R p r s z b with
  | none => exact Bool.false_ne_true
  | some v =>
    rw [h] at hit
    exact (Bool.false_ne_true hit).elim

end
end ProtogaLattice.Akita.Automatic

#audit_axioms ProtogaLattice.Akita.Automatic.original_statement
#audit_axioms ProtogaLattice.Akita.Automatic.false_implies_failure
#audit_axioms ProtogaLattice.Akita.Automatic.reports_disjoint
