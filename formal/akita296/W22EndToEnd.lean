import W22Recovery
import W22Knowledge

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22.Public

open NightstreamFPrime.Spec (fieldModulus)
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
open Exec Exec.IVC Exec.IVC.Lane.JointHistory
open Fresh24.Transaction
open K30 (retries queries)
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Memory.fieldModulus 2
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (r : Early.Registered) (h : Early.Shape (Early.describe r)) (tx : Create)
  {bytes : ℕ} {Tape : Type} (parse : Reader (Body bytes)) (p : Family r bytes Tape)

noncomputable def compiled : W22.Family (Wire r bytes) Tape :=
  fun a z => compile r (p a z)

def forgery : Event (Wire r bytes) Tape := fun s z t => Forgery r h tx parse s (p s z) t
def failure : Event (Wire r bytes) Tape := fun s z t => Failure r h tx parse s (p s z) t
def collision : Event (Wire r bytes) Tape := fun s z t => Collision r h parse s (p s z) t

theorem reduce (s : Supply) (z : Tape) (t : Coins r bytes) (bad : failure r h tx parse p s z t) :
    (format r h parse).miss (compiled r p) s z t ∨ collision r h parse p s z t := by
  apply or_iff_not_imp_right.mpr
  intro clean
  refine ⟨?_, fun good => bad.2 ((classify r h tx parse s (p s z) t bad.1 good).resolve_right clean)⟩
  unfold compiled
  rw [compile_run]
  exact bad.1.2

variable [Fintype Tape] [Nonempty Tape]

theorem loss (bounded : ∀ s z, (p s z).QueryBound queries) :
    chance (failure r h tx parse p) ≤ 1 / 2^35 + (format r h parse).advantage (compiled r p) +
      chance (collision r h parse p) := by
  refine (mono (reduce r h tx parse p)).trans ((union _ _).trans (add_le_add ?_ le_rfl))
  exact (format r h parse).knowledge (compiled r p) fun s z => compile_bound r (p s z) (bounded s z)

theorem ten (bounded : ∀ s z, (p s z).QueryBound queries)
    (akita : (format r h parse).advantage (compiled r p) ≤ 1 / 2^12)
    (hash : chance (collision r h parse p) ≤ 1 / 2^13) :
    chance (forgery r h tx parse p) ≤ chance (failure r h tx parse p) ∧
    chance (failure r h tx parse p) ≤ 1 / 2^35 + 1 / 2^12 + 1 / 2^13 ∧
    (1 : ℝ) / 2^35 + 1 / 2^12 + 1 / 2^13 < 1 / 2^10 ∧
    ∀ s z, (format r h parse).Resources s (compiled r p s z) := by
  exact ⟨mono fun s z t => false_implies_failure r h tx parse s (p s z) t,
    (loss r h tx parse p bounded).trans (add_le_add (add_le_add le_rfl akita) hash), by norm_num,
    fun s z => (format r h parse).resources s (compile r (p s z)) (compile_bound r _ (bounded s z))⟩

end
end ProtogaLattice.Akita.W22.Public

#audit_axioms ProtogaLattice.Akita.W22.Public.reduce
#audit_axioms ProtogaLattice.Akita.W22.Public.loss
#audit_axioms ProtogaLattice.Akita.W22.Public.ten
