import W22Verifier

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

noncomputable section

variable (r : Early.Registered) (h : Early.Shape (Early.describe r)) (tx : Create)

abbrev Histories := ∀ c, List (Application.run r c).Witness

def Realizes (o : Output r) (ws : Histories r) : Prop :=
  ExecutesCreate tx (endpoints r h o) fun boundary =>
    ∀ i, let c := lane r h i
         let run := Application.run r c
         boundary.initial i = List.ofFn run.initial ∧ boundary.final i = List.ofFn (o c).final ∧
         (ws c).length = 1 ∧ (run.statement 1 (o c)).Executes (run.trace (ws c))

def Statement (o : Output r) : Prop := ∃ ws, Realizes r h tx o ws

variable {bytes : ℕ} (parse : Reader (Body bytes)) (s : Supply)
  (p : Prover r bytes) (t : Coins r bytes)

def original := p.run t.1

def bound := register r (original r p t).output (original r p t).input

noncomputable def table := (format r h parse).recover s (compile r p) t

noncomputable def histories : Histories r :=
  fun c => Application.history (bound r p t) (table r h parse s p t) c

def Receipt : Prop :=
  Decommits (keys s) (fun _ => 51) (fun _ => True) ((original r p t).data 0).commitment
    ((format r h parse).openingOf s (compile r p) t) ∧
  Realizes r h tx (original r p t).output (histories r h parse s p t)

def Collision : Prop := Application.Collision (bound r p t) (table r h parse s p t)

def Failure : Prop :=
  verify r h tx parse s (original r p t) t.1 ∧ ¬ Receipt r h tx parse s p t

def Forgery : Prop :=
  verify r h tx parse s (original r p t) t.1 ∧ ¬ Statement r h tx (original r p t).output

theorem false_implies_failure (bad : Forgery r h tx parse s p t) : Failure r h tx parse s p t :=
  ⟨bad.1, fun receipt => bad.2 ⟨_, receipt.2⟩⟩

theorem classify (accepted : verify r h tx parse s (original r p t) t.1)
    (good : (format r h parse).Good s (compile r p) t) :
    Receipt r h tx parse s p t ∨ Collision r h parse s p t := by
  obtain ⟨opened, clear⟩ := good
  rw [compile_run, registration] at clear
  have rows : Early.ClearedRows (Early.describe (bound r p t)) (table r h parse s p t) := clear
  rcases Application.classify _ _ (fixed r _ _) rows with ran | report
  · left
    rw [compile_run] at opened
    refine ⟨opened, ?_, (check_iff _ _).mp accepted.1⟩
    intro i
    let c := lane r h i
    obtain ⟨one, exec⟩ := ran c
    rw [statement] at exec
    exact ⟨rfl, rfl, one, exec⟩
  · exact .inr report

end
end ProtogaLattice.Akita.W22.Public

#audit_axioms ProtogaLattice.Akita.W22.Public.false_implies_failure
#audit_axioms ProtogaLattice.Akita.W22.Public.classify
