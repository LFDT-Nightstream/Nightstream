import W22Verifier
import K30JointHash

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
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

open K30.Joint.Public (terminalOpening terminalOpening_injective)
open Protocols.IVC (HashInput)
open Exec.IVC.AdaptiveFoldGame

noncomputable section

variable (r : Early.Registered) (a b : Output r) (c : Fin r.k)

def stateInput : HashInput (r.circuits.lane c).types :=
  ⟨(r.circuits.lane c).scheme.key, 1, (job r a c).statement.start,
    (job r a c).statement.finish, (r.circuits.lane c).scheme.default⟩

def boundaryReport : (Application.run r c).Report :=
  ⟨terminalOpening (Application.run r c) (a c), terminalOpening (Application.run r c) (b c)⟩

def statePair := spongePair (r.circuits.lane c) (stateInput r a c) (stateInput r b c)

theorem collision_of_equal_state
    (changed : a c ≠ b c)
    (same : (r.circuits.lane c).scheme.hash (stateInput r a c) =
      (r.circuits.lane c).scheme.hash (stateInput r b c)) :
    (boundaryReport r a b c).Valid ∨
      ((statePair r a b c).AtDomainWidth ∧ (statePair r a b c).Wins) := by
  by_cases eq : stateInput r a c = stateInput r b c
  · exact .inl ⟨fun i => ((Application.run r c).values (a c) i).isLt,
      fun i => ((Application.run r c).values (b c) i).isLt,
      (terminalOpening_injective (Application.run r c)).ne changed, congrArg HashInput.current eq⟩
  · have safe : 1 < Params.v1Modulus := by decide
    exact .inr ⟨spongePair_width r.batch.seed (Application.run r c).app _ _,
      spongePair_wins (r.circuits.lane c) rfl rfl rfl rfl _ _ safe safe eq same⟩

variable (h : Early.Shape (Early.describe r)) {bytes : ℕ} (parse : Reader (Body bytes))
  (s : Supply) (p q : Proof r bytes) (o o' : Oracle r bytes)

def challengeAddress (k : ℕ) :=
  ((transcript 507 ((format r h parse).Accept s)).path (stream r p) o k).address

theorem addressed (k l : ℕ)
    (same : challengeAddress r h parse s p o k = challengeAddress r h parse s q o' l) :
    words r p.output p.input = words r q.output q.input := by
  have first := congrArg Address.first same
  simp only [challengeAddress, Prefix.address, K30.Public.path_first] at first
  exact congrArg Prod.fst first

theorem address_binding (k l : ℕ)
    (same : challengeAddress r h parse s p o k = challengeAddress r h parse s q o' l)
    (changed : p.output ≠ q.output) :
    ∃ i, (boundaryReport r p.output q.output i).Valid ∨
      ((statePair r p.output q.output i).AtDomainWidth ∧ (statePair r p.output q.output i).Wins) := by
  obtain ⟨i, ne⟩ := Function.ne_iff.mp changed
  refine ⟨i, collision_of_equal_state r p.output q.output i ne ?_⟩
  have signal := congrFun (addressed r h parse s p q o o' k l same) i
  exact (state_link r p.output p.input i).symm.trans
    ((congrArg (fun w => fun j => w (Fin.natAdd (r.circuits.lane i).dk.cs.w j)) signal).trans
      (state_link r q.output q.input i))

end
end ProtogaLattice.Akita.W22.Public

#audit_axioms ProtogaLattice.Akita.W22.Public.collision_of_equal_state
#audit_axioms ProtogaLattice.Akita.W22.Public.addressed
#audit_axioms ProtogaLattice.Akita.W22.Public.address_binding
