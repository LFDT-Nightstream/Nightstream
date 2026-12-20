import K30JointBinding
import ProtogaLattice.Spec.Security.StateHash.Domains

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000

namespace ProtogaLattice.Akita.K30.Joint.Public

open Exec Exec.IVC Exec.IVC.Lane AdaptiveFoldGame
open Protocols.IVC (HashInput)
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

variable (d : Deployment) (a b : PublicState d) (c : Fin 3)

def hashInput (s : PublicState d) (i : Fin 3) : HashInput (d.lane i).types :=
  ⟨(d.lane i).scheme.key, d.steps i, (s.header i).initial, (s.header i).final, (s.header i).running⟩

def statePair := spongePair (d.lane c) (hashInput d a c) (hashInput d b c)

theorem statePair_wins (changed : hashInput d a c ≠ hashInput d b c)
    (same : (d.lane c).scheme.hash (hashInput d a c) = (d.lane c).scheme.hash (hashInput d b c)) :
    (statePair d a b c).AtDomainWidth ∧ (statePair d a b c).Wins := by
  have safe : d.steps c < Params.v1Modulus := (d.legal c).2.trans_lt (by decide)
  exact ⟨spongePair_width d.seed (d.run c).app _ _,
    spongePair_wins (d.lane c) rfl rfl rfl rfl _ _ safe safe changed same⟩

theorem output_hash_collision (left : a.Matches c) (right : b.Matches c)
    (changed : a.output c ≠ b.output c)
    (same : (d.lane c).scheme.hash (hashInput d a c) = (d.lane c).scheme.hash (hashInput d b c)) :
    (boundaryReport d a b c).Valid ∨
      ((statePair d a b c).AtDomainWidth ∧ (statePair d a b c).Wins) := by
  by_cases eq : hashInput d a c = hashInput d b c
  · exact .inl (boundaryReport_valid d a b c left right changed (congrArg HashInput.current eq))
  · exact .inr (statePair_wins d a b c eq same)

theorem output_link_collision (left : a.Pre) (right : b.Pre)
    (linked : ∀ i, (a.names i).stateLink) (linked' : ∀ i, (b.names i).stateLink)
    (changed : a.output ≠ b.output)
    (same : ∀ i, (d.lane i).scheme.out (a.header i).fresh = (d.lane i).scheme.out (b.header i).fresh) :
    ∃ i, (boundaryReport d a b i).Valid ∨
      ((statePair d a b i).AtDomainWidth ∧ (statePair d a b i).Wins) := by
  obtain ⟨i, ne⟩ := Function.ne_iff.mp changed
  exact ⟨i, output_hash_collision d a b i (left.1 i) (right.1 i) ne
    ((linked i).symm.trans ((same i).trans (linked' i)))⟩

variable {bytes : ℕ}
  (parse : NightstreamFPrime.Spec.Compression.Akita.Extract.Reader (Body bytes))
  (s : Supply) (p q : Proof d bytes) (o o' : Oracle d bytes)

theorem address_binding (left : verify d parse s p o) (right : verify d parse s q o')
    (k l : ℕ)
    (same : challengeAddress d parse s p o k = challengeAddress d parse s q o' l)
    (changed : p.state.output ≠ q.state.output) :
    ∃ i, (boundaryReport d p.state q.state i).Valid ∨
      ((statePair d p.state q.state i).AtDomainWidth ∧ (statePair d p.state q.state i).Wins) := by
  have agree : signals d p.state = signals d q.state :=
    Classical.byContradiction fun ne => address_ne d parse s p o q o' k l ne same
  exact output_link_collision d p.state q.state left.1 right.1 left.2.1 right.2.1 changed
    fun i => congrArg (d.lane i).scheme.out (congrArg Prod.snd (congrFun agree i))

end
end ProtogaLattice.Akita.K30.Joint.Public

#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.statePair_wins
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.output_hash_collision
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.output_link_collision
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.address_binding
