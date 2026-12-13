import W24Execution
import W24ReportFinite

/-! DR-034. The application reduction reads the first wire and the root
opening from one checkpoint observation. It never selects a witness by search. -/

set_option autoImplicit false
set_option maxHeartbeats 1800000
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.Starstream
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract

noncomputable section

variable {Id : Type} {A : Type} [Registration A] [Execution A] (registry : Id → A) (s : W24.SetupVector)

abbrev Packet := (entry : Id) × Execution.Report (registry entry)
abbrev Observation := W24.Lazy.Observation (experiment registry s)

def packetOf (p : Transcript Id) (ω : root.Weak) : Packet registry :=
  ⟨(p.wire 0).data.1.1, Execution.observe (statement registry p) (source ω)⟩

def project (obs : Observation registry s) : Option (Packet registry) :=
  (rootOpening registry s obs.2).map (packetOf registry obs.1)

def HasHit (packet : Packet registry) : Prop :=
  ∃ w, Registration.cleared (registry packet.1) w ∧
    packet.2 = Execution.observe (registry packet.1) w ∧ Execution.hit (registry packet.1) packet.2

theorem has_packet (p : Transcript Id) (ω : root.Weak)
    (cleared : Registration.cleared (statement registry p) (source ω))
    (hit : Execution.hit (statement registry p) (Execution.observe (statement registry p) (source ω))) :
    HasHit registry (packetOf registry p ω) := ⟨source ω, cleared, rfl, hit⟩

def Reported (obs : Observation registry s) : Prop :=
  ∃ packet, project registry s obs = some packet ∧ HasHit registry packet

theorem disjoint (obs : Observation registry s) (hit : Reported registry s obs) :
    W24.Lazy.select (experiment registry s) (some obs) = none := by
  obtain ⟨packet, reported, _⟩ := hit
  unfold project rootOpening at reported
  cases h : obs.2 with
  | none => rw [h] at reported; contradiction
  | some cert =>
    cases cert with
    | inl c => simp only [W24.Lazy.select, Option.bind_some, h, Sum.getRight?]
    | inr z => rw [h] at reported; contradiction

variable {budget : ℕ} (prover : Producer Id) (coins : Coins Id budget)

omit [Execution A] in
theorem observed :
    W24.Lazy.observe (experiment registry s) prover coins =
      (original registry s prover coins.1, (experiment registry s).output prover coins) := by
  unfold W24.Lazy.observe
  rw [(experiment registry s).create.row.checked.protocol]
  rfl

private theorem project_pair (p : Transcript Id) (result : Option ((experiment registry s).Inner ⊕ W24.Break s))
    {ω : root.Weak} (ok : rootOpening registry s result = some ω) :
    project registry s (p, result) = some (packetOf registry p ω) := by
  simp only [project, ok, Option.map_some]

theorem reports_original {ω : root.Weak} (found : recover registry s prover coins = some ω) :
    project registry s (W24.Lazy.observe (experiment registry s) prover coins) =
      some (packetOf registry (original registry s prover coins.1) ω) := by
  rw [observed]
  unfold recover at found
  exact project_pair registry s (original registry s prover coins.1)
    ((experiment registry s).output prover coins) found

theorem classification
    (accepted : Accepted registry s (original registry s prover coins.1))
    (failed : ¬ ExecutionRecovered registry s prover coins) :
    ((experiment registry s).accepted prover coins ∧ ¬(experiment registry s).recovered prover coins) ∨
      Reported registry s (W24.Lazy.observe (experiment registry s) prover coins) := by
  by_cases ok : (experiment registry s).recovered prover coins
  · have got := recovered_original registry s prover coins ok
    obtain ⟨ω, found, cleared, hit⟩ := (execution_or_report registry s got).resolve_left failed
    refine .inr ⟨packetOf registry (original registry s prover coins.1) ω, ?_, ?_⟩
    · exact reports_original registry s prover coins found
    · exact has_packet registry (original registry s prover coins.1) ω cleared hit
  · exact .inl ⟨(accepted_original registry s prover coins).mpr accepted, ok⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.disjoint
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.observed
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.reports_original
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.classification

end
end ProtogaLattice.Akita.Fresh24.Starstream
