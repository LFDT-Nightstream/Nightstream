import K30Create
import ProtogaLattice.Claims.Compression.Nightstream
import tests.Meta.AxiomAudit

/-! # DR-039 joint recovery, public claims and boundary checks -/

namespace ProtogaLattice.Tests.Nightstream

open Akita.K30
open Akita.K30.Registry (risk)
open Akita.K30.Mixed (input original)
open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
attribute [local instance low] Classical.propDecidable
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1600000

def FiniteVerification : Prop :=
  ∀ (d : Deployment) {Msg : Type} (parse : Typed.Parsing d Msg) [Finite Msg],
    let r := d.registration (Typed.readers d parse)
    Finite (∀ c, d.program.Channels c → Fin 2049 → Typed.Word d Msg) ∧
    ∀ s (p : Mixed.Prover d.program (Typed.Word d Msg)) t,
      r.Accepted s p t ↔ (r.protocol s).checkSubmission s
        (fun c i k => original p t c i k) (fun c i => (t c i).1)

theorem finiteVerification : FiniteVerification := by
  intro d Msg parse finite
  exact ⟨Typed.finite d, Typed.accepted_iff d parse⟩

def FamilyReduction : Prop :=
  ∀ (d : Deployment) {Msg : Type} (parse : Typed.Parsing d Msg) [Finite Msg]
    {Tape : Type} [Fintype Tape] [Nonempty Tape]
    (p : Supply → Tape → Mixed.Prover d.program (Typed.Word d Msg)),
    let reader := Typed.readers d parse
    let r := d.registration reader
    (∀ s z, (p s z).QueryBound (2^21)) →
    risk p r.Forgery ≤ risk p r.Failure ∧
      risk p r.Failure ≤ 9 / 2^20 +
        ((∑ i, r.advantage p i) + risk p r.collision + risk p r.target) ∧
      (∀ s z, d.Resources reader s (p s z))

theorem familyReduction : FamilyReduction := @Claims.Nightstream.registered_reduction

open Akita.K30.Bundle.Application (probability)

def FixedSupplyTen : Prop :=
  ∀ (d : Deployment) {Msg : Type} (parse : Typed.Parsing d Msg) [Finite Msg]
    {Tape : Type} [Fintype Tape] [Nonempty Tape]
    (s : Supply) (v : Tape → Mixed.Prover d.program (Typed.Word d Msg)),
    let reader := Typed.readers d parse
    let r := d.registration reader
    (∀ z, (v z).QueryBound (2^21)) →
    (𝔼 z, probability (fun t => ((r.protocol s).solve s (v z) t).isSome)) ≤ 1 / 2^12 →
    (𝔼 z, probability (r.collision s (v z))) ≤ 1 / 2^12 →
    (𝔼 z, probability (r.target s (v z))) ≤ 1 / 2^12 →
    let failure := 𝔼 z, probability (fun t => r.Accepted s (v z) t ∧ ¬ r.Receipt s (v z) t)
    (𝔼 z, probability (r.Forgery s (v z))) ≤ failure ∧
      failure ≤ 777 / 2^20 ∧ failure < 1 / 2^10 ∧
      (∀ z, d.Resources reader s (v z))

theorem fixedSupplyTen : FixedSupplyTen := @Claims.Nightstream.registered_pinned_ten

def EndToEndTen : Prop :=
  ∀ (d : Deployment) {Msg : Type} (parse : Typed.Parsing d Msg) [Finite Msg]
    {Tape : Type} [Fintype Tape] [Nonempty Tape]
    (p : Supply → Tape → Mixed.Prover d.program (Typed.Word d Msg)),
    let reader := Typed.readers d parse
    let r := d.registration reader
    (∀ s z, (p s z).QueryBound 2097152) →
    (∑ i, r.advantage p i) ≤ 1 / 2^12 →
    risk p r.collision ≤ 1 / 2^12 →
    risk p r.target ≤ 1 / 2^12 →
    let failure := risk p (fun s v t => r.Accepted s v t ∧ ¬ r.Receipt s v t)
    risk p (fun s v t => r.Accepted s v t ∧ ¬ r.Statement (input (original v t))) ≤ failure ∧
    failure ≤ 777 / 2^20 ∧ failure < 1 / 2^10 ∧
      ∀ s z, let f := r.protocol s
             let v := p s z
             (∀ c, Fintype.card (d.program.lane c).Index ≤ 3) ∧
             (∀ c i, 2 + ((d.program.admitted c).row i).loops ≤ 4096 ∧
               4 * ((d.program.admitted c).row i).tree ≤ 4 * 3758027792449536 ∧
               ((f.route c).packet i).track.root + stages ((d.program.admitted c).row i) ≤ 2048) ∧
             retries = 2^64 ∧
             (𝔼 t, (f.calls s v t : ℝ)) ≤ 283721868613681693065208 ∧
             (𝔼 t, (f.slots s v t (2^21) : ℝ)) ≤ 2439532906878201796945323541641198 ∧
             (∀ t, (f.targets s v t).length ≤ 68)

theorem endToEndTen : EndToEndTen := @Claims.Nightstream.registered_ten

section Submitted

open Fin.CommRing Akita.Fresh24 Akita.Fresh24.Transaction

def SubmittedHistoryTen : Prop :=
  ∀ (d : Deployment) {Msg : Type} (parse : Typed.Parsing d Msg) [Finite Msg]
    {Tape : Type} [Fintype Tape] [Nonempty Tape]
    (p : Supply → Tape → Mixed.Prover d.program (Typed.Word d Msg)),
    let r := d.registration (Typed.readers d parse)
    (∀ s z, (p s z).QueryBound (2^21)) →
    (∑ i, r.advantage p i) ≤ 1 / 2^12 →
    risk p r.collision ≤ 1 / 2^12 →
    risk p r.target ≤ 1 / 2^12 →
    risk p (fun s v t =>
      let f := r.protocol s
      let packet := Mixed.capture (original v t)
      f.checkSubmission s packet (Mixed.publicOracle t) ∧ ¬ (
        f.Openings s v t ∧ ∃ claims, (packet 0 none 0).claims = some claims ∧
        ∃ h : r.Valid (fun c => (claims c).claim),
          ExecutesCreate d.tx (r.endpoints (fun c => (claims c).claim)) fun boundary =>
            ∀ c, let run := (d.program.atClaims (r.signals _ h)).lane c
                 let history := run.history (f.witnesses s v t c) 0
                 history.length = (claims c).steps.toNat ∧ history.length = d.prior c + 1 ∧
                 Pieces.Execution (run.data 0) history ∧
                 RunEndpoints (run.data 0) history boundary c ∧
                 boundary.initial c = d.initial c ∧
                 boundary.final c = List.ofFn (claims c).state ∧
                 (run.data 0).claim.finalWords = (claims c).carry)) < 1 / 2^10

private theorem risk_mono {a : Program} {W T : Type} [Finite W] [Fintype T]
    (p : Supply → T → Mixed.Prover a W) (e g : Registry.Event a W)
    (h : ∀ s v t, e s v t → g s v t) : risk p e ≤ risk p g := by
  refine Finset.expect_le_expect fun s _ => Finset.expect_le_expect fun z _ =>
    Finset.expect_le_expect fun t _ => ?_
  split
  · rename_i hx
    rw [ite_eq_left (h _ _ _ hx)]
  · split <;> norm_num

attribute [local irreducible] Registry.risk in
theorem submittedHistoryTen : SubmittedHistoryTen := by
  intro d Msg parse _ Tape _ _ p r cap kernels pairs targets
  have bound := Claims.Nightstream.registered_ten d parse p cap kernels pairs targets
  refine lt_of_le_of_lt (risk_mono p _ r.Failure ?_) bound.2.2.1
  intro s v t bad
  refine ⟨(Typed.accepted_iff d parse s v t).mpr bad.1, fun h => bad.2 ?_⟩
  obtain ⟨opened, claims, submitted, ok, runs, tx⟩ := Typed.histories d parse s v t h
  refine ⟨opened, claims, submitted, ok, ?_, tx⟩
  intro c
  exact ⟨(runs c).1, (runs c).1.trans (ok c).1, (runs c).2⟩

end Submitted

theorem packetRows :
    CompressedSchedule.pick [] = none ∧
    CompressedSchedule.pick [1] = some (26, 27) ∧
    CompressedSchedule.pick [64] = some (27, 28) ∧
    CompressedSchedule.pick (List.replicate 32 1) = some (30, 30) ∧
    CompressedSchedule.pick (List.replicate 33 1) = none := by
  decide +kernel

theorem fullLane (d : Deployment) (c : Fin 3) (depth : d.prior c = 63) :
    let lane := d.program.lane c
    lane.packets = 2 ∧ ∀ i : Fin lane.packets, lane.size i = if i.val = 0 then 32 else 31 := by
  dsimp only
  have total : (d.program.lane c).total = 63 := by
    simp [Registration.total, Program.lane, Deployment.program, depth]
  have count : (d.program.lane c).packets = 2 := by rw [Registration.packets, total]
  refine ⟨count, fun i => ?_⟩
  have lt : i.val < 2 := lt_of_lt_of_eq i.isLt count
  rw [Registration.size, total]
  split <;> omega

theorem present (d : Deployment) {Msg : Type} [Nonempty Msg] (parse : Typed.Parsing d Msg) :
    ∃ w, ((d.registration (Typed.readers d parse)).read w).isSome := by
  obtain ⟨v, ok, _⟩ := Typed.live d parse (Classical.arbitrary _)
  exact ⟨v, ok⟩

theorem rejectChangedBoundary (d : Deployment) {Msg : Type} (parse : Typed.Parsing d Msg)
    (s : Supply) (p : Mixed.Prover d.program (Typed.Word d Msg))
    (t : Mixed.Coins d.program (Typed.Word d Msg)) (cs : Akita.K30.Claims)
    (submitted : (Typed.readers d parse).claims (input (original p t)) = some cs)
    (different : Akita.Fresh24.Transaction.check d.tx
      ((d.registration (Typed.readers d parse)).endpoints cs) = false) :
    ¬ (d.registration (Typed.readers d parse)).Accepted s p t :=
  Registry.malformed _ s p t 0 cs submitted (.inr (.inr (.inr (.inr different))))

end ProtogaLattice.Tests.Nightstream

#audit_axioms ProtogaLattice.Tests.Nightstream.endToEndTen
#audit_axioms ProtogaLattice.Tests.Nightstream.risk_mono private_in tests.Compression.Nightstream
#audit_axioms ProtogaLattice.Tests.Nightstream.submittedHistoryTen
#audit_axioms ProtogaLattice.Tests.Nightstream.packetRows
#audit_axioms ProtogaLattice.Tests.Nightstream.fullLane
#audit_axioms ProtogaLattice.Tests.Nightstream.present
#audit_axioms ProtogaLattice.Tests.Nightstream.rejectChangedBoundary
#audit_axioms ProtogaLattice.Akita.K30.Deployment.no_default
#audit_axioms ProtogaLattice.Akita.K30.Registry.malformed
#audit_axioms ProtogaLattice.Akita.K30.Typed.submitted
#audit_axioms ProtogaLattice.Akita.K30.Typed.representation
#audit_axioms ProtogaLattice.Akita.K30.Typed.live
#audit_axioms ProtogaLattice.Akita.K30.Profiles.small_profile
#audit_axioms ProtogaLattice.Akita.K30.Profiles.medium_profile
#audit_axioms ProtogaLattice.Akita.K30.Packet.certified
#audit_axioms ProtogaLattice.Akita.K30.Packet.request_output
#audit_axioms ProtogaLattice.Akita.K30.Packet.skipped_le
#audit_axioms ProtogaLattice.Akita.K30.Mixed.replay
#audit_axioms ProtogaLattice.Akita.K30.Deployment.draws
#audit_axioms ProtogaLattice.Akita.K30.Expansion.matrices
#audit_axioms ProtogaLattice.Akita.K30.Expansion.tail
#audit_axioms ProtogaLattice.Akita.K30.Uniform.card
#audit_axioms ProtogaLattice.Akita.K30.Uniform.shared_eq
#audit_axioms ProtogaLattice.Akita.K30.Program.limits
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration.execution_or_hit
#audit_axioms ProtogaLattice.Akita.K30.Route.history
#audit_axioms ProtogaLattice.Akita.K30.Route.create
#audit_axioms ProtogaLattice.Akita.K30.Typed.original_packet
#audit_axioms ProtogaLattice.Akita.K30.Typed.boundary
#audit_axioms ProtogaLattice.Akita.K30.Typed.histories
#audit_axioms ProtogaLattice.Tests.Nightstream.familyReduction
#audit_axioms ProtogaLattice.Tests.Nightstream.fixedSupplyTen
#audit_axioms ProtogaLattice.Akita.K30.Registry.reduction_at
#audit_axioms ProtogaLattice.Akita.K30.Registry.unit
#audit_axioms ProtogaLattice.Tests.Nightstream.finiteVerification
#audit_axioms ProtogaLattice.Akita.K30.Mixed.roundtrip
#audit_axioms ProtogaLattice.Akita.K30.Typed.accepted_iff
