import W24LinkedHeader
import W24LinkedCalls
import W24OpeningLookup
import W24OpeningSuffix
import W24OpeningDisplay

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1450000
namespace ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer W24Terminal W24Link
open Replay.Simulate
open W24Link.PrefixLaw (K)
open W24Link.Work.Law (Stage stage)
open ProtogaLattice.Exec
open Factored.Small (Submission)
open Factored.Small.Ideal
open Factored.Small.Ideal.Short (Job Point masked Input DigestValue Hash positions resolve back resolves
  select select_fibres Clean bad_le)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] compact masked resolve Bytes.array

noncomputable section
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

variable {Id : Type} (cfg : Protocol Id) (p : Experiment Id (Raw.Packet Id)) (table : Paired.Tape Id)
  (aux : Oracle Id) (hash : Hash) (v : Result cfg)

theorem answered (k : ℕ) (hk : k < 568) (accepted : v.Accepted) :
    let alg := check cfg p
    let fs := oracle resolve select table aux hash alg []
    Clean alg fs hash → alg.eval fs hash = some v →
    Sum.inl (v.address k) ∈ alg.trace fs hash →
    fs (v.address k) = table (request v.submission k) := by
  intro alg fs clean found asked
  have q := (original_packet cfg p fs hash found).2.2.2
  have t := calls cfg p fs hash found
  exact Job.lookup hash v.reading.job Keccak.sha3_256 v.reading.opening v.e v.t
    accepted.2.2 q k hk alg table aux clean t.1 t.2.1 asked

theorem readout (accepted : v.Accepted) :
    let alg := check cfg p
    let fs := oracle resolve select table aux hash alg []
    Clean alg fs hash → alg.eval fs hash = some v →
    (∀ i : Fin 75, v.reading.fields i = Law.read i (table (request v.submission i.val)).1) ∧
      ∀ i : Stage, v.reading.opening i = (table (request v.submission (stage i))).2 i := by
  intro alg fs clean found
  obtain ⟨_, _, early, late⟩ := calls cfg p fs hash found
  constructor
  · intro i
    obtain ⟨u, prior, value, asked⟩ := early i
    rw [v.header_key i u prior] at value asked
    have reading := answered cfg p table aux hash v i.val (by omega) accepted clean found asked
    exact value.trans (congrArg (fun b : Paired.Block => Law.read i b.1) reading)
  · intro i
    obtain ⟨u, prior, value, asked⟩ := late i
    have key : suffix v.reading.packet v.reading.draws i u = v.address (stage i) :=
      v.reading.job.suffix_key Keccak.sha3_256 v.reading.opening v.e v.t accepted.2.2 i u prior
    rw [key] at value asked
    have high : stage i < 568 := Nat.add_lt_add_left i.isLt 75
    have reading := answered cfg p table aux hash v (stage i) high accepted clean found asked
    exact value.trans (congrArg (fun b : Paired.Block => b.2 i) reading)

theorem accepts (s : W24.SetupVector) (pin : Factored.Small.Sealed.Pinned s) (ok : v.Accepted)
    (oracle : Starstream.Oracle Id) :
    let alg := check cfg p
    let fs := Replay.Simulate.oracle resolve select (Paired.feed table oracle) aux hash alg []
    Clean alg fs hash → alg.eval fs hash = some v →
    Starstream.Accepted cfg.registry s (frame v.submission oracle) := by
  intro alg fs clean found
  obtain ⟨early, late⟩ := readout cfg p (Paired.feed table oracle) aux hash v ok clean found
  refine ⟨v.application oracle ok ?_, v.same_commitment oracle, ?_⟩
  · intro k
    rw [early k, Paired.early_read]
  · exact v.reading.job.suffix_checked v.replies v.reading.opening s table oracle pin ok.2.2 late

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.answered
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.readout
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.accepts
end
end ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier
