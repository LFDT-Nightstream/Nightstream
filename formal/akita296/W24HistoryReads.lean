import W24HistoryHeader
import W24HistoryCalls

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1300000

namespace ProtogaLattice.Akita.Fresh24.History

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open W24Link
open W24Link.Work.Law (Stage stage)
open ProtogaLattice.Exec
open Starstream (Registration)
open Factored.Small (Submission widths tails)
open Factored.Small.Ideal
open Factored.Small.Ideal.Short (Job Point masked Input DigestValue Hash positions resolve back resolves
  select select_fibres Clean)
open Pieces.V2.Linked.Verifier (Oracle Experiment)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Factored.Small.read masked resolve Bytes.array

noncomputable section

open Replayer W24Terminal Replay.Simulate
open W24Link.PrefixLaw (K)

local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

variable {Id A O : Type} [Registration A] (cfg : Config Id A) (p : Raw.Packet Id)
  (alg : Experiment Id O) (table : Paired.Tape Id)
  (aux : Oracle Id) (hash : Hash) (v : Result cfg)

theorem answered (k : ℕ) (hk : k < 568) (accepted : v.Accepted) :
    let fs := oracle resolve select table aux hash alg []
    Clean alg fs hash → (verify cfg p).eval fs hash = some v →
    (∀ key ∈ (verify cfg p).trace fs hash, key ∈ alg.trace fs hash) →
    Sum.inl (v.address k) ∈ (verify cfg p).trace fs hash →
    fs (v.address k) = table (request v.submission k) := by
  intro fs clean found covers asked
  have q := (original_packet cfg p fs hash found).2.2.2
  have t := calls cfg p fs hash found
  exact Job.lookup hash v.reading.job Keccak.sha3_256 v.reading.opening v.e v.t
    accepted.2.2 q k hk alg table aux clean (covers _ t.1) (covers _ t.2.1) (covers _ asked)

theorem readout (accepted : v.Accepted) :
    let fs := oracle resolve select table aux hash alg []
    Clean alg fs hash → (verify cfg p).eval fs hash = some v →
    (∀ key ∈ (verify cfg p).trace fs hash, key ∈ alg.trace fs hash) →
    (∀ i : Fin 75, v.reading.fields i = PrefixLaw.read i (table (request v.submission i.val)).1) ∧
      ∀ i : Stage, v.reading.opening i = (table (request v.submission (stage i))).2 i := by
  intro fs clean found covers
  obtain ⟨_, _, early, late⟩ := calls cfg p fs hash found
  constructor
  · intro i
    obtain ⟨u, prior, value, asked⟩ := early i
    rw [v.header_key i u prior] at value asked
    have reading := answered cfg p alg table aux hash v i.val (by omega) accepted clean found covers asked
    exact value.trans (congrArg (fun b : Paired.Block => PrefixLaw.read i b.1) reading)
  · intro i
    obtain ⟨u, prior, value, asked⟩ := late i
    have key : suffix v.reading.packet v.reading.draws i u = v.address (stage i) :=
      v.reading.job.suffix_key Keccak.sha3_256 v.reading.opening v.e v.t accepted.2.2 i u prior
    rw [key] at value asked
    have high : stage i < 568 := Nat.add_lt_add_left i.isLt 75
    have reading := answered cfg p alg table aux hash v (stage i) high accepted clean found covers asked
    exact value.trans (congrArg (fun b : Paired.Block => b.2 i) reading)

theorem accepts (s : W24.SetupVector) (pin : Factored.Small.Sealed.Pinned s) (ok : v.Accepted)
    (oracle : Starstream.Oracle Id) :
    let fs := Replay.Simulate.oracle resolve select (Paired.feed table oracle) aux hash alg []
    Clean alg fs hash → (verify cfg p).eval fs hash = some v →
    (∀ key ∈ (verify cfg p).trace fs hash, key ∈ alg.trace fs hash) →
    Starstream.Accepted cfg.registry s (frame v.submission oracle) := by
  intro fs clean found covers
  obtain ⟨early, late⟩ := readout cfg p alg (Paired.feed table oracle) aux hash v ok clean found covers
  refine ⟨v.application oracle ok ?_, v.same_commitment oracle, ?_⟩
  · intro k
    rw [early k, Paired.early_read]
  · exact v.reading.job.suffix_checked v.replies v.reading.opening s table oracle pin ok.2.2 late

#audit_axioms ProtogaLattice.Akita.Fresh24.History.answered
#audit_axioms ProtogaLattice.Akita.Fresh24.History.readout
#audit_axioms ProtogaLattice.Akita.Fresh24.History.accepts
end
end ProtogaLattice.Akita.Fresh24.History
