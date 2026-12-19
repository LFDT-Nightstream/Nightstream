import W24LinkedReads
import W24LinkedProgram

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

open NightstreamFPrime.Spec.Compression.Akita.Extract (Decommits)
open W24 (SetupVector)

abbrev Sample (Id Seed : Type) := Starstream.Randomness Id (Coins Id Seed × Paired.Tape Id)

variable {Id Seed : Type} (cfg : Protocol Id) (a : Producer Id Seed) (s : SetupVector)

def Bad (o : Option (Result cfg)) : Prop := ∃ v, o = some v ∧ v.Wrong

def Unclean (c : Coins Id Seed) (fs : Paired.Tape Id) : Prop :=
  ¬ Clean (run cfg a s c.1) (channel cfg a s c fs) c.2.1

def Opened (v : Result cfg) (ω : root.Weak) : Prop :=
  let r := cfg.registry v.reading.packet.entry
  let w := Starstream.source ω
  Decommits (W24.rootKey s) (fun _ => 31) (fun _ => True) v.reading.job.payload (some ω) ∧
    r.ClearedRows w ∧
    ∃ ws : Witnesses r.C, (∀ c, r.evidence w c = .inl (ws c)) ∧ Runs r.C r.m ws

variable [Nonempty Id] (sample : Sample Id Seed)

def Recovered (v : Result cfg) : Prop :=
  ∃ ω, Starstream.recover cfg.registry s (reduction cfg a s sample.1) sample.2 = some ω ∧
    Opened cfg s v ω

def Miss : Prop :=
  ∃ v, trial cfg a s sample.1.1 (Paired.feed sample.1.2 sample.2.1) = some v ∧
    v.Accepted ∧ ¬ Recovered cfg a s sample v

theorem false_misses (bad : Bad cfg (trial cfg a s sample.1.1 (Paired.feed sample.1.2 sample.2.1))) :
    Miss cfg a s sample := by
  obtain ⟨v, result, ok, wrong⟩ := bad
  refine ⟨v, result, ok, ?_⟩
  rintro ⟨ω, _, _, cleared, runs⟩
  exact wrong ((history_iff _).mpr ⟨Starstream.source ω, cleared, runs⟩)

theorem submitted {v : Result cfg}
    (found : trial cfg a s sample.1.1 (Paired.feed sample.1.2 sample.2.1) = some v) :
    Starstream.original cfg.registry s (reduction cfg a s sample.1) sample.2.1 =
      frame v.submission sample.2.1 := by
  have seen := observed cfg a s sample.1.1 sample.1.2 sample.2.1
  rw [found] at seen
  unfold Starstream.original NightstreamFPrime.Spec.Checkpoint.Protocol.final
    NightstreamFPrime.Spec.Checkpoint.Protocol.input
  rw [seen]
  exact Pages.path_frame (Starstream.Accepted cfg.registry s) v.submission.pages sample.2.1

theorem miss_execution (pin : Factored.Small.Sealed.Pinned s)
    (lost : Miss cfg a s sample)
    (clean : ¬ Unclean cfg a s sample.1.1 (Paired.feed sample.1.2 sample.2.1)) :
    Starstream.MissExecution cfg.registry (reduction cfg a) s sample := by
  obtain ⟨v, found, ok, none⟩ := lost
  have eq := submitted cfg a s sample found
  refine ⟨eq.symm ▸ ?_, fun recovered => none ?_⟩
  · exact accepts cfg (a.run s sample.1.1.1) sample.1.2 sample.1.1.2.2 sample.1.1.2.1
      v s pin ok sample.2.1 (not_not.mp clean) found
  · unfold Starstream.ExecutionRecovered at recovered
    rw [eq] at recovered
    obtain ⟨ω, result, opened, runs⟩ := recovered
    exact ⟨ω, result, opened.binding, opened.equations, runs⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.false_misses
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.submitted
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.miss_execution
end
end ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier
