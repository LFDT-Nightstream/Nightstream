import W24ShortReads
import W24ShortMarginal

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer W24Terminal W24Link
open Replay.Simulate
open W24Link.PrefixLaw (K)
open W24Link.Work.Law (Stage stage)
open Raw.Input (messages fullSetup)
open ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn Circuit.CompactLane.slotFC
attribute [local irreducible] compact masked resolve Bytes.array

noncomputable section
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

variable {Id : Type} {cfg : Protocol Id}

open Starstream (Randomness)
open W24 (SetupVector)

abbrev Sample (Id Seed : Type) := Randomness Id (Coins Id Seed × Source Id)

variable {Seed : Type} [Nonempty Id] (cfg : Protocol Id) (a : Producer Id Seed) (s : SetupVector)

def reduction := program (compiled (meter cfg a))

def trial (c : Coins Id Seed) (fs : Source Id) :=
  (run cfg a s c.1).eval (channel cfg a s c fs) c.2.1

def Unclean (c : Coins Id Seed) (fs : Source Id) : Prop :=
  ¬ Clean (run cfg a s c.1) (channel cfg a s c fs) c.2.1

def Recovered (sample : Sample Id Seed) (v : Result cfg) : Prop :=
  ∃ ω, Starstream.recover cfg.registry s (reduction cfg a s sample.1) sample.2 = some ω ∧
    Raw.Opened cfg s v.reading.packet ω

def Miss (sample : Sample Id Seed) : Prop :=
  ∃ v, trial cfg a s sample.1.1 (feed sample.1.2 sample.2.1) = some v ∧ v.Accepted ∧ ¬ Recovered cfg a s sample v

variable (sample : Sample Id Seed)

theorem false_misses (bad : Bad (trial cfg a s sample.1.1 (feed sample.1.2 sample.2.1))) :
    Miss cfg a s sample := by
  obtain ⟨v, result, accepted, wrong⟩ := bad
  refine ⟨v, result, accepted, ?_⟩
  rintro ⟨ω, _, _, cleared, runs⟩
  exact wrong ⟨Starstream.source ω, cleared, runs⟩

theorem submitted {v : Result cfg} (found : trial cfg a s sample.1.1 (feed sample.1.2 sample.2.1) = some v) :
    (compiled (meter cfg a) s sample.1).run sample.2.1 = v.submission := by
  refine (Ideal.trace (meter cfg a) s sample.1.1 sample.1.2 sample.2.1).1.trans ?_
  refine (observed cfg a s sample.1.1 (feed sample.1.2 sample.2.1)).trans ?_
  exact congrArg output found

theorem recovered {v : Result cfg} (found : trial cfg a s sample.1.1 (feed sample.1.2 sample.2.1) = some v)
    (valid : Ideal.Accepts v.mode s v.submission (feed sample.1.2 sample.2.1))
    (extracted : Sealed.Extracted cfg.registry (compiled (meter cfg a)) s sample.1 sample.2) :
    Recovered cfg a s sample v := by
  obtain ⟨body, draws, checked, _⟩ := valid
  have linked := prefix_checks cfg.registry v.submission sample.1.2 sample.2.1 body draws checked
  unfold Sealed.Extracted at extracted
  rw [submitted cfg a s sample found] at extracted
  dsimp only at extracted
  rw [path_frame] at extracted
  obtain ⟨ω, result, opening, cleared, invocations⟩ := extracted body draws linked
  rw [← linked.first] at opening
  exact ⟨ω, result, opening, cleared, invocations⟩

theorem miss_sealed (pin : Sealed.Pinned s) (lost : Miss cfg a s sample)
    (clean : ¬ Unclean cfg a s sample.1.1 (feed sample.1.2 sample.2.1)) :
    Sealed.Miss cfg.registry (compiled (meter cfg a)) s sample := by
  obtain ⟨v, found, ok, none⟩ := lost
  let c := sample.1.1
  have valid := ideal_accepts cfg (a.run s c.1) (Padded.fill c.2.2.2 (feed sample.1.2 sample.2.1))
    c.2.2.1 c.2.1 v s pin ok (not_not.mp clean) found
  rw [Padded.project_fill] at valid
  refine ⟨?_, fun h => none (recovered cfg a s sample found valid h)⟩
  rw [submitted cfg a s sample found, path_frame]
  exact to_sealed v.mode s _ pin sample.1.2 sample.2.1 valid

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.false_misses
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.submitted
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.recovered
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.miss_sealed
end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short
