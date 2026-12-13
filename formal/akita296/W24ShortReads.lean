import W24ShortResolution
import W24ShortSuffix
import W24ShortCalls
import W24ShortProgram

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

variable (cfg : Protocol Id) (p : Experiment Id (Raw.Packet Id)) (table : Padded.Tape Id)
    (aux : Oracle Id) (hash : Hash) (v : Result cfg)

private theorem recorded {A : Type} {alg : Experiment Id A} {fs : Oracle Id}
    (clean : Clean alg fs hash) (point : Point Id) (record : List (Input × DigestValue))
    (honest : ∀ e ∈ record, e.2 = hash e.1 ∧ Sum.inr e.1 ∈ alg.trace fs hash)
    (logged : ∀ m, Sum.inr m ∈ alg.trace fs hash → hash m ∈ positions (.inl point) →
      (m, hash m) ∈ record)
    (m : Input) (d : DigestValue) (asked : Sum.inr m ∈ alg.trace fs hash)
    (eq : d = hash m) (visible : d ∈ positions (.inl point)) : Unique record m d := by
  subst d
  refine ⟨logged m asked visible, fun y member => ?_⟩
  have other := honest (y, hash m) member
  exact (Digest.Run.preimage fs positions clean.1 clean.2 asked).1 y other.2 other.1.symm

theorem answered (k : ℕ) (hk : k < 568) (accepted : v.Accepted) :
    let alg := check cfg p
    let fs := oracle resolve select table aux hash alg []
    Clean alg fs hash → alg.eval fs hash = some v →
    Sum.inl (v.address k) ∈ alg.trace fs hash →
    fs (v.address k) = table (request v.submission k) := by
  intro alg fs clean found asked
  have q := (original cfg p fs hash found).2.2.2
  have t := calls cfg p fs hash found
  have tags := v.tags k hk
  refine oracle_lookup resolve select table aux hash alg positions (v.address k)
    (request v.submission k) asked clean.2 ?_
  intro record honest logged
  apply v.resolved accepted hash q k hk record
  · intro late
    exact recorded hash clean _ record honest logged _ _ t.1 q.1 (tags.1 late)
  · intro late
    exact recorded hash clean _ record honest logged _ _ t.2.1 q.2 (tags.2 late)

theorem readout (accepted : v.Accepted) :
    let alg := check cfg p
    let fs := oracle resolve select table aux hash alg []
    Clean alg fs hash → alg.eval fs hash = some v →
    (∀ i : Fin 75, v.reading.fields i = (table (request v.submission i.val)).1 i) ∧
      ∀ i : Stage, v.reading.opening i = (table (request v.submission (stage i))).2 i := by
  intro alg fs clean found
  obtain ⟨_, _, early, late⟩ := calls cfg p fs hash found
  constructor
  · intro i
    obtain ⟨u, prior, value, asked⟩ := early i
    rw [v.header_key i u prior] at value asked
    have reading := answered cfg p table aux hash v i.val (by omega) accepted clean found asked
    exact value.trans (congrArg (fun b : Padded.Block => b.1 i) reading)
  · intro i
    obtain ⟨u, prior, value, asked⟩ := late i
    rw [suffix_key v accepted i u prior] at value asked
    have hk : stage i < 568 := Nat.add_lt_add_left i.isLt 75
    have reading := answered cfg p table aux hash v (stage i) hk accepted clean found asked
    exact value.trans (congrArg (fun b : Padded.Block => b.2 i) reading)

private theorem prefix_value {d : Draw} {k : Fin 75} (eq : d = .early k) (v : Padded.Block) :
    PrefixLaw.read k (d.initial (Padded.read d v)) = v.1 k := by
  subst d
  exact PrefixLaw.read_representative _ _

private theorem suffix_value {d : Draw} {i : Stage} (eq : d = .opening i) (v : Padded.Block) :
    cast (congrArg Draw.Values eq) (Padded.read d v) = v.2 i := by
  subst d
  rfl

theorem ideal_accepts (s : Supply) (pin : Sealed.Pinned s) (ok : v.Accepted) :
    let alg := check cfg p
    let fs := oracle resolve select table aux hash alg []
    Clean alg fs hash → alg.eval fs hash = some v →
    Ideal.Accepts v.mode s v.submission (Padded.project table) := by
  intro alg fs clean found
  obtain ⟨early, late⟩ := readout cfg p table aux hash v ok clean found
  have same : stream (Padded.project table) v.submission = v.reading.opening := by
    funext i
    exact (suffix_value (suffix_tag v.submission i) (table _)).trans (late i).symm
  have pub : publicInput v.mode v.submission (Padded.project table) v.packet.body v.reading.draws =
      v.packet.publicFor v.reading.draws v.reading.opening := by
    change v.packet.publicFor v.reading.draws (stream (Padded.project table) v.submission) = _
    rw [same]
  refine ⟨v.packet.body, v.reading.draws, ?_, ?_⟩
  · refine v.packet.checkedPrefix _ _ ok.1 ok.2.1 _ fun i => ?_
    rw [Reading.draws, PrefixLaw.expected_decode, early]
    exact prefix_value (Ideal.early v.submission i) (table _)
  · let valid (p : Public) := verifyProof p v.packet.proof = .verdict .accept ∧
      Consistent s v.submission p.sealed v.packet.proof
    have verified : valid (v.packet.publicFor v.reading.draws v.reading.opening) :=
      ⟨ok.2.2, v.packet.consistent v.reading.draws pin v.reading.opening ok.2.2⟩
    exact (congrArg valid pub).mpr verified

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.answered
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.readout
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.ideal_accepts
end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short
