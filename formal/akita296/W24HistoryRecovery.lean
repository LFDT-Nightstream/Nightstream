import W24HistoryProgram
import W24HistoryReads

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

open Replayer W24Terminal
open W24Link.PrefixLaw (K)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Decommits)
open W24 (SetupVector)
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

variable {Id Seed : Type} {n : ℕ} (cfg : Policy Id n) (a : Producer Id Seed n) (s : SetupVector)

def Valid (entry : Id) : Prop :=
  ∃ ws : Fin n → Table, (∀ i, Slice.ClearedRows (cfg.registry entry, i) (ws i)) ∧
    (cfg.registry entry).Executed ws

def Bad (x : Outcome cfg) : Prop := x.Accepted ∧ ¬ Valid cfg x.bundle.entry

variable (sample : Sample Id Seed n)

def result := trial cfg a s sample.1.1 (Paired.feed sample.1.2 sample.2.1)

def Unclean : Prop :=
  ¬ Clean (run cfg a s sample.1.1.1)
    (channel cfg a s sample.1.1 (Paired.feed sample.1.2 sample.2.1)) sample.1.1.2.1

def Opened (x : Outcome cfg) (i : Fin n) (ω : root.Weak) : Prop :=
  Starstream.recover cfg.config.registry s (reduction cfg a i s sample.1) sample.2 = some ω ∧
    Slice.ClearedRows (cfg.registry x.bundle.entry, i) (Starstream.source ω) ∧
    ∃ v, x.readings i = some v ∧ v.Accepted ∧
      v.reading.packet.entry = (x.bundle.entry, i) ∧ v.reading.packet.raw = x.bundle.proof i ∧
      Decommits (W24.rootKey s) (fun _ => 31) (fun _ => True) v.reading.job.payload (some ω)

def Recovered (x : Outcome cfg) : Prop :=
  ∃ ω : Fin n → root.Weak, (∀ i, Opened cfg a s sample x i (ω i)) ∧
    (cfg.registry x.bundle.entry).Executed (fun i => Starstream.source (ω i))

def Miss : Prop :=
  let x := result cfg a s sample
  x.Accepted ∧ ¬ Recovered cfg a s sample x

theorem false_misses (bad : Bad cfg (result cfg a s sample)) : Miss cfg a s sample := by
  refine ⟨bad.1, ?_⟩
  rintro ⟨ω, openings, executed⟩
  exact bad.2 ⟨_, fun i => (openings i).2.1, executed⟩

variable (i : Fin n) {v : Result cfg.config}

theorem submitted
    (found : (result cfg a s sample).readings i = some v) :
    Starstream.original cfg.config.registry s (reduction cfg a i s sample.1) sample.2.1 =
      frame v.submission sample.2.1 := by
  have seen := observed cfg a s i sample.1.1 sample.1.2 sample.2.1
  unfold result at found
  rw [output, found] at seen
  unfold Starstream.original NightstreamFPrime.Spec.Checkpoint.Protocol.final
    NightstreamFPrime.Spec.Checkpoint.Protocol.input
  rw [seen]
  exact Pages.path_frame (Starstream.Accepted cfg.config.registry s) v.submission.pages sample.2.1

theorem recorded (found : (result cfg a s sample).readings i = some v) :
    let b := (result cfg a s sample).bundle
    v.reading.packet.entry = (b.entry, i) ∧ v.reading.packet.raw = b.proof i := by
  let p := a.run s sample.1.1.1
  let fs := channel cfg a s sample.1.1 (Paired.feed sample.1.2 sample.2.1)
  let hash := sample.1.1.2.1
  have h := original_packet cfg.config _ fs hash ((piece_result cfg p fs hash i).trans found)
  exact ⟨h.1, h.2.1⟩

theorem slot_accepted (pin : Factored.Small.Sealed.Pinned s) (clean : ¬ Unclean cfg a s sample)
    (found : (result cfg a s sample).readings i = some v) (ok : v.Accepted) :
    Starstream.Accepted cfg.config.registry s
      (Starstream.original cfg.config.registry s (reduction cfg a i s sample.1) sample.2.1) := by
  rw [submitted cfg a s sample i found]
  let p := a.run s sample.1.1.1
  let fs := channel cfg a s sample.1.1 (Paired.feed sample.1.2 sample.2.1)
  let hash := sample.1.1.2.1
  exact accepts cfg.config _ (check cfg p) sample.1.2 sample.1.1.2.2 hash v s pin ok sample.2.1
    (not_not.mp clean) ((piece_result cfg p fs hash i).trans found) (covers cfg p fs hash i)

#audit_axioms ProtogaLattice.Akita.Fresh24.History.false_misses
#audit_axioms ProtogaLattice.Akita.Fresh24.History.submitted
#audit_axioms ProtogaLattice.Akita.Fresh24.History.recorded
#audit_axioms ProtogaLattice.Akita.Fresh24.History.slot_accepted
end
end ProtogaLattice.Akita.Fresh24.History
