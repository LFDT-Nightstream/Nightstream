import ProtogaLattice.Proofs.Compression.Transcript.ScheduledProver
import tests.Meta.AxiomAudit

/-! # Sum-check substitution in a registered v1 kind-15 file -/

namespace ProtogaLattice.Tests.ExecScheduledSumcheck

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.CompressedArgument
open Compression.Verifier CompressedTranscript
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "q" => Params.v1Modulus

/-- The selected v1 row holds the concrete witness slices and inverse columns. -/
def ScheduledLayout : Prop :=
  ∀ {e k : ℕ} (h8 : 4+4 < 2^e) (seed : List UInt8) (B : Fin k → Circuit.Block q 4)
    (spans : Fin k → List Span) (steps : Fin k → ℕ) (row : ℕ × ℕ),
    CompressedSchedule.pick (List.ofFn steps) = some row →
    let S := CompressedSchedule.setup h8 seed B spans row
    MainLane.Packed (S.layout steps) 25
      (fun i => runBound (v1Runs h8 seed B spans) steps (claimAt steps i).1)
      (fun i => (claimAt steps i).2) ∧
    0 < (S.layout steps).witnessVars ∧ (S.layout steps).witnessVars < q ∧
    (S.layout steps).spanVars + S.columnVars steps + S.zeros steps = row.2

theorem scheduledLayout : ScheduledLayout := by
  intro e k h8 seed B spans steps row selected
  obtain ⟨pos, fits⟩ := CompressedSchedule.row_bounds _ _ selected
  refine ⟨CompressedSchedule.packed h8 seed B spans steps row selected, pos, fits, ?_⟩
  change CompressedTranscript.tableSpan (List.ofFn steps) + 2 +
    (row.2 - CompressedTranscript.tableSpan (List.ofFn steps) - 2) = row.2
  have := CompressedSchedule.inverse_fits _ _ selected
  omega

#guard (CompressedSchedule.layout ![1] 26).spanVars == 0
#guard
  let L := CompressedSchedule.layout ![1, 2, 5, 1] 28
  let first := L.counts ⟨0, by decide⟩
  let next := L.counts ⟨1, by decide⟩
  L.spanVars == 26 && first.vars == 9 && next.vars == 11 &&
    first.offset == 6 * 2^25 && next.offset == 6 * 2^25 + 2048

/-- On registered runs the honest witness slices generate one accepted kind-15 argument,
including its named values and the last round value for every sum-check. -/
def RegisteredRounds : Prop :=
  ∀ {e k : ℕ} (h8 : 4+4 < 2^e) (seed : List UInt8) (B : Fin k → Circuit.Block q 4)
    (spans : Fin k → List Span) (S : CompressSetup (v1Runs h8 seed B spans))
    (runs : Runs (v1Runs h8 seed B spans)) (wr wf : Fin k → Fin (2^19) → RqC q 64)
    {valid : Bytes → Bool} (a : Argument (stepsOf runs) valid) (four : S.lookups = 4)
    (fits : (S.layout (stepsOf runs)).witnessVars < q)
    (width : 6 + (S.layout (stepsOf runs)).keyBlockVars < q)
    (d : CompressedTranscript.Draws k (claimCount (stepsOf runs)) (S.layout (stepsOf runs)).spanVars
      (S.layout (stepsOf runs)).witnessVars (6 + (S.layout (stepsOf runs)).keyBlockVars)),
    let X := v1Runs h8 seed B spans
    let ns := stepsOf runs
    let P := S.argParams ns
    let sent := Registered.produce h8 seed B spans S runs wr wf a four fits width d
    let path := Registered.path h8 seed B spans S runs wr wf a four fits width d
    (∀ c, laneDecide (X c).lay (X c).idx (X c).bits (X c).dk.cs (X c).key
      (runBound X ns c) (runs c).running (wr c) = true) →
    (∀ c, FreshOK (X c) (runs c).fresh (wf c)) →
    MainLane.Packed (S.layout ns) 25 (fun i => runBound X ns (claimAt ns i).1)
      (fun i => (claimAt ns i).2) →
    0 < P.witnessVars → 17 ≤ 2 ^ S.rowVars → 19 ≤ P.keyBlockVars →
    (∀ c, (P.shape c).lookup = true → ∀ j, ∀ v < 2 * (P.shape c).bound + 1,
      Registered.tau P four d j ≠ tableValue (P.shape c).bound v) →
    (∀ i < S.rowVars, 1 + d.omega ^ 2 ^ i ≠ 0) →
    Passing h8 seed B spans S runs sent path four

theorem registeredRounds : RegisteredRounds := @Registered.passing

/-- For every replacement of the fresh, main and key senders, the same proof bytes
produce the same file. Honest witnesses and regular transcript draws give all the
sum-check and named-value checks. The verifier still requires the joint opening. -/
def ScheduledFileSubstitution : Prop :=
  ∀ {e k : ℕ} (x : Registered.Inputs e k) (wr wf : Fin k → Fin (2^19) → RqC q 64)
    (r : (x.prover wr wf).Change),
    let bs := x.bytes ((x.prover wr wf).replace r)
    let f := x.file wr wf
    bs = x.bytes (x.prover wr wf) ∧ CompressedVerifiedFile.read x.st x.key x.pp bs = some f ∧
    (x.Honest wr wf → x.Regular wr wf →
      Passing x.size ScheduledFile.pinnedSeed x.blocks x.spans x.setup x.runs f.arg
        (f.path x.st x.size ScheduledFile.pinnedSeed x.blocks x.spans x.setup rfl rfl) rfl ∧
      ∀ verify : CompressedVerifiedFile.VerifyOpening,
        verify x.key x.row f.draws.sessionBytes
          (f.requests x.st x.size ScheduledFile.pinnedSeed x.blocks x.spans x.setup rfl rfl x.key)
          f.arg.opening.2.val = true →
        CompressedVerifiedFile.checked x.st x.size ScheduledFile.pinnedSeed x.blocks x.spans
          x.setup rfl rfl x.key verify bs = some f)

theorem scheduledFileSubstitution : ScheduledFileSubstitution := by
  intro e k x wr wf r bs f
  refine ⟨x.bytes_eq wr wf r, ?_, fun honest regular =>
    ⟨x.passes wr wf honest regular,x.checked wr wf r honest regular⟩⟩
  rw [show bs = _ from x.bytes_eq wr wf r]
  exact x.decoded wr wf

end ProtogaLattice.Tests.ExecScheduledSumcheck
#audit_axioms ProtogaLattice.Tests.ExecScheduledSumcheck.scheduledLayout
#audit_axioms ProtogaLattice.Tests.ExecScheduledSumcheck.registeredRounds
#audit_axioms ProtogaLattice.Tests.ExecScheduledSumcheck.scheduledFileSubstitution
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedSchedule.selected_dimensions
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedSchedule.has_profiles
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedSchedule.row_bounds
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedSchedule.inverse_fits
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedSchedule.histogram_aligned
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedSchedule.tableEnd_append
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedSchedule.tableEnd_ge
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedSchedule.cursor_mono
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedSchedule.running_at
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedSchedule.cursor_next
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedSchedule.cursor_le
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedSchedule.fits_of_inside
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedSchedule.packed
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.witnesses
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.statement_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.table_small
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.outputs_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.decode_named
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.project_namedClaims
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.checks_project
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.claimed_project
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.checked_project
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.checked_last
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.fresh_checked
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.fresh_final
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.map_parse private_in ProtogaLattice.Proofs.Compression.Transcript.ReadBack
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.seq_parse private_in ProtogaLattice.Proofs.Compression.Transcript.ReadBack
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.repeat_parse private_in ProtogaLattice.Proofs.Compression.Transcript.ReadBack
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.chunk_parse private_in ProtogaLattice.Proofs.Compression.Transcript.ReadBack
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.elemPair private_in ProtogaLattice.Proofs.Compression.Transcript.ReadBack
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.elements_parse private_in ProtogaLattice.Proofs.Compression.Transcript.ReadBack
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.element_parse private_in ProtogaLattice.Proofs.Compression.Transcript.ReadBack
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.singles_parse private_in ProtogaLattice.Proofs.Compression.Transcript.ReadBack
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.fresh_parse private_in ProtogaLattice.Proofs.Compression.Transcript.ReadBack
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.readDraws_chunks
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.fields_spec
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.coords
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.append
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.wire_table
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.drive_spec
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.squeeze_pair
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.one_spec
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.fresh_spec
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.nextDraw private_in ProtogaLattice.Proofs.Compression.Transcript.Prover
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.nextMany private_in ProtogaLattice.Proofs.Compression.Transcript.Prover
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.nextFields private_in ProtogaLattice.Proofs.Compression.Transcript.Prover
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.nextAbsorb private_in ProtogaLattice.Proofs.Compression.Transcript.Prover
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.done private_in ProtogaLattice.Proofs.Compression.Transcript.Prover
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.weigh_spec
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.column_spec
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.session_spec
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.absorbs private_in ProtogaLattice.Proofs.Compression.Transcript.Prover
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.statements_spec
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.names_spec
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover.operations_argument
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover.body_spec
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover.recover
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.wire_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.drive_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.fresh_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover.draws_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover.argument_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover.send_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover.bytes_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover.replay_of_read private_in ProtogaLattice.Proofs.Compression.Transcript.SendFile
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover.atSpan_same private_in ProtogaLattice.Proofs.Compression.Transcript.SendFile
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover.replay_send
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover.encode_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover.read_encode
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.online_argument
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.online_passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs.fits
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs.bytes_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs.decoded
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs.transfer private_in ProtogaLattice.Proofs.Compression.Transcript.ScheduledProver
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs.passes
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs.read_passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs.checked
#audit_axioms ProtogaLattice.Exec.cons_eq_consAt
