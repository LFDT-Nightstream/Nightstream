import ProtogaLattice.Proofs.Compression.Opening.Pinned.Rows
import tests.Meta.AxiomAudit

/-!
# The pinned opening rows: the first nonces of a measured proof, and the audit

Decision record: `paper/decisions/DR-053-opening-argument-objects.md`, sections 10 and 11.

The differential test of section 11 runs `scripts/opening_stream_check.lean` on whole proofs.
Here the decoder reads 4 bytes of the measured proof of seed 1 on the map with one block: the
bytes 256 to 259, which are the nonce of the proof of work of 2 bits, the fold-response nonce
and the nonce of the proof of work of 10 bits of level 0.

* `nonces`, `measured_nonces`: the three items and the measured bytes `0e 00 e5 10`, read as
  the nonces 14, 0 and 2149.
* `padded_refused`, `continued_refused`, `above_bound_refused`, `short_refused`,
  `long_refused`: a nonce with a zero byte appended, a nonce whose last byte continues, a
  nonce of its bound, a string one byte short and a string one byte long are refused.
* `last_nonce_read`: the largest nonce of a proof of work of 2 bits, 511, is read.
-/

namespace ProtogaLattice.Tests.TwoSlotROpeningPinned

open ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Exec.IVC.Lane.OpeningStream
  ProtogaLattice.Exec.IVC.Lane.OpeningVerifier ProtogaLattice.Exec.IVC.Lane.OpeningPinned

def nonces : List Slot := [grindSlot 2, responseSlot, grindSlot 10]

def measured : Values nonces := (⟨14, by decide⟩, ⟨0, by decide⟩, ⟨2149, by decide⟩, ())

theorem measured_nonces : (stream nonces).exact [14, 0, 229, 16] = some measured :=
  (stream_exact nonces _ measured).mpr (by decide)

theorem padded_refused : (stream nonces).exact [142, 0, 0, 229, 16] = none := by decide

theorem continued_refused : (stream nonces).exact [14, 128, 229, 16] = none := by decide

theorem above_bound_refused : (stream nonces).exact [128, 4, 0, 229, 16] = none := by decide

theorem last_nonce_read : ((stream nonces).exact [255, 3, 0, 229, 16]).isSome = true := by decide

theorem short_refused : (stream nonces).exact [14, 0, 229] = none := by decide

theorem long_refused : (stream nonces).exact [14, 0, 229, 16, 0] = none := by decide

end ProtogaLattice.Tests.TwoSlotROpeningPinned

#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningPinned.game_runsLe
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningPinned.runsWithin_mono
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningPinned.game_runsLe_message
#audit_axioms ProtogaLattice.Compression.TGame.protocol_real_runsLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.final_runsLe_items
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.Row.runsLe_items
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningPinned.oneBlock_checked
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningPinned.twoTables_checked
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningPinned.oneAccumulator_checked
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningPinned.PinnedRow.maxBytes_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningPinned.PinnedRow.slotsFit
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningPinned.pinned_sizes
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningPinned.pinned_grinds
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningPinned.pinned_draws
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningPinned.pinned_headers
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningPinned.pinned_length_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.Interfaces.row_format
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.Interfaces.row_grinds
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.Interfaces.row_runs
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.KeccakInterfaces.row_channel
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningPinned.measured_nonces
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningPinned.padded_refused
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningPinned.continued_refused
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningPinned.above_bound_refused
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningPinned.last_nonce_read
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningPinned.short_refused
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningPinned.long_refused
