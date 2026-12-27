import ProtogaLattice.Implementation.Compression.Transcript.Replay
import ProtogaLattice.Implementation.Compression.Akita.Setup.Key30Bytes

open ProtogaLattice.Exec.IVC.Lane.CompressedTranscript

namespace CreateHistory

set_option maxRecDepth 50000 in
set_option maxHeartbeats 8000000 in
private theorem key30_ok : (Key.read key30Bytes).isSome = true := by decide +kernel

private def pinnedKey : Key := (Key.read key30Bytes).get key30_ok

private theorem pinnedKey_bytes : pinnedKey.bytes = key30Bytes :=
  ((Key.read_iff key30Bytes pinnedKey).mp (Option.some_get key30_ok).symm).symm

end CreateHistory
