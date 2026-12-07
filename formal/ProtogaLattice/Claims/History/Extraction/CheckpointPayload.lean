import ProtogaLattice.Proofs.History.Checkpoint.Addresses.Prefixes

/-! # Checkpoint payloads, rows and addresses -/

namespace ProtogaLattice.Claims.HistoryExtraction

open Exec.IVC.AdaptiveFoldGame

open Exec.IVC.HistoryRawPayload Exec.IVC.HistoryRawPath Exec.IVC.LaneCost in
/-- From the canonical encoding of 140 field words in reply order, a byte machine writes the
1,120-byte payload within 42,146 transitions. For each fixed row index, a second machine reads that row from the prepared payload
in one transition with the stated finite control. -/
theorem fixed_checkpoint_payload :
    ByteTime.Timed KeyWordStream.control (fun _ : Exec.IVC.HistoryRawPayload.Input => 42146)
      (fun x => KeyWordStream.bits (words x)) (fun x => (rows x.1 x.2).flatten) ∧
    ∀ i : Fin 33, Protocols.IVC.BytePipeline.Feasible (control i) 1
      (fun x : Exec.IVC.HistoryRawPayload.Input => (rows x.1 x.2).flatten) (fun x => (rows x.1 x.2).getD i.val []) :=
  Exec.IVC.HistoryRawPayload.payload

open Exec.IVC.HistoryRawRow Exec.IVC.HistoryRawPath in
/-- One finite byte machine reads any of the 33 rows given its index byte and the prepared
payload. Its control-size bound charges the unrolled branches and register operations. -/
theorem fixed_checkpoint_row : Protocols.IVC.BytePipeline.Feasible 438825 1
    (fun p : Fin 33 × Exec.IVC.HistoryRawPayload.Input => indexByte p.1 :: (rows p.2.1 p.2.2).flatten)
    (fun p => (rows p.2.1 p.2.2).getD p.1.val []) :=
  Exec.IVC.HistoryRawRow.lookup

open Exec.IVC.HistoryAddressPrefixes HistoryAdaptiveFork.ChosenFile in
/-- Taking the scheduled operation prefixes of the transcript constructed from the statement
and fold messages recovers all 33 scheduled challenge-read addresses in reply order. -/
theorem fixed_checkpoint_addresses (a : Application) (seed : List UInt8) (f : File a seed) :
    (Exec.IVC.HistoryChallengeSchedule.offsets 25).map
      (fun d => (transcript a seed f).take (Exec.IVC.HistoryRawRoute.base a seed f + d)) =
    Exec.IVC.HistoryRawRoute.addresses a seed f :=
  recover a seed f

end ProtogaLattice.Claims.HistoryExtraction
