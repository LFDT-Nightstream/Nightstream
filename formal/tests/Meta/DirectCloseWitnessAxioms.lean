import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedTable
import ProtogaLattice.Proofs.Compression.Game.EnsureEnds
import ProtogaLattice.Proofs.Compression.Game.Relabel
import ProtogaLattice.Proofs.Compression.Game.RestorerAfter
import ProtogaLattice.Proofs.Compression.Game.SizedProver
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccSetupTable
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinIdealJoint
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinRelabel
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinSized
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCompressedRelabel
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseIdealLaneTransfer
import tests.Meta.AxiomAudit

/-! # Axiom audit for the witnesses of the final proof's table game -/

#audit_axioms ProtogaLattice.Compression.Game.bind_congr
#audit_axioms ProtogaLattice.Compression.Game.codedSumcheck_congr
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.cutTable_below
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.cutTable_past
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.cubeSum_congr private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedTable
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.combRound_congr private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedTable
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.compactMainGame_congr
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.sharedGame_congr
#audit_axioms ProtogaLattice.Compression.Game.canEnsure_of_prob_one
#audit_axioms ProtogaLattice.Compression.Game.CanEnsure.exists_end
#audit_axioms ProtogaLattice.Compression.Game.Pos.node_cast
#audit_axioms ProtogaLattice.Compression.Game.walk_cast
#audit_axioms ProtogaLattice.Compression.Game.Relabel.node_pos
#audit_axioms ProtogaLattice.Compression.Game.Relabel.walk_pos
#audit_axioms ProtogaLattice.Compression.Game.Restorer.erase_relabel
#audit_axioms ProtogaLattice.Compression.Game.Restorer.AtMost.relabel
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Asks.relabel
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Rounds.relabel
#audit_axioms ProtogaLattice.Compression.Game.Restorer.names_relabel
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Names.mono
#audit_axioms ProtogaLattice.Compression.Game.Restorer.names_true
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Names.plays
#audit_axioms ProtogaLattice.Compression.Game.Restorer.asks_after
#audit_axioms ProtogaLattice.Compression.Game.Restorer.atMost_after
#audit_axioms ProtogaLattice.Compression.Game.Restorer.rounds_after
#audit_axioms ProtogaLattice.Compression.Game.Restorer.prob_erase_after
#audit_axioms ProtogaLattice.Compression.Game.Restorer.share_after_eq_one
#audit_axioms ProtogaLattice.Compression.Game.Restorer.exists_prover_of_computes
#audit_axioms ProtogaLattice.Compression.Game.Restorer.exists_family_of_each
#audit_axioms ProtogaLattice.Compression.Game.Restorer.exists_prover_of_each
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.Total.draws
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.Total.sizedPos
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.DrawsTotal.drawn
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.Total.bind
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.Total.ite
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.sized_of_names
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.Total.ensures
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.exists_sized_below private_in ProtogaLattice.Proofs.Compression.Game.SizedProver
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.exists_honest_sized
#audit_axioms ProtogaLattice.Compression.Game.Restorer.names_mapOut
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.accTable_cut
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stepRead_below private_in ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccSetupTable
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.slotWit_cut private_in ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccSetupTable
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.accSetup_reads
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.share_certified_not_extracted_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.share_certified_not_extracted_lt
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.argumentAt_congr private_in ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinRelabel
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Reads.argument
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Reads.after
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.relabel_main
#audit_axioms ProtogaLattice.Compression.Game.codedSumcheckCodes_total
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.compactMainCodes_total
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.sharedCodes_total
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.afterCodes_total
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.bitCodes_drawsTotal
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.PosOn.mono
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.sizedPos_relabel
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.bitCodes_ensures
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.after_ends
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.exists_first_of_canEnsure
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.bitCodes_ensures_of_accepted
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.DirectCloseCompressedSound.relabel
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.DirectCloseCompressedSound.reaches
