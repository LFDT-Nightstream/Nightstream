import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinCodes
import ProtogaLattice.Proofs.History.Extraction.Stage.Finite.Compose
import tests.Meta.AxiomAudit

/-! # Axiom audit for the canonical codes and the composition of bounded machines -/

#audit_axioms ProtogaLattice.Compression.Game.BitCode.read_encode_append
#audit_axioms ProtogaLattice.Compression.Game.BitCode.encode_injective
#audit_axioms ProtogaLattice.Compression.Game.BitCode.bitsNat_testBit
#audit_axioms ProtogaLattice.Compression.Game.BitCode.table_width
#audit_axioms ProtogaLattice.Compression.Game.BitCode.table_encode_congr
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.readPos_pos
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.readEvent_event
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.view_nil
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.view_append
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.event_ne_nil
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.view_injective
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.readMove_moveBits
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.codes_reads
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.Within.mono
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.pos_length_le
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.drawn_width_le
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.event_length_le
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.view_length_le
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.moveBits_length_le
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.exists_prints_of_sized
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.Within.bind
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.Within.ofDraw
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.Within.ofRecv
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.Within.ite
#audit_axioms ProtogaLattice.Compression.Game.codedSumcheckCodes_within
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.compactMainCodes_within
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.sharedCodes_within
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.bitCodes_within
#audit_axioms ProtogaLattice.Compression.Game.BitCode.unit_width
#audit_axioms ProtogaLattice.Compression.Game.BitCode.bool_width
#audit_axioms ProtogaLattice.Compression.Game.BitCode.nat_width
#audit_axioms ProtogaLattice.Compression.Game.BitCode.zmod_width
#audit_axioms ProtogaLattice.Compression.Game.BitCode.fin_width
#audit_axioms ProtogaLattice.Compression.Game.BitCode.prod_width
#audit_axioms ProtogaLattice.Compression.Game.BitCode.option_width
#audit_axioms ProtogaLattice.Compression.Game.BitCode.vec_width
#audit_axioms ProtogaLattice.Compression.Game.BitCode.retractOn_width
#audit_axioms ProtogaLattice.Compression.Game.BitCode.unit_sized
#audit_axioms ProtogaLattice.Compression.Game.BitCode.bool_sized
#audit_axioms ProtogaLattice.Compression.Game.BitCode.nat_sized
#audit_axioms ProtogaLattice.Compression.Game.BitCode.zmod_sized
#audit_axioms ProtogaLattice.Compression.Game.BitCode.fin_sized
#audit_axioms ProtogaLattice.Compression.Game.BitCode.prod_sized
#audit_axioms ProtogaLattice.Compression.Game.BitCode.option_sized
#audit_axioms ProtogaLattice.Compression.Game.BitCode.vec_sized
#audit_axioms ProtogaLattice.Compression.Game.BitCode.retractOn_sized
#audit_axioms ProtogaLattice.Compression.Game.BitCode.table_sized
#audit_axioms ProtogaLattice.Protocols.IVC.eval_le_eval_nat
#audit_axioms ProtogaLattice.Protocols.IVC.MachineProfile.reach_eval
#audit_axioms ProtogaLattice.Protocols.IVC.MachineProfile.Admits.output_length_le
#audit_axioms ProtogaLattice.Protocols.IVC.MachineProfile.Admits.then
#audit_axioms ProtogaLattice.Protocols.IVC.MachineProfile.Admits.thenShort
#audit_axioms ProtogaLattice.Protocols.IVC.MachineProfile.Admits.widen
#audit_axioms ProtogaLattice.Protocols.IVC.MachineProfile.Admits.both
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.realizes_then
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FiniteStageAdvance.table_then_table
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FiniteStageAdvance.tableThen_profile
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FiniteStageAdvance.table_both_table
#audit_axioms ProtogaLattice.Compression.Game.BitCodes.step_le private_in ProtogaLattice.Proofs.Compression.Game.CanonicalCodes
#audit_axioms ProtogaLattice.Protocols.IVC.output_le_reach private_in ProtogaLattice.Implementation.Machines.Cost.ProfileSequence
#audit_axioms ProtogaLattice.Protocols.IVC.steps_le_time private_in ProtogaLattice.Implementation.Machines.Cost.ProfileSequence
#audit_axioms ProtogaLattice.Protocols.IVC.sum_coins_le private_in ProtogaLattice.Implementation.Machines.Cost.ProfileSequence
