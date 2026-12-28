import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinCodes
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
