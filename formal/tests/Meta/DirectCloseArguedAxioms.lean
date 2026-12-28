import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseArguedOwn
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseArguedSolved
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArgued
import tests.Meta.AxiomAudit

/-! # Axiom audit for the final composition around any argument with public rounds -/

#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.publicSplitSumcheck_run
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.getD_ofFn
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.solvedSplitGame_eq_public
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.splitSumcheck_drawsLe
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.solvedSplitGame_drawsLe
#audit_axioms ProtogaLattice.Compression.Game.CanEnsure.and_ends
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.fine_ideal_argument
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.fine_ideal_canEnsure
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.fine_inShapeAt
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.fine_not_inShape
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.fine_idealAt_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.fine_idealAt_drawsLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.fine_stageCostLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.fine_ideal_ends
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.fine_explained_statement
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.fine_argueComplete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.fine_final_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.own_game
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.own_fineRest
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.own_fine
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.own_fits
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.fine_stageCostLe_of_own
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.argued_game
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.argued_fits
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.tableGameSound_one
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.directCloseCompressedSound_iff
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.directCloseCompressedHonest_iff
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.finalBreak_iff
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.direct_close_final_composition
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.direct_close_final_composition_trivial
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.direct_close_final_complete
