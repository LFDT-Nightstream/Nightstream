import ProtogaLattice.Claims.Compression.History.Honest
import tests.Meta.AxiomAudit

/-! # Axiom checks for the honest restoration threshold -/

#audit_axioms ProtogaLattice.Compression.Game.Reach.widen
#audit_axioms ProtogaLattice.Compression.Game.Reach.mono
#audit_axioms ProtogaLattice.Compression.Game.Reach.bind
#audit_axioms ProtogaLattice.Compression.Game.Reach.draw
#audit_axioms ProtogaLattice.Compression.Game.Reach.except
#audit_axioms ProtogaLattice.Compression.Game.Reach.selected
#audit_axioms ProtogaLattice.Compression.Game.Reach.failure
#audit_axioms ProtogaLattice.Compression.Game.Reach.restored
#audit_axioms ProtogaLattice.Compression.Game.Reach.sumcheck_complete
#audit_axioms ProtogaLattice.Compression.Verifier.safeLookup_rejection
#audit_axioms ProtogaLattice.Compression.Verifier.regularKey_rejection
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.counts_order
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.countIndex_injective
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.countIndex_lower
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.exists_honest_table
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.reach_allOf
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.reach_freshGame
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.reach_fresh_runs
#audit_axioms ProtogaLattice.Compression.Verifier.honestInverses_exist
#audit_axioms ProtogaLattice.Compression.Verifier.afterTables_reach
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.table_bound
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.distinct_entries
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.lookup_loss
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.key_loss
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.legal_steps
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.positive_base
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.shaped_honest
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.honest_game
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.complement
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.below_count
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.no_opening
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.match_runs
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.threshold
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.capacity_draws
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.admitted_runs
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.submitted_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.JointOpening.fixed_miss
#audit_axioms ProtogaLattice.Exec.IVC.Lane.JointOpening.fixed_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.ReplayWork.resubmission_iff
#audit_axioms ProtogaLattice.Claims.CompressedHistory.kind15_registered_draws
#audit_axioms ProtogaLattice.Claims.CompressedHistory.kind15_insufficient_draws
#audit_axioms ProtogaLattice.Claims.CompressedHistory.kind15_restoration_threshold
#audit_axioms ProtogaLattice.Claims.CompressedHistory.kind15_submitted_iff
#audit_axioms ProtogaLattice.Claims.CompressedHistory.kind15_published_opening
#audit_axioms ProtogaLattice.Claims.CompressedHistory.kind15_draw_examples
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.query_floor_for
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.honest_fresh_slice
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.honest_run_state
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.v1_honest_run
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.reference_run
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.reference_opening
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.reference_restored
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.match_clear
#audit_axioms ProtogaLattice.Claims.CompressedHistory.kind15_reference_restoration
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.draw_examples
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.reference_restoration
#audit_axioms ProtogaLattice.Compression.Game.Reach.finish private_in ProtogaLattice.Proofs.Compression.Game.ReachRestoration
#audit_axioms ProtogaLattice.Compression.Game.Reach.follow private_in ProtogaLattice.Proofs.Compression.Game.ReachRestoration
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RegisteredLayout.iterate_run private_in ProtogaLattice.Proofs.Compression.Akita.Registered.ReferenceRun
