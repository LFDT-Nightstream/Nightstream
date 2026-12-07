import ProtogaLattice.Foundations.Ring.Rq.Batch8
import tests.Meta.AxiomAudit

/-!
# Eight-column prepared evaluation batch audits
-/

#guard ProtogaLattice.Exec.Batch8.chunks (0 / 8) [] == [[]]
#guard ProtogaLattice.Exec.Batch8.chunks (8 / 8) (List.range 8) == [List.range 8, []]
#guard ProtogaLattice.Exec.Batch8.chunks (9 / 8) (List.range 9) == [List.range 8, [8]]
#guard ProtogaLattice.Exec.Batch8.chunks (16 / 8) (List.range 16) == [List.range 8, (List.range 16).drop 8, []]

#audit_axioms ProtogaLattice.Exec.Batch8.chunks_flatten
#audit_axioms ProtogaLattice.Exec.Batch8.merge_eq
#audit_axioms ProtogaLattice.Exec.Batch8.merge_chunks
#audit_axioms ProtogaLattice.Exec.Batch8.batch_eq
#audit_axioms ProtogaLattice.Exec.Batch8.fold_high_le
#audit_axioms ProtogaLattice.Exec.Batch8.merge_bounds
#audit_axioms ProtogaLattice.Exec.Batch8.chunks_bounded
#audit_axioms ProtogaLattice.Exec.Batch8.full_chunks
#audit_axioms ProtogaLattice.Exec.Batch8.scheduled_full_chunks
#audit_axioms ProtogaLattice.Exec.Batch8.chunks_last
#audit_axioms ProtogaLattice.Exec.Batch8.scheduled_tail
#audit_axioms ProtogaLattice.Exec.Batch8.scheduled_chunks_bounded
#audit_axioms ProtogaLattice.Exec.Batch8.word_product_lt
#audit_axioms ProtogaLattice.Exec.Batch8.point_products_lt
#audit_axioms ProtogaLattice.Exec.Batch8.prefix_bounds
#audit_axioms ProtogaLattice.Exec.Batch8.batchWordDot_eq
#audit_axioms ProtogaLattice.Exec.Batch8.batchSlot_eq
#audit_axioms ProtogaLattice.Exec.Batch8.batchRow_eq
#audit_axioms ProtogaLattice.Exec.Batch8.batch_masked_commit
#audit_axioms ProtogaLattice.Exec.Batch8.batch_masked_prefix

#audit_axioms ProtogaLattice.Exec.Batch8.paired_products
