import tests.Meta.AxiomAudit
import tests.Whiteout.BridgeAgreement
import tests.Whiteout.Challenge
import tests.Whiteout.CoinAudit
import tests.Whiteout.DrawBudget
import tests.Whiteout.ForkRegistered
import tests.Whiteout.Labels
import tests.Whiteout.PacketCompleteness
import tests.Whiteout.PrivacyMargin
import tests.Whiteout.PrivateBoundary
import tests.Whiteout.RefAudit
import tests.Whiteout.SaltAudit
import tests.Whiteout.StepAudit

/-! # Whiteout experimental theorem audits -/

#audit_axioms Whiteout.Adapter.checked_iff
#audit_axioms Whiteout.Adapter.prepare_iff
#audit_axioms Whiteout.Adapter.rows_eq
#audit_axioms Whiteout.Adapter.scale_eq
#audit_axioms Whiteout.Auth.Checks.equations private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.Checks.openings private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.Checks.rows private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.add_scalar private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.affine_scalar private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.appSum private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.app_scalar private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.authenticate private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.aux_expansion private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.basis_forward private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.block_origin private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.chainRow_add private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.chain_layout private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.chain_same private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.checkedRows private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.claim_scalar private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.columns_cast private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.constant_scalar private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.context_same private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.cut_origin private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.decompose private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.digit_add private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.dot_mle private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.equations private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.ev_add private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.ev_coeffs private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.ev_mul_adjoint private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.ev_smul private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.ev_sub private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.evalRows_eq private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.evaluate_add private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.execution private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.factors_eval private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.factors_origin private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.first_image_add private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.flat_sum private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.framed_unique private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.fromRows_eq private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.fused_only private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.gadget_add private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.homogeneous private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.image_injective private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.inverse_bijective private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.left_scalar private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.liftRow_eq private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.lift_degree private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.lift_exact private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.lift_miss_bound private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.matrix_spec private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.neg_scalar private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.one_pair private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.only_linear private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.packed_origin private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.packet_bound private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.padded_sum private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.pair_count private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.pair_origin private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.planes_add private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.prescribed_add private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.prescribed_layout private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.product_count private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.publicTotal_eq private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.quadratic private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.readChain private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.readExt_add private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.readRing_add private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.recover_rows private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.right_scalar private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.same private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.scalar_of_value private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.scalar_of_zero private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.slot_origin private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.stage_eval private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.stage_origin private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.sub_scalar private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.sum_scalar private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.target_add private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.term_add private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.terminal private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.terminals private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.thetaEval_add private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.theta_coeffs private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.times_scalar private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.twist_sign private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.unit_expansion private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.variablePart_add private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.weight_sum private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.weighted_sum private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.z_basis_coeff private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.Auth.z_expansion private_in tests.Whiteout.Authentication
#audit_axioms Whiteout.BindingLift.correlation_bound private_in tests.Whiteout.BindingLift
#audit_axioms Whiteout.BindingLift.cosine_le private_in tests.Whiteout.BindingLift
#audit_axioms Whiteout.BindingLift.decoded_le private_in tests.Whiteout.BindingLift
#audit_axioms Whiteout.BindingLift.liftCheck_iff private_in tests.Whiteout.BindingLift
#audit_axioms Whiteout.BindingLift.margins_fit private_in tests.Whiteout.BindingLift
#audit_axioms Whiteout.BindingLift.margins_iff private_in tests.Whiteout.BindingLift
#audit_axioms Whiteout.BindingLift.sign_iff private_in tests.Whiteout.BindingLift
#audit_axioms Whiteout.BindingLift.value_bound private_in tests.Whiteout.BindingLift
#audit_axioms Whiteout.BindingMasked.points private_in tests.Whiteout.BindingMasked
#audit_axioms Whiteout.BindingMasked.selected private_in tests.Whiteout.BindingMasked
#audit_axioms Whiteout.BindingOpenings.all_fields private_in tests.Whiteout.BindingOpenings
#audit_axioms Whiteout.BindingOpenings.authenticated private_in tests.Whiteout.BindingOpenings
#audit_axioms Whiteout.BindingOpenings.authenticated_fields private_in tests.Whiteout.BindingOpenings
#audit_axioms Whiteout.BindingOpenings.challenge_eq private_in tests.Whiteout.BindingOpenings
#audit_axioms Whiteout.BindingOpenings.direct_packet private_in tests.Whiteout.BindingOpenings
#audit_axioms Whiteout.BindingOpenings.direct_run private_in tests.Whiteout.BindingOpenings
#audit_axioms Whiteout.BindingOpenings.exists_run private_in tests.Whiteout.BindingOpenings
#audit_axioms Whiteout.BindingOpenings.inst_eq private_in tests.Whiteout.BindingOpenings
#audit_axioms Whiteout.BindingOpenings.passed private_in tests.Whiteout.BindingOpenings
#audit_axioms Whiteout.BindingOpenings.prefix_bound private_in tests.Whiteout.BindingOpenings
#audit_axioms Whiteout.BindingOpenings.public_check private_in tests.Whiteout.BindingOpenings
#audit_axioms Whiteout.BindingOpenings.same_setup private_in tests.Whiteout.BindingOpenings
#audit_axioms Whiteout.BindingOpenings.scan private_in tests.Whiteout.BindingOpenings
#audit_axioms Whiteout.BindingOpenings.shared_start private_in tests.Whiteout.BindingOpenings
#audit_axioms Whiteout.BindingPCS.Prepared.committed private_in tests.Whiteout.BindingPCS
#audit_axioms Whiteout.BindingPCS.Prepared.digest private_in tests.Whiteout.BindingPCS
#audit_axioms Whiteout.BindingPCS.Prepared.transcript private_in tests.Whiteout.BindingPCS
#audit_axioms Whiteout.BindingPCS.Prepared.unique private_in tests.Whiteout.BindingPCS
#audit_axioms Whiteout.BindingPCS.altered_terminal private_in tests.Whiteout.BindingPCS
#audit_axioms Whiteout.BindingPCS.batch_eq private_in tests.Whiteout.BindingPCS
#audit_axioms Whiteout.BindingPCS.centered private_in tests.Whiteout.BindingPCS
#audit_axioms Whiteout.BindingPCS.centered_signed private_in tests.Whiteout.BindingPCS
#audit_axioms Whiteout.BindingPCS.checked_iff private_in tests.Whiteout.BindingPCS
#audit_axioms Whiteout.BindingPCS.decodeRoot_iff private_in tests.Whiteout.BindingPCS
#audit_axioms Whiteout.BindingPCS.entry_signed private_in tests.Whiteout.BindingPCS
#audit_axioms Whiteout.BindingPCS.extracted private_in tests.Whiteout.BindingPCS
#audit_axioms Whiteout.BindingPCS.lagrange_eq private_in tests.Whiteout.BindingPCS
#audit_axioms Whiteout.BindingPCS.pcs_fields private_in tests.Whiteout.BindingPCS
#audit_axioms Whiteout.BindingPCS.prepared private_in tests.Whiteout.BindingPCS
#audit_axioms Whiteout.BindingPCS.session_injective private_in tests.Whiteout.BindingPCS
#audit_axioms Whiteout.BindingPCS.signed_columns private_in tests.Whiteout.BindingPCS
#audit_axioms Whiteout.BindingPCS.source_unique private_in tests.Whiteout.BindingPCS
#audit_axioms Whiteout.BindingPCS.sources_exist private_in tests.Whiteout.BindingPCS
#audit_axioms Whiteout.BindingPCS.split_claims private_in tests.Whiteout.BindingPCS
#audit_axioms Whiteout.BindingPrefix.app_eq private_in tests.Whiteout.BindingPrefix
#audit_axioms Whiteout.BindingPrefix.bound_prefix private_in tests.Whiteout.BindingPrefix
#audit_axioms Whiteout.BindingPrefix.canonical private_in tests.Whiteout.BindingPrefix
#audit_axioms Whiteout.BindingPrefix.group_exact private_in tests.Whiteout.BindingPrefix
#audit_axioms Whiteout.BindingPrefix.key_eq private_in tests.Whiteout.BindingPrefix
#audit_axioms Whiteout.BindingPrefix.residual_exact private_in tests.Whiteout.BindingPrefix
#audit_axioms Whiteout.BindingProjection.base3_lt private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.batches_eq private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.bottom_eq private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.chunks private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.coefficient_cases private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.dotProduct_eq private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.flatten_eq private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.limbSum_eq private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.lookup_eq private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.mle_digit private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.mle_step private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.padded_sum private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.pairSum_eq private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.productCoord_eq private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.productCoord_lt private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.projection_eq private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.reduceLimbs_eq private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.reduceProducts_eq private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.select_eq private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.slotSum_eq private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.streamDot_eq private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.streamed_eq private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.upper_eq private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingProjection.weighted_step private_in tests.Whiteout.BindingProjection
#audit_axioms Whiteout.BindingRecord.consistent private_in tests.Whiteout.BindingRecord
#audit_axioms Whiteout.BindingRecord.read_fused private_in tests.Whiteout.BindingRecord
#audit_axioms Whiteout.BindingRecord.read_product private_in tests.Whiteout.BindingRecord
#audit_axioms Whiteout.BindingRecord.read_tauAux private_in tests.Whiteout.BindingRecord
#audit_axioms Whiteout.BindingRecord.read_tauPad private_in tests.Whiteout.BindingRecord
#audit_axioms Whiteout.BindingRecord.read_weights private_in tests.Whiteout.BindingRecord
#audit_axioms Whiteout.BindingRecord.roundtrip private_in tests.Whiteout.BindingRecord
#audit_axioms Whiteout.BindingReplay.channel_iff private_in tests.Whiteout.BindingReplay
#audit_axioms Whiteout.BindingReplay.input_independent private_in tests.Whiteout.BindingReplay
#audit_axioms Whiteout.BindingReplay.native_replay private_in tests.Whiteout.BindingReplay
#audit_axioms Whiteout.BindingReplay.specialize private_in tests.Whiteout.BindingReplay
#audit_axioms Whiteout.BindingResponse.checked private_in tests.Whiteout.BindingResponse
#audit_axioms Whiteout.BindingResponse.equations_of_replay private_in tests.Whiteout.BindingResponse
#audit_axioms Whiteout.BindingResponse.registered_execution private_in tests.Whiteout.BindingResponse
#audit_axioms Whiteout.BindingSponge.after_grind private_in tests.Whiteout.BindingSponge
#audit_axioms Whiteout.BindingSponge.pool_widths private_in tests.Whiteout.BindingSponge
#audit_axioms Whiteout.BindingVerifier.captured private_in tests.Whiteout.BindingVerifier
#audit_axioms Whiteout.BindingVerifier.direct_eq private_in tests.Whiteout.BindingVerifier
#audit_axioms Whiteout.BindingVerifier.execution_eq private_in tests.Whiteout.BindingVerifier
#audit_axioms Whiteout.BindingVerifier.packet_iff private_in tests.Whiteout.BindingVerifier
#audit_axioms Whiteout.BindingVerifier.unique private_in tests.Whiteout.BindingVerifier
#audit_axioms Whiteout.BindingVerifier.verify_iff private_in tests.Whiteout.BindingVerifier
#audit_axioms Whiteout.Blake3.hash_size
#audit_axioms Whiteout.Blake3.xof_prefix
#audit_axioms Whiteout.Blake3.xof_size
#audit_axioms Whiteout.BoundAdaptive.acceptance_alone private_in tests.Whiteout.BoundAdaptive
#audit_axioms Whiteout.BoundAdaptive.adaptive_reliability private_in tests.Whiteout.BoundAdaptive
#audit_axioms Whiteout.BoundAdaptive.fails private_in tests.Whiteout.BoundAdaptive
#audit_axioms Whiteout.BoundAdaptive.fixed_error private_in tests.Whiteout.BoundAdaptive
#audit_axioms Whiteout.BoundAdaptive.reliable_iff private_in tests.Whiteout.BoundAdaptive
#audit_axioms Whiteout.BoundAdaptive.selected_miss private_in tests.Whiteout.BoundAdaptive
#audit_axioms Whiteout.BoundDraw.attempts private_in tests.Whiteout.BoundDraw
#audit_axioms Whiteout.BoundDraw.encoded private_in tests.Whiteout.BoundDraw
#audit_axioms Whiteout.BoundDraw.exact_draw private_in tests.Whiteout.BoundDraw
#audit_axioms Whiteout.BoundDraw.reliable_bound private_in tests.Whiteout.BoundDraw
#audit_axioms Whiteout.BoundDraw.sections private_in tests.Whiteout.BoundDraw
#audit_axioms Whiteout.BoundDraw.trial_bound private_in tests.Whiteout.BoundDraw
#audit_axioms Whiteout.BoundDraw.width private_in tests.Whiteout.BoundDraw
#audit_axioms Whiteout.BoundExecution.authenticated_source private_in tests.Whiteout.BoundExecution
#audit_axioms Whiteout.BoundExecution.bounded_packet private_in tests.Whiteout.BoundExecution
#audit_axioms Whiteout.BoundExecution.bounded_three private_in tests.Whiteout.BoundExecution
#audit_axioms Whiteout.BoundExecution.fields private_in tests.Whiteout.BoundExecution
#audit_axioms Whiteout.BoundExecution.good private_in tests.Whiteout.BoundExecution
#audit_axioms Whiteout.BoundExecution.honest_projection private_in tests.Whiteout.BoundExecution
#audit_axioms Whiteout.BoundExecution.length_bound private_in tests.Whiteout.BoundExecution
#audit_axioms Whiteout.BoundExecution.registered_reliability private_in tests.Whiteout.BoundExecution
#audit_axioms Whiteout.BoundExecution.same_acceptance private_in tests.Whiteout.BoundExecution
#audit_axioms Whiteout.BoundExecution.same_verifier private_in tests.Whiteout.BoundExecution
#audit_axioms Whiteout.BoundFrame.close_cosine private_in tests.Whiteout.BoundFrame
#audit_axioms Whiteout.BoundFrame.comparison private_in tests.Whiteout.BoundFrame
#audit_axioms Whiteout.BoundFrame.flipped private_in tests.Whiteout.BoundFrame
#audit_axioms Whiteout.BoundFrame.pair private_in tests.Whiteout.BoundFrame
#audit_axioms Whiteout.BoundFrame.periodic private_in tests.Whiteout.BoundFrame
#audit_axioms Whiteout.BoundFrame.product_bounds private_in tests.Whiteout.BoundFrame
#audit_axioms Whiteout.BoundFrame.relative private_in tests.Whiteout.BoundFrame
#audit_axioms Whiteout.BoundFrame.row_bound private_in tests.Whiteout.BoundFrame
#audit_axioms Whiteout.BoundFrame.sum_real private_in tests.Whiteout.BoundFrame
#audit_axioms Whiteout.BoundLag.energy private_in tests.Whiteout.BoundLag
#audit_axioms Whiteout.BoundLag.lag_eq private_in tests.Whiteout.BoundLag
#audit_axioms Whiteout.BoundLag.symmetric_sum private_in tests.Whiteout.BoundLag
#audit_axioms Whiteout.BoundLag.upper_triangle private_in tests.Whiteout.BoundLag
#audit_axioms Whiteout.BoundOpening.cancellation private_in tests.Whiteout.BoundOpening
#audit_axioms Whiteout.BoundOpening.fixed_source private_in tests.Whiteout.BoundOpening
#audit_axioms Whiteout.BoundOpening.reliable private_in tests.Whiteout.BoundOpening
#audit_axioms Whiteout.BoundOpening.reliable_of_fork private_in tests.Whiteout.BoundOpening
#audit_axioms Whiteout.BoundOpening.root_recovery private_in tests.Whiteout.BoundOpening
#audit_axioms Whiteout.BoundOpening.trace_eq private_in tests.Whiteout.BoundOpening
#audit_axioms Whiteout.BoundOpening.two_rows private_in tests.Whiteout.BoundOpening
#audit_axioms Whiteout.BoundOpening.unchanged private_in tests.Whiteout.BoundOpening
#audit_axioms Whiteout.BoundPolicy.admitted private_in tests.Whiteout.BoundPolicy
#audit_axioms Whiteout.BoundPolicy.energy_power private_in tests.Whiteout.BoundPolicy
#audit_axioms Whiteout.BoundPolicy.position_injective private_in tests.Whiteout.BoundPolicy
#audit_axioms Whiteout.BoundPolicy.position_live private_in tests.Whiteout.BoundPolicy
#audit_axioms Whiteout.BoundPolicy.reduction private_in tests.Whiteout.BoundPolicy
#audit_axioms Whiteout.BoundPolicy.response_size private_in tests.Whiteout.BoundPolicy
#audit_axioms Whiteout.BoundPolicy.size_add private_in tests.Whiteout.BoundPolicy
#audit_axioms Whiteout.BoundPolicy.size_smul private_in tests.Whiteout.BoundPolicy
#audit_axioms Whiteout.BoundPolicy.size_sub private_in tests.Whiteout.BoundPolicy
#audit_axioms Whiteout.BoundPolicy.sum_positions private_in tests.Whiteout.BoundPolicy
#audit_axioms Whiteout.BoundPolicy.triangle private_in tests.Whiteout.BoundPolicy
#audit_axioms Whiteout.BoundProduct.cell_error private_in tests.Whiteout.BoundProduct
#audit_axioms Whiteout.BoundProduct.discrepancy_row private_in tests.Whiteout.BoundProduct
#audit_axioms Whiteout.BoundProduct.projected_product private_in tests.Whiteout.BoundProduct
#audit_axioms Whiteout.BoundProduct.projection private_in tests.Whiteout.BoundProduct
#audit_axioms Whiteout.BoundProduct.spectral_product private_in tests.Whiteout.BoundProduct
#audit_axioms Whiteout.BoundProjection.fused_projection private_in tests.Whiteout.BoundProjection
#audit_axioms Whiteout.BoundProjection.lift_ceiling private_in tests.Whiteout.BoundProjection
#audit_axioms Whiteout.BoundProjection.noWrap private_in tests.Whiteout.BoundProjection
#audit_axioms Whiteout.BoundProjection.noWrap_of_fused private_in tests.Whiteout.BoundProjection
#audit_axioms Whiteout.BoundProjection.reported_coordinate private_in tests.Whiteout.BoundProjection
#audit_axioms Whiteout.BoundResult.registered_bound private_in tests.Whiteout.BoundResult
#audit_axioms Whiteout.BoundResult.response_at private_in tests.Whiteout.BoundResult
#audit_axioms Whiteout.BoundResult.small_digits private_in tests.Whiteout.BoundResult
#audit_axioms Whiteout.BoundRoots.checked private_in tests.Whiteout.BoundRoots
#audit_axioms Whiteout.BoundRoots.near private_in tests.Whiteout.BoundRoots
#audit_axioms Whiteout.BoundRoots.opposite private_in tests.Whiteout.BoundRoots
#audit_axioms Whiteout.BoundRoots.vanish private_in tests.Whiteout.BoundRoots
#audit_axioms Whiteout.BoundSampler.accepted_cons private_in tests.Whiteout.BoundSampler
#audit_axioms Whiteout.BoundSampler.change_prefix private_in tests.Whiteout.BoundSampler
#audit_axioms Whiteout.BoundSampler.read_iff private_in tests.Whiteout.BoundSampler
#audit_axioms Whiteout.BoundSampler.sample_prefix private_in tests.Whiteout.BoundSampler
#audit_axioms Whiteout.BoundSampler.sampler_bound private_in tests.Whiteout.BoundSampler
#audit_axioms Whiteout.BoundSampler.uniform_partial private_in tests.Whiteout.BoundSampler
#audit_axioms Whiteout.BoundSpectral.concrete_policy private_in tests.Whiteout.BoundSpectral
#audit_axioms Whiteout.BoundSpectral.integer_margin private_in tests.Whiteout.BoundSpectral
#audit_axioms Whiteout.BoundSpectral.lift_power private_in tests.Whiteout.BoundSpectral
#audit_axioms Whiteout.BoundSpectral.spectral_bound private_in tests.Whiteout.BoundSpectral
#audit_axioms Whiteout.BoundSpectral.split_power private_in tests.Whiteout.BoundSpectral
#audit_axioms Whiteout.BoundTransport.geometry_eq private_in tests.Whiteout.BoundTransport
#audit_axioms Whiteout.BoundTransport.no_wrap private_in tests.Whiteout.BoundTransport
#audit_axioms Whiteout.BoundTransport.policy_radius private_in tests.Whiteout.BoundTransport
#audit_axioms Whiteout.BoundTransport.sigma_eq private_in tests.Whiteout.BoundTransport
#audit_axioms Whiteout.BoundTransport.signed_no_wrap private_in tests.Whiteout.BoundTransport
#audit_axioms Whiteout.BoundTransport.signed_radius private_in tests.Whiteout.BoundTransport
#audit_axioms Whiteout.BoundTransport.signed_size private_in tests.Whiteout.BoundTransport
#audit_axioms Whiteout.BoundTransport.transport_ranges private_in tests.Whiteout.BoundTransport
#audit_axioms Whiteout.BoundTransport.weak_opening_factor private_in tests.Whiteout.BoundTransport
#audit_axioms Whiteout.BoundTransport.z_l2_sq_bound private_in tests.Whiteout.BoundTransport
#audit_axioms Whiteout.BoundTransport.z_linf_bound private_in tests.Whiteout.BoundTransport
#audit_axioms Whiteout.Canonical.draw_point private_in tests.Whiteout.ProverLayout
#audit_axioms Whiteout.Canonical.fresh_online
#audit_axioms Whiteout.Canonical.fresh_replay
#audit_axioms Whiteout.Canonical.honest
#audit_axioms Whiteout.Canonical.issue_iff
#audit_axioms Whiteout.Canonical.issue_uniform
#audit_axioms Whiteout.Canonical.issued_satisfied
#audit_axioms Whiteout.Canonical.layout
#audit_axioms Whiteout.Canonical.mainPair_main
#audit_axioms Whiteout.Canonical.main_online
#audit_axioms Whiteout.Canonical.main_replay
#audit_axioms Whiteout.Canonical.named_online
#audit_axioms Whiteout.Canonical.online
#audit_axioms Whiteout.Canonical.quotientTail_fresh
#audit_axioms Whiteout.Canonical.replay_of_messages private_in tests.Whiteout.Canonical
#audit_axioms Whiteout.Canonical.same_prior private_in tests.Whiteout.Canonical
#audit_axioms Whiteout.Canonical.schedule_causal
#audit_axioms Whiteout.Canonical.schedule_exact
#audit_axioms Whiteout.Canonical.shape_of_layout
#audit_axioms Whiteout.Canonical.source
#audit_axioms Whiteout.Challenge.three
#audit_axioms Whiteout.Challenge.two_or_execution
#audit_axioms Whiteout.Challenge.union_bound
#audit_axioms Whiteout.ColumnData.layout
#audit_axioms Whiteout.Completion.Aligned.fused_final
#audit_axioms Whiteout.Completion.Aligned.product_final
#audit_axioms Whiteout.Completion.Integral.cast
#audit_axioms Whiteout.Completion.Opened.aligned
#audit_axioms Whiteout.Completion.Scheme.honest
#audit_axioms Whiteout.Completion.Scheme.replay
#audit_axioms Whiteout.Completion.Scheme.transfer
#audit_axioms Whiteout.Completion.Separate.claims
#audit_axioms Whiteout.Completion.claims_iff
#audit_axioms Whiteout.Completion.cube_miss_bound
#audit_axioms Whiteout.Completion.cubic_degree
#audit_axioms Whiteout.Completion.cubic_recover
#audit_axioms Whiteout.Completion.empty_tail private_in tests.Whiteout.Unbatch
#audit_axioms Whiteout.Completion.exact_norm
#audit_axioms Whiteout.Completion.fused_degree
#audit_axioms Whiteout.Completion.fused_eval
#audit_axioms Whiteout.Completion.fused_split
#audit_axioms Whiteout.Completion.gate_claims
#audit_axioms Whiteout.Completion.gate_iff
#audit_axioms Whiteout.Completion.honest
#audit_axioms Whiteout.Completion.honest_opened
#audit_axioms Whiteout.Completion.honest_separate
#audit_axioms Whiteout.Completion.linear_miss_bound
#audit_axioms Whiteout.Completion.low private_in tests.Whiteout.CompletionPadding
#audit_axioms Whiteout.Completion.pointwise
#audit_axioms Whiteout.Completion.prover_bytes
#audit_axioms Whiteout.Completion.separate
#audit_axioms Whiteout.Completion.split_equation
#audit_axioms Whiteout.Completion.suffix_mle
#audit_axioms Whiteout.Completion.sweep_mle private_in tests.Whiteout.CompletionPadding
#audit_axioms Whiteout.Completion.tail_dot
#audit_axioms Whiteout.Completion.transfer
#audit_axioms Whiteout.Completion.transfer_opened
#audit_axioms Whiteout.Completion.transfer_separate
#audit_axioms Whiteout.Completion.transpose_dot
#audit_axioms Whiteout.Completion.unbatch
#audit_axioms Whiteout.Completion.verifier_bytes
#audit_axioms Whiteout.CreateDraws.cast_point private_in tests.Whiteout.RegisteredLayout
#audit_axioms Whiteout.CreateDraws.output_point
#audit_axioms Whiteout.CreateProfile.layout
#audit_axioms Whiteout.CreateProfile.path
#audit_axioms Whiteout.Draw.valid
#audit_axioms Whiteout.Envelope.opening_copies
#audit_axioms Whiteout.Envelope.outer_iff
#audit_axioms Whiteout.Envelope.project_iff
#audit_axioms Whiteout.Envelope.shared_copy
#audit_axioms Whiteout.Execution.Certificate.valid
#audit_axioms Whiteout.Execution.Replay.accepted
#audit_axioms Whiteout.Execution.Response.accepted
#audit_axioms Whiteout.Execution.SamePrefix.query
#audit_axioms Whiteout.Execution.Simulation.joint
#audit_axioms Whiteout.Execution.Simulation.two_witnesses
#audit_axioms Whiteout.Execution.Simulation.with_retries
#audit_axioms Whiteout.Execution.application
#audit_axioms Whiteout.Execution.bridge_accepts
#audit_axioms Whiteout.Execution.complete
#audit_axioms Whiteout.Execution.correspondence
#audit_axioms Whiteout.Execution.extracted
#audit_axioms Whiteout.Execution.honest_response
#audit_axioms Whiteout.Execution.inputs private_in tests.Whiteout.Prover
#audit_axioms Whiteout.Execution.inputs_eq
#audit_axioms Whiteout.Execution.issue_correct
#audit_axioms Whiteout.Execution.issue_uniform
#audit_axioms Whiteout.Execution.next_observation private_in tests.Whiteout.JointPrivacy
#audit_axioms Whiteout.Execution.ordered_words
#audit_axioms Whiteout.Execution.packet_bound
#audit_axioms Whiteout.Execution.packet_complete
#audit_axioms Whiteout.Execution.points private_in tests.Whiteout.Prover
#audit_axioms Whiteout.Execution.refill
#audit_axioms Whiteout.Execution.restore_wire
#audit_axioms Whiteout.Execution.run_words
#audit_axioms Whiteout.Execution.same_opening
#audit_axioms Whiteout.Execution.sound
#audit_axioms Whiteout.Execution.swap private_in tests.Whiteout.JointPrivacy
#audit_axioms Whiteout.Execution.three_attempts
#audit_axioms Whiteout.Execution.verify_iff
#audit_axioms Whiteout.Execution.width
#audit_axioms Whiteout.FiatShamir.Checked.different
#audit_axioms Whiteout.FiatShamir.Checked.prefix
#audit_axioms Whiteout.FiatShamir.RingModel.bound
#audit_axioms Whiteout.FiatShamir.RingModel.cubic
#audit_axioms Whiteout.FiatShamir.RingModel.procedure_recovered
#audit_axioms Whiteout.FiatShamir.RingModel.recover
#audit_axioms Whiteout.FiatShamir.RingResponse.accepted
#audit_axioms Whiteout.FiatShamir.ScalarModel.Selected.opened
#audit_axioms Whiteout.FiatShamir.ScalarModel.Selected.sound
#audit_axioms Whiteout.FiatShamir.ScalarModel.Selected.valid
#audit_axioms Whiteout.FiatShamir.ScalarModel.discharge
#audit_axioms Whiteout.FiatShamir.ScalarModel.evidence_bound
#audit_axioms Whiteout.FiatShamir.ScalarModel.evidence_cubic
#audit_axioms Whiteout.FiatShamir.ScalarModel.execution_bound
#audit_axioms Whiteout.FiatShamir.ScalarModel.execution_cubic
#audit_axioms Whiteout.FiatShamir.ScalarModel.mass
#audit_axioms Whiteout.FiatShamir.ScalarModel.pair_produced
#audit_axioms Whiteout.FiatShamir.ScalarModel.read_value
#audit_axioms Whiteout.FiatShamir.ScalarModel.scaled
#audit_axioms Whiteout.FiatShamir.ScalarModel.select
#audit_axioms Whiteout.FiatShamir.ScalarModel.unique
#audit_axioms Whiteout.FiatShamir.ScalarModel.visited_key
#audit_axioms Whiteout.FiatShamir.Three.distinct
#audit_axioms Whiteout.FiatShamir.Three.ring_extract
#audit_axioms Whiteout.FiatShamir.accepted_at
#audit_axioms Whiteout.FiatShamir.accepted_iff
#audit_axioms Whiteout.FiatShamir.bounded_prover
#audit_axioms Whiteout.FiatShamir.chance_covered
#audit_axioms Whiteout.FiatShamir.chance_density
#audit_axioms Whiteout.FiatShamir.chance_fst
#audit_axioms Whiteout.FiatShamir.chance_mono
#audit_axioms Whiteout.FiatShamir.embed_lifted
#audit_axioms Whiteout.FiatShamir.found_or_miss
#audit_axioms Whiteout.FiatShamir.inspect_run
#audit_axioms Whiteout.FiatShamir.label_mass
#audit_axioms Whiteout.FiatShamir.noPair_bound
#audit_axioms Whiteout.FiatShamir.no_global_scalar_injection
#audit_axioms Whiteout.FiatShamir.original
#audit_axioms Whiteout.FiatShamir.packet_cubic
#audit_axioms Whiteout.FiatShamir.packet_scaled
#audit_axioms Whiteout.FiatShamir.packet_three
#audit_axioms Whiteout.FiatShamir.pair_found
#audit_axioms Whiteout.FiatShamir.pair_scaled
#audit_axioms Whiteout.FiatShamir.pair_scan
#audit_axioms Whiteout.FiatShamir.procedure_cost
#audit_axioms Whiteout.FiatShamir.procedure_cubic
#audit_axioms Whiteout.FiatShamir.procedure_iff
#audit_axioms Whiteout.FiatShamir.procedure_sound
#audit_axioms Whiteout.FiatShamir.queried
#audit_axioms Whiteout.FiatShamir.run_ok
#audit_axioms Whiteout.FiatShamir.same_prefix
#audit_axioms Whiteout.FiatShamir.scan_two
#audit_axioms Whiteout.FiatShamir.three_bound
#audit_axioms Whiteout.FiatShamir.three_of_scan
#audit_axioms Whiteout.FiatShamir.unit_difference
#audit_axioms Whiteout.Forking.adaptive_bound
#audit_axioms Whiteout.Forking.address_charge
#audit_axioms Whiteout.Forking.answers_zero
#audit_axioms Whiteout.Forking.at_address
#audit_axioms Whiteout.Forking.average_cubic
#audit_axioms Whiteout.Forking.bounded_finish
#audit_axioms Whiteout.Forking.cost_replayTwo
#audit_axioms Whiteout.Forking.failed_update
#audit_axioms Whiteout.Forking.finish_le_of_mem
#audit_axioms Whiteout.Forking.flag_mono
#audit_axioms Whiteout.Forking.flag_nonneg
#audit_axioms Whiteout.Forking.fresh_mass private_in tests.Whiteout.ForkCubic
#audit_axioms Whiteout.Forking.isolated_bound
#audit_axioms Whiteout.Forking.isolated_count
#audit_axioms Whiteout.Forking.isolated_symmetry
#audit_axioms Whiteout.Forking.joint_chance
#audit_axioms Whiteout.Forking.mean_sum
#audit_axioms Whiteout.Forking.miss_bound
#audit_axioms Whiteout.Forking.pair_charge
#audit_axioms Whiteout.Forking.repeat_bound
#audit_axioms Whiteout.Forking.resample
#audit_axioms Whiteout.Forking.run_cache
#audit_axioms Whiteout.Forking.run_finish
#audit_axioms Whiteout.Forking.run_override
#audit_axioms Whiteout.Forking.run_replayTwo
#audit_axioms Whiteout.Forking.scan_none
#audit_axioms Whiteout.Forking.scan_some
#audit_axioms Whiteout.Forking.search_bound
#audit_axioms Whiteout.Forking.search_failed
#audit_axioms Whiteout.Forking.seen_mem
#audit_axioms Whiteout.Forking.small_set
#audit_axioms Whiteout.Forking.stable
#audit_axioms Whiteout.Forking.three_mass
#audit_axioms Whiteout.Forking.two_draws
#audit_axioms Whiteout.Forking.visited_finish
#audit_axioms Whiteout.Forking.visited_le
#audit_axioms Whiteout.Forking.visited_query
#audit_axioms Whiteout.Gadget.aligned private_in tests.Whiteout.Gadget
#audit_axioms Whiteout.Gadget.create_layout private_in tests.Whiteout.Gadget
#audit_axioms Whiteout.Gadget.dispatch_eq private_in tests.Whiteout.Gadget
#audit_axioms Whiteout.Gadget.doubled_eq private_in tests.Whiteout.Gadget
#audit_axioms Whiteout.Gadget.eqAt_block private_in tests.Whiteout.Gadget
#audit_axioms Whiteout.Gadget.eval_eq private_in tests.Whiteout.Gadget
#audit_axioms Whiteout.Gadget.eval_words private_in tests.Whiteout.Gadget
#audit_axioms Whiteout.Gadget.factor private_in tests.Whiteout.Gadget
#audit_axioms Whiteout.Gadget.fast_layout private_in tests.Whiteout.Gadget
#audit_axioms Whiteout.Gadget.grouped_eq private_in tests.Whiteout.Gadget
#audit_axioms Whiteout.Gadget.highDot_fast private_in tests.Whiteout.Gadget
#audit_axioms Whiteout.Gadget.planeEval_eq private_in tests.Whiteout.Gadget
#audit_axioms Whiteout.Gadget.planeFold private_in tests.Whiteout.Gadget
#audit_axioms Whiteout.Gadget.planeStep_bind private_in tests.Whiteout.Gadget
#audit_axioms Whiteout.Gadget.tensor_eq private_in tests.Whiteout.Gadget
#audit_axioms Whiteout.Gadget.tensor_index_fits private_in tests.Whiteout.Gadget
#audit_axioms Whiteout.Gadget.word_eq private_in tests.Whiteout.Gadget
#audit_axioms Whiteout.Inputs.valid
#audit_axioms Whiteout.Interactive.Attempt.decode_wire
#audit_axioms Whiteout.Interactive.Budget.bind
#audit_axioms Whiteout.Interactive.Budget.draw
#audit_axioms Whiteout.Interactive.Budget.pure
#audit_axioms Whiteout.Interactive.Budget.recv
#audit_axioms Whiteout.Interactive.Safe.bind
#audit_axioms Whiteout.Interactive.Safe.draw
#audit_axioms Whiteout.Interactive.Safe.pure
#audit_axioms Whiteout.Interactive.Safe.recv
#audit_axioms Whiteout.Interactive.avoids
#audit_axioms Whiteout.Interactive.batch_budget
#audit_axioms Whiteout.Interactive.batch_safe
#audit_axioms Whiteout.Interactive.budget
#audit_axioms Whiteout.Interactive.checkpoint
#audit_axioms Whiteout.Interactive.coefficient_bound private_in tests.Whiteout.InteractiveBatches
#audit_axioms Whiteout.Interactive.error_add
#audit_axioms Whiteout.Interactive.error_nonneg
#audit_axioms Whiteout.Interactive.extraction_bound
#audit_axioms Whiteout.Interactive.failure_bad
#audit_axioms Whiteout.Interactive.false_accept
#audit_axioms Whiteout.Interactive.finished_main private_in tests.Whiteout.InteractiveCreate
#audit_axioms Whiteout.Interactive.fresh_avoids
#audit_axioms Whiteout.Interactive.fresh_budget
#audit_axioms Whiteout.Interactive.good_bound
#audit_axioms Whiteout.Interactive.main_avoids
#audit_axioms Whiteout.Interactive.main_budget
#audit_axioms Whiteout.Interactive.main_step private_in tests.Whiteout.InteractiveBatches
#audit_axioms Whiteout.Interactive.named_density
#audit_axioms Whiteout.Interactive.outside_pair
#audit_axioms Whiteout.Interactive.paired_density
#audit_axioms Whiteout.Interactive.play_avoids
#audit_axioms Whiteout.Interactive.play_budget
#audit_axioms Whiteout.Interactive.play_safe private_in tests.Whiteout.InteractiveBatches
#audit_axioms Whiteout.Interactive.quadratic_draw private_in tests.Whiteout.InteractiveBatches
#audit_axioms Whiteout.Interactive.quadratic_early private_in tests.Whiteout.InteractiveBatches
#audit_axioms Whiteout.Interactive.restored_bound
#audit_axioms Whiteout.Interactive.run_budget
#audit_axioms Whiteout.Interactive.run_safe
#audit_axioms Whiteout.Interactive.start_density
#audit_axioms Whiteout.Interactive.v1_errors
#audit_axioms Whiteout.LawCombined.combined private_in tests.Whiteout.LawCombined
#audit_axioms Whiteout.LawCreate.charges private_in tests.Whiteout.LawCreate
#audit_axioms Whiteout.LawCreate.create private_in tests.Whiteout.LawCreate
#audit_axioms Whiteout.LawGeometry.bound private_in tests.Whiteout.LawGeometry
#audit_axioms Whiteout.LawGeometry.margin private_in tests.Whiteout.LawGeometry
#audit_axioms Whiteout.LawGeometry.outerBound private_in tests.Whiteout.LawGeometry
#audit_axioms Whiteout.LawGeometry.padBound private_in tests.Whiteout.LawGeometry
#audit_axioms Whiteout.LawGeometry.project_onto private_in tests.Whiteout.LawGeometry
#audit_axioms Whiteout.LawGeometry.residualBound private_in tests.Whiteout.LawGeometry
#audit_axioms Whiteout.LawHash.average_const private_in tests.Whiteout.LawHash
#audit_axioms Whiteout.LawHash.average_mono private_in tests.Whiteout.LawHash
#audit_axioms Whiteout.LawHash.average_scale private_in tests.Whiteout.LawHash
#audit_axioms Whiteout.LawHash.average_shift private_in tests.Whiteout.LawHash
#audit_axioms Whiteout.LawHash.average_square private_in tests.Whiteout.LawHash
#audit_axioms Whiteout.LawHash.centered_close private_in tests.Whiteout.LawHash
#audit_axioms Whiteout.LawHash.collision private_in tests.Whiteout.LawHash
#audit_axioms Whiteout.LawHash.deficit_square private_in tests.Whiteout.LawHash
#audit_axioms Whiteout.LawHash.exchange private_in tests.Whiteout.LawHash
#audit_axioms Whiteout.LawHash.leftover private_in tests.Whiteout.LawHash
#audit_axioms Whiteout.LawHash.sum_square private_in tests.Whiteout.LawHash
#audit_axioms Whiteout.LawJoint.checked private_in tests.Whiteout.LawJoint
#audit_axioms Whiteout.LawJoint.joint_response private_in tests.Whiteout.LawJoint
#audit_axioms Whiteout.LawNonce.bit private_in tests.Whiteout.LawNonce
#audit_axioms Whiteout.LawNonce.exhaustion private_in tests.Whiteout.LawNonce
#audit_axioms Whiteout.LawNonce.law private_in tests.Whiteout.LawNonce
#audit_axioms Whiteout.LawNonce.passing_reply private_in tests.Whiteout.LawNonce
#audit_axioms Whiteout.LawNonce.programmed private_in tests.Whiteout.LawNonce
#audit_axioms Whiteout.LawNonce.split_average private_in tests.Whiteout.LawNonce
#audit_axioms Whiteout.LawOrdered.ordered private_in tests.Whiteout.LawOrdered
#audit_axioms Whiteout.LawOrdered.suffix private_in tests.Whiteout.LawOrdered
#audit_axioms Whiteout.LawPad.mixed private_in tests.Whiteout.LawPad
#audit_axioms Whiteout.LawPad.separation private_in tests.Whiteout.LawPad
#audit_axioms Whiteout.LawSalt.collision private_in tests.Whiteout.LawSalt
#audit_axioms Whiteout.LawSalt.difference_bound private_in tests.Whiteout.LawSalt
#audit_axioms Whiteout.LawSalt.product_onto private_in tests.Whiteout.LawSalt
#audit_axioms Whiteout.LawSalt.uniform_zero private_in tests.Whiteout.LawSalt
#audit_axioms Whiteout.LawSalt.unit_coordinate private_in tests.Whiteout.LawSalt
#audit_axioms Whiteout.LawSchedule.chain private_in tests.Whiteout.LawSchedule
#audit_axioms Whiteout.LawSchedule.charge private_in tests.Whiteout.LawSchedule
#audit_axioms Whiteout.LawSchedule.meanLoss private_in tests.Whiteout.LawSchedule
#audit_axioms Whiteout.LawTransport.accepted private_in tests.Whiteout.LawTransport
#audit_axioms Whiteout.LawTransport.exact_output private_in tests.Whiteout.LawTransport
#audit_axioms Whiteout.LawTransport.failed private_in tests.Whiteout.LawTransport
#audit_axioms Whiteout.LawTransport.same_inner private_in tests.Whiteout.LawTransport
#audit_axioms Whiteout.LawTransport.same_trial private_in tests.Whiteout.LawTransport
#audit_axioms Whiteout.LawTransport.scaled_bounded private_in tests.Whiteout.LawTransport
#audit_axioms Whiteout.LawTransport.trial_eq_ideal private_in tests.Whiteout.LawTransport
#audit_axioms Whiteout.LawTransport.trial_mean private_in tests.Whiteout.LawTransport
#audit_axioms Whiteout.Layout.firstForm
#audit_axioms Whiteout.Layout.secondForm
#audit_axioms Whiteout.LinearAux.auxAt_eq private_in tests.Whiteout.LinearAux
#audit_axioms Whiteout.LinearAux.planesAt_eq private_in tests.Whiteout.LinearAux
#audit_axioms Whiteout.LinearAux.readPlane_eq private_in tests.Whiteout.LinearAux
#audit_axioms Whiteout.LinearCut.complete_eq private_in tests.Whiteout.LinearCut
#audit_axioms Whiteout.LinearCut.cut_eq private_in tests.Whiteout.LinearCut
#audit_axioms Whiteout.LinearCut.cut_native private_in tests.Whiteout.LinearCut
#audit_axioms Whiteout.LinearCut.highDot_eq private_in tests.Whiteout.LinearCut
#audit_axioms Whiteout.LinearCut.high_extra private_in tests.Whiteout.LinearCut
#audit_axioms Whiteout.LinearCut.high_fits private_in tests.Whiteout.LinearCut
#audit_axioms Whiteout.LinearCut.joined_coeff private_in tests.Whiteout.LinearCut
#audit_axioms Whiteout.LinearCut.joined_lift private_in tests.Whiteout.LinearCut
#audit_axioms Whiteout.LinearCut.joined_low private_in tests.Whiteout.LinearCut
#audit_axioms Whiteout.LinearCut.lowRing_eq private_in tests.Whiteout.LinearCut
#audit_axioms Whiteout.LinearCut.native_cutoff private_in tests.Whiteout.LinearCut
#audit_axioms Whiteout.LinearCut.partialRing_eq private_in tests.Whiteout.LinearCut
#audit_axioms Whiteout.LinearCut.prefix_eq private_in tests.Whiteout.LinearCut
#audit_axioms Whiteout.LinearCut.residual_eq private_in tests.Whiteout.LinearCut
#audit_axioms Whiteout.LinearCut.slotDot_eq private_in tests.Whiteout.LinearCut
#audit_axioms Whiteout.LinearEvaluation.answer_error private_in tests.Whiteout.LinearEvaluation
#audit_axioms Whiteout.LinearEvaluation.answers_iff private_in tests.Whiteout.LinearEvaluation
#audit_axioms Whiteout.LinearEvaluation.nonMatrix_eq private_in tests.Whiteout.LinearEvaluation
#audit_axioms Whiteout.LinearEvaluation.optimized_eq private_in tests.Whiteout.LinearEvaluation
#audit_axioms Whiteout.LinearEvaluation.scanned_eq private_in tests.Whiteout.LinearEvaluation
#audit_axioms Whiteout.LinearEvaluation.spike_mle private_in tests.Whiteout.LinearEvaluation
#audit_axioms Whiteout.LinearEvaluation.zAt_eq private_in tests.Whiteout.LinearEvaluation
#audit_axioms Whiteout.LinearEvaluation.zSignal private_in tests.Whiteout.LinearEvaluation
#audit_axioms Whiteout.LinearEvaluation.z_mle private_in tests.Whiteout.LinearEvaluation
#audit_axioms Whiteout.LinearForms.affine_at private_in tests.Whiteout.LinearForms
#audit_axioms Whiteout.LinearForms.app_at private_in tests.Whiteout.LinearForms
#audit_axioms Whiteout.LinearForms.claim_at private_in tests.Whiteout.LinearForms
#audit_axioms Whiteout.LinearForms.constant_at private_in tests.Whiteout.LinearForms
#audit_axioms Whiteout.LinearForms.ev_contract private_in tests.Whiteout.LinearForms
#audit_axioms Whiteout.LinearForms.forms_eq private_in tests.Whiteout.LinearForms
#audit_axioms Whiteout.LinearForms.lambda_eq private_in tests.Whiteout.LinearForms
#audit_axioms Whiteout.LinearForms.lambda_ev private_in tests.Whiteout.LinearForms
#audit_axioms Whiteout.LinearForms.operands_eq private_in tests.Whiteout.LinearForms
#audit_axioms Whiteout.LinearForms.packed_at private_in tests.Whiteout.LinearForms
#audit_axioms Whiteout.LinearForms.pad_at private_in tests.Whiteout.LinearForms
#audit_axioms Whiteout.LinearForms.pairs_eq private_in tests.Whiteout.LinearForms
#audit_axioms Whiteout.LinearForms.product_eq private_in tests.Whiteout.LinearForms
#audit_axioms Whiteout.LinearForms.scale_at private_in tests.Whiteout.LinearForms
#audit_axioms Whiteout.LinearForms.stage_at private_in tests.Whiteout.LinearForms
#audit_axioms Whiteout.LinearForms.times_at private_in tests.Whiteout.LinearForms
#audit_axioms Whiteout.LinearMatrix.address_eq private_in tests.Whiteout.LinearMatrix
#audit_axioms Whiteout.LinearMatrix.applyRect_eq private_in tests.Whiteout.LinearMatrix
#audit_axioms Whiteout.LinearMatrix.aux_digits_eq private_in tests.Whiteout.LinearMatrix
#audit_axioms Whiteout.LinearMatrix.delta_eq private_in tests.Whiteout.LinearMatrix
#audit_axioms Whiteout.LinearMatrix.fitsAux private_in tests.Whiteout.LinearMatrix
#audit_axioms Whiteout.LinearMatrix.fitsZ private_in tests.Whiteout.LinearMatrix
#audit_axioms Whiteout.LinearMatrix.inside private_in tests.Whiteout.LinearMatrix
#audit_axioms Whiteout.LinearMatrix.scanPair_eq private_in tests.Whiteout.LinearMatrix
#audit_axioms Whiteout.LinearMatrix.scanRows_eq private_in tests.Whiteout.LinearMatrix
#audit_axioms Whiteout.LinearMatrix.scan_shared private_in tests.Whiteout.LinearMatrix
#audit_axioms Whiteout.LinearMatrix.tiles_eq private_in tests.Whiteout.LinearMatrix
#audit_axioms Whiteout.LinearMatrix.z_digits private_in tests.Whiteout.LinearMatrix
#audit_axioms Whiteout.LinearMatrix.z_digits_eq private_in tests.Whiteout.LinearMatrix
#audit_axioms Whiteout.LinearOpening.extracted
#audit_axioms Whiteout.LinearOpening.opened_of_valid
#audit_axioms Whiteout.LinearOpening.valid_iff
#audit_axioms Whiteout.LinearOpening.valid_of_opened
#audit_axioms Whiteout.LinearOuter.digit_at private_in tests.Whiteout.LinearOuter
#audit_axioms Whiteout.LinearOuter.low_dot private_in tests.Whiteout.LinearOuter
#audit_axioms Whiteout.LinearOuter.low_mle private_in tests.Whiteout.LinearOuter
#audit_axioms Whiteout.LinearOuter.outerAt_eq private_in tests.Whiteout.LinearOuter
#audit_axioms Whiteout.LinearOuter.outer_row private_in tests.Whiteout.LinearOuter
#audit_axioms Whiteout.LinearOuter.radix_eq private_in tests.Whiteout.LinearOuter
#audit_axioms Whiteout.LinearOuter.radix_fold private_in tests.Whiteout.LinearOuter
#audit_axioms Whiteout.LinearOuter.split8 private_in tests.Whiteout.LinearOuter
#audit_axioms Whiteout.LinearOuter.weighted_eq private_in tests.Whiteout.LinearOuter
#audit_axioms Whiteout.LinearPad.block_eq private_in tests.Whiteout.LinearPad
#audit_axioms Whiteout.LinearPad.position_eq private_in tests.Whiteout.LinearPad
#audit_axioms Whiteout.LinearPad.regularPad_ct private_in tests.Whiteout.LinearPad
#audit_axioms Whiteout.LinearPad.regularPad_eq private_in tests.Whiteout.LinearPad
#audit_axioms Whiteout.LinearPad.scalarPad_ct private_in tests.Whiteout.LinearPad
#audit_axioms Whiteout.LinearPad.scalarPad_eq private_in tests.Whiteout.LinearPad
#audit_axioms Whiteout.LinearPad.scaled_block private_in tests.Whiteout.LinearPad
#audit_axioms Whiteout.LinearResponse.checks private_in tests.Whiteout.LinearResponse
#audit_axioms Whiteout.LinearResponse.computed_eq private_in tests.Whiteout.LinearResponse
#audit_axioms Whiteout.LinearResponse.fused private_in tests.Whiteout.LinearResponse
#audit_axioms Whiteout.LinearResponse.linear_fields private_in tests.Whiteout.LinearResponse
#audit_axioms Whiteout.LinearResponse.response_equations private_in tests.Whiteout.LinearResponse
#audit_axioms Whiteout.LinearRows.aux_origin private_in tests.Whiteout.LinearRows
#audit_axioms Whiteout.LinearRows.chain_split private_in tests.Whiteout.LinearRows
#audit_axioms Whiteout.LinearRows.split_dense private_in tests.Whiteout.LinearRows
#audit_axioms Whiteout.LinearRows.split_rows private_in tests.Whiteout.LinearRows
#audit_axioms Whiteout.LinearRows.z_origin private_in tests.Whiteout.LinearRows
#audit_axioms Whiteout.LinearStream.aux_add private_in tests.Whiteout.LinearStream
#audit_axioms Whiteout.LinearStream.aux_setup_add private_in tests.Whiteout.LinearStream
#audit_axioms Whiteout.LinearStream.chain_add private_in tests.Whiteout.LinearStream
#audit_axioms Whiteout.LinearStream.emit_add private_in tests.Whiteout.LinearStream
#audit_axioms Whiteout.LinearStream.encode_add private_in tests.Whiteout.LinearStream
#audit_axioms Whiteout.LinearStream.localAux_add private_in tests.Whiteout.LinearStream
#audit_axioms Whiteout.LinearStream.localZ_add private_in tests.Whiteout.LinearStream
#audit_axioms Whiteout.LinearStream.outer_add private_in tests.Whiteout.LinearStream
#audit_axioms Whiteout.LinearStream.scanned_dense private_in tests.Whiteout.LinearStream
#audit_axioms Whiteout.LinearStream.streamAux_eq private_in tests.Whiteout.LinearStream
#audit_axioms Whiteout.LinearStream.streamZ_eq private_in tests.Whiteout.LinearStream
#audit_axioms Whiteout.LinearStream.stream_answers_iff private_in tests.Whiteout.LinearStream
#audit_axioms Whiteout.LinearStream.stream_error private_in tests.Whiteout.LinearStream
#audit_axioms Whiteout.LinearStream.stream_matches private_in tests.Whiteout.LinearStream
#audit_axioms Whiteout.Native.ClaimForm.decoded
#audit_axioms Whiteout.Native.ClaimForm.mul_decode
#audit_axioms Whiteout.Native.ClaimForm.plus_decode
#audit_axioms Whiteout.Native.Cut.contract_full
#audit_axioms Whiteout.Native.Cut.evalResidual_projection
#audit_axioms Whiteout.Native.Cut.flatten_position
#audit_axioms Whiteout.Native.Cut.layout
#audit_axioms Whiteout.Native.Cut.lift_apply
#audit_axioms Whiteout.Native.Cut.lift_evalResidual
#audit_axioms Whiteout.Native.Cut.mle_prefix private_in tests.Whiteout.NativeCut
#audit_axioms Whiteout.Native.Cut.position_inverse
#audit_axioms Whiteout.Native.Cut.position_parts
#audit_axioms Whiteout.Native.Cut.projection
#audit_axioms Whiteout.Native.Cut.projection_le
#audit_axioms Whiteout.Native.Cut.projection_padded
#audit_axioms Whiteout.Native.Cut.ringCount_covers
#audit_axioms Whiteout.Native.Cut.sum_layout private_in tests.Whiteout.NativeCut
#audit_axioms Whiteout.Native.Cut.tensor_eqAt private_in tests.Whiteout.NativeCut
#audit_axioms Whiteout.Native.Cut.twist_scale private_in tests.Whiteout.NativeCut
#audit_axioms Whiteout.Native.Cut.weight_full
#audit_axioms Whiteout.Native.Cut.weight_tail
#audit_axioms Whiteout.Native.Cut.weight_tensor
#audit_axioms Whiteout.Native.Fold.decoded
#audit_axioms Whiteout.Native.Fold.reverse
#audit_axioms Whiteout.Native.Hint.advance_decode
#audit_axioms Whiteout.Native.Layer.source_zero
#audit_axioms Whiteout.Native.Linear.bad_density
#audit_axioms Whiteout.Native.Linear.bad_iff
#audit_axioms Whiteout.Native.Linear.complete
#audit_axioms Whiteout.Native.Linear.recover
#audit_axioms Whiteout.Native.Linear.response_eq
#audit_axioms Whiteout.Native.Linear.unique
#audit_axioms Whiteout.Native.Link.back
#audit_axioms Whiteout.Native.Packing.total
#audit_axioms Whiteout.Native.Packing.transpose_read
#audit_axioms Whiteout.Native.Path.opening
#audit_axioms Whiteout.Native.Path.range_verified
#audit_axioms Whiteout.Native.Path.unique_messages
#audit_axioms Whiteout.Native.Prefix.cut_match
#audit_axioms Whiteout.Native.RangeHint.decoded
#audit_axioms Whiteout.Native.RangeHint.halves
#audit_axioms Whiteout.Native.Response.accepted
#audit_axioms Whiteout.Native.Stage.complete
#audit_axioms Whiteout.Native.Stage.decode_range
#audit_axioms Whiteout.Native.Stage.decode_w
#audit_axioms Whiteout.Native.Stage.holds
#audit_axioms Whiteout.Native.accepted_project private_in tests.Whiteout.NativeSigma
#audit_axioms Whiteout.Native.affine_apply
#audit_axioms Whiteout.Native.affine_ct
#audit_axioms Whiteout.Native.aggregate_complete
#audit_axioms Whiteout.Native.aggregate_ct
#audit_axioms Whiteout.Native.aligned_packet
#audit_axioms Whiteout.Native.aligned_weight
#audit_axioms Whiteout.Native.app_inputs
#audit_axioms Whiteout.Native.app_length
#audit_axioms Whiteout.Native.app_operands
#audit_axioms Whiteout.Native.application_label
#audit_axioms Whiteout.Native.baseMap_injective
#audit_axioms Whiteout.Native.base_smul
#audit_axioms Whiteout.Native.blocks_sum private_in tests.Whiteout.NativeCompiled
#audit_axioms Whiteout.Native.cancelled_bound
#audit_axioms Whiteout.Native.cf_baseMap
#audit_axioms Whiteout.Native.cf_project
#audit_axioms Whiteout.Native.cf_zero_of_project
#audit_axioms Whiteout.Native.coeff_ext
#audit_axioms Whiteout.Native.coeff_scalar_mul
#audit_axioms Whiteout.Native.combine_bound
#audit_axioms Whiteout.Native.combine_step
#audit_axioms Whiteout.Native.compiled_eq
#audit_axioms Whiteout.Native.complete
#audit_axioms Whiteout.Native.constant_apply
#audit_axioms Whiteout.Native.constant_value
#audit_axioms Whiteout.Native.coord_mul private_in tests.Whiteout.NativeBase
#audit_axioms Whiteout.Native.correspondence
#audit_axioms Whiteout.Native.ct_axis
#audit_axioms Whiteout.Native.ct_dot
#audit_axioms Whiteout.Native.ct_scalar
#audit_axioms Whiteout.Native.cut_value
#audit_axioms Whiteout.Native.decode_coordinate
#audit_axioms Whiteout.Native.decode_rows
#audit_axioms Whiteout.Native.digit_eq
#audit_axioms Whiteout.Native.encode_rows
#audit_axioms Whiteout.Native.endpoint_pad
#audit_axioms Whiteout.Native.exceptional_iff
#audit_axioms Whiteout.Native.execution
#audit_axioms Whiteout.Native.expand private_in tests.Whiteout.NativeRecovery
#audit_axioms Whiteout.Native.extract
#audit_axioms Whiteout.Native.finish_decode
#audit_axioms Whiteout.Native.group_injective
#audit_axioms Whiteout.Native.header_length
#audit_axioms Whiteout.Native.left_operands private_in tests.Whiteout.NativeLayout
#audit_axioms Whiteout.Native.linear_value
#audit_axioms Whiteout.Native.masked_decode
#audit_axioms Whiteout.Native.masked_scalar
#audit_axioms Whiteout.Native.message_canonical
#audit_axioms Whiteout.Native.operand_index
#audit_axioms Whiteout.Native.packed_coeff
#audit_axioms Whiteout.Native.packed_location
#audit_axioms Whiteout.Native.packet_bound
#audit_axioms Whiteout.Native.product_apply
#audit_axioms Whiteout.Native.product_ct
#audit_axioms Whiteout.Native.product_value
#audit_axioms Whiteout.Native.project_ext
#audit_axioms Whiteout.Native.range_advance
#audit_axioms Whiteout.Native.range_check
#audit_axioms Whiteout.Native.regular_ct
#audit_axioms Whiteout.Native.regular_location
#audit_axioms Whiteout.Native.residual_iff
#audit_axioms Whiteout.Native.response_column
#audit_axioms Whiteout.Native.response_digit
#audit_axioms Whiteout.Native.rows_ok
#audit_axioms Whiteout.Native.scalar_block
#audit_axioms Whiteout.Native.scalar_from_rows
#audit_axioms Whiteout.Native.scalar_label
#audit_axioms Whiteout.Native.scalar_of_tail
#audit_axioms Whiteout.Native.scalar_tail
#audit_axioms Whiteout.Native.separate
#audit_axioms Whiteout.Native.slot_value
#audit_axioms Whiteout.Native.split_labels private_in tests.Whiteout.NativeCompiled
#audit_axioms Whiteout.Native.stage_label
#audit_axioms Whiteout.Native.tailRow_ct
#audit_axioms Whiteout.Native.times_apply
#audit_axioms Whiteout.Native.transfer
#audit_axioms Whiteout.Native.twist_sum
#audit_axioms Whiteout.Native.unique_density
#audit_axioms Whiteout.Native.unique_source
#audit_axioms Whiteout.Native.unit_apply
#audit_axioms Whiteout.Native.value_add
#audit_axioms Whiteout.Native.value_scale
#audit_axioms Whiteout.Native.value_sub
#audit_axioms Whiteout.Native.vector_unique
#audit_axioms Whiteout.Native.weight_bit
#audit_axioms Whiteout.Native.weight_zero
#audit_axioms Whiteout.OpenDraw.length
#audit_axioms Whiteout.Opening.decode_iff
#audit_axioms Whiteout.Opening.framing private_in tests.Whiteout.Opening
#audit_axioms Whiteout.Opening.pad_bytes
#audit_axioms Whiteout.Opening.pad_size
#audit_axioms Whiteout.Opening.parse_pins
#audit_axioms Whiteout.Opening.sections private_in tests.Whiteout.Opening
#audit_axioms Whiteout.Opening.zero_padding
#audit_axioms Whiteout.OracleLabel.bytes_density
#audit_axioms Whiteout.OracleLabel.embedded_ne
#audit_axioms Whiteout.OracleLabel.fiber_card private_in tests.Whiteout.OracleLabel
#audit_axioms Whiteout.OracleLabel.fromBytes_bijective
#audit_axioms Whiteout.OracleLabel.fromBytes_injective private_in tests.Whiteout.OracleLabel
#audit_axioms Whiteout.OracleLabel.ignored_card
#audit_axioms Whiteout.OracleLabel.label_card
#audit_axioms Whiteout.OracleLabel.lifted_mod
#audit_axioms Whiteout.OracleLabel.lifted_ne
#audit_axioms Whiteout.OracleLabel.lifted_range
#audit_axioms Whiteout.OracleLabel.mask_fifteen private_in tests.Whiteout.OracleLabel
#audit_axioms Whiteout.OracleLabel.mask_one private_in tests.Whiteout.OracleLabel
#audit_axioms Whiteout.OracleLabel.mask_three private_in tests.Whiteout.OracleLabel
#audit_axioms Whiteout.OracleLabel.native_digit
#audit_axioms Whiteout.OracleLabel.native_passing
#audit_axioms Whiteout.OracleLabel.native_residue
#audit_axioms Whiteout.OracleLabel.octets_density
#audit_axioms Whiteout.OracleLabel.ofOctets_bijective
#audit_axioms Whiteout.OracleLabel.passing_card
#audit_axioms Whiteout.OracleLabel.passing_density
#audit_axioms Whiteout.OracleLabel.raw_card
#audit_axioms Whiteout.OracleLabel.residue_at private_in tests.Whiteout.OracleLabel
#audit_axioms Whiteout.OracleLabel.residue_injective
#audit_axioms Whiteout.Packet.pinned
#audit_axioms Whiteout.Packet.prepare_iff
#audit_axioms Whiteout.Packet.read_iff
#audit_axioms Whiteout.Packet.verify_iff
#audit_axioms Whiteout.Privacy.Close.bind
#audit_axioms Whiteout.Privacy.Close.condition
#audit_axioms Whiteout.Privacy.Close.map
#audit_axioms Whiteout.Privacy.Close.observed
#audit_axioms Whiteout.Privacy.Close.reached
#audit_axioms Whiteout.Privacy.Close.refl
#audit_axioms Whiteout.Privacy.Close.step
#audit_axioms Whiteout.Privacy.Close.trans
#audit_axioms Whiteout.Privacy.Close.wrapper
#audit_axioms Whiteout.Privacy.Game.mean_bind
#audit_axioms Whiteout.Privacy.Game.mean_const
#audit_axioms Whiteout.Privacy.Game.mean_error
#audit_axioms Whiteout.Privacy.Game.mean_pure
#audit_axioms Whiteout.Privacy.Game.mean_uniform
#audit_axioms Whiteout.Privacy.Game.mono
#audit_axioms Whiteout.Privacy.Game.range
#audit_axioms Whiteout.Privacy.adaptive_creates
#audit_axioms Whiteout.Privacy.adaptive_send
#audit_axioms Whiteout.Privacy.adaptive_simulation
#audit_axioms Whiteout.Privacy.centered
#audit_axioms Whiteout.Privacy.chainError_le
#audit_axioms Whiteout.Privacy.chain_simulation
#audit_axioms Whiteout.Privacy.given_range
#audit_axioms Whiteout.Privacy.joint_uniform
#audit_axioms Whiteout.Privacy.masked_iff
#audit_axioms Whiteout.Privacy.masked_point
#audit_axioms Whiteout.Privacy.masked_uniform
#audit_axioms Whiteout.Privacy.observed_result
#audit_axioms Whiteout.Privacy.ordered_creates
#audit_axioms Whiteout.Privacy.pads_injective private_in tests.Whiteout.AdaptivePrivacy
#audit_axioms Whiteout.Privacy.privacy_margin
#audit_axioms Whiteout.Privacy.shared_setup_simulation
#audit_axioms Whiteout.Privacy.simulated_proofs
#audit_axioms Whiteout.Privacy.simulated_view
#audit_axioms Whiteout.Privacy.wrapper_run
#audit_axioms Whiteout.PrivateAttempts.capped private_in tests.Whiteout.PrivateAttempts
#audit_axioms Whiteout.PrivateAttempts.change_tail private_in tests.Whiteout.PrivateAttempts
#audit_axioms Whiteout.PrivateAttempts.difference private_in tests.Whiteout.PrivateAttempts
#audit_axioms Whiteout.PrivateAttempts.mixture private_in tests.Whiteout.PrivateAttempts
#audit_axioms Whiteout.PrivateAttempts.scale private_in tests.Whiteout.PrivateAttempts
#audit_axioms Whiteout.PrivateAttempts.shared private_in tests.Whiteout.PrivateAttempts
#audit_axioms Whiteout.PrivateAux.assemble_binary private_in tests.Whiteout.PrivateAux
#audit_axioms Whiteout.PrivateAux.binary_sum private_in tests.Whiteout.PrivateAux
#audit_axioms Whiteout.PrivateAux.chains_assemble private_in tests.Whiteout.PrivateAux
#audit_axioms Whiteout.PrivateAux.encode_binary private_in tests.Whiteout.PrivateAux
#audit_axioms Whiteout.PrivateAux.firstBits_assemble private_in tests.Whiteout.PrivateAux
#audit_axioms Whiteout.PrivateAux.first_assemble private_in tests.Whiteout.PrivateAux
#audit_axioms Whiteout.PrivateAux.flatten_binary private_in tests.Whiteout.PrivateAux
#audit_axioms Whiteout.PrivateAux.fmBits_assemble private_in tests.Whiteout.PrivateAux
#audit_axioms Whiteout.PrivateAux.gadget_encode private_in tests.Whiteout.PrivateAux
#audit_axioms Whiteout.PrivateAux.image_roundtrip private_in tests.Whiteout.PrivateAux
#audit_axioms Whiteout.PrivateAux.padBits_assemble private_in tests.Whiteout.PrivateAux
#audit_axioms Whiteout.PrivateAux.planes_flatten private_in tests.Whiteout.PrivateAux
#audit_axioms Whiteout.PrivateAux.resBits_assemble private_in tests.Whiteout.PrivateAux
#audit_axioms Whiteout.PrivateAux.ring_roundtrip private_in tests.Whiteout.PrivateAux
#audit_axioms Whiteout.PrivateAux.theta_assemble private_in tests.Whiteout.PrivateAux
#audit_axioms Whiteout.PrivateAux.writeExt_at private_in tests.Whiteout.PrivateAux
#audit_axioms Whiteout.PrivateBoundary.checked_response private_in tests.Whiteout.PrivateBoundary
#audit_axioms Whiteout.PrivateBoundary.complete_packet private_in tests.Whiteout.PrivateBoundary
#audit_axioms Whiteout.PrivateBoundary.conditioned private_in tests.Whiteout.PrivateBoundary
#audit_axioms Whiteout.PrivateBoundary.release_law private_in tests.Whiteout.PrivateBoundary
#audit_axioms Whiteout.PrivateBoundary.returns private_in tests.Whiteout.PrivateBoundary
#audit_axioms Whiteout.PrivateBoundary.verified_privacy private_in tests.Whiteout.PrivateBoundary
#audit_axioms Whiteout.PrivateCompletion.completion private_in tests.Whiteout.PrivateCompletion
#audit_axioms Whiteout.PrivateCompletion.covers private_in tests.Whiteout.PrivateCompletion
#audit_axioms Whiteout.PrivateCompletion.replay_tables private_in tests.Whiteout.PrivateCompletion
#audit_axioms Whiteout.PrivateCompletion.stable private_in tests.Whiteout.PrivateCompletion
#audit_axioms Whiteout.PrivateFrame.bytesBlob_val private_in tests.Whiteout.PrivateFrame
#audit_axioms Whiteout.PrivateFrame.combine_val private_in tests.Whiteout.PrivateFrame
#audit_axioms Whiteout.PrivateFrame.main_val private_in tests.Whiteout.PrivateFrame
#audit_axioms Whiteout.PrivateFrame.outer_val private_in tests.Whiteout.PrivateFrame
#audit_axioms Whiteout.PrivateFrame.pad_val private_in tests.Whiteout.PrivateFrame
#audit_axioms Whiteout.PrivateFrame.reconstruct private_in tests.Whiteout.PrivateFrame
#audit_axioms Whiteout.PrivateFrame.recoverAux_val private_in tests.Whiteout.PrivateFrame
#audit_axioms Whiteout.PrivateFrame.toList_bytes private_in tests.Whiteout.PrivateFrame
#audit_axioms Whiteout.PrivateInput.authenticated private_in tests.Whiteout.PrivateInput
#audit_axioms Whiteout.PrivateInput.honest_tables private_in tests.Whiteout.PrivateInput
#audit_axioms Whiteout.PrivateInput.sealed private_in tests.Whiteout.PrivateInput
#audit_axioms Whiteout.PrivateLanes.ccs
#audit_axioms Whiteout.PrivateLanes.data
#audit_axioms Whiteout.PrivateLanes.known_zero private_in tests.Whiteout.RegisteredColumns
#audit_axioms Whiteout.PrivateLanes.lane
#audit_axioms Whiteout.PrivateLanes.noShift
#audit_axioms Whiteout.PrivateLaw.below private_in tests.Whiteout.PrivateLaw
#audit_axioms Whiteout.PrivateLaw.bijective private_in tests.Whiteout.PrivateLaw
#audit_axioms Whiteout.PrivateLaw.expand private_in tests.Whiteout.PrivateLaw
#audit_axioms Whiteout.PrivateLaw.hide_images private_in tests.Whiteout.PrivateLaw
#audit_axioms Whiteout.PrivateLaw.joint private_in tests.Whiteout.PrivateLaw
#audit_axioms Whiteout.PrivateLaw.late_iff private_in tests.Whiteout.PrivateLaw
#audit_axioms Whiteout.PrivateLaw.late_uniform private_in tests.Whiteout.PrivateLaw
#audit_axioms Whiteout.PrivateLaw.minimal private_in tests.Whiteout.PrivateLaw
#audit_axioms Whiteout.PrivateLaw.process private_in tests.Whiteout.PrivateLaw
#audit_axioms Whiteout.PrivateLaw.switch private_in tests.Whiteout.PrivateLaw
#audit_axioms Whiteout.PrivateLedger.accepted private_in tests.Whiteout.PrivateLedger
#audit_axioms Whiteout.PrivateLedger.image_cost private_in tests.Whiteout.PrivateLedger
#audit_axioms Whiteout.PrivateLedger.inner_cost private_in tests.Whiteout.PrivateLedger
#audit_axioms Whiteout.PrivateLedger.observed_three private_in tests.Whiteout.PrivateLedger
#audit_axioms Whiteout.PrivateLedger.packet_law private_in tests.Whiteout.PrivateLedger
#audit_axioms Whiteout.PrivateLedger.persistent private_in tests.Whiteout.PrivateLedger
#audit_axioms Whiteout.PrivateLedger.shared_history private_in tests.Whiteout.PrivateLedger
#audit_axioms Whiteout.PrivateLedger.two_sources private_in tests.Whiteout.PrivateLedger
#audit_axioms Whiteout.PrivateLedger.wrapper_mean private_in tests.Whiteout.PrivateLedger
#audit_axioms Whiteout.PrivateRing.affine_uniform private_in tests.Whiteout.PrivateRing
#audit_axioms Whiteout.PrivateRing.coeff_zeroRing private_in tests.Whiteout.PrivateRing
#audit_axioms Whiteout.PrivateRing.compiled_split private_in tests.Whiteout.PrivateRing
#audit_axioms Whiteout.PrivateRing.ct_zeroRing private_in tests.Whiteout.PrivateRing
#audit_axioms Whiteout.PrivateRing.e2_close private_in tests.Whiteout.PrivateRing
#audit_axioms Whiteout.PrivateRing.e2_uniform private_in tests.Whiteout.PrivateRing
#audit_axioms Whiteout.PrivateRing.remainder_ct private_in tests.Whiteout.PrivateRing
#audit_axioms Whiteout.PrivateRing.remainder_fixed private_in tests.Whiteout.PrivateRing
#audit_axioms Whiteout.PrivateRing.zeroRing_high private_in tests.Whiteout.PrivateRing
#audit_axioms Whiteout.PrivateSigma.columns_eq private_in tests.Whiteout.PrivateSigma
#audit_axioms Whiteout.PrivateSigma.count private_in tests.Whiteout.PrivateSigma
#audit_axioms Whiteout.PrivateSigma.degree_bound private_in tests.Whiteout.PrivateSigma
#audit_axioms Whiteout.PrivateSigma.high_eq_div private_in tests.Whiteout.PrivateSigma
#audit_axioms Whiteout.PrivateSigma.indexed private_in tests.Whiteout.PrivateSigma
#audit_axioms Whiteout.PrivateSigma.indices private_in tests.Whiteout.PrivateSigma
#audit_axioms Whiteout.PrivateSigma.lift_identity private_in tests.Whiteout.PrivateSigma
#audit_axioms Whiteout.PrivateSigma.padded_products private_in tests.Whiteout.PrivateSigma
#audit_axioms Whiteout.PrivateSigma.pair_values private_in tests.Whiteout.PrivateSigma
#audit_axioms Whiteout.PrivateSigma.rebuild_commit private_in tests.Whiteout.PrivateSigma
#audit_axioms Whiteout.PrivateSigma.rebuild_state private_in tests.Whiteout.PrivateSigma
#audit_axioms Whiteout.PrivateSigma.reduction private_in tests.Whiteout.PrivateSigma
#audit_axioms Whiteout.PrivateSigma.residual_zero private_in tests.Whiteout.PrivateSigma
#audit_axioms Whiteout.PrivateSigma.response_iff private_in tests.Whiteout.PrivateSigma
#audit_axioms Whiteout.PrivateSigma.response_pairs private_in tests.Whiteout.PrivateSigma
#audit_axioms Whiteout.PrivateSigma.response_term private_in tests.Whiteout.PrivateSigma
#audit_axioms Whiteout.PrivateTrial.hybrid_mean private_in tests.Whiteout.PrivateTrial
#audit_axioms Whiteout.PrivateTrial.mean_three private_in tests.Whiteout.PrivateTrial
#audit_axioms Whiteout.PrivateTrial.native_fresh private_in tests.Whiteout.PrivateTrial
#audit_axioms Whiteout.PrivateTrial.replace_laws private_in tests.Whiteout.PrivateTrial
#audit_axioms Whiteout.PrivateTrial.trial private_in tests.Whiteout.PrivateTrial
#audit_axioms Whiteout.PrivateTrial.uniform_cost private_in tests.Whiteout.PrivateTrial
#audit_axioms Whiteout.Residual.Affine.eval_addScaled
#audit_axioms Whiteout.Residual.Affine.eval_scale
#audit_axioms Whiteout.Residual.Affine.form_apply
#audit_axioms Whiteout.Residual.Affine.linear_apply
#audit_axioms Whiteout.Residual.ProductPair.form_apply
#audit_axioms Whiteout.Residual.ProductRow.form_apply
#audit_axioms Whiteout.Residual.affine_layout
#audit_axioms Whiteout.Residual.aggregate_apply
#audit_axioms Whiteout.Residual.auxiliary_iff
#audit_axioms Whiteout.Residual.batch_iff
#audit_axioms Whiteout.Residual.build_counts
#audit_axioms Whiteout.Residual.build_layout
#audit_axioms Whiteout.Residual.cancelled_bound
#audit_axioms Whiteout.Residual.cancelled_card
#audit_axioms Whiteout.Residual.cancelled_iff
#audit_axioms Whiteout.Residual.check_iff
#audit_axioms Whiteout.Residual.checked_iff
#audit_axioms Whiteout.Residual.eval_column
#audit_axioms Whiteout.Residual.eval_combine
#audit_axioms Whiteout.Residual.eval_constant
#audit_axioms Whiteout.Residual.eval_freshClaim
#audit_axioms Whiteout.Residual.eval_freshStep
#audit_axioms Whiteout.Residual.eval_jointClaim
#audit_axioms Whiteout.Residual.eval_laneTerms
#audit_axioms Whiteout.Residual.eval_mainClaim
#audit_axioms Whiteout.Residual.eval_mainStep
#audit_axioms Whiteout.Residual.eval_pair
#audit_axioms Whiteout.Residual.eval_powers
#audit_axioms Whiteout.Residual.eval_rounds
#audit_axioms Whiteout.Residual.eval_slot
#audit_axioms Whiteout.Residual.extend_get private_in tests.Whiteout.ResidualLabels
#audit_axioms Whiteout.Residual.forms_iff
#audit_axioms Whiteout.Residual.forms_length
#audit_axioms Whiteout.Residual.indices_accumulate private_in tests.Whiteout.ResidualShape
#audit_axioms Whiteout.Residual.indices_addScaled private_in tests.Whiteout.ResidualShape
#audit_axioms Whiteout.Residual.indices_freshClaim private_in tests.Whiteout.ResidualShape
#audit_axioms Whiteout.Residual.indices_jointClaim private_in tests.Whiteout.ResidualShape
#audit_axioms Whiteout.Residual.indices_powers private_in tests.Whiteout.ResidualShape
#audit_axioms Whiteout.Residual.indices_scale private_in tests.Whiteout.ResidualShape
#audit_axioms Whiteout.Residual.indices_slot private_in tests.Whiteout.ResidualShape
#audit_axioms Whiteout.Residual.interleaving_layout
#audit_axioms Whiteout.Residual.operand_shape
#audit_axioms Whiteout.Residual.ordered_layout private_in tests.Whiteout.ResidualShape
#audit_axioms Whiteout.Residual.ordered_rows
#audit_axioms Whiteout.Residual.powers_succ
#audit_axioms Whiteout.Residual.powers_zero
#audit_axioms Whiteout.Residual.required_iff private_in tests.Whiteout.ResidualLabels
#audit_axioms Whiteout.Residual.required_update private_in tests.Whiteout.ResidualLabels
#audit_axioms Whiteout.Residual.sum_apply private_in tests.Whiteout.ResidualForms
#audit_axioms Whiteout.Residual.vanish
#audit_axioms Whiteout.Residual.wasm_layout
#audit_axioms Whiteout.Retry.failure_partition
#audit_axioms Whiteout.Retry.failure_probability_le
#audit_axioms Whiteout.Retry.honest_failure_le
#audit_axioms Whiteout.Retry.returned_accepted
#audit_axioms Whiteout.Sampler.Stage.transport
#audit_axioms Whiteout.Sampler.adaptive_label
#audit_axioms Whiteout.Sampler.below_cross private_in tests.Whiteout.Sampler
#audit_axioms Whiteout.Sampler.below_next private_in tests.Whiteout.Sampler
#audit_axioms Whiteout.Sampler.crossing private_in tests.Whiteout.Sampler
#audit_axioms Whiteout.Sampler.dummy_correction
#audit_axioms Whiteout.Sampler.gaussian_moves
#audit_axioms Whiteout.Sampler.interlace
#audit_axioms Whiteout.Sampler.iterate_exact
#audit_axioms Whiteout.Sampler.on_success
#audit_axioms Whiteout.Sampler.preserve_run private_in tests.Whiteout.Labels
#audit_axioms Whiteout.Sampler.shifted private_in tests.Whiteout.Sampler
#audit_axioms Whiteout.Sampler.success_64
#audit_axioms Whiteout.Sampler.summable_below private_in tests.Whiteout.Sampler
#audit_axioms Whiteout.Sampler.uniform_label
#audit_axioms Whiteout.Scan.extraWeight private_in tests.Whiteout.Scan
#audit_axioms Whiteout.Scan.forward_eq private_in tests.Whiteout.Scan
#audit_axioms Whiteout.Scan.fromTensors_eq private_in tests.Whiteout.Scan
#audit_axioms Whiteout.Scan.kernel_dot private_in tests.Whiteout.Scan
#audit_axioms Whiteout.Scan.kernel_state private_in tests.Whiteout.Scan
#audit_axioms Whiteout.Scan.ringTerm_eq private_in tests.Whiteout.Scan
#audit_axioms Whiteout.Scan.rotate_adjoint private_in tests.Whiteout.Scan
#audit_axioms Whiteout.Scan.rotate_sum private_in tests.Whiteout.Scan
#audit_axioms Whiteout.Scan.scan_entry_eq private_in tests.Whiteout.Scan
#audit_axioms Whiteout.Scan.scan_eq private_in tests.Whiteout.Scan
#audit_axioms Whiteout.Scan.splitWeight private_in tests.Whiteout.Scan
#audit_axioms Whiteout.Scan.tile_prefix private_in tests.Whiteout.Scan
#audit_axioms Whiteout.Scan.tile_total private_in tests.Whiteout.Scan
#audit_axioms Whiteout.Scan.tiled_entry_eq private_in tests.Whiteout.Scan
#audit_axioms Whiteout.Scan.tiled_eq private_in tests.Whiteout.Scan
#audit_axioms Whiteout.SetupAux.block_eq private_in tests.Whiteout.SetupAux
#audit_axioms Whiteout.SetupAux.flat_add private_in tests.Whiteout.SetupAux
#audit_axioms Whiteout.SetupAux.flat_planes private_in tests.Whiteout.SetupAux
#audit_axioms Whiteout.SetupAux.flat_smul private_in tests.Whiteout.SetupAux
#audit_axioms Whiteout.SetupAux.keysAux_eq private_in tests.Whiteout.SetupAux
#audit_axioms Whiteout.SetupAux.placeChain_eq private_in tests.Whiteout.SetupAux
#audit_axioms Whiteout.SetupAux.place_eq private_in tests.Whiteout.SetupAux
#audit_axioms Whiteout.SetupAux.prefixRow_eq private_in tests.Whiteout.SetupAux
#audit_axioms Whiteout.SetupAux.realizes_aux private_in tests.Whiteout.SetupAux
#audit_axioms Whiteout.SetupAux.seven private_in tests.Whiteout.SetupAux
#audit_axioms Whiteout.SetupAux.sliceRow_eq private_in tests.Whiteout.SetupAux
#audit_axioms Whiteout.SetupAux.straight_eq private_in tests.Whiteout.SetupAux
#audit_axioms Whiteout.SetupChain.compute_iff private_in tests.Whiteout.SetupChain
#audit_axioms Whiteout.SetupChain.derive_iff private_in tests.Whiteout.SetupChain
#audit_axioms Whiteout.SetupExecution.concrete_key private_in tests.Whiteout.SetupExecution
#audit_axioms Whiteout.SetupExecution.registered_packet private_in tests.Whiteout.SetupExecution
#audit_axioms Whiteout.SetupExecution.registered_three private_in tests.Whiteout.SetupExecution
#audit_axioms Whiteout.SetupExecution.verify_iff private_in tests.Whiteout.SetupExecution
#audit_axioms Whiteout.SetupLayout.compression_width private_in tests.Whiteout.SetupLayout
#audit_axioms Whiteout.SetupLayout.geometry private_in tests.Whiteout.SetupLayout
#audit_axioms Whiteout.SetupLayout.shells private_in tests.Whiteout.SetupLayout
#audit_axioms Whiteout.SetupLayout.supports_iff private_in tests.Whiteout.SetupLayout
#audit_axioms Whiteout.SetupPacking.compression_eq private_in tests.Whiteout.SetupPacking
#audit_axioms Whiteout.SetupPacking.mle_factor private_in tests.Whiteout.SetupPacking
#audit_axioms Whiteout.SetupPacking.packing_eq private_in tests.Whiteout.SetupPacking
#audit_axioms Whiteout.SetupPacking.packing_size private_in tests.Whiteout.SetupPacking
#audit_axioms Whiteout.SetupPages.candidate_byte private_in tests.Whiteout.SetupPages
#audit_axioms Whiteout.SetupPages.collect_none private_in tests.Whiteout.SetupPages
#audit_axioms Whiteout.SetupPages.fillPage_eq private_in tests.Whiteout.SetupPages
#audit_axioms Whiteout.SetupPages.input_eq private_in tests.Whiteout.SetupPages
#audit_axioms Whiteout.SetupPages.load_get private_in tests.Whiteout.SetupPages
#audit_axioms Whiteout.SetupPages.load_iff private_in tests.Whiteout.SetupPages
#audit_axioms Whiteout.SetupPages.load_mono private_in tests.Whiteout.SetupPages
#audit_axioms Whiteout.SetupPages.load_none_iff private_in tests.Whiteout.SetupPages
#audit_axioms Whiteout.SetupPages.load_size private_in tests.Whiteout.SetupPages
#audit_axioms Whiteout.SetupPages.load_unique private_in tests.Whiteout.SetupPages
#audit_axioms Whiteout.SetupPages.masked_seed private_in tests.Whiteout.SetupPages
#audit_axioms Whiteout.SetupPages.page_get private_in tests.Whiteout.SetupPages
#audit_axioms Whiteout.SetupPages.seed_eq private_in tests.Whiteout.SetupPages
#audit_axioms Whiteout.SetupPages.sigma_seed private_in tests.Whiteout.SetupPages
#audit_axioms Whiteout.SetupProfile.lowered private_in tests.Whiteout.SetupProfile
#audit_axioms Whiteout.SetupProfile.prepare_iff private_in tests.Whiteout.SetupProfile
#audit_axioms Whiteout.SetupProfile.realizes private_in tests.Whiteout.SetupProfile
#audit_axioms Whiteout.SetupProfile.shared private_in tests.Whiteout.SetupProfile
#audit_axioms Whiteout.SetupProfile.stream_get private_in tests.Whiteout.SetupProfile
#audit_axioms Whiteout.SetupProfile.unique_table private_in tests.Whiteout.SetupProfile
#audit_axioms Whiteout.SetupRelation.direct_eq private_in tests.Whiteout.SetupRelation
#audit_axioms Whiteout.SetupRelation.mle_high private_in tests.Whiteout.SetupRelation
#audit_axioms Whiteout.SetupWeights.atAlpha_eq private_in tests.Whiteout.SetupWeights
#audit_axioms Whiteout.SetupWeights.evaluate_eq private_in tests.Whiteout.SetupWeights
#audit_axioms Whiteout.SetupZ.blind_eq private_in tests.Whiteout.SetupZ
#audit_axioms Whiteout.SetupZ.blind_eval private_in tests.Whiteout.SetupZ
#audit_axioms Whiteout.SetupZ.blinds_eq private_in tests.Whiteout.SetupZ
#audit_axioms Whiteout.SetupZ.carry private_in tests.Whiteout.SetupZ
#audit_axioms Whiteout.SetupZ.cells_eq private_in tests.Whiteout.SetupZ
#audit_axioms Whiteout.SetupZ.encoded_digit private_in tests.Whiteout.SetupZ
#audit_axioms Whiteout.SetupZ.entry_eq private_in tests.Whiteout.SetupZ
#audit_axioms Whiteout.SetupZ.gadget_eq private_in tests.Whiteout.SetupZ
#audit_axioms Whiteout.SetupZ.lane_digit private_in tests.Whiteout.SetupZ
#audit_axioms Whiteout.SetupZ.matrix_eq private_in tests.Whiteout.SetupZ
#audit_axioms Whiteout.SetupZ.rect_blind private_in tests.Whiteout.SetupZ
#audit_axioms Whiteout.SetupZ.rect_response private_in tests.Whiteout.SetupZ
#audit_axioms Whiteout.SetupZ.rectangle_eq private_in tests.Whiteout.SetupZ
#audit_axioms Whiteout.SetupZ.responses_eq private_in tests.Whiteout.SetupZ
#audit_axioms Whiteout.SetupZ.row_eq private_in tests.Whiteout.SetupZ
#audit_axioms Whiteout.SetupZ.straight_eq private_in tests.Whiteout.SetupZ
#audit_axioms Whiteout.SetupZ.subkey_mul private_in tests.Whiteout.SetupZ
#audit_axioms Whiteout.SetupZ.z_eq private_in tests.Whiteout.SetupZ
#audit_axioms Whiteout.Sigma.complete
#audit_axioms Whiteout.Sigma.expand
#audit_axioms Whiteout.Sigma.extract
#audit_axioms Whiteout.Sigma.leading
#audit_axioms Whiteout.Sigma.sampler_path
#audit_axioms Whiteout.Sigma.sampler_step
#audit_axioms Whiteout.Sigma.small
#audit_axioms Whiteout.Tensor.aux_sum private_in tests.Whiteout.LinearTensor
#audit_axioms Whiteout.Tensor.dense_eq private_in tests.Whiteout.LinearTensor
#audit_axioms Whiteout.Tensor.expand private_in tests.Whiteout.LinearTensor
#audit_axioms Whiteout.Tensor.restore private_in tests.Whiteout.LinearTensor
#audit_axioms Whiteout.Tensor.z_sum private_in tests.Whiteout.LinearTensor
#audit_axioms Whiteout.Transcript.Agree.shorten private_in tests.Whiteout.Transcript
#audit_axioms Whiteout.Transcript.batch_prefix private_in tests.Whiteout.Transcript
#audit_axioms Whiteout.Transcript.evaluation_independent
#audit_axioms Whiteout.Transcript.exhaustion_bound
#audit_axioms Whiteout.Transcript.exhausts_iff
#audit_axioms Whiteout.Transcript.fromSlots_causal
#audit_axioms Whiteout.Transcript.partition
#audit_axioms Whiteout.Transcript.points_prefix private_in tests.Whiteout.Transcript
#audit_axioms Whiteout.Transcript.replay_digest_size
#audit_axioms Whiteout.Transcript.sample_append
#audit_axioms Whiteout.Transcript.sample_exhausted
#audit_axioms Whiteout.Transcript.sample_iff
#audit_axioms Whiteout.Transcript.sample_xof_extend
#audit_axioms Whiteout.Transcript.union_le private_in tests.Whiteout.DrawBudget
#audit_axioms Whiteout.attempts_complete
#audit_axioms Whiteout.batch_path
#audit_axioms Whiteout.batch_recover
#audit_axioms Whiteout.clear_rows
#audit_axioms Whiteout.cleared_of_match
#audit_axioms Whiteout.complete
#audit_axioms Whiteout.decodeAux_pack
#audit_axioms Whiteout.decode_pack
#audit_axioms Whiteout.evaluate_fresh
#audit_axioms Whiteout.evaluate_main
#audit_axioms Whiteout.exact_iff
#audit_axioms Whiteout.exists_messages
#audit_axioms Whiteout.fold_steps
#audit_axioms Whiteout.follow
#audit_axioms Whiteout.followFresh
#audit_axioms Whiteout.followMain
#audit_axioms Whiteout.fresh_deg
#audit_axioms Whiteout.fresh_eval
#audit_axioms Whiteout.fresh_recover
#audit_axioms Whiteout.fresh_sum
#audit_axioms Whiteout.fresh_valid
#audit_axioms Whiteout.initial
#audit_axioms Whiteout.interleaving_sum
#audit_axioms Whiteout.joint_clear
#audit_axioms Whiteout.main_deg
#audit_axioms Whiteout.main_eval
#audit_axioms Whiteout.main_recover
#audit_axioms Whiteout.main_sum
#audit_axioms Whiteout.main_valid
#audit_axioms Whiteout.make_fresh
#audit_axioms Whiteout.make_main
#audit_axioms Whiteout.make_rounds
#audit_axioms Whiteout.make_source
#audit_axioms Whiteout.mle_zero_on
#audit_axioms Whiteout.named_sound
#audit_axioms Whiteout.pack_decode
#audit_axioms Whiteout.publicTable_run
#audit_axioms Whiteout.reach_collect
#audit_axioms Whiteout.registered_completeness
#audit_axioms Whiteout.registered_execution
#audit_axioms Whiteout.registered_layout
#audit_axioms Whiteout.registered_path
#audit_axioms Whiteout.replay_iff
#audit_axioms Whiteout.residual_aux
#audit_axioms Whiteout.rows_iff
#audit_axioms Whiteout.sound
#audit_axioms Whiteout.strip_degree
#audit_axioms Whiteout.terminal_columns
#audit_axioms Whiteout.terminal_truth
#audit_axioms Whiteout.valid_iff
#audit_axioms Whiteout.wasm_sum
