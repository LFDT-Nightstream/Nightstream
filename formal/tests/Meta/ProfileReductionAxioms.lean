import ProtogaLattice
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheProbe
import tests.Meta.AxiomAudit

/-! # Axiom checks for security reductions and machine costs -/

#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AttackerCutoff.coverage
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AttackerCutoff.evidence_mean private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.Cutoff
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AttackerCutoff.mean_time private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.Cutoff
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.BitByteCall.load_input
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.BitByteCall.pack_with_input
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.BitByteCall.scan_with_coins
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleByteCache.decode_raw
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleByteCache.one private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ByteCache
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleByteCache.raw_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ByteCache
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleByteCache.search_cons private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ByteCache
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleByteCache.search_encoded
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleSolverCost.calls private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SolverCost
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleSolverCost.mean_length private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SolverCost
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleSolverCost.off_domain private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SolverCost
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleSolverCost.output private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SolverCost
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleSolverCost.same private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SolverCost
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleSolverCost.separation
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleSolverCost.sum_allowance private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SolverCost
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleSolverCost.written
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleTape.derived_tape
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleTape.finite_distinct private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.DistinctTape
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerBytePlanes.compile_nodes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerBytePlanes.extend_update private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.BytePlanes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerBytePlanes.machine_run
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerBytePlanes.peek_bank private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.BytePlanes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerBytePlanes.pop_bank private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.BytePlanes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerBytePlanes.push_bank private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.BytePlanes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerBytePlanes.read_digit private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.BytePlanes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerBytePlanes.run
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerBytePlanes.scan_loop private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.BytePlanes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerBytePlanes.scanned_cons private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.BytePlanes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerBytePlanes.step
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerBytePlanes.sweep_all
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerBytePlanes.sweep_nodes private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.BytePlanes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerBytePlanes.written_cons private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.BytePlanes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerInput.initializes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerInput.load
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerInput.load_bits private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.Input
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerInput.load_nodes private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.Input
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerInput.load_reset private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.Input
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerInput.push_nodes private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.Input
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerInput.push_symbol private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.Input
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerInput.push_word private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.Input
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerInput.reverse_bits private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.Input
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerInput.reverse_nodes private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.Input
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerBytePlanes.setResult
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerBytePlanes.setScratch
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeccakMachine.shake_address
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleAddress.boundTest_eval
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleAddress.compareWord_eval private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Address
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleAddress.correct private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Address
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleAddress.equalBytes_eval
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleAddress.equalBytes_nodes private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Address
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleAddress.flags private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Address
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleAddress.guard_bound private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Address
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleAddress.input_length private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Address
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleAddress.sizes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleAnswerClock.budgeted
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleAnswerClock.combine private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.AnswerClock
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleAnswerClock.preserves
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleAnswerClock.totalLength private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.AnswerClock
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleAnswerClock.transfer
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleBasisHardness.deployed
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleBasisHardness.uniform_limit
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleBoundedSolver.deployed
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleBoundedSolver.worst_case
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheFresh.collect private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheFresh
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheFresh.consume private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheFresh
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheFresh.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheFresh.finish private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheFresh
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheFresh.restore private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheFresh
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheFresh.run
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheLookup.addrPart private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheLookup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheLookup.addrWidth private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheLookup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheLookup.branchRun private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheLookup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheLookup.byteMachine private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheLookup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheLookup.each private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheLookup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheLookup.emit private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheLookup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheLookup.entryWidth
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheLookup.foldValue private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheLookup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheLookup.lookup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheLookup.rawPart private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheLookup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheLookup.rawWidth
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheLookup.retained
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheLookup.scan private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheLookup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheLookup.size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheLookup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheLookup.statePart private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheLookup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheLookup.stateWidth private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheLookup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheLookup.storedPart private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheLookup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheLookup.tagCorrect private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheLookup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheProbe.advance private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheProbe
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheProbe.budget private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheProbe
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheProbe.correct private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheProbe
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheProbe.recordWidth private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheProbe
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheProbe.size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheProbe
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheProbe.width private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheProbe
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheRead.adaptive
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheRead.addrWidth private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheRead
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheRead.answer private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheRead
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheRead.choice private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheRead
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheRead.flagFirst private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheRead
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheRead.insertChoice private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheRead
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheRead.issue private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheRead
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheRead.machine_read
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheRead.miss private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheRead
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheRead.modeled
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheRead.removeRaw private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheRead
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheRead.rotate private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheRead
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheRead.writeRecord private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheRead
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCanonical.bounded_outcomes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCanonical.control_bound
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCanonical.decoded
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCanonical.decoded_costed
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCanonical.decoded_outcomes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCanonical.execute
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCanonical.initial_exec private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Canonical
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCanonical.injective private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Canonical
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCanonical.layout private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Canonical
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCanonical.leave private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Canonical
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCanonical.observations private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Canonical
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCanonical.run_prefix private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Canonical
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCanonical.symbols private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Canonical
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.carry_end private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Center
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.centered_step private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Center
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.chosen private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Center
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.coefficient
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.drain_spec private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Center
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.polynomial
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.polynomial_resources
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.program_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Center
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.resources
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.scan_spec private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Center
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.sign private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Center
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.slice_cons private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Center
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.stream_control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.stream_run
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.stream_word private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Center
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.sub_digit private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Center
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.updIn private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Center
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.updOut private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Center
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.updSaved private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Center
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.word_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Center
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter.word_step private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Center
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCleanReturn.decoded
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleClock.decoded
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleClock.decoded_resources
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleClock.loss
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleClock.loss_resources
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCoinBytes.block_lists private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CoinBytes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCoinBytes.decoded_bits
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCoinBytes.digit private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CoinBytes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCoinBytes.seed_bits
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCoinBytes.split_lists private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CoinBytes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCoinBytes.stream_bits private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CoinBytes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCoinBytes.tape_bits
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCoinBytes.word_bits private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CoinBytes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCoinLoader.collect private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CoinLoader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCoinLoader.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCoinLoader.framed
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCoinLoader.load
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCoinLoader.put private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CoinLoader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCoinLoader.restore private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CoinLoader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCoinLoader.timed
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleDispatch.branch private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Dispatch
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleDispatch.timed
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleDriver.charged
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleDriver.decoded
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleDriver.finite_tape
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleExecution.decoded
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleExecution.decoded_costed
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleExecution.end_port private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Execution
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleExecution.invalid_request private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Execution
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleExecution.observe
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleExecution.query
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleExecution.returned private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Execution
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleExecution.start_port private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Execution
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleInputLoader.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleInputLoader.finish private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.InputLoader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleInputLoader.load
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleInputLoader.resources
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleInputLoader.symbols private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.InputLoader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleInputLoader.tapeCfg private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.InputLoader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleInvocation.admitted
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleInvocation.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleInvocation.entry private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Invocation
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleInvocation.invoke
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleInvocation.matrix_ready_memory
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleInvocation.reverseInput private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Invocation
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleInvocation.writeInput private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Invocation
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleJointSetup.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleJointSetup.cross private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.JointSetup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleJointSetup.decoded
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleJointSetup.left_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.JointSetup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleJointSetup.load
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleJointSetup.right_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.JointSetup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleJointSetup.updateLeft private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.JointSetup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleJointSetup.updateRight private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.JointSetup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleLinkedReply.adaptive
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleLinkedReply.adaptive_with_capacity
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleLinkedReply.finite_tape
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleLinkedReply.one_request
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleLinkedReply.reply_eq private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.LinkedReply
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleLinkedReply.request_cost private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.LinkedReply
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleLinkedReply.same_capacity private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.LinkedReply
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleLoadedRun.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleLoadedRun.inj private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.LoadedRun
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleLoadedRun.installed
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleLoadedRun.prepEq private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.LoadedRun
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleLoadedRun.run
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleLoadedRun.symbols private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.LoadedRun
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleLoadedRun.zeroOutside private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.LoadedRun
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMagnitude.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMagnitude.drain private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Magnitude
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMagnitude.field
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMagnitude.finish private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Magnitude
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMagnitude.fixed private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Magnitude
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMagnitude.index
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMagnitude.resources
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMagnitude.run private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Magnitude
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMagnitude.scan private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Magnitude
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMagnitude.signed_abs private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Magnitude
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMagnitude.value_bits private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Magnitude
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMagnitude.value_padded
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixLoader.timed
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader.advance_bytes private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader.advance_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader.at0 private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader.at1 private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader.at2 private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader.entry private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader.finish private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader.pick private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader.put0 private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader.put1 private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader.put2 private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader.read_bytes private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader.restore_back private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader.restore_result private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader.restore_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader.skip private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader.state_count private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader.timed
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader.undo private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader.visit private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReply.load_matrix private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReply
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReply.prepare private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReply
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReply.raw_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReply
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReply.respond private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReply
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReply.timed
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixTape.cell_reply
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixTape.cell_size
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixTape.column_size
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixTape.drop_block private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixTape
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixTape.size
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterCall.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterCall.embedded_eq private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterCall.liftOrdinary private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterCall.matrixOracle
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterCall.matrixOrdinary
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterCall.oracleStep
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterCall.ordinary
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterCall.outer_config private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterCall.stackLayout private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterCall.symbols private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterOutput.admitted
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterOutput.aux private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterOutput
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterOutput.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterOutput.exportRun
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterOutput.fromRawRun
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterOutput.headroom private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterOutput
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterOutput.output_length private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterOutput
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterOutput.restore private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterOutput
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterOutput.scan private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterOutput
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterOutput.src private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterOutput
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterOutput.top private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterOutput
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterRun.admitted
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterRun.execute
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterStep.before_zero private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterStep
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterStep.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterStep.ordinary
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterStep.ordinary_prefix
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterStep.readAll private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterStep
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterStep.resources
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterStep.updatedBefore_update private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterStep
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterStep.writeAll private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterStep
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterStep.writeOne private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterStep
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOutput.admits
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOutput.alphabet private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Output
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOutput.budgeted_loss
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOutput.certificate
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOutput.decodes private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Output
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOutput.payload_iff
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperAnswer.fairTape_mass
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperAnswer.normalize private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperAnswer
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperAnswer.oracle_eq
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperAnswer.reduction
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperAnswer.success
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.QueryHandoff.drain private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.QueryHandoff.putDest private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.QueryHandoff.putRev private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.QueryHandoff.putRight private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.QueryHandoff.scan private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.QueryHandoff.transfer
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.ReplyHandoff.clear private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.ReplyHandoff.install private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.ReplyHandoff.putAnswer private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.ReplyHandoff.putLeft private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.ReplyHandoff.putRight private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.ReplyHandoff.reverseAnswer private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.SolverCoins.collect private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.SolverCoins.frame private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.SolverCoins.prepare
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.SolverCoins.putPool private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.SolverCoins.putRev private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.SolverCoins.putSolver private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.admitted
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.admitted_for
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.collectCoins private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.finishStep private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.handoff
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.padding private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.putCoins private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.putIn private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.putRev private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.putTape private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.resources
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.resources_for
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.route private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.sendCoins private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.sendMatrix private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.solver
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.string_admitted
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.terminal private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.topCoin private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.topIn private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.topRev private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall.topTape private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryCell.coefficient
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryCell.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryCell.digits private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.QueryCell
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryCell.pad_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.QueryCell
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryCell.pad_spec private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.QueryCell
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryCell.resources
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryCell.skip_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.QueryCell
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryCell.skip_spec private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.QueryCell
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryDispatch.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryDispatch.prepare
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryMatrix.adapter_control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryMatrix.adapter_resources
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryMatrix.adapter_run
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryMatrix.forward private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.QueryMatrix
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryMatrix.header private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.QueryMatrix
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryMatrix.index_bound private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.QueryMatrix
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryMatrix.indexed_control private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.QueryMatrix
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryMatrix.indexed_reads private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.QueryMatrix
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryMatrix.padding private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.QueryMatrix
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryMatrix.resources
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRawMachine.chunks private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.RawMachine
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRawMachine.length
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRawMachine.output_length
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReductionMachine.admitted
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReductionMachine.deadline private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReductionMachine
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReductionMachine.physical_success
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReductionMachine.reduction
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReply.fill_map private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Reply
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReply.read_encoded private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Reply
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReply.value private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Reply
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyGate.budget private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyGate
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyGate.correct private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyGate
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyGate.count_eval private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyGate
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyGate.size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyGate
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyGate.wire private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyGate
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyGate.word_eval private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyGate
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyMachine.coeff_blocks private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyMachine
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyMachine.coeff_tape private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyMachine
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyMachine.feasible_reply
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyMachine.output private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyMachine
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyMachine.pool_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyMachine
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyMachine.prepare private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyMachine
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyMachine.raw_blocks private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyMachine
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyMachine.raw_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyMachine
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyMachine.raw_tape private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyMachine
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyScan.empty private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyScan
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyScan.fill_empty private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyScan
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyStack.clearSlots private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyStack
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyStack.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyStack.discard private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyStack
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyStack.drain private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyStack
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyStack.output
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyStack.scan private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyStack
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyStep.choose_cost private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyStep
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyStep.choose_eval private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyStep
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyStep.raw_part private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyStep
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyStep.select_list private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyStep
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyStep.size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyStep
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyStep.tag_correct private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyStep
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyStep.tag_cost private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyStep
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyStep.tagged_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyStep
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyStep.use_eval private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyStep
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyWord.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyWord.drain private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyWord
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyWord.finish_spec private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyWord
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyWord.output
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyWord.padding private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyWord
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyWord.rejected private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyWord
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyWord.resources
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyWord.scan private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyWord
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyWord.solver_cost
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyWord.solver_cost_for
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRequest.atIO private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Request
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRequest.check_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Request
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRequest.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRequest.driver
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRequest.header private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Request
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRequest.invalid private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Request
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRequest.prepend_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Request
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRequest.putIO private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Request
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRequest.putSeed private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Request
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRequest.putTmp private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Request
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRequest.routed
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRequest.seed_run private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Request
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRequest.serve
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRequest.trace
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRequest.valid private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Request
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleResume.alphabet_eq private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Resume
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleResume.cast_stack private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Resume
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleResume.control_bound
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleResume.dispatch
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleResume.programmed
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleResume.read_slot private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Resume
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleResume.reindex_cfg private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Resume
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleResume.reindex_step private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Resume
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleResume.resume
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleResume.seeded_resume
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleResume.shared_port
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleResume.solver_config
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleResume.stack_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Resume
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleResume.update_byte private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Resume
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleResume.write_slot private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Resume
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRow.append_row
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRow.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRow.drain private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Row
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRow.finish private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Row
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRow.one private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Row
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRow.prepend_spec private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Row
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRow.program_control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRow.read_spec private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Row
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRow.resources
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRow.row
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRow.rows private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Row
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRow.sizes private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Row
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRunMean.admitted
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRunMean.expected
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRunMean.first private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.RunMean
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRunMean.length_pool
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRunMean.mean
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRunMean.move_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.RunMean
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRunMean.path_bound
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRunMean.pool_cons private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.RunMean
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRunMean.raw_expected
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRunMean.split_rawCoins
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRunMean.sum_blocks private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.RunMean
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeedSetup.back private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SeedSetup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeedSetup.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeedSetup.decoded
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeedSetup.embedded_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SeedSetup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeedSetup.octet private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SeedSetup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeedSetup.putDst private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SeedSetup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeedSetup.putSrc private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SeedSetup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeedSetup.putTmp private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SeedSetup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeedSetup.read_bits private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SeedSetup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeedSetup.read_bytes private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SeedSetup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeedSetup.seed_step private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SeedSetup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeedSetup.statement_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SeedSetup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeedSetup.top_shift private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SeedSetup
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeededReduction.deployed_reports
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeededReduction.deployed_transfer
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeededReduction.limited private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SeededReduction
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeededReduction.report_of_solution
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeededReduction.represents_seededRun
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeededReduction.transfer
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSetupTape.backward private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SetupTape
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSetupTape.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSetupTape.decoded
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSetupTape.forward private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SetupTape
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSetupTape.load
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSetupTape.move_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SetupTape
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSetupTape.restore_size private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SetupTape
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSetupTape.setInput private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SetupTape
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSetupTape.setResult private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SetupTape
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSetupTape.setScratch private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SetupTape
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeLoader.collect private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.TapeLoader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeLoader.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeLoader.groupSize private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.TapeLoader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeLoader.group_aux private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.TapeLoader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeLoader.load
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeLoader.load_pool
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeLoader.putRaw private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.TapeLoader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeLoader.putScratch private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.TapeLoader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeLoader.readInput private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.TapeLoader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeLoader.resources
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeLoader.restoreInput private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.TapeLoader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeLoader.separate private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.TapeLoader
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeReturn.admittedReturn
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeReturn.clear private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.TapeReturn
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeReturn.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeReturn.execute
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeReturn.install private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.TapeReturn
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeReturn.putAnswer private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.TapeReturn
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeReturn.putLeft private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.TapeReturn
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeReturn.putRight private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.TapeReturn
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeReturn.reverseAnswer private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.TapeReturn
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeReturn.roundTrip
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeReturn.topAnswer private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.TapeReturn
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeReturn.topLeft private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.TapeReturn
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeReturn.topRight private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.TapeReturn
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeReturn.updateRight private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.TapeReturn
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleUniformCall.admitted
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleUniformCall.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleUniformCall.finiteAlphabet private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.UniformCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleUniformCall.matrixCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleUniformCall.output
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleUniformCall.ready_memory
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleUniformCall.restore private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.UniformCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleUniformCall.reverseOutput private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.UniformCall
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleUniformCall.start_input
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorOutput.control private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.VectorOutput
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorOutput.preservation
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorOutput.projection
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorOutput.rejected
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorOutput.returned
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorOutput.vector_read private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.VectorOutput
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter.alphabet private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.VectorWriter
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter.body private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.VectorWriter
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter.center private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.VectorWriter
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter.enterSize private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.VectorWriter
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter.enter_spec private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.VectorWriter
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter.frame_control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter.framed
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter.from_certificate
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter.headerSize private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.VectorWriter
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter.iterate private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.VectorWriter
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter.midLength private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.VectorWriter
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter.next private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.VectorWriter
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter.prepend_spec private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.VectorWriter
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter.putIn private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.VectorWriter
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter.putIndex private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.VectorWriter
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter.putOut private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.VectorWriter
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter.report
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter.resources
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter.solver
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthBase.addTick private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthBase
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthBase.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthBase.group private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthBase
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthBase.groupSize private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthBase
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthBase.group_start private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthBase
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthBase.load
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthBase.putInput private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthBase
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthBase.putSaved private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthBase
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthBase.restore private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthBase
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthBase.unary private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthBase
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthBase.words private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthBase
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthLoader.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthLoader.load
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthLoader.resources
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthPower.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthPower.copyBase private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthPower
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthPower.fillRun private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthPower
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthPower.fillSize private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthPower
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthPower.load
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthPower.loopTime_bound
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthPower.multiply private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthPower
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthPower.power private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthPower
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthPower.restoreBase private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthPower
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthPower.transfer private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthPower
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthSymbols.control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthSymbols.load
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthSymbols.read private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthSymbols
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthSymbols.step private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthSymbols
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthSymbols.unpack_pack private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthSymbols
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthSymbols.upd private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthSymbols
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWitness.average private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Witness
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWitness.coefficients_eq
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWitness.paper_success
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWitness.probability
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWitness.read_iff
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWitness.reduction
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWitness.uniform_reduction
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWitness.uniform_success
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWitnessWriter.canonical
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWitnessWriter.emit_bits private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WitnessWriter
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWitnessWriter.table_run private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WitnessWriter
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWitnessWriter.word_run private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WitnessWriter
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWitnessWriter.writes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.SeededKeyEntry.address_padding
#audit_axioms ProtogaLattice.Params.ModuleSISWire.bounded_records private_in ProtogaLattice.Spec.Security.ModuleSIS.Wire
#audit_axioms ProtogaLattice.Params.ModuleSISWire.complete_prefix
#audit_axioms ProtogaLattice.Params.ModuleSISWire.digits_records private_in ProtogaLattice.Spec.Security.ModuleSIS.Read
#audit_axioms ProtogaLattice.Params.ModuleSISWire.indexed_exact
#audit_axioms ProtogaLattice.Params.ModuleSISWire.indexed_length
#audit_axioms ProtogaLattice.Params.ModuleSISWire.int_tail private_in ProtogaLattice.Spec.Security.ModuleSIS.Read
#audit_axioms ProtogaLattice.Params.ModuleSISWire.integer_exact
#audit_axioms ProtogaLattice.Params.ModuleSISWire.integer_length
#audit_axioms ProtogaLattice.Params.ModuleSISWire.log_mem_playStacks
#audit_axioms ProtogaLattice.Params.ModuleSISWire.matrixReply_at
#audit_axioms ProtogaLattice.Params.ModuleSISWire.matrix_length
#audit_axioms ProtogaLattice.Params.ModuleSISWire.matrix_tail
#audit_axioms ProtogaLattice.Params.ModuleSISWire.nat_tail private_in ProtogaLattice.Spec.Security.ModuleSIS.Read
#audit_axioms ProtogaLattice.Params.ModuleSISWire.natural_exact
#audit_axioms ProtogaLattice.Params.ModuleSISWire.natural_length
#audit_axioms ProtogaLattice.Params.ModuleSISWire.read_width
#audit_axioms ProtogaLattice.Params.ModuleSISWire.records_length
#audit_axioms ProtogaLattice.Params.ModuleSISWire.reply_width
#audit_axioms ProtogaLattice.Params.ModuleSISWire.residue_tail private_in ProtogaLattice.Spec.Security.ModuleSIS.Read
#audit_axioms ProtogaLattice.Params.ModuleSISWire.row_tail private_in ProtogaLattice.Spec.Security.ModuleSIS.Read
#audit_axioms ProtogaLattice.Params.ModuleSISWire.slots_append
#audit_axioms ProtogaLattice.Params.ModuleSISWire.table_tail private_in ProtogaLattice.Spec.Security.ModuleSIS.Read
#audit_axioms ProtogaLattice.Params.ModuleSISWire.tapeSuccess_mono
#audit_axioms ProtogaLattice.Params.ModuleSISWire.witness_exact
#audit_axioms ProtogaLattice.Params.ModuleSISWire.witness_length
#audit_axioms ProtogaLattice.Params.ModuleSISWire.witness_tail private_in ProtogaLattice.Spec.Security.ModuleSIS.Read
#audit_axioms ProtogaLattice.Protocols.IVC.BytePipeline.RetainByteRecords.collect private_in ProtogaLattice.Implementation.Machines.Bytecode.RetainByteRecords
#audit_axioms ProtogaLattice.Protocols.IVC.BytePipeline.RetainByteRecords.control
#audit_axioms ProtogaLattice.Protocols.IVC.BytePipeline.RetainByteRecords.duplicate_run private_in ProtogaLattice.Implementation.Machines.Bytecode.RetainByteRecords
#audit_axioms ProtogaLattice.Protocols.IVC.BytePipeline.RetainByteRecords.restore private_in ProtogaLattice.Implementation.Machines.Bytecode.RetainByteRecords
#audit_axioms ProtogaLattice.Protocols.IVC.BytePipeline.RetainByteRecords.run
#audit_axioms ProtogaLattice.Protocols.IVC.ByteReplyCall.control
#audit_axioms ProtogaLattice.Protocols.IVC.ByteReplyCall.finish private_in ProtogaLattice.Implementation.Machines.Bytecode.ByteReplyCall
#audit_axioms ProtogaLattice.Protocols.IVC.ByteReplyCall.handoff private_in ProtogaLattice.Implementation.Machines.Bytecode.ByteReplyCall
#audit_axioms ProtogaLattice.Protocols.IVC.ByteReplyCall.putHeader private_in ProtogaLattice.Implementation.Machines.Bytecode.ByteReplyCall
#audit_axioms ProtogaLattice.Protocols.IVC.ByteReplyCall.putIO private_in ProtogaLattice.Implementation.Machines.Bytecode.ByteReplyCall
#audit_axioms ProtogaLattice.Protocols.IVC.ByteReplyCall.putLeft private_in ProtogaLattice.Implementation.Machines.Bytecode.ByteReplyCall
#audit_axioms ProtogaLattice.Protocols.IVC.ByteReplyCall.putRight private_in ProtogaLattice.Implementation.Machines.Bytecode.ByteReplyCall
#audit_axioms ProtogaLattice.Protocols.IVC.ByteReplyCall.putTmp private_in ProtogaLattice.Implementation.Machines.Bytecode.ByteReplyCall
#audit_axioms ProtogaLattice.Protocols.IVC.ByteReplyCall.run
#audit_axioms ProtogaLattice.Protocols.IVC.ByteReplyCall.save private_in ProtogaLattice.Implementation.Machines.Bytecode.ByteReplyCall
#audit_axioms ProtogaLattice.Protocols.IVC.ByteReplyCall.start private_in ProtogaLattice.Implementation.Machines.Bytecode.ByteReplyCall
#audit_axioms ProtogaLattice.Protocols.IVC.ClockedOutput.admits
#audit_axioms ProtogaLattice.Protocols.IVC.ClockedOutput.agrees
#audit_axioms ProtogaLattice.Protocols.IVC.OutputCleanup.control_bound
#audit_axioms ProtogaLattice.Protocols.IVC.OutputCleanup.finish private_in ProtogaLattice.Implementation.Machines.Bytecode.OutputCleanup
#audit_axioms ProtogaLattice.Protocols.IVC.OutputCleanup.growth private_in ProtogaLattice.Implementation.Machines.Bytecode.OutputCleanup
#audit_axioms ProtogaLattice.Protocols.IVC.OutputCleanup.initial_volume private_in ProtogaLattice.Implementation.Machines.Bytecode.OutputCleanup
#audit_axioms ProtogaLattice.Protocols.IVC.OutputCleanup.maxPushes_le
#audit_axioms ProtogaLattice.Protocols.IVC.OutputCleanup.output_length
#audit_axioms ProtogaLattice.Protocols.IVC.OutputCleanup.remove_one private_in ProtogaLattice.Implementation.Machines.Bytecode.OutputCleanup
#audit_axioms ProtogaLattice.Protocols.IVC.OutputCleanup.run_growth private_in ProtogaLattice.Implementation.Machines.Bytecode.OutputCleanup
#audit_axioms ProtogaLattice.Protocols.IVC.OutputCleanup.scan private_in ProtogaLattice.Implementation.Machines.Bytecode.OutputCleanup
#audit_axioms ProtogaLattice.Protocols.IVC.OutputCleanup.volume_update private_in ProtogaLattice.Implementation.Machines.Bytecode.OutputCleanup
#audit_axioms ProtogaLattice.Protocols.IVC.OutputStatus.clean_output
#audit_axioms ProtogaLattice.Protocols.IVC.OutputStatus.control
#audit_axioms ProtogaLattice.Protocols.IVC.PhysicalTapeSequence.finiteAlphabet
#audit_axioms ProtogaLattice.Protocols.IVC.TransitionClock.accepted_iff
#audit_axioms ProtogaLattice.Protocols.IVC.TransitionClock.agrees
#audit_axioms ProtogaLattice.Protocols.IVC.TransitionClock.clocked
#audit_axioms ProtogaLattice.Protocols.IVC.TransitionClock.control
#audit_axioms ProtogaLattice.Protocols.IVC.TransitionClock.control_bound
#audit_axioms ProtogaLattice.Protocols.IVC.TransitionClock.runFor_path
#audit_axioms ProtogaLattice.Protocols.IVC.TransitionClock.simulate private_in ProtogaLattice.Implementation.Machines.Bytecode.TransitionClock
#audit_axioms ProtogaLattice.Protocols.IVC.TypedSubroutine.Call.config_on
#audit_axioms ProtogaLattice.Protocols.IVC.TypedSubroutine.Call.emptyMemory_outside
#audit_axioms ProtogaLattice.Protocols.IVC.TypedSubroutine.Call.nodes_code
#audit_axioms ProtogaLattice.Protocols.IVC.TypedSubroutine.Call.reindex_cfg
#audit_axioms ProtogaLattice.Protocols.IVC.TypedSubroutine.Call.run_reindexed
#audit_axioms ProtogaLattice.Protocols.IVC.TypedSubroutine.nodes_cast
#audit_axioms ProtogaLattice.Protocols.IVC.TypedSubroutine.nodes_eq
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.average_kernel private_in ProtogaLattice.Proofs.Security.ModuleSIS.Uniform.ConstantColumn.Existence
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.box_card
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.box_mem
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.chain_box_counts
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.chain_joint_count
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.chain_many_directions
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.chain_minor_zero_iff
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.chain_uniform_existence
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.chain_uniform_miss
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.covariance private_in ProtogaLattice.Proofs.Security.ModuleSIS.Uniform.ConstantColumn.Existence
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.directions_cover
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.hasWitness_of_hit private_in ProtogaLattice.Proofs.Security.ModuleSIS.Uniform.ConstantColumn.Existence
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.mean_hit private_in ProtogaLattice.Proofs.Security.ModuleSIS.Uniform.ConstantColumn.Existence
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.mean_joint private_in ProtogaLattice.Proofs.Security.ModuleSIS.Uniform.ConstantColumn.Existence
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.minor_zero_iff
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.miss_moment
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.multiple_of_vanishing_minors
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.neg_primitive
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.pair_surjective
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.primitive_chain_lines
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.primitive_count
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.single_surjective private_in ProtogaLattice.Proofs.Security.ModuleSIS.Uniform.ConstantColumn.Existence
#audit_axioms ProtogaLattice.Relations.ConstantColumnSIS.small_multiple
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerOutput.distinguishes
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerOutput.projection
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerOutput.setBank private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.Output
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerOutput.flush_run
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerOutput.collect_run
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerOutput.export_run
#audit_axioms ProtogaLattice.Claims.KeyOracle.attacker_output
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver.after_run private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.Driver
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver.execute
#audit_axioms ProtogaLattice.Claims.KeyOracle.attacker_driver
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver.agree
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver.profile
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver.deployed_profile
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver.seeded_bound
#audit_axioms ProtogaLattice.Claims.KeyOracle.admitted_seeded_bound
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver.solver_control
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver.profile_control
#audit_axioms ProtogaLattice.Claims.KeyOracle.attacker_driver_control
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AttackerCutoff.replacement_loss
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver.bounded_loss
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver.profile_advantage
#audit_axioms ProtogaLattice.Claims.KeyOracle.profile_msis_advantage
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleWordSolver.deployed_average
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver.fixed_report
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver.add_error private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.IdealMatrix
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver.raw_report
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver.pure_run
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver.ideal_success
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver.gap_bounds
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver.profile_from_gap
#audit_axioms ProtogaLattice.Claims.KeyOracle.compiled_shake_gap
#audit_axioms ProtogaLattice.Claims.KeyOracle.profile_from_compiled_shake_gap
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver.gap_from_profile
#audit_axioms ProtogaLattice.Claims.KeyOracle.compiled_gap_from_profile
#audit_axioms ProtogaLattice.Protocols.IVC.PrefixOutput.push_nodes private_in ProtogaLattice.Implementation.Machines.Bytecode.PrefixOutput
#audit_axioms ProtogaLattice.Protocols.IVC.PrefixOutput.finish private_in ProtogaLattice.Implementation.Machines.Bytecode.PrefixOutput
#audit_axioms ProtogaLattice.Protocols.IVC.PrefixOutput.control
#audit_axioms ProtogaLattice.Protocols.IVC.PrefixOutput.outputs
#audit_axioms ProtogaLattice.Protocols.IVC.PrefixOutput.admits
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedMSIS.fixed_frame
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedMSIS.frame_append private_in ProtogaLattice.Proofs.History.Recovery.FrameSeededWitness
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedMSIS.frame_length private_in ProtogaLattice.Proofs.History.Recovery.FrameSeededWitness
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedMSIS.primitive_bound
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver.eligible_at_zero private_in ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.IdealMatrix
#audit_axioms ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver.fixed_report_exact
#audit_axioms ProtogaLattice.Claims.KeyOracle.fixed_report_uniform
#audit_axioms ProtogaLattice.Claims.PrimitiveSecurity.msis_fixed_frame
#audit_axioms ProtogaLattice.Claims.PrimitiveSecurity.framed_msis_converse
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeededWork.transfer
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedMSIS.add_frame private_in ProtogaLattice.Proofs.History.Recovery.FrameSeededWitness
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedMSIS.framed_work
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedMSIS.primitive_work
#audit_axioms ProtogaLattice.Claims.PrimitiveSecurity.msis_framed_work
#audit_axioms ProtogaLattice.Claims.PrimitiveSecurity.msis_primitive_work
#audit_axioms ProtogaLattice.Protocols.IVC.binary_output_length_le
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.seeded_solution_length
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.seeded_work_floor
#audit_axioms ProtogaLattice.Claims.PrimitiveSecurity.msis_work_output_floor
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.output_work_floor
#audit_axioms ProtogaLattice.Exec.IVC.Kind14OutputBudget.encoded_length
#audit_axioms ProtogaLattice.Exec.IVC.Kind14OutputBudget.argument_length private_in ProtogaLattice.Proofs.History.Recovery.OutputBudget
#audit_axioms ProtogaLattice.Exec.IVC.Kind14OutputBudget.false_file_length
#audit_axioms ProtogaLattice.Exec.IVC.Kind14OutputBudget.work_floor
#audit_axioms ProtogaLattice.Claims.ClearFile.false_file_work_floor
#audit_axioms ProtogaLattice.Exec.IVC.Kind14OutputBudget.accepted_length
#audit_axioms ProtogaLattice.Exec.IVC.Kind14RawWork.length_eq
#audit_axioms ProtogaLattice.Exec.IVC.Kind14RawWork.work_floor
#audit_axioms ProtogaLattice.Claims.ClearFile.raw_file_work_floor
#audit_axioms ProtogaLattice.Exec.IVC.Kind14RawSubmission.work_transfer
#audit_axioms ProtogaLattice.Claims.ClearFile.raw_submission_work
#audit_axioms ProtogaLattice.Exec.IVC.Kind14RetryProgram.accumulator_calls
#audit_axioms ProtogaLattice.Exec.IVC.Kind14RetryProgram.message_calls
#audit_axioms ProtogaLattice.Exec.IVC.Kind14RetryProgram.collision_calls
#audit_axioms ProtogaLattice.Exec.IVC.Kind14RetryProgram.report_calls
#audit_axioms ProtogaLattice.Exec.IVC.Kind14RetryProgram.run_calls
#audit_axioms ProtogaLattice.Exec.IVC.Kind14RetryProgram.key_calls
#audit_axioms ProtogaLattice.Exec.IVC.Kind14RetryProgram.seeded_calls
#audit_axioms ProtogaLattice.Exec.IVC.Kind14CheckedRetries.mean_calls
#audit_axioms ProtogaLattice.Exec.IVC.Kind14CheckedRetries.recover_calls
#audit_axioms ProtogaLattice.Exec.IVC.Kind14CheckedRetries.mean_recover_calls
#audit_axioms ProtogaLattice.Exec.IVC.Kind14CheckedRetries.calls
#audit_axioms ProtogaLattice.Claims.ClearFile.repeated_first_retry_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointCheckedStage.calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointCheckedHistory.calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointCheckedHistory.run_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointCheckedFiles.evidence_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointCheckedFiles.calls
#audit_axioms ProtogaLattice.Claims.ClearFile.checked_history_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointCheckedFiles.false_file_by_length
#audit_axioms ProtogaLattice.Claims.ClearFile.checked_history_false_file_by_length
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointCheckedSeeded.calls
#audit_axioms ProtogaLattice.Claims.ClearFile.checked_seeded_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointPrimitiveReports.calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointPrimitiveReports.fields_length private_in ProtogaLattice.Proofs.History.Checkpoint.Replay.PrimitiveReports
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointPrimitiveReports.accumulator_control
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSavedOpening.drive_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSavedOpening.calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointPrefixProducer.calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointPrefixDescent.child_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointPrefixDescent.path_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSavedSite.guard_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSavedSite.calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSavedLine.input_calls_le_row
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSavedLine.tryAt_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSavedPair.logged_cost private_in ProtogaLattice.Proofs.History.Checkpoint.Replay.Saved.Pair
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSavedPair.pair_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSavedPrediction.select_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSavedPrediction.record_cost private_in ProtogaLattice.Proofs.History.Checkpoint.Replay.Saved.Prediction
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSavedPrediction.game_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointFailedPrediction.cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSavedRetry.fixed_witness_cost
#audit_axioms ProtogaLattice.Claims.ClearFile.failed_predecessor_retry_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointPrefixOpening.reporter_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRestartLoss.calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRestartChain.calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRestartReporter.calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRestartReporter.program_calls
#audit_axioms ProtogaLattice.Claims.ClearFile.restart_reporter_total_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointFixedAcceptance.bucket_size private_in ProtogaLattice.Proofs.History.Checkpoint.Replay.FixedAcceptance
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointFixedAcceptance.required_queries
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointFixedAcceptance.producer_queries
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointResidualBuckets.program_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointResidualBuckets.mean_calls
#audit_axioms ProtogaLattice.Claims.ClearFile.ideal_catalogue_queries
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRepeatedAddress.firstRead_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRepeatedAddress.checkpoint_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRepeatedFork.resume_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointPairOracle.first_stopped_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRepeatedCoverage.report_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRepeatedCoverage.scan_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointScanRate.game_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointShiftedRate.charge_budget
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRawEmulate.relabel_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRawEmulate.setup_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRawEmulate.replace_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRawEmulate.clean_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRawEmulate.gate_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRawEmulate.checked_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRawEmulate.scanFile_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRawEmulate.failure_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointStackingRetry.Sumcheck.loss_work
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSigmaRetry.loss_work
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointStackingRetry.loss_work
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointZeroRound.loss_work
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointParentGate.calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointGatedRetry.loss_work
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSavedRoot.calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointTargetCollision.program_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointTargetCheck.experiment_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointTargetFold.experiment_calls
#audit_axioms ProtogaLattice.Claims.ClearFile.full_file_replay_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointOriginalInitial.locate_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointTerminalStatement.check_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointFirstSumcheck.matchedPacket_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointFinalEvidence.withFoldCheck_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointFinalEvidence.reportFrom_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSelectionLaw.two_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointOriginalChallenge.select_length
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointOriginalFoldTrace.calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRoundOrder.six_length
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSetupFold.deployed_calls
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleBitFixing.answers_eq private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.BitFixing
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleBitFixing.fixed_hit_le
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleBitFixing.literal_size
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleBitFixing.loaded_matrix
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleBitFixing.mixture_success
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleBitFixing.off_seed private_in ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.BitFixing
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleWordSolver.preseed_success
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointComputeTrace.final_trace_length
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointDigestPreset.digest_size
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointDigestPreset.trace_size private_in ProtogaLattice.Proofs.History.Checkpoint.Replay.Digest.Preset
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointDigestProjection.width private_in ProtogaLattice.Proofs.History.Checkpoint.Replay.Digest.Projection
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointFinalEvidence.report_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointFirstSumcheck.proposal_walk_count private_in ProtogaLattice.Proofs.History.Checkpoint.Replay.FirstSumcheck
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointOriginalChallenge.select_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointOriginalInitial.select_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointOriginalInitial.select_length
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointOriginalSite.length_known private_in ProtogaLattice.Proofs.History.Checkpoint.Replay.Original.Site
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointOriginalUnread.suffix_calls private_in ProtogaLattice.Proofs.History.Checkpoint.Replay.Original.Unread
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointOriginalVerifier.calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointOriginalVerifier.inspect_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointOriginalVerifier.state_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointParentReturnRate.test_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointParentTarget.start_count private_in ProtogaLattice.Proofs.History.Checkpoint.Replay.Parent.Target
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointPresetRetry.located_cost
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRoundOrder.commitment_words_length
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRoundOrder.size private_in ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Order
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointRoundOrder.width private_in ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Target
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSavedRoot.withReport_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSetupAddress.width private_in ProtogaLattice.Proofs.History.Checkpoint.Replay.Setup.Address
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSetupFold.bytes_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSetupFold.check_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSetupFold.experiment_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSetupFold.lift_length private_in ProtogaLattice.Proofs.History.Checkpoint.Replay.Setup.Fold
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSetupFold.log_length private_in ProtogaLattice.Proofs.History.Checkpoint.Replay.Setup.Fold
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSetupProjection.ordered_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointSetupProjection.root_count private_in ProtogaLattice.Proofs.History.Checkpoint.Replay.Setup.Projection
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointTargetCheck.bits_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointTargetCheck.check_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointTargetCheck.compare_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointTargetCheck.digest_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointTargetCollision.calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointTargetFold.bytes_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointTargetFold.calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointTargetFold.check_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointTerminalStatement.stage_calls
#audit_axioms ProtogaLattice.Exec.IVC.CheckpointVerifiedRows.loss_work
#audit_axioms ProtogaLattice.RoK.OrderedReplies.count private_in ProtogaLattice.Proofs.Security.Oracle.OrderedReplies
