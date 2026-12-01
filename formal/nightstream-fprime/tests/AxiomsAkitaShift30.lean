import tests.AxiomAudit
import NightstreamFPrime.Spec.Compression.Akita.Key30Shift
import NightstreamFPrime.Spec.Compression.Akita.Replay.Join30Public
import NightstreamFPrime.Export.BoundedDepth.FinalKey30Join
import NightstreamFPrime.Claims.AkitaJoin30

/-! Axiom audits for the opening of `key30.aks` with the batching root at a later stage: the
transcript from a stage and the shift of the levels and of the verifier `offLinks`
(`Extract/Shift`), and the shift of `Key30.Tower.links`, the stage after the level 6 and
`Key30.Tower.Staged` of `Key30.noteTower` at a stage `s` (`Key30Shift`), and the opening of the
final verifier with the tower data of the byte verifier, its guard and the pointwise join with
the byte verifier (`Export/BoundedDepth/FinalKey30Join`, and the claim
`Claims.AkitaJoin30.key30_final_bytes_presents`), and the public input of the byte verifier from
a wire message and the restart of a transcript that presents the bytes (`Replay/Join30Public`). -/

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.Prefix.length_drop
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.Prefix.reply_drop
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.Prefix.wire_drop
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.Prefix.lt_of_reply
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.Prefix.moves_drop
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.Tier.finish_shift
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.challengeAt_drop
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.DecodesAt.shift
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.Tier.challenge_shift
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.Tier.Decodes.shift
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.Tier.Decodes.inside
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.Tier.game_shift
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.claimsRoot_weights_drop
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.RootLinked.shift
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.Tier.Offloaded.shift
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.Tier.Linked.shift
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.Tier.TraceLinked.shift
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.Terminal.Shifted.challenge
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.Terminal.Passed.shift
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.Terminal.Linked.shift
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.offBatch_shift
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.pinnedBatch_start
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.liftFold_start
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.tensoredFold_start
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.tensoredTrace_start
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.tensoredTraceSq_start
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.offLinks_shift
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Key30.Tower.tiers_shift
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Key30.Tower.finish_sixth_zero
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Key30.Tower.finish_sixth
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Key30.Tower.links_shift
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Key30.terminalOf_shifted
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Key30.noteTower_links_shift
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Key30.noteTower_staged
#audit_axioms NightstreamFPrime.Export.BoundedDepth.FinalKey30.root_eq
#audit_axioms NightstreamFPrime.Export.BoundedDepth.FinalKey30.joinTower_preprocessed
#audit_axioms NightstreamFPrime.Export.BoundedDepth.FinalKey30.joinTower_shared
#audit_axioms NightstreamFPrime.Export.BoundedDepth.FinalKey30.joinOpening_staged
#audit_axioms NightstreamFPrime.Export.BoundedDepth.FinalKey30.joinOpening_drawn
#audit_axioms NightstreamFPrime.Export.BoundedDepth.FinalKey30.joinGuard
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Ext.into_ofE
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.length_le64s
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.commitmentRows_wordBytes
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.pathRun_words
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.ofNote30_group
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.rootCommit30_ofNote30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.rootValue30_ofNote30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.rootPoint_ofNote30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.note30_ofNote30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.points_ofNote30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.values_ofNote30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.tower30_ofNote30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Prefix.take_graft
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Prefix.drop_graft
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Prefix.reply_agree
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Prefix.wire_agree
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Root.weights_agree
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Tier.Shows.agree
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.finishes30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.starts30_inside
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.presentsAt30_restart
#audit_axioms NightstreamFPrime.Export.BoundedDepth.FinalKey30.ran_of_take
#audit_axioms NightstreamFPrime.Export.BoundedDepth.FinalKey30.position_pure
#audit_axioms NightstreamFPrime.Export.BoundedDepth.FinalKey30.laid_of_ran
#audit_axioms NightstreamFPrime.Export.BoundedDepth.FinalKey30.row_of_ran
#audit_axioms NightstreamFPrime.Export.BoundedDepth.FinalKey30.final_bytes_presents
#audit_axioms NightstreamFPrime.Claims.AkitaJoin30.key30_final_bytes_presents
