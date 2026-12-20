import Fresh24SetupCommit
import W24SetupKeys

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 600000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay

noncomputable section

private theorem registeredPayload {T : Shape} {key : Key T} {a b : T.Payload} {x y : Table}
    {ref : Decommitment T} (ha : Batch.Registered key a x ref)
    (hb : Batch.Registered key b y ref) : a = b := by
  have unique {d n : ℕ} [NeZero d] {chain : Option ChainShape} {k : PathKey chain}
      {im : Fin n → Rq d} {digits : PathDigits chain} {u v : Payload d n chain}
      (hu : Rows chain k im digits u) (hv : Rows chain k im digits v) : u = v := by
    cases chain with
    | none => exact Eq.trans (Eq.symm hu) hv
    | some _ => exact hu.2.2.symm.trans hv.2.2
  exact unique ha.opens.rows hb.opens.rows

theorem prefixTable_flat {seed : ByteArray} {whole : Array Fq}
    (read : Replay.Setup.expand seed (2 ^ 20) = some whole) :
    prefixTable whole = flat (Pages.project whole) := by
  funext i
  rw [prefixTable, flat, Array.getD_eq_getD_getElem?]
  split
  · rfl
  · rename_i outside
    rw [Array.getElem?_eq_none (by rw [(Pages.expand_result read).size]; omega)]
    exact Fq.toZq_zero

attribute [local irreducible] verifierRows verifierRegistry Replay.Setup.expand Replay.Setup.sampleSeed

theorem pinnedReplay (passed : SeedCommit.checkRegistry = true) :
    ∃ s : Supply, Pages.replay Replay.Setup.sampleSeed = some s ∧ selectedPayload verifierRows = (reg s).1 := by
  obtain ⟨whole, matrix, input, found, checked⟩ := SeedCommit.registered passed
  change Replay.Setup.expand Replay.Setup.sampleSeed (2 ^ 20) = some whole at input
  have output : Pages.replay Replay.Setup.sampleSeed = some (Pages.project whole) := by
    rw [Pages.replay, input]; rfl
  refine ⟨_, output, ?_⟩
  let pub : Public := {
    layout := layout24 0 0, plan := #[], session := .empty, descriptor := .empty,
    groups := #[], slot := offloadSlot, setupRows := verifierRows, seed := Replay.Setup.sampleSeed }
  have h : FoldMatch (Pages.project whole) pub.sealed 1 := Pages.fold_match pub output 1
  have same : foldSetup pub.sealed 1 = matrix := by
    rw [foldSetup, sealedSetup pub rfl _ (by decide), found]; rfl
  have key := h.key_eq prefixShape (by decide)
  rw [same] at key
  rw [key, prefixTable_flat input] at checked
  exact registeredPayload checked (pinned (Pages.project whole))

theorem pinnedPayload (passed : SeedCommit.checkRegistry = true) {s : Supply}
    (output : Pages.replay Replay.Setup.sampleSeed = some s) :
    selectedPayload verifierRows = (reg s).1 := by
  obtain ⟨t, got, same⟩ := pinnedReplay passed
  exact Option.some.inj (got.symm.trans output) ▸ same

theorem pinnedKeys (passed : SeedCommit.checkRegistry = true) {source pub : Public}
    (selected : withPinnedPrefix source verifierRegistry offloadSlot = some pub)
    (proof : ByteArray) (messages : Array Message) (E : Type) [Field E] [Algebra Zq E] [Degree2 E] :
    ∃ s : Supply, Pages.replay pub.seed = some s ∧
      selectedPayload pub.sealed.setupRows = (reg s).1 ∧
      ReplayKeys s pub.sealed proof messages E ∧
      Batch.Registered ((firstStatementIn pub.sealed proof messages E).key 0)
        ((firstStatementIn pub.sealed proof messages E).payload 0) (flat s) (reg s).2 := by
  obtain ⟨seed, _, slot⟩ := withPinnedPrefix_fields selected
  obtain ⟨s, read, same⟩ := pinnedReplay passed
  have rows : pub.setupRows = verifierRows := Option.some.inj (slot.symm.trans offloadSlot_rows.1)
  have payload : selectedPayload pub.setupRows = (reg s).1 := (congrArg selectedPayload rows).trans same
  rw [← seed] at read
  exact ⟨s, read, payload, replayKeys s pub proof messages E read,
    firstRegistered_of_match s pub.sealed proof messages E (Pages.fold_match pub read 1) payload⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.pinnedKeys
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.prefixTable_flat
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.pinnedReplay
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.pinnedPayload

end

end ProtogaLattice.Akita.Fresh24.W24Link
