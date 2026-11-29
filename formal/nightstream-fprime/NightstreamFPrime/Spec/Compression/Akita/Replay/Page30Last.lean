import NightstreamFPrime.Spec.Compression.Akita.Replay.Page30
import NightstreamFPrime.Spec.Compression.Akita.Replay.Join30Terminal

/-! The last blocks of the terminal in the pages of the two rows of `key30.aks`, and the instance
`pages30` of `Paged` (Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23,
Section 10.3 and Appendix E.1; `docs/akita-work/w22/key30-plan.md`, phases P5 and P6;
`Replay/Page30.lean`, `Replay/Join30Terminal.lean`; `Replay/StageDigest.lean` and
`Replay/VerifierRun20.lean` have the forms for `key20.aks`).

- `verifierRun_digests30`: for an accepted proof of `layout30 r` and last blocks with `Last30`,
  the bytes that the terminal hashes for the two last blocks are queries of the verifier.
- `digestAt30_of_last`: for an accepted proof with `Last30`, the hash of the digest input of the
  last block of `t` is the digest in the state before the work of each stage `k ≥ 493`, and the
  hash of the digest input of the last block of `e` is the digest in the state before the work
  of each stage `k ≥ 586`.
- `pages30 E member` is the instance of `Paged` for the stage script `table30 r member`, with the
  pages `stagePage30` and the last blocks `Last30`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open Sponge (split answerOf spongeOf)

open Replayer

section Digests

variable {L B C S D : ℕ} (pub : Public) (proof : ByteArray)
  (fs : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32) {zMax rice : ℕ}
  {messages : Array Message} {rest : ℕ} {r : Key30.Row}

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]

/-- For an accepted proof of `layout30 r` and last blocks with `Last30`, the bytes that the
terminal hashes for the two last blocks are queries of the verifier, when the digest oracle takes
4128 bytes. -/
theorem verifierRun_digests30 (member : r ∈ Key30.rows)
    (layout : pub.layout = layout30 r zMax rice)
    (accepted : verifyProof (pub.withOracles fs hash) proof = .verdict .accept)
    (decoded : decode (pub.withOracles fs hash).sealed.ops proof = .ok (messages, rest))
    (fits : 4128 ≤ D) {tLast : ℕ → Rq Key20.terminal.innerDegree}
    {eLast : Rq Key20.terminal.innerDegree}
    (last : Last30 (E := E) (pub.withOracles fs hash).sealed proof messages tLast eLast) :
    Sum.inr (strOf (eInput eLast) ((size_eInput20 eLast).trans_le
        (Nat.le_trans (by decide) fits))) ∈ (verifierRun pub proof).trace fs hash ∧
      Sum.inr (strOf (tInput Key20.terminal tLast) ((size_tInput20 tLast).trans_le fits)) ∈
        (verifierRun pub proof).trace fs hash := by
  obtain ⟨-, scripted, -⟩ := replay_of_accepted pub proof fs hash accepted decoded
  rw [layout] at scripted
  obtain ⟨-, terminalAt, -⟩ := script30 member scripted
  obtain ⟨setup, eBlock, tBlock, z, expanded, decodedZ, found, eAsked, tAsked⟩ :=
    verifierRun_blocks pub proof fs hash accepted decoded terminalAt
  have power : 2 ^ Nat.log 2 Key20.terminal.innerDegree = Key20.terminal.innerDegree := by
    have six : Key20.terminal.innerDegree = 2 ^ 6 := by decide
    rw [six, Nat.log_pow (by norm_num)]
  have accepts := last.2.2.2
  unfold terminalStatementIn30 at accepts
  have full : full30 (pub.withOracles fs hash).sealed = setup :=
    congrArg (fun o : Option (Array Fq) => o.getD #[]) expanded
  have response : responseIn30 (pub.withOracles fs hash).sealed
      (terminalState30 (pub.withOracles fs hash).sealed proof messages) = z :=
    congrArg (fun o : Option (Array ℤ) => o.getD #[]) decodedZ
  rw [full, response] at accepts
  rw [layout] at found decodedZ eAsked tAsked
  obtain ⟨eSame, tSame⟩ := lastBlocks_unique Key20.terminal (E := E) (by decide) (by decide)
    power found decodedZ accepts.evaluation accepts.inner
  exact ⟨by rw [inr_strOf_congr eSame]; exact eAsked _,
    by rw [inr_strOf_congr tSame]; exact tAsked _⟩

end Digests

section Last

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row}

/-- For an accepted proof of `layout30 r` and last blocks with `Last30`, the hash of the digest
input of the last block of `t` is the digest in the state before the work of each stage
`k ≥ 493`, and the hash of the digest input of the last block of `e` is the digest in the state
before the work of each stage `k ≥ 586`. -/
theorem digestAt30_of_last (member : r ∈ Key30.rows) {pub : Public} {proof : ByteArray}
    {messages : Array Message} {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept)
    {tLast : ℕ → Rq Key20.terminal.innerDegree} {eLast : Rq Key20.terminal.innerDegree}
    (last : Last30 (E := E) pub proof messages tLast eLast) :
    (∀ k, 493 ≤ k → pub.digest (tInput Key20.terminal tLast) =
        (stageTable30 r).tDigestAt pub proof messages k) ∧
      ∀ k, 586 ≤ k → pub.digest (eInput eLast) =
        (stageTable30 r).eDigestAt pub proof messages k := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := by
    have scripted := verifyProof_scripted accepted
    rw [layout] at scripted
    rw [script_erase scripted, skeleton30]
  have top : (stageTable30 r).stageIndex pub 587 = pub.ops.size - 1 :=
    ite_eq_right (Nat.lt_irrefl _)
  have tEnd : (stageTable30 r).tDigestAt pub proof messages 587 =
      (terminalMessagesIn (terminalState30 pub proof messages) 7).tDigest :=
    congrArg (fun c => (terminalMessagesIn (stateBefore pub proof messages pub.ops c) 7).tDigest)
      top
  have eEnd : (stageTable30 r).eDigestAt pub proof messages 587 =
      (terminalMessagesIn (terminalState30 pub proof messages) 7).eDigest :=
    congrArg (fun c => (terminalMessagesIn (stateBefore pub proof messages pub.ops c) 7).eDigest)
      top
  have reach : ∀ k, (stageTable30 r).tDigestAt pub proof messages k =
        (stageTable30 r).tDigestAt pub proof messages (min k 587) ∧
      (stageTable30 r).eDigestAt pub proof messages k =
        (stageTable30 r).eDigestAt pub proof messages (min k 587) := fun k => by
    by_cases le : k ≤ 587
    · rw [Nat.min_eq_left le]
      exact ⟨rfl, rfl⟩
    · have here : (stageTable30 r).stageIndex pub k = pub.ops.size - 1 :=
        ite_eq_right (show ¬k < 587 by omega)
      have index : (stageTable30 r).stageIndex pub k = (stageTable30 r).stageIndex pub 587 :=
        here.trans top.symm
      rw [Nat.min_eq_right (by omega)]
      unfold Stages.tDigestAt Stages.eDigestAt
      rw [index]
      exact ⟨rfl, rfl⟩
  refine ⟨fun k late => ?_, fun k late => ?_⟩
  · have first : (stageTable30 r).tDigestAt pub proof messages (min k 587) =
        (stageTable30 r).tDigestAt pub proof messages 587 :=
      ((table30 r member).digest_late proof messages erased (Nat.min_le_right k 587)).1
        (show 493 ≤ min k 587 by omega)
    exact (rowsDigestOf_input Key30.terminal pub.digest tLast).symm.trans
      (last.2.1.trans (tEnd.symm.trans (first.symm.trans (reach k).1.symm)))
  · have first : (stageTable30 r).eDigestAt pub proof messages (min k 587) =
        (stageTable30 r).eDigestAt pub proof messages 587 :=
      ((table30 r member).digest_late proof messages erased (Nat.min_le_right k 587)).2
        (show 586 ≤ min k 587 by omega)
    exact (ringDigest_input pub.digest eLast).symm.trans
      (last.1.trans (eEnd.symm.trans (first.symm.trans (reach k).2.symm)))

variable (E)

/-- The fact `digests_asked` of `Paged` for the stage script `table30 r member` and the last
blocks `Last30`, in the form of the field. -/
theorem paged30_asked (member : r ∈ Key30.rows) {L B C S D : ℕ} (pub : Public)
    (proof : ByteArray) (fs : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32)
    {messages : Array Message} {rest : ℕ} (fit : (table30 r member).Fits pub.layout)
    (accepted : verifyProof (pub.withOracles fs hash) proof = .verdict .accept)
    (decoded : decode (pub.withOracles fs hash).sealed.ops proof = .ok (messages, rest))
    (fits : 4128 ≤ D) {tLast : ℕ → Rq Key20.terminal.innerDegree}
    {eLast : Rq Key20.terminal.innerDegree}
    (last : Last30 (E := E) (pub.withOracles fs hash).sealed proof messages tLast eLast) :
    Sum.inr (strOf (eInput eLast) ((size_eInput20 eLast).trans_le
        (Nat.le_trans (by decide) fits))) ∈ (verifierRun pub proof).trace fs hash ∧
      Sum.inr (strOf (tInput Key20.terminal tLast) ((size_tInput20 tLast).trans_le fits)) ∈
        (verifierRun pub proof).trace fs hash := by
  obtain ⟨zMax, rice, layout⟩ := fit
  exact verifierRun_digests30 pub proof fs hash member layout accepted decoded fits last

/-- The fact `digest_of_last` of `Paged` for the stage script `table30 r member` and the last
blocks `Last30`, in the form of the field. -/
theorem paged30_digest (member : r ∈ Key30.rows) {pub : Public} {proof : ByteArray}
    {messages : Array Message} (fit : (table30 r member).Fits pub.layout)
    (accepted : runProof pub proof = .verdict .accept)
    {tLast : ℕ → Rq Key20.terminal.innerDegree} {eLast : Rq Key20.terminal.innerDegree}
    (last : Last30 (E := E) pub proof messages tLast eLast) :
    (∀ k, (table30 r member).tFirst ≤ k → pub.digest (tInput Key20.terminal tLast) =
        (table30 r member).tDigestAt pub proof messages k) ∧
      ∀ k, (table30 r member).n - 1 ≤ k → pub.digest (eInput eLast) =
        (table30 r member).eDigestAt pub proof messages k := by
  obtain ⟨zMax, rice, layout⟩ := fit
  obtain ⟨early, late⟩ := digestAt30_of_last member layout accepted last
  exact ⟨fun k le => early k le, fun k le => late k le⟩

/-- The pages of the stage script of a row of `key30.aks`: the instance of `Paged` with the pages
`stagePage30` and the last blocks `Last30`. -/
noncomputable def pages30 (member : r ∈ Key30.rows) : Paged :=
  Paged.mk (table30 r member) (Key30.Wire r E) (stagePage30 (E := E) r)
    (fun tLast eLast => fun state => page30_reideal tLast eLast state)
    (fun tLast eLast => fun state => page30_withDigest tLast eLast state)
    (fun rows block => page30_congr rows block)
    (fun stage stage' tLast eLast total => address30_causal tLast eLast member stage stage' total)
    (fun erased => fun inside => fun long => fun decoded decoded' ran ran' => fun same =>
      address30_events member erased inside long decoded decoded' ran ran' same)
    (Last30 (E := E))
    (fun pub proof fs hash => fun fit accepted decoded fits => fun last =>
      paged30_asked E member pub proof fs hash fit accepted decoded fits last)
    (fun fit accepted => fun last => paged30_digest E member fit accepted last)

end Last

end NightstreamFPrime.Spec.Compression.Akita.Replay
