import ProtogaLattice.Implementation.Compression.Akita.Root.ReplayedRoot
import ProtogaLattice.Implementation.Compression.Akita.Fold.Response
import ProtogaLattice.Proofs.Compression.Akita.Matrix.SparseGroup

/-!
# Standard Akita verification through the root's three sparse fold challenges

At the end of `fold/challenges.rs::derive_multi_group_stage1_challenges`, the next
verifier operation receives the decoded challenges in group order, the remaining proof,
and the Keccak state and squeeze cursor after the inverse group.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaFoldChallengeVerifier

open CompressedArgument AkitaRootVerifier CompressedTranscript AkitaRootSponge CompressedProfile

structure Decoded (r : Root) where
  response : AkitaFoldResponse.Response
  groups : AkitaFoldResponse.GroupDraw
  key : Fin key30.geometry.blocks → AkitaSparseGroup.Challenge
  witness : Fin r.profiles.1.geometry.blocks → AkitaSparseGroup.Challenge
  inverse : Fin r.profiles.2.geometry.blocks → AkitaSparseGroup.Challenge

def decode (r : Root) (d : Draw) : Option (Decoded r) := do
  let response ← AkitaFoldResponse.replay d
  let g := AkitaFoldResponse.groups r.profiles.1 r.profiles.2 response
  let key ← AkitaSparseGroup.decode key30.geometry.blocks (g.messages 0)
  let witness ← AkitaSparseGroup.decode r.profiles.1.geometry.blocks (g.messages 1)
  let inverse ← AkitaSparseGroup.decode r.profiles.2.geometry.blocks (g.messages 2)
  return ⟨response,g,key,witness,inverse⟩

attribute [local irreducible] AkitaFoldResponse.replay AkitaFoldResponse.groups AkitaSparseGroup.decode

theorem decode_iff (r : Root) (d : Draw) (c : Decoded r) : decode r d = some c ↔
    AkitaFoldResponse.replay d = some c.response ∧
    AkitaFoldResponse.groups r.profiles.1 r.profiles.2 c.response = c.groups ∧
    AkitaSparseGroup.decode key30.geometry.blocks (c.groups.messages 0) = some c.key ∧
    AkitaSparseGroup.decode r.profiles.1.geometry.blocks (c.groups.messages 1) = some c.witness ∧
    AkitaSparseGroup.decode r.profiles.2.geometry.blocks (c.groups.messages 2) = some c.inverse := by
  rcases c with ⟨response,g,key,witness,inverse⟩
  dsimp only
  constructor
  · intro ok
    obtain ⟨a,ha,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨b,hb,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨c,hc,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨i,hi,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases ok
    exact ⟨ha,rfl,hb,hc,hi⟩
  · rintro ⟨hr,rfl,hk,hw,hi⟩
    simp only [decode,hr,Option.bind_eq_bind,Option.bind_some,hk,hw,hi,pure]

abbrev RemainingVerifier := Key → (ℕ × ℕ) → Bytes → (r : Root) → Draw → Decoded r → Bool

def check (remaining : RemainingVerifier) : AkitaReplayedRoot.RemainingVerifier := fun key row session r d =>
  (decode r d).any (remaining key row session r d)

theorem check_iff (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (r : Root) (d : Draw) : check remaining key row session r d = true ↔
      ∃ c, decode r d = some c ∧ remaining key row session r d c = true := by
  cases h : decode r d <;> simp [check,h]

theorem accepted (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) :
    verify (AkitaReplayedRoot.checkDraw (check remaining)) key row session req proof = true ↔
      (req 0).commitment = key.commitment.2.val ∧ ∃ (r : Root) (d : Draw) (c : Decoded r),
        read row req proof = some r ∧ AkitaReplayedRoot.draw row session r = some d ∧
        r.tail = nonceBytes d.nonce ++ d.remaining ∧ decode r d = some c ∧
        remaining key row session r d c = true := by
  rw [AkitaReplayedRoot.accepted]
  apply and_congr_right
  intro _
  constructor
  · rintro ⟨r,d,parsed,drawn,tail,pass⟩
    obtain ⟨c,decoded,ok⟩ := (check_iff ..).mp pass
    exact ⟨r,d,c,parsed,drawn,tail,decoded,ok⟩
  · rintro ⟨r,d,c,parsed,drawn,tail,decoded,ok⟩
    exact ⟨r,d,parsed,drawn,tail,(check_iff ..).mpr ⟨c,decoded,ok⟩⟩

/-- For the selected row, the shared payload and three canonical nonces account for the
entire consumed proof prefix. The group messages come from the sponge at their pinned widths. -/
theorem checkpoint (row : ℕ × ℕ) (session : Bytes) (req : Fin 3 → OpeningRequest) (proof : Bytes)
    (r : Root) (d : Draw) (c : Decoded r) (parsed : read row req proof = some r)
    (drawn : AkitaReplayedRoot.draw row session r = some d) (decoded : decode r d = some c) :
    let l := AkitaFoldResponse.layout r.profiles.1 r.profiles.2
    (row,l) ∈ AkitaFoldResponse.layouts ∧
    proof = coefficients.encode r.payload ++ (nonceBytes d.nonce ++
      (AkitaFoldResponseNonce.leb 3 c.response.responseNonce.val ++
        (AkitaFoldResponseNonce.leb 3 c.response.workNonce.val ++ c.response.remaining))) ∧
    AkitaFoldResponse.passes c.response.state = true ∧
    (c.groups.messages 0).length = l.keyBytes ∧ (c.groups.messages 1).length = l.witnessBytes ∧
    (c.groups.messages 2).length = l.inverseBytes ∧ c.groups.continuation.offset.val = l.finalOffset := by
  obtain ⟨selected,_,prefixBytes⟩ := (AkitaRootVerifier.read_iff ..).mp parsed
  obtain ⟨desc,_,replayed⟩ := Option.bind_eq_some_iff.mp drawn
  obtain ⟨hr,groups,_⟩ := (decode_iff ..).mp decoded
  obtain ⟨_,nonces,_,pass⟩ := (AkitaFoldResponse.replay_iff ..).mp hr
  have cursor := replay_nonce _ desc _ _ d replayed
  rw [prefixBytes,cursor,nonces,← groups]
  exact ⟨AkitaFoldResponse.selected_layout _ _ _ selected,rfl,pass,
    AkitaFoldResponse.group_lengths _ _ _ 0, AkitaFoldResponse.group_lengths _ _ _ 1,
    AkitaFoldResponse.group_lengths _ _ _ 2, AkitaFoldResponse.group_cursor ..⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaFoldChallengeVerifier
