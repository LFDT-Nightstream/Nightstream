import ProtogaLattice.Implementation.Compression.Piecewise.CarryWire
import ProtogaLattice.Implementation.Compression.Piecewise.Inner

/-! # Decoding inner proofs with a terminal memory carry -/

namespace ProtogaLattice.Exec.IVC.CarryInner

open PieceWire PieceInner

def readClaim (q : ℕ) (skip : Skip) : Decoder (Claim q) := fun bs => do
  let (len, bs) ← readArray bs
  let (steps, bs) ← readU32 bs
  let (segments, bs) ← readU64 bs
  let (z0, bs) ← readDigest q bs
  let (zn, bs) ← readDigest q bs
  let (finalState, bs) ← readVec (readFq q) bs
  let (finalWords, bs) ← readFixed 42 (readFq q) bs
  let bs ← finishArray skip len 6 bs
  pure (⟨steps, segments, z0, zn, finalState, finalWords⟩, bs)

def readInnerRaw (q : ℕ) (skip : Skip) : Decoder (InnerProof q) := fun bs => do
  let (len, bs) ← readArray bs
  let (headers, bs) ← readVec (readHeader q skip) bs
  let (methods, bs) ← readVec (readFixed 8 readU32) bs
  let (runs, bs) ← readVec (readClaim q skip) bs
  let (joint, bs) ← readByteString bs
  let (standalone, bs) ← readVec readByteString bs
  let bs ← finishArray skip len 5 bs
  pure (⟨headers, methods, runs, joint, standalone⟩, bs)

/-- The run count and public boundary values are read from the corresponding wire fields. -/
theorem readClaim_fields (q : ℕ) (skip : Skip) (bs rest : Bytes) (c : Claim q)
    (h : readClaim q skip bs = some (c, rest)) :
    ∃ len b0 b1 b2 b3 b4 b5 b6,
      readArray bs = some (len, b0) ∧ readU32 b0 = some (c.steps, b1) ∧
      readU64 b1 = some (c.segments, b2) ∧ readDigest q b2 = some (c.z0, b3) ∧
      readDigest q b3 = some (c.zn, b4) ∧ readVec (readFq q) b4 = some (c.finalState, b5) ∧
      readFixed 42 (readFq q) b5 = some (c.finalWords, b6) ∧ finishArray skip len 6 b6 = some rest := by
  simp only [readClaim, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
    Option.some.injEq, Prod.mk.injEq] at h
  obtain ⟨⟨len, b0⟩, h0, ⟨_, b1⟩, h1, ⟨_, b2⟩, h2, ⟨_, b3⟩, h3, ⟨_, b4⟩, h4,
    ⟨_, b5⟩, h5, ⟨_, b6⟩, h6, _, h7, rfl, rfl⟩ := h
  exact ⟨len, b0, b1, b2, b3, b4, b5, b6, h0, h1, h2, h3, h4, h5, h6, h7⟩

/-- The returned proof fields are the fields consumed in their Rust wire order. -/
theorem readInnerRaw_fields (q : ℕ) (skip : Skip) (bs rest : Bytes) (p : InnerProof q)
    (h : readInnerRaw q skip bs = some (p, rest)) :
    ∃ len b0 b1 b2 b3 b4 b5,
      readArray bs = some (len, b0) ∧
      readVec (readHeader q skip) b0 = some (p.headers, b1) ∧
      readVec (readFixed 8 readU32) b1 = some (p.methods, b2) ∧
      readVec (readClaim q skip) b2 = some (p.runs, b3) ∧
      readByteString b3 = some (p.joint, b4) ∧
      readVec readByteString b4 = some (p.standalone, b5) ∧
      finishArray skip len 5 b5 = some rest := by
  simp only [readInnerRaw, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
    Option.some.injEq, Prod.mk.injEq] at h
  obtain ⟨⟨len, b0⟩, h0, ⟨_, b1⟩, h1, ⟨_, b2⟩, h2, ⟨_, b3⟩, h3, ⟨_, b4⟩, h4,
    ⟨_, b5⟩, h5, _, h6, rfl, rfl⟩ := h
  exact ⟨len, b0, b1, b2, b3, b4, b5, h0, h1, h2, h3, h4, h5, h6⟩

/-- The linked decoder accepts exactly two WASM headers and three logical run claims. -/
def readInner (q : ℕ) (skip : Skip) : Decoder (InnerProof q) := fun bs => do
  let (p, rest) ← readInnerRaw q skip bs
  if p.headers.length = 2 ∧ p.runs.length = 3 then some (p, rest) else none

theorem readInner_fields (q : ℕ) (skip : Skip) (bs rest : Bytes) (p : InnerProof q)
    (h : readInner q skip bs = some (p, rest)) :
    p.headers.length = 2 ∧ p.runs.length = 3 ∧ readInnerRaw q skip bs = some (p, rest) := by
  unfold readInner at h
  cases h0 : readInnerRaw q skip bs with
  | none => simp [h0] at h
  | some pair =>
    rcases pair with ⟨p', rest'⟩
    by_cases hc : p'.headers.length = 2 ∧ p'.runs.length = 3
    · simp [h0, hc] at h
      rcases h with ⟨rfl, rfl⟩
      exact ⟨hc.1, hc.2, rfl⟩
    · simp [h0, hc] at h

def codec {Meta : Type} (q : ℕ) (ledger : Decoder Meta) (skip : Skip) : Interfaces Meta (InnerProof q) :=
  proofInterfaces ledger (readInner q skip) skip

end ProtogaLattice.Exec.IVC.CarryInner
