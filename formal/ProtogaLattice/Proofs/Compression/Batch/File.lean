import ProtogaLattice.Proofs.Compression.Batch.Packet

/-! # Acceptance of one complete sequence of bytes -/

namespace ProtogaLattice.RoK.Batch

open Profile
open scoped Classical
set_option maxRecDepth 4096
attribute [local irreducible] Packet.read Packet.pack Check verify Verify

variable {e k : ℕ}

namespace Packet

def header (k : ℕ) (file : List UInt8) := file.take (k*72)

def body (k : ℕ) (file : List UInt8) := read k (file.drop (k*72))

def encode (s : Request k) (out : Output k) := bytes s ++ pack out

theorem size (s : Request k) (out : Output k) :
    (encode s out).length = k*72 + bodySize k := by
  rw [encode,List.length_append,header_size,pack_size]

theorem front (s : Request k) (out : Output k) :
    header k (encode s out) = bytes s := by
  rw [header,encode,← header_size s,List.take_left]

theorem tail (s : Request k) (out : Output k) :
    (encode s out).drop (k*72) = pack out := by
  rw [encode,← header_size s,List.drop_left]

theorem unpack (s : Request k) (out : Output k) : body k (encode s out) = out := by
  rw [body,tail,read_pack]

end Packet

namespace Profile

open Packet

noncomputable section

variable (P : Profile e k) (M : Key) (O : Oracle k) (file : List UInt8)

def verifyFile : Option (Request k) :=
  let out := body k file
  (readHeader (header k file)).filter fun s =>
    decide (file.drop (k*72) = pack out ∧ P.Verify P.encoding M O s out)

theorem file_posted (s : Request k) :
    P.verifyFile M O file = some s ↔
      P.Posted M O (header k file) (body k file) s ∧
      file.drop (k*72) = pack (body k file) := by
  rw [verifyFile,Option.filter_eq_some_iff,decide_eq_true_eq]
  exact ⟨fun h => ⟨⟨h.1,h.2.2⟩,h.2.1⟩,fun h => ⟨h.1.1,h.2,h.1.2⟩⟩

theorem file_exact {file : List UInt8} {s : Request k} (ok : P.verifyFile M O file = some s) :
    file = encode s (body k file) ∧ file.length = k*72 + bodySize k := by
  obtain ⟨posted,h⟩ := (P.file_posted M O file s).mp ok
  have eq : file = encode s (body k file) := by
    rw [encode,← (P.posted_exact posted).1,← h,header,List.take_append_drop]
  exact ⟨eq,(congrArg List.length eq).trans (size s _)⟩

theorem file_iff (s : Request k) :
    P.verifyFile M O file = some s ↔
      ∃ out, file = encode s out ∧ P.Verify P.encoding M O s out := by
  constructor
  · intro ok
    exact ⟨_,(P.file_exact M O ok).1,((P.file_posted M O _ _).mp ok).1.2⟩
  · rintro ⟨out,rfl,ok⟩
    rw [file_posted,front,unpack,tail]
    exact ⟨(P.posted_iff M O out s).mpr ok,rfl⟩

theorem reject_encoded (s : Request k) (out : Output k) (steps : ∀ c, (s c).steps ≤ 64)
    (bad : ¬P.Verify P.encoding M O s out) :
    P.verifyFile M O (encode s out) = none := by
  cases h : P.verifyFile M O (encode s out) with
  | none => rfl
  | some t =>
    have post := ((P.file_posted M O _ _).mp h).1
    rw [front,unpack] at post
    have eq := Option.some.inj ((read_bytes s steps).symm.trans post.1)
    exact False.elim (bad (eq.symm ▸ post.2))

theorem wrong_size (ne : file.length ≠ k*72 + bodySize k) : P.verifyFile M O file = none := by
  cases h : P.verifyFile M O file with
  | none => rfl
  | some _ => exact False.elim (ne (P.file_exact M O h).2)

end
end Profile
end ProtogaLattice.RoK.Batch
