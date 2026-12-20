import ProtogaLattice.Proofs.Compression.Batch.Security
import ProtogaLattice.Proofs.Compression.Transfer.Direct.ClaimSource

/-! # The registered 72-byte public statement for each affine lane -/

namespace ProtogaLattice.RoK.Batch.Profile

open Exec.IVC.Lane
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

variable {e k : ℕ} (P : Profile e k)

def readHeader (bs : List UInt8) : Option (Request k) :=
  ((ClaimSource.header k).decode bs).map fun x => ClaimSource.statement ∘ x

def words (s : Request k) (c : Fin k) : ClaimSource.Words :=
  (Fin.ofNat Params.v1Modulus (s c).steps,(s c).z0,(s c).zn)

def bytes (s : Request k) : List UInt8 := (ClaimSource.header k).encode (words s)

theorem header_size (s : Request k) : (bytes s).length = k*72 := ClaimSource.header_size _

theorem read_bytes (s : Request k) (limit : ∀ c, (s c).steps ≤ 64) :
    readHeader (bytes s) = some s := by
  have dec : (ClaimSource.header k).decode (bytes s) = some (words s) :=
    ((ClaimSource.header k).canonical _ _).mpr rfl
  rw [readHeader,dec,Option.map_some]
  congr 1
  funext c
  have small : (s c).steps < Params.v1Modulus :=
    (limit c).trans_lt (by decide)
  simp only [Function.comp_apply,ClaimSource.statement,words,Fin.val_ofNat,Nat.mod_eq_of_lt small]

theorem header_exact (bs : List UInt8) (s : Request k) (ok : readHeader bs = some s) :
    bs = bytes s := by
  obtain ⟨x,read,rfl⟩ := Option.map_eq_some_iff.mp ok
  have eq : words (ClaimSource.statement ∘ x) = x := by
    funext i
    simp only [words,Function.comp_apply,ClaimSource.statement,Fin.ofNat_eq_cast,
      Fin.cast_val_eq_self]
  unfold bytes
  rw [eq]
  exact (((ClaimSource.header k).canonical _ _).mp read).symm

def Posted (M : Key) (O : Oracle k) (bs : List UInt8) (out : Output k) (s : Request k) : Prop :=
  readHeader bs = some s ∧ P.Verify P.encoding M O s out

theorem posted_exact {M : Key} {O : Oracle k} {bs : List UInt8} {out : Output k}
    {s : Request k} (ok : P.Posted M O bs out s) :
    bs = bytes s ∧ bs.length = k*72 ∧
      s = P.statement (decode P.encoding out.1).statement := by
  have eq := header_exact bs s ok.1
  exact ⟨eq,eq ▸ header_size s,ok.2.1⟩

theorem posted_iff (M : Key) (O : Oracle k) (out : Output k) (s : Request k) :
    P.Posted M O (bytes s) out s ↔ P.Verify P.encoding M O s out := by
  refine ⟨And.right,fun ok => ⟨read_bytes s ?_,ok⟩⟩
  intro c
  rw [ok.1]
  exact ((decode P.encoding out.1).statement c).last.isLt

end ProtogaLattice.RoK.Batch.Profile
