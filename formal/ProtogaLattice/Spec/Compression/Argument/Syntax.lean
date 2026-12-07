import ProtogaLattice.Implementation.Compression.Argument.Codec
import ProtogaLattice.Spec.Compression.Run.Statement

/-!
# The complete kind-15 aggregate argument syntax

`CompressedFinalProof::from_bytes` reads 25 rounds of nine extension elements per v1 run
(`freshDegree_v1`), then five named families of 64 elements per claim in `claimList` order.
The two counted sum-checks have four and three coefficients per round. The two commitment
blobs pass the supplied commitment predicate. The final opening blob is opaque at this layer.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument

open LaneAccCodec CompressedPrefix

abbrev E := Fq2 Params.v1Modulus 2
abbrev Chunk (n : ℕ) := Fin n → E
abbrev Rounds (n : ℕ) := (count : Field) × (Fin count.val → Chunk n)
abbrev CommitmentBlob (valid : Bytes → Bool) := {x : Blob // valid x.2.val = true}

structure Argument {k : ℕ} (steps : Fin k → ℕ) (valid : Bytes → Bool) where
  fresh : Fin k → Fin 25 → Chunk 9
  named : Fin (claimCount steps) → Fin 5 → Chunk 64
  witnessCommitment : CommitmentBlob valid
  inverseCommitment : CommitmentBlob valid
  rounds : Rounds 4
  witnessValue : E
  inverseValues : Chunk 4
  keyPart : E
  keyRounds : Rounds 3
  keyValue : E
  opening : Blob

def Codec.transport {α β : Type} (c : Codec α) (e : α ≃ β) : Codec β where
  encode x := c.encode (e.symm x)
  read bs := (c.read bs).map fun (v,t) => (e v,t)
  canonical bs x tail := by
    constructor
    · intro h
      obtain ⟨⟨a,t⟩,ha,h⟩ := Option.map_eq_some_iff.mp h
      cases h
      simpa only [Equiv.symm_apply_apply] using (c.canonical ..).mp ha
    · intro h
      rw [(c.canonical ..).mpr h]
      simp only [Option.map_some,Equiv.apply_symm_apply]

def element : Fixed E := extWord (by decide)

def roundList (width : ℕ) : Codec (Rounds width) :=
  counted fun n => (element.vector width).vector n.val

def argumentCodec {k : ℕ} (steps : Fin k → ℕ) (valid : Bytes → Bool) : Codec (Argument steps valid) :=
  let fresh := fixed (((element.vector 9).vector 25).vector k)
  let named := fixed (((element.vector 64).vector 5).vector (claimCount steps))
  let fields := fresh.pair <| named.pair <| (commitment valid).pair <| (commitment valid).pair <|
    (roundList 4).pair <| (fixed element).pair <| (fixed (element.vector 4)).pair <| (fixed element).pair <|
    (roundList 3).pair <| (fixed element).pair blob
  fields.transport {
    toFun := fun ⟨f,n,w,v,r,y,i,p,kr,ky,o⟩ => ⟨f,n,w,v,r,y,i,p,kr,ky,o⟩
    invFun := fun a => ⟨a.fresh,a.named,a.witnessCommitment,a.inverseCommitment,a.rounds,
      a.witnessValue,a.inverseValues,a.keyPart,a.keyRounds,a.keyValue,a.opening⟩
    left_inv := fun _ => rfl
    right_inv := fun _ => rfl }

/-- Decoding one complete suffix checks canonical field words, each declared length and the
end of input, and applies the supplied commitment predicate to both blobs. Its successful encoding is unique. -/
theorem canonical {k : ℕ} (steps : Fin k → ℕ) (valid : Bytes → Bool) (bs : Bytes) (a : Argument steps valid) :
    (argumentCodec steps valid).exact bs = some a ↔ bs = (argumentCodec steps valid).encode a :=
  (argumentCodec steps valid).exact_iff bs a

open Circuit Protocols.IVC

attribute [local instance] fact_nonSquare_v1

variable {e k : ℕ} (h8 : 4+4<2^e) (seed : List UInt8) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span)
local notation "X" => v1Runs h8 seed B spans

def verifyTail {steps : Fin k → ℕ} {valid : Bytes → Bool} (verify : Runs X → Argument steps valid → Bool)
    (runs : Runs X) (tail : Bytes) : Bool :=
  ((argumentCodec steps valid).exact tail).any (verify runs)

noncomputable def checked (st : Fin k → Statement) (valid : Bytes → Bool)
    (verify : Runs X → Argument (fun i => (st i).steps) valid → Bool) (bs : Bytes) : Option (Runs X) :=
  CompressedPrefix.checked h8 seed B spans st (verifyTail h8 seed B spans verify) bs

/-- Every accepted kind-15 file consists exactly of the canonical caller-selected run prefix
and one canonical typed suffix accepted for those same reconstructed runs. -/
theorem checked_file (st : Fin k → Statement) (valid : Bytes → Bool)
    (verify : Runs X → Argument (fun i => (st i).steps) valid → Bool) (bs : Bytes) (runs : Runs X)
    (ok : checked h8 seed B spans st valid verify bs = some runs) :
    (∀ c, (runs c).steps=(st c).steps ∧ (runs c).z0=(st c).z0 ∧ (runs c).zn=(st c).zn ∧ (runs c).Pre) ∧
    ∃ parts a, bs = header ++ bytes k (fun c => (st c).steps) parts ++ (argumentCodec (fun c => (st c).steps) valid).encode a ∧
      runs=(fun c => run h8 seed B spans c (st c) (parts c)) ∧ verify runs a=true := by
  obtain ⟨statements,parts,tail,layout,runsEq,accepted⟩ := checked_statement h8 seed B spans st _ bs runs ok
  unfold verifyTail at accepted
  cases decoded : (argumentCodec (fun c => (st c).steps) valid).exact tail with
  | none => simp only [decoded,Option.any_none,Bool.false_eq_true] at accepted
  | some a =>
    rw [decoded,Option.any_some] at accepted
    exact ⟨statements,parts,a,(canonical _ _ _ _ |>.mp decoded) ▸ layout,runsEq,accepted⟩

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument
