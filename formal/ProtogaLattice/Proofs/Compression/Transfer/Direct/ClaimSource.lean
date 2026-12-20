import ProtogaLattice.Proofs.Compression.Transfer.Direct.Registry

/-! # Fixed and producer-selected statements for the submitted kind-15 proof -/

namespace ProtogaLattice.Exec.IVC.Lane

open AdaptiveFoldGame CompressedPrefix

structure Submission (k : ℕ) where
  statements : Fin k → Statement
  file : List UInt8

/-- The producer can return just the proof for fixed statements, or choose
all statements on its own tapes. The latter output carries nine canonical
field words per lane before the proof. Only the proof goes to the byte verifier. -/
inductive ClaimSource (k : ℕ)
  | fixed (statements : Fin k → Statement)
  | supplied

namespace ClaimSource

abbrev Words := Field × State × State

def header (k : ℕ) : LaneAccCodec.Fixed (Fin k → Words) :=
  let state := CompressedArgument.word.vector 4
  (CompressedArgument.word.pair (state.pair state)).vector k

def statement (x : Words) : Statement := ⟨x.1.val,x.2.1,x.2.2⟩

variable {k : ℕ}

def read (source : ClaimSource k) (raw : List Bool) : Option (Submission k) := do
  let bs ← readOctets raw
  match source with
  | .fixed st => return ⟨st,bs⟩
  | .supplied =>
    let (x,file) ← readFixed (header k) bs
    return ⟨statement ∘ x,file⟩

theorem fixed_iff (st : Fin k → Statement) (raw : List Bool) (s : Submission k) :
    (fixed st).read raw = some s ↔ s.statements = st ∧ readOctets raw = some s.file := by
  cases s
  cases h : readOctets raw <;> simp [read,h,eq_comm]

theorem supplied_iff (raw : List Bool) (s : Submission k) :
    supplied.read raw = some s ↔
      ∃ x, s.statements = statement ∘ x ∧ raw = seedBits ((header k).encode x ++ s.file) := by
  constructor
  · intro ok
    obtain ⟨bs,octets,next⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨x,file⟩,split,done⟩ := Option.bind_eq_some_iff.mp next
    cases done
    rw [(readFixed_iff _ _ _ _).mp split] at octets
    exact ⟨x,rfl,(seedBits_readOctets octets).symm⟩
  · rintro ⟨x,st,rfl⟩
    refine Option.bind_eq_some_iff.mpr ⟨_,readOctets_seedBits _,?_⟩
    refine Option.bind_eq_some_iff.mpr ⟨(x,s.file),(readFixed_iff _ _ _ _).mpr rfl,?_⟩
    cases s
    cases st
    rfl

theorem header_size (x : Fin k → Words) : ((header k).encode x).length = k*72 :=
  (header k).size x

end ClaimSource

end ProtogaLattice.Exec.IVC.Lane
