import ProtogaLattice.Proofs.Compression.Transfer.Direct.Endpoint
import ProtogaLattice.Proofs.Compression.Transfer.Direct.ClaimSource
import ProtogaLattice.Proofs.History.Recovery.Evidence.Length

/-! # Every accepted statement and proof pair has an exact producer output -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredLayout

open Circuit AdaptiveFoldGame AkitaRegisteredJoin ClaimSource
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] verifyRegisteredBits RegisteredReplay.verify
set_option maxRecDepth 4096

variable {e k : ℕ} (h8 : 4+4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span) (st : Fin k → CompressedPrefix.Statement)
  (key : CompressedTranscript.Key) (budget : ℕ)

theorem supplied_length (s : Submission k) {raw : List Bool}
    (h : supplied.read raw = some s) :
    raw.length = (k*72 + s.file.length)*8 := by
  obtain ⟨x,_,rfl⟩ := (supplied_iff raw s).mp h
  rw [seedBits_length,List.length_append,header_size]

theorem supplied_complete (bs : List UInt8) (f : CompressedVerifiedFile.File st)
    (ok : RegisteredReplay.verify st (inputs h8 B spans) key budget bs = some f) :
    ∃ raw, supplied.read raw = some ⟨st,bs⟩ ∧ raw.length = (k*72 + bs.length)*8 := by
  let r := f.runs st h8 ScheduledFile.pinnedSeed B spans
  have accepted := (verify_iff h8 B spans st key budget bs r).mpr ⟨f,ok,rfl⟩
  have pre := (admitted_runs h8 B spans st key budget accepted).1
  have small (c : Fin k) : (st c).steps < Params.v1Modulus :=
    lt_of_le_of_lt (legal_steps h8 B spans r pre c) (by decide)
  let x : Fin k → Words := fun c => (⟨(st c).steps,small c⟩,(st c).z0,(st c).zn)
  have h : supplied.read (seedBits ((header k).encode x ++ bs)) = some ⟨st,bs⟩ :=
    (supplied_iff _ _).mpr ⟨x,rfl,rfl⟩
  exact ⟨_,h,supplied_length _ h⟩

end ProtogaLattice.Exec.IVC.Lane.RegisteredLayout
