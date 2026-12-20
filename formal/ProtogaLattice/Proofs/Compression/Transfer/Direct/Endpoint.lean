import ProtogaLattice.Proofs.Compression.Akita.Registered.Submission
import ProtogaLattice.Proofs.Compression.Transfer.Direct.Registry

/-! # The same parsed file on both sides of the verifier equivalence -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredLayout

open Circuit AdaptiveFoldGame AkitaRegisteredJoin BatchHistory Compression.Game Protocols.IVC
open scoped Classical
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] verifyRegisteredBits RegisteredReplay.verify
set_option maxRecDepth 4096

variable {e k : ℕ} (h8 : 4+4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span) (st : Fin k → CompressedPrefix.Statement)
  (key : CompressedTranscript.Key) (budget : ℕ)

local notation "seed" => ScheduledFile.pinnedSeed
local notation "K" => (registry h8 B spans st key budget)

theorem accepted_parameters {bs : List UInt8} {f : CompressedVerifiedFile.File st}
    (ok : RegisteredReplay.verify st (inputs h8 B spans) key budget bs = some f) :
    key.bytes = CompressedTranscript.key30Bytes ∧ 0 < k ∧ k ≤ 32 := by
  have accepted := (verify_iff h8 B spans st key budget bs (f.runs st h8 seed B spans)).mpr
    ⟨f,ok,rfl⟩
  have runs := admitted_runs h8 B spans st key budget accepted
  exact ⟨registered_key_bytes st h8 seed B spans (setup h8 B spans) rfl rfl key false _ 0 budget
    _ _ accepted,runs.2.1,runs.2.2.1⟩

theorem decode_iff (pin : key.bytes = CompressedTranscript.key30Bytes)
    (raw : List Bool) (f : CompressedVerifiedFile.File st) :
    (K).decode raw = some f ↔
      ∃ bs, readOctets raw = some bs ∧
        RegisteredReplay.verify st (inputs h8 B spans) key budget bs = some f := by
  simp only [CompressedOneStepLoss.Registry.decode,registry,Option.bind_eq_some_iff]
  refine exists_congr fun bs => and_congr_right fun _ => ?_
  rw [RegisteredReplay.verify,Option.filter_eq_some_iff,checks_iff]
  refine Iff.trans ?_ (and_congr_right fun read => remaining_iff h8 B spans st read)
  simp only [RegisteredReplay.read,ite_eq_left pin,CompressedVerifiedFile.checked,
    Option.filter_eq_some_iff,and_assoc]
  exact and_congr_right fun _ => RegisteredReplay.accepted_iff st h8 B spans
    (setup h8 B spans) rfl rfl key budget f

theorem accepted_file {bs : List UInt8} {f : CompressedVerifiedFile.File st}
    (ok : RegisteredReplay.verify st (inputs h8 B spans) key budget bs = some f) :
    (K).decode (seedBits bs) = some f :=
  (decode_iff h8 B spans st key budget (accepted_parameters h8 B spans st key budget ok).1 _ f).mpr
    ⟨bs,readOctets_seedBits _,ok⟩

end ProtogaLattice.Exec.IVC.Lane.RegisteredLayout
