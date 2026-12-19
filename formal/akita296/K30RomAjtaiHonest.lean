import K30RomAjtaiPack
import K30RomAjtaiRelation
import K30RomAjtaiBounds
import ProtogaLattice.Proofs.Compression.Verifier.HonestGame

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 420000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai

open Exec Exec.IVC Exec.Compress Math Relations Compression Compression.Verifier
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

theorem honest (A : Fresh.Key) (V : Targets) (v : Fin 4 → Unmix.Vector)
    (good : ∀ c, (negaNorm Params.v1Modulus 64).vecNorm (v c) ≤ 1 ∧ A *ᵥ v c = V c) :
    ∃ e : Values, Valid A V e (pack v) ∧
      Compression.Game.Reach (1/2^48)
        (afterTables (verifier A) (statement A V e) (pack v))
        (· = some (statement A V e, pack v)) 57 2 := by
  obtain ⟨e, valid⟩ := represent A V (pack v) (by
    intro c
    rw [read_pack]
    exact good c)
  refine ⟨e, valid, afterTables_reach (verifier A) _ _ (wellFormed A) valid (shaped A V e)
    (honest_counts A v) ?_ (matrixSpec A) (by change 17 ≤ 2^5; decide)
    (fun _ => le_rfl) (by positivity) ?_ ?_⟩
  · intro c _ s t hs ht same
    have size : 2 * ((layout A).shape c).bound + 1 ≤ Params.v1Modulus := by
      change 3 ≤ Params.v1Modulus
      decide
    have eq := congrArg ZMod.val (sub_left_inj.mp same)
    rw [ZMod.val_natCast_of_lt (hs.trans_le size), ZMod.val_natCast_of_lt (ht.trans_le size)] at eq
    exact eq
  · refine (safeLookup_rejection (layout A) 1 (fun _ _ => le_rfl)).trans ?_
    change ((4 * (2 * 1 + 1) : ℕ) : ℝ) / Fintype.card (ZMod Params.v1Modulus) ≤ _
    rw [ZMod.card]
    norm_num [Params.v1Modulus]
  · refine (regularKey_rejection (layout A)).trans ?_
    change ((2^5 : ℕ) : ℝ) / Fintype.card (Fq2 Params.v1Modulus 2) ≤ _
    rw [Fq2.card]
    norm_num [Params.v1Modulus]

end ProtogaLattice.Akita.K30.Change.Rom.Ajtai

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.honest
