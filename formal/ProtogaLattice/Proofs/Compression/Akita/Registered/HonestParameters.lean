import ProtogaLattice.Proofs.Compression.Akita.Registered.HonestTables
import ProtogaLattice.Proofs.Compression.Verifier.Regular

/-! # Rejection mass for the registered lookup and key challenges -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredLayout

open Finset Circuit CompressedSchedule Compression Compression.Lib Compression.Verifier
  Compression.Algebra Compress Compress.Lane
open scoped Classical
attribute [local instance] fact_nonSquare_v1
set_option maxRecDepth 4096

variable {e k : ℕ} (h8 : 4+4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span)

local notation "lanes" => v1Runs h8 ScheduledFile.pinnedSeed B spans
local notation "cfg" => (setup h8 B spans)

theorem table_bound (steps : Fin k → ℕ) (legal : ∀ c, steps c ≤ 64)
    (i : Fin (claimCount steps)) :
    (((cfg).argParams steps).shape i).bound ≤ 8064 := by
  change (steps (claimAt steps i).1-1)*128*(2-1) ≤ 8064
  have := legal (claimAt steps i).1
  omega

theorem distinct_entries (steps : Fin k → ℕ) (legal : ∀ c, steps c ≤ 64) :
    TablesDistinct ((cfg).argParams steps) := by
  intro c _ s t hs ht same
  have lim := table_bound h8 B spans steps legal c
  have size : 2 * (((cfg).argParams steps).shape c).bound + 1 ≤ Params.v1Modulus :=
    (show 2 * (((cfg).argParams steps).shape c).bound + 1 ≤ 16129 by omega).trans (by decide)
  have eq := congrArg ZMod.val (sub_left_inj.mp same)
  rw [ZMod.val_natCast_of_lt (hs.trans_le size), ZMod.val_natCast_of_lt (ht.trans_le size)] at eq
  exact eq

theorem lookup_loss (steps : Fin k → ℕ) (legal : ∀ c, steps c ≤ 64) :
    density (univ.filter (fun τ => ¬ SafeLookup ((cfg).argParams steps) τ)) ≤ 1/2^48 := by
  refine (safeLookup_rejection _ 8064 (fun i _ => table_bound h8 B spans steps legal i)).trans ?_
  change ((4*(2*8064+1):ℕ) : ℝ) / Fintype.card (ZMod Params.v1Modulus) ≤ _
  rw [ZMod.card]
  norm_num [Params.v1Modulus_eq]

theorem key_loss (steps : Fin k → ℕ) :
    density (univ.filter (fun ch => ¬ RegularKey ((cfg).argParams steps) ch)) ≤ 1/2^48 := by
  refine (regularKey_rejection _).trans ?_
  change ((2^5:ℕ) : ℝ) / Fintype.card (Fq2 Params.v1Modulus 2) ≤ _
  rw [Fq2.card]
  norm_num [Params.v1Modulus_eq]

theorem legal_steps (r : Runs lanes) (pre : ∀ c, (r c).Pre) (c : Fin k) :
    stepsOf r c ≤ 64 := (pre c).2.1

theorem positive_base (c : Fin k) : 1 ≤ ((lanes) c).b := by
  change 1 ≤ (2:ℕ)
  decide

attribute [local irreducible] v1LaneIVC

theorem shaped_honest (r : Runs lanes)
    (wr wf : (c : Fin k) → Fin (2^19) → RqC Params.v1Modulus (2^6))
    (f : Fin k → FreshOut (Fq2 Params.v1Modulus 2) (6+19)) :
    Shaped ((cfg).argParams (stepsOf r)) (CompressSetup.honestClaims r wr wf f) := by
  refine ⟨fun _ => (by change 6 ≤ 25; decide), fun _ => ?_, fun _ => le_rfl⟩
  exact List.length_ofFn.ge

end ProtogaLattice.Exec.IVC.Lane.RegisteredLayout
