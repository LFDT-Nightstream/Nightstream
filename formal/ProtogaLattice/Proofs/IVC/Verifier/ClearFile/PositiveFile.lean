import ProtogaLattice.Proofs.History.Recovery.FramedOutput
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.FirstFile

/-! # One valid step at the minimum framed width for a present file -/

namespace ProtogaLattice.Exec.IVC.Kind14Verifier
open Circuit AdaptiveFoldGame LaneCost
attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
set_option maxRecDepth 4096

def emptyCells : CellBlock Q := ⟨0,0,fun _ => []⟩

def emptyApp : Application :=
  ⟨17, by decide, Block.ofCells emptyCells, [],
    (v1LaneFits_room (by decide : 4+4 < 2^17) _ _).mpr (by decide)⟩

variable (seed : Fin 32 → UInt8) (z : Fin 4 → Fin Q)

def emptySubmission : Kind14History.Submission :=
  let key : KeyInput := ⟨seed, emptyApp⟩
  let lay := v1LaneLayout emptyApp.room (List.ofFn seed) emptyApp.block emptyApp.spans
  ⟨emptyApp, 1, List.ofFn z, List.ofFn z,
    some (firstBytes key.lane (by decide) (liveWidth key) lay z z)⟩

def emptyArguments : Kind14Arguments.Arguments :=
  ⟨emptyCells, [], 1, List.ofFn z, List.ofFn z, (emptySubmission seed z).file⟩

theorem empty_decode :
    Kind14Arguments.decode (Kind14Arguments.encoding.encode (emptyArguments seed z)) =
    some (emptySubmission seed z) := by
  refine (Kind14Arguments.decode_iff ..).mpr ⟨_, rfl, (Kind14Arguments.check_iff ..).mpr ?_⟩
  refine ⟨?_, ?_, ?_, rfl, rfl, rfl, rfl, rfl, rfl⟩
  · change max 17 (Nat.clog 2 97635) ≤ 30
    decide
  · intro l
    simp [emptyArguments, emptyCells]
  · change 17 = max 17 (Nat.clog 2 97635)
    decide

theorem empty_accept :
    let sub := emptySubmission seed z
    verifyV1 (sub.key seed) sub.steps sub.start sub.finish sub.file = some () := by
  let key : KeyInput := ⟨seed, emptyApp⟩
  exact first_file key.lane (by decide) (liveWidth key)
    (v1LaneLayout emptyApp.room (List.ofFn seed) emptyApp.block emptyApp.spans)
    (v1Lane_complete emptyApp.room (List.ofFn seed) emptyApp.block emptyApp.spans emptyApp.fits
      emptyApp.block.fitsSpans_fields).1 (by change 1 ≤ 64; decide)
    (tail_zero emptyApp) z z (by change RowsHold _ []; simp [RowsHold])

def positiveBytes : List Bool :=
  Kind14Arguments.encoding.encode (emptyArguments seed (fun _ => 0))

def positiveSubmission := emptySubmission seed (fun _ => 0)

theorem positive_accepted :
    let s := positiveSubmission seed
    Kind14Arguments.decode (positiveBytes seed) = some s ∧ 0 < s.steps.toNat ∧
      verifyV1 (s.key seed) s.steps s.start s.finish s.file = some () ∧ Kind14Work.hasRun s seed := by
  let zero : Fin 4 → Fin Q := fun _ => 0
  refine ⟨empty_decode seed zero, ?_, empty_accept seed zero, ?_⟩
  · change 0 < (1:UInt32).toNat
    decide
  · exact ⟨[zero],zero,rfl,rfl,⟨by change RowsHold _ []; simp [RowsHold],trivial⟩,rfl⟩

open Kind14Arguments Kind14OutputBudget

theorem positive_size (seed : Fin 32 → UInt8) : (positiveBytes seed).length = 8205993688 := by
  let s := positiveSubmission seed
  have present : s.file.isSome = true := rfl
  obtain ⟨file,hasFile⟩ := Option.isSome_iff_exists.mp present
  have ok : verifyV1 (s.key seed) s.steps s.start s.finish s.file = some () := (positive_accepted seed).2.2.1
  rw [hasFile] at ok
  have size := accepted_length _ _ _ _ file ok
  have width : (liveWidth (s.key seed)).val = 62547 := by
    change (41*(97635-1) + 0 + 64 - 1)/64 = 62547
    decide
  rw [width] at size
  unfold positiveBytes
  rw [submission_size _ file hasFile rfl rfl,size]
  change 256 * (30549 + 512 * 62547) + 12663 + (cells.encode emptyCells).length +
    2 * ((CanonicalStageWire.list span).encode []).length + 4 * (count.encode 1).length = _
  decide

end ProtogaLattice.Exec.IVC.Kind14Verifier
