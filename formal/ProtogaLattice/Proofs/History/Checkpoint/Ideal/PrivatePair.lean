import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SamplingLoss
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReturnBudget
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Fuel

/-! # Replaying the pair program from a visited prefix with private bits -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointFullOutput CheckpointPairFuel

theorem block_fits : Q^16 ≤ 2^1024 := by decide +kernel

noncomputable def packetLoss (N m k : ℕ) := gap (Q^16) 1024 (N + limit N m) ^ k

abbrev Coins (slack m N k : ℕ) := Bits slack m × Tape 1024 k (limit N m)

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m : ℕ)

abbrev View := Bits slack m × Option (CheckpointPairProgram.Reading a seed) × Hist Block

noncomputable def observe (i : Sample slack m) : View a seed slack m :=
  (i.2,record (CheckpointPairProgram.run a seed A slack m i.2) i.1)

noncomputable def draw (N k : ℕ) (key : VisitKey) (c : Coins slack m N k) :
    Option (View a seed slack m) :=
  (run blockCodec k (CheckpointPairProgram.run a seed A slack m c.1) key.2 (limit N m) c.2).map
    (Prod.mk c.1)

local notation "V" => visited a seed A slack m
variable (i : Sample slack m) (key : VisitKey) (hit : route a seed A slack m i = some key)
include hit

theorem saved_size (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) :
    key.2.length ≤ N := by
  obtain ⟨e,_,rfl⟩ := mem_image.mp (route_cover a seed A slack m i key hit)
  unfold visitKey
  dsimp only
  split
  next s found =>
    rw [inspect,ite_eq_right (by simp)] at found
    simpa only [List.length_nil,zero_add] using CheckpointBlockChosen.found_length _
      (checkedProgram a seed A) [] i.1 s N (mixed_bound a seed _ N budget) found
  exact Nat.zero_le _

omit hit in
def swapSubtype {X Y : Type} (s : Finset (X × Y)) (p : X → Prop)
    (same : ∀ j : X × Y, j ∈ s ↔ p j.1) : ↥s ≃ Y × {x // p x} where
  toFun j := (j.val.2,⟨j.val.1,(same j.val).mp j.property⟩)
  invFun j := ⟨(j.2.val,j.1),(same _).mpr j.2.property⟩
  left_inv _ := rfl
  right_inv _ := rfl

theorem saved_base : RoK.Agrees i.1 key.2 :=
  visit_agrees a seed A i.1 key (route_cover a seed A slack m i key hit)

theorem pool_mean (pay : Sample slack m → ℝ) :
    (𝔼 j : pool V key, pay j.val) =
      𝔼 b : Bits slack m, 𝔼 p : Completion key.2, pay (p.val,b) := by
  let g := fun j : Bits slack m × Completion key.2 => pay (j.2.val,j.1)
  let e : ↥(pool V key) ≃ Bits slack m × Completion key.2 :=
    swapSubtype _ (fun p : World => RoK.Agrees p key.2) (route_pool a seed A slack m i key hit)
  refine (Fintype.expect_equiv e (fun j => pay j.val) g (fun _ => rfl)).trans ?_
  rw [← univ_product_univ,expect_product]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
