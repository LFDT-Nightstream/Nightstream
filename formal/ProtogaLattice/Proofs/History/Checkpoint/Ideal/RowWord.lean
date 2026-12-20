import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowOutput
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BitCursor

/-! # A fixed bit vector for every private draw, including unused suffixes -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointPermutation (Block)
open CheckpointPairFuel (limit)
open CheckpointFullOutput (blockCodec)
open HistoryFoldCollision FinalResponse
open Restoration (selection reading)
open Lazy (Saved joinSaved)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d : ℕ)
local notation "V" => visited a seed A slack m
local notation "P" => pick a seed A slack m
local notation "front" => scan a seed A slack m
local notation "back" => replay a seed A slack m
local notation "readAt" => read a seed A slack m
variable (k : VisitKey) (i : Sample slack m)
local notation "obs" => snapshot a seed A slack m k
local notation "coins" => Coins slack m N d
local notation "privateDraw" => draw a seed A slack m N d k
local notation "searchAt" => seek V P n k
local notation "T" => ReturnTape a seed A slack m n k
open Lazy (Word)
open Lazy.Source (splitBits packetBits)

def copies {w : ℕ} {X : Type} (word : Word w ≃ X) :
    (r : ℕ) → Word (w*r) ≃ Retry.Tape X r
  | 0 => ⟨fun _ => (),fun _ => Fin.elim0,fun _ => funext fun i => Fin.elim0 i,fun _ => rfl⟩
  | r+1 =>
    (Equiv.cast (congrArg Word ((Nat.mul_succ w r).trans (Nat.add_comm _ _)))).trans
      ((splitBits w (w*r)).trans (word.prodCongr (copies word r)))

def drawWidth (slack m N d : ℕ) := (320+slack)*m + 1024*d*fuel N m

def width (slack m n N d : ℕ) := (320+slack)*m + drawWidth slack m N d * n

def unpack : Word (width slack m n N d) ≃ Bits slack m × Retry.Tape coins n :=
  let first := packetBits (320+slack) m
  let packets := copies (packetBits 1024 d) (fuel N m)
  let attempt := (splitBits _ _).trans (first.prodCongr packets)
  (splitBits _ _).trans (first.prodCongr (copies attempt n))

theorem width_profile :
    2^316 < width 16 (2^142) (2^142) (2^20) 3 ∧
      width 16 (2^142) (2^142) (2^20) 3 < 2^317 := by
  decide +kernel

variable (L : ℕ)

noncomputable def fixedTape (t : Word (width slack m n N d)) :=
  let z := unpack slack m n N d t
  program a seed A slack m n N d L z.1 z.2

theorem same_law (score : World → Option (ReturnProof a seed) → ℝ) :
    (𝔼 p : World, 𝔼 t, score p ((fixedTape a seed A slack m n N d L t).run p)) =
      𝔼 j : Sample slack m, 𝔼 u, score j.1 ((program a seed A slack m n N d L j.2 u).run j.1) := by
  rw [← univ_product_univ,expect_product]
  refine expect_congr rfl fun p _ => ?_
  let f := fun z : Bits slack m × Retry.Tape coins n =>
    score p ((program a seed A slack m n N d L z.1 z.2).run p)
  refine (Fintype.expect_equiv (unpack slack m n N d) _ f (fun _ => rfl)).trans ?_
  rw [← univ_product_univ,expect_product]

theorem fixed_success (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - total N slack m n d L ≤
      𝔼 p : World, 𝔼 t, indicator ((fixedTape a seed A slack m n N d L t).run p).isSome := by
  rw [same_law a seed A slack m n N d L (fun _ e => indicator e.isSome)]
  exact success_bound a seed A slack m n N d L budget room

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
