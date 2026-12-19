import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RequestedPair

/-! # Deciding to stop and joining evidence using only requested coins -/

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
attribute [local irreducible] Good candidate joinForks retained visitKey
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N k : ℕ)
local notation "S" => route a seed A slack m
local notation "R" => retained a seed A slack m
local notation "T" => Retry.Tape (Coins slack m N k) n
local notation "rate" => bitPrice slack k
local notation "rule" => select a seed A slack m
local notation "trial" => measuredDraw a seed A slack m N k rate
local notation "u" => 320+slack
local notation "v" => 1024*k

abbrev BitSource (slack k : ℕ) (α : Type) := Source (Coin slack) (Packet 1024 k) α

variable (key : VisitKey) (i : Sample slack m)

noncomputable def decideReturn (z : Option (View a seed slack m)) : Option (Option (ReturnProof a seed)) :=
  if done (rule key i) z then some (z.bind (joinLog a seed A slack m i)) else none

noncomputable def privateStream (base : Cache Block) : BitSource slack k (Option (Option (ReturnProof a seed))) :=
  Source.stream ((requestedPair a seed A slack m N k base).map (decideReturn a seed A slack m key i))

attribute [local irreducible] draw measuredDraw select joinLog requestedPair refill route
variable (hit : route a seed A slack m i = some key)
include hit

theorem recorded_decision (c : Coins slack m N k) :
    let f := decideReturn a seed A slack m key i
    let p := requestedPair a seed A slack m N k (loadKey key)
    ((p.map f).run u v c.1 c.2) = (f (trial key c).1,(trial key c).2) := by
  dsimp only
  rw [Supply.run_map,requested_eq]
  dsimp only
  rw [draw_value]
  cases got : draw a seed A slack m N k key c with
  | none => rfl
  | some z =>
    obtain ⟨same,eq⟩ := replay_prefix a seed A slack m N k i key hit c z got (blankCoins slack m)
    simp only [Option.map_some,decideReturn,done,Option.bind_some,same,eq]
    rfl

theorem private_law (g : Option (Option (ReturnProof a seed)) → ℕ → ℝ) :
    (privateStream a seed A slack m N k key i (loadKey key)).law u v g =
      𝔼 c, g (decideReturn a seed A slack m key i (trial key c).1) (trial key c).2 := by
  unfold privateStream
  rw [Source.stream_law,← univ_product_univ,expect_product]
  apply expect_congr rfl
  intro t _
  apply expect_congr rfl
  intro s _
  have eq := recorded_decision a seed A slack m N k key i hit (t,s)
  dsimp only at eq
  rw [eq]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
