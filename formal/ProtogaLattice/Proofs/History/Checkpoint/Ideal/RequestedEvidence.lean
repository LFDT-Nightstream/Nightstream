import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RequestedLaw

/-! # Every reachable nonempty return proves the original accepted statement -/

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

def Reachable {C D α : Type} (x : α) : Source C D α → Prop
  | .finish y => y = x
  | .coin next => ∃ c, Reachable x (next c)
  | .packet next => ∃ d, Reachable x (next d)

theorem reach_law {C D α : Type} [Fintype C] [Fintype D] (u v : ℕ) (x : α) (p : Source C D α) :
    let mass := p.law u v (fun y _ => indicator (y = x))
    0 ≤ mass ∧ (Reachable x p → 0 < mass) := by
  induction p with
  | finish y =>
    simp only [Reachable,Source.law,indicator]
    split <;> simp_all
  | coin next ih =>
    simp only [Reachable,Source.law]
    have nn := fun c (_ : c ∈ univ) => (ih c).1
    refine ⟨expect_nonneg nn,?_⟩
    rintro ⟨c,h⟩
    exact expect_pos' nn ⟨c,mem_univ _,(ih c).2 h⟩
  | packet next ih =>
    simp only [Reachable,Source.law]
    have nn := fun d (_ : d ∈ univ) => (ih d).1
    refine ⟨expect_nonneg nn,?_⟩
    rintro ⟨d,h⟩
    exact expect_pos' nn ⟨d,mem_univ _,(ih d).2 h⟩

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
attribute [local irreducible] recover limited result
local notation "full" => recover a seed A slack m n N k rate

theorem limited_sound (p : World) (cap : ℕ) (e : ReturnProof a seed)
    (hit : Reachable (some (some e)) (limited a seed A slack m n N k p cap)) :
    ∃ row, result A (environment a seed p) = some row ∧ Proves (statement a seed row.1) e := by
  have pos := (reach_law u v _ _).2 hit
  rw [limited_law] at pos
  by_contra neg
  have miss (r : Bits slack m) (t : T) : (full (p,r) t).1 ≠ some e :=
    fun eq => neg (recover_sound a seed A slack m n N k rate (p,r) t e eq)
  have no (r : Bits slack m) (t : T) :
      (if (full (p,r) t).2 ≤ cap then some (full (p,r) t).1 else none) ≠ some (some e) := by
    split <;> simp [miss]
  simp only [indicator,no,ite_false,Fintype.expect_const,lt_self_iff_false] at pos

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
