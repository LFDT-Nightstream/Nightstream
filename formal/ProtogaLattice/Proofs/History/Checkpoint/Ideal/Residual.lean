import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Profile
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Observed
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Block

/-! # Separating the six-block initial read from the remaining verifier requests -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryFoldCollision
  HistoryAdaptiveFork.ChosenFile HistoryCheckpointBytes HistoryAddressResume HistoryByteSubmission
  ChallengeWords FinalResponse
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "C" => Params.nega64ChallengeSet.C
local notation "E" => Fq2 Q 2
open FoldSegment Finset Fintype
open scoped BigOperators

open CheckpointBlockChosen (World Producer escape)
open CheckpointInitialBlock (rawInput)
open CheckpointInitialUniform (pack)
open CheckpointInitialWalk (rates)

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (s : Statement seed) (w : Openings)

def FrontHit (p : World) : Prop :=
  ∃ r, result A (environment a seed p) = some r ∧ statement a seed r.1 = s ∧
    frontScore s w (rates p (rawInput a seed r.1 p)) = 1

def later (t : Transcript) : List Key :=
  let z := claims t
  List.ofFn (rounds .start t.rounds) ++ [.mix z.reads,.sigma z,.alpha z t.foldCoefficients]

def LaterHit (p : World) : Prop :=
  let H := environment a seed p
  ∃ r, result A H = some r ∧ statement a seed r.1 = s ∧
    ∃ k ∈ later (view a seed H r.1 r.2),
      fails s w (stage (table a seed H r.1) k) (table a seed H r.1 k)

theorem split_keys (J : Answers) (t : Transcript) (k : Key) (mem : k ∈ before t)
    (bad : fails s w (stage J k) (J k)) :
    Front s w (high (J .fresh)) (low (J .running)) (scalar (J .batch)) ∨ k ∈ later t := by
  simp only [before,List.mem_append,List.mem_cons,List.not_mem_nil,or_false] at mem
  rcases mem with ((rfl|rfl|rfl)|round)|(mix|sigma|delta|alpha)
  · exact Or.inl (Or.inl bad)
  · exact Or.inl (Or.inr (Or.inl bad))
  · exact Or.inl (Or.inr (Or.inr bad))
  · exact .inr (List.mem_append_left _ round)
  · exact .inr (by simp [later,mix])
  · exact .inr (by simp [later,sigma])
  · subst k
    rw [stage,fails] at bad
    exact bad.elim
  · exact .inr (by simp [later,alpha])

theorem decoded_front (p : World) (f : File a seed) :
    let J := table a seed (environment a seed p) f
    let r := rates p (rawInput a seed f p)
    high (J .fresh) = (pack r).1 ∧ low (J .running) = (pack r).2.1 ∧
      scalar (J .batch) = (pack r).2.2.1 := by
  have path := leaf_eq a seed (environment a seed p) f
  obtain ⟨α,β,γ⟩ := CheckpointInitialBlock.file_challenges a seed f p
  exact ⟨(congrArg (fun z => z.1.1.1.1) path).trans α,
    (congrArg (fun z => z.1.1.1.2.1) path).trans β,
    (congrArg (fun z => z.1.1.1.2.2.1) path).trans γ⟩

theorem split_read (p : World) (hit : BadRead A (environment a seed p) s w) :
    FrontHit a seed A s w p ∨ LaterHit a seed A s w p := by
  obtain ⟨r,ok,st,k,mem,_,bad⟩ := hit
  rcases split_keys seed s w _ _ k mem bad with early | tail
  · obtain ⟨α,β,γ⟩ := decoded_front a seed p r.1
    rw [α,β,γ] at early
    exact .inl ⟨r,ok,st,ite_eq_left early⟩
  · exact .inr ⟨r,ok,st,k,tail,bad⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
