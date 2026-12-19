import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Attempt

/-! # Locating failed candidates in the original checked byte execution -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryFoldCollision
  HistoryAdaptiveFork.ChosenFile HistoryCheckpointBytes HistoryAddressResume HistoryByteSubmission
  ChallengeWords FinalResponse
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "C" => Params.nega64ChallengeSet.C

open _root_.OracleComp _root_.OracleSpec
attribute [local irreducible] Hit fails

variable {a : Application} {seed : List UInt8}
  (A : Prover a seed) (H G : Environment) (s : Statement seed)

def BadRead (w : Openings) : Prop :=
  ∃ r, result A H = some r ∧ statement a seed r.1 = s ∧
    ∃ k ∈ before (view a seed H r.1 r.2),
      (encodeKey (origin a seed r.1) k,width k) ∈
        (runLog (answer H.bytes) (HistoryJointOracle.checked a seed (byteRun H A))).map (fun e => e.1) ∧
      fails s w (stage (table a seed H r.1) k) (table a seed H r.1 k)

variable (y : Certificate seed s) (ok : trial A H G s = some y)
include ok

theorem allowed : leaf y.pre y.c ∈ paths := by
  obtain ⟨x,_,_,clean,eq,h⟩ := supplied A H G s y ok
  subst s
  cases h
  exact path_mem a seed x.val.original x.val.first.1

theorem first_statement : Selected A H s := by
  obtain ⟨x,h,_,_,eq,_⟩ := supplied A H G s y ok
  subst H
  exact ⟨x.val.first,x.property.accepted,eq⟩

theorem below_cap : s.2.folds < 64 := by
  obtain ⟨x,_,_,_,eq,_⟩ := supplied A H G s y ok
  subst s
  exact (left_checked x).1

theorem located (w : Openings) (hit : Hit y w) : BadRead A H s w := by
  obtain ⟨x,h,_,clean,eq,e⟩ := supplied A H G s y ok
  subst H
  subst s
  cases e
  obtain ⟨i,b,⟨k,mem,read,stageEq,wordEq⟩,bad⟩ :=
    hit_marked _ _ w (recorded x clean) hit
  subst i
  subst b
  refine ⟨x.val.first,x.property.accepted,rfl,k,?_,read,bad⟩
  rcases List.mem_append.mp mem with prior | last
  · exact prior
  · obtain rfl := List.mem_singleton.mp last
    rw [lastKey,stage,fails] at bad
    exact bad.elim

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
