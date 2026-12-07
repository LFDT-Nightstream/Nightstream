import ProtogaLattice.Proofs.History.Checkpoint.Replay.Setup.Projection

/-! # Sumcheck challenge words in the chronological two-sided permutation log -/

namespace ProtogaLattice.Exec.IVC.CheckpointRoundOrder
open AdaptiveFoldGame HistoryAddressPrefixes CheckpointPermutation CheckpointChainOrigin CheckpointRoundBlock
open CheckpointPresetReturn Math
local notation "Q" => Params.v1Modulus
local notation "F" => Fin Q
local notation "E" => Fq2 Q 2
attribute [local irreducible] Params.v1Modulus
variable (p : Equiv.Perm Block) (tag : F × F)

private def afterPrefix (pre : Transcript) := Duplex.run ⟨p⟩ tag pre

private def chunk (s : Duplex.State Q × List F) (tr : Transcript) :=
  (tr.map (Duplex.opOf (q := Q))).foldlM RoK.Duplex.step s

private theorem after_append (pre ops : Transcript) :
    afterPrefix p tag (pre ++ ops) = (chunk (afterPrefix p tag pre) ops).run p := by
  simp only [afterPrefix,Duplex.run,List.foldl_append,chunk,RoK.OracleComp.run_foldlM,List.foldl_map]
  rfl

private theorem one_round (s : Duplex.State Q × List F) (m : List UInt8) :
    let a := (RoK.Duplex.absorb s.1 (Duplex.elemsOfBytes m)).run p
    let e := (a.block,p a.block)
    let prog := chunk s (roundOps m)
    e ∈ prog.trace p ∧ (prog.run p).2 = [e.2.1 0,e.2.1 1] := by
  intro a e prog
  have full : a.squeezePos = Fin.last 12 := by simp only [a,RoK.Duplex.absorb,RoK.OracleComp.run_map]
  have shape : (roundOps m).map (Duplex.opOf (q := Q)) =
      [.absorb (Duplex.elemsOfBytes m),.squeeze 2] := rfl
  dsimp only [prog,chunk]
  rw [shape]
  simp only [List.foldlM_cons,List.foldlM_nil,RoK.Duplex.step,RoK.OracleComp.bind_eq,
    RoK.OracleComp.trace_bind,RoK.OracleComp.run_bind,RoK.OracleComp.trace_map,RoK.OracleComp.run_map]
  change e ∈ _ ++ ((RoK.Duplex.squeeze a 2).trace p ++ _) ∧ _
  rw [squeezeTwo a full]
  exact ⟨List.mem_append_right _ (List.mem_cons_self ..),rfl⟩

def readWords (e : Block × Block) := decode e.2

private theorem rounds_sublist (pre : Transcript) (msgs : List (List UInt8)) :
    ((scRounds (q := Q) (r := 2) (Duplex.oracle ⟨p⟩ tag) "sum/round" "sum/r" pre msgs).1).Sublist
      (((chunk (afterPrefix p tag pre) (msgs.flatMap roundOps)).trace p).map readWords) := by
  induction msgs generalizing pre with
  | nil => exact .slnil
  | cons m ms ih =>
    let s := afterPrefix p tag pre
    let step := chunk s (roundOps m)
    let a := (RoK.Duplex.absorb s.1 (Duplex.elemsOfBytes m)).run p
    let e := (a.block,p a.block)
    have one := one_round p s m
    have take : sampleE Q 2 (Duplex.oracle ⟨p⟩ tag (pre ++ roundOps m) 16) = readWords e := by
      change sampleE Q 2 ((Duplex.bytesOfElems (afterPrefix p tag (pre ++ roundOps m)).2).take 16) = _
      rw [after_append,one.2]
      exact Circuit.sampleE_take (by unfold Params.v1Modulus; decide) _ rfl
    have rest := ih (pre ++ roundOps m)
    rw [after_append] at rest
    have single : [readWords e].Sublist ((step.trace p).map readWords) :=
      List.singleton_sublist.mpr (List.mem_map.mpr ⟨e,one.1,rfl⟩)
    rw [List.flatMap_cons,chunk,List.map_append,CheckpointBlockCoverage.fold_trace,List.map_append]
    change (sampleE Q 2 (Duplex.oracle ⟨p⟩ tag ((pre ++ [_]) ++ [_]) 16) ::
      (scRounds (r := 2) _ _ _ ((pre ++ [_]) ++ [_]) ms).1).Sublist _
    simp only [List.append_assoc,List.cons_append,List.nil_append]
    change (sampleE Q 2 (Duplex.oracle ⟨p⟩ tag (pre ++ roundOps m) 16) ::
      (scRounds (r := 2) _ _ _ (pre ++ roundOps m) ms).1).Sublist _
    rw [take]
    exact single.append rest
open Protocols.IVC LaneCost HistoryFoldCollision CheckpointTargetCheck CheckpointSetupProjection

noncomputable def verifierRho (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :=
  let seed := List.ofFn k.seed
  let pp := (Kind14RetryProgram.keyWords k).run p
  let st := {fileStatement k.app seed f with pp := Duplex.bytesOfElems (List.ofFn pp)}
  let X := {k.lane.xof with digest := fun _ => Duplex.bytesOfElems ((digest f.running).run p)}
  let H := Duplex.oracle ⟨p⟩ (CheckpointPermutation.tag k.app seed)
  (laneChallenges (LaneReplyFork.withOracle X H) st f.proof).ρ

noncomputable def roundSuffix (k : KeyInput) (f : FoldClaim k.lane.types) :=
  [CheckpointInitialBlock.reqα,CheckpointInitialBlock.reqβ,CheckpointInitialBlock.reqγ] ++
    f.proof.roundBytes.flatMap roundOps

private theorem size (H : Transcript → ℕ → List UInt8) (pre : Transcript) (msgs : List (List UInt8)) :
    (scRounds (q := Q) (r := 2) H "sum/round" "sum/r" pre msgs).1.length = msgs.length := by
  induction msgs generalizing pre with
  | nil => rfl
  | cons m ms ih => exact congrArg Nat.succ (ih _)

attribute [local irreducible] scRounds laneStatementTranscript Kind14RetryProgram.keyWords fileStatement Duplex.tag digest StackProof.roundBytes in
theorem physical_rounds (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    (List.ofFn (verifierRho k f p)).Sublist ((foldTrace k f (roundSuffix k f) p).map readWords) := by
  let seed := List.ofFn k.seed
  let pp := (Kind14RetryProgram.keyWords k).run p
  let st := {fileStatement k.app seed f with pp := Duplex.bytesOfElems (List.ofFn pp)}
  let stmt := laneStatementTranscript (fun _ => Duplex.bytesOfElems ((digest f.running).run p)) st
  let T := CheckpointPermutation.tag k.app seed
  let H := Duplex.oracle ⟨p⟩ T
  let init := [CheckpointInitialBlock.reqα,CheckpointInitialBlock.reqβ,CheckpointInitialBlock.reqγ]
  let pre := stmt ++ init
  let msgs := f.proof.roundBytes
  let rs := (scRounds (q := Q) (r := 2) H "sum/round" "sum/r" pre msgs).1
  have n : rs.length = 25 := by rw [show rs.length = msgs.length from size _ _ _]; simp [msgs,StackProof.roundBytes]
  have value (i : Fin 25) : verifierRho k f p i = rs.getD i.val 0 := by
    unfold verifierRho laneChallenges
    rw [LaneReplyFork.withOracle_reads]
    simp only [Transcript.squeeze,List.append_assoc,List.cons_append,List.nil_append]
    rfl
  have listEq : List.ofFn (verifierRho k f p) = rs := by
    apply List.ext_getElem
    · simpa only [List.length_ofFn] using n.symm
    · intro i hi hj
      simp only [List.getElem_ofFn,value,List.getD_eq_getElem _ _ hj]
  rw [listEq]
  have h := rounds_sublist p T pre msgs
  change rs.Sublist (((RoK.Duplex.run (r := 12) (Duplex.rootOf T)
    ((stmt ++ (init ++ msgs.flatMap roundOps)).map Duplex.opOf)).trace p).map readWords)
  rw [← List.append_assoc,List.map_append,RoK.Duplex.run,CheckpointBlockCoverage.fold_trace,List.map_append]
  apply h.trans
  rw [afterPrefix,Duplex.run_eq]
  exact List.sublist_append_right _ _

open Kind14History RoK Finset
open scoped Classical BigOperators

noncomputable def six (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :=
  ((List.ofFn (verifierRho k f p)).drop 2).take 6

theorem six_length (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    (six k f p).length = 6 := by simp [six]

def Missing {α : Type} (preset : History) (z : Seed) (A : RoK.OracleComp (PermQuery Block) Block α)
    (p : Equiv.Perm Block) : Prop :=
  ∃ a : Application, let k : KeyInput := ⟨z,a⟩
    (∀ e ∈ (Kind14RetryProgram.keyWords k).trace p, e ∈ known preset (A.trace (PermQuery.answer p))) ∧
    ∃ f : FoldClaim k.lane.types, let tr := foldTrace k f (roundSuffix k f) p
      (∀ e ∈ tr, e ∈ known preset (A.trace (PermQuery.answer p))) ∧
      ¬(six k f p).Sublist ((newForward preset (A.trace (PermQuery.answer p))).map readWords)

private theorem order_failure {α : Type} (preset : History) (z : Seed)
    (A : RoK.OracleComp (PermQuery Block) Block α) (p : Equiv.Perm Block) (miss : Missing preset z A p) :
    OrderFailure preset z A p := by
  obtain ⟨a,setup,f,logged,miss⟩ := miss
  let k : KeyInput := ⟨z,a⟩
  refine ⟨a,setup,f,roundSuffix k f,logged,fun ordered => miss ?_⟩
  exact (List.take_sublist ..).trans ((List.drop_sublist ..).trans
    ((physical_rounds k f p).trans (ordered.map readWords)))

theorem rate {α : Type} (preset : History) (ref : Equiv.Perm Block) (consistent : Agrees ref preset)
    (A : Seed → RoK.OracleComp (PermQuery Block) Block α) (N : ℕ) (budget : ∀ z, (A z).QueryBound N) :
    let M := Fintype.card Block
    let P := (dom preset).card
    (𝔼 z : Seed, ((univ.filter fun p : Equiv.Perm Block => Agrees p preset ∧ Missing preset z (A z) p).card : ℚ) /
      (univ.filter fun p : Equiv.Perm Block => Agrees p preset).card) ≤ (P : ℚ)/2^256 +
      (permEscapeSum (fun k => (2*k+1+Q^2)*Q^12) M P N + permEscapeSum (fun _ => P*Q^12) M P N) := by
  apply le_trans _ (fold_order preset ref consistent A N budget)
  apply expect_le_expect
  intro z _
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Nat.cast_le.mpr
  apply card_le_card
  intro p hp
  obtain ⟨agree,miss⟩ := (mem_filter.mp hp).2
  exact mem_filter.mpr ⟨mem_univ _,agree,order_failure preset z (A z) p miss⟩

end ProtogaLattice.Exec.IVC.CheckpointRoundOrder
