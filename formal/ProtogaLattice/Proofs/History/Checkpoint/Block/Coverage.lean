import ProtogaLattice.Proofs.History.Checkpoint.Final.Block

/-! # The shared block query in the returned file’s final read -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockCoverage

open AdaptiveFoldGame HistoryAddressPrefixes HistoryFoldCollision CheckpointPermutation CheckpointFinalBlock
local notation "Q" => Params.v1Modulus

theorem fold_trace {A B : Type} (step : A → B → RoK.BlockComp F 12 4 A)
    (p : Block → Block) (s : A) (ops tail : List B) :
    ((ops ++ tail).foldlM step s).trace p =
      (ops.foldlM step s).trace p ++ (tail.foldlM step ((ops.foldlM step s).run p)).trace p := by
  induction ops generalizing s with
  | nil => rfl
  | cons hd tl ih =>
    simp only [List.cons_append,List.foldlM_cons,RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind,RoK.OracleComp.run_bind]
    rw [ih,List.append_assoc]

variable (p : Equiv.Perm Block) (pp : F × F) (pre : Transcript) (payload : List UInt8)
theorem request_trace (tail : Transcript) :
    let q := (pre ++ [absorb "fold/F" payload]) ++ (squeeze "fold/alpha" kindC 1 :: tail)
    let x := input p pp pre payload
    (x,p x) ∈ (RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf pp) (q.map Duplex.opOf)).trace p := by
  intro q x
  let st := (absorbed p pp pre payload).1
  have full : st.squeezePos = Fin.last 12 := by
    simp [st,absorbed,Duplex.run,List.foldl_append,Duplex.step,Duplex.opOf,absorb,RoK.Duplex.step,RoK.Duplex.absorb]
    rfl
  have words := (by decide +kernel : Duplex.requested (kindC :: wordBytes 4 1) = 5)
  have first : (Duplex.opOf (q := Q) (squeeze "fold/alpha" kindC 1)) = .squeeze 5 := by
    simp [Duplex.opOf,squeeze,words]
  dsimp only [q]
  rw [List.map_append,RoK.Duplex.run,fold_trace,List.map_cons,first]
  apply List.mem_append_right
  rw [List.foldlM_cons,RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind]
  apply List.mem_append_left
  simp only [RoK.Duplex.step,RoK.OracleComp.trace_map]
  change (x,p x) ∈ (RoK.Duplex.squeeze ((absorbProgram pp pre payload).run p).1 5).trace p
  rw [show (absorbProgram pp pre payload).run p = absorbed p pp pre payload from (Duplex.run_eq ..).symm]
  change (x,p x) ∈ (RoK.Duplex.squeeze st 5).trace p
  rw [RoK.Duplex.squeeze,RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind]
  apply List.mem_append_left
  simp only [RoK.Duplex.squeezeOne,full,ite_true,RoK.OracleComp.trace_map,RoK.OracleComp.trace_ask,List.mem_singleton]
  rfl

theorem absorb_prefix (tail : Transcript) :
    (absorbProgram pp pre payload).trace p <+:
      (RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf pp)
        (((pre ++ [absorb "fold/F" payload]) ++ tail).map Duplex.opOf)).trace p := by
  rw [List.map_append,RoK.Duplex.run,fold_trace]
  exact List.prefix_append _ _

open HistoryAdaptiveFork.ChosenFile (File Submission)
variable (a : Application) (seed : List UInt8) (f : File a seed)
theorem file_query (n : ℕ) :
    let x := finalInput a seed f p
    (x,p x) ∈ rawTrace a seed p (.inl (HistoryAdaptiveFork.checkpoint a seed f,n)) := by
  intro x
  change (x,p x) ∈ (RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf (tag a seed))
    (((alphaAddress a seed f) ++ [LaneFinalFork.request]).map Duplex.opOf)).trace p
  rw [address]
  simpa only [x,finalInput,List.append_assoc,List.cons_append,List.nil_append] using
    request_trace p (tag a seed) (beforeF a seed f) (RqC.encodeVec f.proof.F) [LaneFinalFork.request]

theorem file_prefix (n : ℕ) :
    (absorbProgram (tag a seed) (beforeF a seed f) (RqC.encodeVec f.proof.F)).trace p <+:
      rawTrace a seed p (.inl (HistoryAdaptiveFork.checkpoint a seed f,n)) := by
  change _ <+: (RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf (tag a seed))
    (((alphaAddress a seed f) ++ [LaneFinalFork.request]).map Duplex.opOf)).trace p
  rw [address]
  simpa only [List.append_assoc,List.cons_append,List.nil_append] using
    absorb_prefix p (tag a seed) (beforeF a seed f) (RqC.encodeVec f.proof.F)
      [squeeze "fold/alpha" kindC 1,LaneFinalFork.request]

open OracleSpec OracleComp
theorem returned_read (A : OracleComp Mixed (Option (Submission a seed))) (r : Submission a seed)
    (returned : evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some r) :
    ∀ e ∈ rawTrace a seed p (.inl (HistoryAdaptiveFork.checkpoint a seed r.1,40)),
      e ∈ (runLog (answers p) (simulateQ (lower a seed) (guard a seed A))).map (fun e => (e.1,e.2)) := by
  intro e he
  rw [(mixed a seed p A).1] at returned
  rw [(mixed a seed p (guard a seed A)).2]
  apply List.mem_flatMap.mpr
  let M := mixedAnswers (Duplex.oracle ⟨p⟩ (tag a seed)) p
  let q : Mixed.Domain := .inl (HistoryAdaptiveFork.checkpoint a seed r.1,40)
  refine ⟨⟨q,M q⟩,?_,he⟩
  unfold CheckpointPermutation.guard
  rw [runLog_bind,returned]
  apply List.mem_append_right
  change _ ∈ runLog M ((liftM (Mixed.query q)) >>= _)
  rw [runLog_query_bind]
  exact List.mem_cons_self
open CheckpointPermutation Finset Fintype RoK
open scoped BigOperators


open scoped Classical in
theorem capacity_loss {α : Type} (pp : Fin Q × Fin Q)
    (A : RoK.OracleComp (PermQuery Block) Block α) (calls : ℕ)
    (bounded : A.QueryBound calls) (room : calls ≤ Q^12) :
    ((Finset.univ.filter (fun p : Equiv.Perm Block =>
      TraceEscapes (capEsc {Exec.Duplex.rootOf pp}) [] (A.trace (PermQuery.answer p)))).card : ℚ) /
      (Fintype.card Block).factorial ≤ ((calls^2 + calls : ℕ) : ℚ) / (Q^4-1 : ℕ) := by
  let roots : Finset (Fin 4 → Fin Q) := {Exec.Duplex.rootOf pp}
  have amount : Fintype.card (Fin 12 → Fin Q) = Q^12 := by simp
  have cap : Fintype.card (Fin 4 → Fin Q) = Q^4 := by simp
  have bound := capCollision_le roots bounded (amount ▸ room) (cap ▸ (by decide +kernel : 2 ≤ Q^4))
  simp only [permEscapes_iff_traceEscapes,cap,roots,Finset.card_singleton,one_mul] at bound
  exact bound
end ProtogaLattice.Exec.IVC.CheckpointBlockCoverage
