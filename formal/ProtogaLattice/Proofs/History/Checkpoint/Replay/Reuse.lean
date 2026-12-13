import ProtogaLattice.Proofs.History.Checkpoint.Replay.Growth

/-! # Reusing the physical replies already observed in the current stage -/

namespace ProtogaLattice.Exec.IVC.CheckpointReplayCache
open CheckpointPermutation CheckpointPairOracle RoK.OracleComp

variable {α β : Type}

def record : Calls α → Calls (α × List (Block × Block))
  | .pure x => .pure (x,[])
  | .query x f => .query x fun y => (fun r => (r.1,(x,y)::r.2)) <$> record (f y)

theorem recorded (p : Block → Block) (a : Calls α) :
    (record a).run p = (a.run p,a.trace p) ∧ (record a).trace p = a.trace p := by
  induction a with
  | pure => exact ⟨rfl,rfl⟩
  | query x f ih =>
    simp only [record,RoK.OracleComp.run,RoK.OracleComp.trace,run_map,trace_map,(ih (p x)).1,(ih (p x)).2]
    trivial

theorem record_bound {a : Calls α} {n : ℕ} (h : a.QueryBound n) : (record a).QueryBound n := by
  induction h with
  | pure => exact .pure _ _
  | query _ ih => exact .query fun y => (ih y).map

theorem dedup_suffix (p : Block → Block) (a : Calls α) (h front tail : List (Block × Block))
    (agree : ∀ e ∈ h, p e.1 = e.2) (included : ∀ e ∈ front, e ∈ h)
    (trace : a.trace p = front ++ tail) :
    (dedup h a).run p = a.run p ∧ ((dedup h a).trace p).length ≤ tail.length := by
  induction a generalizing h front tail with
  | pure => exact ⟨rfl,Nat.zero_le _⟩
  | query x f ih =>
    rw [dedup]
    change (x,p x) :: _ = _ at trace
    cases found : h.find? (fun e => e.1 = x) with
    | some e =>
      have same : e.1 = x := by simpa using List.find?_some found
      have val := agree e (List.mem_of_find?_eq_some found)
      dsimp only
      rw [← val,same]
      cases front with
      | nil =>
        rw [List.nil_append] at trace
        subst tail
        have step := ih (p x) h [] _ agree included (List.nil_append _).symm
        exact ⟨step.1,step.2.trans (Nat.le_succ _)⟩
      | cons b rest =>
        rw [List.cons_append,List.cons.injEq] at trace
        exact ih (p x) h rest tail agree (fun e he => included e (List.mem_cons_of_mem _ he)) trace.2
    | none =>
      cases front with
      | cons b rest =>
        rw [List.cons_append,List.cons.injEq] at trace
        have saved := included b (List.mem_cons_self ..)
        have no := List.find?_eq_none.mp found b saved
        simp [← trace.1] at no
      | nil =>
        rw [List.nil_append] at trace
        subst tail
        have valid : ∀ e ∈ (x,p x)::h, p e.1 = e.2 := by
          intro e he
          rcases List.mem_cons.mp he with rfl | he
          · rfl
          · exact agree _ he
        have step := ih (p x) _ [] _ valid (by simp) (List.nil_append _).symm
        exact ⟨step.1,Nat.succ_le_succ step.2⟩

theorem trace_take (p : Block → Block) (n : ℕ) (a : Calls (Option α)) :
    (CheckpointPairFuel.cutoff n a).trace p = (a.trace p).take n := by
  induction n generalizing a with
  | zero => cases a <;> rfl
  | succ n ih =>
    cases a with
    | pure => rfl
    | query x f => exact congrArg ((x,p x)::·) (ih (f (p x)))

def retry (log : List (Block × Block)) (L : ℕ) (b : Calls (Option β)) :=
  CheckpointPairFuel.cutoff L (dedup log (CheckpointPairFuel.cutoff (log.length + L) b))

theorem retry_value (p : Block → Block) (L : ℕ) (a : Calls α) (b : Calls (Option β))
    (shared : a.trace p <+: b.trace p) :
    (retry (a.trace p) L b).run p =
      (CheckpointPairFuel.cutoff ((a.trace p).length + L) b).run p := by
  obtain ⟨tail,eqn⟩ := shared
  let original := CheckpointPairFuel.cutoff ((a.trace p).length + L) b
  have split : original.trace p = a.trace p ++ tail.take L := by
    rw [trace_take,← eqn,List.take_append,List.take_of_length_le (Nat.le_add_right _ _)]
    simp
  have h := dedup_suffix p original (a.trace p) (a.trace p) (tail.take L)
    (fun _ he => (eq_of_mem_trace he).symm) (fun _ he => he) split
  exact (CheckpointPairFuel.cutoff_value p L _ (h.2.trans (List.length_take_le ..))).trans h.1

end ProtogaLattice.Exec.IVC.CheckpointReplayCache
