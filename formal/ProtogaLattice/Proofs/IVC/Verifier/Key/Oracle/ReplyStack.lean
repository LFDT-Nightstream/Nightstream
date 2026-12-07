import ProtogaLattice.Spec.Security.ModuleSIS.Reply
import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockMap
import ProtogaLattice.Implementation.Machines.Cost.RandomizedTime

/-! # Framing Paper 2 solver replies with a reusable width stack -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyStack

open Turing Protocols.IVC Params.ModuleSISWire
open BytePipeline.BlockMap (Runs runs_step runs_join)

inductive Stack | raw | width | slots | saved | out deriving DecidableEq
instance : Fintype Stack := ⟨{.raw,.width,.slots,.saved,.out}, by intro k; cases k <;> decide⟩

private abbrev Label := Fin 4 ⊕ Bool
private abbrev Code := TM2.Stmt (fun _ : Stack => Bool) Label Bool

private def next (l : Label) : Code := .goto fun _ => l

private def takeBit (b : Bool) : Code :=
  let write := next (.inl 1)
  let slots := if b then .push .slots (fun _ => false) (.push .slots (fun _ => false) write) else write
  .peek .width (fun _ x => x.isSome) (.branch id
    (.peek .slots (fun _ x => x.isSome) (.branch id
      (.pop .width (fun _ _ => false) (.pop .slots (fun _ _ => false) (.push .saved (fun _ => b) slots)))
      (next (.inl 2))))
    (next (.inl 2)))

private def code : Label → Code
  | .inl i => ![
      .push .slots (fun _ => false) (next (.inl 1)),
      .peek .raw (fun _ x => x.isSome) (.branch id
        (.pop .raw (fun _ x => x.getD false) (.branch id (takeBit true) (takeBit false)))
        (.peek .slots (fun _ x => x.isSome) (.branch id (next (.inl 3)) (next (.inr true))))),
      .pop .raw (fun _ x => x.isSome) (.branch id (next (.inl 2)) (next (.inl 3))),
      .pop .slots (fun _ x => x.isSome) (.branch id (next (.inl 3)) (next (.inr false)))] i
  | .inr ok =>
    .peek .saved (fun _ x => x.isSome) (.branch id
      (.pop .saved (fun _ x => x.getD false) (.push .width (fun _ => false)
        (if ok then .push .out id (next (.inr ok)) else next (.inr ok))))
      .halt)

abbrev machine : FinTM2 where
  K := Stack
  k₀ := .raw
  k₁ := .out
  Γ := fun _ => Bool
  Γk₀Fin := inferInstance
  Λ := Label
  main := .inl 0
  σ := Bool
  initialState := false
  m := code

theorem control : controlSize machine = 76 := by
  have stackCount : Nat.card Stack = 5 := by rw [Nat.card_eq_fintype_card]; decide
  simp [controlSize, machine, Nat.card_eq_fintype_card] at stackCount ⊢
  simp [Label, Fin.sum_univ_succ, code, takeBit, next, statementSize, stackCount]

private def memory (raw : List Bool) (width slots : ℕ) (saved out : List Bool) : Stack → List Bool
  | .raw => raw | .width => List.replicate width false | .slots => List.replicate slots false
  | .saved => saved | .out => out

private def state (l : Option Label) (v : Bool) (raw : List Bool) (width slots : ℕ) (saved out : List Bool) :
    machine.Cfg := ⟨l,v,memory raw width slots saved out⟩

def ready (w : ℕ) (xs : List Bool) : machine.Cfg := state none false [] w 0 [] xs
def start (w : ℕ) (xs : List Bool) : machine.Cfg := state (some (.inl 0)) false xs w 0 [] []

private theorem drain (ok v : Bool) (w : ℕ) (saved out : List Bool) :
    Runs machine (state (some (.inr ok)) v [] w 0 saved out)
      (ready (w+saved.length) ((if ok then saved.reverse else []) ++ out)) (saved.length+1) := by
  induction saved generalizing v w out with
  | nil =>
    apply runs_step
    cases ok <;> rfl
  | cons b bs ih =>
    have step : Runs machine (state (some (.inr ok)) v [] w 0 (b::bs) out)
        (state (some (.inr ok)) b [] (w+1) 0 bs (if ok then b::out else out)) 1 := by
      apply runs_step
      change some (TM2.stepAux (code (.inr ok)) _ _) = _
      cases ok <;>
        simp [code, TM2.stepAux, next, state, memory] <;> congr 2 <;> funext k <;> cases k <;> rfl
    have rest := runs_join step (ih b (w+1) (if ok then b::out else out))
    cases ok <;> simpa [List.append_assoc, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using rest

private theorem clearSlots (v : Bool) (w n : ℕ) (saved : List Bool) :
    Runs machine (state (some (.inl 3)) v [] w n saved []) (state (some (.inr false)) false [] w 0 saved []) (n+1) := by
  induction n generalizing v with
  | zero =>
    apply runs_step
    change some (TM2.stepAux (code (.inl 3)) _ _) = _
    simp [code, TM2.stepAux, next, state, memory]
    congr 2
    funext k; cases k <;> rfl
  | succ n ih =>
    have step : Runs machine (state (some (.inl 3)) v [] w (n+1) saved [])
        (state (some (.inl 3)) true [] w n saved []) 1 := by
      apply runs_step
      change some (TM2.stepAux (code (.inl 3)) _ _) = _
      simp [code, TM2.stepAux, next, state, memory, List.replicate_succ]
      congr 2
      funext k; cases k <;> rfl
    simpa [Nat.add_comm 1] using runs_join step (ih true)

private theorem discard (v : Bool) (xs : List Bool) (w n : ℕ) (saved : List Bool) :
    Runs machine (state (some (.inl 2)) v xs w n saved []) (state (some (.inl 3)) false [] w n saved [])
      (xs.length+1) := by
  induction xs generalizing v with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code (.inl 2)) _ _) = _
    simp [code, TM2.stepAux, next, state, memory]
    congr 2
    funext k; cases k <;> rfl
  | cons b bs ih =>
    have step : Runs machine (state (some (.inl 2)) v (b::bs) w n saved [])
        (state (some (.inl 2)) true bs w n saved []) 1 := by
      apply runs_step
      change some (TM2.stepAux (code (.inl 2)) _ _) = _
      simp [code, TM2.stepAux, next, state, memory]
      congr 2
      funext k; cases k <;> rfl
    simpa [Nat.add_comm 1] using runs_join step (ih true)

private theorem scan (xs : List Bool) (w n : ℕ) (saved : List Bool) (v : Bool) :
    ∃ t ≤ 3*xs.length + n + saved.length + 3,
      Runs machine (state (some (.inl 1)) v xs w n saved [])
        (ready (w+saved.length) (if xs.length ≤ w ∧ openSlots n xs = some 0 then saved.reverse ++ xs else [])) t := by
  induction xs generalizing w n saved v with
  | nil =>
    cases n with
    | zero =>
      have step : Runs machine (state (some (.inl 1)) v [] w 0 saved [])
          (state (some (.inr true)) false [] w 0 saved []) 1 := by apply runs_step; rfl
      exact ⟨1+(saved.length+1), by simp; omega, by simpa [openSlots] using runs_join step (drain true false w saved [])⟩
    | succ n =>
      have step : Runs machine (state (some (.inl 1)) v [] w (n+1) saved [])
          (state (some (.inl 3)) true [] w (n+1) saved []) 1 := by apply runs_step; rfl
      have run := runs_join (runs_join step (clearSlots true w (n+1) saved)) (drain false false w saved [])
      exact ⟨1+((n+1)+1)+(saved.length+1), by simp; omega, by simpa [openSlots] using run⟩
  | cons b xs ih =>
    by_cases stop : w = 0 ∨ n = 0
    · have step : Runs machine (state (some (.inl 1)) v (b::xs) w n saved [])
          (state (some (.inl 2)) false xs w n saved []) 1 := by
        apply runs_step
        change some (TM2.stepAux (code (.inl 1)) _ _) = _
        rcases stop with rfl | rfl
        · cases b <;> simp [code, TM2.stepAux, next, takeBit, state, memory] <;> congr 2 <;> funext k <;> cases k <;> rfl
        · cases w <;> cases b <;> simp [code, TM2.stepAux, next, takeBit, state, memory, List.replicate_succ] <;>
            congr 2 <;> funext k <;> cases k <;> rfl
      have run := runs_join (runs_join (runs_join step (discard false xs w n saved)) (clearSlots false w n saved))
        (drain false false w saved [])
      refine ⟨1+(xs.length+1)+(n+1)+(saved.length+1), by simp; omega, ?_⟩
      rcases stop with rfl | rfl <;> simpa [openSlots] using run
    · obtain ⟨w,rfl⟩ := Nat.exists_eq_succ_of_ne_zero (fun h => stop (.inl h))
      obtain ⟨n,rfl⟩ := Nat.exists_eq_succ_of_ne_zero (fun h => stop (.inr h))
      let slots := if b then n+2 else n
      have step : Runs machine (state (some (.inl 1)) v (b::xs) (w+1) (n+1) saved [])
          (state (some (.inl 1)) false xs w slots (b::saved) []) 1 := by
        apply runs_step
        change some (TM2.stepAux (code (.inl 1)) _ _) = _
        cases b <;> simp [code, takeBit, TM2.stepAux, next, state, memory, List.replicate_succ, slots] <;>
          congr 2 <;> funext k <;> cases k <;> rfl
      obtain ⟨t, cost, run⟩ := ih w slots (b::saved) false
      refine ⟨1+t, ?_, ?_⟩
      · cases b <;> simp [slots] at cost ⊢ <;> omega
      · cases b <;> simpa [slots, openSlots, List.append_assoc, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using
          runs_join step run

/-- Return the unpadded Paper 2 string, restore all width tokens, and empty every temporary stack. -/
theorem output (w : ℕ) (xs : List Bool) :
    ∃ t ≤ 3*xs.length+5, Runs machine (start w xs) (ready w (replyString w xs)) t := by
  have step : Runs machine (start w xs) (state (some (.inl 1)) false xs w 1 [] []) 1 := by
    apply runs_step
    change some (TM2.stepAux (code (.inl 0)) _ _) = _
    simp [code, TM2.stepAux, next, state, memory]
    congr 2
    funext k; cases k <;> rfl
  obtain ⟨t,cost,run⟩ := scan xs w 1 [] false
  exact ⟨1+t, by simp at cost; omega, by simpa [replyString] using runs_join step run⟩

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyStack
