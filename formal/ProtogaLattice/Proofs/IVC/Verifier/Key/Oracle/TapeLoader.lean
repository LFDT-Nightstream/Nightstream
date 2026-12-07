import ProtogaLattice.Spec.Security.ModuleSIS.Reply
import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockMap
import ProtogaLattice.Implementation.Machines.Cost.RandomizedTime

/-! # Loading the Paper 2 machine and its solver coins from one framed input -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeLoader

open Turing Protocols.IVC
open BytePipeline.BlockMap (Runs runs_step runs_join)

inductive Stack | raw | scratch | input | solver | ticks | outer deriving DecidableEq
instance : Fintype Stack := ⟨{.raw,.scratch,.input,.solver,.ticks,.outer}, by intro k; cases k <;> decide⟩

abbrev Code := TM2.Stmt (fun _ : Stack => Option Bool) (Fin 4) (Option Bool)

private def transfer (src dst : Stack) (loop : Fin 4) (done : Code) : Code :=
  .pop src (fun _ x => x.join) (.branch Option.isSome (.push dst id (.goto fun _ => loop)) done)

private def collectGroup : ℕ → Code
  | 0 => .push .ticks (fun _ => none) (.load (fun _ => none) (.goto fun _ => 2))
  | n+1 => .pop .raw (fun _ x => x.join) (.push .solver id (collectGroup n))

private def code (bits : ℕ) : Fin 4 → Code := ![
  transfer .raw .scratch 0 (.goto fun _ => 1),
  transfer .scratch .input 1 (.goto fun _ => 2),
  .peek .raw (fun _ x => x.join) (.branch Option.isSome (collectGroup (bits+1)) (.goto fun _ => 3)),
  .pop .ticks (fun _ x => some x.isSome) (.branch (fun x => x.getD false)
    (.pop .solver (fun _ x => x.join) (.push .outer id (.goto fun _ => 3))) (.load (fun _ => none) .halt))]

abbrev machine (bits : ℕ) : FinTM2 where
  K := Stack
  k₀ := .raw
  k₁ := .outer
  Γ := fun _ => Option Bool
  Γk₀Fin := inferInstance
  Λ := Fin 4
  main := 0
  σ := Option Bool
  initialState := none
  m := code bits

private theorem groupSize (bits n : ℕ) : statementSize (machine bits) (collectGroup n) = 2*n+3 := by
  induction n with
  | zero => rfl
  | succ n ih => change 1+(1+statementSize (machine bits) (collectGroup n)) = _; omega

theorem control (bits : ℕ) : controlSize (machine bits) = 2*bits+56 := by
  have stackCount : Nat.card Stack = 6 := by rw [Nat.card_eq_fintype_card]; decide
  simp [controlSize, machine, Nat.card_eq_fintype_card] at stackCount ⊢
  have price := groupSize bits (bits+1)
  simp [machine, code, transfer] at price
  simp [Fin.sum_univ_succ, code, transfer, statementSize, stackCount]
  omega

private def memory (raw : List (Option Bool)) (scratch input solver : List Bool) (ticks : ℕ) (outer : List Bool) :
    Stack → List (Option Bool)
  | .raw => raw | .scratch => scratch.map some | .input => input.map some | .solver => solver.map some
  | .ticks => List.replicate ticks none | .outer => outer.map some

private def state (bits : ℕ) (pc : Option (Fin 4)) (v : Option Bool) (raw : List (Option Bool))
    (scratch input solver : List Bool) (ticks : ℕ) (outer : List Bool) : (machine bits).Cfg :=
  ⟨pc,v,memory raw scratch input solver ticks outer⟩

private theorem putRaw (r s x pool n out ys) :
    Function.update (memory r s x pool n out) .raw ys = memory ys s x pool n out := by funext k; cases k <;> rfl

private theorem putScratch (r s x pool n out ys) :
    Function.update (memory r s x pool n out) .scratch (ys.map some) = memory r ys x pool n out := by funext k; cases k <;> rfl

private theorem readInput (bits : ℕ) (xs scratch pool : List Bool) (v : Option Bool) :
    Runs (machine bits) (state bits (some 0) v (machineInput xs pool) scratch [] [] 0 [])
      (state bits (some 1) none (pool.map some) (xs.reverse ++ scratch) [] [] 0 []) (xs.length+1) := by
  induction xs generalizing scratch v with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code bits 0) _ _) = _
    simp [code, transfer, TM2.stepAux, state, machineInput, memory, putRaw]
    rfl
  | cons b xs ih =>
    have step : Runs (machine bits) (state bits (some 0) v (machineInput (b::xs) pool) scratch [] [] 0 [])
        (state bits (some 0) (some b) (machineInput xs pool) (b::scratch) [] [] 0 []) 1 := by
      apply runs_step
      change some (TM2.stepAux (code bits 0) _ _) = _
      simp [code, transfer, TM2.stepAux, state, machineInput, memory, putRaw, ← List.map_cons, putScratch]
      rfl
    simpa [List.append_assoc, Nat.add_comm 1] using runs_join step (ih (b::scratch) (some b))

private theorem restoreInput (bits : ℕ) (s xs pool : List Bool) (v : Option Bool) :
    Runs (machine bits) (state bits (some 1) v (pool.map some) s xs [] 0 [])
      (state bits (some 2) none (pool.map some) [] (s.reverse ++ xs) [] 0 []) (s.length+1) := by
  induction s generalizing xs v with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code bits 1) _ _) = _
    simp [code, transfer, TM2.stepAux, state, memory]
    congr 2
    funext k; cases k <;> rfl
  | cons b s ih =>
    have step : Runs (machine bits) (state bits (some 1) v (pool.map some) (b::s) xs [] 0 [])
        (state bits (some 1) (some b) (pool.map some) s (b::xs) [] 0 []) 1 := by
      apply runs_step
      change some (TM2.stepAux (code bits 1) _ _) = _
      simp [code, transfer, TM2.stepAux, state, memory]
      congr 2
      funext k; cases k <;> rfl
    simpa [List.append_assoc, Nat.add_comm 1] using runs_join step (ih (b::xs) (some b))

private theorem group_aux (group tail input pool : List Bool) (ticks : ℕ) (v : Option Bool) :
    TM2.stepAux (collectGroup group.length) v (memory ((group ++ tail).map some) [] input pool ticks []) =
      ⟨some 2, none, memory (tail.map some) [] input (group.reverse ++ pool) (ticks+1) []⟩ := by
  induction group generalizing pool v with
  | nil =>
    simp [collectGroup, TM2.stepAux, memory]
    funext k; cases k <;> rfl
  | cons b bs ih =>
    change TM2.stepAux (collectGroup bs.length) (some b) _ = _
    convert ih (b::pool) (some b) using 2
    · funext k; cases k <;> rfl
    · simp [List.append_assoc]

private theorem collect (bits groups : ℕ) (raw input pool : List Bool) (ticks : ℕ)
    (size : raw.length = groups*(bits+1)) :
    Runs (machine bits) (state bits (some 2) none (raw.map some) [] input pool ticks [])
      (state bits (some 3) none [] [] input (raw.reverse ++ pool) (ticks+groups) []) (groups+1) := by
  induction groups generalizing raw pool ticks with
  | zero =>
    simp at size
    subst raw
    apply runs_step
    change some (TM2.stepAux (code bits 2) _ _) = _
    simp [code, TM2.stepAux, state, memory]
    rfl
  | succ n ih =>
    let g := raw.take (bits+1)
    let tail := raw.drop (bits+1)
    have enough : bits+1 ≤ raw.length := by rw [size, Nat.succ_mul]; omega
    have gl : g.length = bits+1 := by simp [g, Nat.min_eq_left enough]
    have tl : tail.length = n*(bits+1) := by simp [tail,size,Nat.succ_mul]
    have splitRaw : g ++ tail = raw := List.take_append_drop ..
    have step : Runs (machine bits) (state bits (some 2) none ((g ++ tail).map some) [] input pool ticks [])
        (state bits (some 2) none (tail.map some) [] input (g.reverse ++ pool) (ticks+1) []) 1 := by
      apply runs_step
      change some (TM2.stepAux (code bits 2) _ _) = _
      cases h : g with
      | nil => simp [h] at gl
      | cons b bs =>
        apply congrArg some
        simpa [code, TM2.stepAux, state, memory, ← gl, h] using group_aux (b::bs) tail input pool ticks (some b)
    have all := runs_join step (ih tail (g.reverse ++ pool) (ticks+1) tl)
    rw [← splitRaw]
    simpa [List.reverse_append, List.append_assoc, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm] using all

private theorem separate (bits : ℕ) (outer solver input acc : List Bool) (v : Option Bool) :
    Runs (machine bits) (state bits (some 3) v [] [] input (outer ++ solver) outer.length acc)
      (state bits none none [] [] input solver 0 (outer.reverse ++ acc)) (outer.length+1) := by
  induction outer generalizing acc v with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code bits 3) _ _) = _
    simp [code, TM2.stepAux, state, memory]
    congr 2
    funext k; cases k <;> rfl
  | cons b bs ih =>
    have step : Runs (machine bits) (state bits (some 3) v [] [] input ((b::bs) ++ solver) (b::bs).length acc)
        (state bits (some 3) (some b) [] [] input (bs ++ solver) bs.length (b::acc)) 1 := by
      apply runs_step
      change some (TM2.stepAux (code bits 3) _ _) = _
      simp [code, TM2.stepAux, state, memory, List.replicate_succ]
      rw [← List.map_append]
      congr 2
      funext k; cases k <;> rfl
    simpa [List.append_assoc, Nat.add_comm 1] using runs_join step (ih (b::acc) (some b))

def ready (bits : ℕ) (input outer solver : List Bool) : (machine bits).Cfg :=
  state bits none none [] [] input solver 0 outer

/-- Load the public input, the outer random tape, and a disjoint pool of fixed-size solver blocks. -/
theorem load (bits : ℕ) (input outer solver : List Bool) (size : solver.length = outer.length*bits) :
    Runs (machine bits) (initList (machine bits) (machineInput input (solver.reverse ++ outer)))
      (ready bits input outer solver) (2*input.length + 2*outer.length + 4) := by
  let raw := solver.reverse ++ outer
  have first := readInput bits input [] raw none
  have second := restoreInput bits input.reverse [] raw none
  have third := collect bits outer.length raw input [] 0 (by simp [raw, size, Nat.mul_add])
  have last := separate bits outer.reverse solver input [] none
  simp only [List.append_nil, List.reverse_reverse, List.length_reverse] at first second last
  have reversed : raw.reverse = outer.reverse ++ solver := by simp [raw, List.reverse_append]
  simp only [reversed, List.append_nil, Nat.zero_add] at third
  have initial : initList (machine bits) (machineInput input raw) =
      state bits (some 0) none (machineInput input raw) [] [] [] 0 [] := by
    unfold initList state
    congr 1
    funext k; cases k <;> rfl
  rw [initial]
  simpa [ready, raw, two_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm] using
    runs_join (runs_join (runs_join first second) third) last

theorem load_pool (bits fuel : ℕ) (input raw : List Bool) (size : raw.length = fuel*bits+fuel) :
    let tapes := Params.ModuleSISWire.splitMachineCoins fuel bits raw
    Runs (machine bits) (initList (machine bits) (machineInput input raw))
      (ready bits input tapes.1 tapes.2) (2*input.length + 2*fuel + 4) := by
  have enough : fuel*bits ≤ raw.length := by omega
  have outer : (raw.drop (fuel*bits)).length = fuel := by simp [size]
  have block : ((raw.take (fuel*bits)).reverse).length = fuel*bits := by simp [Nat.min_eq_left enough]
  simpa only [Params.ModuleSISWire.splitMachineCoins, List.reverse_reverse, List.take_append_drop, outer] using
    load bits input (raw.drop (fuel*bits)) (raw.take (fuel*bits)).reverse (by simpa only [outer] using block)

theorem resources (bits : ℕ) :
    controlSize (machine bits) = 2*bits+56 ∧
    ∀ (fuel : ℕ) (input raw : List Bool), raw.length = fuel*bits+fuel →
      let tapes := Params.ModuleSISWire.splitMachineCoins fuel bits raw
      BytePipeline.BlockMap.Runs (machine bits)
        (initList (machine bits) (machineInput input raw))
        (ready bits input tapes.1 tapes.2) (2*input.length + 2*fuel + 4) :=
  ⟨control bits, load_pool bits⟩

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeLoader
