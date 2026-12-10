import ProtogaLattice.Proofs.Nebula.Circuit.WholeRun.RunComplete
import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.CloseComplete
import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Claim

/-!
# A reference execution as a checked step run of joined blocks and its close

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 2, unit R2. The converse
of `RunChecks.sound` at the joined level: a reference execution of `K · n` steps has `K` witnesses
of the whole-run block joined to an application's cells that the joined block accepts in turn from
the run state digest of the initial words and the start carry, and an honest close witness that the
close block accepts on the last state. The two statements pass the claim check for the execution's
initial and final words, final timestamp and memory root. The cells must be complete: wherever the
application's rows hold on a view with well-formed slots, the cells hold with some own columns.

* `RunBlock.copy_env_eq`, `RunBlock.viewEnv_copy`: copy `k` of cells that read the view sees the
  joined assignment as step `k`'s view and the copy's own columns, so the converse of
  `RunBlock.copy_viewEnv` holds.
* `RunBlock.extendBy`, `RunBlock.joined_extends`: a whole-run block witness and own columns for each
  copy make a joined witness, and complete cells extend every valid block witness to a valid joined
  one with the same whole-run part.
* `RunBlock.joined_path`, `RunBlock.joinCells_path`: a path of whole-run block witnesses is the
  whole-run part of a path of joined witnesses between the same states, which is a path of the
  block the joined cells define.
* `RunBlock.foldl_advance_idx`: each step adds one to the carry's index.
* `RunBlock.checked_complete`: the reference execution's joined step run and close pass the claim
  check.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory
open Circuit
open Fin.CommRing

local notation "Q" => fieldModulus

namespace RunBlock

variable (p : Geometry) (app : PortApp p) (n : ℕ)

/-- Copy `k` of cells that read the view sees, at each column it reads, the joined assignment as
step `k`'s decoded view and the copy's own columns. -/
theorem copy_env_eq (C : CellBlock Q) (reads : C.ReadsView p app) {k : ℕ} (hk : k ≤ n - 1)
    (z : Fin 4 → F) (ω : Fin (4 + (joined p app n C).k) → F) :
    ∀ l, ∀ t ∈ C.mats l, (joined p app n C).env z ω (cellPlace p app n C k t.2.1) =
      MemoryApp.viewEnv p app
        (RunApp.decode p app (stepWords p app n (memoryPart p app n C ω) k)).view
        (fun j => (joined p app n C).env z ω (9 + (block p app n).k + k * C.k + j)) t.2.1 := by
  intro l t ht
  have hwk : wordCount p app n ≤ (block p app n).k := Nat.le_add_right _ _
  rcases (reads l t ht).2 with h0 | ⟨h9, hsome⟩ | ⟨hlo, hhi⟩
  · rw [h0]
    show (joined p app n C).env z ω (cellPlace p app n C k 0) = 1
    rw [cellPlace, ite_eq_left (by omega), Block.env_zero]
  · obtain ⟨m, hm⟩ := Option.isSome_iff_exists.mp hsome
    obtain ⟨hw, hvar⟩ := MemoryApp.viewVar_spec p app hm
    have hpw := pull_viewVar p app hm
    have hg : RunWords.chained p app.toAppShape n k (RunWords.pull p app.toAppShape (t.2.1 - 9)) <
        wordCount p app n :=
      RunWords.chained_lt p app.toAppShape hk hpw
    rw [cellPlace, ite_eq_right (show ¬ t.2.1 < 9 by omega),
      ite_eq_left (show t.2.1 < 9 + Words.count p app.toAppShape by omega)]
    have e1 := (joined p app n C).env_witness z ω
      ⟨4 + RunWords.chained p app.toAppShape n k (RunWords.pull p app.toAppShape (t.2.1 - 9)), by
        show _ < 4 + ((block p app n).k + _); omega⟩
    rw [show 1 + 4 + (4 + RunWords.chained p app.toAppShape n k
        (RunWords.pull p app.toAppShape (t.2.1 - 9))) =
      9 + RunWords.chained p app.toAppShape n k (RunWords.pull p app.toAppShape (t.2.1 - 9))
        by omega] at e1
    rw [e1]
    unfold MemoryApp.viewEnv
    rw [ite_eq_right (show ¬ t.2.1 = 0 by omega),
      ite_eq_right (show ¬ 9 + Words.count p app.toAppShape ≤ t.2.1 by omega), ite_eq_left h9, hm]
    simp only
    rw [RunApp.decode, env_appVar _ fun i hi => view_past _ _ _ hi, Function.comp_apply, hvar]
    show _ = MemoryApp.wordOf _ (RunWords.pull p app.toAppShape (t.2.1 - 9))
    rw [wordOf_stepOf _ _ _ _ _ hpw, List.getD_eq_getElem _ _ (by rw [words_length]; exact hg)]
    simp only [words, List.getElem_ofFn]
    rfl
  · rw [cellPlace, ite_eq_right (show ¬ t.2.1 < 9 by omega),
      ite_eq_right (show ¬ t.2.1 < 9 + Words.count p app.toAppShape by omega)]
    unfold MemoryApp.viewEnv
    rw [ite_eq_right (show ¬ t.2.1 = 0 by omega), ite_eq_left hlo]

/-- The converse of `copy_viewEnv`: cells that read the view and hold at step `k`'s decoded view and
the copy's own columns hold as copy `k` at the joined assignment. -/
theorem viewEnv_copy (C : CellBlock Q) (reads : C.ReadsView p app) {k : ℕ} (hk : k ≤ n - 1)
    (z : Fin 4 → F) (ω : Fin (4 + (joined p app n C).k) → F)
    (h : C.Holds (MemoryApp.viewEnv p app
      (RunApp.decode p app (stepWords p app n (memoryPart p app n C ω) k)).view
      fun j => (joined p app n C).env z ω (9 + (block p app n).k + k * C.k + j))) :
    C.Holds fun c => (joined p app n C).env z ω (cellPlace p app n C k c) :=
  MemoryApp.holds_congr C (fun l t ht => (copy_env_eq p app n C reads hk z ω l t ht).symm) h

/-- The joined witness of a whole-run block witness `ω` and own columns `own k j` for copy `k`. -/
def extendBy (C : CellBlock Q) (ω : Fin (4 + (block p app n).k) → F) (own : ℕ → ℕ → F) :
    Fin (4 + (joined p app n C).k) → F := fun i =>
  if h : i.val < 4 + (block p app n).k then ω ⟨i.val, h⟩
  else own ((i.val - (4 + (block p app n).k)) / C.k) ((i.val - (4 + (block p app n).k)) % C.k)

variable {p app n}

theorem memoryPart_extendBy (C : CellBlock Q) (ω : Fin (4 + (block p app n).k) → F)
    (own : ℕ → ℕ → F) : memoryPart p app n C (extendBy p app n C ω own) = ω := by
  funext i
  show extendBy p app n C ω own ⟨i.val, _⟩ = ω i
  unfold extendBy
  exact dite_eq_left i.isLt

/-- At copy `k`'s own column `j`, the joined assignment of `extendBy` is `own k j`. -/
theorem env_extendBy (C : CellBlock Q) (ω : Fin (4 + (block p app n).k) → F) (own : ℕ → ℕ → F)
    (z : Fin 4 → F) {k j : ℕ} (hk : k < n) (hj : j < C.k) :
    (joined p app n C).env z (extendBy p app n C ω own) (9 + (block p app n).k + k * C.k + j) =
      own k j := by
  have sizes : (copies p app n C).k = n * C.k := (MemoryApp.copiesBy_sizes _ C n).1
  have room : k * C.k + j < n * C.k :=
    calc k * C.k + j < k * C.k + C.k := by omega
      _ = (k + 1) * C.k := by ring
      _ ≤ n * C.k := Nat.mul_le_mul_right _ hk
  have e := (joined p app n C).env_witness z (extendBy p app n C ω own)
    ⟨4 + (block p app n).k + k * C.k + j, by
      show _ < 4 + ((block p app n).k + (copies p app n C).k); omega⟩
  rw [show 1 + 4 + (4 + (block p app n).k + k * C.k + j) =
    9 + (block p app n).k + k * C.k + j by omega] at e
  rw [e]
  unfold extendBy
  rw [dite_eq_right (by simp only; omega)]
  simp only
  rw [show 4 + (block p app n).k + k * C.k + j - (4 + (block p app n).k) = j + C.k * k by
    rw [Nat.mul_comm]; omega, Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt hj,
    Nat.zero_add, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hj]

/-- Cells that read the view and are complete for the application's rows extend every valid
whole-run block witness to a valid joined witness with the same whole-run part. -/
theorem joined_extends (C : CellBlock Q) (reads : C.ReadsView p app)
    (cells : ∀ v : AppView p app.toAppShape, (∀ j, (v.ops j).WellFormed) →
      ConstraintsHold v.env app.rows → ∃ own : ℕ → F, C.Holds (MemoryApp.viewEnv p app v own))
    {z : Fin 4 → F} {ω : Fin (4 + (block p app n).k) → F} (hb : (block p app n).valid z ω) :
    ∃ ω' : Fin (4 + (joined p app n C).k) → F,
      (joined p app n C).valid z ω' ∧ memoryPart p app n C ω' = ω := by
  have sound := (block_sound p app n z ω hb).1
  have each : ∀ k, ∃ own : ℕ → F, k < n → C.Holds (MemoryApp.viewEnv p app
      (RunApp.decode p app (stepWords p app n ω k)).view own) := by
    intro k
    by_cases hk : k < n
    · obtain ⟨rows, appRows, -⟩ := sound k hk
      obtain ⟨own, h⟩ := cells _ (fun i => rows.toOpRows.wellFormed _ i) appRows
      exact ⟨own, fun _ => h⟩
    · exact ⟨fun _ => 0, fun h => absurd h hk⟩
  choose own hown using each
  refine ⟨extendBy p app n C ω own, ?_, memoryPart_extendBy C ω own⟩
  rw [joined_valid_iff, memoryPart_extendBy]
  refine ⟨hb, (MemoryApp.copiesBy_holds _ C (fun l t ht => (reads l t ht).1) _ n).1.mpr
    fun k hk => viewEnv_copy p app n C reads (by omega) z _ ?_⟩
  rw [memoryPart_extendBy]
  refine MemoryApp.holds_congr C (fun l t ht => ?_) (hown k hk)
  unfold MemoryApp.viewEnv
  split_ifs with h0 hown'
  · rfl
  · rcases (reads l t ht).2 with h0' | ⟨-, hsome⟩ | ⟨-, hhi⟩
    · exact absurd h0' h0
    · obtain ⟨m, hm⟩ := Option.isSome_iff_exists.mp hsome
      have := (MemoryApp.viewVar_spec p app hm).1
      omega
    · exact (env_extendBy C ω own z hk (by omega)).symm
  · rfl
  · rfl

/-- A path of whole-run block witnesses is the whole-run part of a path of joined witnesses between
the same states, when the cells read the view and are complete for the application's rows. -/
theorem joined_path (C : CellBlock Q) (reads : C.ReadsView p app)
    (cells : ∀ v : AppView p app.toAppShape, (∀ j, (v.ops j).WellFormed) →
      ConstraintsHold v.env app.rows → ∃ own : ℕ → F, C.Holds (MemoryApp.viewEnv p app v own)) :
    ∀ {z z' : Fin 4 → F} {ws : List (Fin (4 + (block p app n).k) → F)},
      BlockHistorySearch.Path (block p app n) z ws z' →
      ∃ ws' : List (Fin (4 + (joined p app n C).k) → F),
        BlockHistorySearch.Path (joined p app n C) z ws' z' ∧
          ws'.map (memoryPart p app n C) = ws
  | _, _, [], path => ⟨[], path, rfl⟩
  | z, _, ω :: _, ⟨hv, rest⟩ => by
    obtain ⟨ω', hv', part⟩ := joined_extends C reads cells hv
    have step : (joined p app n C).step z ω' = (block p app n).step z ω := by
      rw [← part]
      rfl
    obtain ⟨ws', path, parts⟩ := joined_path C reads cells rest
    exact ⟨ω' :: ws', ⟨hv', step ▸ path⟩, by rw [List.map_cons, part, parts]⟩

/-- A path of joined witnesses is a path of the block that the joined cells define. -/
theorem joinCells_path (C : CellBlock Q) :
    ∀ {z z' : Fin 4 → F} {ws : List (Fin (4 + (joined p app n C).k) → F)},
      BlockHistorySearch.Path (joined p app n C) z ws z' →
      BlockHistorySearch.Path (Block.ofCells (joinCells p app n C) : Block Q 4) z ws z'
  | _, _, [], path => path
  | z, _, ω :: _, ⟨hv, rest⟩ =>
    ⟨((joinCells_joined p app n C).2.2 z ω).1.mpr hv, joinCells_path C rest⟩

/-- Each step adds one to the carry's index. -/
theorem foldl_advance_idx {E Digest : Type} [CommRing E] (s : VerifierSetup E Digest) :
    ∀ (ops : List (List OpSlot)) (c : Protocols.Memory.WholeRun.Carry E Digest),
      (ops.foldl (Protocols.Memory.WholeRun.advance s) c).idx = c.idx + ops.length
  | [], _ => rfl
  | o :: rest, c => by
    rw [List.foldl_cons, foldl_advance_idx s rest, List.length_cons]
    show c.idx + 1 + rest.length = _
    omega

theorem foldl_advance_segment {E Digest : Type} [CommRing E] (s : VerifierSetup E Digest) :
    ∀ (ops : List (List OpSlot)) (c : Protocols.Memory.WholeRun.Carry E Digest),
      (ops.foldl (Protocols.Memory.WholeRun.advance s) c).segment = c.segment
  | [], _ => rfl
  | _ :: rest, _ => foldl_advance_segment s rest _

/-- Completeness of DR-037's memory run with an application's cells: on a valid plan whose geometry
fits the field, with cells that read the view and hold with some own columns wherever the
application's rows hold on a view with well-formed slots, a reference execution of `K · n` steps,
`1` to `S_max · N` of them, has `K` joined witnesses along `BlockHistorySearch.Path` from the run
state digest of the initial state and the start carry to a state `zn`, and a close witness valid
on `zn`. The step run's statement of `K` steps from the start to `zn` and the close's of one step
from `zn` to the close block's next state pass the claim check for the initial and final states,
the final timestamp and the memory root. -/
theorem checked_complete (plan : Plan) (app : PortApp plan.toGeometry) (C : CellBlock Q)
    (fieldValid : plan.toGeometry.FieldValid) (valid : plan.Valid)
    (reads : C.ReadsView plan.toGeometry app)
    (cells : ∀ v : AppView plan.toGeometry app.toAppShape, (∀ j, (v.ops j).WellFormed) →
      ConstraintsHold v.env app.rows →
        ∃ own : ℕ → F, C.Holds (MemoryApp.viewEnv plan.toGeometry app v own))
    {n K : ℕ} (hn : 0 < n) {s₀ s : app.State} {final : Machine}
    {steps : List (List (Option PortAccess))}
    (range : 1 ≤ steps.length ∧ steps.length ≤ plan.sMax * plan.n)
    (blocks : steps.length = K * n)
    (exec : Executes plan.toGeometry app.model s₀ (initialMachine plan) steps s final) :
    ∃ (ws : List (Fin (4 + (joined plan.toGeometry app n C).k) → F)) (zn : Fin 4 → F)
      (ω : Fin (4 + (CloseBlock.block plan.toGeometry app).k) → F),
      ws.length = K ∧
      BlockHistorySearch.Path (joined plan.toGeometry app n C)
        ((blockBinding plan.toGeometry app).digest s₀
          (runVector (Protocols.Memory.WholeRun.startCarry (context plan)))) ws zn ∧
      (CloseBlock.block plan.toGeometry app).valid zn ω ∧
      RunChecks plan n
        ⟨K, (blockBinding plan.toGeometry app).digest s₀
          (runVector (Protocols.Memory.WholeRun.startCarry (context plan))), zn⟩
        ⟨1, zn, (CloseBlock.block plan.toGeometry app).step zn ω⟩
        ⟨s₀, s, natWord final.ts,
          memoryRoot (context plan).hash plan.toGeometry (context plan).planDigest final.memory⟩ := by
  obtain ⟨ωs, proposal, scan, c, length, path, -, carried, accepts, ports⟩ :=
    run_complete plan app fieldValid valid hn range blocks exec
  obtain ⟨ws, path', parts⟩ := joined_path C reads cells path
  obtain ⟨c', carried', closed⟩ := accepts.terminal
  rw [carried] at carried'
  cases Option.some.inj carried'
  have out := (Protocols.Memory.WholeRun.close_eq_some.mp closed).2
  have tsEq : c.ts = final.ts := congrArg Prod.fst out
  have rootEq : c.proposed.2 =
      memoryRoot (context plan).hash plan.toGeometry (context plan).planDigest final.memory :=
    congrArg Prod.snd out
  have idxEq : c.idx = steps.length := by
    obtain ⟨-, folded⟩ := (Protocols.Memory.WholeRun.foldlM_step _ _ _ _).mp carried
    rw [← folded, foldl_advance_idx, List.length_map, ← ports, List.length_map]
    exact Nat.zero_add _
  have segmentBelow : c.segment < fieldModulus := by
    obtain ⟨-, folded⟩ := (Protocols.Memory.WholeRun.foldlM_step _ _ _ _).mp carried
    rw [← folded, foldl_advance_segment]
    show 0 < fieldModulus
    unfold fieldModulus Params.v1Modulus
    norm_num
  obtain ⟨next, last, st, -, stStep, -⟩ := executes_trace exec
  have tr : Trace plan steps (machineAt plan.toGeometry (initialMachine plan) steps) := ⟨rfl, next⟩
  have width : ∀ ports ∈ steps, ports.length = plan.bOps := fun ports mem => by
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp mem
    have := app.portsLength (stStep i hi)
    rwa [List.getD_eq_getElem _ _ hi] at this
  have tsLe := trace_ts_le width tr steps.length le_rfl
  rw [last] at tsLe
  have tsBelow : final.ts < fieldModulus :=
    calc final.ts ≤ steps.length * plan.bOps := tsLe
      _ ≤ plan.sMax * plan.n * plan.bOps := Nat.mul_le_mul_right _ range.2
      _ < 2 ^ plan.wTs := valid.timestampRange
      _ ≤ 2 ^ 62 := Geometry.wTs_small fieldValid
      _ < fieldModulus := two_pow_lt_modulus (by norm_num)
  have idxBelow : c.idx < fieldModulus := by
    rw [idxEq]
    exact lt_of_le_of_lt range.2 (runIndices_lt fieldValid.toValid)
  obtain ⟨hv, claim, -⟩ :=
    CloseBlock.block_complete plan app fieldValid closed idxBelow (tsEq ▸ tsBelow) segmentBelow s
  have hK : 1 ≤ K := by
    rcases Nat.eq_zero_or_pos K with h | h
    · rw [h, Nat.zero_mul] at blocks
      omega
    · exact h
  refine ⟨ws, _, _, by rw [← length, ← parts, List.length_map], path', hv,
    ⟨⟨hK, blocks ▸ range.2⟩, CloseBlock.ofFn_getD (runStateWords_length _ _), rfl, rfl, ?_⟩⟩
  rw [claim, tsEq, rootEq]

end RunBlock

end ProtogaLattice.Exec.Memory.WholeRun
