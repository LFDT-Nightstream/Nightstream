import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Rows

/-!
# One whole-run step's rows refine `WholeRun.step`

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. The rows of one step,
on its decoded input carry, open the run exactly at index `0` and then advance the carry by the
step's operation slots (`WholeRun.openArm`, `WholeRun.step`).

* `RunRowsHold.arm`: the open flag is `1` exactly when the input index is `0`.
* `RunRowsHold.opened`: the open arm on the decoded input carry and the step's proposal is the
  carry that the step's products and challenge start from (`RunView.runStart`). From the start
  carry it is `openCarry` (`RunRowsHold.opened_start`); at a positive index it is the input carry
  (`RunRowsHold.opened_continue`).
* `RunRowsHold.stepped`: on that carry, the operation rows give `OpsRows`, and `WholeRun.step` is
  `advance` to the decoded output carry, when the input timestamp is below `2 ^ W_ts` and the
  input index below `q − 1`.
* `RunRowsHold.invoke`: so the step's call maps the decoded input carry to the decoded output
  carry.
* `RunApp.refines`: the step relation refines the whole-run step with one call a witness, from the
  carries whose timestamp is below `2 ^ W_ts`, with index budget `q − 1`.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory
open Fin.CommRing

/-- The invariant of a run carry between steps: its timestamp is below `2 ^ W_ts`. -/
def RunReach (p : Geometry) (c : RunCarry) : Prop := c.ts < 2 ^ p.wTs

theorem run_ext {c c' : RunCarry} (idx : c.idx = c'.idx) (ts : c.ts = c'.ts)
    (eta : c.eta = c'.eta) (read : c.read = c'.read) (write : c.write = c'.write)
    (proposed : c.proposed = c'.proposed) (seenOps : c.seenOps = c'.seenOps)
    (segment : c.segment = c'.segment) (opening : c.opening = c'.opening) : c = c' := by
  cases c
  cases c'
  simp_all

namespace RunView

variable {p : Geometry} {a : AppShape} (w : StepWitness p a)

open StepWitness (carryDigest)

/-- The carry after the open arm, read from the witness: the input index and timestamp, the
challenge that the step uses, its start products, its proposal, its chain start, and the input
segment index and opening root. -/
def runStart : RunCarry :=
  ⟨(w.cIn 1).val, (w.cIn 2).val, w.eta, fun c => w.startProduct (6 + c.val),
    fun c => w.startProduct (9 + c.val), (carryDigest w.carryOut 18, carryDigest w.carryOut 22),
    w.previousDigest 0, (w.cIn 0).val, carryDigest w.carryIn 38⟩

theorem keep_cIn {i : ℕ} (hi : i < 28) : runIn w ⟨i, hi⟩ = w.cIn (RunWords.keep i) := rfl

theorem runInCarry_idx : (runInCarry w).idx = (w.cIn 1).val := rfl

theorem runInCarry_ts : (runInCarry w).ts = (w.cIn 2).val := rfl

theorem runInCarry_eta : (runInCarry w).eta = fun c => w.cIn (3 + c.val) := by
  funext c
  fin_cases c <;> rfl

theorem runInCarry_read : (runInCarry w).read = fun c => w.cIn (6 + c.val) := by
  funext c
  fin_cases c <;> rfl

theorem runInCarry_write : (runInCarry w).write = fun c => w.cIn (9 + c.val) := by
  funext c
  fin_cases c <;> rfl

theorem runInCarry_proposed :
    (runInCarry w).proposed = (carryDigest w.carryIn 18, carryDigest w.carryIn 22) := by
  refine Prod.ext (funext fun i => ?_) (funext fun i => ?_) <;> fin_cases i <;> rfl

theorem runInCarry_seenOps : (runInCarry w).seenOps = carryDigest w.carryIn 26 := by
  funext i
  fin_cases i <;> rfl

theorem runInCarry_segment : (runInCarry w).segment = (w.cIn 0).val := rfl

theorem runInCarry_opening : (runInCarry w).opening = carryDigest w.carryIn 38 := by
  funext i
  fin_cases i <;> rfl

theorem runOutCarry_eq : runOutCarry w =
    ⟨(w.cOut 1).val, (w.cOut 2).val, w.eta, fun c => w.cOut (6 + c.val),
      fun c => w.cOut (9 + c.val), (carryDigest w.carryOut 18, carryDigest w.carryOut 22),
      carryDigest w.carryOut 26, (w.cOut 0).val, carryDigest w.carryOut 38⟩ := by
  apply run_ext
  · rfl
  · rfl
  · funext c; fin_cases c <;> rfl
  · funext c; fin_cases c <;> rfl
  · funext c; fin_cases c <;> rfl
  · refine Prod.ext (funext fun i => ?_) (funext fun i => ?_) <;> fin_cases i <;> rfl
  · funext i; fin_cases i <;> rfl
  · rfl
  · funext i; fin_cases i <;> rfl

end RunView

end ProtogaLattice.Exec.Memory.WholeRun

namespace ProtogaLattice.Exec.Memory.StepWitness

open ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.WholeRun (openArm openCarry openArm_start)
open ProtogaLattice.Exec.Memory.WholeRun
open ProtogaLattice.Exec.Memory.WholeRun.RunView
open Fin.CommRing

variable {p : Geometry} {a : AppShape} {w : StepWitness p a} {zIn : List F}

theorem mul_eq_zero_iff (x y : F) : x * y = 0 ↔ x = 0 ∨ y = 0 := by
  let : Fact (Nat.Prime fieldModulus) := ⟨Params.v1_prime⟩
  have key : ∀ x y : ZMod fieldModulus, x * y = 0 ↔ x = 0 ∨ y = 0 := fun x y => mul_eq_zero
  exact key x y

/-- The open flag is `1` exactly when the input index is `0`. -/
theorem RunPolyRows.arm (rows : w.RunPolyRows) :
    (w.cIn 1 = 0 ∧ w.isOpen = 1) ∨ (w.cIn 1 ≠ 0 ∧ w.isOpen = 0) := by
  have bit : IsBit w.isOpen := (mul_sub_one_eq_zero_iff _).mp (by
    linear_combination (-w.openInverse) * rows.openZero + w.isOpen * rows.openTest)
  rcases bit with zero | one
  · refine Or.inr ⟨fun idx => ?_, zero⟩
    have test := rows.openTest
    rw [idx, zero, zero_mul, sub_zero] at test
    exact absurd test (by decide)
  · refine Or.inl ⟨?_, one⟩
    have row := rows.openZero
    rw [one, mul_one] at row
    exact row

theorem val_ne_zero {x : F} (h : x ≠ 0) : x.val ≠ 0 := fun zero => h (Fin.ext zero)

theorem previousDigest_zero (i : Fin 4) : w.previousDigest 0 i = w.seenPrev ⟨i.val, by omega⟩ := by
  simp only [previousDigest, dite_eq_left (show 0 + i.val < 12 by omega)]
  congr 1
  exact Fin.ext (by simp)

/-- The open arm on the decoded input carry and the step's proposal is the carry that the step
starts from. -/
theorem RunRowsHold.opened (rows : w.RunRowsHold zIn) :
    openArm (setup p) (runInCarry w) w.proposals = runStart w := by
  rcases rows.arm with ⟨idx, opens⟩ | ⟨idx, continues⟩
  · have zero : (runInCarry w).idx = 0 := by rw [runInCarry_idx, idx]; rfl
    rw [openArm, ite_eq_left zero]
    have proposedOut : ∀ i : Fin 8, carryWord w.carryOut (18 + i) = w.proposal i := fun i => by
      simpa [opens, cOut] using rows.proposed i
    have etaOut : ∀ i : Fin 3, w.eta i = w.etaFresh i := fun i => by
      simpa [opens, eta] using rows.eta i
    have seenStart : ∀ i : Fin 4, w.previousDigest 0 i = headerWords p i := fun i => by
      rw [previousDigest_zero]
      simpa [opens] using rows.seenPrev i
    apply run_ext
    · rfl
    · rfl
    · show etaChallenges ⟨planDigest p, (runInCarry w).segment, w.proposalDigest 0,
        (runInCarry w).opening, w.proposalDigest 4⟩ = w.eta
      rw [runInCarry_segment, runInCarry_opening, rows.freshEta]
      funext i
      exact (etaOut i).symm
    · funext c
      exact (startProduct_open w _ opens).symm
    · funext c
      exact (startProduct_open w _ opens).symm
    · show (w.proposalDigest 0, w.proposalDigest 4) =
        (carryDigest w.carryOut 18, carryDigest w.carryOut 22)
      congr 1 <;> funext i <;> simp only [proposalDigest, carryDigest]
      · rw [dite_eq_left (by omega), ← proposedOut]
        simp
      · rw [dite_eq_left (by omega), ← proposedOut]
        simp only
        congr 1
        omega
    · show hash (.header .ops (planDigest p)) = w.previousDigest 0
      funext i
      rw [seenStart, headerWords, ite_eq_left (by omega)]
      congr 1
      exact Fin.ext (by simp [Nat.mod_eq_of_lt i.isLt])
    · rfl
    · exact runInCarry_opening w
  · have positive : (runInCarry w).idx ≠ 0 := by rw [runInCarry_idx]; exact val_ne_zero idx
    rw [openArm, ite_eq_right positive]
    have proposedOut : ∀ i : Fin 8, carryWord w.carryOut (18 + i) = carryWord w.carryIn (18 + i) :=
      fun i => by simpa [continues, cOut, cIn] using rows.proposed i
    have etaOut : ∀ i : Fin 3, w.eta i = carryWord w.carryIn (3 + i) :=
      fun i => by simpa [continues, eta, cIn] using rows.eta i
    have seenStart : ∀ i : Fin 4, w.previousDigest 0 i = carryWord w.carryIn (26 + i) := fun i => by
      rw [previousDigest_zero]
      simpa [continues, cIn] using rows.seenPrev i
    apply run_ext
    · rfl
    · rfl
    · rw [runInCarry_eta]
      funext i
      exact (etaOut i).symm
    · rw [runInCarry_read]
      funext c
      exact (startProduct_continue w _ continues).symm
    · rw [runInCarry_write]
      funext c
      exact (startProduct_continue w _ continues).symm
    · rw [runInCarry_proposed]
      show (carryDigest w.carryIn 18, carryDigest w.carryIn 22) =
        (carryDigest w.carryOut 18, carryDigest w.carryOut 22)
      congr 1 <;> funext i <;> simp only [carryDigest]
      · exact (proposedOut ⟨i, by omega⟩).symm
      · have := proposedOut ⟨4 + i, by omega⟩
        simp only [show 18 + (4 + (i : ℕ)) = 22 + i by omega] at this
        exact this.symm
    · rw [runInCarry_seenOps]
      funext i
      exact (seenStart i).symm
    · rfl
    · exact runInCarry_opening w

/-- From the start carry, the open arm is the run's open on the step's proposal. -/
theorem RunRowsHold.opened_start {plan : Plan} {w : StepWitness plan.toGeometry a}
    (rows : w.RunRowsHold zIn)
    (start : runInCarry w = Protocols.Memory.WholeRun.startCarry (context plan)) :
    runStart w = openCarry (context plan) w.proposals := by
  rw [← rows.opened, start]
  exact openArm_start (context plan) w.proposals

/-- At a positive index, the open arm keeps the input carry. -/
theorem RunRowsHold.opened_continue (rows : w.RunRowsHold zIn) (positive : (runInCarry w).idx ≠ 0) :
    runStart w = runInCarry w := by
  rw [← rows.opened, openArm, ite_eq_right positive]

/-- On the carry the step starts from, the operation rows hold, and the step's `advance` is the
decoded output carry. -/
theorem RunRowsHold.advanced (valid : p.FieldValid) (rows : w.RunRowsHold zIn)
    (tsRange : (w.cIn 2).val < 2 ^ p.wTs) (idxRange : (w.cIn 1).val + 1 < fieldModulus) :
    Protocols.Memory.WholeRun.OpsRows p (runStart w).ts w.records.ops ∧
      Protocols.Memory.WholeRun.advance (setup p) (runStart w) w.records.ops = runOutCarry w := by
  have stepRows := rows.stepRows w valid tsRange
  refine ⟨(Protocols.Memory.WholeRun.stepRows_iff.mp stepRows).1, ?_⟩
  have opsLength : w.records.ops.length = p.bOps := by simp [records]
  have boundary := rows.boundary w valid tsRange
  have out := rows.productsOut
  rw [runOutCarry_eq]
  apply run_ext
  · show (w.cIn 1).val + 1 = (w.cOut 1).val
    rw [rows.idxOut, ← natWord_of_val (w.cIn 1), ← natWord_one, ← natWord_add,
      natWord_val idxRange, natWord_of_val]
  · show (w.cIn 2).val + activeLength w.records.ops = (w.cOut 2).val
    rw [boundary.2, natWord_val (lt_of_lt_of_le boundary.1
      (le_trans (Geometry.wTs_small valid) (two_pow_lt_modulus (by norm_num)).le))]
    rfl
  · rfl
  · funext c
    show w.startProduct (6 + c.val) *
        (opsFactors p w.eta (w.cIn 2).val w.records.ops).1 c = w.cOut (6 + c.val)
    rw [(opsFactors_apply _ _ _ _ c).1, (out c).1, rows.readProducts w valid c p.bOps le_rfl,
      List.take_of_length_le opsLength.le]
  · funext c
    show w.startProduct (9 + c.val) *
        (opsFactors p w.eta (w.cIn 2).val w.records.ops).2 c = w.cOut (9 + c.val)
    rw [(opsFactors_apply _ _ _ _ c).2, (out c).2, rows.writeProducts w valid tsRange c p.bOps le_rfl,
      List.take_of_length_le opsLength.le]
  · rfl
  · show hash (.chain .ops (w.cIn 1).val (w.previousDigest 0) (pack (opsLane p w.records.ops))) =
      carryDigest w.carryOut 26
    rw [rows.chainOps, chainLink_eq _ _ _ (rows.opsLaneBits_bits w), opsLane_records]
  · show (w.cIn 0).val = (w.cOut 0).val
    rw [rows.segmentOut]
  · funext i
    exact (rows.openingOut i).symm

/-- The rows of SuperNeo's SPEC.md section 7.3 hold on the step's slots, so `WholeRun.step`
runs, to the decoded output carry. -/
theorem RunRowsHold.stepped (valid : p.FieldValid) (rows : w.RunRowsHold zIn)
    (tsRange : (w.cIn 2).val < 2 ^ p.wTs) (idxRange : (w.cIn 1).val + 1 < fieldModulus) :
    Protocols.Memory.WholeRun.step (setup p) (runStart w) w.records.ops = some (runOutCarry w) := by
  obtain ⟨holds, advanced⟩ := rows.advanced valid tsRange idxRange
  unfold Protocols.Memory.WholeRun.step
  rw [← advanced]
  exact ite_eq_left holds

/-- One call of the step maps the decoded input carry to the decoded output carry, whose timestamp
is below `2 ^ W_ts`. -/
theorem RunRowsHold.invoke {σ : Type} (valid : p.FieldValid) (rows : w.RunRowsHold zIn)
    (reach : RunReach p (runInCarry w)) (idxRange : (runInCarry w).idx + 1 < fieldModulus) (next : σ) :
    Protocols.Memory.WholeRun.invoke (setup p) (runInCarry w) ⟨w.proposals, w.records.ops, next⟩ =
        some (runOutCarry w) ∧ RunReach p (runOutCarry w) := by
  have tsRange : (w.cIn 2).val < 2 ^ p.wTs := reach
  refine ⟨?_, ?_⟩
  · rw [Protocols.Memory.WholeRun.invoke]
    show Protocols.Memory.WholeRun.step _ (openArm _ _ w.proposals) _ = _
    rw [rows.opened]
    exact rows.stepped valid tsRange idxRange
  · have boundary := rows.boundary w valid tsRange
    show (w.cOut 2).val < 2 ^ p.wTs
    rw [boundary.2, natWord_val (lt_of_lt_of_le boundary.1
      (le_trans (Geometry.wTs_small valid) (two_pow_lt_modulus (by norm_num)).le))]
    exact boundary.1

end ProtogaLattice.Exec.Memory.StepWitness

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.WholeRun (Binding RunStep StepRefines)
open Fin.CommRing

/-! ### The step relation refines the whole-run step -/

namespace RunApp

variable (p : Geometry) (app : PortApp p)

/-- The state digest of the application words and the 28 carry words. -/
def binding : Binding (Fin 3 → F) Digest (Fin app.width → F) (Fin 28 → F) (List F) :=
  ⟨fun s c => runStateWords (List.ofFn s) (List.ofFn c), decodeRunCarry⟩

/-- What a witness value list reads as: one call. -/
def read (witness : List F) : RunStep (Fin app.width → F) (Fin 28 → F) Digest :=
  let w := decode p app witness
  ⟨w.appIn, RunView.runIn w, [⟨w.proposals, w.records.ops, w.appOut⟩], w.appOut, RunView.runOut w⟩

theorem appOut_eq (witness : List F) :
    (decode p app witness).appOut =
      fun k : Fin app.width => MemoryApp.wordOf witness (RunWords.appOut p app.toAppShape k) := by
  funext k
  show MemoryApp.wordOf witness (RunWords.pull p app.toAppShape (Words.appOut p app.toAppShape k)) = _
  rw [RunWords.pull_appOut p app.toAppShape k.isLt]

theorem runOut_eq (witness : List F) :
    RunView.runOut (decode p app witness) =
      fun k : Fin 28 => MemoryApp.wordOf witness (RunWords.carryOut k) := by
  funext k
  have keep := RunWords.keep_lt k.isLt
  show StepWitness.carryWord _ (RunWords.keep k) = _
  rw [StepWitness.carryWord, dite_eq_left keep]
  show MemoryApp.wordOf witness (RunWords.pull p app.toAppShape (Words.carryOut (RunWords.keep k))) = _
  rw [RunWords.pull_carryOut p app.toAppShape k.isLt]

theorem runIn_eq (witness : List F) :
    RunView.runIn (decode p app witness) =
      fun k : Fin 28 => MemoryApp.wordOf witness (RunWords.carryIn k) := by
  funext k
  have keep := RunWords.keep_lt k.isLt
  show StepWitness.carryWord _ (RunWords.keep k) = _
  rw [StepWitness.carryWord, dite_eq_left keep]
  show MemoryApp.wordOf witness (RunWords.pull p app.toAppShape (Words.carryIn (RunWords.keep k))) = _
  rw [RunWords.pull_carryIn p app.toAppShape k.isLt]

theorem appIn_eq (witness : List F) :
    (decode p app witness).appIn =
      fun k : Fin app.width => MemoryApp.wordOf witness (RunWords.appIn p k) := by
  funext k
  show MemoryApp.wordOf witness (RunWords.pull p app.toAppShape (Words.appIn p k)) = _
  rw [RunWords.pull_appIn p app.toAppShape k.isLt]

theorem step_eq (input witness : List F) :
    step p app input witness = (binding p app).digest (read p app witness).appOut
      (read p app witness).carryOut := by
  show _ = runStateWords _ _
  rw [step]
  congr 2
  · exact (appOut_eq p app witness).symm
  · exact (runOut_eq p app witness).symm

theorem ports_ops {a : AppShape} (w : StepWitness p a) :
    (w.records.ops.map OpSlot.port) = List.ofFn fun j => (w.ops j).decode.port := by
  simp [StepWitness.records_ops, List.map_ofFn, Function.comp_def]

/-- The step relation refines the whole-run step with one call a witness, from the carries whose
timestamp is below `2 ^ W_ts`, with index budget `q − 1`. -/
theorem refines (plan : Plan) (app : PortApp plan.toGeometry) (valid : plan.toGeometry.FieldValid) :
    StepRefines (context plan) app.model (binding plan.toGeometry app) 1 (fieldModulus - 1)
      (RunApp.valid plan.toGeometry app) (step plan.toGeometry app) (read plan.toGeometry app)
      (RunReach plan.toGeometry) where
  start := Nat.two_pow_pos _
  opens := fun _ _ holds => holds.1.stateIn.symm
  holds := by
    intro z ω holds reach budget
    obtain ⟨rows, appRows, -⟩ := holds
    have budget' : (RunView.runInCarry (decode plan.toGeometry app ω)).idx + 1 ≤
        fieldModulus - 1 := budget
    have invoked := rows.invoke valid reach (by unfold fieldModulus at *; omega)
      (decode plan.toGeometry app ω).appOut
    refine ⟨⟨step_eq plan.toGeometry app z ω, rfl, ?_, ?_⟩, invoked.2⟩
    · show List.foldlM _ _ [_] = _
      rw [List.foldlM_cons]
      exact (congrArg (fun o => Option.bind o some) invoked.1).trans (Option.bind_some _ _)
    · show app.model.Step (decode plan.toGeometry app ω).appIn
        (List.map OpSlot.port (decode plan.toGeometry app ω).records.ops)
        (decode plan.toGeometry app ω).appOut ∧ _ = _
      refine ⟨?_, rfl⟩
      rw [ports_ops]
      exact app.sound valid _ (fun j => rows.toOpRows.wellFormed _ j) appRows

end RunApp

end ProtogaLattice.Exec.Memory.WholeRun
