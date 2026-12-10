import ProtogaLattice.Proofs.Nebula.Circuit.WholeRun.HonestRows

/-!
# The honest witness satisfies the whole-run step relation

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1.

* `StepWitness.OpRows.of_agree`: the operation rows read only the slots, the timestamp bits, the
  running products, the input and output timestamps, the challenge and the start products.
* `RunHonest.opRows`: the operation rows of the honest witness (`RunHonest.witness_opRows`) hold on
  its step words.
* `RunApp.complete`: a call that `WholeRun.invoke` accepts from a carry whose index and segment are
  below `q`, with one application step on its ports, has step words that satisfy `RunApp.valid` on
  the input state digest, whose next state is the output state digest, and which read as the call.
-/

namespace ProtogaLattice.Exec.Memory.StepWitness

open ProtogaLattice.Protocols.Memory

variable {p : Geometry} {a : AppShape} {w w' : StepWitness p a}

/-- The running products of two witnesses agree when their products and start products agree. -/
theorem opsProductAfter_of_agree (opsProducts : w.opsProducts = w'.opsProducts)
    (start : ∀ pair < 2, ∀ copy < 3,
      w.startProduct (6 + 3 * pair + copy) = w'.startProduct (6 + 3 * pair + copy))
    {pair copy : ℕ} (hp : pair < 2) (hc : copy < 3) (k : ℕ) :
    w.opsProductAfter pair copy k = w'.opsProductAfter pair copy k := by
  unfold opsProductAfter
  split_ifs
  · exact start pair hp copy hc
  · rw [opsProducts]
  · rfl

/-- The operation rows of `w'` hold on `w` when the two agree on what the rows read. -/
theorem OpRows.of_agree (rows : w'.OpRows) (ops : w.ops = w'.ops) (tsBits : w.tsBits = w'.tsBits)
    (opsProducts : w.opsProducts = w'.opsProducts) (tsIn : w.cIn 2 = w'.cIn 2)
    (tsOut : w.cOut 2 = w'.cOut 2) (eta : ∀ c, w.eta c = w'.eta c)
    (start : ∀ pair < 2, ∀ copy < 3,
      w.startProduct (6 + 3 * pair + copy) = w'.startProduct (6 + 3 * pair + copy)) :
    w.OpRows := by
  have pad : w.pad = w'.pad := funext fun j => by simp only [StepWitness.pad, ops]
  have cnt : w.cntBefore = w'.cntBefore := funext fun k => by simp only [cntBefore, pad]
  have wt : w.wt = w'.wt := funext fun j => by simp only [StepWitness.wt, tsIn, cnt]
  have gated : w.gatedWt = w'.gatedWt := funext fun j => by
    simp only [StepWitness.gatedWt, pad, wt]
  have global : w.globalIndex = w'.globalIndex := funext fun j => by
    simp only [StepWitness.globalIndex, StepWitness.addr, StepWitness.isRam, ops]
  have after := fun pair hp copy hc => opsProductAfter_of_agree opsProducts start (pair := pair)
    (copy := copy) hp hc
  exact {
    opsBits := fun j => by rw [ops]; exact rows.opsBits j
    diffBits := fun j => by rw [ops]; exact rows.diffBits j
    tsBits := fun k => by rw [tsBits]; exact rows.tsBits k
    readKeeps := fun j => by
      simpa only [StepWitness.isWrite, StepWitness.vw, StepWitness.vr, ops] using rows.readKeeps j
    fresh := fun j => by
      simpa only [pad, wt, StepWitness.rt, StepWitness.diff, ops] using rows.fresh j
    noRomWrite := fun j => by
      simpa only [StepWitness.isWrite, StepWitness.isRam, ops] using rows.noRomWrite j
    romRange := fun j k high => by
      simpa only [StepWitness.isRam, ops] using rows.romRange j k high
    ramRange := fun j k high => by
      simpa only [StepWitness.isRam, ops] using rows.ramRange j k high
    padZero := fun j => by simpa only [pad, ops] using rows.padZero j
    readProduct := fun j c => by
      rw [after 0 (by decide) c c.isLt, after 0 (by decide) c c.isLt, eta, global]
      simpa only [StepWitness.rt, StepWitness.vr, ops] using rows.readProduct j c
    writeProduct := fun j c => by
      rw [after 1 (by decide) c c.isLt, after 1 (by decide) c c.isLt, eta, global, gated]
      simpa only [StepWitness.vw, ops] using rows.writeProduct j c
    tsOut := by rw [tsOut, tsIn, cnt]; exact rows.tsOut
    tsRange := by rw [tsOut, tsBits]; exact rows.tsRange }

end ProtogaLattice.Exec.Memory.StepWitness

namespace ProtogaLattice.Exec.Memory.WholeRun.RunHonest

open ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.WholeRun (Call openArm OpsRows)
open Fin.CommRing

variable {p : Geometry} {c : RunCarry} {σ : Type} {call : Call σ Digest}

/-- `invoke` accepts a call exactly through its operation rows, and returns `stepped`. -/
theorem invoke_eq {c' : RunCarry}
    (accepts : Protocols.Memory.WholeRun.invoke (setup p) c call = some c') :
    OpsRows p c.ts call.ops ∧ c' = stepped p c call := by
  unfold Protocols.Memory.WholeRun.invoke Protocols.Memory.WholeRun.step at accepts
  split_ifs at accepts with rows
  have ts : (opened p c call).ts = c.ts := opened_ts
  exact ⟨ts ▸ rows, (Option.some.inj accepts).symm⟩

/-! ### The step's words -/

variable {app : PortApp p} (s : Fin app.width → F) (next : Fin app.width → F)
  (priv : Fin app.aux → F)

local notation "W" => witness p c call s next priv
local notation "D" =>
  RunApp.decode p app (StepWitness.runWords (witness p c call s next priv))

theorem cIn_val {k : ℕ} (kept : RunWords.CarryKept k) :
    (D).cIn k = stepCarry c ⟨k, by unfold RunWords.CarryKept at kept; omega⟩ :=
  (decode_cIn (W) kept).trans (StepWitness.cIn_eq _ _)

theorem cOut_val {k : ℕ} (kept : RunWords.CarryKept k) :
    (D).cOut k = stepCarry (stepped p c call) ⟨k, by unfold RunWords.CarryKept at kept; omega⟩ :=
  (decode_cOut (W) kept).trans (StepWitness.cOut_eq _ _)

theorem isOpen_val : (D).isOpen = bitWord (decide (c.idx = 0)) := decode_isOpen (W)

theorem startProduct_val {k : ℕ} (kept : RunWords.CarryKept k) :
    (D).startProduct k =
      bitWord (decide (c.idx = 0)) + (1 - bitWord (decide (c.idx = 0))) *
        stepCarry c ⟨k, by unfold RunWords.CarryKept at kept; omega⟩ := by
  rw [StepWitness.startProduct, isOpen_val, cIn_val s next priv kept]

theorem eta_val (copy : Fin 3) : (D).eta copy = (opened p c call).eta copy := by
  show (D).cOut (3 + copy.val) = _
  rw [cOut_val s next priv (by unfold RunWords.CarryKept; omega)]
  exact stepCarry_eta _ copy

/-- The step's start products are the honest witness's. -/
theorem start_agree : ∀ pair < 2, ∀ copy < 3,
    (D).startProduct (6 + 3 * pair + copy) = (W).startProduct (6 + 3 * pair + copy) := by
  intro pair hp copy hc
  rw [StepWitness.startProduct, StepWitness.startProduct, decode_isOpen, decode_cIn (W) (by unfold RunWords.CarryKept; omega)]

/-- The operation rows hold on the step's words. -/
theorem opRows (valid : p.FieldValid) (rows : OpsRows p c.ts call.ops) : (D).OpRows :=
  (witness_opRows s next priv valid rows).of_agree (decode_ops (W)) (decode_tsBits (W))
    (decode_opsProducts (W)) (decode_cIn (W) (by unfold RunWords.CarryKept; omega)) (decode_cOut (W) (by unfold RunWords.CarryKept; omega))
    (fun copy => decode_cOut (W) (by unfold RunWords.CarryKept; omega)) (start_agree s next priv)

theorem natWord_ne_zero {k : ℕ} (small : k < fieldModulus) (positive : k ≠ 0) : natWord k ≠ 0 :=
  fun zero => positive (natWord_injective small (lt_of_le_of_lt (Nat.zero_le k) small)
    (zero.trans natWord_zero.symm))

set_option maxRecDepth 2000 in
theorem runIn_val : RunView.runIn (D) = runVector c := by
  rw [decode_runIn]
  funext i
  fin_cases i <;> rfl

set_option maxRecDepth 2000 in
theorem runOut_val : RunView.runOut (D) = runVector (stepped p c call) := by
  rw [decode_runOut]
  funext i
  fin_cases i <;> rfl

theorem proposals_val : (D).proposals = call.proposal := by
  refine Prod.ext (funext fun i => ?_) (funext fun i => ?_) <;>
    simp only [StepWitness.proposals, StepWitness.proposalDigest, decode_proposal] <;>
    fin_cases i <;> rfl

theorem records_val (rows : OpsRows p c.ts call.ops) : (D).records.ops = call.ops := by
  rw [StepWitness.records_ops, decode_ops]
  exact witness_records s next priv rows

/-- The polynomial rows of the step hold on the honest step words. -/
theorem polyRows (valid : p.FieldValid) (idx : c.idx < fieldModulus)
    (rows : OpsRows p c.ts call.ops) : (D).RunPolyRows :=
  { opRows s next priv valid rows with
    openZero := by
      rw [cIn_val s next priv (by unfold RunWords.CarryKept; omega), isOpen_val]
      show natWord c.idx * bitWord (decide (c.idx = 0)) = 0
      by_cases zero : c.idx = 0
      · simp [zero, natWord_zero]
      · simp [zero, bitWord]
    openTest := by
      rw [cIn_val s next priv (by unfold RunWords.CarryKept; omega), isOpen_val, decode_openInverse]
      show natWord c.idx * fieldInverse (natWord c.idx) = 1 - bitWord (decide (c.idx = 0))
      by_cases zero : c.idx = 0
      · simp [zero, natWord_zero, bitWord]
      · rw [mul_fieldInverse (natWord_ne_zero idx zero)]
        simp [zero, bitWord]
    seenPrev := fun i => by
      rw [decode_seenPrev (W) i.isLt, isOpen_val, cIn_val s next priv (by unfold RunWords.CarryKept; omega)]
      show stepCarry (opened p c call) ⟨26 + i.val, by omega⟩ = _
      rw [stepCarry_seenOps, stepCarry_seenOps]
      by_cases zero : c.idx = 0
      · have opens : bitWord (decide (c.idx = 0)) = 1 := by simp [zero, bitWord]
        rw [opens, sub_self, zero_mul, add_zero, one_mul]
        show (openArm (setup p) c call.proposal).seenOps i = _
        rw [openArm, ite_eq_left zero, headerWords, ite_eq_left i.isLt]
        show hash (.header .ops (planDigest p)) i = _
        congr 1
        exact Fin.ext (by simp [Nat.mod_eq_of_lt i.isLt])
      · have continues : bitWord (decide (c.idx = 0)) = 0 := by simp [zero, bitWord]
        rw [continues, sub_zero, one_mul, zero_mul, zero_add]
        show (opened p c call).seenOps i = c.seenOps i
        rw [opened_continue zero]
    proposed := fun i => by
      rw [cOut_val s next priv (by unfold RunWords.CarryKept; omega), isOpen_val, decode_proposal,
        cIn_val s next priv (by unfold RunWords.CarryKept; omega), stepCarry_proposed, stepCarry_proposed]
      show (if h : i.val < 4 then (opened p c call).proposed.1 ⟨i.val, h⟩
          else (opened p c call).proposed.2 ⟨i.val - 4, by omega⟩) =
        bitWord (decide (c.idx = 0)) * (if h : i.val < 4 then call.proposal.1 ⟨i.val, h⟩
          else call.proposal.2 ⟨i.val - 4, by omega⟩) +
        (1 - bitWord (decide (c.idx = 0))) * (if h : i.val < 4 then c.proposed.1 ⟨i.val, h⟩
          else c.proposed.2 ⟨i.val - 4, by omega⟩)
      by_cases zero : c.idx = 0
      · have opens : bitWord (decide (c.idx = 0)) = 1 := by simp [zero, bitWord]
        rw [opens, sub_self, zero_mul, add_zero, one_mul]
        unfold opened
        rw [openArm, ite_eq_left zero]
      · have continues : bitWord (decide (c.idx = 0)) = 0 := by simp [zero, bitWord]
        rw [continues, sub_zero, one_mul, zero_mul, zero_add, opened_continue zero]
    eta := fun i => by
      show (D).eta i = _
      rw [eta_val, isOpen_val, decode_etaFresh, cIn_val s next priv (by unfold RunWords.CarryKept; omega),
        stepCarry_eta]
      by_cases zero : c.idx = 0
      · have opens : bitWord (decide (c.idx = 0)) = 1 := by simp [zero, bitWord]
        rw [opens, sub_self, zero_mul, add_zero, one_mul]
        unfold opened
        rw [openArm, ite_eq_left zero]
        rfl
      · have continues : bitWord (decide (c.idx = 0)) = 0 := by simp [zero, bitWord]
        rw [continues, sub_zero, one_mul, zero_mul, zero_add, opened_continue zero]
    idxOut := by
      rw [cOut_val s next priv (by unfold RunWords.CarryKept; omega), cIn_val s next priv (by unfold RunWords.CarryKept; omega)]
      show natWord (stepped p c call).idx = natWord c.idx + 1
      rw [stepped_idx, natWord_add, natWord_one]
    productsOut := fun copy => by
      have after := fun pair hp => StepWitness.opsProductAfter_of_agree (w' := W)
        (decode_opsProducts (W)) (start_agree s next priv) (pair := pair) (copy := copy) hp
        copy.isLt p.bOps
      obtain ⟨read, write⟩ := productsOut_row s next priv rows copy
      rw [after 0 (by decide), after 1 (by decide), ← read, ← write]
      exact ⟨decode_cOut (W) (by unfold RunWords.CarryKept; omega),
        decode_cOut (W) (by unfold RunWords.CarryKept; omega)⟩
    segmentOut := by
      rw [cOut_val s next priv (by unfold RunWords.CarryKept; omega),
        cIn_val s next priv (by unfold RunWords.CarryKept; omega), stepCarry_segment,
        stepCarry_segment, stepped_segment]
    openingOut := fun i => by
      rw [cOut_val s next priv (by unfold RunWords.CarryKept; omega),
        cIn_val s next priv (by unfold RunWords.CarryKept; omega), stepCarry_opening,
        stepCarry_opening, stepped_opening] }

/-- Every check of the step holds on the honest step words, from the input state digest. -/
theorem rowsHold (valid : p.FieldValid) (idx : c.idx < fieldModulus)
    (segment : c.segment < fieldModulus) (rows : OpsRows p c.ts call.ops) :
    (D).RunRowsHold (runStateWords (List.ofFn s) (List.ofFn (runVector c))) :=
  have lanes : (D).opsLaneBits = (opsLane p call.ops).map bitWord := by
    show (List.ofFn fun j => ((D).ops j).lane).flatten = _
    rw [decode_ops]
    exact opsLaneBits_eq s next priv rows
  have small : c.ts < fieldModulus := lt_of_lt_of_le (lt_of_le_of_lt (Nat.le_add_right _ _)
    rows.boundary) ((Geometry.wTs_small valid).trans (two_pow_lt_modulus (by norm_num)).le)
  { polyRows s next priv valid idx rows with
    chainOps := by
      rw [chainLink_eq _ _ _ (by rw [lanes]; exact bitWord_bits), lanes, map_toBool_bitWord]
      have out : StepWitness.carryDigest (D).carryOut 26 = (stepped p c call).seenOps :=
        funext fun i => by
          show (D).cOut (26 + i) = _
          rw [cOut_val s next priv (by unfold RunWords.CarryKept; omega)]
          exact stepCarry_seenOps _ i
      have previous : (D).previousDigest 0 = (opened p c call).seenOps := funext fun i => by
        rw [StepWitness.previousDigest_zero, decode_seenPrev (W) i.isLt]
        exact stepCarry_seenOps _ i
      have index : ((D).cIn 1).val = (opened p c call).idx := by
        rw [cIn_val s next priv (by unfold RunWords.CarryKept; omega), opened_idx]
        exact natWord_val idx
      rw [out, previous, index]
      rfl
    freshEta := by
      have ts : ((D).cIn 0).val = c.segment := by
        rw [cIn_val s next priv (by unfold RunWords.CarryKept; omega)]
        exact natWord_val segment
      have root : StepWitness.carryDigest (D).carryIn 38 = c.opening := funext fun i => by
        show (D).cIn (38 + i) = _
        rw [cIn_val s next priv (by unfold RunWords.CarryKept; omega)]
        exact stepCarry_opening _ i
      have proposals := proposals_val (c := c) (call := call) (app := app) s next priv
      rw [ts, root, show (D).proposalDigest 0 = call.proposal.1 from congrArg Prod.fst proposals,
        show (D).proposalDigest 4 = call.proposal.2 from congrArg Prod.snd proposals]
      show _ = (D).etaFresh
      rw [decode_etaFresh]
      rfl
    stateIn := by
      rw [decode_appIn, runIn_val]
      rfl }

/-- The honest step words keep the honest auxiliary words. -/
theorem auxHonest : RunAuxHonest p app.toAppShape (RunApp.view p app (W).runWords) :=
  ⟨fun j => by
    rw [view_runWords (W) (RunWords.kept_cnt p _ j.isLt), StepWitness.wordAt_cnt]
    show (W).cntBefore (j.val + 1) = (D).cntBefore (j.val + 1)
    simp only [StepWitness.cntBefore, StepWitness.pad, decode_ops],
  fun s' copy => by
    rw [view_runWords (W) (RunWords.kept_start p _ s'.isLt copy.isLt),
      StepWitness.wordAt_start (W) ⟨s'.val, by omega⟩ copy]
    show (W).startProduct (6 + 3 * s'.val + copy.val) = (D).startProduct (6 + 3 * s'.val + copy.val)
    rw [StepWitness.startProduct, StepWitness.startProduct, decode_isOpen,
      decode_cIn (W) (by unfold RunWords.CarryKept; omega)],
  fun j => by
    rw [view_runWords (W) (RunWords.kept_gatedWt p _ j.isLt), StepWitness.wordAt_gatedWt]
    show (W).gatedWt j = (D).gatedWt j
    simp only [StepWitness.gatedWt, StepWitness.wt, StepWitness.cntBefore, StepWitness.pad,
      decode_ops, decode_cIn (W) (k := 2) (by unfold RunWords.CarryKept; omega)]⟩

/-- The honest step words read as the call. -/
theorem read_words (rows : OpsRows p c.ts call.ops) :
    RunApp.read p app (W).runWords =
      ⟨s, runVector c, [⟨call.proposal, call.ops, next⟩], next, runVector (stepped p c call)⟩ := by
  show (⟨(D).appIn, RunView.runIn (D), [⟨(D).proposals, (D).records.ops, (D).appOut⟩], (D).appOut,
    RunView.runOut (D)⟩ : Protocols.Memory.WholeRun.RunStep _ _ _) = _
  rw [decode_appIn, decode_appOut, runIn_val, runOut_val, proposals_val, records_val s next priv rows]
  rfl

end ProtogaLattice.Exec.Memory.WholeRun.RunHonest

namespace ProtogaLattice.Exec.Memory.WholeRun.RunApp

open ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.WholeRun (Call)
open Fin.CommRing

variable {p : Geometry} {app : PortApp p}

/-- Completeness of the whole-run step relation: a call that `WholeRun.invoke` accepts from a carry
whose index and segment are below `q`, with one application step on its ports, has step words that satisfy the
step relation on the input state digest; the step function gives the digest of the next state and
the output carry, and the words read as the call. -/
theorem complete (valid : p.FieldValid) {c c' : RunCarry} (idx : c.idx < fieldModulus)
    (segment : c.segment < fieldModulus) {s : app.State} {call : Call app.State Digest}
    (accepts : Protocols.Memory.WholeRun.invoke (setup p) c call = some c')
    (step : app.model.Step s call.toInvocation.ports call.next) :
    ∃ witness : List F, witness.length = RunWords.count p app.toAppShape ∧
      RunApp.valid p app (runStateWords (List.ofFn s) (List.ofFn (runVector c))) witness ∧
      RunApp.step p app (runStateWords (List.ofFn s) (List.ofFn (runVector c))) witness =
        runStateWords (List.ofFn call.next) (List.ofFn (runVector c')) ∧
      RunApp.read p app witness = ⟨s, runVector c, [call], call.next, runVector c'⟩ := by
  obtain ⟨rows, rfl⟩ := RunHonest.invoke_eq accepts
  have slots := RunHonest.witness_opRows (a := app.toAppShape) s call.next (fun _ => 0) valid rows
  have decoded : (List.ofFn fun j => ((RunHonest.witness p c call s call.next
      (fun _ => 0)).ops j).decode.port) = call.toInvocation.ports := by
    have ports := congrArg (List.map OpSlot.port)
      (RunHonest.witness_records (a := app.toAppShape) s call.next (fun _ => 0) rows)
    rw [List.map_ofFn] at ports
    exact ports
  obtain ⟨priv, appRows⟩ := app.complete valid _ step (fun j => slots.wellFormed _ j) decoded
  have read := RunHonest.read_words (app := app) s call.next priv rows
  refine ⟨(RunHonest.witness p c call s call.next priv).runWords, RunHonest.length_runWords _,
    ⟨RunHonest.rowsHold s call.next priv valid idx segment rows, ?_, RunHonest.auxHonest s call.next priv⟩,
    ?_, read⟩
  · show ConstraintsHold (AppView.env ⟨_, _, _, _⟩) app.rows
    rw [RunHonest.decode_appIn, RunHonest.decode_appOut, RunHonest.decode_aux,
      RunHonest.decode_ops]
    exact appRows
  · rw [step_eq, read]
    rfl

end ProtogaLattice.Exec.Memory.WholeRun.RunApp
