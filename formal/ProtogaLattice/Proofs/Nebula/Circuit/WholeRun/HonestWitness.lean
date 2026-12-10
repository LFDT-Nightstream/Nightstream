import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Step
import ProtogaLattice.Implementation.Nebula.Circuit.WitnessEncoding
import ProtogaLattice.Proofs.Nebula.Circuit.Encodings

/-!
# The honest witness of one whole-run step

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. A whole-run step's
words are the step layout's words without the dropped ones (`RunWords.pull`), so an honest
whole-run witness is a step witness written in the step's layout.

* `RunWords.unpull`, `RunWords.unpull_pull`: the layout word that a step's word holds, which
  inverts `RunWords.pull` on the kept words.
* `StepWitness.runWords`: the step's words of a layout witness. `RunApp.decode` reads its
  kept words back (`RunHonest.decode_ops`, `RunHonest.decode_cIn` and the others).
* `RunHonest.witness`: the honest witness of one call from a run carry. Its carries are the run
  carries in the kept carry words (`RunHonest.stepCarry`), its open flag is `1` exactly at index
  `0`, its fresh challenges are the open's transcript and its seen digest is the open arm's. Its
  operation slots, timestamp bits and running products are the call's slots on the open arm's
  carry.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.WholeRun (Call openArm)
open Fin.CommRing

/-! ### The layout word of a step word -/

namespace RunWords

variable (p : Geometry) (a : AppShape)

/-- The layout word that the step's word `k` holds. -/
def unpull (k : ℕ) : ℕ :=
  if k < 28 then keep k
  else if k < 56 then 42 + keep (k - 28)
  else if k < 66 then k + 28
  else if k < 73 then k + 30
  else if k < tsBits p 0 then k + 39
  else if k < opsProducts p 0 0 then k + (Words.tsBits p 0 - tsBits p 0)
  else if k < cnt p 0 then k + (Words.opsProducts p 0 0 - opsProducts p 0 0)
  else if k < gatedWt p 0 then k + (Words.cnt p 0 - cnt p 0)
  else k + (Words.gatedWt p 0 - gatedWt p 0)

/-- Evaluates `pull` and then `unpull` on a word by its region. -/
macro "unpull_region" : tactic =>
  `(tactic| (simp (disch := omega) only [pull, ↓ite_eq_left, ↓ite_eq_right, ↓reduceIte] at * <;>
    first
      | exact absurd ‹pull _ _ _ < count _ _› (Nat.lt_irrefl _)
      | (simp (disch := omega) only [unpull, keep, ↓ite_eq_left, ↓ite_eq_right, ↓reduceIte]
         omega)))

theorem unpull_pull_carry {x : ℕ} (kept : pull p a x < count p a) (hx : x < 84) :
    unpull p (pull p a x) = x := by
  have total : count p a = memoryCount p + 2 * a.width + a.aux := rfl
  have := memoryCount_ge p
  rcases (show x < 1 ∨ (1 ≤ x ∧ x < 12) ∨ (12 ≤ x ∧ x < 18) ∨ (18 ≤ x ∧ x < 30) ∨
      (30 ≤ x ∧ x < 38) ∨ (38 ≤ x ∧ x < 42) ∨ (42 ≤ x ∧ x < 43) ∨ (43 ≤ x ∧ x < 54) ∨
      (54 ≤ x ∧ x < 60) ∨ (60 ≤ x ∧ x < 72) ∨ (72 ≤ x ∧ x < 80) ∨ 80 ≤ x by omega) with
    h | h | h | h | h | h | h | h | h | h | h | h <;> unpull_region

theorem unpull_pull_open {x : ℕ} (kept : pull p a x < count p a) (low : 84 ≤ x) (hx : x < 112) :
    unpull p (pull p a x) = x := by
  have total : count p a = memoryCount p + 2 * a.width + a.aux := rfl
  have := memoryCount_ge p
  have op : Words.op p 0 0 = 112 := (full_offsets p).2.2.2.2.2.2.2.2.2
  rcases (show x < 94 ∨ (94 ≤ x ∧ x < 96) ∨ (96 ≤ x ∧ x < 103) ∨ 103 ≤ x by omega) with
    h | h | h | h <;> unpull_region

theorem unpull_pull_slots {x : ℕ} (kept : pull p a x < count p a) (low : 112 ≤ x)
    (hx : x < Words.opsProducts p 0 0) : unpull p (pull p a x) = x := by
  have total : count p a = memoryCount p + 2 * a.width + a.aux := rfl
  have := full_offsets p
  have := run_offsets p
  rcases (show x < Words.initialStart p ∨ (Words.initialStart p ≤ x ∧ x < Words.tsBits p 0) ∨
      (Words.tsBits p 0 ≤ x ∧ x < Words.segBits p 0) ∨ Words.segBits p 0 ≤ x by omega) with
    h | h | h | h <;> unpull_region

theorem unpull_pull_tail {x : ℕ} (kept : pull p a x < count p a)
    (low : Words.opsProducts p 0 0 ≤ x) : unpull p (pull p a x) = x := by
  have total : Words.count p a = Words.memoryCount p + 2 * a.width + a.aux := rfl
  have total' : count p a = memoryCount p + 2 * a.width + a.aux := rfl
  have := full_offsets p
  have := run_offsets p
  rcases (show x < Words.scanProducts p 0 0 ∨
      (Words.scanProducts p 0 0 ≤ x ∧ x < Words.cnt p 0) ∨
      (Words.cnt p 0 ≤ x ∧ x < Words.start p 2 0) ∨
      (Words.start p 2 0 ≤ x ∧ x < Words.gatedWt p 0) ∨
      (Words.gatedWt p 0 ≤ x ∧ x < Words.count p a) ∨ Words.count p a ≤ x by omega) with
    h | h | h | h | h | h <;> unpull_region

/-- `unpull` inverts `pull` on the words that the step keeps. -/
theorem unpull_pull {x : ℕ} (kept : pull p a x < count p a) : unpull p (pull p a x) = x := by
  have := full_offsets p
  rcases (show x < 84 ∨ (84 ≤ x ∧ x < 112) ∨ (112 ≤ x ∧ x < Words.opsProducts p 0 0) ∨
      Words.opsProducts p 0 0 ≤ x by omega) with h | h | h | h
  · exact unpull_pull_carry p a kept h
  · exact unpull_pull_open p a kept h.1 h.2
  · exact unpull_pull_slots p a kept h.1 h.2
  · exact unpull_pull_tail p a kept h

/-- Evaluates `pull` on a word by its region, for a goal that bounds it. -/
macro "kept_region" : tactic =>
  `(tactic| (simp (disch := omega) only [pull, ite_eq_left, ite_eq_right, ↓reduceIte] <;> omega))

/-- The full carry words that the run carry keeps. -/
def CarryKept (k : ℕ) : Prop := k < 12 ∨ 18 ≤ k ∧ k < 30 ∨ 38 ≤ k ∧ k < 42

theorem kept_carryIn {k : ℕ} (kept : CarryKept k) : pull p a (Words.carryIn k) < count p a := by
  have := memoryCount_ge p
  unfold Words.carryIn count
  rcases kept with h | h | h
  · rcases Nat.eq_zero_or_pos k with rfl | pos
    · kept_region
    · kept_region
  · kept_region
  · kept_region

theorem kept_carryOut {k : ℕ} (kept : CarryKept k) : pull p a (Words.carryOut k) < count p a := by
  have := memoryCount_ge p
  unfold Words.carryOut count
  rcases kept with h | h | h
  · rcases Nat.eq_zero_or_pos k with rfl | pos
    · kept_region
    · kept_region
  · kept_region
  · kept_region

theorem kept_lt {x y : ℕ} (pulled : pull p a x = y) (below : y < 73) : pull p a x < count p a := by
  have := memoryCount_ge p
  unfold count
  omega

theorem kept_op {j k : ℕ} (hj : j < p.bOps) (hk : k < Words.opWords p) :
    pull p a (Words.op p j k) < count p a := by
  have := run_offsets p
  have slot : j * Words.opWords p + Words.opWords p ≤ p.bOps * Words.opWords p := by
    rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right _ hj
  rw [pull_op p a hj hk]
  unfold op count
  omega

theorem kept_tsBits {k : ℕ} (hk : k < p.wTs) : pull p a (Words.tsBits p k) < count p a := by
  have := full_offsets p
  have := run_offsets p
  have e : Words.tsBits p k = Words.tsBits p 0 + k := by simp only [Words.tsBits]; omega
  have total : Words.count p a = Words.memoryCount p + 2 * a.width + a.aux := rfl
  rw [e]
  unfold count
  kept_region

theorem kept_opsProducts {j c : ℕ} (hj : j < p.bOps) (hc : c < 6) :
    pull p a (Words.opsProducts p j c) < count p a := by
  have := full_offsets p
  have := run_offsets p
  have e : Words.opsProducts p j c = Words.opsProducts p 0 0 + (6 * j + c) := by
    simp only [Words.opsProducts]; omega
  have total : Words.count p a = Words.memoryCount p + 2 * a.width + a.aux := rfl
  rw [e]
  unfold count
  kept_region

theorem kept_cnt {j : ℕ} (hj : j < p.bOps) : pull p a (Words.cnt p j) < count p a := by
  have := full_offsets p
  have := run_offsets p
  have e : Words.cnt p j = Words.cnt p 0 + j := by simp only [Words.cnt]; omega
  have total : Words.count p a = Words.memoryCount p + 2 * a.width + a.aux := rfl
  rw [e]
  unfold count
  kept_region

theorem kept_start {s c : ℕ} (hs : s < 2) (hc : c < 3) :
    pull p a (Words.start p s c) < count p a := by
  have := full_offsets p
  have := run_offsets p
  have e : Words.start p s c = Words.cnt p 0 + p.bOps + (3 * s + c) := by
    simp only [Words.start, Words.cnt]; omega
  have total : Words.count p a = Words.memoryCount p + 2 * a.width + a.aux := rfl
  rw [e]
  unfold count
  kept_region

theorem kept_gatedWt {j : ℕ} (hj : j < p.bOps) : pull p a (Words.gatedWt p j) < count p a := by
  have := full_offsets p
  have := run_offsets p
  have e : Words.gatedWt p j = Words.gatedWt p 0 + j := by simp only [Words.gatedWt]; omega
  have total : Words.count p a = Words.memoryCount p + 2 * a.width + a.aux := rfl
  rw [e]
  unfold count
  kept_region

end RunWords

/-! ### The step's words of a layout witness -/

/-- The step's words of a layout witness: word `k` is the witness's layout word
`RunWords.unpull k`. -/
def _root_.ProtogaLattice.Exec.Memory.StepWitness.runWords {p : Geometry} {a : AppShape}
    (w : StepWitness p a) : List F :=
  List.ofFn fun k : Fin (RunWords.count p a) => w.wordAt (RunWords.unpull p k)

namespace RunHonest

variable {p : Geometry} {app : PortApp p} (w : StepWitness p app.toAppShape)

local notation "D" => RunApp.decode p app w.runWords

theorem length_runWords : w.runWords.length = RunWords.count p app.toAppShape :=
  List.length_ofFn

/-- The step's decoding reads a kept layout word of the step's words back. -/
theorem view_runWords {x : ℕ}
    (kept : RunWords.pull p app.toAppShape x < RunWords.count p app.toAppShape) :
    RunApp.view p app w.runWords x = w.wordAt x := by
  show MemoryApp.wordOf w.runWords (RunWords.pull p app.toAppShape x) = _
  rw [MemoryApp.wordOf, List.getD_eq_getElem _ _ (by rw [length_runWords]; exact kept)]
  simp only [StepWitness.runWords, List.getElem_ofFn]
  rw [RunWords.unpull_pull p _ kept]

theorem decode_ops : (D).ops = w.ops := by
  funext j
  apply OpSlotBits.ofWords_word
  intro k hk
  rw [view_runWords w (RunWords.kept_op p _ j.isLt hk), StepWitness.wordAt_op w j hk]

theorem decode_tsBits : (D).tsBits = w.tsBits := by
  funext k
  show RunApp.view p app w.runWords (Words.tsBits p k) = _
  rw [view_runWords w (RunWords.kept_tsBits p _ k.isLt), StepWitness.wordAt_tsBits]

theorem decode_opsProducts : (D).opsProducts = w.opsProducts := by
  funext j c
  show RunApp.view p app w.runWords (Words.opsProducts p j c) = _
  rw [view_runWords w (RunWords.kept_opsProducts p _ j.isLt c.isLt),
    StepWitness.wordAt_opsProducts]

theorem decode_proposal : (D).proposal = w.proposal := by
  funext i
  show RunApp.view p app w.runWords (Words.proposal i) = _
  rw [view_runWords w (RunWords.kept_lt p _ (RunWords.pull_proposal p _ i.isLt)
      (by unfold RunWords.proposal; omega)), StepWitness.wordAt_proposal]

theorem decode_isOpen : (D).isOpen = w.isOpen := by
  show RunApp.view p app w.runWords Words.isOpen = _
  rw [view_runWords w (RunWords.kept_lt p _ (RunWords.pull_isOpen p _) (by decide)),
    StepWitness.wordAt_isOpen]

theorem decode_openInverse : (D).openInverse = w.openInverse := by
  show RunApp.view p app w.runWords Words.openInverse = _
  rw [view_runWords w (RunWords.kept_lt p _ (RunWords.pull_openInverse p _) (by decide)),
    StepWitness.wordAt_openInverse]

theorem decode_etaFresh : (D).etaFresh = w.etaFresh := by
  funext i
  show RunApp.view p app w.runWords (Words.etaFresh i) = _
  rw [view_runWords w (RunWords.kept_lt p _ (RunWords.pull_etaFresh p _ i.isLt)
      (by unfold RunWords.etaFresh; omega)), StepWitness.wordAt_etaFresh]

theorem decode_seenPrev {i : ℕ} (hi : i < 4) :
    (D).seenPrev ⟨i, by omega⟩ = w.seenPrev ⟨i, by omega⟩ := by
  show RunApp.view p app w.runWords (Words.seenPrev i) = _
  rw [view_runWords w (RunWords.kept_lt p _ (RunWords.pull_seenPrev p _ hi)
      (by unfold RunWords.seenPrev; omega)), StepWitness.wordAt_seenPrev w ⟨i, by omega⟩]

theorem decode_appIn : (D).appIn = w.appIn := by
  funext i
  have := RunWords.run_offsets p
  show RunApp.view p app w.runWords (Words.appIn p i) = _
  rw [view_runWords w (by rw [RunWords.pull_appIn p _ i.isLt]; unfold RunWords.appIn RunWords.count; omega),
    StepWitness.wordAt_appIn]

theorem decode_appOut : (D).appOut = w.appOut := by
  funext i
  show RunApp.view p app w.runWords (Words.appOut p app.toAppShape i) = _
  rw [view_runWords w (by rw [RunWords.pull_appOut p _ i.isLt]; unfold RunWords.appOut RunWords.count; omega),
    StepWitness.wordAt_appOut]

theorem decode_aux : (D).aux = w.aux := by
  funext i
  show RunApp.view p app w.runWords (Words.aux p app.toAppShape i) = _
  rw [view_runWords w (by rw [RunWords.pull_aux p _ i.isLt]; unfold RunWords.aux RunWords.count; omega),
    StepWitness.wordAt_aux]

theorem decode_cIn {k : ℕ} (kept : RunWords.CarryKept k) : (D).cIn k = w.cIn k := by
  have small : k < 42 := by unfold RunWords.CarryKept at kept; omega
  rw [StepWitness.cIn_eq _ small, StepWitness.cIn_eq _ small]
  show RunApp.view p app w.runWords (Words.carryIn k) = _
  rw [view_runWords w (RunWords.kept_carryIn p _ kept), StepWitness.wordAt_carryIn w ⟨k, small⟩]

theorem decode_cOut {k : ℕ} (kept : RunWords.CarryKept k) : (D).cOut k = w.cOut k := by
  have small : k < 42 := by unfold RunWords.CarryKept at kept; omega
  rw [StepWitness.cOut_eq _ small, StepWitness.cOut_eq _ small]
  show RunApp.view p app w.runWords (Words.carryOut k) = _
  rw [view_runWords w (RunWords.kept_carryOut p _ kept), StepWitness.wordAt_carryOut w ⟨k, small⟩]

theorem keep_kept {i : ℕ} (hi : i < 28) : RunWords.CarryKept (RunWords.keep i) := by
  unfold RunWords.CarryKept RunWords.keep
  split_ifs <;> omega

theorem decode_runIn : RunView.runIn (D) = RunView.runIn w :=
  funext fun i => decode_cIn w (keep_kept i.isLt)

theorem decode_runOut : RunView.runOut (D) = RunView.runOut w :=
  funext fun i => decode_cOut w (keep_kept i.isLt)

/-! ### The honest witness -/

variable (p : Geometry) (c : RunCarry) {σ : Type} (call : Call σ Digest)

/-- The carry after the open arm of `call` on `c`. -/
def opened : RunCarry := openArm (setup p) c call.proposal

/-- The carry after the step of `call` on `c`. -/
def stepped : RunCarry := Protocols.Memory.WholeRun.advance (setup p) (opened p c call) call.ops

/-- The step layout's 42 carry words of a run carry: its words where the step keeps them
(`RunWords.keep`), and `0` in the others. -/
def stepCarry (d : RunCarry) : Fin 42 → F :=
  ![natWord d.segment, natWord d.idx, natWord d.ts, d.eta 0, d.eta 1, d.eta 2, d.read 0, d.read 1,
    d.read 2, d.write 0, d.write 1, d.write 2, 0, 0, 0, 0, 0, 0,
    d.proposed.1 0, d.proposed.1 1, d.proposed.1 2, d.proposed.1 3,
    d.proposed.2 0, d.proposed.2 1, d.proposed.2 2, d.proposed.2 3,
    d.seenOps 0, d.seenOps 1, d.seenOps 2, d.seenOps 3, 0, 0, 0, 0, 0, 0, 0, 0,
    d.opening 0, d.opening 1, d.opening 2, d.opening 3]

/-- Operation slot `j` of the call. -/
def opSlot (j : ℕ) : OpSlot := call.ops.getD j OpSlot.padSlot

/-- The write stamp of slot `j`: the entry timestamp plus the active slots up to and including `j`
(row O2). -/
def writeStamp (j : ℕ) : ℕ := c.ts + activeLength (call.ops.take (j + 1))

/-- The O4 difference word of slot `j`. -/
def diff (j : ℕ) : ℕ := writeStamp c call j - (opSlot call j).rt - 1

/-- Copy `copy` of the read and write products after the first `k` operation slots (rows O8
and O9), on the copy's challenge. -/
def opsAfter (copy : Fin 3) (k : ℕ) : F × F :=
  ((opened p c call).read copy *
      (opsFactors p ((opened p c call).eta copy) c.ts (call.ops.take k)).1,
    (opened p c call).write copy *
      (opsFactors p ((opened p c call).eta copy) c.ts (call.ops.take k)).2)

/-- The honest witness of `call` from `c`, with the application's input, output and private words.
The words that the step drops are `0`. -/
def witness {a : AppShape} (appIn appOut : Fin a.width → F) (aux : Fin a.aux → F) :
    StepWitness p a where
  carryIn := stepCarry c
  carryOut := stepCarry (stepped p c call)
  proposal i :=
    if h : i.val < 4 then call.proposal.1 ⟨i.val, h⟩ else call.proposal.2 ⟨i.val - 4, by omega⟩
  isOpen := bitWord (decide (c.idx = 0))
  openInverse := fieldInverse (natWord c.idx)
  isClose := 0
  closeInverse := 0
  etaFresh := etaChallenges ⟨planDigest p, c.segment, call.proposal.1, c.opening, call.proposal.2⟩
  seenPrev i := stepCarry (opened p c call) ⟨26 + i.val, by omega⟩
  idxEff := 0
  ops j := encodeOp p (opSlot call j) (diff c call j)
  initial _ := encodeScan p ⟨0, 0⟩
  final _ := encodeScan p ⟨0, 0⟩
  tsBits := natBits p.wTs (stepped p c call).ts
  segBits _ := 0
  opsProducts j := ![(opsAfter p c call 0 (j + 1)).1, (opsAfter p c call 1 (j + 1)).1,
    (opsAfter p c call 2 (j + 1)).1, (opsAfter p c call 0 (j + 1)).2,
    (opsAfter p c call 1 (j + 1)).2, (opsAfter p c call 2 (j + 1)).2]
  scanProducts _ _ := 0
  appIn := appIn
  appOut := appOut
  aux := aux

end RunHonest

end ProtogaLattice.Exec.Memory.WholeRun
