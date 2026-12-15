import ProtogaLattice.Implementation.Nebula.Circuit.RowList
import ProtogaLattice.Implementation.Nebula.Circuit.FactorWords

/-!
# The word vector of a memory step witness

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Ported from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/WitnessEncoding.lean`
(Apache-2.0; see `NOTICE`). Only the names and the imports differ, except as follows. The carry has
42 words, the challenges, products and start products have a copy for each of DR-033's three
copies, and the auxiliary words are the counters, the start products and the gated write stamps, so
the offsets and the auxiliary words' order are this project's.

Owns the inverse of the witness word layout: the word vector of a step witness
(`StepWitness.wordAt`), whose word at each of the layout's offsets is the witness's field there
(`StepWitness.wordAt_carryIn` to `StepWitness.wordAt_gatedWt`). It does not own any row. -/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory

variable {p : Geometry} {a : AppShape}

set_option backward.isDefEq.respectTransparency false in
theorem OpSlotBits.ofWords_word (slot : OpSlotBits p) (v : ℕ → F) (j : ℕ)
    (words : ∀ k < Words.opWords p, v (Words.op p j k) = slot.word k) :
    OpSlotBits.ofWords p v j = slot := by
  have opWords : Words.opWords p = 3 + p.addrWidth + 64 + p.wTs + p.wTs := by
    simp [Words.opWords, Geometry.opWidth]
  cases slot with
  | mk pad isWrite isRam addr vr vw rt diff =>
    simp only [OpSlotBits.ofWords, OpSlotBits.mk.injEq]
    refine ⟨?_, ?_, ?_, funext fun k => ?_, funext fun k => ?_, funext fun k => ?_,
      funext fun k => ?_, funext fun k => ?_⟩
    · rw [words _ (by simp [Words.opPad]; omega)]; simp [OpSlotBits.word, Words.opPad]
    · rw [words _ (by simp [Words.opIsWrite]; omega)]; simp [OpSlotBits.word, Words.opIsWrite]
    · rw [words _ (by simp [Words.opIsRam]; omega)]; simp [OpSlotBits.word, Words.opIsRam]
    · have := k.isLt
      rw [words _ (by simp [Words.opAddr]; omega)]
      simp only [OpSlotBits.word, Words.opAddr]
      rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), dite_eq_left (by omega)]
      congr 1; ext; simp only; omega
    · have := k.isLt
      rw [words _ (by simp [Words.opVr]; omega)]
      simp only [OpSlotBits.word, Words.opVr]
      rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), dite_eq_right (by omega),
        dite_eq_left (by omega)]
      congr 1; ext; simp only; omega
    · have := k.isLt
      rw [words _ (by simp [Words.opVw]; omega)]
      simp only [OpSlotBits.word, Words.opVw]
      rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), dite_eq_right (by omega),
        dite_eq_right (by omega), dite_eq_left (by omega)]
      congr 1; ext; simp only; omega
    · have := k.isLt
      rw [words _ (by simp [Words.opRt]; omega)]
      simp only [OpSlotBits.word, Words.opRt]
      rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), dite_eq_right (by omega),
        dite_eq_right (by omega), dite_eq_right (by omega), dite_eq_left (by omega)]
      congr 1; ext; simp only; omega
    · have := k.isLt
      rw [words _ (by simp [Words.opDiff, Geometry.opWidth]; omega)]
      simp only [OpSlotBits.word, Words.opDiff, Geometry.opWidth]
      rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), dite_eq_right (by omega),
        dite_eq_right (by omega), dite_eq_right (by omega), dite_eq_right (by omega), dite_eq_left (by omega)]
      congr 1; ext; simp only; omega

namespace Words

theorem scanWidth_pos : 0 < p.scanWidth := by simp [Geometry.scanWidth]

/-- The auxiliary words follow the products and end the memory words. -/
theorem aux_bounds : Words.cnt p 0 = Words.scanProducts p 0 0 + 6 * p.bScan ∧
    Words.memoryCount p = Words.cnt p 0 + (p.bOps + 12 + p.bOps) := by
  simp only [Words.memoryCount, Words.gatedWt, Words.start, Words.cnt,
    Words.scanProducts, Words.opsProducts]
  omega

end Words

/-! ### The word vector -/

/-- Word `i` of the auxiliary words of a step witness, in the order of
`Words.cnt` to `Words.gatedWt`; `0` past them. -/
def StepWitness.auxAt (w : StepWitness p a) (i : ℕ) : F :=
  if h : i < p.bOps then w.auxWords.cnt ⟨i, h⟩
  else if h : i < p.bOps + 12 then
    w.auxWords.start ⟨(i - p.bOps) / 3, by omega⟩ ⟨(i - p.bOps) % 3, Nat.mod_lt _ (by decide)⟩
  else if h : i < p.bOps + 12 + p.bOps then w.auxWords.gatedWt ⟨i - p.bOps - 12, by omega⟩
  else 0

/-- Word `k` past the three slot ranges: the counters, the products, and the
application words; `0` past `Words.count p a`. -/
def StepWitness.tailWord (w : StepWitness p a) (k : ℕ) : F :=
  if h : Words.tsBits p 0 ≤ k ∧ k < Words.segBits p 0 then
    w.tsBits ⟨k - Words.tsBits p 0, by simp only [Words.segBits, Words.tsBits] at h ⊢; omega⟩
  else if h : Words.segBits p 0 ≤ k ∧ k < Words.opsProducts p 0 0 then
    w.segBits ⟨k - Words.segBits p 0, by simp only [Words.opsProducts, Words.segBits] at h ⊢; omega⟩
  else if h : Words.opsProducts p 0 0 ≤ k ∧ k < Words.scanProducts p 0 0 then
    w.opsProducts ⟨(k - Words.opsProducts p 0 0) / 6,
        by simp only [Words.scanProducts, Words.opsProducts] at h ⊢; omega⟩
      ⟨(k - Words.opsProducts p 0 0) % 6, Nat.mod_lt _ (by decide)⟩
  else if h : Words.scanProducts p 0 0 ≤ k ∧ k < Words.cnt p 0 then
    w.scanProducts ⟨(k - Words.scanProducts p 0 0) / 6,
        by simp only [Words.cnt, Words.scanProducts] at h ⊢; omega⟩
      ⟨(k - Words.scanProducts p 0 0) % 6, Nat.mod_lt _ (by decide)⟩
  else if _h : Words.cnt p 0 ≤ k ∧ k < Words.memoryCount p then w.auxAt (k - Words.cnt p 0)
  else if h : Words.memoryCount p ≤ k ∧ k < Words.memoryCount p + a.width then
    w.appIn ⟨k - Words.memoryCount p, by omega⟩
  else if h : Words.memoryCount p + a.width ≤ k ∧ k < Words.memoryCount p + 2 * a.width then
    w.appOut ⟨k - Words.memoryCount p - a.width, by omega⟩
  else if h : Words.memoryCount p + 2 * a.width ≤ k ∧ k < Words.count p a then
    w.aux ⟨k - Words.memoryCount p - 2 * a.width, by simp only [Words.count] at h; omega⟩
  else 0

/-- The witness words of a step witness in the `Words` layout; `0` past
`Words.count p a`. -/
def StepWitness.wordAt (w : StepWitness p a) (k : ℕ) : F :=
  if h : k < 42 then w.carryIn ⟨k, h⟩
  else if h : k < 84 then w.carryOut ⟨k - 42, by omega⟩
  else if h : k < 92 then w.proposal ⟨k - 84, by omega⟩
  else if k = 92 then w.isOpen
  else if k = 93 then w.openInverse
  else if k = 94 then w.isClose
  else if k = 95 then w.closeInverse
  else if h : k < 99 then w.etaFresh ⟨k - 96, by omega⟩
  else if h : k < 111 then w.seenPrev ⟨k - 99, by omega⟩
  else if k = 111 then w.idxEff
  else match slotAt 112 (Words.opWords p) p.bOps k with
  | some (j, i) => (w.ops j).word i
  | none => match slotAt (Words.initialStart p) p.scanWidth p.bScan k with
  | some (j, i) => (w.initial j).word i
  | none => match slotAt (Words.finalStart p) p.scanWidth p.bScan k with
  | some (j, i) => (w.final j).word i
  | none => w.tailWord k

namespace StepWitness

variable (w : StepWitness p a)

/-- Evaluates the branch tests of `wordAt` with `omega`. -/
macro "read_word" : tactic =>
  `(tactic| simp (disch := omega) only [StepWitness.wordAt, dite_eq_left, dite_eq_right, ite_eq_left, ite_eq_right,
    ↓reduceIte, ↓reduceDIte, Fin.eta, Nat.add_sub_cancel_left])

theorem wordAt_carryIn (i : Fin 42) : w.wordAt (Words.carryIn i) = w.carryIn i := by
  have := i.isLt; simp only [Words.carryIn]; read_word

theorem wordAt_carryOut (i : Fin 42) : w.wordAt (Words.carryOut i) = w.carryOut i := by
  have := i.isLt; simp only [Words.carryOut]; read_word

theorem wordAt_proposal (i : Fin 8) : w.wordAt (Words.proposal i) = w.proposal i := by
  have := i.isLt; simp only [Words.proposal]; read_word

theorem wordAt_isOpen : w.wordAt Words.isOpen = w.isOpen := by
  simp only [Words.isOpen]; read_word

theorem wordAt_openInverse : w.wordAt Words.openInverse = w.openInverse := by
  simp only [Words.openInverse]; read_word

theorem wordAt_etaFresh (i : Fin 3) : w.wordAt (Words.etaFresh i) = w.etaFresh i := by
  have := i.isLt; simp only [Words.etaFresh]; read_word

theorem wordAt_seenPrev (i : Fin 12) : w.wordAt (Words.seenPrev i) = w.seenPrev i := by
  have := i.isLt; simp only [Words.seenPrev]; read_word

theorem wordAt_op (j : Fin p.bOps) {k : ℕ} (hk : k < Words.opWords p) :
    w.wordAt (Words.op p j k) = (w.ops j).word k := by
  simp only [Words.op]
  simp (disch := omega) only [StepWitness.wordAt, dite_eq_right, ite_eq_right, slotAt_slot j.isLt hk, Fin.eta]

/-- Past the three slot ranges, `wordAt` is `tailWord`. -/
theorem wordAt_tail {k : ℕ} (past : Words.tsBits p 0 ≤ k) : w.wordAt k = w.tailWord k := by
  have := Words.opWords_pos (p := p)
  have := Words.scanWidth_pos (p := p)
  simp only [Words.tsBits, Words.finalStart, Words.initialStart] at past
  unfold StepWitness.wordAt
  simp (disch := omega) only [dite_eq_right, ite_eq_right, slotAt_above, Words.finalStart, Words.initialStart]

/-- The tail positions in order. -/
theorem tail_order : Words.tsBits p 0 ≤ Words.segBits p 0 ∧
    Words.segBits p 0 ≤ Words.opsProducts p 0 0 ∧
    Words.opsProducts p 0 0 ≤ Words.scanProducts p 0 0 ∧
    Words.scanProducts p 0 0 ≤ Words.cnt p 0 ∧ Words.cnt p 0 ≤ Words.memoryCount p := by
  have := Words.aux_bounds (p := p)
  simp only [Words.scanProducts, Words.opsProducts, Words.segBits, Words.tsBits] at this ⊢
  omega

theorem wordAt_appIn (i : Fin a.width) : w.wordAt (Words.appIn p i) = w.appIn i := by
  have := i.isLt
  have := tail_order (p := p)
  rw [wordAt_tail w (by simp only [Words.appIn]; omega)]
  unfold StepWitness.tailWord
  simp (disch := (simp only [Words.appIn]; omega)) only [dite_eq_right, dite_eq_left]
  congr 1; ext; simp only [Words.appIn]; omega

theorem wordAt_appOut (i : Fin a.width) : w.wordAt (Words.appOut p a i) = w.appOut i := by
  have := i.isLt
  have := tail_order (p := p)
  rw [wordAt_tail w (by simp only [Words.appOut]; omega)]
  unfold StepWitness.tailWord
  simp (disch := (simp only [Words.appOut]; omega)) only [dite_eq_right, dite_eq_left]
  congr 1; ext; simp only [Words.appOut]; omega

theorem wordAt_aux (i : Fin a.aux) : w.wordAt (Words.aux p a i) = w.aux i := by
  have := i.isLt
  have := tail_order (p := p)
  rw [wordAt_tail w (by simp only [Words.aux]; omega)]
  unfold StepWitness.tailWord
  simp (disch := (simp only [Words.aux, Words.count]; omega)) only [dite_eq_right, dite_eq_left]
  congr 1; ext; simp only [Words.aux]; omega

theorem wordAt_tsBits (k : Fin p.wTs) : w.wordAt (Words.tsBits p k) = w.tsBits k := by
  have := k.isLt
  rw [wordAt_tail w (by simp only [Words.tsBits]; omega)]
  unfold StepWitness.tailWord
  simp (disch := (simp only [Words.segBits, Words.tsBits]; omega)) only [dite_eq_left]
  congr 1; ext; simp only [Words.tsBits]; omega

theorem wordAt_opsProducts (j : Fin p.bOps) (c : Fin 6) :
    w.wordAt (Words.opsProducts p j c) = w.opsProducts j c := by
  have := j.isLt
  have := c.isLt
  rw [wordAt_tail w (by simp only [Words.opsProducts, Words.segBits, Words.tsBits]; omega)]
  unfold StepWitness.tailWord
  rw [dite_eq_right (by simp only [Words.opsProducts, Words.segBits, Words.tsBits]; omega),
    dite_eq_right (by simp only [Words.opsProducts, Words.segBits, Words.tsBits]; omega),
    dite_eq_left (by simp only [Words.scanProducts, Words.opsProducts, Words.segBits, Words.tsBits]; omega)]
  congr 1 <;> ext <;> simp only [Words.opsProducts] <;> omega

theorem wordAt_auxAt {i : ℕ} (small : i < p.bOps + 12 + p.bOps) :
    w.wordAt (Words.cnt p 0 + i) = w.auxAt i := by
  have := tail_order (p := p)
  have := Words.aux_bounds (p := p)
  rw [wordAt_tail w (by omega)]
  unfold StepWitness.tailWord
  simp (disch := omega) only [dite_eq_right, dite_eq_left, Nat.add_sub_cancel_left]

theorem wordAt_cnt (j : Fin p.bOps) : w.wordAt (Words.cnt p j) = w.auxWords.cnt j := by
  have := j.isLt
  rw [show Words.cnt p j = Words.cnt p 0 + j.val by simp only [Words.cnt]; omega,
    wordAt_auxAt w (by omega)]
  unfold StepWitness.auxAt
  rw [dite_eq_left j.isLt]

theorem wordAt_start (s : Fin 4) (copy : Fin 3) :
    w.wordAt (Words.start p s copy) = w.auxWords.start s copy := by
  have := s.isLt
  have := copy.isLt
  rw [show Words.start p s copy = Words.cnt p 0 + (p.bOps + (3 * s.val + copy.val)) by
      simp only [Words.start, Words.cnt]; omega,
    wordAt_auxAt w (by omega)]
  unfold StepWitness.auxAt
  rw [dite_eq_right (by omega), dite_eq_left (by omega)]
  congr 1 <;> ext <;> simp only <;> omega

theorem wordAt_gatedWt (j : Fin p.bOps) : w.wordAt (Words.gatedWt p j) = w.auxWords.gatedWt j := by
  have := j.isLt
  rw [show Words.gatedWt p j = Words.cnt p 0 + (p.bOps + 12 + j.val) by
      simp only [Words.gatedWt, Words.start, Words.cnt]; omega,
    wordAt_auxAt w (by omega)]
  unfold StepWitness.auxAt
  rw [dite_eq_right (by omega), dite_eq_right (by omega), dite_eq_left (by omega)]
  congr 1; ext; simp only; omega

end StepWitness

end ProtogaLattice.Exec.Memory
