import ProtogaLattice.Implementation.Nebula.Circuit.MemoryRelation
import ProtogaLattice.Implementation.Nebula.Circuit.FactorWords

/-!
# The word vector of a memory step witness

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Ported from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/WitnessEncoding.lean`
(Apache-2.0; see `NOTICE`). Only the names and the imports differ, except as follows. The carry has
42 words, the challenges, products and start products have a copy for each of DR-033's three
copies, and the auxiliary words are the counters, the start products and the gated write stamps, so
the offsets and the auxiliary words' order are this project's. `MemoryApp.wordOf` and
`MemoryApp.decode` are in `MemoryRelation`.

Owns the inverse of the witness word layout: the word vector of a step witness, which
`MemoryApp.decode` reads back as the same witness. Completeness of the relation uses it to turn an
honest step witness into witness words. It does not own any row. -/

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

set_option backward.isDefEq.respectTransparency false in
theorem ScanSlotBits.ofWords_word (slot : ScanSlotBits p) (v : ℕ → F) (base : ℕ)
    (words : ∀ k < p.scanWidth, v (base + k) = slot.word k) :
    ScanSlotBits.ofWords p v base = slot := by
  cases slot with
  | mk value stamp =>
    simp only [ScanSlotBits.ofWords, ScanSlotBits.mk.injEq]
    refine ⟨funext fun k => ?_, funext fun k => ?_⟩
    · have := k.isLt
      rw [words _ (by simp only [Words.scanValue, Geometry.scanWidth]; omega)]
      simp only [ScanSlotBits.word, Words.scanValue]
      rw [dite_eq_left (by omega)]
    · have := k.isLt
      rw [words _ (by simp only [Words.scanStamp, Geometry.scanWidth]; omega)]
      simp only [ScanSlotBits.word, Words.scanStamp]
      rw [dite_eq_right (by omega), dite_eq_left (by omega)]
      congr 1; ext; simp only; omega

namespace Words

theorem scanWidth_pos : 0 < p.scanWidth := by simp [Geometry.scanWidth]

theorem memoryCount_eq : Words.memoryCount p = 112 + p.bOps * Words.opWords p +
    p.bScan * p.scanWidth + p.bScan * p.scanWidth + p.wTs + p.segWidth + 6 * p.bOps +
    6 * p.bScan + (p.bOps + 12 + p.bOps) := by
  simp only [Words.memoryCount, Words.gatedWt, Words.start, Words.cnt,
    Words.scanProducts, Words.opsProducts, Words.segBits, Words.tsBits, Words.finalStart,
    Words.initialStart]
  omega

/-- The auxiliary words follow the products and end the memory words. -/
theorem aux_bounds : Words.cnt p 0 = Words.scanProducts p 0 0 + 6 * p.bScan ∧
    Words.memoryCount p = Words.cnt p 0 + (p.bOps + 12 + p.bOps) := by
  simp only [Words.memoryCount, Words.gatedWt, Words.start, Words.cnt,
    Words.scanProducts, Words.opsProducts]
  omega

theorem count_eq : Words.count p a = Words.memoryCount p + 2 * a.width + a.aux := rfl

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

/-- The witness word list of a step witness. -/
def StepWitness.words (w : StepWitness p a) : List F :=
  List.ofFn fun k : Fin (Words.count p a) => w.wordAt k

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

theorem wordAt_isClose : w.wordAt Words.isClose = w.isClose := by
  simp only [Words.isClose]; read_word

theorem wordAt_closeInverse : w.wordAt Words.closeInverse = w.closeInverse := by
  simp only [Words.closeInverse]; read_word

theorem wordAt_etaFresh (i : Fin 3) : w.wordAt (Words.etaFresh i) = w.etaFresh i := by
  have := i.isLt; simp only [Words.etaFresh]; read_word

theorem wordAt_seenPrev (i : Fin 12) : w.wordAt (Words.seenPrev i) = w.seenPrev i := by
  have := i.isLt; simp only [Words.seenPrev]; read_word

theorem wordAt_idxEff : w.wordAt Words.idxEff = w.idxEff := by
  simp only [Words.idxEff]; read_word

theorem wordAt_op (j : Fin p.bOps) {k : ℕ} (hk : k < Words.opWords p) :
    w.wordAt (Words.op p j k) = (w.ops j).word k := by
  simp only [Words.op]
  simp (disch := omega) only [StepWitness.wordAt, dite_eq_right, ite_eq_right, slotAt_slot j.isLt hk, Fin.eta]

theorem wordAt_initial (j : Fin p.bScan) {k : ℕ} (hk : k < p.scanWidth) :
    w.wordAt (Words.initial p j k) = (w.initial j).word k := by
  have := Words.opWords_pos (p := p)
  have start : Words.initialStart p = 112 + p.bOps * Words.opWords p := rfl
  simp only [Words.initial]
  simp (disch := omega) only [StepWitness.wordAt, dite_eq_right, ite_eq_right, slotAt_above,
    slotAt_slot j.isLt hk, Fin.eta]

theorem wordAt_final (j : Fin p.bScan) {k : ℕ} (hk : k < p.scanWidth) :
    w.wordAt (Words.final p j k) = (w.final j).word k := by
  have := Words.opWords_pos (p := p)
  have := Words.scanWidth_pos (p := p)
  have start : Words.initialStart p = 112 + p.bOps * Words.opWords p := rfl
  have final : Words.finalStart p = Words.initialStart p + p.bScan * p.scanWidth := rfl
  simp only [Words.final]
  simp (disch := omega) only [StepWitness.wordAt, dite_eq_right, ite_eq_right, slotAt_above,
    slotAt_slot j.isLt hk, Fin.eta]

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

theorem wordAt_segBits (k : Fin p.segWidth) : w.wordAt (Words.segBits p k) = w.segBits k := by
  have := k.isLt
  rw [wordAt_tail w (by simp only [Words.segBits, Words.tsBits]; omega)]
  unfold StepWitness.tailWord
  rw [dite_eq_right (by simp only [Words.segBits, Words.tsBits]; omega),
    dite_eq_left (by simp only [Words.opsProducts, Words.segBits, Words.tsBits]; omega)]
  congr 1; ext; simp only [Words.segBits]; omega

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

theorem wordAt_scanProducts (j : Fin p.bScan) (c : Fin 6) :
    w.wordAt (Words.scanProducts p j c) = w.scanProducts j c := by
  have := j.isLt
  have := c.isLt
  have position : Words.scanProducts p j c = Words.finalStart p + p.bScan * p.scanWidth + p.wTs +
      p.segWidth + 6 * p.bOps + 6 * j + c := by
    simp only [Words.scanProducts, Words.opsProducts, Words.segBits, Words.tsBits]; omega
  have ts : Words.tsBits p 0 = Words.finalStart p + p.bScan * p.scanWidth := rfl
  have seg : Words.segBits p 0 = Words.finalStart p + p.bScan * p.scanWidth + p.wTs := rfl
  have ops : Words.opsProducts p 0 0 = Words.finalStart p + p.bScan * p.scanWidth + p.wTs +
      p.segWidth := rfl
  have scan : Words.scanProducts p 0 0 = Words.finalStart p + p.bScan * p.scanWidth + p.wTs +
      p.segWidth + 6 * p.bOps := by
    simp only [Words.scanProducts, Words.opsProducts, Words.segBits, Words.tsBits]; omega
  have count : Words.cnt p 0 = Words.scanProducts p 0 0 + 6 * p.bScan := (Words.aux_bounds (p := p)).1
  rw [wordAt_tail w (by omega)]
  unfold StepWitness.tailWord
  rw [dite_eq_right (by omega), dite_eq_right (by omega), dite_eq_right (by omega), dite_eq_left (by omega)]
  congr 1 <;> ext <;> simp only <;> omega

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

theorem length_words : w.words.length = Words.count p a := by simp [words]

theorem wordOf_words {k : ℕ} (hk : k < Words.count p a) : MemoryApp.wordOf w.words k = w.wordAt k := by
  rw [MemoryApp.wordOf, List.getD_eq_getElem _ _ (by rw [length_words]; exact hk)]
  simp only [words, List.getElem_ofFn]

/-- The word list of a witness decodes back to the witness. -/
theorem ofWords_words : StepWitness.ofWords p a (MemoryApp.wordOf w.words) = w := by
  have count := Words.memoryCount_eq (p := p)
  have total : Words.count p a = Words.memoryCount p + 2 * a.width + a.aux := rfl
  have read : ∀ k, k < Words.count p a → MemoryApp.wordOf w.words k = w.wordAt k :=
    fun _ hk => wordOf_words w hk
  unfold StepWitness.ofWords
  cases w
  congr 1
  · funext i; have := i.isLt; rw [read _ (by simp only [Words.carryIn]; omega), wordAt_carryIn]
  · funext i; have := i.isLt; rw [read _ (by simp only [Words.carryOut]; omega), wordAt_carryOut]
  · funext i; have := i.isLt; rw [read _ (by simp only [Words.proposal]; omega), wordAt_proposal]
  · rw [read _ (by simp only [Words.isOpen]; omega), wordAt_isOpen]
  · rw [read _ (by simp only [Words.openInverse]; omega), wordAt_openInverse]
  · rw [read _ (by simp only [Words.isClose]; omega), wordAt_isClose]
  · rw [read _ (by simp only [Words.closeInverse]; omega), wordAt_closeInverse]
  · funext i; have := i.isLt; rw [read _ (by simp only [Words.etaFresh]; omega), wordAt_etaFresh]
  · funext i; have := i.isLt; rw [read _ (by simp only [Words.seenPrev]; omega), wordAt_seenPrev]
  · rw [read _ (by simp only [Words.idxEff]; omega), wordAt_idxEff]
  · funext j
    apply OpSlotBits.ofWords_word
    intro k hk
    have := slot_lt j.isLt hk
    rw [read _ (by simp only [Words.op]; omega), wordAt_op _ j hk]
  · funext j
    apply ScanSlotBits.ofWords_word
    intro k hk
    have := slot_lt j.isLt hk
    have shift : Words.initial p j 0 + k = Words.initial p j k := by simp only [Words.initial]; omega
    rw [shift, read _ (by simp only [Words.initial, Words.initialStart]; omega), wordAt_initial _ j hk]
  · funext j
    apply ScanSlotBits.ofWords_word
    intro k hk
    have := slot_lt j.isLt hk
    have shift : Words.final p j 0 + k = Words.final p j k := by simp only [Words.final]; omega
    rw [shift, read _ (by simp only [Words.final, Words.finalStart, Words.initialStart]; omega),
      wordAt_final _ j hk]
  · funext k; have := k.isLt
    rw [read _ (by simp only [Words.tsBits, Words.finalStart, Words.initialStart]; omega),
      wordAt_tsBits]
  · funext k; have := k.isLt
    rw [read _ (by simp only [Words.segBits, Words.tsBits, Words.finalStart, Words.initialStart]; omega),
      wordAt_segBits]
  · funext j c; have := j.isLt; have := c.isLt
    rw [read _ (by simp only [Words.opsProducts, Words.segBits, Words.tsBits, Words.finalStart,
      Words.initialStart]; omega), wordAt_opsProducts]
  · funext j c; have := j.isLt; have := c.isLt
    rw [read _ (by simp only [Words.scanProducts, Words.opsProducts, Words.segBits, Words.tsBits,
      Words.finalStart, Words.initialStart]; omega), wordAt_scanProducts]
  · funext i; have := i.isLt; rw [read _ (by simp only [Words.appIn]; omega), wordAt_appIn]
  · funext i; have := i.isLt; rw [read _ (by simp only [Words.appOut]; omega), wordAt_appOut]
  · funext i; have := i.isLt; rw [read _ (by simp only [Words.aux]; omega), wordAt_aux]

/-- The word list of a witness holds its honest auxiliary words. -/
theorem auxHonest_words : AuxHonest p a (MemoryApp.wordOf w.words) := by
  have bounds := Words.aux_bounds (p := p)
  have total : Words.count p a = Words.memoryCount p + 2 * a.width + a.aux := rfl
  have read : ∀ k, k < Words.count p a → MemoryApp.wordOf w.words k = w.wordAt k :=
    fun _ hk => wordOf_words w hk
  unfold AuxHonest
  rw [ofWords_words]
  show AuxWords.mk _ _ _ = AuxWords.mk w.auxWords.cnt w.auxWords.start w.auxWords.gatedWt
  congr 1
  · funext j
    have := j.isLt
    rw [read _ (by simp only [Words.cnt] at bounds ⊢; omega), wordAt_cnt]
  · funext s copy
    have := s.isLt
    have := copy.isLt
    rw [read _ (by simp only [Words.start, Words.cnt] at bounds ⊢; omega), wordAt_start]
  · funext j
    have := j.isLt
    rw [read _ (by simp only [Words.gatedWt, Words.start, Words.cnt] at bounds ⊢; omega),
      wordAt_gatedWt]

/-- `MemoryApp.decode` reads the word list of a witness back as the witness. -/
theorem decode_words {app : PortApp p} (w : StepWitness p app.toAppShape) :
    MemoryApp.decode p app w.words = w :=
  ofWords_words w

end StepWitness

end ProtogaLattice.Exec.Memory
