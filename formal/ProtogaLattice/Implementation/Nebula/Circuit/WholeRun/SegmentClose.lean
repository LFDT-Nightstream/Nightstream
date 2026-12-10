import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Close
import ProtogaLattice.Spec.Nebula.Memory.Segmented

/-!
# DR-038's segment close as a block of rows

Decision record: `paper/decisions/DR-038-incremental-memory.md`, Route A, item 5. The close of a
segment of a chain is DR-037's close block (`CloseBlock`) with three changes. It checks the initial
scan's chain root against the carry's opening root, where DR-037's passes the root to its claim. It
checks the segment's step count, `1 ≤ idx ≤ S_max · N`, with the bits of `idx − 1` and of
`S_max · N − idx`. Its output state is the run state digest of the application words and the next
segment's start carry (`Segmented.startCarry`): the carry's segment index plus one and the handoff
root, the chain root of the final scan with every stamp zero, which a third chain computes. Its
witness holds DR-037's close words (`CloseWords`), then the handoff chain digests after each chunk
and the two step-count decompositions.

* `SegmentWords`: the words past DR-037's close words.
* `SegmentClose.polyRows`: DR-037's close rows, the opening rows and the step-count rows.
* `SegmentClose.checks`, `SegmentClose.block`: the input state digest, the next state digest, each
  chunk's IS, FS and handoff chain links, and the compiled rows.
* `SegmentClose.close_of_rows`: rows and links that hold are `Segmented.close` from the carry's
  opening root on the decoded carry and scan, to the words' handoff root, and the carry's index is
  `1` to `S_max · N`.
* `SegmentClose.block_refines`: on an input state that is the run state digest of application words
  and a carry, a valid witness whose output state is the run state digest of application words and
  the start carry of segment `k` from root `h` closes that carry from its opening root with its
  decoded scan and hands off `h`, after `1` to `S_max · N` steps, with `k` the carry's segment plus
  one and the same application words; or one of the two state digests collides.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory
open Circuit
open Fin.CommRing

local notation "Q" => fieldModulus

/-! ### The words -/

namespace SegmentWords

variable (p : Geometry) (width : ℕ)

/-- Word `i` of the handoff chain digest after chunk `k`. -/
def handoff (k i : ℕ) : ℕ := CloseWords.count p width + 4 * k + i

/-- Bit `j` of `idx − 1`. -/
def low (j : ℕ) : ℕ := CloseWords.count p width + 4 * p.n + j

/-- Bit `j` of `S_max · N − idx`. -/
def high (j : ℕ) : ℕ := CloseWords.count p width + 4 * p.n + p.wTs + j

/-- The block's word count. -/
def count : ℕ := CloseWords.count p width + 4 * p.n + 2 * p.wTs

end SegmentWords

namespace SegmentClose

/-! ### The rows -/

/-- A scan slot's handoff: its value bits, and zero stamp bits. -/
def handoffSlot {p : Geometry} (slot : ScanSlotBits p) : ScanSlotBits p := ⟨slot.value, fun _ => 0⟩

variable (p : Geometry) (app : PortApp p)

/-- Word `i` of the handoff chain digest after the first `k` chunks: the memory header before
any. -/
def handoffAfter (k : ℕ) (i : Fin 4) : Expr :=
  if k = 0 then constE (hash (.header .mem (planDigest p)) i)
  else Sym.word (SegmentWords.handoff p app.width (k - 1) i.val)

/-- The lane of the scan slot from word `base` with its stamp bits zero. -/
def handoffLane (base : ℕ) : List Expr :=
  List.ofFn (fun k : Fin 32 => Sym.scanValueBit base k) ++ List.ofFn fun _ : Fin p.wTs => constE 0

/-- The handoff lane bits of the final scan's chunk `k`. -/
def handoffLanes (k : ℕ) : List Expr :=
  (List.ofFn fun j : Fin p.bScan =>
    handoffLane p (CloseWords.slot p 1 (k * p.bScan + j.val))).flatten

/-- The opening rows: the IS chain root is the carry's opening root, words 24 to 27. -/
def openingRows : List Expr :=
  (List.finRange 4).map fun i => CloseBlock.seenAfter p 0 p.n i - Sym.word (24 + i.val)

/-- The bits of `idx − 1`. -/
def lowBits : List Expr := List.ofFn fun j : Fin p.wTs => Sym.word (SegmentWords.low p app.width j.val)

/-- The bits of `S_max · N − idx`. -/
def highBits : List Expr :=
  List.ofFn fun j : Fin p.wTs => Sym.word (SegmentWords.high p app.width j.val)

/-- The step-count rows: each bit of the two decompositions, then `idx − 1` and `S_max · N − idx`
against their bits. -/
def countRows : List Expr :=
  (lowBits p app ++ highBits p app).map bitRow ++
    [Sym.word 0 - constE 1 - Expr.chunk (lowBits p app),
      constE (natWord (p.sMax * p.n)) - Sym.word 0 - Expr.chunk (highBits p app)]

/-- Every polynomial row of the segment close. -/
def polyRows : List Expr := CloseBlock.polyRows p ++ openingRows p ++ countRows p app

/-! ### The checks -/

/-- Witness word `w` as a form: local column `9 + w`; `0` past the words. -/
def wire (w : ℕ) : Lin Q :=
  if w < SegmentWords.count p app.width then .var (9 + w) else 0

/-- Where the checks start: after the witness words. -/
def checksStart : ℕ := 9 + SegmentWords.count p app.width

theorem wiresBelow : WiresBelow (wire p app) (checksStart p app) := fun w => by
  unfold wire
  split
  · next hw => exact Lin.dependsBelow_var (by unfold checksStart; omega)
  · exact Lin.dependsBelow_zero _

/-- The next segment's start carry words: index, timestamp and `η` zero, the products `1`, the
handoff root proposed twice, the ops header, the segment index plus one and the handoff root. -/
def nextCarry : List Expr :=
  [constE 0, constE 0, constE 0, constE 0, constE 0, constE 1, constE 1, constE 1, constE 1,
      constE 1, constE 1] ++
    List.ofFn (handoffAfter p app p.n) ++ List.ofFn (handoffAfter p app p.n) ++
    List.ofFn (fun i : Fin 4 => constE (hash (.header .ops (planDigest p)) i)) ++
    [Sym.word 23 + constE 1] ++ List.ofFn (handoffAfter p app p.n)

/-- The blocks of the output state digest: the run tag, the application words and the next start
carry. -/
def nextBlocks : List (List Expr) :=
  [MemoryApp.textE runTag, MemoryApp.wordsE (CloseWords.app p) app.width, nextCarry p app]

/-- The blocks of chunk `k`'s link on the handoff chain: the tag, the index and the previous
digest, the packed handoff lanes. -/
def handoffBlocks (k : ℕ) : List (List Expr) :=
  [MemoryApp.textE (chainTag .mem), constE (natWord k) :: List.ofFn (handoffAfter p app k),
    Expr.pack (handoffLanes p k)]

/-- Chunk `k`'s link on the chain of scan `s` against its digest words. -/
def linkCheck (s k : ℕ) : FormalCircuit Q Unit :=
  digestCheck (wire p app) (CloseBlock.linkBlocks p s k) fun i =>
    wire p app (CloseWords.seen p k (4 * s + i.val))

/-- Chunk `k`'s link on the handoff chain against its digest words. -/
def handoffCheck (k : ℕ) : FormalCircuit Q Unit :=
  digestCheck (wire p app) (handoffBlocks p app k) fun i =>
    wire p app (SegmentWords.handoff p app.width k i.val)

/-- The checks, in order: the input state digest against `z_i`, the next state digest against
`z_{i+1}`, each chunk's IS, FS and handoff links, and the compiled rows. -/
def checks : List (FormalCircuit Q Unit) :=
  digestCheck (wire p app) (CloseBlock.stateBlocks p app) (fun i => .var (1 + i)) ::
    digestCheck (wire p app) (nextBlocks p app) (fun i => .var (5 + i)) ::
    (((List.range p.n).flatMap fun k =>
        [linkCheck p app 0 k, linkCheck p app 1 k, handoffCheck p app k]) ++
      [(constraintsCircuit (wire p app) (polyRows p app)).mapOut fun _ => ()])

/-- The checks as one program. -/
def program : FormalCircuit Q (List Unit) := listFC (checks p app)

/-- The segment close block: the witness words, then the checks' columns and rows. -/
def block : Block Q 4 :=
  ⟨SegmentWords.count p app.width + width ((program p app).main.ops (checksStart p app)),
    rows ((program p app).main.ops (checksStart p app))⟩

/-- The witness words of a block witness. -/
def words (ω : Fin (4 + (block p app).k) → F) : List F :=
  List.ofFn fun i : Fin (SegmentWords.count p app.width) =>
    ω ⟨4 + i.val, by simp only [block]; omega⟩

/-- The witness words of a block witness as an assignment, `0` past them. -/
def view (ω : Fin (4 + (block p app).k) → F) : ℕ → F := MemoryApp.wordOf (words p app ω)

/-- The handoff chain digest after the last chunk. -/
def handoffRootOf (v : ℕ → F) : Digest := fun i => (handoffAfter p app p.n i).eval v

/-! ### Values -/

theorem eval_handoffLane (v : ℕ → F) (base : ℕ) :
    (handoffLane p base).map (Expr.eval v) = (handoffSlot (ScanSlotBits.ofWords p v base)).lane := by
  simp [handoffLane, handoffSlot, ScanSlotBits.lane,
    ScanSlotBits.ofWords, Sym.scanValueBit, Sym.word, constE, Expr.eval_const]

theorem handoffLanes_values (v : ℕ → F) (k : ℕ) :
    (handoffLanes p k).map (Expr.eval v) =
      StepWitness.scanLaneBits fun j : Fin p.bScan =>
        handoffSlot (CloseBlock.slotOf p v 1 (k * p.bScan + j.val)) := by
  simp only [handoffLanes, List.map_flatten, List.map_ofFn, Function.comp_def,
    StepWitness.scanLaneBits]
  exact congrArg List.flatten (congrArg List.ofFn (funext fun j => eval_handoffLane p v _))

theorem handoffBlocks_values (v : ℕ → F) (k : ℕ) :
    (handoffBlocks p app k).map (List.map (Expr.eval v)) =
      [textWords (chainTag .mem), natWord k :: digestWords fun i => (handoffAfter p app k i).eval v,
        packWords (StepWitness.scanLaneBits fun j : Fin p.bScan =>
          handoffSlot (CloseBlock.slotOf p v 1 (k * p.bScan + j.val)))] := by
  simp only [handoffBlocks, List.map_cons, List.map_nil, MemoryApp.textE_values, Expr.eval_pack,
    handoffLanes_values, List.map_ofFn, Function.comp_def, digestWords]
  rfl

theorem nextBlocks_values (v : ℕ → F) :
    (nextBlocks p app).map (List.map (Expr.eval v)) =
      [textWords runTag, List.ofFn (CloseBlock.appOf p app v), (nextCarry p app).map (Expr.eval v)] := by
  simp only [nextBlocks, List.map_cons, List.map_nil, MemoryApp.textE_values,
    MemoryApp.wordsE_values]
  rfl

/-- The next start carry's words are those of `Segmented.startCarry` at the carry's segment word
plus one and the handoff root. -/
theorem nextCarry_values (plan : Plan) (app : PortApp plan.toGeometry) (v : ℕ → F) :
    (nextCarry plan.toGeometry app).map (Expr.eval v) =
      List.ofFn (runVector (Segmented.startCarry (context plan) (v 23 + 1).val
        (handoffRootOf plan.toGeometry app v))) := by
  simp [nextCarry, runVector, Segmented.startCarry, List.ofFn_succ, handoffRootOf, natWord_of_val,
    constE, Sym.word, natWord_zero, context, VerifierSetup.header, Expr.eval_const, Expr.eval_var,
    Expr.eval_hadd]

/-! ### What the rows mean -/

theorem handoffSlot_bits {slot : ScanSlotBits p} (bits : ∀ x ∈ slot.lane, IsBit x) :
    ∀ x ∈ (handoffSlot slot).lane, IsBit x := by
  intro x member
  rcases List.mem_append.mp member with inValue | inStamp
  · exact bits x (List.mem_append_left _ inValue)
  · obtain ⟨k, rfl⟩ := List.mem_ofFn.mp inStamp
    exact Or.inl rfl

theorem handoffSlot_decode (slot : ScanSlotBits p) :
    (handoffSlot slot).decode = ⟨slot.decode.value, 0⟩ := by
  simp only [handoffSlot, ScanSlotBits.decode, StepWitness.bitsNat_zero (bits := fun _ : Fin p.wTs => (0 : F))
    fun _ => rfl]

/-- The handoff chain after the first `k` chunks is the chain root over their packed handoff
lanes. -/
theorem handoff_of_links (valid : p.FieldValid) {v : ℕ → F}
    (bits : ∀ g < CloseWords.slots p, ∀ x ∈ (CloseBlock.slotOf p v 1 g).lane, IsBit x)
    (links : ∀ k < p.n,
      squeezeDigest (absorbed ((handoffBlocks p app k).map (List.map (Expr.eval v)))) =
        fun i => v (SegmentWords.handoff p app.width k i.val)) :
    ∀ k ≤ p.n, (fun i => (handoffAfter p app k i).eval v) =
      chainRoot hash .mem (planDigest p)
        ((List.ofFn fun k : Fin p.n => pack (scanLane p (List.ofFn fun j : Fin p.bScan =>
          (handoffSlot (CloseBlock.slotOf p v 1 (k.val * p.bScan + j.val))).decode))).take k)
  | 0, _ => by
    funext i
    simp [handoffAfter, constE, chainRoot_nil]
  | k + 1, hk => by
    have kBelow : k < fieldModulus := lt_trans (by omega) (Geometry.n_lt valid)
    have allBits := StepWitness.scanLaneBits_bits
      (slots := fun j : Fin p.bScan => handoffSlot (CloseBlock.slotOf p v 1 (k * p.bScan + j.val)))
      fun j => handoffSlot_bits p (bits _ (CloseBlock.chunk_lt p (by omega) j.isLt))
    have link := links k (by omega)
    rw [handoffBlocks_values] at link
    have step := chainLink_eq .mem (natWord k) (fun i => (handoffAfter p app k i).eval v) allBits
    rw [natWord_val kBelow, ← StepWitness.scanLane_ofFn] at step
    rw [StepWitness.take_succ_ofFn _ (by omega), chainRoot_append, List.length_take,
      List.length_ofFn, min_eq_left (by omega), ← handoff_of_links valid bits links k (by omega)]
    refine Eq.trans ?_ (link.symm.trans step)
    funext i
    simp [handoffAfter, Sym.word]

/-- The words' handoff root is `Segmented.handoffRoot` of the decoded final scan. -/
theorem handoffRoot_of_links (plan : Plan) (app : PortApp plan.toGeometry)
    (valid : plan.toGeometry.FieldValid) {v : ℕ → F}
    (bits : ∀ g < CloseWords.slots plan.toGeometry,
      ∀ x ∈ (CloseBlock.slotOf plan.toGeometry v 1 g).lane, IsBit x)
    (links : ∀ k < plan.n,
      squeezeDigest (absorbed ((handoffBlocks plan.toGeometry app k).map
        (List.map (Expr.eval v)))) = fun i => v (SegmentWords.handoff plan.toGeometry app.width k i.val)) :
    handoffRootOf plan.toGeometry app v =
      Segmented.handoffRoot (context plan) (CloseBlock.scanOf plan.toGeometry v).final := by
  have c := handoff_of_links plan.toGeometry app valid bits links plan.n le_rfl
  rw [List.take_of_length_le (by simp)] at c
  unfold handoffRootOf
  rw [c]
  simp only [Segmented.handoffRoot, Segmented.handoffScans, CloseBlock.scanOf,
    Protocols.Memory.WholeRun.scanLanes, CloseBlock.chunkOf, List.map_ofFn, Function.comp_def,
    handoffSlot_decode, context]

/-- The step-count rows make the index word's value `1` to `S_max · N`. -/
theorem count_of_rows (valid : p.FieldValid) {v : ℕ → F}
    (hold : ConstraintsHold v (countRows p app)) :
    1 ≤ (v 0).val ∧ (v 0).val ≤ p.sMax * p.n := by
  rw [countRows, hold_append, hold_bits, Rows.hold_two, eval_sub_eq_zero, eval_sub_eq_zero] at hold
  obtain ⟨bits, low, high⟩ := hold
  have lowAll : ∀ j : Fin p.wTs, IsBit (v (SegmentWords.low p app.width j.val)) := fun j =>
    bits _ (List.mem_map.mpr ⟨_, List.mem_append_left _ (List.mem_ofFn.mpr ⟨j, rfl⟩), rfl⟩)
  have highAll : ∀ j : Fin p.wTs, IsBit (v (SegmentWords.high p app.width j.val)) := fun j =>
    bits _ (List.mem_map.mpr ⟨_, List.mem_append_right _ (List.mem_ofFn.mpr ⟨j, rfl⟩), rfl⟩)
  have lowWord : (Expr.chunk (lowBits p app)).eval v =
      natWord (bitsNat fun j : Fin p.wTs => v (SegmentWords.low p app.width j.val)) := by
    rw [← bitsWord_eq lowAll]
    exact Expr.eval_bits v _
  have highWord : (Expr.chunk (highBits p app)).eval v =
      natWord (bitsNat fun j : Fin p.wTs => v (SegmentWords.high p app.width j.val)) := by
    rw [← bitsWord_eq highAll]
    exact Expr.eval_bits v _
  rw [lowWord, Expr.eval_sub] at low
  rw [highWord, Expr.eval_sub] at high
  simp only [Sym.word, Expr.eval_var, constE, Expr.eval_const] at low high
  have lowLt := bitsNat_lt fun j : Fin p.wTs => v (SegmentWords.low p app.width j.val)
  have highLt := bitsNat_lt fun j : Fin p.wTs => v (SegmentWords.high p app.width j.val)
  have small : 2 ^ p.wTs ≤ 2147483648 :=
    (Nat.pow_le_pow_right (by norm_num) valid.fieldEncoding).trans (by norm_num)
  have room : (4294967297 : ℕ) < fieldModulus := by decide
  have idxWord : v 0 = natWord ((bitsNat fun j : Fin p.wTs => v (SegmentWords.low p app.width j.val)) + 1) := by
    rw [natWord_add, natWord_one]
    linear_combination low
  have sumWord : natWord (p.sMax * p.n) =
      natWord ((bitsNat fun j : Fin p.wTs => v (SegmentWords.low p app.width j.val)) + 1 +
        bitsNat fun j : Fin p.wTs => v (SegmentWords.high p app.width j.val)) := by
    rw [natWord_add, ← idxWord]
    linear_combination high
  have sum := congrArg Fin.val sumWord
  rw [natWord_val (runIndices_lt valid.toValid), natWord_val (by omega)] at sum
  rw [idxWord, natWord_val (by omega)]
  omega

/-- Rows and chain links that hold are `Segmented.close` from the carry's opening root on the
decoded carry and scan, to the carry's timestamp and FS proposal and the words' handoff root, and
the carry's index is `1` to `S_max · N`. -/
theorem close_of_rows (plan : Plan) (app : PortApp plan.toGeometry)
    (valid : plan.toGeometry.FieldValid) {v : ℕ → F}
    (hold : ConstraintsHold v (polyRows plan.toGeometry app))
    (links : ∀ s < 2, ∀ k < plan.n,
      squeezeDigest (absorbed ((CloseBlock.linkBlocks plan.toGeometry s k).map
        (List.map (Expr.eval v)))) = fun i => v (CloseWords.seen plan.toGeometry k (4 * s + i.val)))
    (handoffs : ∀ k < plan.n,
      squeezeDigest (absorbed ((handoffBlocks plan.toGeometry app k).map
        (List.map (Expr.eval v)))) = fun i => v (SegmentWords.handoff plan.toGeometry app.width k i.val)) :
    Segmented.close (context plan) (CloseBlock.carryOf v).opening (CloseBlock.carryOf v)
        (CloseBlock.scanOf plan.toGeometry v) =
      some ((CloseBlock.carryOf v).ts, (CloseBlock.carryOf v).proposed.2,
        handoffRootOf plan.toGeometry app v) ∧
      1 ≤ (CloseBlock.carryOf v).idx ∧ (CloseBlock.carryOf v).idx ≤ plan.sMax * plan.n := by
  rw [polyRows, hold_append, hold_append] at hold
  obtain ⟨⟨hc, ho⟩, hn⟩ := hold
  obtain ⟨shaped, ops, isRoot, fsRoot, eq⟩ :=
    CloseBlock.conditions_of_rows plan.toGeometry valid hc links
  have hc' := hc
  rw [CloseBlock.polyRows, hold_append, hold_append] at hc'
  obtain ⟨⟨hb, -⟩, -⟩ := hc'
  have bits := fun g (hg : g < CloseWords.slots plan.toGeometry) =>
    CloseBlock.bits_of_rows plan.toGeometry hb (s := 1) (by norm_num) hg
  have opening : CloseBlock.initRootOf plan.toGeometry v = (CloseBlock.carryOf v).opening := by
    simp only [openingRows, hold_finRange_map, eval_sub_eq_zero] at ho
    funext i
    have h := ho i
    fin_cases i <;> exact h
  refine ⟨?_, count_of_rows plan.toGeometry app valid hn⟩
  unfold Segmented.close
  split
  · rw [handoffRoot_of_links plan app valid bits handoffs]
  · next h => exact (h ⟨shaped, ops, isRoot.trans opening, fsRoot, eq⟩).elim

/-! ### Soundness -/

theorem checks_assumptions : ∀ c ∈ checks p app, ∀ m, checksStart p app ≤ m →
    c.Assumptions m ∧ True := by
  intro c hc m hm
  have hw := (wiresBelow p app).mono hm
  have stateBelow : ∀ i < 9, (Lin.var i : Lin Q).DependsBelow m := fun i hi =>
    Lin.dependsBelow_var (by unfold checksStart at hm; omega)
  refine ⟨?_, trivial⟩
  simp only [checks, List.mem_cons, List.mem_append, List.mem_flatMap, List.mem_range,
    List.mem_nil_iff, or_false] at hc
  rcases hc with rfl | rfl | ⟨k, -, rfl | rfl | rfl⟩ | rfl
  · exact digestCheck_assumptions _ _ _ hw fun i => stateBelow _ (by omega)
  · exact digestCheck_assumptions _ _ _ hw fun i => stateBelow _ (by omega)
  · exact digestCheck_assumptions _ _ _ hw fun i => hw _
  · exact digestCheck_assumptions _ _ _ hw fun i => hw _
  · exact digestCheck_assumptions _ _ _ hw fun i => hw _
  · exact constraintsCircuit_assumptions _ _ hw

theorem program_assumptions : (program p app).Assumptions (checksStart p app) :=
  (listFC_assumptions (fun _ _ => True) (fun _ _ _ _ _ => trivial) _ _
    fun c hc m hm => checks_assumptions p app c hc m hm).1

variable {p app}

theorem wireValues_env (z : Fin 4 → F) (ω : Fin (4 + (block p app).k) → F) :
    wireValues (wire p app) ((block p app).env z ω) = view p app ω := by
  funext w
  unfold wireValues wire view MemoryApp.wordOf
  split
  · next hw =>
    rw [Lin.eval_var]
    have := (block p app).env_witness z ω ⟨4 + w, by simp only [block]; omega⟩
    rw [show 1 + 4 + (4 + w) = 9 + w by omega] at this
    rw [this, List.getD_eq_getElem _ _ (by simpa [words] using hw)]
    simp only [words, List.getElem_ofFn]
  · next hw =>
    rw [Lin.eval_zero]
    exact (List.getD_eq_default _ _ (by simp only [words, List.length_ofFn]; omega)).symm

variable (p app)

/-- Rows that hold make `z_i` the run state digest of the witness's application and carry words,
`z_{i+1}` the run state digest of its application words and its next start carry words, its
polynomial rows hold and each chunk's links hold. -/
theorem block_sound (z : Fin 4 → F) (ω : Fin (4 + (block p app).k) → F)
    (hv : (block p app).valid z ω) :
    List.ofFn z = runStateWords (List.ofFn (CloseBlock.appOf p app (view p app ω)))
        (List.ofFn fun i : Fin 28 => view p app ω i.val) ∧
      List.ofFn ((block p app).step z ω) =
        runStateWords (List.ofFn (CloseBlock.appOf p app (view p app ω)))
          ((nextCarry p app).map (Expr.eval (view p app ω))) ∧
      ConstraintsHold (view p app ω) (polyRows p app) ∧
      (∀ s < 2, ∀ k < p.n,
        squeezeDigest (absorbed ((CloseBlock.linkBlocks p s k).map
          (List.map (Expr.eval (view p app ω))))) =
          fun i => view p app ω (CloseWords.seen p k (4 * s + i.val))) ∧
      ∀ k < p.n,
        squeezeDigest (absorbed ((handoffBlocks p app k).map (List.map (Expr.eval (view p app ω))))) =
          fun i => view p app ω (SegmentWords.handoff p app.width k i.val) := by
  have spec := (program p app).sound (checksStart p app) ((block p app).env z ω)
    (program_assumptions p app) hv
  have get := fun c (hc : c ∈ checks p app) => listFC_spec (checks p app) spec c hc
  have hwv := wireValues_env (p := p) (app := app) z ω
  have bv : ∀ bs, blockValues (wire p app) ((block p app).env z ω) bs =
      bs.map (List.map (Expr.eval (view p app ω))) := fun bs => by
    rw [blockValues, hwv]
  have digestOf : ∀ bs (target : Fin 4 → Lin Q) (w : Fin 4 → ℕ),
      digestCheck (wire p app) bs target ∈ checks p app →
      (∀ i, target i = wire p app (w i)) →
      squeezeDigest (absorbed (bs.map (List.map (Expr.eval (view p app ω))))) =
        fun i => view p app ω (w i) := by
    intro bs target w mem htarget
    obtain ⟨_, h⟩ := get _ mem
    have link := digestCheck_sound _ _ _ h
    rw [bv] at link
    rw [link]
    funext i
    rw [htarget i, ← hwv]
    rfl
  obtain ⟨_, h₁⟩ := get _ (List.mem_cons_self ..)
  obtain ⟨_, h₂⟩ := get _ (List.mem_cons_of_mem _ (List.mem_cons_self ..))
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · have sIn := digestCheck_sound _ _ _ h₁
    rw [bv, CloseBlock.stateBlocks_values] at sIn
    have sIn' : squeezeDigest (absorbed [textWords runTag,
        List.ofFn (CloseBlock.appOf p app (view p app ω)),
        List.ofFn fun i : Fin 28 => view p app ω i.val]) = z := by
      rw [sIn]
      funext i
      rw [Lin.eval_var, (block p app).env_state z ω i]
    rw [runStateWords, digestWords, sIn']
  · have sOut := digestCheck_sound _ _ _ h₂
    rw [bv, nextBlocks_values] at sOut
    have sOut' : squeezeDigest (absorbed [textWords runTag,
        List.ofFn (CloseBlock.appOf p app (view p app ω)),
        (nextCarry p app).map (Expr.eval (view p app ω))]) = (block p app).step z ω := by
      rw [sOut]
      funext k
      rw [Lin.eval_var, show 5 + k.val = 1 + 4 + (Fin.castAdd (block p app).k k).val from by simp,
        (block p app).env_witness z ω]
      rfl
    rw [runStateWords, sOut']
    rfl
  · obtain ⟨_, h₃⟩ := get _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
      (List.mem_append_right _ (List.mem_singleton_self _))))
    have := constraintsCircuit_sound (wire p app) (polyRows p app) (MemoryApp.mapOut_spec.mp h₃)
    rwa [hwv] at this
  · intro s hs k hk
    have mem : linkCheck p app s k ∈ checks p app := by
      refine List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_append_left _
        (List.mem_flatMap.mpr ⟨k, List.mem_range.mpr hk, ?_⟩)))
      interval_cases s <;> simp
    exact digestOf _ _ (fun i => CloseWords.seen p k (4 * s + i.val)) mem fun _ => rfl
  · intro k hk
    have mem : handoffCheck p app k ∈ checks p app :=
      List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_append_left _
        (List.mem_flatMap.mpr ⟨k, List.mem_range.mpr hk, by simp⟩)))
    exact digestOf _ _ (fun i => SegmentWords.handoff p app.width k i.val) mem fun _ => rfl

/-! ### The refinement -/

/-- The segment close block refines `Segmented.close`: on a plan whose geometry fits the field, a
valid witness whose input state is the run state digest of application words `a` and a carry `c`
whose counters are field values, and whose output state is the run state digest of application
words `a'` and the start carry of segment `k` from root `h`, closes `c` from its opening root with
the decoded scan and hands off `h`, after `1` to `S_max · N` steps, with `k` the carry's segment
plus one and `a = a'`; or the input state digest of `a` and `c` collides with the witness's words,
or the output state digest collides with that of the witness's words. -/
theorem block_refines (plan : Plan) (app : PortApp plan.toGeometry)
    (valid : plan.toGeometry.FieldValid) (z : Fin 4 → F)
    (ω : Fin (4 + (block plan.toGeometry app).k) → F) (hv : (block plan.toGeometry app).valid z ω)
    {a a' : Fin app.width → F} {c : RunCarry} {k : ℕ} {h : Digest}
    (idx : c.idx < fieldModulus) (ts : c.ts < fieldModulus) (segment : c.segment + 1 < fieldModulus)
    (next : k < fieldModulus)
    (input : List.ofFn z = runStateWords (List.ofFn a) (List.ofFn (runVector c)))
    (output : List.ofFn ((block plan.toGeometry app).step z ω) =
      runStateWords (List.ofFn a') (List.ofFn (runVector (Segmented.startCarry (context plan) k h)))) :
    (∃ t fs, Segmented.close (context plan) c.opening c
          (CloseBlock.scanOf plan.toGeometry (view plan.toGeometry app ω)) = some (t, fs, h) ∧
        1 ≤ c.idx ∧ c.idx ≤ plan.sMax * plan.n ∧ k = c.segment + 1 ∧ a = a') ∨
      RunStateCollision (List.ofFn a) (List.ofFn (runVector c))
        (List.ofFn (CloseBlock.appOf plan.toGeometry app (view plan.toGeometry app ω)))
        (List.ofFn fun i : Fin 28 => view plan.toGeometry app ω i.val) ∨
      RunStateCollision (List.ofFn (CloseBlock.appOf plan.toGeometry app (view plan.toGeometry app ω)))
        (List.ofFn (runVector (Segmented.startCarry (context plan)
          (view plan.toGeometry app ω 23 + 1).val
          (handoffRootOf plan.toGeometry app (view plan.toGeometry app ω)))))
        (List.ofFn a') (List.ofFn (runVector (Segmented.startCarry (context plan) k h))) := by
  obtain ⟨sIn, sOut, hold, links, handoffs⟩ := block_sound plan.toGeometry app z ω hv
  rw [nextCarry_values] at sOut
  rcases runStateWords_eq_or_collision (by simpa using app.width_lt) (by simpa using app.width_lt)
      (by simp [fieldModulus, Params.v1Modulus]) (by simp [fieldModulus, Params.v1Modulus])
      (sOut.symm.trans output) with ⟨appOut, carryOut⟩ | collision
  · rcases runStateWords_eq_or_collision (by simpa using app.width_lt)
        (by simpa using app.width_lt) (by simp [fieldModulus, Params.v1Modulus])
        (by simp [fieldModulus, Params.v1Modulus]) (input.symm.trans sIn) with
      ⟨appIn, carryIn⟩ | collision
    · have carry : runVector c = fun i : Fin 28 => view plan.toGeometry app ω i :=
        List.ofFn_injective carryIn
      have decoded : CloseBlock.carryOf (view plan.toGeometry app ω) = c := by
        show decodeRunCarry _ = c
        rw [← carry, decodeRunCarry_runVector idx ts (by omega)]
      have starts := congrArg decodeRunCarry (List.ofFn_injective carryOut)
      have zero : (0 : ℕ) < fieldModulus := by decide
      rw [decodeRunCarry_runVector (c := Segmented.startCarry (context plan)
          (view plan.toGeometry app ω 23 + 1).val
          (handoffRootOf plan.toGeometry app (view plan.toGeometry app ω))) zero zero (Fin.isLt _),
        decodeRunCarry_runVector (c := Segmented.startCarry (context plan) k h) zero zero next]
        at starts
      have segmentWord : view plan.toGeometry app ω 23 = natWord c.segment :=
        (congrFun carry 23).symm
      have kEq : k = c.segment + 1 := by
        have := congrArg (·.segment) starts
        simp only [Segmented.startCarry] at this
        rw [← this, segmentWord, ← natWord_one, ← natWord_add, natWord_val segment]
      have hEq : handoffRootOf plan.toGeometry app (view plan.toGeometry app ω) = h := by
        have := congrArg (·.opening) starts
        simpa only [Segmented.startCarry] using this
      obtain ⟨closes, low, high⟩ := close_of_rows plan app valid hold links handoffs
      rw [decoded, hEq] at closes
      rw [decoded] at low high
      exact Or.inl ⟨_, _, closes, low, high, kEq, List.ofFn_injective (appIn.trans appOut)⟩
    · exact Or.inr (Or.inl collision)
  · exact Or.inr (Or.inr collision)

end SegmentClose

end ProtogaLattice.Exec.Memory.WholeRun
