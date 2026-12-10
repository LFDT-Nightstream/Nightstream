import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.SegmentClose
import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.CloseComplete

/-!
# The honest segment close witness

Decision record: `paper/decisions/DR-038-incremental-memory.md`, Route A, item 5. The segment close
block is complete. On a carry that `Segmented.close` accepts from its opening root after `1` to
`S_max · N` steps, the honest witness is valid on the run state digest of the application words and
the carry. Its output state is the run state digest of the same application words and the next
segment's start carry, from the final scan's handoff root, and its words decode to the scan.

* `SegmentClose.honestTail`: the words past DR-037's close words: the handoff chain digests after
  each chunk and the bits of `idx − 1` and of `S_max · N − idx`. DR-037's honest words come first
  (`CloseBlock.honestView` with this tail).
* `SegmentClose.honest_rows`, `SegmentClose.honest_handoffs`: the honest words meet the rows and
  each chunk's handoff link.
* `SegmentClose.block_complete`: the honest witness is valid, and its output state hands off the
  next segment's start carry.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory
open Circuit
open Fin.CommRing

local notation "Q" => fieldModulus

namespace SegmentClose

/-! ### The honest words -/

variable (p : Geometry)

/-- Word `i mod 4` of the handoff chain digest after chunk `k`. -/
def honestHandoff (scan : Protocols.Memory.WholeRun.Scan) (k i : ℕ) : F :=
  chainRoot hash .mem (planDigest p)
    ((Protocols.Memory.WholeRun.scanLanes p (Segmented.handoffScans scan.final)).take (k + 1))
    ⟨i % 4, Nat.mod_lt _ (by norm_num)⟩

/-- The segment close's words past DR-037's: the handoff chain digests after each chunk, the bits
of `idx − 1` and the bits of `S_max · N − idx`. -/
def honestTail (c : RunCarry) (scan : Protocols.Memory.WholeRun.Scan) : List F :=
  List.ofFn (fun w : Fin (4 * p.n) => honestHandoff p scan (w.val / 4) (w.val % 4)) ++
    List.ofFn (natBits p.wTs (c.idx - 1)) ++ List.ofFn (natBits p.wTs (p.sMax * p.n - c.idx))

variable (app : PortApp p)

/-- The honest witness words: DR-037's close words, then the segment's. -/
def honestWords (c : RunCarry) (scan : Protocols.Memory.WholeRun.Scan) (a : Fin app.width → F) :
    List F :=
  CloseBlock.honestWords p app c scan a ++ honestTail p c scan

/-- The honest output state: the run state digest of `a` and the next start carry's words on the
honest words. -/
def nextState (c : RunCarry) (scan : Protocols.Memory.WholeRun.Scan) (a : Fin app.width → F) :
    Fin 4 → F :=
  fun j => (runStateWords (List.ofFn a) ((nextCarry p app).map
    (Expr.eval (CloseBlock.honestView p app c scan a (honestTail p c scan))))).getD j.val 0

/-- The honest segment close witness on the run state digest of `a` and `c`: the honest words, then
the checks' columns as the prover fills them. -/
def honestWitness (c : RunCarry) (scan : Protocols.Memory.WholeRun.Scan) (a : Fin app.width → F) :
    Fin (4 + (block p app).k) → F :=
  fun j => fill ((program p app).main.ops (checksStart p app))
    (MemoryApp.startEnv ((RunBlock.blockBinding p app).digest a (runVector c))
      (nextState p app c scan a) (honestWords p app c scan a)) (5 + j.val)

/-! ### The honest words by region -/

variable {p app} {c : RunCarry} {scan : Protocols.Memory.WholeRun.Scan} {a : Fin app.width → F}

theorem honestWords_length :
    (honestWords p app c scan a).length = SegmentWords.count p app.width := by
  simp only [honestWords, honestTail, CloseBlock.honestWords, List.length_append, List.length_ofFn,
    SegmentWords.count]
  omega

theorem honestView_tail {w : ℕ} (hw : CloseWords.count p app.width ≤ w) :
    CloseBlock.honestView p app c scan a (honestTail p c scan) w =
      (honestTail p c scan).getD (w - CloseWords.count p app.width) 0 := by
  unfold CloseBlock.honestView MemoryApp.wordOf
  rw [List.getD_append_right _ _ _ _ (by simpa [CloseBlock.honestWords] using hw)]
  simp [CloseBlock.honestWords]

theorem honestView_handoff {k i : ℕ} (hk : k < p.n) (hi : i < 4) :
    CloseBlock.honestView p app c scan a (honestTail p c scan) (SegmentWords.handoff p app.width k i) =
      honestHandoff p scan k i := by
  rw [honestView_tail (by unfold SegmentWords.handoff; omega), honestTail,
    show SegmentWords.handoff p app.width k i - CloseWords.count p app.width = 4 * k + i by
      unfold SegmentWords.handoff; omega,
    List.append_assoc, List.getD_append _ _ _ _ (by simp; omega),
    List.getD_eq_getElem _ _ (by simp; omega), List.getElem_ofFn]
  show honestHandoff p scan ((4 * k + i) / 4) ((4 * k + i) % 4) = _
  rw [show (4 * k + i) / 4 = k by omega, show (4 * k + i) % 4 = i by omega]

theorem honestView_low {j : ℕ} (hj : j < p.wTs) :
    CloseBlock.honestView p app c scan a (honestTail p c scan) (SegmentWords.low p app.width j) =
      natBits p.wTs (c.idx - 1) ⟨j, hj⟩ := by
  rw [honestView_tail (by unfold SegmentWords.low; omega), honestTail,
    show SegmentWords.low p app.width j - CloseWords.count p app.width = 4 * p.n + j by
      unfold SegmentWords.low; omega,
    List.append_assoc, List.getD_append_right _ _ _ _ (by simp), List.length_ofFn,
    show 4 * p.n + j - 4 * p.n = j by omega, List.getD_append _ _ _ _ (by simp; omega),
    List.getD_eq_getElem _ _ (by simp; omega), List.getElem_ofFn]

theorem honestView_high {j : ℕ} (hj : j < p.wTs) :
    CloseBlock.honestView p app c scan a (honestTail p c scan) (SegmentWords.high p app.width j) =
      natBits p.wTs (p.sMax * p.n - c.idx) ⟨j, hj⟩ := by
  rw [honestView_tail (by unfold SegmentWords.high; omega), honestTail,
    show SegmentWords.high p app.width j - CloseWords.count p app.width = 4 * p.n + p.wTs + j by
      unfold SegmentWords.high; omega,
    List.getD_append_right _ _ _ _ (by simp), List.length_append, List.length_ofFn,
    List.length_ofFn, show 4 * p.n + p.wTs + j - (4 * p.n + p.wTs) = j by omega,
    List.getD_eq_getElem _ _ (by simp; omega), List.getElem_ofFn]

/-! ### The handoff chain -/

theorem honest_handoffAfter :
    ∀ k ≤ p.n, (fun i => (handoffAfter p app k i).eval
        (CloseBlock.honestView p app c scan a (honestTail p c scan))) =
      chainRoot hash .mem (planDigest p)
        ((Protocols.Memory.WholeRun.scanLanes p (Segmented.handoffScans scan.final)).take k)
  | 0, _ => by
    funext i
    simp [handoffAfter, constE, chainRoot_nil]
  | k + 1, hk => by
    funext i
    show CloseBlock.honestView p app c scan a (honestTail p c scan)
      (SegmentWords.handoff p app.width k i.val) = _
    rw [honestView_handoff (by omega) i.isLt, honestHandoff,
      show (⟨i.val % 4, Nat.mod_lt _ (by norm_num)⟩ : Fin 4) = i from
        Fin.ext (Nat.mod_eq_of_lt i.isLt)]

/-- The final scan's handoff lanes are the packed handoff lanes of the honest words' FS slots. -/
theorem handoffLanes_honest (shaped : scan.Shaped p) :
    Protocols.Memory.WholeRun.scanLanes p (Segmented.handoffScans scan.final) =
      List.ofFn fun k : Fin p.n => pack (scanLane p (List.ofFn fun j : Fin p.bScan =>
        (handoffSlot (CloseBlock.slotOf p (CloseBlock.honestView p app c scan a (honestTail p c scan))
          1 (k.val * p.bScan + j.val))).decode)) := by
  have final := CloseBlock.chunks_honest (app := app) (c := c) (a := a)
    (tail := honestTail p c scan) shaped (s := 1) (by norm_num)
  rw [CloseBlock.scanChunks_one] at final
  rw [← final]
  simp only [Segmented.handoffScans, Protocols.Memory.WholeRun.scanLanes, CloseBlock.chunkOf,
    List.map_ofFn, Function.comp_def, handoffSlot_decode]

/-- The honest words meet each chunk's link on the handoff chain. -/
theorem honest_handoffs (valid : p.FieldValid) (shaped : scan.Shaped p) {k : ℕ} (hk : k < p.n) :
    squeezeDigest (absorbed ((handoffBlocks p app k).map
        (List.map (Expr.eval (CloseBlock.honestView p app c scan a (honestTail p c scan)))))) =
      fun i => CloseBlock.honestView p app c scan a (honestTail p c scan)
        (SegmentWords.handoff p app.width k i.val) := by
  have kBelow : k < fieldModulus := lt_trans hk (Geometry.n_lt valid)
  have allBits := StepWitness.scanLaneBits_bits
    (slots := fun j : Fin p.bScan => handoffSlot (CloseBlock.slotOf p
      (CloseBlock.honestView p app c scan a (honestTail p c scan)) 1 (k * p.bScan + j.val)))
    fun j => handoffSlot_bits p
      (CloseBlock.honest_slotBits (by norm_num) (CloseBlock.chunk_lt p hk j.isLt))
  have step := chainLink_eq .mem (natWord k) (fun i => (handoffAfter p app k i).eval
    (CloseBlock.honestView p app c scan a (honestTail p c scan))) allBits
  rw [natWord_val kBelow, ← StepWitness.scanLane_ofFn] at step
  have after := honest_handoffAfter (app := app) (c := c) (scan := scan) (a := a) (k + 1) hk
  rw [handoffLanes_honest shaped, StepWitness.take_succ_ofFn _ hk, chainRoot_append,
    List.length_take, List.length_ofFn, min_eq_left (by omega), ← handoffLanes_honest shaped,
    ← honest_handoffAfter k (by omega)] at after
  have tail : (fun i => (handoffAfter p app (k + 1) i).eval
      (CloseBlock.honestView p app c scan a (honestTail p c scan))) =
      fun i => CloseBlock.honestView p app c scan a (honestTail p c scan)
        (SegmentWords.handoff p app.width k i.val) := by
    funext i
    simp [handoffAfter, Sym.word]
  rw [handoffBlocks_values]
  exact step.trans (after.symm.trans tail)

/-! ### The honest words meet the rows -/

theorem honest_countRows (valid : p.Valid) (low : 1 ≤ c.idx) (high : c.idx ≤ p.sMax * p.n) :
    ConstraintsHold (CloseBlock.honestView p app c scan a (honestTail p c scan)) (countRows p app) := by
  have range : p.sMax * p.n < 2 ^ p.wTs :=
    lt_of_le_of_lt (Nat.le_mul_of_pos_right _ valid.positive.1) valid.timestampRange
  have lowWord : (Expr.chunk (lowBits p app)).eval
      (CloseBlock.honestView p app c scan a (honestTail p c scan)) = natWord (c.idx - 1) := by
    refine (Expr.eval_bits _ _).trans ?_
    rw [← bitsWord_natBits (n := p.wTs) (by omega)]
    exact congrArg bitsWord (funext fun j => honestView_low j.isLt)
  have highWord : (Expr.chunk (highBits p app)).eval
      (CloseBlock.honestView p app c scan a (honestTail p c scan)) =
        natWord (p.sMax * p.n - c.idx) := by
    refine (Expr.eval_bits _ _).trans ?_
    rw [← bitsWord_natBits (n := p.wTs) (by omega)]
    exact congrArg bitsWord (funext fun j => honestView_high j.isLt)
  have idxWord : CloseBlock.honestView p app c scan a (honestTail p c scan) 0 = natWord c.idx :=
    CloseBlock.honestView_carry (i := 0) (by norm_num)
  rw [countRows, hold_append, hold_bits, Rows.hold_two, eval_sub_eq_zero, eval_sub_eq_zero,
    lowWord, highWord, Expr.eval_sub, Expr.eval_sub]
  refine ⟨fun x hx => ?_, ?_, ?_⟩
  · simp only [lowBits, highBits, List.map_append, List.map_ofFn, List.mem_append, List.mem_ofFn,
      Function.comp_apply] at hx
    rcases hx with ⟨j, rfl⟩ | ⟨j, rfl⟩
    · simp only [Sym.word, Expr.eval_var]
      rw [honestView_low j.isLt]
      exact bitWord_isBit _
    · simp only [Sym.word, Expr.eval_var]
      rw [honestView_high j.isLt]
      exact bitWord_isBit _
  · simp only [Sym.word, Expr.eval_var, constE, Expr.eval_const, idxWord]
    rw [← Nat.sub_add_cancel low, natWord_add, natWord_one, Nat.add_sub_cancel]
    ring
  · simp only [Sym.word, Expr.eval_var, constE, Expr.eval_const, idxWord]
    rw [← Nat.sub_add_cancel high, natWord_add, Nat.add_sub_cancel]
    ring

/-- On a carry that `Segmented.close` accepts from its opening root after `1` to `S_max · N` steps,
the honest words meet every polynomial row of the plan's segment close. -/
theorem honest_rows (plan : Plan) {app : PortApp plan.toGeometry} {a : Fin app.width → F}
    (valid : plan.toGeometry.FieldValid) {out : ℕ × Digest × Digest}
    (closes : Segmented.close (context plan) c.opening c scan = some out)
    (low : 1 ≤ c.idx) (high : c.idx ≤ plan.sMax * plan.n) :
    ConstraintsHold (CloseBlock.honestView plan.toGeometry app c scan a
      (honestTail plan.toGeometry c scan)) (polyRows plan.toGeometry app) := by
  unfold Segmented.close at closes
  split at closes
  · next conditions =>
    obtain ⟨shaped, ops, isRoot, fsRoot, balanced⟩ := conditions
    rw [polyRows, hold_append, hold_append]
    refine ⟨⟨CloseBlock.honest_rows_of plan valid shaped ops fsRoot balanced, ?_⟩,
      honest_countRows valid.toValid low high⟩
    simp only [openingRows, hold_finRange_map, eval_sub_eq_zero]
    intro i
    have init := congrFun (CloseBlock.initRootOf_honest (app := app) (c := c) (a := a)
      (tail := honestTail plan.toGeometry c scan) shaped) i
    refine init.trans ((congrFun isRoot i).trans ?_)
    show _ = CloseBlock.honestView plan.toGeometry app c scan a (honestTail plan.toGeometry c scan)
      (24 + i.val)
    rw [CloseBlock.honestView_carry (by omega)]
    fin_cases i <;> rfl
  · exact absurd closes (by simp)

/-! ### Completeness -/

/-- Honest words that meet the rows, the chain links and the handoff links meet every check's
precondition, at every start from the checks', on every assignment that agrees below it with the one
the prover starts from. -/
theorem honest_checks_pre
    (rows : ConstraintsHold (CloseBlock.honestView p app c scan a (honestTail p c scan))
      (polyRows p app))
    (links : ∀ s < 2, ∀ k < p.n,
      squeezeDigest (absorbed ((CloseBlock.linkBlocks p s k).map
          (List.map (Expr.eval (CloseBlock.honestView p app c scan a (honestTail p c scan)))))) =
        fun i => CloseBlock.honestView p app c scan a (honestTail p c scan)
          (CloseWords.seen p k (4 * s + i.val)))
    (handoffs : ∀ k < p.n,
      squeezeDigest (absorbed ((handoffBlocks p app k).map
          (List.map (Expr.eval (CloseBlock.honestView p app c scan a (honestTail p c scan)))))) =
        fun i => CloseBlock.honestView p app c scan a (honestTail p c scan)
          (SegmentWords.handoff p app.width k i.val)) :
    ∀ ch ∈ checks p app, ∀ m, checksStart p app ≤ m → ∀ env' : Circuit.Env Q,
      (∀ i < checksStart p app, env' i = MemoryApp.startEnv
        ((RunBlock.blockBinding p app).digest a (runVector c)) (nextState p app c scan a)
        (honestWords p app c scan a) i) → ch.Pre m env' := by
  intro ch hch m hm env' agree
  have hw := (wiresBelow p app).mono hm
  have hwv : wireValues (wire p app) env' =
      CloseBlock.honestView p app c scan a (honestTail p c scan) := by
    rw [wireValues_agree (wiresBelow p app) agree]
    funext w
    unfold wireValues wire
    split
    · next hw =>
      rw [Lin.eval_var, MemoryApp.startEnv_word]
      rfl
    · next hw =>
      rw [Lin.eval_zero]
      have length := honestWords_length (p := p) (app := app) (c := c) (scan := scan) (a := a)
      unfold honestWords at length
      exact (List.getD_eq_default _ _ (by omega)).symm
  have bv : ∀ bs, blockValues (wire p app) env' bs =
      bs.map (List.map (Expr.eval (CloseBlock.honestView p app c scan a (honestTail p c scan)))) :=
    fun bs => by rw [blockValues, hwv]
  have below : ∀ i < 9, i < checksStart p app := fun i hi => by unfold checksStart; omega
  have varBelow : ∀ i < 9, (Lin.var i : Lin Q).DependsBelow m := fun i hi =>
    Lin.dependsBelow_var (by have := below i hi; omega)
  simp only [checks, List.mem_cons, List.mem_append, List.mem_flatMap, List.mem_range,
    List.mem_nil_iff, or_false] at hch
  rcases hch with rfl | rfl | ⟨k, hk, rfl | rfl | rfl⟩ | rfl
  · refine digestCheck_pre _ _ _ hw (fun k => varBelow _ (by omega)) ?_
    rw [bv, CloseBlock.stateBlocks_values, CloseBlock.appOf_honest, CloseBlock.carryWords_honest]
    funext k
    rw [Lin.eval_var, agree _ (below _ (by omega)), MemoryApp.startEnv_state]
    show _ = (runStateWords _ _).getD k 0
    rw [runStateWords, digestWords, List.getD_eq_getElem _ _ (by simp), List.getElem_ofFn]
  · refine digestCheck_pre _ _ _ hw (fun k => varBelow _ (by omega)) ?_
    rw [bv, nextBlocks_values, CloseBlock.appOf_honest]
    funext k
    rw [Lin.eval_var, agree _ (below _ (by omega)), MemoryApp.startEnv_next]
    show _ = (runStateWords _ _).getD k 0
    rw [runStateWords, digestWords, List.getD_eq_getElem _ _ (by simp), List.getElem_ofFn]
  · refine digestCheck_pre _ _ _ hw (fun i => hw _) ?_
    rw [bv, links 0 (by norm_num) k hk]
    funext i
    exact (congrFun hwv _).symm
  · refine digestCheck_pre _ _ _ hw (fun i => hw _) ?_
    rw [bv, links 1 (by norm_num) k hk]
    funext i
    exact (congrFun hwv _).symm
  · refine digestCheck_pre _ _ _ hw (fun i => hw _) ?_
    rw [bv, handoffs k hk]
    funext i
    exact (congrFun hwv _).symm
  · refine MemoryApp.mapOut_pre.mpr (constraintsCircuit_pre _ _ hw ?_)
    rw [hwv]
    exact rows

/-- Honest words that meet the rows and the links make the honest witness valid on
the run state digest of `a` and `c`, its output state the honest output state and its words the
honest words. -/
theorem honest_valid
    (rows : ConstraintsHold (CloseBlock.honestView p app c scan a (honestTail p c scan))
      (polyRows p app))
    (links : ∀ s < 2, ∀ k < p.n,
      squeezeDigest (absorbed ((CloseBlock.linkBlocks p s k).map
          (List.map (Expr.eval (CloseBlock.honestView p app c scan a (honestTail p c scan)))))) =
        fun i => CloseBlock.honestView p app c scan a (honestTail p c scan)
          (CloseWords.seen p k (4 * s + i.val)))
    (handoffs : ∀ k < p.n,
      squeezeDigest (absorbed ((handoffBlocks p app k).map
          (List.map (Expr.eval (CloseBlock.honestView p app c scan a (honestTail p c scan)))))) =
        fun i => CloseBlock.honestView p app c scan a (honestTail p c scan)
          (SegmentWords.handoff p app.width k i.val)) :
    (block p app).valid ((RunBlock.blockBinding p app).digest a (runVector c))
        (honestWitness p app c scan a) ∧
      (block p app).step ((RunBlock.blockBinding p app).digest a (runVector c))
          (honestWitness p app c scan a) = nextState p app c scan a ∧
      words p app (honestWitness p app c scan a) = honestWords p app c scan a := by
  have hP : (program p app).Pre (checksStart p app)
      (MemoryApp.startEnv ((RunBlock.blockBinding p app).digest a (runVector c))
        (nextState p app c scan a) (honestWords p app c scan a)) :=
    MemoryApp.listFC_pre_agree _ _ _ (fun ch hch m hm => (checks_assumptions p app ch hch m hm).1)
      (honest_checks_pre rows links handoffs)
  obtain ⟨agree, hold⟩ := (program p app).complete _ _ (program_assumptions p app) hP
  have early : ∀ i < checksStart p app,
      fill ((program p app).main.ops (checksStart p app))
          (MemoryApp.startEnv ((RunBlock.blockBinding p app).digest a (runVector c))
            (nextState p app c scan a) (honestWords p app c scan a)) i =
        MemoryApp.startEnv ((RunBlock.blockBinding p app).digest a (runVector c))
          (nextState p app c scan a) (honestWords p app c scan a) i :=
    fun i hi => agree i (Or.inl hi)
  have start9 : 9 ≤ checksStart p app := by unfold checksStart; omega
  refine ⟨?_, ?_, ?_⟩
  · have henv : fill ((program p app).main.ops (checksStart p app))
          (MemoryApp.startEnv ((RunBlock.blockBinding p app).digest a (runVector c))
            (nextState p app c scan a) (honestWords p app c scan a)) =
        (block p app).env ((RunBlock.blockBinding p app).digest a (runVector c))
          (honestWitness p app c scan a) := by
      refine (block p app).env_eq _ _ ?_ (fun j => ?_) (fun j => ?_) fun col hcol => ?_
      · rw [early 0 (by omega)]
        rfl
      · rw [early _ (by omega), MemoryApp.startEnv_state]
      · rw [show 1 + 4 + j.val = 5 + j.val by omega]
        rfl
      · have past : checksStart p app + width ((program p app).main.ops (checksStart p app)) ≤
            col := by
          simp only [Block.width, block, checksStart] at hcol ⊢
          omega
        rw [agree col (Or.inr past)]
        unfold MemoryApp.startEnv
        rw [ite_eq_right (show ¬ col = 0 by omega), dite_eq_right (show ¬ col - 1 < 4 by omega),
          dite_eq_right (show ¬ col - 5 < 4 by omega),
          List.getD_eq_default _ _ (by
            rw [honestWords_length]
            unfold checksStart at past
            omega)]
    show RowsHold ((block p app).env _ _) (block p app).rows
    rw [← henv]
    exact hold
  · funext j
    show fill _ _ (5 + j.val) = _
    rw [early _ (by omega), MemoryApp.startEnv_next]
  · apply List.ext_getElem (by simp [words, honestWords_length])
    intro k h₁ h₂
    simp only [words, List.getElem_ofFn]
    show fill _ _ (5 + (4 + k)) = _
    rw [show 5 + (4 + k) = 9 + k by omega,
      early _ (by unfold checksStart; simp [words] at h₁; omega), MemoryApp.startEnv_word,
      List.getD_eq_getElem _ _ h₂]

/-- The segment close block is complete: on a plan whose geometry fits the field, a carry that
`Segmented.close` accepts from its opening root on a scan after `1` to `S_max · N` steps, whose
segment index plus one is below `q`, the honest witness is valid on the run state digest of
application words `a` and the carry, its output state is the run state digest of `a` and the start
carry of the next segment from the final scan's handoff root, and its words decode to the scan. -/
theorem block_complete (plan : Plan) (app : PortApp plan.toGeometry)
    (valid : plan.toGeometry.FieldValid) {c : RunCarry} {scan : Protocols.Memory.WholeRun.Scan}
    {out : ℕ × Digest × Digest} (closes : Segmented.close (context plan) c.opening c scan = some out)
    (low : 1 ≤ c.idx) (high : c.idx ≤ plan.sMax * plan.n) (segment : c.segment + 1 < fieldModulus)
    (a : Fin app.width → F) :
    (block plan.toGeometry app).valid
        ((RunBlock.blockBinding plan.toGeometry app).digest a (runVector c))
        (honestWitness plan.toGeometry app c scan a) ∧
      List.ofFn ((block plan.toGeometry app).step
          ((RunBlock.blockBinding plan.toGeometry app).digest a (runVector c))
          (honestWitness plan.toGeometry app c scan a)) =
        runStateWords (List.ofFn a) (List.ofFn (runVector (Segmented.startCarry (context plan)
          (c.segment + 1) (Segmented.handoffRoot (context plan) scan.final)))) ∧
      CloseBlock.scanOf plan.toGeometry
        (view plan.toGeometry app (honestWitness plan.toGeometry app c scan a)) = scan := by
  have shaped : scan.Shaped plan.toGeometry := by
    unfold Segmented.close at closes
    split at closes
    · next conditions => exact conditions.1
    · exact absurd closes (by simp)
  have links := fun s (hs : s < 2) k (hk : k < plan.n) =>
    CloseBlock.honest_links (app := app) (c := c) (a := a) (tail := honestTail plan.toGeometry c scan)
      valid shaped hs hk
  have handoffs := fun k (hk : k < plan.n) =>
    honest_handoffs (app := app) (c := c) (a := a) valid shaped hk
  obtain ⟨hv, hout, hwords⟩ := honest_valid (p := plan.toGeometry)
    (honest_rows plan valid closes low high) links handoffs
  have scanned : CloseBlock.scanOf plan.toGeometry
      (CloseBlock.honestView plan.toGeometry app c scan a (honestTail plan.toGeometry c scan)) =
        scan := CloseBlock.scanOf_honest shaped
  refine ⟨hv, ?_, ?_⟩
  · rw [hout]
    have state : List.ofFn (nextState plan.toGeometry app c scan a) =
        runStateWords (List.ofFn a) ((nextCarry plan.toGeometry app).map (Expr.eval
          (CloseBlock.honestView plan.toGeometry app c scan a (honestTail plan.toGeometry c scan)))) :=
      CloseBlock.ofFn_getD (runStateWords_length _ _)
    rw [state, nextCarry_values]
    have segmentWord : CloseBlock.honestView plan.toGeometry app c scan a
        (honestTail plan.toGeometry c scan) 23 = natWord c.segment :=
      CloseBlock.honestView_carry (i := 23) (by norm_num)
    have root := handoffRoot_of_links plan app valid
      (fun g hg => CloseBlock.honest_slotBits (by norm_num) hg) handoffs
    rw [scanned] at root
    rw [segmentWord, ← natWord_one, ← natWord_add, natWord_val segment, root]
  · rw [view, hwords]
    exact scanned

end SegmentClose

end ProtogaLattice.Exec.Memory.WholeRun
