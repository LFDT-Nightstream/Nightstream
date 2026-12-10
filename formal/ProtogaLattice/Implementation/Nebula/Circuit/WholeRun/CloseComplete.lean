import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.CloseRun
import ProtogaLattice.Proofs.Nebula.Circuit.Encodings

/-!
# The honest close witness

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. The close block is
complete. On a carry whose counters are field values and a scan that `WholeRun.close` accepts, the
honest witness, computed from them and the application words, is valid on the run state digest of
those words and the carry. Its output state is the claim digest of the application words, the
carry's timestamp, its FS proposal and the plan's `D_init`, and its words decode to the scan.

* `CloseBlock.honestWord`, `CloseBlock.honestWords`: the honest words, region by region of the
  close's layout: the carry words, each scan slot's bits, each copy's running products, the chain
  digests after each chunk and the application words.
* `CloseBlock.honestWitness`: the honest words, then the checks' columns as the prover fills them.
* `CloseBlock.honest_rows`, `CloseBlock.honest_links`: the honest words meet the polynomial rows and
  each chunk's links.
* `CloseBlock.block_complete`: the honest witness is valid, and its output state is the claim
  digest.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory
open Circuit
open Fin.CommRing

local notation "Q" => fieldModulus

namespace CloseBlock

theorem div_mod_of_lt {i b o : ℕ} (ho : o < b) : (i * b + o) / b = i ∧ (i * b + o) % b = o := by
  have hb : 0 < b := by omega
  constructor
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hb, Nat.div_eq_of_lt ho, Nat.zero_add]
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ho]

theorem getD_mem_or {α : Type} (l : List α) (i : ℕ) (d : α) : l.getD i d ∈ l ∨ l.getD i d = d := by
  rw [List.getD_eq_getElem?_getD]
  cases h : l[i]? with
  | none => exact Or.inr rfl
  | some x => exact Or.inl (List.mem_of_getElem? h)

/-! ### The honest words -/

variable (p : Geometry)

/-- The chunks of scan `s`: the IS chunks for `0`, the FS chunks otherwise. -/
def scanChunks (scan : Protocols.Memory.WholeRun.Scan) (s : ℕ) : List (List ScanSlot) :=
  if s = 0 then scan.initial else scan.final

/-- Slot `g` of scan `s`: slot `g mod B_scan` of chunk `g / B_scan`, and the zero slot past them. -/
def honestSlot (scan : Protocols.Memory.WholeRun.Scan) (s g : ℕ) : ScanSlot :=
  ((scanChunks scan s).getD (g / p.bScan) []).getD (g % p.bScan) ⟨0, 0⟩

/-- Word `o` of slot `i` of the two scans in turn: the slot's lane bits. -/
def honestSlotWord (scan : Protocols.Memory.WholeRun.Scan) (i o : ℕ) : F :=
  (encodeScan p (honestSlot p scan (i / CloseWords.slots p) (i % CloseWords.slots p))).lane.getD o 0

/-- Copy `cc mod 3` of the running products of scan `cc / 3` after slot `g`, under the carry's
challenge. -/
def honestProduct (c : RunCarry) (scan : Protocols.Memory.WholeRun.Scan) (cc g : ℕ) : F :=
  scanFactor p (c.eta ⟨cc % 3, Nat.mod_lt _ (by norm_num)⟩) 0
    ((List.range (g + 1)).map (honestSlot p scan (cc / 3)))

/-- Word `i mod 4` of the chain digest of scan `i / 4` after chunk `k`. -/
def honestSeen (scan : Protocols.Memory.WholeRun.Scan) (k i : ℕ) : F :=
  chainRoot hash .mem (planDigest p)
    ((Protocols.Memory.WholeRun.scanLanes p (scanChunks scan (i / 4))).take (k + 1))
    ⟨i % 4, Nat.mod_lt _ (by norm_num)⟩

variable (app : PortApp p)

/-- Word `w` of the honest witness of carry `c`, scan `scan` and application words `a`. -/
def honestWord (c : RunCarry) (scan : Protocols.Memory.WholeRun.Scan) (a : Fin app.width → F)
    (w : ℕ) : F :=
  if h : w < 28 then runVector c ⟨w, h⟩
  else if w < CloseWords.product p 0 0 then
    honestSlotWord p scan ((w - 28) / p.scanWidth) ((w - 28) % p.scanWidth)
  else if w < CloseWords.seen p 0 0 then
    honestProduct p c scan ((w - CloseWords.product p 0 0) / CloseWords.slots p)
      ((w - CloseWords.product p 0 0) % CloseWords.slots p)
  else if w < CloseWords.memoryCount p then
    honestSeen p scan ((w - CloseWords.seen p 0 0) / 8) ((w - CloseWords.seen p 0 0) % 8)
  else if h : w - CloseWords.memoryCount p < app.width then a ⟨_, h⟩ else 0

/-- The honest witness words. -/
def honestWords (c : RunCarry) (scan : Protocols.Memory.WholeRun.Scan) (a : Fin app.width → F) :
    List F :=
  List.ofFn fun w : Fin (CloseWords.count p app.width) => honestWord p app c scan a w.val

/-- The honest witness words, then the words `tail`, as an assignment, `0` past them. A block that
extends the close's words, such as DR-038's segment close, passes its own words as `tail`. -/
def honestView (c : RunCarry) (scan : Protocols.Memory.WholeRun.Scan) (a : Fin app.width → F)
    (tail : List F) : ℕ → F :=
  MemoryApp.wordOf (honestWords p app c scan a ++ tail)

/-- The IS chain root of a scan: the memory chain root over its IS chunks' packed lanes. -/
def initRoot (scan : Protocols.Memory.WholeRun.Scan) : Digest :=
  chainRoot hash .mem (planDigest p) (Protocols.Memory.WholeRun.scanLanes p scan.initial)

/-- The claim state of application words `a`, carry `c` and scan `scan`: the claim digest of `a`,
`c`'s timestamp, `c`'s FS proposal and `scan`'s IS chain root. -/
def claimState (a : Fin app.width → F) (c : RunCarry) (scan : Protocols.Memory.WholeRun.Scan) :
    Fin 4 → F :=
  fun j => (claimWords (List.ofFn a) (natWord c.ts) c.proposed.2 (initRoot p scan)).getD j.val 0

/-- The honest close witness on the run state digest of `a` and `c`: the honest words, then the
checks' columns as the prover fills them. -/
def honestWitness (c : RunCarry) (scan : Protocols.Memory.WholeRun.Scan) (a : Fin app.width → F) :
    Fin (4 + (block p app).k) → F :=
  fun j => fill ((program p app).main.ops (checksStart p app))
    (MemoryApp.startEnv ((RunBlock.blockBinding p app).digest a (runVector c))
      (claimState p app a c scan) (honestWords p app c scan a)) (5 + j.val)

/-! ### The honest words by region -/

variable {p app} {c : RunCarry} {scan : Protocols.Memory.WholeRun.Scan} {a : Fin app.width → F}
  {tail : List F}

theorem honestView_lt {w : ℕ} (hw : w < CloseWords.count p app.width) :
    honestView p app c scan a tail w = honestWord p app c scan a w := by
  unfold honestView MemoryApp.wordOf
  rw [List.getD_append _ _ _ _ (by simpa [honestWords] using hw), honestWords,
    List.getD_eq_getElem _ _ (by simpa using hw), List.getElem_ofFn]

theorem honestView_carry {i : ℕ} (hi : i < 28) :
    honestView p app c scan a tail i = runVector c ⟨i, hi⟩ := by
  rw [honestView_lt (by unfold CloseWords.count CloseWords.memoryCount CloseWords.seen; omega),
    honestWord, dite_eq_left hi]

theorem honestView_slot {s g o : ℕ} (hs : s < 2) (hg : g < CloseWords.slots p)
    (ho : o < p.scanWidth) :
    honestView p app c scan a tail (CloseWords.slot p s g + o) =
      (encodeScan p (honestSlot p scan s g)).lane.getD o 0 := by
  have index : s * CloseWords.slots p + g + 1 ≤ 2 * CloseWords.slots p := by
    have : s * CloseWords.slots p ≤ 1 * CloseWords.slots p := Nat.mul_le_mul_right _ (by omega)
    omega
  have within : (s * CloseWords.slots p + g) * p.scanWidth + o <
      2 * CloseWords.slots p * p.scanWidth := by
    have := Nat.mul_le_mul_right p.scanWidth index
    rw [Nat.add_mul, Nat.one_mul] at this
    omega
  have notCarry : ¬ CloseWords.slot p s g + o < 28 := by unfold CloseWords.slot; omega
  have isSlot : CloseWords.slot p s g + o < CloseWords.product p 0 0 := by
    unfold CloseWords.slot CloseWords.product; omega
  have offset : CloseWords.slot p s g + o - 28 = (s * CloseWords.slots p + g) * p.scanWidth + o := by
    unfold CloseWords.slot; omega
  obtain ⟨d₁, m₁⟩ := div_mod_of_lt (i := s * CloseWords.slots p + g) ho
  obtain ⟨d₂, m₂⟩ := div_mod_of_lt (i := s) hg
  rw [honestView_lt (by
      unfold CloseWords.count CloseWords.memoryCount CloseWords.seen CloseWords.slot; omega),
    honestWord, dite_eq_right notCarry, ite_eq_left isSlot, offset, d₁, m₁, honestSlotWord, d₂, m₂]

theorem honestView_product {cc g : ℕ} (hcc : cc < 6) (hg : g < CloseWords.slots p) :
    honestView p app c scan a tail (CloseWords.product p cc g) = honestProduct p c scan cc g := by
  have within : cc * CloseWords.slots p + g < 6 * CloseWords.slots p := by
    have := Nat.mul_le_mul_right (CloseWords.slots p) (show cc + 1 ≤ 6 by omega)
    rw [Nat.add_mul, Nat.one_mul] at this
    omega
  have notCarry : ¬ CloseWords.product p cc g < 28 := by unfold CloseWords.product; omega
  have notSlot : ¬ CloseWords.product p cc g < CloseWords.product p 0 0 := by
    unfold CloseWords.product; omega
  have isProduct : CloseWords.product p cc g < CloseWords.seen p 0 0 := by
    unfold CloseWords.product CloseWords.seen; omega
  have offset : CloseWords.product p cc g - CloseWords.product p 0 0 = cc * CloseWords.slots p + g := by
    unfold CloseWords.product; omega
  obtain ⟨d, m⟩ := div_mod_of_lt (i := cc) hg
  rw [honestView_lt (by
      unfold CloseWords.count CloseWords.memoryCount CloseWords.seen CloseWords.product; omega),
    honestWord, dite_eq_right notCarry, ite_eq_right notSlot, ite_eq_left isProduct, offset, d, m]

theorem honestView_seen {k i : ℕ} (hk : k < p.n) (hi : i < 8) :
    honestView p app c scan a tail (CloseWords.seen p k i) = honestSeen p scan k i := by
  have notCarry : ¬ CloseWords.seen p k i < 28 := by unfold CloseWords.seen; omega
  have notSlot : ¬ CloseWords.seen p k i < CloseWords.product p 0 0 := by
    unfold CloseWords.seen CloseWords.product; omega
  have notProduct : ¬ CloseWords.seen p k i < CloseWords.seen p 0 0 := by
    unfold CloseWords.seen; omega
  have isSeen : CloseWords.seen p k i < CloseWords.memoryCount p := by
    unfold CloseWords.memoryCount CloseWords.seen; omega
  have offset : CloseWords.seen p k i - CloseWords.seen p 0 0 = k * 8 + i := by
    unfold CloseWords.seen; omega
  rw [honestView_lt (by unfold CloseWords.count CloseWords.memoryCount CloseWords.seen; omega),
    honestWord, dite_eq_right notCarry, ite_eq_right notSlot, ite_eq_right notProduct, ite_eq_left isSeen, offset,
    (div_mod_of_lt hi).1, (div_mod_of_lt hi).2]

theorem honestView_app (i : Fin app.width) :
    honestView p app c scan a tail (CloseWords.app p i.val) = a i := by
  have notCarry : ¬ CloseWords.app p i.val < 28 := by
    unfold CloseWords.app CloseWords.memoryCount CloseWords.seen; omega
  have notSlot : ¬ CloseWords.app p i.val < CloseWords.product p 0 0 := by
    unfold CloseWords.app CloseWords.memoryCount CloseWords.seen CloseWords.product; omega
  have notProduct : ¬ CloseWords.app p i.val < CloseWords.seen p 0 0 := by
    unfold CloseWords.app CloseWords.memoryCount CloseWords.seen; omega
  have notSeen : ¬ CloseWords.app p i.val < CloseWords.memoryCount p := by
    unfold CloseWords.app; omega
  have isApp : CloseWords.app p i.val - CloseWords.memoryCount p < app.width := by
    unfold CloseWords.app; omega
  rw [honestView_lt (by unfold CloseWords.count CloseWords.app; omega), honestWord,
    dite_eq_right notCarry, ite_eq_right notSlot, ite_eq_right notProduct, ite_eq_right notSeen, dite_eq_left isApp]
  congr 1
  ext
  simp [CloseWords.app]

theorem appOf_honest : appOf p app (honestView p app c scan a tail) = a :=
  funext fun i => honestView_app i

theorem carryWords_honest :
    (fun i : Fin 28 => honestView p app c scan a tail i.val) = runVector c :=
  funext fun i => honestView_carry i.isLt

theorem carryOf_honest (idx : c.idx < fieldModulus) (ts : c.ts < fieldModulus)
    (segment : c.segment < fieldModulus) : carryOf (honestView p app c scan a tail) = c := by
  show decodeRunCarry (fun i : Fin 28 => honestView p app c scan a tail i.val) = c
  rw [carryWords_honest]
  exact decodeRunCarry_runVector idx ts segment

/-! ### The honest scan -/

theorem ofWords_eq {v : ℕ → F} {base : ℕ} {b : ScanSlotBits p}
    (words : ∀ o < p.scanWidth, v (base + o) = b.lane.getD o 0) :
    ScanSlotBits.ofWords p v base = b := by
  obtain ⟨value, stamp⟩ := b
  simp only [ScanSlotBits.ofWords, ScanSlotBits.mk.injEq]
  constructor
  · funext k
    rw [show Words.scanValue k.val = k.val from rfl,
      words _ (by unfold Geometry.scanWidth; omega), ScanSlotBits.lane,
      List.getD_append _ _ _ _ (by simp), List.getD_eq_getElem _ _ (by simp), List.getElem_ofFn]
  · funext k
    rw [show Words.scanStamp k.val = 32 + k.val from rfl,
      words _ (by unfold Geometry.scanWidth; omega), ScanSlotBits.lane,
      List.getD_append_right _ _ _ _ (by simp), List.getD_eq_getElem _ _ (by simp),
      List.getElem_ofFn]
    simp

theorem slotOf_honest {s g : ℕ} (hs : s < 2) (hg : g < CloseWords.slots p) :
    slotOf p (honestView p app c scan a tail) s g = encodeScan p (honestSlot p scan s g) :=
  ofWords_eq fun _ ho => honestView_slot hs hg ho

theorem honest_slotBits {s g : ℕ} (hs : s < 2) (hg : g < CloseWords.slots p) :
    ∀ x ∈ (slotOf p (honestView p app c scan a tail) s g).lane, IsBit x := by
  rw [slotOf_honest hs hg, lane_encodeScan]
  exact bitWord_bits

theorem scanChunks_zero : scanChunks scan 0 = scan.initial := rfl

theorem scanChunks_one : scanChunks scan 1 = scan.final := rfl

theorem scanChunks_length (shaped : scan.Shaped p) (s : ℕ) : (scanChunks scan s).length = p.n := by
  unfold scanChunks
  split
  · exact shaped.initialLength
  · exact shaped.finalLength

theorem scanChunks_shaped (shaped : scan.Shaped p) (s : ℕ) : ScansShaped p (scanChunks scan s) := by
  unfold scanChunks
  split
  · exact shaped.initial
  · exact shaped.final

theorem honestSlot_fits (shaped : scan.Shaped p) (s g : ℕ) : (honestSlot p scan s g).Fits p := by
  have zero : (⟨0, 0⟩ : ScanSlot).Fits p := ⟨by positivity, by positivity⟩
  unfold honestSlot
  rcases getD_mem_or (scanChunks scan s) (g / p.bScan) [] with chunk | empty
  · rcases getD_mem_or ((scanChunks scan s).getD (g / p.bScan) []) (g % p.bScan) ⟨0, 0⟩ with
      slot | past
    · exact (scanChunks_shaped shaped s _ chunk).2 _ slot
    · rw [past]
      exact zero
  · rw [empty, List.getD_nil]
    exact zero

theorem decode_honest (shaped : scan.Shaped p) {s g : ℕ} (hs : s < 2)
    (hg : g < CloseWords.slots p) :
    (slotOf p (honestView p app c scan a tail) s g).decode = honestSlot p scan s g := by
  rw [slotOf_honest hs hg, decode_encodeScan (honestSlot_fits shaped s g)]

theorem ofFn_honestSlot (shaped : scan.Shaped p) (s : ℕ) :
    (List.ofFn fun k : Fin p.n => List.ofFn fun j : Fin p.bScan =>
      honestSlot p scan s (k.val * p.bScan + j.val)) = scanChunks scan s := by
  apply List.ext_getElem (by rw [List.length_ofFn, scanChunks_length shaped])
  intro k h₁ h₂
  rw [List.getElem_ofFn]
  have chunkLength := (scanChunks_shaped shaped s _ (List.getElem_mem h₂)).1
  apply List.ext_getElem (by rw [List.length_ofFn, chunkLength])
  intro j h₃ h₄
  rw [List.getElem_ofFn]
  have jb : j < p.bScan := by simpa using h₃
  obtain ⟨d, m⟩ := div_mod_of_lt (i := k) jb
  simp only [honestSlot, d, m]
  rw [List.getD_eq_getElem _ _ h₂, List.getD_eq_getElem _ _ h₄]

theorem chunks_honest (shaped : scan.Shaped p) {s : ℕ} (hs : s < 2) :
    (List.ofFn fun k : Fin p.n => chunkOf p (honestView p app c scan a tail) s k.val) =
      scanChunks scan s := by
  rw [← ofFn_honestSlot shaped s]
  refine congrArg List.ofFn (funext fun k => ?_)
  exact congrArg List.ofFn (funext fun j => decode_honest shaped hs (chunk_lt p k.isLt j.isLt))

theorem scanOf_honest (shaped : scan.Shaped p) : scanOf p (honestView p app c scan a tail) = scan := by
  have initial := chunks_honest (app := app) (c := c) (a := a) (tail := tail) shaped (s := 0) (by norm_num)
  have final := chunks_honest (app := app) (c := c) (a := a) (tail := tail) shaped (s := 1) (by norm_num)
  rw [scanChunks_zero] at initial
  rw [scanChunks_one] at final
  show (⟨_, _⟩ : Protocols.Memory.WholeRun.Scan) = scan
  rw [initial, final]

theorem flatten_honest (shaped : scan.Shaped p) (s : ℕ) :
    (List.range (CloseWords.slots p)).map (honestSlot p scan s) = (scanChunks scan s).flatten := by
  rw [← ofFn_honestSlot shaped s, flatten_chunks]
  rfl

/-! ### The honest words meet the rows -/

theorem honest_bitRows : ConstraintsHold (honestView p app c scan a tail) (bitRows p) := by
  refine (hold_flatMap _ _ _).mpr fun s hs => (hold_flatMap _ _ _).mpr fun g hg => ?_
  rw [hold_bits, eval_scanLane]
  exact honest_slotBits (List.mem_range.mp hs) (List.mem_range.mp hg)

theorem honest_productAfter {s c' : ℕ} (hs : s < 2) (hc : c' < 3) :
    ∀ g ≤ CloseWords.slots p, (productAfter p (3 * s + c') g).eval (honestView p app c scan a tail) =
      scanFactor p (c.eta ⟨c', hc⟩) 0 ((List.range g).map (honestSlot p scan s))
  | 0, _ => by simp [productAfter, scanFactor]
  | g + 1, hg => by
    show honestView p app c scan a tail (CloseWords.product p (3 * s + c') g) = _
    rw [honestView_product (by omega) (by omega), honestProduct,
      show (3 * s + c') / 3 = s by omega,
      show (⟨(3 * s + c') % 3, Nat.mod_lt _ (by norm_num)⟩ : Fin 3) = ⟨c', hc⟩ from
        Fin.ext (show (3 * s + c') % 3 = c' by omega)]

theorem honest_productRows (valid : p.FieldValid) (shaped : scan.Shaped p) :
    ConstraintsHold (honestView p app c scan a tail) (productRows p) := by
  refine (hold_flatMap _ _ _).mpr fun s hs => (hold_flatMap _ _ _).mpr fun c' hc =>
    (hold_map _ _ _).mpr fun g hg => ?_
  have hs := List.mem_range.mp hs
  have hc := List.mem_range.mp hc
  have hg := List.mem_range.mp hg
  have below : g < fieldModulus := by
    have := valid.belowModulus
    have := valid.exactCover
    unfold CloseWords.slots at hg
    unfold Geometry.cells at *
    omega
  rw [productRow, eval_sub_eq_zero, Expr.eval_hmul, honest_productAfter hs hc (g + 1) hg,
    honest_productAfter hs hc g (by omega), eval_fingerprintE, eval_slotStamp, eval_slotValue,
    fingerprintF_eq, StepWitness.scanStamp_val valid (honest_slotBits hs hg),
    StepWitness.scanValue_val (honest_slotBits hs hg), decode_honest shaped hs hg,
    List.range_succ, List.map_append, List.map_singleton, scanFactor_append, List.length_map,
    List.length_range, Nat.zero_add]
  simp only [etaE, constE, Sym.word, Expr.eval_var, Expr.eval_const, natWord_val below]
  rw [honestView_carry (by omega)]
  congr 2
  interval_cases c' <;> rfl

theorem honest_seenAfter {s : ℕ} (hs : s < 2) :
    ∀ k ≤ p.n, (fun i => (seenAfter p s k i).eval (honestView p app c scan a tail)) =
      chainRoot hash .mem (planDigest p)
        ((Protocols.Memory.WholeRun.scanLanes p (scanChunks scan s)).take k)
  | 0, _ => by
    funext i
    simp [seenAfter, constE, chainRoot_nil]
  | k + 1, hk => by
    funext i
    show honestView p app c scan a tail (CloseWords.seen p k (4 * s + i.val)) = _
    rw [honestView_seen (by omega) (by omega), honestSeen, show (4 * s + i.val) / 4 = s by omega,
      show (⟨(4 * s + i.val) % 4, Nat.mod_lt _ (by norm_num)⟩ : Fin 4) = i from
        Fin.ext (show (4 * s + i.val) % 4 = i.val by omega)]

/-- The honest words' IS chain root is the scan's. -/
theorem initRootOf_honest (shaped : scan.Shaped p) :
    initRootOf p (honestView p app c scan a tail) = initRoot p scan := by
  refine (honest_seenAfter (app := app) (c := c) (scan := scan) (a := a) (tail := tail) (s := 0) (by norm_num)
    p.n le_rfl).trans ?_
  rw [List.take_of_length_le (by
    simp [Protocols.Memory.WholeRun.scanLanes, scanChunks_length shaped]), scanChunks_zero]
  rfl

/-- The honest words meet each chunk's link on the IS and FS chains. -/
theorem honest_links (valid : p.FieldValid) (shaped : scan.Shaped p) {s k : ℕ} (hs : s < 2)
    (hk : k < p.n) :
    squeezeDigest (absorbed ((linkBlocks p s k).map
        (List.map (Expr.eval (honestView p app c scan a tail))))) =
      fun i => honestView p app c scan a tail (CloseWords.seen p k (4 * s + i.val)) := by
  have kBelow : k < fieldModulus := lt_trans hk (Geometry.n_lt valid)
  have allBits := StepWitness.scanLaneBits_bits
    (slots := fun j : Fin p.bScan => slotOf p (honestView p app c scan a tail) s (k * p.bScan + j.val))
    fun j => honest_slotBits hs (chunk_lt p hk j.isLt)
  have step := chainLink_eq .mem (natWord k)
    (fun i => (seenAfter p s k i).eval (honestView p app c scan a tail)) allBits
  rw [natWord_val kBelow, ← StepWitness.scanLane_ofFn] at step
  have lanes : Protocols.Memory.WholeRun.scanLanes p (scanChunks scan s) =
      List.ofFn fun k : Fin p.n =>
        pack (scanLane p (chunkOf p (honestView p app c scan a tail) s k.val)) := by
    rw [← chunks_honest (app := app) (c := c) (a := a) (tail := tail) shaped hs]
    simp only [Protocols.Memory.WholeRun.scanLanes, List.map_ofFn, Function.comp_def]
  have after := honest_seenAfter (app := app) (c := c) (scan := scan) (a := a) (tail := tail) hs (k + 1) hk
  rw [lanes, StepWitness.take_succ_ofFn _ hk, chainRoot_append, List.length_take,
    List.length_ofFn, min_eq_left (by omega), ← lanes,
    ← honest_seenAfter hs k (by omega)] at after
  have tail : (fun i => (seenAfter p s (k + 1) i).eval (honestView p app c scan a tail)) =
      fun i => honestView p app c scan a tail (CloseWords.seen p k (4 * s + i.val)) := by
    funext i
    simp [seenAfter, Sym.word]
  rw [linkBlocks_values]
  exact step.trans (after.symm.trans tail)

/-- On a shaped scan whose FS chain root is the carry's FS proposal, whose products balance and whose
carry's seen ops are its proposal, the honest words meet every polynomial row of the plan's close.
`WholeRun.close` checks these and the IS root, which the rows do not read. -/
theorem honest_rows_of (plan : Plan) {app : PortApp plan.toGeometry} {a : Fin app.width → F}
    {tail : List F} (valid : plan.toGeometry.FieldValid) (shaped : scan.Shaped plan.toGeometry)
    (ops : c.seenOps = c.proposed.1)
    (fsRoot : chainRoot (context plan).hash .mem (context plan).planDigest
      (Protocols.Memory.WholeRun.scanLanes (context plan).plan.toGeometry scan.final) =
        c.proposed.2)
    (balanced : product plan.toGeometry c.eta (chunkTuples plan.toGeometry 0 scan.initial) *
      c.write = c.read * product plan.toGeometry c.eta (chunkTuples plan.toGeometry 0 scan.final)) :
    ConstraintsHold (honestView plan.toGeometry app c scan a tail) (polyRows plan.toGeometry) := by
  rw [polyRows, hold_append, hold_append]
  refine ⟨⟨honest_bitRows, honest_productRows valid shaped⟩, ?_⟩
  simp only [closeRows, hold_append, hold_finRange_map, eval_sub_eq_zero]
  refine ⟨⟨fun i => ?_, fun i => ?_⟩, fun c' => ?_⟩
  · show honestView plan.toGeometry app c scan a tail (19 + i.val) =
      honestView plan.toGeometry app c scan a tail (11 + i.val)
    rw [honestView_carry (by omega), honestView_carry (by omega)]
    have h := congrFun ops i
    fin_cases i <;> exact h
  · refine (congrFun (honest_seenAfter (app := app) (c := c) (scan := scan) (a := a) (tail := tail) (s := 1)
      (by norm_num) plan.n le_rfl) i).trans ?_
    rw [List.take_of_length_le (by
      simp [Protocols.Memory.WholeRun.scanLanes, scanChunks_length shaped]), scanChunks_one]
    show _ = honestView plan.toGeometry app c scan a tail (15 + i.val)
    rw [honestView_carry (by omega)]
    have h := congrFun fsRoot i
    fin_cases i <;> exact h
  · have e₀ := honest_productAfter (app := app) (c := c) (scan := scan) (a := a) (tail := tail) (s := 0)
      (by norm_num) c'.isLt _ le_rfl
    have e₁ := honest_productAfter (app := app) (c := c) (scan := scan) (a := a) (tail := tail) (s := 1)
      (by norm_num) c'.isLt _ le_rfl
    simp only [Nat.mul_zero, Nat.zero_add, Nat.mul_one] at e₀ e₁
    rw [Expr.eval_hmul, Expr.eval_hmul, e₀, e₁, flatten_honest shaped, flatten_honest shaped,
      scanChunks_zero, scanChunks_one]
    show _ * honestView plan.toGeometry app c scan a tail (8 + c'.val) =
      honestView plan.toGeometry app c scan a tail (5 + c'.val) * _
    rw [honestView_carry (by omega), honestView_carry (by omega)]
    have h := congrFun balanced c'
    rw [Pi.mul_apply, Pi.mul_apply,
      product_chunkTuples _ _ 0 _ fun ch hch => (shaped.initial ch hch).1,
      product_chunkTuples _ _ 0 _ fun ch hch => (shaped.final ch hch).1, Nat.zero_mul,
      scanFactor_apply, scanFactor_apply] at h
    fin_cases c' <;> exact h

/-- On a carry and a scan that `WholeRun.close` accepts, the honest words meet every polynomial
row of the plan's close. -/
theorem honest_rows (plan : Plan) {app : PortApp plan.toGeometry} {a : Fin app.width → F}
    {tail : List F} (valid : plan.toGeometry.FieldValid) {out : ℕ × Digest}
    (closes : Protocols.Memory.WholeRun.close (context plan) c scan = some out) :
    ConstraintsHold (honestView plan.toGeometry app c scan a tail) (polyRows plan.toGeometry) := by
  obtain ⟨⟨shaped, ops, -, fsRoot, balanced⟩, -⟩ := Protocols.Memory.WholeRun.close_eq_some.mp closes
  exact honest_rows_of plan valid shaped ops fsRoot balanced

/-! ### Completeness -/

/-- Honest words that meet the rows and the links meet every check's precondition, at every start
from the checks', on every assignment that agrees below it with the one the prover starts from. -/
theorem honest_checks_pre (idx : c.idx < fieldModulus) (ts : c.ts < fieldModulus)
    (segment : c.segment < fieldModulus)
    (shaped : scan.Shaped p) (rows : ConstraintsHold (honestView p app c scan a []) (polyRows p))
    (links : ∀ s < 2, ∀ k < p.n,
      squeezeDigest (absorbed ((linkBlocks p s k).map
          (List.map (Expr.eval (honestView p app c scan a []))))) =
        fun i => honestView p app c scan a [] (CloseWords.seen p k (4 * s + i.val))) :
    ∀ ch ∈ checks p app, ∀ m, checksStart p app ≤ m → ∀ env' : Circuit.Env Q,
      (∀ i < checksStart p app, env' i = MemoryApp.startEnv
        ((RunBlock.blockBinding p app).digest a (runVector c)) (claimState p app a c scan)
        (honestWords p app c scan a) i) → ch.Pre m env' := by
  intro ch hch m hm env' agree
  have hw := (wiresBelow p app).mono hm
  have hwv : wireValues (wire p app) env' = honestView p app c scan a [] := by
    rw [wireValues_agree (wiresBelow p app) agree]
    funext w
    unfold wireValues wire
    split
    · next hw =>
      rw [Lin.eval_var, MemoryApp.startEnv_word, honestView, List.append_nil]
      rfl
    · next hw =>
      rw [Lin.eval_zero, honestView, List.append_nil]
      exact (List.getD_eq_default _ _ (by simp only [honestWords, List.length_ofFn]; omega)).symm
  have bv : ∀ bs, blockValues (wire p app) env' bs =
      bs.map (List.map (Expr.eval (honestView p app c scan a []))) := fun bs => by
    rw [blockValues, hwv]
  have below : ∀ i < 9, i < checksStart p app := fun i hi => by unfold checksStart; omega
  have varBelow : ∀ i < 9, (Lin.var i : Lin Q).DependsBelow m := fun i hi =>
    Lin.dependsBelow_var (by have := below i hi; omega)
  simp only [checks, List.mem_cons, List.mem_append, List.mem_flatMap, List.mem_range,
    List.mem_nil_iff, or_false] at hch
  rcases hch with rfl | rfl | ⟨k, hk, rfl | rfl⟩ | rfl
  · refine digestCheck_pre _ _ _ hw (fun k => varBelow _ (by omega)) ?_
    rw [bv, stateBlocks_values, appOf_honest, carryWords_honest]
    funext k
    rw [Lin.eval_var, agree _ (below _ (by omega)), MemoryApp.startEnv_state]
    show _ = (runStateWords _ _).getD k 0
    rw [runStateWords, digestWords, List.getD_eq_getElem _ _ (by simp), List.getElem_ofFn]
  · refine digestCheck_pre _ _ _ hw (fun k => varBelow _ (by omega)) ?_
    rw [bv, claimBlocks_values, appOf_honest, carryOf_honest idx ts segment, initRootOf_honest shaped,
      honestView_carry (by norm_num)]
    funext k
    rw [Lin.eval_var, agree _ (below _ (by omega)), MemoryApp.startEnv_next]
    show _ = (claimWords _ _ _ _).getD k 0
    simp only [claimWords, digestWords]
    rw [List.getD_eq_getElem _ _ (by simp), List.getElem_ofFn]
    rfl
  · refine digestCheck_pre _ _ _ hw (fun i => hw _) ?_
    rw [bv, links 0 (by norm_num) k hk]
    funext i
    exact (congrFun hwv _).symm
  · refine digestCheck_pre _ _ _ hw (fun i => hw _) ?_
    rw [bv, links 1 (by norm_num) k hk]
    funext i
    exact (congrFun hwv _).symm
  · refine MemoryApp.mapOut_pre.mpr (constraintsCircuit_pre _ _ hw ?_)
    rw [hwv]
    exact rows

/-- Honest words of a shaped scan that meet the rows and the links make the honest witness valid on
the run state digest of `a` and `c`, its output state the claim digest of `a`, `c`'s timestamp,
`c`'s FS proposal and the scan's IS chain root, and its words the honest words. -/
theorem honest_valid (idx : c.idx < fieldModulus) (ts : c.ts < fieldModulus)
    (segment : c.segment < fieldModulus)
    (shaped : scan.Shaped p) (rows : ConstraintsHold (honestView p app c scan a []) (polyRows p))
    (links : ∀ s < 2, ∀ k < p.n,
      squeezeDigest (absorbed ((linkBlocks p s k).map
          (List.map (Expr.eval (honestView p app c scan a []))))) =
        fun i => honestView p app c scan a [] (CloseWords.seen p k (4 * s + i.val))) :
    (block p app).valid ((RunBlock.blockBinding p app).digest a (runVector c))
        (honestWitness p app c scan a) ∧
      List.ofFn ((block p app).step ((RunBlock.blockBinding p app).digest a (runVector c))
          (honestWitness p app c scan a)) =
        claimWords (List.ofFn a) (natWord c.ts) c.proposed.2 (initRoot p scan) ∧
      words p app (honestWitness p app c scan a) = honestWords p app c scan a := by
  have hP : (program p app).Pre (checksStart p app)
      (MemoryApp.startEnv ((RunBlock.blockBinding p app).digest a (runVector c))
        (claimState p app a c scan) (honestWords p app c scan a)) :=
    MemoryApp.listFC_pre_agree _ _ _ (fun ch hch m hm => (checks_assumptions p app ch hch m hm).1)
      (honest_checks_pre idx ts segment shaped rows links)
  obtain ⟨agree, hold⟩ := (program p app).complete _ _ (program_assumptions p app) hP
  have early : ∀ i < checksStart p app,
      fill ((program p app).main.ops (checksStart p app))
          (MemoryApp.startEnv ((RunBlock.blockBinding p app).digest a (runVector c))
            (claimState p app a c scan) (honestWords p app c scan a)) i =
        MemoryApp.startEnv ((RunBlock.blockBinding p app).digest a (runVector c))
          (claimState p app a c scan) (honestWords p app c scan a) i :=
    fun i hi => agree i (Or.inl hi)
  have start9 : 9 ≤ checksStart p app := by unfold checksStart; omega
  refine ⟨?_, ?_, ?_⟩
  · have henv : fill ((program p app).main.ops (checksStart p app))
          (MemoryApp.startEnv ((RunBlock.blockBinding p app).digest a (runVector c))
            (claimState p app a c scan) (honestWords p app c scan a)) =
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
            simp only [honestWords, List.length_ofFn]
            unfold checksStart at past
            omega)]
    show RowsHold ((block p app).env _ _) (block p app).rows
    rw [← henv]
    exact hold
  · have out : (block p app).step ((RunBlock.blockBinding p app).digest a (runVector c))
        (honestWitness p app c scan a) = claimState p app a c scan := by
      funext j
      show fill _ _ (5 + j.val) = _
      rw [early _ (by omega), MemoryApp.startEnv_next]
    rw [out]
    exact ofFn_getD (claimWords_length _ _ _ _)
  · apply List.ext_getElem (by simp [words, honestWords])
    intro k h₁ h₂
    simp only [words, List.getElem_ofFn]
    show fill _ _ (5 + (4 + k)) = _
    rw [show 5 + (4 + k) = 9 + k by omega,
      early _ (by unfold checksStart; simp [words] at h₁; omega), MemoryApp.startEnv_word,
      List.getD_eq_getElem _ _ h₂]

/-- The close block is complete: on a plan whose geometry fits the field, a carry whose counters
are field values and a scan that `WholeRun.close` accepts, the honest witness is valid on the run
state digest of application words `a` and the carry, its output state is the claim digest of `a`,
the carry's timestamp, its FS proposal and the plan's `D_init`, and its words decode to the scan. -/
theorem block_complete (plan : Plan) (app : PortApp plan.toGeometry)
    (valid : plan.toGeometry.FieldValid) {c : RunCarry} {scan : Protocols.Memory.WholeRun.Scan}
    {out : ℕ × Digest} (closes : Protocols.Memory.WholeRun.close (context plan) c scan = some out)
    (idx : c.idx < fieldModulus) (ts : c.ts < fieldModulus) (segment : c.segment < fieldModulus)
    (a : Fin app.width → F) :
    (block plan.toGeometry app).valid
        ((RunBlock.blockBinding plan.toGeometry app).digest a (runVector c))
        (honestWitness plan.toGeometry app c scan a) ∧
      List.ofFn ((block plan.toGeometry app).step
          ((RunBlock.blockBinding plan.toGeometry app).digest a (runVector c))
          (honestWitness plan.toGeometry app c scan a)) =
        claimWords (List.ofFn a) (natWord c.ts) c.proposed.2 (context plan).initRoot ∧
      scanOf plan.toGeometry
        (view plan.toGeometry app (honestWitness plan.toGeometry app c scan a)) = scan := by
  obtain ⟨⟨shaped, -, isRoot, -⟩, -⟩ := Protocols.Memory.WholeRun.close_eq_some.mp closes
  obtain ⟨hv, hout, hwords⟩ := honest_valid (p := plan.toGeometry) idx ts segment shaped
    (honest_rows plan valid closes) fun s hs k hk => honest_links valid shaped hs hk
  refine ⟨hv, hout.trans (congrArg _ isRoot), ?_⟩
  rw [view, hwords, ← List.append_nil (honestWords plan.toGeometry app c scan a)]
  exact scanOf_honest (tail := []) shaped

end CloseBlock

end ProtogaLattice.Exec.Memory.WholeRun
