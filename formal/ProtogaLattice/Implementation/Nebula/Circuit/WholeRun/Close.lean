import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Words
import ProtogaLattice.Implementation.Nebula.Circuit.BlockProgram

/-!
# The whole-run close as a block of rows

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. The close circuit of
DR-037 as one block of rows (`Circuit.Block`). It runs once, after the last step, and chains no IVC
step. Its input state is the run state digest of the last step's output words. Its witness holds
the 28 carry words, `N` IS and `N` FS chunks of `B_scan` scan slots in a full step's slot layout,
each copy's running IS and FS products under the carry's challenge, the IS and FS chain digests
after each chunk, and the application words. Its output state is the claim digest of the final
application words, timestamp and memory root and of the IS chain root. The verifier recomputes the
claim with the plan's `D_init`, which makes the check of `WholeRun.close` against `D_init`. The
block takes only the geometry and the application, so one block serves every program of them.

* `claimWords`, `claimWords_eq_or_collision`: the claim digest under its own tag, which binds its
  words or gives a Poseidon2 transcript collision.
* `CloseWords`: the block's word layout. Slot `g` of a scan is slot `g mod B_scan` of chunk
  `g / B_scan`, so its global index is `g`.
* `CloseBlock.polyRows`: row S1 on every slot, rows S2 and S3 over the whole scan, and the checks of
  `WholeRun.close` but `D_init`'s: the ops chain against its proposal, the FS root against its
  proposal and the product equation of each copy.
* `CloseBlock.checks`, `CloseBlock.block`: the input state digest, the claim digest, each chunk's IS
  and FS chain links and the compiled rows.
* `CloseBlock.conditions_of_rows`, `CloseBlock.close_of_rows`: rows and links that hold are the
  checks of `WholeRun.close` but its IS root's, and on words whose IS chain root is the plan's
  `D_init` they are `WholeRun.close` on the decoded carry and scan.
* `CloseBlock.block_sound`, `CloseBlock.block_refines`: on an input state that is the run state
  digest of an application state and a carry, a valid witness whose output state is the claim
  digest of a final state, timestamp and root and the plan's `D_init` closes that carry with its
  decoded scan to that timestamp and root, from that final state; or the input state digest or the
  claim digest collides.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory
open Circuit
open Fin.CommRing

local notation "Q" => fieldModulus

/-! ### The claim digest -/

/-- The tag of the claim digest. -/
def claimTag : String := "ProtogaLattice/Nebula/v1/claim"

/-- The four words of a run's claim under `claimTag`: the digest of the final application words,
the final timestamp word, the final memory root and the initial memory root. -/
def claimWords (app : List F) (ts : F) (root init : Digest) : List F :=
  digestWords (squeezeDigest
    (absorbed [textWords claimTag, app, [ts], digestWords root, digestWords init]))

theorem claimWords_length (app : List F) (ts : F) (root init : Digest) :
    (claimWords app ts root init).length = 4 := by
  simp [claimWords, digestWords]

/-- A claim collision: two different absorbed chunk sequences of the claim digest with the same
four words. -/
def ClaimCollision (app : List F) (ts : F) (root init : Digest) (app' : List F) (ts' : F)
    (root' init' : Digest) : Prop :=
  TranscriptCollision [textWords claimTag, app, [ts], digestWords root, digestWords init]
    [textWords claimTag, app', [ts'], digestWords root', digestWords init']

/-- Equal claim words bind the application words, the timestamp and both roots, or give a
Poseidon2 transcript collision. -/
theorem claimWords_eq_or_collision {app app' : List F} {ts ts' : F} {root root' init init' : Digest}
    (small : app.length < fieldModulus) (small' : app'.length < fieldModulus)
    (same : claimWords app ts root init = claimWords app' ts' root' init') :
    (app = app' ∧ ts = ts' ∧ root = root' ∧ init = init') ∨
      ClaimCollision app ts root init app' ts' root' init' := by
  by_cases chunks :
      blockChunks [textWords claimTag, app, [ts], digestWords root, digestWords init] =
        blockChunks [textWords claimTag, app', [ts'], digestWords root', digestWords init']
  · have tag : (textWords claimTag).length < fieldModulus := by
      simp [textWords, claimTag, fieldModulus, Params.v1Modulus]
    have one : ∀ x : F, [x].length < fieldModulus := fun _ => by
      simp [fieldModulus, Params.v1Modulus]
    have four : ∀ d : Digest, (digestWords d).length < fieldModulus := fun _ => by
      simp [digestWords, fieldModulus, Params.v1Modulus]
    have blocksEq := blockChunks_injective
      (bs := [textWords claimTag, app, [ts], digestWords root, digestWords init])
      (bs' := [textWords claimTag, app', [ts'], digestWords root', digestWords init'])
      (by simp only [List.mem_cons, List.mem_nil_iff, or_false]
          rintro b (rfl | rfl | rfl | rfl | rfl)
          exacts [tag, small, one ts, four root, four init])
      (by simp only [List.mem_cons, List.mem_nil_iff, or_false]
          rintro b (rfl | rfl | rfl | rfl | rfl)
          exacts [tag, small', one ts', four root', four init'])
      chunks
    simp only [List.cons.injEq, true_and, and_true] at blocksEq
    exact Or.inl ⟨blocksEq.1, blocksEq.2.1, List.ofFn_injective blocksEq.2.2.1,
      List.ofFn_injective blocksEq.2.2.2⟩
  · exact Or.inr ⟨chunks, List.ofFn_injective same⟩

/-- The 28 carry words decode to a carry whose words they are. -/
theorem runVector_decodeRunCarry (v : Fin 28 → F) : runVector (decodeRunCarry v) = v := by
  funext i
  fin_cases i <;> first | exact natWord_of_val _ | rfl

/-! ### The close's words -/

namespace CloseWords

variable (p : Geometry)

/-- The slots of each scan: `N` chunks of `B_scan`. -/
def slots : ℕ := p.n * p.bScan

/-- The first word of slot `g` of scan `s` (`0` IS, `1` FS), in a full step's slot layout. -/
def slot (s g : ℕ) : ℕ := 28 + (s * slots p + g) * p.scanWidth

/-- Copy `c` of the running products after slot `g`: the IS products for `c < 3`, then the FS
products. -/
def product (c g : ℕ) : ℕ := 28 + 2 * slots p * p.scanWidth + c * slots p + g

/-- Word `i` of the chain digests after chunk `k`: the IS digest, then the FS digest. -/
def seen (k i : ℕ) : ℕ := 28 + 2 * slots p * p.scanWidth + 6 * slots p + 8 * k + i

/-- The number of memory words. The application's words follow them. -/
def memoryCount : ℕ := seen p p.n 0

/-- Application word `i`. -/
def app (i : ℕ) : ℕ := memoryCount p + i

/-- The number of witness words of an application of `width` state words. -/
def count (width : ℕ) : ℕ := memoryCount p + width

end CloseWords

namespace CloseBlock

/-! ### The rows -/

variable (p : Geometry)

/-- Copy `c` of the challenge: carry word `2 + c`. -/
def etaE (c : ℕ) : Expr := Sym.word (2 + c)

/-- Copy `cc` of the running products after the first `g` slots: `1` before any. -/
def productAfter (cc g : ℕ) : Expr :=
  if g = 0 then 1 else Sym.word (CloseWords.product p cc (g - 1))

/-- Word `i` of the chain digest of scan `s` after the first `k` chunks: the memory header before
any. -/
def seenAfter (s k : ℕ) (i : Fin 4) : Expr :=
  if k = 0 then constE (hash (.header .mem (planDigest p)) i)
  else Sym.word (CloseWords.seen p (k - 1) (4 * s + i.val))

/-- The lane bits of chunk `k` of scan `s`. -/
def lanes (s k : ℕ) : List Expr :=
  MemoryApp.scanLanes p fun j => CloseWords.slot p s (k * p.bScan + j)

/-- Row S1 on every slot of both scans. -/
def bitRows : List Expr :=
  (List.range 2).flatMap fun s => (List.range (CloseWords.slots p)).flatMap fun g =>
    (Sym.scanLane p (CloseWords.slot p s g)).map bitRow

/-- Row S2 (`s = 0`) or S3 (`s = 1`) of copy `c` at slot `g`, whose global index is `g`. -/
def productRow (s c g : ℕ) : Expr :=
  productAfter p (3 * s + c) (g + 1) - productAfter p (3 * s + c) g *
    fingerprintE p (etaE c) (Sym.scanStamp p (CloseWords.slot p s g)) (constE (natWord g))
      (Sym.scanValue (CloseWords.slot p s g))

/-- Rows S2 and S3 of each copy over every slot. -/
def productRows : List Expr :=
  (List.range 2).flatMap fun s => (List.range 3).flatMap fun c =>
    (List.range (CloseWords.slots p)).map (productRow p s c)

/-- The checks of `WholeRun.close` but `D_init`'s: the ops chain digest against the ops proposal,
the FS root against the FS proposal, and each copy's product equation `IS · write = read · FS`.
The claim digest absorbs the IS root, and the verifier's claim holds `D_init`. -/
def closeRows : List Expr :=
  (List.finRange 4).map (fun i : Fin 4 => Sym.word (19 + i.val) - Sym.word (11 + i.val)) ++
    (List.finRange 4).map (fun i => seenAfter p 1 p.n i - Sym.word (15 + i.val)) ++
    (List.finRange 3).map fun c : Fin 3 =>
      productAfter p c.val (CloseWords.slots p) * Sym.word (8 + c.val) -
        Sym.word (5 + c.val) * productAfter p (3 + c.val) (CloseWords.slots p)

/-- Every polynomial row of the close. -/
def polyRows : List Expr := bitRows p ++ productRows p ++ closeRows p

/-! ### The checks -/

variable (app : PortApp p)

/-- Witness word `w` as a form: local column `9 + w`; `0` past the words. -/
def wire (w : ℕ) : Lin Q :=
  if w < CloseWords.count p app.width then .var (9 + w) else 0

/-- Where the checks start: after the witness words. -/
def checksStart : ℕ := 9 + CloseWords.count p app.width

theorem wiresBelow : WiresBelow (wire p app) (checksStart p app) := fun w => by
  unfold wire
  split
  · next hw => exact Lin.dependsBelow_var (by unfold checksStart; omega)
  · exact Lin.dependsBelow_zero _

/-- The blocks of the input state digest: the run tag, the application words and the carry
words. -/
def stateBlocks : List (List Expr) :=
  [MemoryApp.textE runTag, MemoryApp.wordsE (CloseWords.app p) app.width, MemoryApp.wordsE id 28]

/-- The blocks of the claim digest: the claim tag, the application words, the timestamp word, the
FS proposal and the IS chain root. -/
def claimBlocks : List (List Expr) :=
  [MemoryApp.textE claimTag, MemoryApp.wordsE (CloseWords.app p) app.width, [Sym.word 1],
    MemoryApp.wordsE (fun i => 15 + i) 4, List.ofFn (seenAfter p 0 p.n)]

/-- The blocks of chunk `k`'s link on the chain of scan `s`: the tag, the index and the previous
digest, the packed lanes. -/
def linkBlocks (s k : ℕ) : List (List Expr) :=
  [MemoryApp.textE (chainTag .mem), constE (natWord k) :: List.ofFn (seenAfter p s k),
    Expr.pack (lanes p s k)]

/-- Chunk `k`'s link on the chain of scan `s` against its digest words. -/
def linkCheck (s k : ℕ) : FormalCircuit Q Unit :=
  digestCheck (wire p app) (linkBlocks p s k) fun i =>
    wire p app (CloseWords.seen p k (4 * s + i.val))

/-- The checks, in order: the input state digest against `z_i`, the claim digest against
`z_{i+1}`, each chunk's IS and FS links, and the compiled rows. -/
def checks : List (FormalCircuit Q Unit) :=
  digestCheck (wire p app) (stateBlocks p app) (fun i => .var (1 + i)) ::
    digestCheck (wire p app) (claimBlocks p app) (fun i => .var (5 + i)) ::
    (((List.range p.n).flatMap fun k => [linkCheck p app 0 k, linkCheck p app 1 k]) ++
      [(constraintsCircuit (wire p app) (polyRows p)).mapOut fun _ => ()])

/-- The checks as one program. -/
def program : FormalCircuit Q (List Unit) := listFC (checks p app)

/-- The close block: the witness words, then the checks' columns and rows. -/
def block : Block Q 4 :=
  ⟨CloseWords.count p app.width + width ((program p app).main.ops (checksStart p app)),
    rows ((program p app).main.ops (checksStart p app))⟩

/-- The witness words of a block witness. -/
def words (ω : Fin (4 + (block p app).k) → F) : List F :=
  List.ofFn fun i : Fin (CloseWords.count p app.width) =>
    ω ⟨4 + i.val, by simp only [block]; omega⟩

/-- The witness words of a block witness as an assignment, `0` past them. -/
def view (ω : Fin (4 + (block p app).k) → F) : ℕ → F := MemoryApp.wordOf (words p app ω)

/-! ### The decoding -/

/-- The carry of the words. -/
def carryOf (v : ℕ → F) : RunCarry := decodeRunCarry fun i => v i.val

/-- The application words. -/
def appOf (v : ℕ → F) : Fin app.width → F := fun i => v (CloseWords.app p i.val)

/-- Slot `g` of scan `s`. -/
def slotOf (v : ℕ → F) (s g : ℕ) : ScanSlotBits p := ScanSlotBits.ofWords p v (CloseWords.slot p s g)

/-- Chunk `k` of scan `s`: slots `k · B_scan + j`. -/
def chunkOf (v : ℕ → F) (s k : ℕ) : List ScanSlot :=
  List.ofFn fun j : Fin p.bScan => (slotOf p v s (k * p.bScan + j.val)).decode

/-- The scan of the words: `N` IS chunks and `N` FS chunks. -/
def scanOf (v : ℕ → F) : Protocols.Memory.WholeRun.Scan :=
  ⟨List.ofFn fun k : Fin p.n => chunkOf p v 0 k.val, List.ofFn fun k : Fin p.n => chunkOf p v 1 k.val⟩

/-- The IS chain digest after the last chunk, which the claim digest absorbs. -/
def initRootOf (v : ℕ → F) : Digest := fun i => (seenAfter p 0 p.n i).eval v

theorem carryOf_eta (v : ℕ → F) (c : Fin 3) : (carryOf v).eta c = v (2 + c.val) := by
  fin_cases c <;> rfl

theorem carryOf_read (v : ℕ → F) (c : Fin 3) : (carryOf v).read c = v (5 + c.val) := by
  fin_cases c <;> rfl

theorem carryOf_write (v : ℕ → F) (c : Fin 3) : (carryOf v).write c = v (8 + c.val) := by
  fin_cases c <;> rfl

theorem carryOf_final (v : ℕ → F) :
    digestWords (carryOf v).proposed.2 = List.ofFn fun k : Fin 4 => v (15 + k.val) :=
  congrArg List.ofFn (funext fun k => by fin_cases k <;> rfl)

/-! ### Values -/

theorem eval_scanLane (v : ℕ → F) (base : ℕ) :
    (Sym.scanLane p base).map (Expr.eval v) = (ScanSlotBits.ofWords p v base).lane := by
  simp [Sym.scanLane, ScanSlotBits.lane, List.map_ofFn, Function.comp_def, ScanSlotBits.ofWords,
    Sym.scanValueBit, Sym.scanStampBit, Sym.word]

theorem eval_slotStamp (v : ℕ → F) (s g : ℕ) :
    (Sym.scanStamp p (CloseWords.slot p s g)).eval v = bitsWord (slotOf p v s g).stamp := by
  rw [Sym.scanStamp, Expr.eval_bits]
  rfl

theorem eval_slotValue (v : ℕ → F) (s g : ℕ) :
    (Sym.scanValue (CloseWords.slot p s g)).eval v = bitsWord (slotOf p v s g).value := by
  rw [Sym.scanValue, Expr.eval_bits]
  rfl

theorem lanes_values (v : ℕ → F) (s k : ℕ) :
    (lanes p s k).map (Expr.eval v) =
      StepWitness.scanLaneBits fun j : Fin p.bScan => slotOf p v s (k * p.bScan + j.val) := by
  simp only [lanes, MemoryApp.scanLanes, List.map_flatten, List.map_ofFn, Function.comp_def,
    StepWitness.scanLaneBits]
  exact congrArg List.flatten (congrArg List.ofFn (funext fun j => eval_scanLane p v _))

theorem linkBlocks_values (v : ℕ → F) (s k : ℕ) :
    (linkBlocks p s k).map (List.map (Expr.eval v)) =
      [textWords (chainTag .mem), natWord k :: digestWords fun i => (seenAfter p s k i).eval v,
        packWords (StepWitness.scanLaneBits fun j : Fin p.bScan =>
          slotOf p v s (k * p.bScan + j.val))] := by
  simp only [linkBlocks, List.map_cons, List.map_nil, MemoryApp.textE_values, Expr.eval_pack,
    lanes_values, List.map_ofFn, Function.comp_def, digestWords]
  rfl

theorem stateBlocks_values (v : ℕ → F) :
    (stateBlocks p app).map (List.map (Expr.eval v)) =
      [textWords runTag, List.ofFn (appOf p app v), List.ofFn fun i : Fin 28 => v i.val] := by
  simp only [stateBlocks, List.map_cons, List.map_nil, MemoryApp.textE_values,
    MemoryApp.wordsE_values]
  rfl

theorem claimBlocks_values (v : ℕ → F) :
    (claimBlocks p app).map (List.map (Expr.eval v)) =
      [textWords claimTag, List.ofFn (appOf p app v), [v 1],
        digestWords (carryOf v).proposed.2, digestWords (initRootOf p v)] := by
  simp only [claimBlocks, List.map_cons, List.map_nil, MemoryApp.textE_values,
    MemoryApp.wordsE_values, carryOf_final, List.map_ofFn]
  rfl

/-! ### What the rows mean -/

theorem chunk_lt {k j : ℕ} (hk : k < p.n) (hj : j < p.bScan) :
    k * p.bScan + j < CloseWords.slots p := by
  unfold CloseWords.slots
  calc k * p.bScan + j < k * p.bScan + p.bScan := by omega
    _ = (k + 1) * p.bScan := by ring
    _ ≤ p.n * p.bScan := Nat.mul_le_mul_right _ hk

/-- Row S1 on every slot. -/
theorem bits_of_rows {v : ℕ → F} (hold : ConstraintsHold v (bitRows p)) {s g : ℕ} (hs : s < 2)
    (hg : g < CloseWords.slots p) : ∀ x ∈ (slotOf p v s g).lane, IsBit x := by
  have h := (hold_flatMap v _ _).mp hold s (List.mem_range.mpr hs)
  have h' := (hold_flatMap v _ _).mp h g (List.mem_range.mpr hg)
  rw [hold_bits, eval_scanLane] at h'
  exact h'

/-- The running products of copy `c` of scan `s` after the first `g` slots are the copy's scan
factor over them, from global index `0`. -/
theorem products_of_rows (valid : p.FieldValid) {v : ℕ → F}
    (hold : ConstraintsHold v (productRows p))
    (bits : ∀ s < 2, ∀ g < CloseWords.slots p, ∀ x ∈ (slotOf p v s g).lane, IsBit x) {s c : ℕ}
    (hs : s < 2) (hc : c < 3) :
    ∀ g ≤ CloseWords.slots p, (productAfter p (3 * s + c) g).eval v =
      scanFactor p (v (2 + c)) 0 ((List.range g).map fun g' => (slotOf p v s g').decode)
  | 0, _ => by simp [productAfter, scanFactor]
  | g + 1, hg => by
    have h := (hold_flatMap v _ _).mp hold s (List.mem_range.mpr hs)
    have h' := (hold_flatMap v _ _).mp h c (List.mem_range.mpr hc)
    have row := (hold_map v _ _).mp h' g (List.mem_range.mpr (by omega))
    rw [productRow, eval_sub_eq_zero] at row
    have below : g < fieldModulus := by
      have := valid.belowModulus
      have := valid.exactCover
      unfold CloseWords.slots at hg
      unfold Geometry.cells at *
      omega
    have all := bits s hs g (by omega)
    rw [row, Expr.eval_hmul, products_of_rows valid hold bits hs hc g (by omega), eval_fingerprintE,
      show List.range (g + 1) = List.range g ++ [g] from List.range_succ, List.map_append,
      List.map_singleton, scanFactor_append, List.length_map, List.length_range, Nat.zero_add,
      eval_slotStamp, eval_slotValue, fingerprintF_eq, StepWitness.scanStamp_val valid all,
      StepWitness.scanValue_val all]
    simp only [etaE, constE, Sym.word, Expr.eval_var, Expr.eval_const, natWord_val below]

/-- The chain of scan `s` after the first `k` chunks is the chain root over their packed lanes. -/
theorem chain_of_links (valid : p.FieldValid) {v : ℕ → F}
    (bits : ∀ s < 2, ∀ g < CloseWords.slots p, ∀ x ∈ (slotOf p v s g).lane, IsBit x)
    (links : ∀ s < 2, ∀ k < p.n,
      squeezeDigest (absorbed ((linkBlocks p s k).map (List.map (Expr.eval v)))) =
        fun i => v (CloseWords.seen p k (4 * s + i.val)))
    {s : ℕ} (hs : s < 2) :
    ∀ k ≤ p.n, (fun i => (seenAfter p s k i).eval v) =
      chainRoot hash .mem (planDigest p)
        ((List.ofFn fun k : Fin p.n => pack (scanLane p (chunkOf p v s k.val))).take k)
  | 0, _ => by
    funext i
    simp [seenAfter, constE, chainRoot_nil]
  | k + 1, hk => by
    have kBelow : k < fieldModulus := lt_trans (by omega) (Geometry.n_lt valid)
    have allBits := StepWitness.scanLaneBits_bits
      (slots := fun j : Fin p.bScan => slotOf p v s (k * p.bScan + j.val))
      fun j => bits s hs _ (chunk_lt p (by omega) j.isLt)
    have link := links s hs k (by omega)
    rw [linkBlocks_values] at link
    have step := chainLink_eq .mem (natWord k) (fun i => (seenAfter p s k i).eval v) allBits
    rw [natWord_val kBelow, ← StepWitness.scanLane_ofFn] at step
    rw [StepWitness.take_succ_ofFn _ (by omega), chainRoot_append, List.length_take,
      List.length_ofFn, min_eq_left (by omega), ← chain_of_links valid bits links hs k (by omega)]
    refine Eq.trans ?_ (link.symm.trans step)
    funext i
    simp [seenAfter, Sym.word]

/-- `N` chunks of `B_scan` slots in turn are the first `N · B_scan` slots. -/
theorem flatten_chunks {α : Type} (f : ℕ → α) (b : ℕ) : ∀ n,
    (List.ofFn fun k : Fin n => List.ofFn fun j : Fin b => f (k.val * b + j.val)).flatten =
      (List.range (n * b)).map f
  | 0 => by simp
  | n + 1 => by
    rw [List.ofFn_succ_last, List.flatten_append]
    simp only [Fin.val_castSucc, Fin.val_last, List.flatten_cons, List.flatten_nil,
      List.append_nil]
    rw [flatten_chunks f b n, show (n + 1) * b = n * b + b by ring, List.range_add,
      List.map_append, List.map_map]
    congr 1
    apply List.ext_getElem (by simp)
    intro i h₁ h₂
    simp

theorem scanFactor_appendList {E : Type} [CommRing E] (η : E) :
    ∀ (base : ℕ) (l₁ l₂ : List ScanSlot), scanFactor p η base (l₁ ++ l₂) =
      scanFactor p η base l₁ * scanFactor p η (base + l₁.length) l₂
  | base, [], l₂ => by simp [scanFactor]
  | base, c :: l₁, l₂ => by
    simp only [List.cons_append, scanFactor, List.length_cons]
    rw [scanFactor_appendList η (base + 1) l₁ l₂, mul_assoc,
      show base + 1 + l₁.length = base + (l₁.length + 1) by omega]

/-- The fingerprint product of chunks of `B_scan` slots from chunk `idx` is the scan factor of
their slots in turn from global index `idx · B_scan`. -/
theorem product_chunkTuples {E : Type} [CommRing E] (η : E) :
    ∀ (idx : ℕ) (scans : List (List ScanSlot)), (∀ c ∈ scans, c.length = p.bScan) →
      product p η (chunkTuples p idx scans) = scanFactor p η (idx * p.bScan) scans.flatten
  | _, [], _ => by simp [chunkTuples, product, scanFactor]
  | idx, c :: rest, h => by
    rw [chunkTuples, product_add, scanTuples, ← scanFactor_eq,
      product_chunkTuples η (idx + 1) rest fun c' hc' => h c' (List.mem_cons_of_mem _ hc'),
      List.flatten_cons, scanFactor_appendList, h c (List.mem_cons_self ..),
      show (idx + 1) * p.bScan = idx * p.bScan + p.bScan by ring]

theorem chunks_shaped (v : ℕ → F) (s : ℕ) :
    ScansShaped p (List.ofFn fun k : Fin p.n => chunkOf p v s k.val) := by
  intro c hc
  obtain ⟨k, rfl⟩ := List.mem_ofFn.mp hc
  refine ⟨List.length_ofFn, fun x hx => ?_⟩
  obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hx
  exact ScanSlotBits.decode_fits _

/-- Rows and chain links that hold are the checks of `WholeRun.close` on the decoded carry and scan
but its IS root's: the scan is shaped, the ops chain and the FS root are the carry's proposals, the
IS chain root is the words' `initRootOf`, and each copy's products balance. -/
theorem conditions_of_rows (valid : p.FieldValid) {v : ℕ → F} (hold : ConstraintsHold v (polyRows p))
    (links : ∀ s < 2, ∀ k < p.n,
      squeezeDigest (absorbed ((linkBlocks p s k).map (List.map (Expr.eval v)))) =
        fun i => v (CloseWords.seen p k (4 * s + i.val))) :
    (scanOf p v).Shaped p ∧ (carryOf v).seenOps = (carryOf v).proposed.1 ∧
      chainRoot hash .mem (planDigest p)
          (Protocols.Memory.WholeRun.scanLanes p (scanOf p v).initial) = initRootOf p v ∧
      chainRoot hash .mem (planDigest p) (Protocols.Memory.WholeRun.scanLanes p (scanOf p v).final) =
        (carryOf v).proposed.2 ∧
      product p (carryOf v).eta (chunkTuples p 0 (scanOf p v).initial) * (carryOf v).write =
        (carryOf v).read * product p (carryOf v).eta (chunkTuples p 0 (scanOf p v).final) := by
  rw [polyRows, hold_append, hold_append] at hold
  obtain ⟨⟨hb, hpr⟩, hc⟩ := hold
  have bits := fun s (hs : s < 2) g (hg : g < CloseWords.slots p) => bits_of_rows p hb hs hg
  simp only [closeRows, hold_append, hold_finRange_map, eval_sub_eq_zero] at hc
  obtain ⟨⟨ops, fsRoot⟩, eq⟩ := hc
  have roots : ∀ s < 2, chainRoot hash .mem (planDigest p)
      (Protocols.Memory.WholeRun.scanLanes p (List.ofFn fun k : Fin p.n => chunkOf p v s k.val)) =
      fun i => (seenAfter p s p.n i).eval v := fun s hs => by
    have c := chain_of_links p valid bits links hs p.n le_rfl
    rw [List.take_of_length_le (by simp)] at c
    rw [c]
    simp only [Protocols.Memory.WholeRun.scanLanes, List.map_ofFn, Function.comp_def]
  have flat : ∀ s, (List.ofFn fun k : Fin p.n => chunkOf p v s k.val).flatten =
      (List.range (CloseWords.slots p)).map fun g => (slotOf p v s g).decode :=
    fun s => flatten_chunks (fun g => (slotOf p v s g).decode) _ _
  refine ⟨⟨List.length_ofFn, List.length_ofFn, chunks_shaped _ v 0, chunks_shaped _ v 1⟩, ?_,
    roots 0 (by norm_num), ?_, ?_⟩
  · funext i
    have h := ops i
    fin_cases i <;> exact h
  · refine (roots 1 (by norm_num)).trans ?_
    funext i
    have h := fsRoot i
    fin_cases i <;> exact h
  · show product p _ (chunkTuples p 0 (List.ofFn fun k : Fin p.n => chunkOf p v 0 k.val)) * _ =
      _ * product p _ (chunkTuples p 0 (List.ofFn fun k : Fin p.n => chunkOf p v 1 k.val))
    rw [product_chunkTuples _ _ 0 _ fun c hc => (chunks_shaped _ v 0 c hc).1,
      product_chunkTuples _ _ 0 _ fun c hc => (chunks_shaped _ v 1 c hc).1, Nat.zero_mul, flat, flat]
    funext c
    have e0 := products_of_rows p valid hpr bits (s := 0) (by norm_num) c.isLt _ le_rfl
    have e1 := products_of_rows p valid hpr bits (s := 1) (by norm_num) c.isLt _ le_rfl
    simp only [Nat.mul_zero, Nat.zero_add, Nat.mul_one] at e0 e1
    have h := eq c
    simp only [Expr.eval_hmul, Sym.word, Expr.eval_var] at h
    rw [Pi.mul_apply, Pi.mul_apply, scanFactor_apply, scanFactor_apply, carryOf_eta, carryOf_read,
      carryOf_write, ← e0, ← e1]
    exact h

/-- Rows and chain links that hold, on words whose IS chain root is the plan's `D_init`, are
`WholeRun.close` on the decoded carry and scan. -/
theorem close_of_rows (plan : Plan) (valid : plan.toGeometry.FieldValid) {v : ℕ → F}
    (hold : ConstraintsHold v (polyRows plan.toGeometry))
    (links : ∀ s < 2, ∀ k < plan.n,
      squeezeDigest (absorbed ((linkBlocks plan.toGeometry s k).map (List.map (Expr.eval v)))) =
        fun i => v (CloseWords.seen plan.toGeometry k (4 * s + i.val)))
    (init : initRootOf plan.toGeometry v = (context plan).initRoot) :
    Protocols.Memory.WholeRun.close (context plan) (carryOf v) (scanOf plan.toGeometry v) =
      some ((carryOf v).ts, (carryOf v).proposed.2) := by
  obtain ⟨shaped, ops, isRoot, fsRoot, eq⟩ := conditions_of_rows plan.toGeometry valid hold links
  exact Protocols.Memory.WholeRun.close_eq_some.mpr ⟨⟨shaped, ops, isRoot.trans init, fsRoot, eq⟩, rfl⟩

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
  rcases hc with rfl | rfl | ⟨k, -, rfl | rfl⟩ | rfl
  · exact digestCheck_assumptions _ _ _ hw fun i => stateBelow _ (by omega)
  · exact digestCheck_assumptions _ _ _ hw fun i => stateBelow _ (by omega)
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
`z_{i+1}` the claim digest of its application words, its timestamp word, its FS proposal and its
IS chain root, its polynomial rows hold and each chunk's links hold. -/
theorem block_sound (z : Fin 4 → F) (ω : Fin (4 + (block p app).k) → F)
    (hv : (block p app).valid z ω) :
    List.ofFn z = runStateWords (List.ofFn (appOf p app (view p app ω)))
        (List.ofFn fun i : Fin 28 => view p app ω i.val) ∧
      List.ofFn ((block p app).step z ω) = claimWords (List.ofFn (appOf p app (view p app ω)))
        (view p app ω 1) (carryOf (view p app ω)).proposed.2 (initRootOf p (view p app ω)) ∧
      ConstraintsHold (view p app ω) (polyRows p) ∧
      ∀ s < 2, ∀ k < p.n,
        squeezeDigest (absorbed ((linkBlocks p s k).map (List.map (Expr.eval (view p app ω))))) =
          fun i => view p app ω (CloseWords.seen p k (4 * s + i.val)) := by
  have spec := (program p app).sound (checksStart p app) ((block p app).env z ω)
    (program_assumptions p app) hv
  have get := fun c (hc : c ∈ checks p app) => listFC_spec (checks p app) spec c hc
  have hwv := wireValues_env (p := p) (app := app) z ω
  have bv : ∀ bs, blockValues (wire p app) ((block p app).env z ω) bs =
      bs.map (List.map (Expr.eval (view p app ω))) := fun bs => by
    rw [blockValues, hwv]
  obtain ⟨_, h₁⟩ := get _ (List.mem_cons_self ..)
  obtain ⟨_, h₂⟩ := get _ (List.mem_cons_of_mem _ (List.mem_cons_self ..))
  refine ⟨?_, ?_, ?_, ?_⟩
  · have sIn := digestCheck_sound _ _ _ h₁
    rw [bv, stateBlocks_values] at sIn
    have sIn' : squeezeDigest (absorbed [textWords runTag, List.ofFn (appOf p app (view p app ω)),
        List.ofFn fun i : Fin 28 => view p app ω i.val]) = z := by
      rw [sIn]
      funext i
      rw [Lin.eval_var, (block p app).env_state z ω i]
    rw [runStateWords, digestWords, sIn']
  · have sOut := digestCheck_sound _ _ _ h₂
    rw [bv, claimBlocks_values] at sOut
    have sOut' : squeezeDigest (absorbed [textWords claimTag,
        List.ofFn (appOf p app (view p app ω)), [view p app ω 1],
        digestWords (carryOf (view p app ω)).proposed.2,
        digestWords (initRootOf p (view p app ω))]) = (block p app).step z ω := by
      rw [sOut]
      funext k
      rw [Lin.eval_var, show 5 + k.val = 1 + 4 + (Fin.castAdd (block p app).k k).val from by simp,
        (block p app).env_witness z ω]
      rfl
    rw [claimWords, sOut']
    rfl
  · obtain ⟨_, h₃⟩ := get _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
      (List.mem_append_right _ (List.mem_singleton_self _))))
    have := constraintsCircuit_sound (wire p app) (polyRows p) (MemoryApp.mapOut_spec.mp h₃)
    rwa [hwv] at this
  · intro s hs k hk
    have mem : linkCheck p app s k ∈ checks p app := by
      refine List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_append_left _
        (List.mem_flatMap.mpr ⟨k, List.mem_range.mpr hk, ?_⟩)))
      interval_cases s <;> simp
    obtain ⟨_, h⟩ := get _ mem
    have link := digestCheck_sound _ _ _ h
    rw [bv] at link
    rw [link]
    funext i
    exact congrFun hwv _

/-! ### The refinement -/

/-- The close block refines `WholeRun.close`: on a plan whose geometry fits the field, a valid
witness whose input state is the run state digest of application words `a` and a carry `c` whose
counters are field values, and whose output state is the claim digest of `final`, `t`, `root` and
the plan's `D_init`, closes `c` with the decoded scan to `t`'s value and `root`, and `a` is
`final`; or the input state digest of `a` and `c` collides with the witness's words, or the claim
digest collides with that of the witness's words. -/
theorem block_refines (plan : Plan) (app : PortApp plan.toGeometry)
    (valid : plan.toGeometry.FieldValid) (z : Fin 4 → F)
    (ω : Fin (4 + (block plan.toGeometry app).k) → F) (hv : (block plan.toGeometry app).valid z ω)
    {a final : Fin app.width → F} {c : RunCarry} {t : F} {root : Digest}
    (idx : c.idx < fieldModulus) (ts : c.ts < fieldModulus) (segment : c.segment < fieldModulus)
    (input : List.ofFn z = runStateWords (List.ofFn a) (List.ofFn (runVector c)))
    (claim : List.ofFn ((block plan.toGeometry app).step z ω) =
      claimWords (List.ofFn final) t root (context plan).initRoot) :
    (Protocols.Memory.WholeRun.close (context plan) c
          (scanOf plan.toGeometry (view plan.toGeometry app ω)) = some (t.val, root) ∧
        a = final) ∨
      RunStateCollision (List.ofFn a) (List.ofFn (runVector c))
        (List.ofFn (appOf plan.toGeometry app (view plan.toGeometry app ω)))
        (List.ofFn fun i : Fin 28 => view plan.toGeometry app ω i.val) ∨
      ClaimCollision (List.ofFn (appOf plan.toGeometry app (view plan.toGeometry app ω)))
        (view plan.toGeometry app ω 1) (carryOf (view plan.toGeometry app ω)).proposed.2
        (initRootOf plan.toGeometry (view plan.toGeometry app ω)) (List.ofFn final) t root
        (context plan).initRoot := by
  obtain ⟨sIn, sOut, hold, links⟩ := block_sound plan.toGeometry app z ω hv
  rcases claimWords_eq_or_collision (by simpa using app.width_lt) (by simpa using app.width_lt)
      (sOut.symm.trans claim) with ⟨appEq, tsEq, rootEq, initEq⟩ | collision
  · rcases runStateWords_eq_or_collision (by simpa using app.width_lt)
        (by simpa using app.width_lt) (by simp [fieldModulus, Params.v1Modulus])
        (by simp [fieldModulus, Params.v1Modulus]) (input.symm.trans sIn) with ⟨ha, hc⟩ | collision
    · have carry : runVector c = fun i : Fin 28 => view plan.toGeometry app ω i :=
        List.ofFn_injective hc
      have decoded : carryOf (view plan.toGeometry app ω) = c := by
        show decodeRunCarry _ = c
        rw [← carry, decodeRunCarry_runVector idx ts segment]
      have tsVal : t.val = c.ts := by
        rw [← tsEq, show view plan.toGeometry app ω 1 = natWord c.ts from (congrFun carry 1).symm,
          natWord_val ts]
      have closes := close_of_rows plan valid hold links initEq
      rw [decoded] at closes
      refine Or.inl ⟨?_, List.ofFn_injective (ha.trans appEq)⟩
      rw [closes, tsVal, ← rootEq, decoded]
    · exact Or.inr (Or.inl collision)
  · exact Or.inr (Or.inr collision)

end CloseBlock

end ProtogaLattice.Exec.Memory.WholeRun
