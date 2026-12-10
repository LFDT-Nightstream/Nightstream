import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Words
import ProtogaLattice.Implementation.Nebula.Circuit.RowMeaning
import ProtogaLattice.Implementation.Nebula.Circuit.StepRefinement
import ProtogaLattice.Implementation.Nebula.Circuit.RowList
import ProtogaLattice.Implementation.Nebula.Circuit.FactorWords

/-!
# The whole-run step's rows, its relation and what its rows mean

Decision records: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1, and
`paper/decisions/DR-038-incremental-memory.md`, Route A. The rows are a full step's rows over the
words of `StepWitness.ofWords`, which the step reads through `RunWords.pull`. They keep the
operation rows O1 to O9, the timestamp bits, the open arm and the boundary rows of the index, the
timestamp and the read and write products, and drop the scan rows S1 to S3, the segment bits, the IS
and FS products and the close. Two boundary rows keep the segment index and the opening root.

* `RunRows.polyRows`: the step's polynomial rows. The open flag is `1` exactly when the input index
  is `0` (`cIn 1 · isOpen = 0` and `cIn 1 · inv = 1 − isOpen`), the open resets the ops chain to
  its header, the proposal and the challenge, and the products start at `1`.
* `StepWitness.RunPolyRows`, `RunAuxHonest`, `RunRows.polyRows_iff`: the rows hold exactly when
  the decoded witness satisfies `RunPolyRows`, its auxiliary words are honest, and the
  application's rows hold.
* `StepWitness.RunRowsHold`: the rows, the ops chain link at the input index, the challenge
  transcript of the open (`WholeRun.etaInput` with the input carry's segment index and opening root)
  and the input state digest.
* `RunApp.valid`, `RunApp.step`: the step relation and its next state, over the step's words.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory
open Fin.CommRing

/-! ### The rows -/

namespace RunRows

variable (p : Geometry)

open _root_.ProtogaLattice.Exec.Memory.Sym (word cIn cOut isOpen openInverse cntBefore tsWord
  startWord opsProductAfter opLane diffBit)
open _root_.ProtogaLattice.Exec.Memory.Rows (selectRow)

def bitChecks : Checks :=
  [("O1 operation lanes",
      (List.finRange p.bOps).flatMap (fun j : Fin p.bOps => (opLane p j.val).map bitRow)),
    ("O1 diff bits", (List.finRange p.bOps).flatMap (fun j : Fin p.bOps =>
      (List.finRange p.wTs).map fun k : Fin p.wTs => bitRow (diffBit p j.val k.val))),
    ("ts bits",
      (List.finRange p.wTs).map (fun k : Fin p.wTs => bitRow (word (Words.tsBits p k.val))))]

def armChecks : Checks :=
  [("arm open flag", [cIn 1 * isOpen, cIn 1 * openInverse - (1 - isOpen)]),
    ("arm D_seen.ops header", (List.finRange 4).map (fun i : Fin 4 => word (Words.seenPrev i.val) -
      (isOpen * constE (headerWords p i.val) + (1 - isOpen) * cIn (26 + i.val)))),
    ("arm D_pre", (List.finRange 8).map (fun i : Fin 8 =>
      selectRow isOpen (cOut (18 + i.val)) (word (Words.proposal i.val)) (cIn (18 + i.val)))),
    ("arm eta", (List.finRange 3).map (fun i : Fin 3 =>
      selectRow isOpen (cOut (3 + i.val)) (word (Words.etaFresh i.val)) (cIn (3 + i.val)))),
    ("arm start products", (List.finRange 2).flatMap (fun s : Fin 2 =>
      (List.finRange 3).map fun c : Fin 3 =>
        startWord p s c - ((1 - isOpen) * cIn (6 + 3 * s.val + c.val) + isOpen)))]

def boundaryChecks : Checks :=
  [("boundary ts", [cOut 2 - (cIn 2 + cntBefore p p.bOps)]),
    ("boundary ts bits", [cOut 2 - tsWord p]),
    ("boundary idx", [cOut 1 - (cIn 1 + 1)]),
    ("boundary products", (List.finRange 3).flatMap fun c : Fin 3 =>
      [cOut (6 + c.val) - opsProductAfter p 0 c p.bOps,
        cOut (9 + c.val) - opsProductAfter p 1 c p.bOps]),
    ("boundary segment", [cOut 0 - cIn 0]),
    ("boundary opening", (List.finRange 4).map fun i : Fin 4 => cOut (38 + i.val) - cIn (38 + i.val))]

/-- Every polynomial memory row of the step. -/
def memoryRows : List Expr :=
  joinChecks (bitChecks p) ++ joinChecks (armChecks p) ++
    (List.finRange p.bOps).flatMap (Rows.slotRows p) ++ joinChecks (boundaryChecks p)

/-- Every polynomial row of the step. -/
def polyRows (app : PortApp p) : List Expr := memoryRows p ++ Rows.appRows p app

end RunRows

/-! ### What the rows check -/

/-- The polynomial equations of one whole-run step on a full step's decoding: the operation
rows, the open arm at index `0`, and the boundary rows. -/
structure _root_.ProtogaLattice.Exec.Memory.StepWitness.RunPolyRows {p : Geometry} {a : AppShape}
    (w : StepWitness p a) : Prop extends w.OpRows where
  openZero : w.cIn 1 * w.isOpen = 0
  openTest : w.cIn 1 * w.openInverse = 1 - w.isOpen
  seenPrev : ∀ i : Fin 4, w.seenPrev ⟨i.val, by omega⟩ =
    w.isOpen * headerWords p i + (1 - w.isOpen) * w.cIn (26 + i)
  proposed : ∀ i : Fin 8, w.cOut (18 + i) = w.isOpen * w.proposal i + (1 - w.isOpen) * w.cIn (18 + i)
  eta : ∀ i : Fin 3, w.cOut (3 + i) = w.isOpen * w.etaFresh i + (1 - w.isOpen) * w.cIn (3 + i)
  idxOut : w.cOut 1 = w.cIn 1 + 1
  productsOut : ∀ c : Fin 3,
    w.cOut (6 + c.val) = w.opsProductAfter 0 c p.bOps ∧ w.cOut (9 + c.val) = w.opsProductAfter 1 c p.bOps
  segmentOut : w.cOut 0 = w.cIn 0
  openingOut : ∀ i : Fin 4, w.cOut (38 + i) = w.cIn (38 + i)

/-- The step's auxiliary words of a word vector are the honest words of its decoded witness: the
counters, the read and write start products, and the gated write stamps. -/
def RunAuxHonest (p : Geometry) (a : AppShape) (v : ℕ → F) : Prop :=
  (∀ j : Fin p.bOps, v (Words.cnt p j) = (StepWitness.ofWords p a v).cntBefore (j.val + 1)) ∧
  (∀ (s : Fin 2) (c : Fin 3),
    v (Words.start p s c) = (StepWitness.ofWords p a v).startProduct (6 + 3 * s.val + c.val)) ∧
  (∀ j : Fin p.bOps, v (Words.gatedWt p j) = (StepWitness.ofWords p a v).gatedWt j)

/-- Every equation that a whole-run step checks, except the output state: the polynomial rows, the
ops chain link at the input index, the open's challenge transcript, and the input state `zIn`. -/
structure _root_.ProtogaLattice.Exec.Memory.StepWitness.RunRowsHold {p : Geometry} {a : AppShape}
    (w : StepWitness p a) (zIn : List F) : Prop extends w.RunPolyRows where
  chainOps : StepWitness.carryDigest w.carryOut 26 =
    chainLink .ops (w.cIn 1) (w.previousDigest 0) (packWords w.opsLaneBits)
  freshEta : etaChallenges ⟨planDigest p, (w.cIn 0).val, w.proposalDigest 0,
    StepWitness.carryDigest w.carryIn 38, w.proposalDigest 4⟩ = w.freshEta
  stateIn : runStateWords (List.ofFn w.appIn) (List.ofFn (RunView.runIn w)) = zIn

/-! ### The rows' meaning -/

namespace RunRows

variable (p : Geometry) (a : AppShape) (v : ℕ → F)

local notation "W" => StepWitness.ofWords p a v

open _root_.ProtogaLattice.Exec.Memory.Sym (word cIn cOut isOpen openInverse cntBefore tsWord
  startWord opsProductAfter opLane diffBit)
open _root_.ProtogaLattice.Exec.Memory.Rows (hold_joinChecks hold_two selectRow_iff startRow_iff
  slotRows_iff cnt_chain_iff cntBefore_eval opsProduct_eval_of_starts appRows_iff)

theorem bitRows_iff : ConstraintsHold v (joinChecks (bitChecks p)) ↔
    (∀ j, ∀ x ∈ ((W).ops j).lane, IsBit x) ∧ (∀ j k, IsBit (((W).ops j).diff k)) ∧
      (∀ k, IsBit ((W).tsBits k)) := by
  simp only [bitChecks, hold_joinChecks, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  rw [hold_finRange, hold_finRange, hold_finRange_map]
  refine and_congr ?_ (and_congr ?_ (forall_congr' fun k => bitRow_iff v _))
  · exact forall_congr' fun j => by rw [hold_bits, Sym.eval_opLane p a v]
  · exact forall_congr' fun j => by
      rw [hold_finRange_map]; exact forall_congr' fun k => bitRow_iff v _

theorem armRows_iff : ConstraintsHold v (joinChecks (armChecks p)) ↔
    ((W).cIn 1 * (W).isOpen = 0 ∧ (W).cIn 1 * (W).openInverse = 1 - (W).isOpen) ∧
    (∀ i : Fin 4, (W).seenPrev ⟨i.val, by omega⟩ =
      (W).isOpen * headerWords p i + (1 - (W).isOpen) * (W).cIn (26 + i)) ∧
    (∀ i : Fin 8, (W).cOut (18 + i) =
      (W).isOpen * (W).proposal i + (1 - (W).isOpen) * (W).cIn (18 + i)) ∧
    (∀ i : Fin 3, (W).cOut (3 + i) =
      (W).isOpen * (W).etaFresh i + (1 - (W).isOpen) * (W).cIn (3 + i)) ∧
    (∀ (s : Fin 2) (c : Fin 3), v (Words.start p s c) =
      (W).startProduct (6 + 3 * s.val + c.val)) := by
  simp only [armChecks, hold_joinChecks, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  rw [hold_two, hold_finRange_map, hold_finRange_map, hold_finRange_map, hold_finRange]
  refine and_congr ?_ (and_congr ?_ (and_congr ?_ (and_congr ?_
    (forall_congr' fun s => by
      rw [hold_finRange_map]
      exact forall_congr' fun c => startRow_iff p a v ⟨s.val, by omega⟩ c))))
  · refine and_congr ?_ ?_
    · simp only [Expr.eval_hmul, Sym.eval_cIn p a v]
      rfl
    · rw [eval_sub_eq_zero]
      simp only [Expr.eval_hmul, Expr.eval_sub, Sym.eval_cIn p a v, Expr.eval_one]
      rfl
  · refine forall_congr' fun i => ?_
    rw [eval_sub_eq_zero]
    simp only [Expr.eval_hmul, Expr.eval_hadd, Expr.eval_sub, Sym.eval_cIn p a v, constE,
      Expr.eval_const, Expr.eval_one]
    rfl
  · refine forall_congr' fun i => ?_
    rw [selectRow_iff]
    simp only [Sym.eval_cIn p a v, Sym.eval_cOut p a v]
    rfl
  · refine forall_congr' fun i => ?_
    rw [selectRow_iff]
    simp only [Sym.eval_cIn p a v, Sym.eval_cOut p a v]
    rfl

theorem boundaryRows_iff : ConstraintsHold v (joinChecks (boundaryChecks p)) ↔
    (W).cOut 2 = (W).cIn 2 + (cntBefore p p.bOps).eval v ∧ (W).cOut 2 = bitsWord (W).tsBits ∧
    (W).cOut 1 = (W).cIn 1 + 1 ∧
    (∀ c : Fin 3, (W).cOut (6 + c.val) = (opsProductAfter p 0 c p.bOps).eval v ∧
      (W).cOut (9 + c.val) = (opsProductAfter p 1 c p.bOps).eval v) ∧
    (W).cOut 0 = (W).cIn 0 ∧ (∀ i : Fin 4, (W).cOut (38 + i) = (W).cIn (38 + i)) := by
  simp only [boundaryChecks, hold_joinChecks, List.forall_mem_cons, List.not_mem_nil,
    false_imp_iff, implies_true, and_true]
  rw [hold_single, hold_single, hold_single, hold_finRange, hold_single, hold_finRange_map]
  simp only [hold_two, Expr.eval_hadd, sub_eq_zero, Expr.eval_sub, Expr.eval_one,
    Sym.eval_cIn p a v, Sym.eval_cOut p a v, Sym.eval_tsWord p a v]

/-- The step's rows hold on a word vector exactly when its decoded witness satisfies the step's
rows, its auxiliary words are honest, and the application's rows hold on its words. -/
theorem polyRows_iff (app : PortApp p) :
    ConstraintsHold v (polyRows p app) ↔ (StepWitness.ofWords p app.toAppShape v).RunPolyRows ∧
      RunAuxHonest p app.toAppShape v ∧
        ConstraintsHold (v ∘ Words.appVar p app.toAppShape) app.rows := by
  rw [polyRows, memoryRows, hold_append, hold_append, hold_append, hold_append,
    bitRows_iff p app.toAppShape v, armRows_iff p app.toAppShape v, hold_finRange,
    boundaryRows_iff p app.toAppShape v, appRows_iff p v app]
  constructor
  · rintro ⟨⟨⟨⟨bits, arm⟩, slots⟩, boundary⟩, application⟩
    obtain ⟨opsBits, diffBits, tsBits⟩ := bits
    have slots := fun j => (slotRows_iff p app.toAppShape v j (opsBits j)).mp (slots j)
    obtain ⟨⟨openZero, openTest⟩, seenPrev, proposed, eta, starts⟩ := arm
    obtain ⟨tsOut, tsRange, idxOut, products, segmentOut, openingOut⟩ := boundary
    have cnt := (cnt_chain_iff p _ v).mp fun j => (slots j).1.1
    have wt : ∀ j : Fin p.bOps, (StepWitness.ofWords p app.toAppShape v).cIn 2 + v (Words.cnt p j) =
        (StepWitness.ofWords p app.toAppShape v).wt j := fun j => by rw [cnt j]; rfl
    have stamp : ∀ j : Fin p.bOps,
        v (Words.gatedWt p j) = (StepWitness.ofWords p app.toAppShape v).gatedWt j := fun j => by
      rw [(slots j).1.2.2.2.2.2.2, wt j]
      rfl
    have ops := opsProduct_eval_of_starts p _ v starts
    refine ⟨{
      opsBits := opsBits, diffBits := diffBits, tsBits := tsBits,
      readKeeps := fun j => (slots j).1.2.1,
      fresh := fun j => by rw [← wt j]; exact (slots j).1.2.2.1,
      noRomWrite := fun j => (slots j).1.2.2.2.1,
      romRange := fun j => (slots j).1.2.2.2.2.1.1,
      ramRange := fun j => (slots j).1.2.2.2.2.1.2,
      padZero := fun j => (slots j).1.2.2.2.2.2.1,
      readProduct := fun j c => by
        rw [← ops 0 (by decide), ← ops 0 (by decide)]
        exact ((slots j).2 c).1,
      writeProduct := fun j c => by
        rw [← ops 1 (by decide), ← ops 1 (by decide), ← stamp j]
        exact ((slots j).2 c).2,
      tsOut := by rw [tsOut, cntBefore_eval p _ v cnt le_rfl],
      tsRange := tsRange,
      openZero := openZero, openTest := openTest, seenPrev := seenPrev, proposed := proposed,
      eta := eta, idxOut := idxOut,
      productsOut := fun c => ⟨(products c).1.trans (ops 0 (by decide) _ _),
        (products c).2.trans (ops 1 (by decide) _ _)⟩,
      segmentOut := segmentOut, openingOut := openingOut }, ⟨cnt, starts, stamp⟩, application⟩
  · rintro ⟨rows, ⟨cnt, starts, stamp⟩, application⟩
    have chain := (cnt_chain_iff p _ v).mpr cnt
    have wt : ∀ j : Fin p.bOps, (StepWitness.ofWords p app.toAppShape v).cIn 2 + v (Words.cnt p j) =
        (StepWitness.ofWords p app.toAppShape v).wt j := fun j => by rw [cnt j]; rfl
    have ops := opsProduct_eval_of_starts p _ v starts
    refine ⟨⟨⟨⟨⟨rows.opsBits, rows.diffBits, rows.tsBits⟩, ⟨⟨rows.openZero, rows.openTest⟩,
      rows.seenPrev, rows.proposed, rows.eta, starts⟩⟩, fun j => ?_⟩, ?_⟩, application⟩
    · rw [slotRows_iff p app.toAppShape v j (rows.opsBits j)]
      refine ⟨⟨chain j, rows.readKeeps j, by rw [wt j]; exact rows.fresh j, rows.noRomWrite j,
        ⟨rows.romRange j, rows.ramRange j⟩, rows.padZero j, by rw [stamp j, wt j]; rfl⟩,
        fun c => ?_⟩
      rw [ops 0 (by decide), ops 0 (by decide), ops 1 (by decide), ops 1 (by decide), stamp j]
      exact ⟨rows.readProduct j c, rows.writeProduct j c⟩
    · rw [cntBefore_eval p _ v cnt le_rfl]
      refine ⟨rows.tsOut, rows.tsRange, rows.idxOut, fun c => ?_, rows.segmentOut,
        rows.openingOut⟩
      rw [ops 0 (by decide), ops 1 (by decide)]
      exact rows.productsOut c

end RunRows

/-! ### The step relation -/

namespace RunApp

variable (p : Geometry) (app : PortApp p)

def view (witness : List F) : ℕ → F :=
  MemoryApp.wordOf witness ∘ RunWords.pull p app.toAppShape

def decode (witness : List F) : StepWitness p app.toAppShape :=
  StepWitness.ofWords p app.toAppShape (view p app witness)

/-- The step function: the state digest of the output application words and the output carry
words. -/
def step (_input witness : List F) : List F :=
  runStateWords
    (List.ofFn fun k : Fin app.width => MemoryApp.wordOf witness (RunWords.appOut p app.toAppShape k))
    (List.ofFn fun k : Fin 28 => MemoryApp.wordOf witness (RunWords.carryOut k))

/-- The validity predicate: the step's rows on the input state, the application's rows, and the
honest auxiliary words. -/
def valid (input witness : List F) : Prop :=
  (decode p app witness).RunRowsHold input ∧
    ConstraintsHold (decode p app witness).view.env app.rows ∧
      RunAuxHonest p app.toAppShape (view p app witness)

end RunApp

end ProtogaLattice.Exec.Memory.WholeRun
