import ProtogaLattice.Implementation.Circuits.Rows.Cells
import ProtogaLattice.Proofs.Compiler.Lane.Block
import ProtogaLattice.Spec.IVC.Compiler.Public
import ProtogaLattice.Proofs.Compiler.Source

/-!
# Reversible arithmetic CCS for HyperNova Definition 12

The first rows are the application block. Further rows record source words in matrix A
with empty B, C and S rows. This retains operand order after the arithmetic compiler sorts
its sparse columns. The shape budgets three metadata rows per gate and packs the source words consecutively.
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS

open Circuit LaneBlockCompiler

def columns (p : Program) := (block p).width
def rows (p : Program) := 4 * p.gates.length + 10
def start (p : Program) := p.gates.length + 4

theorem columns_eq (p : Program) : columns p = 9 + (p.advice + p.gates.length) := rfl

theorem gate_words_length (gs : List Gate) : (gs.flatMap Gate.words).length ≤ 3 * gs.length := by
  induction gs with
  | nil => simp
  | cons g gs ih => cases g <;> simp only [List.flatMap_cons, Gate.words, List.length_append, List.length_cons, List.length_nil] <;> omega

theorem words_fit (p : Program) : start p + p.words.length ≤ rows p := by
  have h := gate_words_length p.gates
  simp only [Program.words, List.length_cons, List.length_append, List.length_ofFn, start, rows]
  omega

theorem word_bound (p : Source) {w : ℕ} (hw : w ∈ p.val.words) :
    w < columns p.val ∨ w < Params.v1Modulus := by
  rw [columns_eq]
  simp only [Program.words, List.mem_cons, List.mem_append, List.mem_flatMap, List.mem_ofFn] at hw
  rcases hw with (rfl | rfl | ⟨g, hg, hw⟩) | ⟨i,rfl⟩
  · left; omega
  · left; omega
  · obtain ⟨i, rfl⟩ := List.mem_iff_get.mp hg
    change w ∈ p.val.gates[i].words at hw
    have fit := p.property.1 i
    cases he : p.val.gates[i] with
    | constant a =>
      rw [he] at hw
      simp only [Gate.words, List.mem_cons, List.not_mem_nil, or_false] at hw
      rcases hw with rfl | rfl
      · left; omega
      · exact Or.inr a.isLt
    | add a b =>
      rw [he] at hw
      rw [he] at fit
      simp only [Gate.words, List.mem_cons, List.not_mem_nil, or_false] at hw
      rcases hw with rfl | rfl | rfl <;> left <;> omega
    | mul a b =>
      rw [he] at hw
      rw [he] at fit
      simp only [Gate.words, List.mem_cons, List.not_mem_nil, or_false] at hw
      rcases hw with rfl | rfl | rfl <;> left <;> omega
  · have := p.property.2 i
    left; omega

def wordCell (p : Program) (i : Fin p.words.length) : FqCell Params.v1Modulus (rows p) (columns p) :=
  let n := p.words[i.val]
  { row := ⟨start p + i.val, by have := words_fit p; omega⟩
    col := if h : n < columns p then ⟨n,h⟩ else ⟨0, by rw [columns_eq]; omega⟩
    val := if n < columns p then 1 else Fin.ofNat _ n }

def readWord {n M : ℕ} (c : FqCell Params.v1Modulus n M) : ℕ :=
  if c.val = 1 then c.col.val else c.val.val

theorem readWord_wordCell (p : Source) (i : Fin p.val.words.length) :
    readWord (wordCell p.val i) = p.val.words[i.val] := by
  have h := word_bound p (List.getElem_mem (l := p.val.words) i.isLt)
  by_cases fit : p.val.words[i.val] < columns p.val
  · simp [readWord, wordCell, fit]
  · have small := h.resolve_left fit
    have ne : Fin.ofNat Params.v1Modulus p.val.words[i.val] ≠ 1 := by
      intro eq
      have val := congrArg Fin.val eq
      change p.val.words[i.val] % Params.v1Modulus = 1 at val
      rw [Nat.mod_eq_of_lt small] at val
      rw [columns_eq] at fit
      omega
    simp only [readWord, wordCell, ite_eq_right fit, ite_eq_right ne]
    exact Nat.mod_eq_of_lt small

def arithmetic (p : Program) :=
  compileCells (rows p) (columns p) 4 (block p).rows

def system (p : Program) : FqCCS Params.v1Modulus (rows p) (columns p) 4 :=
  { arithmetic p with mats := fun l =>
      if l = 0 then (arithmetic p).mats l ++ List.ofFn (wordCell p) else (arithmetic p).mats l }

theorem arithmetic_support (p : Program) (l : Fin 4) {c : FqCell Params.v1Modulus (rows p) (columns p)}
    (hc : c ∈ (arithmetic p).mats l) : c.row.val < start p := by
  rw [arithmetic, ← compile_eq] at hc
  fin_cases l <;> have h := (Poseidon2.row_mem_formRows (k := 0) hc).2 <;>
    simpa only [Nat.zero_add, List.length_map, block_rows, start] using h

def shape (p : Source) : Shape :=
  ⟨rows p.val, columns p.val, system p.val, rfl, by rw [columns_eq]; omega⟩

def shapeWords (S : Shape) : List ℕ :=
  let lo := (S.rows - 10) / 4 + 4
  ((S.ccs.mats 0).filter fun c => lo ≤ c.row.val).map readWord

theorem shapeWords_shape (p : Source) : shapeWords (shape p) = p.val.words := by
  have lo : (rows p.val - 10) / 4 + 4 = start p.val := by simp [rows, start]
  have front : ((arithmetic p.val).mats 0).filter (fun c => decide (start p.val ≤ c.row.val)) = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro c hc
    simp only [decide_eq_true_eq]
    exact Nat.not_le_of_gt (arithmetic_support _ _ hc)
  have back : (List.ofFn (wordCell p.val)).filter (fun c => decide (start p.val ≤ c.row.val)) =
      List.ofFn (wordCell p.val) := by
    apply List.filter_eq_self.mpr
    intro c hc
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hc
    simp [wordCell]
  unfold shapeWords
  change (((arithmetic p.val).mats 0 ++ List.ofFn (wordCell p.val)).filter (fun c => decide ((rows p.val - 10) / 4 + 4 ≤ c.row.val))).map readWord = _
  simp only [lo, List.filter_append, front, back, List.nil_append, List.map_ofFn,
    Function.comp_def, readWord_wordCell, List.ofFn_getElem]

def readShape (S : Shape) : Option Source := do
  let p ← Program.readSource (shapeWords S)
  if columns p.val = S.cols ∧ rows p.val = S.rows then some p else none

theorem readShape_shape (p : Source) : readShape (shape p) = some p := by
  rw [readShape, shapeWords_shape, Program.readSource_words]
  exact ite_eq_left ⟨rfl, rfl⟩

def encode (t : Trace) : Encoded :=
  ⟨shape t.program, packPublic (t.x, t.y), fun j => (block t.program.val).env t.x (write t) j.val⟩

def adviceAt (e : Encoded) (p : Source) (j : Fin p.val.advice) : F :=
  Poseidon2.zAt e.assignment (1 + 4 + (4 + j.val))

def readTrace (e : Encoded) : Option Trace := do
  let p ← readShape e.shape
  let xy ← readPublic e.instanceWords
  return ⟨p, xy.1, xy.2, adviceAt e p⟩

def encoding : Encoding :=
  ⟨shape, packPublic, encode, readShape, readPublic, readTrace⟩

theorem monotone (p q : Source) (h : p.val.gates.length ≤ q.val.gates.length) :
    (encoding.structureOf p).rows ≤ (encoding.structureOf q).rows := by
  change 4 * p.val.gates.length + 10 ≤ 4 * q.val.gates.length + 10
  omega

theorem unaffected_column (p : Program) (l : Fin 4) (z : Fin (columns p) → F) (i : Fin (rows p))
    (h : l ≠ 0 ∨ i.val < start p) :
    (system p).mulVecC l z i = (arithmetic p).mulVecC l z i := by
  by_cases hl : l = 0
  · have hi := h.resolve_left (not_not_intro hl)
    have none : (List.ofFn (wordCell p)).filter (fun c => decide (c.row = i)) = [] := by
      apply List.filter_eq_nil_iff.mpr
      intro c hc
      obtain ⟨j,rfl⟩ := List.mem_ofFn.mp hc
      simp only [decide_eq_true_eq]
      intro eq
      have := congrArg Fin.val eq
      change start p + j.val = i.val at this
      omega
    simp only [FqCCS.mulVecC, system, ite_eq_left hl, List.filter_append, none, List.append_nil]
  · simp only [FqCCS.mulVecC, system, ite_eq_right hl]

theorem vanishing_column (p : Program) (l : Fin 4) (z : Fin (columns p) → F) (i : Fin (rows p))
    (h : start p ≤ i.val) : (arithmetic p).mulVecC l z i = 0 := by
  have none : ((arithmetic p).mats l).filter (fun c => decide (c.row = i)) = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro c hc
    simp only [decide_eq_true_eq]
    intro eq
    have := arithmetic_support p l hc
    rw [eq] at this
    omega
  simp only [FqCCS.mulVecC, none, List.foldr_nil]

theorem system_row (p : Program) (z : Fin (columns p) → F) (i : Fin (rows p)) :
    (system p).rowValC z i = (arithmetic p).rowValC z i := by
  have terms : (arithmetic p).terms = [(1,[0, 1]),(-1,[2]),(1,[3,3,3,3,3,3,3])] := rfl
  simp only [FqCCS.rowValC, show (system p).terms = (arithmetic p).terms from rfl, terms,
    List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, List.sum_cons, List.sum_nil,
    mul_one, add_zero, one_mul, unaffected_column p 1 z i (Or.inl (by decide)),
    unaffected_column p 2 z i (Or.inl (by decide)), unaffected_column p 3 z i (Or.inl (by decide))]
  by_cases h : i.val < start p
  · rw [unaffected_column p 0 z i (Or.inr h)]
  · rw [vanishing_column p 1 z i (by omega), mul_zero, mul_zero]

theorem system_valid (p : Program) (z : Fin (columns p) → F) (one : Poseidon2.zAt z 0 = 1) :
    (system p).satC z = true ↔ RowsHold (Poseidon2.zAt z) (block p).rows := by
  have eq : (system p).satC z = (arithmetic p).satC z := by
    simp only [FqCCS.satC, system_row]
  rw [eq, arithmetic, ← compile_eq]
  exact satC_compile_iff z 4 _ one (by rw [block_rows]; unfold rows; omega)

theorem write_advice (t : Trace) (j : Fin t.program.val.advice) :
    (write t) ⟨4 + j.val, by change 4 + j.val < 4 + (t.program.val.advice + t.program.val.gates.length); omega⟩ = t.w j := by
  let p := t.program.val
  let v := sourceValue p t.x t.w
  have hx (k : Fin 4) : v k.val = t.x k := by
    rw [show v k.val = sourceValue p t.x t.w k.val from rfl, sourceValue, dite_eq_left k.isLt]
  have hw (k : Fin p.advice) : v (4 + k.val) = t.w k := by
    rw [show v (4 + k.val) = sourceValue p t.x t.w (4 + k.val) from rfl, sourceValue,
      dite_eq_right (by omega), dite_eq_left (by omega)]
    congr 1
    exact Fin.ext (show 4 + k.val - 4 = k.val by omega)
  obtain ⟨b, run, len, agree, _⟩ := execute t.program t.x t.w v hx hw (source_gates _ _ _)
  change (if h : 4 + j.val < 4 then _ else ((runGates (inputWires p t.x t.w) p.gates).getD #[])[4 + j.val]?.getD 0) = _
  rw [dite_eq_right (by omega), run]
  have fit : 4 + j.val < b.size := by rw [len]; omega
  rw [show (some b : Option (Array F)).getD #[] = b from rfl, agree _ fit, Option.getD_some, hw j]

theorem adviceAt_encode (t : Trace) : adviceAt (encode t) t.program = t.w := by
  funext j
  have fit : 1 + 4 + (4 + j.val) < (encode t).shape.cols := by change _ < columns _; rw [columns_eq]; omega
  rw [adviceAt, Poseidon2.zAt, dite_eq_left fit]
  change (block t.program.val).env t.x (write t) (1 + 4 + (4 + j.val)) = _
  rw [show (4 + j.val) = (⟨4 + j.val, by change 4 + j.val < 4 + (t.program.val.advice + t.program.val.gates.length); omega⟩ : Fin (4 + (block t.program.val).k)).val from rfl,
    Block.env_witness, write_advice]

theorem readTrace_encode (t : Trace) : readTrace (encode t) = some t := by
  simp only [readTrace, show (encode t).shape = shape t.program from rfl,
    show (encode t).instanceWords = packPublic (t.x,t.y) from rfl,
    readShape_shape, readPublic_packPublic, Option.bind_eq_bind, Option.bind_some, adviceAt_encode]
  rfl

def witnessAt (p : Program) (z : Fin (columns p) → F) : Witness p :=
  fun j => Poseidon2.zAt z (1 + 4 + j.val)

def inputAt (p : Program) (z : Fin (columns p) → F) : State :=
  fun j => Poseidon2.zAt z (1 + j.val)

theorem assignment_env (p : Program) (z : Fin (columns p) → F) (one : Poseidon2.zAt z 0 = 1) :
    Poseidon2.zAt z = (block p).env (inputAt p z) (witnessAt p z) := by
  apply Block.env_eq _ _ _ one (fun _ => rfl) (fun _ => rfl)
  intro i hi
  exact dite_eq_right (Nat.not_lt.mpr hi)

theorem projections (p : Source) (z : Fin (columns p.val) → F) (xy : Public)
    (link : packPublic xy = (system p.val).pubOf z) :
    inputAt p.val z = xy.1 ∧ (block p.val).step xy.1 (witnessAt p.val z) = xy.2 := by
  constructor
  · funext j
    have := congrFun link (Fin.castAdd 4 j)
    rw [packPublic, Fin.append_left] at this
    simpa only [inputAt, FqCCS.pubOf, Poseidon2.zAt, Fin.val_castAdd, Nat.add_comm 1] using this.symm
  · funext j
    have := congrFun link (Fin.natAdd 4 j)
    rw [packPublic, Fin.append_right] at this
    change Poseidon2.zAt z (1 + 4 + j.val) = xy.2 j
    change xy.2 j = Poseidon2.zAt z ((4 + j.val) + 1) at this
    rw [show 1 + 4 + j.val = 4 + j.val + 1 by omega]
    exact this.symm

theorem readTrace_valid (p : Source) (xy : Public) (e : Encoded)
    (hs : e.shape = shape p) (hi : e.instanceWords = packPublic xy) (valid : e.Valid) :
    ∃ t : Trace, readTrace e = some t ∧ t.program = p ∧ t.x = xy.1 ∧ t.y = xy.2 ∧
      t.program.val.eval t.x t.w = some (List.ofFn t.y) := by
  obtain ⟨s, inst, z⟩ := e
  dsimp only at hs hi
  subst s inst
  obtain ⟨one, sat, link⟩ := valid
  have room := (shape p).room
  have one' : Poseidon2.zAt z 0 = 1 := by simpa only [Poseidon2.zAt, dite_eq_left (show 0 < (shape p).cols by omega)] using one
  obtain ⟨hx, hy⟩ := projections p z xy link
  have blockValid := (system_valid p.val z one').mp sat
  rw [assignment_env _ _ one', hx] at blockValid
  have source := extract_sound p xy.1 (witnessAt p.val z) blockValid
  rw [hy] at source
  refine ⟨⟨p, xy.1, xy.2, extract p.val (witnessAt p.val z)⟩, ?_, rfl, rfl, rfl, source⟩
  simp only [readTrace, readShape_shape, readPublic_packPublic, Option.bind_eq_bind, Option.bind_some]
  rfl

theorem encoded_env (t : Trace) :
    Poseidon2.zAt (encode t).assignment = (block t.program.val).env t.x (write t) := by
  funext i
  by_cases hi : i < columns t.program.val
  · exact dite_eq_left hi
  · exact (dite_eq_right hi).trans ((block t.program.val).env_past t.x (write t) (Nat.le_of_not_gt hi)).symm

theorem encode_valid (t : Trace) :
    (encode t).Valid ↔ t.program.val.eval t.x t.w = some (List.ofFn t.y) := by
  constructor
  · intro valid
    obtain ⟨u, read, _, _, _, hu⟩ := readTrace_valid t.program (t.x,t.y) (encode t) rfl rfl valid
    rw [readTrace_encode] at read
    cases Option.some.inj read
    exact hu
  · intro ok
    obtain ⟨blockValid, step⟩ := write_complete t ok
    have one : Poseidon2.zAt (encode t).assignment 0 = 1 := by rw [encoded_env, Block.env_zero]
    refine ⟨(block t.program.val).env_zero t.x (write t), (system_valid t.program.val _ one).mpr ?_, ?_⟩
    · exact (congrArg (fun env => RowsHold env (block t.program.val).rows) (encoded_env t)).mpr blockValid
    · funext i
      refine Fin.addCases (m := 4) (n := 4) (fun j => ?_) (fun j => ?_) i
      · change packPublic (t.x,t.y) (Fin.castAdd 4 j) = Poseidon2.zAt (encode t).assignment (j.val + 1)
        rw [packPublic, Fin.append_left, encoded_env, Nat.add_comm, Block.env_state]
      · change packPublic (t.x,t.y) (Fin.natAdd 4 j) = Poseidon2.zAt (encode t).assignment (4 + j.val + 1)
        rw [packPublic, Fin.append_right, encoded_env, show 4 + j.val + 1 = 1 + 4 + j.val by omega]
        exact (congrFun step j).symm.trans ((block t.program.val).env_witness _ _ (Fin.castAdd _ j)).symm

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS
