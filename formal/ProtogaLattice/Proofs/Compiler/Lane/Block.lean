import ProtogaLattice.Spec.IVC.Compiler.Model

/-!
# Compiling straight-line arithmetic to a four-word v1 lane block

HyperNova Definition 12. Each source gate gets one private column and one row. Four more
rows copy the selected source wires to the public output state.
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.LaneBlockCompiler

open Circuit

def gateValue (g : Gate) (v : ℕ → F) : F := match g with
  | .constant a => a
  | .add i j => v i + v j
  | .mul i j => v i * v j

def ReadsBelow (g : Gate) (n : ℕ) : Prop := match g with
  | .constant _ => True
  | .add i j | .mul i j => i < n ∧ j < n

def Agrees (a : Array F) (v : ℕ → F) : Prop := ∀ i < a.size, a[i]? = some (v i)

theorem gate_eval {g : Gate} {a : Array F} {v : ℕ → F} (ha : Agrees a v)
    (h : ReadsBelow g a.size) : g.eval a = some (gateValue g v) := by
  cases g with
  | constant c => rfl
  | add i j => exact (by simp [Gate.eval, gateValue, ha i h.1, ha j h.2])
  | mul i j => exact (by simp [Gate.eval, gateValue, ha i h.1, ha j h.2])

theorem simulate (gs : List Gate) (a : Array F) (v : ℕ → F) (ha : Agrees a v)
    (reads : ∀ j : Fin gs.length, ReadsBelow gs[j] (a.size + j.val))
    (gates : ∀ j : Fin gs.length, gateValue gs[j] v = v (a.size + j.val)) :
    ∃ b, runGates a gs = some b ∧ b.size = a.size + gs.length ∧ Agrees b v := by
  induction gs generalizing a with
  | nil => exact ⟨a, rfl, rfl, ha⟩
  | cons g gs ih =>
    have head := gate_eval ha (reads ⟨0, by simp⟩)
    have value := gates ⟨0, by simp⟩
    change g.eval a = some (gateValue g v) at head
    change gateValue g v = v a.size at value
    let a' := a.push (v a.size)
    have len : a'.size = a.size + 1 := Array.size_push _
    have agree : Agrees a' v := by
      intro i hi
      rcases Nat.lt_succ_iff_lt_or_eq.mp (len ▸ hi) with lt | rfl
      · simpa only [a', Array.getElem?_push, ite_eq_right (Nat.ne_of_lt lt)] using ha _ lt
      · exact Array.getElem?_push_size
    have next (j : Fin gs.length) : a'.size + j.val = a.size + (j.val + 1) := by omega
    obtain ⟨b, hb, length, good⟩ := ih a' agree
      (fun j => by rw [next]; exact reads j.succ)
      (fun j => by rw [next]; exact gates j.succ)
    refine ⟨b, ?_, by simp at length ⊢; omega, good⟩
    simp only [runGates, List.foldlM_cons, head, value, Option.bind_some, Option.pure_def, Option.bind_eq_bind]
    exact hb

theorem inputs_size (p : Program) (x : State) (w : Fin p.advice → F) :
    (inputWires p x w).size = 4 + p.advice := by simp only [inputWires, List.size_toArray, List.length_append, List.length_ofFn]

theorem inputs_agree (p : Program) (x : State) (w : Fin p.advice → F) (v : ℕ → F)
    (hx : ∀ j : Fin 4, v j.val = x j)
    (hw : ∀ j : Fin p.advice, v (4 + j.val) = w j) : Agrees (inputWires p x w) v := by
  intro i hi
  rw [inputs_size] at hi
  by_cases h : i < 4
  · rw [hx ⟨i,h⟩]
    unfold inputWires
    rw [List.getElem?_toArray, List.getElem?_append_left (by simpa only [List.length_ofFn] using h),
      List.getElem?_ofFn, dite_eq_left h]
  · have eq : i = 4 + (i - 4) := by omega
    have lt : i - 4 < p.advice := by omega
    rw [show v i = w ⟨i - 4, lt⟩ by simpa only [← eq] using hw ⟨i-4,lt⟩]
    unfold inputWires
    rw [List.getElem?_toArray, List.getElem?_append_right (by simpa only [List.length_ofFn] using Nat.le_of_not_gt h),
      List.length_ofFn, List.getElem?_ofFn, dite_eq_left lt]

def EvaluatesGates (p : Program) (v : ℕ → F) : Prop :=
  ∀ j : Fin p.gates.length, gateValue p.gates[j] v = v (4 + p.advice + j.val)

theorem execute (p : Source) (x : State) (w : Fin p.val.advice → F) (v : ℕ → F)
    (hx : ∀ j : Fin 4, v j.val = x j)
    (hw : ∀ j : Fin p.val.advice, v (4 + j.val) = w j) (hg : EvaluatesGates p.val v) :
    ∃ b, runGates (inputWires p.val x w) p.val.gates = some b ∧ b.size = 4 + p.val.advice + p.val.gates.length ∧
      Agrees b v ∧ p.val.eval x w = some (List.ofFn (fun j => v (p.val.outputs j))) := by
  obtain ⟨b, hb, hsize, agree⟩ := simulate p.val.gates _ v (inputs_agree _ x w v hx hw)
    (fun j => by rw [inputs_size]; exact p.property.1 j)
    (fun j => by rw [inputs_size]; exact hg j)
  rw [inputs_size] at hsize
  refine ⟨b, hb, hsize, agree, ?_⟩
  change (do let b ← runGates (inputWires p.val x w) p.val.gates; (List.ofFn p.val.outputs).mapM fun i => b[i]?) = _
  rw [hb]
  change (List.ofFn p.val.outputs).mapM (fun i => b[i]?) = some _
  have get (j : Fin 4) := agree (p.val.outputs j) (hsize ▸ p.property.2 j)
  change List.mapM (fun i => b[i]?) [p.val.outputs 0,p.val.outputs 1,p.val.outputs 2,p.val.outputs 3] =
    some [v (p.val.outputs 0), v (p.val.outputs 1), v (p.val.outputs 2), v (p.val.outputs 3)]
  simp only [List.mapM_cons, List.mapM_nil, get, Option.pure_def, Option.bind_some, Option.bind_eq_bind]

theorem gate_agrees {g : Gate} {n : ℕ} {v t : ℕ → F} (h : ReadsBelow g n)
    (eq : ∀ i < n, v i = t i) : gateValue g v = gateValue g t := by
  cases g with
  | constant _ => rfl
  | add a b => exact congrArg₂ (· + ·) (eq _ h.1) (eq _ h.2)
  | mul a b => exact congrArg₂ (· * ·) (eq _ h.1) (eq _ h.2)

def sourceValue (p : Program) (x : State) (w : Fin p.advice → F) (i : ℕ) : F :=
  if hx : i < 4 then x ⟨i, hx⟩ else
  if hw : i < 4 + p.advice then w ⟨i - 4, by omega⟩ else
  if hg : i - (4 + p.advice) < p.gates.length then
    gateValue p.gates[i - (4 + p.advice)] (fun j =>
      if h : j < i then sourceValue p x w j else 0)
  else 0
termination_by i

theorem source_gates (p : Source) (x : State) (w : Fin p.val.advice → F) :
    EvaluatesGates p.val (sourceValue p.val x w) := by
  intro j
  conv_rhs => rw [sourceValue]
  have sub : 4 + p.val.advice + j.val - (4 + p.val.advice) = j.val := by omega
  simp only [dite_eq_right (show ¬ 4 + p.val.advice + j.val < 4 by omega),
    dite_eq_right (show ¬ 4 + p.val.advice + j.val < 4 + p.val.advice by omega), sub, dite_eq_left j.isLt]
  apply gate_agrees (p.property.1 j)
  intro i hi
  simp only [hi, dite_true]

def column (i : ℕ) : ℕ := if i < 4 then 1 + i else 1 + 4 + i

def gateRow (base j : ℕ) (g : Gate) : Row Params.v1Modulus :=
  let wire := fun i => Lin.var (column i)
  let result := wire (base + j)
  match g with
  | .constant c => Row.output (Lin.ofConst c) result
  | .add a b => Row.output (wire a + wire b) result
  | .mul a b => Row.product (wire a) (wire b) result

def outputRow (p : Program) (j : Fin 4) : Row Params.v1Modulus :=
  Row.output (Lin.var (column (p.outputs j))) (Lin.var (1 + 4 + j.val))

def block (p : Program) : Block Params.v1Modulus 4 :=
  ⟨p.advice + p.gates.length,
    (List.ofFn fun j : Fin p.gates.length => gateRow (4 + p.advice) j.val p.gates[j]) ++
      List.ofFn (outputRow p)⟩

abbrev Witness (p : Program) := Fin (4 + (block p).k) → F

def wire (p : Program) (x : State) (w : Witness p) (i : ℕ) : F :=
  (block p).env x w (column i)

theorem wire_input (p : Program) (x : State) (w : Witness p) (j : Fin 4) :
    wire p x w j.val = x j := by
  simp only [wire, column, ite_eq_left j.isLt, Block.env_state]

theorem wire_private (p : Program) (x : State) (w : Witness p) (j : Fin (4 + (block p).k))
    (hj : 4 ≤ j.val) : wire p x w j.val = w j := by
  simp only [wire, column, ite_eq_right (Nat.not_lt.mpr hj), Block.env_witness]

theorem gateRow_holds (env : Env Params.v1Modulus) (base j : ℕ) (g : Gate) :
    (gateRow base j g).Holds env ↔
      gateValue g (fun i => env (column i)) = env (column (base + j)) := by
  cases g <;> simp [gateRow, gateValue, Row.output_holds, Row.product_holds]

theorem block_valid (p : Program) (x : State) (w : Witness p) :
    (block p).valid x w ↔ EvaluatesGates p (wire p x w) ∧
      ∀ j, wire p x w (p.outputs j) = (block p).step x w j := by
  change RowsHold _ (_ ++ _) ↔ _
  rw [rowsHold_append]
  have gates (j : Fin p.gates.length) := gateRow_holds ((block p).env x w) (4 + p.advice) j.val p.gates[j]
  have outputs (j : Fin 4) : (outputRow p j).Holds ((block p).env x w) ↔
      wire p x w (p.outputs j) = (block p).step x w j := by
    rw [outputRow, Row.output_holds, Lin.eval_var, Lin.eval_var,
      show 1 + 4 + j.val = 1 + 4 + (Fin.castAdd (block p).k j).val from rfl, Block.env_witness]
    rfl
  constructor
  · rintro ⟨h, hout⟩
    exact ⟨fun j => (gates j).mp (h _ (List.mem_ofFn.mpr ⟨j,rfl⟩)),
      fun j => (outputs j).mp (hout _ (List.mem_ofFn.mpr ⟨j,rfl⟩))⟩
  · rintro ⟨h,hout⟩
    constructor
    · intro r hr
      obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hr
      exact (gates j).mpr (h j)
    · intro r hr
      obtain ⟨j,rfl⟩ := List.mem_ofFn.mp hr
      exact (outputs j).mpr (hout j)

def extract (p : Program) (w : Witness p) (j : Fin p.advice) : F :=
  w ⟨4 + j.val, by change 4 + j.val < 4 + (p.advice + p.gates.length); omega⟩

theorem extract_sound (p : Source) (x : State) (w : Witness p.val) (valid : (block p.val).valid x w) :
    p.val.eval x (extract p.val w) = some (List.ofFn ((block p.val).step x w)) := by
  obtain ⟨gates, outputs⟩ := (block_valid p.val x w).mp valid
  obtain ⟨_, _, _, _, result⟩ := execute p x (extract p.val w) (wire p.val x w)
    (wire_input _ x w) (fun j => wire_private _ x w
      ⟨4 + j.val, by change 4 + j.val < 4 + (p.val.advice + p.val.gates.length); omega⟩
      (Nat.le_add_right 4 _)) gates
  rwa [funext outputs] at result

def write (t : Trace) : Witness t.program.val :=
  let p := t.program.val
  let wires := (runGates (inputWires p t.x t.w) p.gates).getD #[]
  fun j => if h : j.val < 4 then t.y ⟨j.val,h⟩ else wires[j.val]?.getD 0

theorem write_complete (t : Trace) (ok : t.program.val.eval t.x t.w = some (List.ofFn t.y)) :
    (block t.program.val).valid t.x (write t) ∧ (block t.program.val).step t.x (write t) = t.y := by
  let p := t.program.val
  let v := sourceValue p t.x t.w
  have hx (j : Fin 4) : v j.val = t.x j := by
    rw [show v j.val = sourceValue p t.x t.w j.val from rfl, sourceValue, dite_eq_left j.isLt]
  have hw (j : Fin p.advice) : v (4 + j.val) = t.w j := by
    rw [show v (4 + j.val) = sourceValue p t.x t.w (4 + j.val) from rfl, sourceValue,
      dite_eq_right (by omega), dite_eq_left (by omega)]
    congr 1
    apply Fin.ext
    change 4 + j.val - 4 = j.val
    omega
  have hg := source_gates t.program t.x t.w
  obtain ⟨b, runOk, size, agree, out⟩ := execute t.program t.x t.w v hx hw hg
  have oy : (fun j => v (p.outputs j)) = t.y := List.ofFn_inj.mp (Option.some.inj (out.symm.trans ok))
  have step : (block p).step t.x (write t) = t.y := by
    funext j
    change (if h : j.val < 4 then t.y ⟨j.val,h⟩ else _) = _
    exact dite_eq_left j.isLt
  have eq (i : ℕ) (hi : i < 4 + p.advice + p.gates.length) :
      wire p t.x (write t) i = v i := by
    by_cases h : i < 4
    · exact (wire_input p _ _ ⟨i,h⟩).trans (hx ⟨i,h⟩).symm
    · have idx : i < 4 + (block p).k := by change i < 4 + (p.advice + p.gates.length); omega
      rw [wire_private p t.x (write t) ⟨i,idx⟩ (Nat.le_of_not_gt h)]
      change (if hh : i < 4 then t.y ⟨i,hh⟩ else
        ((runGates (inputWires p t.x t.w) p.gates).getD #[])[i]?.getD 0) = _
      rw [dite_eq_right h, runOk]
      exact congrArg (fun o => o.getD 0) (agree i (size ▸ hi))
  refine ⟨(block_valid p t.x (write t)).mpr ⟨?_, ?_⟩, step⟩
  · intro j
    rw [eq _ (by omega)]
    apply Eq.trans _ (hg j)
    apply gate_agrees (t.program.property.1 j)
    intro i hi
    change i < 4 + p.advice + j.val at hi
    exact eq i (by omega)
  · intro j
    rw [eq _ (t.program.property.2 j), step]
    exact congrFun oy j

def compiler : BlockCompiler where
  compile p := block p.val
  write := write
  extract p _ := extract p.val

theorem compiler_correct : SourceToLaneBlock :=
  ⟨compiler, write_complete, extract_sound⟩

theorem block_rows (p : Program) : (block p).rows.length = p.gates.length + 4 := by
  simp only [block, List.length_append, List.length_ofFn]

end ProtogaLattice.Exec.IVC.CompilerModel.LaneBlockCompiler
