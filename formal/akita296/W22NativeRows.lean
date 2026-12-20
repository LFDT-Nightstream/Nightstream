import W22NativeRowsGate

namespace ProtogaLattice.Exec.Memory.Joint.NativeRows

open ProtogaLattice.Protocols.Memory

/-- Scratch index zero is the first allocation of this hash at 9 + count. Omitted entries are zero. -/
structure HashPlan where
  scratch : Array Expr
  rows : Array Combination

/-- Columns decode compact variables from native columns with input digest columns masked to zero.
Equations and hashes follow bundle order. A gate entry replaces the ordinary combination check
with two proofs of reference factor minus native factor, for a single unit-weight product row. -/
structure Plan where
  columns : Array Expr
  equations : Array Combination
  hashes : Array HashPlan
  gates : Array (Option Factors) := #[]

namespace Plan

variable (P : Plan) (B : Block) (b : Bundle)

def witnessWire (i : ℕ) : Expr := if 0 < i ∧ i < 5 then 0 else native i

def column (i : ℕ) : Expr := Expr.subst witnessWire (P.columns[i]?.getD 0)

def decode (ω : Fin (4 + B.k) → F) : Env :=
  fun i => (P.column i).eval (B.env (fun _ => 0) ω)

def readColumn (state : Bool) (i : ℕ) : Expr :=
  if state then P.columns[i]?.getD 0 else P.column i

def readEnv (z : Fin 4 → F) (ω : Fin (4 + B.k) → F) : Env :=
  fun i => (P.readColumn true i).eval (B.env z ω)

def wire (state : Bool) (hp : HashPlan) (i : ℕ) : Expr :=
  if i < 9 then native i else
  if i < 9 + b.count then P.readColumn state (i - 9) else hp.scratch[i - (9 + b.count)]?.getD 0

def checkHash (state : Bool) (rs : Array Row) (h : HashCheck) (hp : HashPlan) : Bool :=
  checkEach (fun r => checkEquation rs (residual (P.wire b state hp) r))
    (Circuit.rows ((b.hashCircuit h).main.ops (9 + b.count))) hp.rows.toList

def check (state : Bool := false) : Bool :=
  let rs := B.rows.toArray
  P.columns.size == b.count &&
    checkEach (fun e c => checkConstraint rs (Expr.subst (P.readColumn state) e) c.1 (P.gates[c.2]?.join))
      b.equations P.equations.toList.zipIdx &&
    checkEach (P.checkHash b state rs) b.hashes P.hashes.toList

variable {B b} {z : Fin 4 → F} {ω : Fin (4 + B.k) → F}

theorem column_eval (i : ℕ) :
    (P.column i).eval (B.env z ω) = P.decode B ω i := by
  unfold decode column
  rw [Expr.eval_subst, Expr.eval_subst]
  congr 1
  funext j
  by_cases hj : j = 0
  · simp [witnessWire, native, hj]
  by_cases low : j < 5
  · simp [witnessWire, low, Nat.pos_of_ne_zero hj]
  simp only [witnessWire, low, and_false, ↓reduceIte, native, hj, Expr.eval_var, Circuit.Block.env,
    dite_eq_right (show ¬j - 1 < 4 by omega)]

variable {state : Bool}

def values (B : Block) (state : Bool) (z : Fin 4 → F) (ω : Fin (4 + B.k) → F) : Env :=
  if state then P.readEnv B z ω else P.decode B ω

theorem readColumn_eval (i : ℕ) :
    (P.readColumn state i).eval (B.env z ω) = P.values B state z ω i := by
  cases state
  · exact P.column_eval i
  · rfl

theorem wireValues_eq (size : P.columns.size = b.count) (hp : HashPlan) :
    wireValues b.wire (fun i => (P.wire b state hp i).eval (B.env z ω)) = P.values B state z ω := by
  funext i
  unfold wireValues Bundle.wire
  by_cases hi : i < b.count
  · rw [ite_eq_left hi, Circuit.Lin.eval_var, wire, ite_eq_right (by omega), ite_eq_left (by omega),
      Nat.add_sub_cancel_left, readColumn_eval]
  · rw [ite_eq_right hi, Circuit.Lin.eval_zero]
    cases state <;> simp [values, readEnv, readColumn, decode, column, Array.getElem?_eq_none (show P.columns.size ≤ i by omega), Expr.subst]

theorem hash_sound (size : P.columns.size = b.count) (h : HashCheck) (hp : HashPlan)
    (targets : ∀ k, h.target k < 9 + b.count) (ok : P.checkHash b state B.rows.toArray h hp = true)
    (valid : B.valid z ω) (k : Fin 4) :
    (digest h.domain (h.words.map (Expr.eval (P.values B state z ω)))).getD k.val 0 =
      MemoryApp.startEnv z (B.step z ω)
        (List.ofFn fun j : Fin b.count => P.values B state z ω j.val) (h.target k) := by
  let v := fun i => (P.wire b state hp i).eval (B.env z ω)
  have rows : Circuit.RowsHold v (Circuit.rows ((b.hashCircuit h).main.ops (9 + b.count))) := by
    intro r mem
    obtain ⟨c, hc⟩ := checkEach_sound ok r mem
    rw [← residual_zero]
    exact checkEquation_sound (B.env_zero z ω) valid hc
  have assumptions := jointDigestCheck_assumptions b.wire h.domain h.words
    (fun j => .var (h.target j)) b.wire_below
    (fun j => Circuit.Lin.dependsBelow_var (targets j))
  have spec := (b.hashCircuit h).sound _ _ assumptions rows
  have eq := jointDigestCheck_sound b.wire h.domain h.words (fun j => .var (h.target j)) spec
  rw [P.wireValues_eq (state := state) size hp] at eq
  refine (congrFun eq k).trans ?_
  rw [Circuit.Lin.eval_var]
  unfold v wire
  by_cases bound : h.target k < 9
  case neg =>
    rw [ite_eq_right bound, ite_eq_left (targets k), readColumn_eval]
    let j := h.target k - 9
    have lt : j < b.count := by have := targets k; unfold j; omega
    have e : 9 + j = h.target k := by unfold j; omega
    change P.values B state z ω j = _
    conv => rhs; rw [← e, MemoryApp.startEnv_word, List.getD_eq_getElem _ _ (by simpa using lt),
      List.getElem_ofFn]
  rw [ite_eq_left bound]
  by_cases zero : h.target k = 0
  · rw [zero, native, ite_eq_left rfl, Expr.eval_one]
    rfl
  rw [native, ite_eq_right zero, Expr.eval_var]
  by_cases state : h.target k < 5
  · let j : Fin 4 := ⟨h.target k - 1, by omega⟩
    rw [show h.target k = 1 + j.val by unfold j; simp; omega, Circuit.Block.env_state,
      MemoryApp.startEnv_state]
  · let j : Fin 4 := ⟨h.target k - 5, by omega⟩
    rw [show h.target k = 5 + j.val by unfold j; simp; omega, MemoryApp.startEnv_next]
    exact B.env_witness z ω (Fin.castAdd B.k j)

theorem holdsAt (targets : ∀ h ∈ b.hashes, ∀ k, h.target k < 9 + b.count)
    (checked : P.check B b state = true) (valid : B.valid z ω) :
    b.Holds z (B.step z ω) (P.values B state z ω) := by
  simp only [check, Bool.and_eq_true, beq_iff_eq] at checked
  obtain ⟨⟨size, equations⟩, hashes⟩ := checked
  constructor
  · intro e mem
    obtain ⟨c, hc⟩ := checkEach_sound equations e mem
    have eq := checkConstraint_sound (B.env_zero z ω) valid hc
    rw [Expr.eval_subst] at eq
    simpa only [readColumn_eval] using eq
  · intro h mem
    obtain ⟨hp, hh⟩ := checkEach_sound hashes h mem
    exact P.hash_sound (state := state) size h hp (targets h mem) hh valid

theorem holds (targets : ∀ h ∈ b.hashes, ∀ k, h.target k < 9)
    (checked : P.check B b = true) (valid : B.valid z ω) :
    b.Holds z (B.step z ω) (P.decode B ω) :=
  P.holdsAt (state := false) (fun h mem k => (targets h mem k).trans_le (Nat.le_add_right _ _))
    checked valid

theorem sound {p : Geometry} {prog : Program} {rom : Rom p}
    (checked : P.check B (Layout.bundle p prog rom) = true) (valid : B.valid z ω) :
    (Layout.bundle p prog rom).Holds z (B.step z ω) (P.decode B ω) := by
  refine P.holds ?_ checked valid
  intro h mem k
  simp only [Layout.bundle, List.mem_cons, List.not_mem_nil, or_false] at mem
  rcases mem with rfl | rfl
  · change 1 + k.val < 9
    omega
  · change 5 + k.val < 9
    omega

end Plan

end ProtogaLattice.Exec.Memory.Joint.NativeRows
