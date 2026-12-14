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

def wire (hp : HashPlan) (i : ℕ) : Expr :=
  if i < 9 then native i else
  if i < 9 + b.count then P.column (i - 9) else hp.scratch[i - (9 + b.count)]?.getD 0

def checkHash (rs : Array Row) (h : HashCheck) (hp : HashPlan) : Bool :=
  checkEach (fun r => checkEquation rs (residual (P.wire b hp) r))
    (Circuit.rows ((b.hashCircuit h).main.ops (9 + b.count))) hp.rows.toList

def check : Bool :=
  let rs := B.rows.toArray
  P.columns.size == b.count &&
    checkEach (fun e c => checkConstraint rs (Expr.subst P.column e) c.1 (P.gates[c.2]?.join))
      b.equations P.equations.toList.zipIdx &&
    checkEach (P.checkHash b rs) b.hashes P.hashes.toList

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

theorem wireValues_eq (size : P.columns.size = b.count) (hp : HashPlan) :
    wireValues b.wire (fun i => (P.wire b hp i).eval (B.env z ω)) = P.decode B ω := by
  funext i
  unfold wireValues Bundle.wire
  by_cases hi : i < b.count
  · rw [ite_eq_left hi, Circuit.Lin.eval_var, wire, ite_eq_right (by omega), ite_eq_left (by omega),
      Nat.add_sub_cancel_left, column_eval]
  · rw [ite_eq_right hi, Circuit.Lin.eval_zero]
    simp [decode, column, Array.getElem?_eq_none (show P.columns.size ≤ i by omega), Expr.subst]

theorem hash_sound (size : P.columns.size = b.count) (h : HashCheck) (hp : HashPlan)
    (targets : ∀ k, h.target k < 9) (ok : P.checkHash b B.rows.toArray h hp = true)
    (valid : B.valid z ω) (k : Fin 4) :
    (digest h.domain (h.words.map (Expr.eval (P.decode B ω)))).getD k.val 0 =
      MemoryApp.startEnv z (B.step z ω)
        (List.ofFn fun j : Fin b.count => P.decode B ω j.val) (h.target k) := by
  let v := fun i => (P.wire b hp i).eval (B.env z ω)
  have rows : Circuit.RowsHold v (Circuit.rows ((b.hashCircuit h).main.ops (9 + b.count))) := by
    intro r mem
    obtain ⟨c, hc⟩ := checkEach_sound ok r mem
    rw [← residual_zero]
    exact checkEquation_sound (B.env_zero z ω) valid hc
  have assumptions := jointDigestCheck_assumptions b.wire h.domain h.words
    (fun j => .var (h.target j)) b.wire_below
    (fun j => Circuit.Lin.dependsBelow_var ((targets j).trans_le (Nat.le_add_right _ _)))
  have spec := (b.hashCircuit h).sound _ _ assumptions rows
  have eq := jointDigestCheck_sound b.wire h.domain h.words (fun j => .var (h.target j)) spec
  rw [P.wireValues_eq size hp] at eq
  refine (congrFun eq k).trans ?_
  rw [Circuit.Lin.eval_var]
  unfold v wire
  rw [ite_eq_left (targets k)]
  have bound := targets k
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

theorem holds (targets : ∀ h ∈ b.hashes, ∀ k, h.target k < 9)
    (checked : P.check B b = true) (valid : B.valid z ω) :
    b.Holds z (B.step z ω) (P.decode B ω) := by
  simp only [check, Bool.and_eq_true, beq_iff_eq] at checked
  obtain ⟨⟨size, equations⟩, hashes⟩ := checked
  constructor
  · intro e mem
    obtain ⟨c, hc⟩ := checkEach_sound equations e mem
    have eq := checkConstraint_sound (B.env_zero z ω) valid hc
    rw [Expr.eval_subst] at eq
    simpa only [column_eval] using eq
  · intro h mem
    obtain ⟨hp, hh⟩ := checkEach_sound hashes h mem
    exact P.hash_sound size h hp (targets h mem) hh valid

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
