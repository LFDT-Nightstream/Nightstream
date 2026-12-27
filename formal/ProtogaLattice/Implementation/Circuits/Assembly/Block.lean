import ProtogaLattice.Implementation.Circuits.Rows.Rows

/-!
# An application as a block of rows

Decision record: `paper/decisions/DR-018-recursive-verifier.md`, Phase 9b. An application is a block
of rows `a · b + s⁷ = c` in `StepBuilder`'s column layout (`crates/protogalattice/src/circuit/ccs/builder.rs`), for a state
of `zw` field elements: local column `0` holds `1`, columns `1` to `zw` hold `z_i`, columns
`zw + 1` to `2zw` hold `z_{i+1}`, and the block's own `k` columns follow. `F'` runs no application:
the assembly puts a block's rows after `F'`'s, on `F'`'s input columns for `z_i` and `z_{i+1}`, and
on new columns past `F'`'s for its own.

* `Block`: its `k` and its rows. Its witness `ω` is `z_{i+1}` and then its own columns.
  `Block.step` reads `z_{i+1}` off it, and `Block.valid z ω` holds when every row holds at
  `Block.env z ω`, the local assignment `(1, z, ω)`, `0` past its last column.
* `Lin.place`, `Row.place`: a block's form on the assembly's columns: local column `0` as the
  constant, the columns past the block dropped, the others through a map of columns.
  `Block.rowsHold_place_iff`: the placed rows hold exactly when the block's hold at what the
  assembly holds on the columns its local ones map to.
* `Rests`, `restWitness`, `Block.rest`: a step that keeps the state, its witness, and the block
  with no own column whose rows hold exactly at one (`Block.rest_valid_iff`).
* `blockColumn`, `assemble`: where the assembly puts a block's local columns, and its rows: `F'`'s,
  then the block's placed. Rust's assembler builds the same CCS (DR-018, Phase 9b).
* `AppCircuit`: an application of `F` on states as a formal circuit, and `AppCircuit.block`, its
  rows from column `1 + 2zw` with each coordinate of `z_{i+1}` asserted equal to its result. The
  rows give `z_{i+1} = F z_i` (`AppCircuit.block_sound`), and the circuit's own fill is a valid
  witness (`AppCircuit.block_complete`).
-/

namespace ProtogaLattice.Exec.Circuit

variable {q zw : ℕ}

/-- An application as a block of rows `a · b + s⁷ = c` in `StepBuilder`'s layout, for a state of `zw`: local
column `0` holds `1`, `1, …, zw` hold `z_i`, `zw + 1, …, 2zw` hold `z_{i+1}`, and the `k` columns
from `1 + 2zw` are the block's own. -/
structure Block (q zw : ℕ) where
  k : ℕ
  rows : List (Row q)

namespace Block

variable (B : Block q zw)

/-- The local columns: the constant, `z_i`, `z_{i+1}` and the block's own. -/
def width : ℕ :=
  1 + zw + zw + B.k

/-- The next state: `z_{i+1}`, the witness's first `zw` values. -/
def step (_ : Fin zw → Fin q) (ω : Fin (zw + B.k) → Fin q) : Fin zw → Fin q :=
  fun j => ω (Fin.castAdd B.k j)

variable [NeZero q]

/-- The local assignment `(1, z, ω)`: `1` on column `0`, `z` from column `1`, `ω` from column
`1 + zw`, and `0` past them. -/
def env (z : Fin zw → Fin q) (ω : Fin (zw + B.k) → Fin q) : Env q := fun c =>
  if c = 0 then 1 else
  if h : c - 1 < zw then z ⟨c - 1, h⟩ else
  if h' : c - 1 - zw < zw + B.k then ω ⟨c - 1 - zw, h'⟩ else 0

/-- `ω` is a witness of a step from `z`: every row holds at the local assignment `(1, z, ω)`. -/
def valid (z : Fin zw → Fin q) (ω : Fin (zw + B.k) → Fin q) : Prop :=
  RowsHold (B.env z ω) B.rows

variable (z : Fin zw → Fin q) (ω : Fin (zw + B.k) → Fin q)

theorem env_zero : B.env z ω 0 = 1 := by
  simp [env]

theorem env_state (j : Fin zw) : B.env z ω (1 + j.val) = z j := by
  unfold env
  rw [ite_eq_right (show ¬1 + j.val = 0 by omega), dite_eq_left (show 1 + j.val - 1 < zw by omega)]
  congr 1
  ext
  simp only
  omega

theorem env_witness (j : Fin (zw + B.k)) : B.env z ω (1 + zw + j.val) = ω j := by
  unfold env
  rw [ite_eq_right (show ¬1 + zw + j.val = 0 by omega),
    dite_eq_right (show ¬1 + zw + j.val - 1 < zw by omega),
    dite_eq_left (show 1 + zw + j.val - 1 - zw < zw + B.k by omega)]
  congr 1
  ext
  simp only
  omega

theorem env_past {c : ℕ} (hc : B.width ≤ c) : B.env z ω c = 0 := by
  unfold env
  unfold width at hc
  rw [ite_eq_right (show ¬c = 0 by omega), dite_eq_right (show ¬c - 1 < zw by omega),
    dite_eq_right (show ¬c - 1 - zw < zw + B.k by omega)]

/-- The local assignment is its values on the constant, `z` and `ω`, and `0` past them: two
assignments that agree there are the local one. -/
theorem env_eq {E : Env q} (h0 : E 0 = 1) (hz : ∀ j : Fin zw, E (1 + j.val) = z j)
    (hω : ∀ j : Fin (zw + B.k), E (1 + zw + j.val) = ω j) (hp : ∀ c, B.width ≤ c → E c = 0) :
    E = B.env z ω := by
  funext c
  by_cases hc0 : c = 0
  · rw [hc0, h0, env_zero]
  by_cases hcz : c - 1 < zw
  · have h := hz ⟨c - 1, hcz⟩
    rw [show 1 + (c - 1) = c by omega] at h
    rw [h, ← B.env_state z ω ⟨c - 1, hcz⟩, show 1 + (c - 1) = c by omega]
  by_cases hcw : c - 1 - zw < zw + B.k
  · have h := hω ⟨c - 1 - zw, hcw⟩
    rw [show 1 + zw + (c - 1 - zw) = c by omega] at h
    rw [h, ← B.env_witness z ω ⟨c - 1 - zw, hcw⟩, show 1 + zw + (c - 1 - zw) = c by omega]
  · rw [hp c (by unfold width; omega), B.env_past z ω (by unfold width; omega)]

end Block

variable [NeZero q]

/-! ## A block on the assembly's columns -/

/-- A block's form on another assignment's columns: its terms on column `0` added to its constant,
its terms on columns `1, …, n − 1` moved to `col c`, and its terms from column `n` on dropped. -/
def Lin.place (n : ℕ) (col : ℕ → ℕ) (f : Lin q) : Lin q :=
  ⟨f.const + ((f.terms.filter fun t => t.1 = 0).map Prod.snd).sum,
    (f.terms.filter fun t => t.1 ≠ 0 ∧ t.1 < n).map fun t => (col t.1, t.2)⟩

/-- A block's row on another assignment's columns. -/
def Row.place (n : ℕ) (col : ℕ → ℕ) (r : Row q) : Row q :=
  ⟨r.a.place n col, r.b.place n col, r.c.place n col, r.s.place n col⟩

/-- What a placed form reads of `E`: `1` on column `0`, `E (col c)` below `n`, and `0` from `n`. -/
def placedEnv (n : ℕ) (col : ℕ → ℕ) (E : Env q) : Env q := fun c =>
  if c = 0 then 1 else if c < n then E (col c) else 0

theorem Lin.eval_place (n : ℕ) (col : ℕ → ℕ) (f : Lin q) (E : Env q) :
    (f.place n col).eval E = f.eval (placedEnv n col E) := by
  have key : ∀ L : List (ℕ × Fin q),
      ((L.filter fun t => t.1 = 0).map Prod.snd).sum +
        (((L.filter fun t => t.1 ≠ 0 ∧ t.1 < n).map fun t => (col t.1, t.2)).map
          fun t => t.2 * E t.1).sum =
      (L.map fun t => t.2 * placedEnv n col E t.1).sum := fun L => by
    induction L with
    | nil => simp
    | cons t L ih =>
      rw [List.map_cons, List.sum_cons, ← ih]
      by_cases h0 : t.1 = 0
      · simp [h0, placedEnv, add_assoc]
      · by_cases hn : t.1 < n
        · simp [h0, hn, placedEnv]
          rw [add_left_comm]
        · simp [h0, hn, placedEnv]
  simp only [Lin.eval, Lin.place]
  rw [add_assoc, key]

theorem rowsHold_place (n : ℕ) (col : ℕ → ℕ) (E : Env q) (rows : List (Row q)) :
    RowsHold E (rows.map (Row.place n col)) ↔ RowsHold (placedEnv n col E) rows := by
  simp only [RowsHold, List.mem_map, forall_exists_index, and_imp, forall_apply_eq_imp_iff₂]
  exact forall₂_congr fun r _ => Row.holds_congr (Lin.eval_place ..) (Lin.eval_place ..)
    (Lin.eval_place ..) (Lin.eval_place ..)

namespace Block

variable (B : Block q zw)

/-- Through `col`, the placed assignment is the local assignment of the `z` and `ω` that `E` holds
on the columns the block's map to. -/
theorem placedEnv_eq (col : ℕ → ℕ) (E : Env q) :
    placedEnv B.width col E = B.env (fun j => E (col (1 + j.val))) fun j => E (col (1 + zw + j.val)) := by
  have hw : B.width = 1 + zw + zw + B.k := rfl
  refine B.env_eq _ _ (by simp [placedEnv]) (fun j => ?_) (fun j => ?_) fun c hc => ?_
  · simp only [placedEnv]
    rw [ite_eq_right (show ¬1 + j.val = 0 by omega), ite_eq_left (show 1 + j.val < B.width by omega)]
  · simp only [placedEnv]
    rw [ite_eq_right (show ¬1 + zw + j.val = 0 by omega),
      ite_eq_left (show 1 + zw + j.val < B.width by omega)]
  · simp only [placedEnv]
    rw [ite_eq_right (show ¬c = 0 by omega), ite_eq_right (show ¬c < B.width by omega)]

/-- The block's rows placed through `col` hold at `E` exactly when the block's rows hold at the
`z` and `ω` that `E` holds on the columns the block's map to. -/
theorem rowsHold_place_iff (col : ℕ → ℕ) (E : Env q) :
    RowsHold E (B.rows.map (Row.place B.width col)) ↔
      B.valid (fun j => E (col (1 + j.val))) fun j => E (col (1 + zw + j.val)) := by
  rw [rowsHold_place, placedEnv_eq]
  rfl

end Block

/-! ## The rest block -/

/-- `ω` is a witness of a rest at `z`: its next state `z_{i+1}`, its first `zw` values, is `z`.
The values past them are free. -/
def Rests {k : ℕ} (z : Fin zw → Fin q) (ω : Fin (zw + k) → Fin q) : Prop :=
  ∀ j : Fin zw, ω (Fin.castAdd k j) = z j

/-- The witness of a rest at `z` among witnesses with `k` own columns: `z`, then `0`. -/
def restWitness (k : ℕ) (z : Fin zw → Fin q) : Fin (zw + k) → Fin q :=
  fun j => if h : j.val < zw then z ⟨j.val, h⟩ else 0

omit [NeZero q] in
/-- A block's step at a rest is the state it starts from. -/
theorem Block.step_of_rests (B : Block q zw) {z : Fin zw → Fin q} {ω : Fin (zw + B.k) → Fin q}
    (h : Rests z ω) : B.step z ω = z :=
  funext h

theorem rests_restWitness (k : ℕ) (z : Fin zw → Fin q) : Rests z (restWitness k z) := fun j => by
  rw [restWitness, dite_eq_left (show (Fin.castAdd k j).val < zw from j.isLt)]
  rfl

variable (q zw) in
/-- The rest block: no own column, and for each coordinate `j` the row
`0 · 0 = z_{i+1, j} − z_{i, j}`. -/
def Block.rest : Block q zw :=
  ⟨0, (List.finRange zw).map fun j => Row.output (Lin.var (1 + zw + j.val)) (Lin.var (1 + j.val))⟩

/-- The rest block's rows hold exactly at a rest. -/
theorem Block.rest_valid_iff (z : Fin zw → Fin q) (ω : Fin (zw + (Block.rest q zw).k) → Fin q) :
    (Block.rest q zw).valid z ω ↔ Rests z ω := by
  have hrow : ∀ j : Fin zw,
      (Row.output (Lin.var (1 + zw + j.val)) (Lin.var (1 + j.val))).Holds
          ((Block.rest q zw).env z ω) ↔
        ω (Fin.castAdd (Block.rest q zw).k j) = z j := fun j => by
    rw [Row.output_holds, Lin.eval_var, Lin.eval_var,
      show 1 + zw + j.val = 1 + zw + (Fin.castAdd (Block.rest q zw).k j).val from rfl,
      Block.env_witness, Block.env_state]
  refine ⟨fun h j => (hrow j).mp (h _ (List.mem_map.mpr ⟨j, List.mem_finRange j, rfl⟩)),
    fun h r hr => ?_⟩
  obtain ⟨j, -, rfl⟩ := List.mem_map.mp hr
  exact (hrow j).mpr (h j)

/-! ## The assembly -/

/-- Where the assembly puts a block's local column `c ≥ 1` among the circuit's columns: `z_i` and
`z_{i+1}` on the `2zw` columns from `zc`, and the block's own on the columns from `ac`. -/
def blockColumn (zw zc ac c : ℕ) : ℕ :=
  if c ≤ zw + zw then zc + (c - 1) else ac + (c - (1 + zw + zw))

theorem blockColumn_state {zw zc ac c : ℕ} (h : c ≤ zw + zw) :
    blockColumn zw zc ac c = zc + (c - 1) :=
  ite_eq_left h

theorem blockColumn_own {zw zc ac c : ℕ} (h : zw + zw < c) :
    blockColumn zw zc ac c = ac + (c - (1 + zw + zw)) :=
  ite_eq_right (by omega)

/-- The assembly's rows on the circuit's columns: `fRows`, then the block's rows placed by
`blockColumn`, with local column `0` as the constant. -/
def assemble (fRows : List (Row q)) (zc ac : ℕ) (B : Block q zw) : List (Row q) :=
  fRows ++ B.rows.map (Row.place B.width (blockColumn zw zc ac))

/-! ## A Lean circuit as a block -/

/-- An application written as a formal circuit of `F`: from forms of the state, forms of `F`'s
result, in `k` columns from any start. Its rows give `F` of the state's values, it needs nothing of
the assignment it starts from, and it assumes only that the state's forms read the columns before
it. -/
structure AppCircuit (q zw : ℕ) [NeZero q] (F : (Fin zw → Fin q) → Fin zw → Fin q) where
  circ : (Fin zw → Lin q) → FormalCircuit q (Fin zw → Lin q)
  k : ℕ
  width_eq : ∀ z n, width ((circ z).main.ops n) = k
  sound : ∀ z m env, (circ z).Spec m env →
    ∀ j, ((circ z).main.output m j).eval env = F (fun i => (z i).eval env) j
  noPre : ∀ z, (circ z).NoPre
  assumptions : ∀ z m, (∀ i, (z i).DependsBelow m) → (circ z).Assumptions m

namespace AppCircuit

variable {F : (Fin zw → Fin q) → Fin zw → Fin q} (A : AppCircuit q zw F)

/-- The circuit on `z_i`'s local columns. -/
def onState : FormalCircuit q (Fin zw → Lin q) :=
  A.circ fun j => Lin.var (1 + j.val)

/-- Its steps, from local column `1 + 2zw`. -/
def ops : List (Op q) :=
  A.onState.main.ops (1 + zw + zw)

/-- Coordinate `j` of `z_{i+1}` is the result's: `0 · 0 · 0 = z_{i+1, j} − F_j`, the row of an output
that `StepBuilder`'s `finish` writes. -/
def outRow (j : Fin zw) : Row q :=
  Row.output (Lin.var (1 + zw + j.val)) (A.onState.main.output (1 + zw + zw) j)

/-- The block: the circuit's columns as its own, its rows, then one row per coordinate of
`z_{i+1}`. -/
def block : Block q zw :=
  ⟨A.k, rows A.ops ++ (List.finRange zw).map A.outRow⟩

/-- The assignment the circuit's fill starts from: `1`, `z`, `F z` as `z_{i+1}`, then `0`. -/
def startEnv (z : Fin zw → Fin q) : Env q :=
  A.block.env z fun j => if h : j.val < zw then F z ⟨j.val, h⟩ else 0

/-- The circuit's own witness at `z`: `z_{i+1} = F z`, then the columns its fill writes. -/
def witness (z : Fin zw → Fin q) : Fin (zw + A.block.k) → Fin q :=
  fun j => fill A.ops (A.startEnv z) (1 + zw + j.val)

theorem onState_assumptions : A.onState.Assumptions (1 + zw + zw) :=
  A.assumptions _ _ fun i => Lin.dependsBelow_var (by omega)


/-- The circuit's result at an assignment that holds `z` on `z_i`'s local columns and meets the
circuit's meaning is `F z`. -/
theorem result_eq {env : Env q} (z : Fin zw → Fin q) (hz : ∀ j : Fin zw, env (1 + j.val) = z j)
    (h : RowsHold env (rows A.ops)) (j : Fin zw) :
    (A.onState.main.output (1 + zw + zw) j).eval env = F z j := by
  rw [show A.onState = A.circ fun j => Lin.var (1 + j.val) from rfl,
    A.sound _ _ _ (A.onState.sound _ _ A.onState_assumptions h) j]
  congr 1
  funext i
  rw [Lin.eval_var, hz i]

/-- The block's rows give `z_{i+1} = F z_i`. -/
theorem block_sound (z : Fin zw → Fin q) (ω : Fin (zw + A.block.k) → Fin q)
    (h : A.block.valid z ω) : A.block.step z ω = F z := by
  have hrows : RowsHold (A.block.env z ω) (rows A.ops ++ (List.finRange zw).map A.outRow) := h
  rw [rowsHold_append] at hrows
  funext j
  have hj := hrows.2 _ (List.mem_map.mpr ⟨j, List.mem_finRange j, rfl⟩)
  rw [outRow, Row.output_holds, Lin.eval_var, A.result_eq z (A.block.env_state z ω) hrows.1 j,
    show 1 + zw + j.val = 1 + zw + (Fin.castAdd A.block.k j).val from rfl,
    A.block.env_witness z ω] at hj
  exact hj

/-- The circuit's own fill is a valid witness at `z`, with `z_{i+1} = F z`. -/
theorem block_complete (z : Fin zw → Fin q) :
    A.block.valid z (A.witness z) ∧ A.block.step z (A.witness z) = F z := by
  have hc := A.onState.complete _ (A.startEnv z) A.onState_assumptions (A.noPre _ _ _)
  have hw : A.block.width = 1 + zw + zw + A.k := rfl
  have hout : ∀ c, c < 1 + zw + zw ∨ 1 + zw + zw + A.k ≤ c →
      fill A.ops (A.startEnv z) c = A.startEnv z c := fun c hc' => hc.1 c (by
    rw [show width (A.onState.main.ops (1 + zw + zw)) = A.k from A.width_eq _ _]
    exact hc')
  have hstart : ∀ j : Fin zw, fill A.ops (A.startEnv z) (1 + zw + j.val) = F z j := fun j => by
    rw [hout _ (Or.inl (by omega)), startEnv,
      show 1 + zw + j.val = 1 + zw + (Fin.castAdd A.block.k j).val from rfl, Block.env_witness]
    rw [dite_eq_left (show (Fin.castAdd A.block.k j).val < zw from j.isLt)]
    rfl
  have hfill : fill A.ops (A.startEnv z) = A.block.env z (A.witness z) := by
    refine A.block.env_eq _ _ ?_ (fun j => ?_) (fun j => rfl) fun c hc' => ?_
    · rw [hout 0 (Or.inl (by omega)), startEnv, Block.env_zero]
    · rw [hout _ (Or.inl (by omega)), startEnv, Block.env_state]
    · rw [hout c (Or.inr (by omega)), startEnv, Block.env_past _ _ _ hc']
  have hstep : A.block.step z (A.witness z) = F z := funext hstart
  refine ⟨?_, hstep⟩
  show RowsHold (A.block.env z (A.witness z)) (rows A.ops ++ (List.finRange zw).map A.outRow)
  rw [← hfill, rowsHold_append]
  refine ⟨hc.2, fun r hr => ?_⟩
  obtain ⟨j, -, rfl⟩ := List.mem_map.mp hr
  have hz : ∀ i : Fin zw, fill A.ops (A.startEnv z) (1 + i.val) = z i := fun i => by
    rw [hfill, Block.env_state]
  rw [outRow, Row.output_holds, Lin.eval_var, A.result_eq z hz hc.2 j, hstart j]

end AppCircuit

end ProtogaLattice.Exec.Circuit
