import ProtogaLattice.Implementation.CCS.Computation.Field
import ProtogaLattice.Implementation.Transcript.Hash.Poseidon2Rounds

/-!
# Poseidon2 as a CCS over `ℤ_q`

Decision records: `paper/decisions/DR-009-field-circuits-golden-vector.md` (item 3, the circuit),
DR-010 (item 1, a CCS over `F_q` with the constant in column `0`) and DR-014 (decision 9, the
permutation as a step from an input state to an output state). The permutation is
`Implementation.Transcript.Hash.Poseidon2`'s `permute`.

The assignment `z` has the constant `1` in column `0`, the input state's `w` elements in columns
`1, …, w`, the output state's in columns `w + 1, …, 2w`, then one column per S-box output, in round
order and lane order within a full round, from column `1 + 2w`. Every other quantity of the
permutation is linear in the input and S-box columns, so the circuit has one row per S-box,
`z_{1+2w+j} − L_j(z)^α`, where `L_j` is the linear form of S-box `j`'s input, round constant
included (column `0`), and then one row per output, `z_{1+w+i} − O_i(z)`, where `O_i` is output
`i`'s linear form.

* `externalG`, `internalG`: the linear layers over any scalar action, so the same code runs on
  field elements (`externalG_mul`, `internalG_mul`: they are `external` and `internal`) and on
  linear forms. A map that preserves `+`, `0` and the action commutes with them
  (`externalG_map`, `internalG_map`).
* `symRun P w M`: the permutation run on linear forms over `M` columns. Each S-box records its
  input form and returns the form of its own column. `traceRun P x`: the permutation run on `x`,
  recording each S-box's input (`traceRun_fst`: its state is `permute P x`).
* `circuit P w n M`: the CCS, of state width `w`. Row `r` reads `B_r(z) − A_r(z)^α`: matrix `0`
  holds the forms `A_r`, the S-box inputs (`formRows`), and matrix `1` the forms `B_r`
  (`lhsForms`), the S-box columns and then each output column minus its output form. On an output
  row `A_r = 0`, and `0^α = 0`.
* `honest P M x`: the assignment `1, x, permute P x`, then the S-box outputs of `traceRun P x`.

The proofs:

* `satC_circuit_iff`: the circuit holds exactly when every S-box column is the `α`-th power of its
  input form and every output column is its output form.
* `circuit_sound`: then the output state (`outOf`) is `permute P` of the input state (`inOf`).
* `circuit_complete`: the honest assignment satisfies the circuit, its input state is `x`, and its
  output state is `permute P x`.
* `row_lt_of_mem_circuit`, `length_honestList`: the circuit's cells lie on its first `#S + w` rows,
  and the honest assignment has `1 + 2w + #S` columns.
-/

namespace ProtogaLattice.Exec.Poseidon2

open Finset

variable {q : ℕ} [NeZero q]


/-! ## Linear forms over the columns -/

/-- A linear form over the `M` columns of an assignment, by its coefficients. -/
structure Form (q M : ℕ) where
  coeffs : Vector (Fin q) M

namespace Form

variable {M : ℕ}

instance : Add (Form q M) := ⟨fun f g => ⟨Vector.zipWith (· + ·) f.coeffs g.coeffs⟩⟩

instance : Zero (Form q M) := ⟨⟨Vector.replicate M 0⟩⟩

/-- `c f`. -/
def smul (c : Fin q) (f : Form q M) : Form q M :=
  ⟨f.coeffs.map (c * ·)⟩

/-- The form of column `c`: `z ↦ z_c`, and `0` past the last column. -/
def unit (M c : ℕ) : Form q M :=
  ⟨Vector.ofFn fun j => if j.val = c then 1 else 0⟩

/-- The constant `a`, on column `0`. -/
def const (M : ℕ) (a : Fin q) : Form q M :=
  smul a (unit M 0)

/-- The value of the form at `z`. -/
def eval (f : Form q M) (z : Fin M → Fin q) : Fin q :=
  ∑ c, f.coeffs[c] * z c

end Form

/-! ## The permutation on forms and on values -/


/-- The run on forms: the state's forms, the next free column, and the S-box inputs so far. -/
structure Sym (q M : ℕ) where
  forms : List (Form q M)
  next : ℕ
  inputs : List (Form q M)

section Runs

variable {M : ℕ}

/-- Round `r` on forms. Each S-box records its input form and returns its column's form. -/
def symRound (P : Params) (r : ℕ) (st : Sym q M) : Sym q M :=
  let g := sboxIn (fun f c => f + Form.const M c) P r st.forms
  ⟨layer Form.smul P r st.forms ((List.range g.length).map fun i => Form.unit M (st.next + i)),
    st.next + g.length, st.inputs ++ g⟩

/-- The run on forms before round `0`: `M_E` on the input state's columns `1, …, w`. The S-box
columns start after the output state's, at `1 + 2w`. -/
def sym0 (w M : ℕ) : Sym q M :=
  ⟨externalG Form.smul ((List.range w).map fun i => Form.unit M (1 + i)), 1 + w + w, []⟩

/-- The run on forms after `n` rounds. -/
def symAt (P : Params) (w M n : ℕ) : Sym q M :=
  (List.range n).foldl (fun st r => symRound P r st) (sym0 w M)

/-- The run on forms of a width-`w` state. -/
def symRun (P : Params) (w M : ℕ) : Sym q M :=
  symAt P w M (P.fullRounds + P.partialRounds)


end Runs

/-! ## The circuit -/

/-- The cells of row `j` holding the form `f`: its nonzero coefficients. -/
def formCells {n M : ℕ} (j : Fin n) (f : Form q M) : List (FqCell q n M) :=
  (List.finRange M).filterMap fun c => if f.coeffs[c] = 0 then none else some ⟨j, c, f.coeffs[c]⟩

/-- The cells of the forms `L` on rows `k, k + 1, …`: form `i` on row `k + i`, if it is below `n`. -/
def formRows {n M : ℕ} (k : ℕ) (L : List (Form q M)) : List (FqCell q n M) :=
  (L.zipIdx k).flatMap fun (f, j) => if h : j < n then formCells ⟨j, h⟩ f else []

/-- Matrix `1`'s forms, one per row: S-box `j`'s column `1 + 2w + j`, then output `i`'s column
`1 + w + i` minus its output form. -/
def lhsForms {M : ℕ} (w : ℕ) (st : Sym q M) : List (Form q M) :=
  (List.range st.inputs.length).map (fun j => Form.unit M (1 + w + w + j)) ++
    (List.range w).map fun i => Form.unit M (1 + w + i) + Form.smul (-1) (st.forms.getD i 0)

/-- Poseidon2 with parameters `P` as a step on a width-`w` state, a CCS with `n` rows and `M`
columns: row `j` is `z_{1+2w+j} − L_j(z)^α` for S-box `j`, and row `#S + i` is
`z_{1+w+i} − O_i(z)` for output `i`. -/
def circuit (P : Params) (w n M : ℕ) : FqCCS q n M 2 where
  mats := ![formRows 0 (symRun (q := q) P w M).inputs,
    formRows 0 (lhsForms w (symRun (q := q) P w M))]
  terms := [(1, [1]), (-1, List.replicate P.alpha 0)]
  w := w

/-- The honest assignment's columns: `1`, the input state `x`, its permutation, then the S-box
outputs. -/
def honestList (P : Params) (x : List (Fin q)) : List (Fin q) :=
  1 :: x ++ (traceRun P x).1 ++ (traceRun P x).2.map fun a => pow a P.alpha

/-- The honest assignment over `M` columns, zero past the S-box outputs. -/
def honest (P : Params) (M : ℕ) (x : List (Fin q)) : Fin M → Fin q :=
  fun c => (honestList P x).getD c 0

/-- Column `c` of `z`, and `0` past the last column. -/
def zAt {M : ℕ} (z : Fin M → Fin q) (c : ℕ) : Fin q :=
  if h : c < M then z ⟨c, h⟩ else 0

/-- The input state that `z` holds, columns `1, …, w`, as a list. -/
def inputsOf {M : ℕ} (w : ℕ) (z : Fin M → Fin q) : List (Fin q) :=
  (List.range w).map fun i => zAt z (1 + i)

/-! ## The linear layers on values and their maps -/

section Layers

theorem m4G_mul (l : List (Fin q)) : m4G (· * ·) l = m4 l := by
  rcases l with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _ | ⟨e, l⟩⟩⟩⟩⟩ <;> rfl

theorem sumG_eq (xs : List (Fin q)) : sumG xs = sum xs :=
  rfl

theorem externalG_mul (s : List (Fin q)) : externalG (· * ·) s = external s := by
  simp only [externalG, blocksG, sumsG, external, m4G_mul, sumG_eq]

theorem internalG_mul (d : List ℕ) (s : List (Fin q)) : internalG (· * ·) d s = internal d s :=
  rfl

variable {α β : Type*} [Add α] [Zero α] [Add β] [Zero β] {sm : Fin q → α → α}
  {sm' : Fin q → β → β} {e : α → β} (he0 : e 0 = 0) (hadd : ∀ a b, e (a + b) = e a + e b)
  (hsm : ∀ c a, e (sm c a) = sm' c (e a))

omit [Add α] [Add β] in
include he0 in
theorem getD_map_zero (l : List α) (i : ℕ) : (l.map e).getD i 0 = e (l.getD i 0) := by
  induction l generalizing i with
  | nil => simp [he0]
  | cons a l ih =>
    cases i with
    | zero => rfl
    | succ i =>
      simp only [List.map_cons, List.getD_cons_succ]
      exact ih i

omit [Zero α] [Zero β] in
include hadd in
theorem foldl_add_map (l : List α) (acc : α) :
    e (l.foldl (· + ·) acc) = (l.map e).foldl (· + ·) (e acc) := by
  induction l generalizing acc with
  | nil => rfl
  | cons a l ih => simp only [List.foldl_cons, List.map_cons, ih, hadd]

include he0 hadd in
theorem sumG_map (l : List α) : e (sumG l) = sumG (l.map e) := by
  rw [sumG, sumG, foldl_add_map hadd, he0]

omit [Zero α] [Zero β] in
include hadd hsm in
theorem m4G_map (l : List α) : (m4G sm l).map e = m4G sm' (l.map e) := by
  rcases l with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _ | ⟨f, l⟩⟩⟩⟩⟩ <;> simp [m4G, hadd, hsm]

include he0 hadd hsm in
omit he0 [Zero α] [Zero β] in
include hadd hsm in
theorem blocksG_map (s : List α) : blocksG sm' (s.map e) = (blocksG sm s).map (List.map e) := by
  rw [blocksG, blocksG, List.length_map, List.map_map]
  refine List.map_congr_left fun b _ => ?_
  rw [← List.map_drop, ← List.map_take, Function.comp_apply, m4G_map hadd hsm]

include he0 hadd in
theorem sumsG_map (blocks : List (List α)) :
    sumsG (blocks.map (List.map e)) = (sumsG blocks).map e := by
  rw [sumsG, sumsG, List.map_map]
  refine List.map_congr_left fun i _ => ?_
  rw [Function.comp_apply, sumG_map he0 hadd, List.map_map, List.map_map]
  congr 1
  refine List.map_congr_left fun blk _ => ?_
  simp only [Function.comp_apply, getD_map_zero he0]

include he0 hadd hsm in
theorem externalG_map (s : List α) : (externalG sm s).map e = externalG sm' (s.map e) := by
  simp only [externalG]
  rw [blocksG_map hadd hsm, sumsG_map he0 hadd, List.map_flatMap, List.flatMap_map]
  refine List.flatMap_congr fun blk _ => ?_
  simp only [List.map_map, Function.comp_def, hadd, getD_map_zero he0]

include he0 hadd hsm in
theorem internalG_map (d : List ℕ) (s : List α) :
    (internalG sm d s).map e = internalG sm' d (s.map e) := by
  simp only [internalG, List.map_map, Function.comp_def, hadd, hsm, List.length_map,
    getD_map_zero he0, sumG_map he0 hadd]

variable (sm sm')

theorem length_externalG (s : List α) : (externalG sm s).length = 4 * (s.length / 4) := by
  simp only [externalG, List.length_flatMap, List.length_map, List.length_range, blocksG,
    List.map_map, Function.comp_def, List.map_const', List.sum_replicate, smul_eq_mul,
    Nat.mul_comm]

theorem length_internalG (d : List ℕ) (s : List α) : (internalG sm d s).length = s.length := by
  simp [internalG]

omit [Add α] in
theorem length_sboxIn (addC : α → Fin q → α) (P : Params) (r : ℕ) (s : List α) :
    (sboxIn addC P r s).length = if isFull P r then s.length else 1 := by
  unfold sboxIn
  split <;> simp

theorem length_layer (P : Params) (r : ℕ) (s ys : List α) :
    (layer sm P r s ys).length = if isFull P r then 4 * (ys.length / 4) else s.length := by
  unfold layer
  split
  · exact length_externalG sm ys
  · simp [length_internalG]

variable {sm sm'}

omit [Add α] [Add β] in
include he0 in
theorem sboxIn_map {addC : α → Fin q → α} {addC' : β → Fin q → β}
    (hc : ∀ a c, e (addC a c) = addC' (e a) c) (P : Params) (r : ℕ) (s : List α) :
    (sboxIn addC P r s).map e = sboxIn addC' P r (s.map e) := by
  unfold sboxIn
  split
  · rw [List.map_map, List.length_map]
    refine List.map_congr_left fun i _ => ?_
    simp only [Function.comp_apply, hc, getD_map_zero he0]
  · simp only [List.map_cons, List.map_nil, hc, getD_map_zero he0]

include he0 hadd hsm in
theorem layer_map (P : Params) (r : ℕ) (s ys : List α) :
    (layer sm P r s ys).map e = layer sm' P r (s.map e) (ys.map e) := by
  unfold layer
  split
  · exact externalG_map he0 hadd hsm ys
  · rw [internalG_map he0 hadd hsm, List.map_map, List.length_map]
    congr 1
    refine List.map_congr_left fun i _ => ?_
    by_cases h : i = 0 <;> simp only [Function.comp_apply, h, ite_true, ite_false,
      getD_map_zero he0]

end Layers

/-! ## Forms evaluated -/

theorem pow_eq (x : Fin q) (n : ℕ) : pow x n = x ^ n := by
  induction n using Nat.strong_induction_on generalizing x with
  | _ n ih =>
    cases n with
    | zero => rw [pow, _root_.pow_zero]
    | succ n =>
      rw [pow, ih _ (Nat.div_lt_self (Nat.succ_pos n) (by decide)), ← _root_.pow_two, ← pow_mul]
      split
      · congr 1
        omega
      · rw [← pow_succ]
        congr 1
        omega

namespace Form

variable {M : ℕ} (z : Fin M → Fin q)

theorem eval_add (f g : Form q M) : (f + g).eval z = f.eval z + g.eval z := by
  simp only [eval, ← Finset.sum_add_distrib, ← add_mul]
  refine Finset.sum_congr rfl fun c _ => ?_
  show (Vector.zipWith (· + ·) f.coeffs g.coeffs)[c] * z c = _
  rw [Fin.getElem_fin, Vector.getElem_zipWith]
  rfl

theorem eval_zero : (0 : Form q M).eval z = 0 := by
  show ∑ c, (Vector.replicate M (0 : Fin q))[c] * z c = 0
  simp

theorem eval_smul (a : Fin q) (f : Form q M) : (smul a f).eval z = a * f.eval z := by
  simp only [eval, smul, Finset.mul_sum, Fin.getElem_fin, Vector.getElem_map, mul_assoc]

theorem eval_unit (c : ℕ) : (unit M c).eval z = zAt z c := by
  simp only [eval, unit, Fin.getElem_fin, Vector.getElem_ofFn, ite_mul, one_mul, zero_mul, zAt]
  split_ifs with h
  · rw [Finset.sum_eq_single ⟨c, h⟩ (fun j _ hj => ite_eq_right fun h' => hj (Fin.ext h')) (by simp)]
    simp
  · exact Finset.sum_eq_zero fun j _ => ite_eq_right fun (h' : j.val = c) => h (h' ▸ j.isLt)

theorem eval_const (a : Fin q) : (const M a).eval z = a * zAt z 0 := by
  rw [const, eval_smul, eval_unit]

end Form

/-! ## The run on forms follows the run on values -/

section Track

variable {M : ℕ} (P : Params) (w : ℕ) (z : Fin M → Fin q)

/-- The run on forms, evaluated at `z`, is the run on values `t`, and the next free column follows
the input and output states and the S-boxes so far. -/
def Tracks (st : Sym q M) (t : List (Fin q) × List (Fin q)) : Prop :=
  st.forms.map (·.eval z) = t.1 ∧ st.inputs.map (·.eval z) = t.2 ∧ st.next = 1 + w + w + t.2.length

theorem symAt_succ (n : ℕ) :
    symAt (q := q) P w M (n + 1) = symRound P n (symAt P w M n) := by
  simp only [symAt, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]

theorem traceAt_succ (x : List (Fin q)) (n : ℕ) :
    traceAt P x (n + 1) = traceRound P n (traceAt P x n) := by
  simp only [traceAt, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]

theorem symAt_inputs_append (n k : ℕ) :
    ∃ extra, (symAt (q := q) P w M (n + k)).inputs = (symAt P w M n).inputs ++ extra := by
  induction k with
  | zero => exact ⟨[], by simp⟩
  | succ k ih =>
    obtain ⟨extra, he⟩ := ih
    refine ⟨extra ++ sboxIn (fun f c => f + Form.const M c) P (n + k) (symAt P w M (n + k)).forms, ?_⟩
    rw [← Nat.add_assoc, symAt_succ]
    simp only [symRound, he, List.append_assoc]

theorem traceAt_snd_append (x : List (Fin q)) (n k : ℕ) :
    ∃ extra, (traceAt P x (n + k)).2 = (traceAt P x n).2 ++ extra := by
  induction k with
  | zero => exact ⟨[], by simp⟩
  | succ k ih =>
    obtain ⟨extra, he⟩ := ih
    refine ⟨extra ++ sboxIn (· + ·) P (n + k) (traceAt P x (n + k)).1, ?_⟩
    rw [← Nat.add_assoc, traceAt_succ]
    simp only [traceRound, he, List.append_assoc]

variable {P w z}

theorem tracks_zero : Tracks w z (sym0 w M) (external (inputsOf w z), []) := by
  refine ⟨?_, rfl, by simp [sym0]⟩
  rw [sym0, externalG_map (Form.eval_zero z) (Form.eval_add z) (Form.eval_smul z), List.map_map,
    ← externalG_mul]
  congr 1
  simp only [inputsOf, Function.comp_def, Form.eval_unit]

theorem sboxIn_eval (hz : zAt z 0 = 1) (r : ℕ) (fs : List (Form q M)) :
    (sboxIn (fun f c => f + Form.const M c) P r fs).map (·.eval z) =
      sboxIn (· + ·) P r (fs.map (·.eval z)) :=
  sboxIn_map (Form.eval_zero z) (fun f c => by rw [Form.eval_add, Form.eval_const, hz, mul_one])
    P r fs

theorem tracks_succ (hz : zAt z 0 = 1) (r : ℕ) {st : Sym q M} {t : List (Fin q) × List (Fin q)}
    (h : Tracks w z st t)
    (hout : ∀ i, i < (sboxIn (· + ·) P r t.1).length →
      zAt z (1 + w + w + t.2.length + i) = pow ((sboxIn (· + ·) P r t.1).getD i 0) P.alpha) :
    Tracks w z (symRound P r st) (traceRound P r t) := by
  obtain ⟨hf, hi, hn⟩ := h
  have hg := sboxIn_eval (P := P) hz r st.forms
  rw [hf] at hg
  have hlen : (sboxIn (fun f c => f + Form.const M c) P r st.forms).length =
      (sboxIn (· + ·) P r t.1).length := by rw [← hg, List.length_map]
  refine ⟨?_, ?_, ?_⟩
  · simp only [symRound, traceRound]
    rw [layer_map (Form.eval_zero z) (Form.eval_add z) (Form.eval_smul z), hf]
    congr 1
    apply List.ext_getElem (by simp [hlen])
    intro i h₁ _
    simp only [List.map_map, Function.comp_def, List.getElem_map, List.getElem_range,
      Form.eval_unit, hn]
    simp only [List.length_map, List.length_range] at h₁
    rw [hlen] at h₁
    rw [hout i h₁, List.getD_eq_getElem _ _ h₁]
  · simp only [symRound, traceRound, List.map_append, hi, hg]
  · simp only [symRound, traceRound, hn, hlen, List.length_append, Nat.add_assoc]

end Track

/-! ## Through every round -/

section Run

variable {M : ℕ} {P : Params} {w : ℕ} {z : Fin M → Fin q}

/-- If, whenever the run on forms tracks the run on values up to round `n`, round `n`'s S-box
columns hold its outputs, then it tracks it through round `R`. -/
theorem tracks_upto (hz : zAt z 0 = 1) {x : List (Fin q)} (hx : inputsOf w z = x) {R : ℕ}
    (hout : ∀ n, n < R → Tracks w z (symAt (q := q) P w M n) (traceAt P x n) →
      ∀ i, i < (sboxIn (· + ·) P n (traceAt P x n).1).length →
        zAt z (1 + w + w + (traceAt P x n).2.length + i) =
          pow ((sboxIn (· + ·) P n (traceAt P x n).1).getD i 0) P.alpha) :
    ∀ n, n ≤ R → Tracks w z (symAt (q := q) P w M n) (traceAt P x n)
  | 0, _ => by
    rw [← hx]
    exact tracks_zero
  | n + 1, h => by
    have ih := tracks_upto hz hx hout n (Nat.le_of_succ_le h)
    rw [symAt_succ, traceAt_succ]
    exact tracks_succ hz n ih (hout n h ih)

theorem getD_append_mid {α : Type*} (l g e : List α) {i : ℕ} (hi : i < g.length) (d : α) :
    (l ++ g ++ e).getD (l.length + i) d = g.getD i d := by
  rw [List.getD_eq_getElem _ _ (by simp; omega), List.getD_eq_getElem _ _ hi,
    List.getElem_append_left (by simp; omega), List.getElem_append_right (by omega)]
  simp

/-- Soundness of the run: if every S-box column holds the `α`-th power of its input form, the run
on forms tracks the run on values of `z`'s input state through every round. -/
theorem tracks_of_rows (hz : zAt z 0 = 1)
    (hrow : ∀ j, j < (symRun (q := q) P w M).inputs.length →
      zAt z (1 + w + w + j) = pow (((symRun (q := q) P w M).inputs.getD j 0).eval z) P.alpha) :
    Tracks w z (symRun (q := q) P w M) (traceRun P (inputsOf w z)) := by
  refine tracks_upto hz rfl (fun n hn ht i hi => ?_) _ le_rfl
  obtain ⟨extra, hex⟩ := symAt_inputs_append (q := q) (M := M) P w (n + 1)
    (P.fullRounds + P.partialRounds - (n + 1))
  rw [Nat.add_sub_cancel' hn, symAt_succ] at hex
  have hg := sboxIn_eval (P := P) hz n (symAt (q := q) P w M n).forms
  rw [ht.1] at hg
  have hlen : (symAt (q := q) P w M n).inputs.length = (traceAt P (inputsOf w z) n).2.length := by
    rw [← ht.2.1, List.length_map]
  have hgi : i < (sboxIn (fun f c => f + Form.const M c) P n (symAt (q := q) P w M n).forms).length := by
    rw [← List.length_map (f := (·.eval z)), hg]
    exact hi
  have hfin : (symRun (q := q) P w M).inputs.getD ((traceAt P (inputsOf w z) n).2.length + i) 0 =
      (sboxIn (fun f c => f + Form.const M c) P n (symAt (q := q) P w M n).forms).getD i 0 := by
    rw [symRun, hex, ← hlen]
    exact getD_append_mid _ _ _ hgi 0
  have hj : (traceAt P (inputsOf w z) n).2.length + i < (symRun (q := q) P w M).inputs.length := by
    rw [symRun, hex]
    simp only [symRound, List.length_append]
    omega
  rw [Nat.add_assoc, hrow _ hj, hfin,
    ← getD_map_zero (e := fun f : Form q M => f.eval z) (Form.eval_zero z), hg]

/-- Completeness of the run: if `z`'s input state is `x` and its S-box columns hold the S-box outputs
of the run on `x`, the run on forms tracks it. -/
theorem tracks_of_trace (hz : zAt z 0 = 1) {x : List (Fin q)} (hx : inputsOf w z = x)
    (hout : ∀ j, j < (traceRun P x).2.length →
      zAt z (1 + w + w + j) = pow ((traceRun P x).2.getD j 0) P.alpha) :
    Tracks w z (symRun (q := q) P w M) (traceRun P x) := by
  refine tracks_upto hz hx (fun n hn _ i hi => ?_) _ le_rfl
  obtain ⟨extra, hex⟩ := traceAt_snd_append (q := q) P x (n + 1)
    (P.fullRounds + P.partialRounds - (n + 1))
  rw [Nat.add_sub_cancel' hn, traceAt_succ] at hex
  have hj : (traceAt P x n).2.length + i < (traceRun P x).2.length := by
    rw [traceRun, hex]
    simp only [traceRound, List.length_append]
    omega
  rw [Nat.add_assoc, hout _ hj, traceRun, hex]
  simp only [traceRound]
  rw [getD_append_mid _ _ _ hi 0]

theorem traceRound_fst (r : ℕ) (t : List (Fin q) × List (Fin q)) :
    (traceRound P r t).1 = round P r t.1 := by
  simp only [traceRound, layer, sboxIn, round, isFull]
  by_cases h : r < P.fullRounds / 2 ∨ P.fullRounds / 2 + P.partialRounds ≤ r
  · simp only [h, ↓reduceIte]
    rw [List.map_map, externalG_mul]
    rfl
  · simp only [h, ↓reduceIte]
    rw [internalG_mul]
    simp

theorem traceRun_fst (x : List (Fin q)) : (traceRun P x).1 = permute P x := by
  have h : ∀ n, (traceAt P x n).1 = (List.range n).foldl (fun s r => round P r s) (external x) := by
    intro n
    induction n with
    | zero => rfl
    | succ n ih => rw [traceAt_succ, traceRound_fst, ih, List.range_succ, List.foldl_append]; rfl
  exact h _

end Run

/-! ## The circuit's rows -/

section Rows

variable {M n : ℕ} (P : Params) (w : ℕ) (z : Fin M → Fin q)

/-- The value of a list of cells on row `i`, as `mulVecC` computes it. -/
def rowSum (i : Fin n) (L : List (FqCell q n M)) : Fin q :=
  (L.filter fun c => c.row = i).foldr (fun c acc => c.val * z c.col + acc) 0

theorem foldr_add_acc (L : List (FqCell q n M)) (a : Fin q) :
    L.foldr (fun c acc => c.val * z c.col + acc) a =
      L.foldr (fun c acc => c.val * z c.col + acc) 0 + a := by
  induction L with
  | nil => simp
  | cons c L ih => rw [List.foldr_cons, List.foldr_cons, ih, add_assoc]

theorem rowSum_append (i : Fin n) (L L' : List (FqCell q n M)) :
    rowSum z i (L ++ L') = rowSum z i L + rowSum z i L' := by
  rw [rowSum, List.filter_append, List.foldr_append, foldr_add_acc, rowSum, rowSum]

theorem rowSum_formCells (i j : Fin n) (f : Form q M) :
    rowSum z i (formCells j f) = if j = i then f.eval z else 0 := by
  have hall : ∀ L : List (Fin M), ((L.filterMap fun c => if f.coeffs[c] = 0 then none
      else some (⟨j, c, f.coeffs[c]⟩ : FqCell q n M)).filter fun c => c.row = i) =
      if j = i then L.filterMap (fun c => if f.coeffs[c] = 0 then none
        else some (⟨j, c, f.coeffs[c]⟩ : FqCell q n M)) else [] := by
    intro L
    induction L with
    | nil => split <;> rfl
    | cons c L ih =>
      by_cases h0 : f.coeffs[c] = 0
      · simp only [List.filterMap_cons, h0, ite_true]
        exact ih
      · simp only [List.filterMap_cons, h0, ite_false, List.filter_cons, ih]
        by_cases hji : j = i <;> simp [hji]
  rw [rowSum, formCells, hall]
  split
  · have hsum : ∀ L : List (Fin M), (L.filterMap fun c => if f.coeffs[c] = 0 then none
        else some (⟨j, c, f.coeffs[c]⟩ : FqCell q n M)).foldr
          (fun c acc => c.val * z c.col + acc) 0 = (L.map fun c => f.coeffs[c] * z c).sum := by
      intro L
      induction L with
      | nil => rfl
      | cons c L ih =>
        by_cases h0 : f.coeffs[c] = 0
        · simp only [List.filterMap_cons, h0, ite_true, List.map_cons, List.sum_cons, ih, zero_mul,
            zero_add]
        · simp only [List.filterMap_cons, h0, ite_false, List.foldr_cons, List.map_cons,
            List.sum_cons, ih]
    rw [hsum, Form.eval, Fin.sum_univ_def]
  · rfl

theorem rowSum_formRows (i : Fin n) (L : List (Form q M)) (k : ℕ) :
    rowSum z i (formRows k L) = if k ≤ i.val then (L.getD (i.val - k) 0).eval z else 0 := by
  unfold formRows
  induction L generalizing k with
  | nil =>
    simp only [List.zipIdx_nil, List.flatMap_nil, List.getD_nil, Form.eval_zero]
    split <;> rfl
  | cons f L ih =>
    rw [List.zipIdx_cons, List.flatMap_cons, rowSum_append, ih]
    dsimp only
    by_cases hk : k = i.val
    · subst hk
      rw [dite_eq_left i.isLt, rowSum_formCells, ite_eq_left rfl, ite_eq_right (by omega), ite_eq_left le_rfl,
        Nat.sub_self, add_zero]
      rfl
    · have hcell : rowSum z i (if h : k < n then formCells ⟨k, h⟩ f else []) = 0 := by
        split
        · rw [rowSum_formCells, ite_eq_right fun h => hk (congrArg Fin.val h)]
        · rfl
      rw [hcell, zero_add]
      by_cases hle : k + 1 ≤ i.val
      · rw [ite_eq_left hle, ite_eq_left (by omega)]
        rw [show i.val - k = (i.val - (k + 1)) + 1 by omega, List.getD_cons_succ]
      · rw [ite_eq_right hle, ite_eq_right (by omega)]

theorem length_lhsForms (st : Sym q M) : (lhsForms w st).length = st.inputs.length + w := by
  simp [lhsForms]

theorem eval_lhsForms (st : Sym q M) (i : ℕ) :
    ((lhsForms w st).getD i 0).eval z =
      if i < st.inputs.length then zAt z (1 + w + w + i)
      else if i < st.inputs.length + w then
        zAt z (1 + w + (i - st.inputs.length)) - (st.forms.getD (i - st.inputs.length) 0).eval z
      else 0 := by
  unfold lhsForms
  split_ifs with h₁ h₂
  · rw [List.getD_append _ _ _ _ (by simpa using h₁), List.getD_eq_getElem _ _ (by simpa using h₁),
      List.getElem_map, List.getElem_range, Form.eval_unit]
  · rw [List.getD_append_right _ _ _ _ (by simp; omega), List.length_map, List.length_range,
      List.getD_eq_getElem _ _ (by simp; omega), List.getElem_map, List.getElem_range,
      Form.eval_add, Form.eval_smul, Form.eval_unit, neg_one_mul, sub_eq_add_neg]
  · rw [List.getD_append_right _ _ _ _ (by simp; omega), List.getD_eq_default _ _ (by simp; omega),
      Form.eval_zero]

theorem rowValC_circuit (i : Fin n) :
    (circuit P w n M).rowValC z i =
      (circuit P w n M).mulVecC 1 z i - (circuit P w n M).mulVecC 0 z i ^ P.alpha := by
  simp only [FqCCS.rowValC, circuit, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil,
    List.map_replicate, List.prod_replicate, List.sum_cons, List.sum_nil, one_mul, mul_one,
    add_zero, neg_one_mul, sub_eq_add_neg]

/-- The circuit holds exactly when every S-box column is the `α`-th power of its input form and
every output column is its output form. -/
theorem satC_circuit_iff (hα : 0 < P.alpha) (hn : (symRun (q := q) P w M).inputs.length + w ≤ n) :
    (circuit P w n M).satC z = true ↔
      (∀ j, j < (symRun (q := q) P w M).inputs.length →
        zAt z (1 + w + w + j) = (((symRun (q := q) P w M).inputs.getD j 0).eval z) ^ P.alpha) ∧
      ∀ i, i < w → zAt z (1 + w + i) = ((symRun (q := q) P w M).forms.getD i 0).eval z := by
  have hA : ∀ i : Fin n, (circuit P w n M).mulVecC 0 z i =
      ((symRun (q := q) P w M).inputs.getD i.val 0).eval z := fun i => by
    have h := rowSum_formRows z i (symRun (q := q) P w M).inputs 0
    rw [ite_eq_left (Nat.zero_le _), Nat.sub_zero] at h
    exact h
  have hB : ∀ i : Fin n, (circuit P w n M).mulVecC 1 z i =
      ((lhsForms w (symRun (q := q) P w M)).getD i.val 0).eval z := fun i => by
    have h := rowSum_formRows z i (lhsForms w (symRun (q := q) P w M)) 0
    rw [ite_eq_left (Nat.zero_le _), Nat.sub_zero] at h
    exact h
  have h0 : ∀ i, (symRun (q := q) P w M).inputs.length ≤ i →
      (((symRun (q := q) P w M).inputs.getD i 0).eval z) ^ P.alpha = 0 := fun i hi => by
    obtain ⟨k, hk⟩ : ∃ k, P.alpha = k + 1 := ⟨P.alpha - 1, by omega⟩
    rw [List.getD_eq_default _ _ hi, Form.eval_zero, hk, _root_.pow_succ, mul_zero]
  simp only [FqCCS.satC, List.all_eq_true, List.mem_finRange, true_implies, decide_eq_true_eq,
    rowValC_circuit, hA, hB, sub_eq_zero, eval_lhsForms]
  constructor
  · intro h
    refine ⟨fun j hj => ?_, fun i hi => ?_⟩
    · have := h ⟨j, by omega⟩
      dsimp only at this
      rwa [ite_eq_left hj] at this
    · have := h ⟨(symRun (q := q) P w M).inputs.length + i, by omega⟩
      dsimp only at this
      rwa [ite_eq_right (by omega), ite_eq_left (by omega), h0 _ (by omega), Nat.add_sub_cancel_left,
        sub_eq_zero] at this
  · rintro ⟨hs, ho⟩ i
    split_ifs with h₁ h₂
    · exact hs _ h₁
    · rw [h0 _ (by omega), sub_eq_zero]
      exact ho _ (by omega)
    · rw [h0 _ (by omega)]

theorem row_of_mem_formCells {j : Fin n} {f : Form q M} {c : FqCell q n M}
    (h : c ∈ formCells j f) : c.row = j := by
  obtain ⟨a, _, ha⟩ := List.mem_filterMap.mp h
  split at ha
  · exact absurd ha (by simp)
  · cases ha
    rfl

theorem row_mem_formRows : ∀ {k : ℕ} {L : List (Form q M)} {c : FqCell q n M},
    c ∈ formRows k L → k ≤ c.row.val ∧ c.row.val < k + L.length
  | _, [], _, h => by simp [formRows] at h
  | k, f :: L, c, h => by
    rw [formRows, List.zipIdx_cons, List.flatMap_cons, List.mem_append] at h
    rcases h with h | h
    · dsimp only at h
      split at h
      · rw [row_of_mem_formCells h]
        simp
      · simp at h
    · have := row_mem_formRows (k := k + 1) (L := L) h
      simp only [List.length_cons]
      omega

/-- The circuit's cells lie on its first `#S + w` rows: the S-boxes, then the outputs. -/
theorem row_lt_of_mem_circuit {l : Fin 2} {c : FqCell q n M} (h : c ∈ (circuit P w n M).mats l) :
    c.row.val < (symRun (q := q) P w M).inputs.length + w := by
  fin_cases l
  · have := (row_mem_formRows (k := 0) h).2
    omega
  · have := (row_mem_formRows (k := 0) h).2
    rw [length_lhsForms] at this
    omega

end Rows

/-! ## Sizes -/

section Sizes

variable {M : ℕ} (P : Params)

/-- The number of S-boxes in the first `n` rounds of a width-`w` state. -/
def sboxCount (w n : ℕ) : ℕ :=
  ((List.range n).map fun r => if isFull P r then w else 1).sum

theorem sboxCount_succ (w n : ℕ) :
    sboxCount P w (n + 1) = sboxCount P w n + if isFull P n then w else 1 := by
  simp [sboxCount, List.range_succ]

theorem length_traceAt {x : List (Fin q)} (h4 : 4 ∣ x.length) :
    ∀ n, (traceAt P x n).1.length = x.length ∧ (traceAt P x n).2.length = sboxCount P x.length n
  | 0 => ⟨by
      show (external x).length = x.length
      rw [← externalG_mul, length_externalG, Nat.mul_div_cancel' h4], rfl⟩
  | n + 1 => by
    obtain ⟨h1, h2⟩ := length_traceAt h4 n
    rw [traceAt_succ, sboxCount_succ]
    simp only [traceRound, length_layer, List.length_map, length_sboxIn, List.length_append, h1, h2]
    refine ⟨?_, trivial⟩
    split <;> simp [Nat.mul_div_cancel' h4]

theorem length_symAt {w : ℕ} (h4 : 4 ∣ w) :
    ∀ n, (symAt (q := q) P w M n).forms.length = w ∧
      (symAt (q := q) P w M n).inputs.length = sboxCount P w n
  | 0 => ⟨by
      show (externalG Form.smul _).length = w
      rw [length_externalG, List.length_map, List.length_range, Nat.mul_div_cancel' h4], rfl⟩
  | n + 1 => by
    obtain ⟨h1, h2⟩ := length_symAt h4 n
    rw [symAt_succ, sboxCount_succ]
    simp only [symRound, length_layer, List.length_map, List.length_range, length_sboxIn,
      List.length_append, h1, h2]
    refine ⟨?_, trivial⟩
    split <;> simp [Nat.mul_div_cancel' h4]

theorem length_permute {x : List (Fin q)} (h4 : 4 ∣ x.length) : (permute P x).length = x.length := by
  rw [← traceRun_fst, traceRun, (length_traceAt P h4 _).1]

theorem length_iterate_permute {x : List (Fin q)} (h4 : 4 ∣ x.length) :
    ∀ m, ((permute P)^[m] x).length = x.length
  | 0 => rfl
  | m + 1 => by
    rw [Function.iterate_succ_apply', length_permute P (by rw [length_iterate_permute h4 m]; exact h4),
      length_iterate_permute h4 m]

/-- The honest assignment has `1 + 2w + #S` columns: the constant, both states and the S-boxes. -/
theorem length_honestList {x : List (Fin q)} (h4 : 4 ∣ x.length) :
    (honestList P x).length =
      1 + x.length + x.length + sboxCount P x.length (P.fullRounds + P.partialRounds) := by
  simp only [honestList, List.length_append, List.length_cons, List.length_map, traceRun,
    (length_traceAt P h4 _).1, (length_traceAt P h4 _).2]
  omega

/-- DR-008's instance has `8 · 16 + 22 = 150` S-boxes. -/
theorem sboxCount_v1 : sboxCount v1 16 (v1.fullRounds + v1.partialRounds) = 150 := by
  decide

end Sizes

/-! ## Soundness and completeness -/

section Main

variable {M n : ℕ} {P : Params} {w : ℕ}

theorem circuit_w : (circuit (q := q) P w n M).w = w :=
  rfl

theorem inOf_circuit (z : Fin M → Fin q) (i : Fin (circuit (q := q) P w n M).w) :
    (circuit P w n M).inOf z i = zAt z (1 + i.val) := by
  simp only [FqCCS.inOf, FqCCS.pubOf, zAt, Fin.val_castAdd]
  by_cases h : 1 + i.val < M
  · rw [dite_eq_left (by omega), dite_eq_left h]
    exact congrArg z (Fin.ext (Nat.add_comm _ _))
  · rw [dite_eq_right (by omega), dite_eq_right h]

theorem outOf_circuit (z : Fin M → Fin q) (i : Fin (circuit (q := q) P w n M).w) :
    (circuit P w n M).outOf z i = zAt z (1 + w + i.val) := by
  have hw := circuit_w (q := q) (P := P) (w := w) (n := n) (M := M)
  simp only [FqCCS.outOf, FqCCS.pubOf, zAt, Fin.val_natAdd]
  by_cases h : 1 + w + i.val < M
  · rw [dite_eq_left (by omega), dite_eq_left h]
    exact congrArg z (Fin.ext (by simp only; omega))
  · rw [dite_eq_right (by omega), dite_eq_right h]

theorem ofFn_inOf (z : Fin M → Fin q) :
    List.ofFn ((circuit P w n M).inOf z) = inputsOf w z := by
  apply List.ext_getElem (by rw [List.length_ofFn, circuit_w]; simp [inputsOf])
  intro i _ _
  simp only [List.getElem_ofFn, inOf_circuit, inputsOf, List.getElem_map, List.getElem_range]

/-- Soundness: if `z` has the constant `1` in column `0` and satisfies the circuit, its output
state is `permute P` of its input state. -/
theorem circuit_sound (hα : 0 < P.alpha) (h4 : 4 ∣ w)
    (hn : (symRun (q := q) P w M).inputs.length + w ≤ n)
    {z : Fin M → Fin q} (hz : zAt z 0 = 1) (h : (circuit P w n M).satC z = true) :
    List.ofFn ((circuit P w n M).outOf z) = permute P (List.ofFn ((circuit P w n M).inOf z)) := by
  obtain ⟨hs, ho⟩ := (satC_circuit_iff P w z hα hn).mp h
  have ht := tracks_of_rows (P := P) hz fun j hj => by rw [hs j hj, pow_eq]
  have hlen : (symRun (q := q) P w M).forms.length = w := (length_symAt (M := M) P h4 _).1
  rw [ofFn_inOf, ← traceRun_fst, ← ht.1]
  apply List.ext_getElem (by rw [List.length_ofFn, circuit_w, List.length_map, hlen])
  intro i h₁ _
  rw [List.length_ofFn, circuit_w] at h₁
  rw [List.getElem_ofFn, outOf_circuit, List.getElem_map, ho i h₁,
    List.getD_eq_getElem _ _ (by omega)]

theorem zAt_honest (x : List (Fin q)) {c : ℕ} (hc : c < M) :
    zAt (honest P M x) c = (honestList P x).getD c 0 := by
  simp [zAt, hc, honest]

/-- Completeness: the honest assignment of `x` satisfies the circuit, its input state is `x`, and
its output state is `permute P x`. -/
theorem circuit_complete (hα : 0 < P.alpha) {x : List (Fin q)} (hx : x.length = w) (h4 : 4 ∣ w)
    (hn : (symRun (q := q) P w M).inputs.length + w ≤ n)
    (hM : 1 + w + w + (symRun (q := q) P w M).inputs.length ≤ M) :
    (circuit P w n M).satC (honest P M x) = true ∧
      List.ofFn ((circuit P w n M).inOf (honest P M x)) = x ∧
      List.ofFn ((circuit P w n M).outOf (honest P M x)) = permute P x := by
  have h4x : 4 ∣ x.length := hx ▸ h4
  have hR := length_traceAt P h4x (P.fullRounds + P.partialRounds)
  have hlen : (symRun (q := q) P w M).inputs.length = (traceRun P x).2.length := by
    rw [symRun, (length_symAt P h4 _).2, traceRun, hR.2, hx]
  have h1 : (traceRun P x).1.length = w := by rw [traceRun, hR.1, hx]
  have hz : zAt (honest P M x) 0 = 1 := by
    rw [zAt_honest _ (by omega)]
    rfl
  have hin : inputsOf w (honest P M x) = x := by
    apply List.ext_getElem (by simp [inputsOf, hx])
    intro i h₁ _
    simp only [inputsOf, List.length_map, List.length_range] at h₁
    simp only [inputsOf, List.getElem_map, List.getElem_range]
    rw [zAt_honest _ (by omega), honestList, List.getD_eq_getElem _ _ (by simp; omega),
      List.getElem_append_left (by simp; omega), List.getElem_append_left (by simp; omega)]
    simp [Nat.add_comm 1 i]
  have hst : ∀ i, i < w → zAt (honest P M x) (1 + w + i) = (traceRun P x).1.getD i 0 := by
    intro i hi
    rw [List.getD_eq_getElem (traceRun P x).1 0 (by omega), zAt_honest _ (by omega), honestList,
      List.getD_eq_getElem _ _ (by simp; omega), List.getElem_append_left (by simp; omega),
      List.getElem_append_right (by simp; omega)]
    simp only [List.length_cons, hx]
    congr 1
    omega
  have hout : ∀ j, j < (traceRun P x).2.length →
      zAt (honest P M x) (1 + w + w + j) = pow ((traceRun P x).2.getD j 0) P.alpha := by
    intro j hj
    rw [List.getD_eq_getElem (traceRun P x).2 0 hj, zAt_honest _ (by omega), honestList,
      List.getD_eq_getElem _ _ (by simp; omega), List.getElem_append_right (by simp; omega),
      List.getElem_map]
    simp only [List.length_append, List.length_cons, hx, h1]
    congr 2
    omega
  have ht := tracks_of_trace hz hin hout
  refine ⟨(satC_circuit_iff P w _ hα hn).mpr ⟨fun j hj => ?_, fun i hi => ?_⟩, ?_, ?_⟩
  · rw [hout j (hlen ▸ hj), pow_eq, ← ht.2.1,
      getD_map_zero (e := fun f : Form q M => f.eval (honest P M x)) (Form.eval_zero _)]
  · rw [hst i hi, ← ht.1,
      getD_map_zero (e := fun f : Form q M => f.eval (honest P M x)) (Form.eval_zero _)]
  · rw [ofFn_inOf, hin]
  · rw [← traceRun_fst]
    apply List.ext_getElem (by rw [List.length_ofFn, circuit_w, h1])
    intro i h₁ _
    rw [List.length_ofFn, circuit_w] at h₁
    rw [List.getElem_ofFn, outOf_circuit, hst i h₁, List.getD_eq_getElem _ _ (by omega)]

end Main

end ProtogaLattice.Exec.Poseidon2
