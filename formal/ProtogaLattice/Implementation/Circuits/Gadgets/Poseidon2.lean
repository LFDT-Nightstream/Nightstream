import ProtogaLattice.Proofs.Circuits.Assembly.Bridge

/-!
# Poseidon2's permutation as a formal circuit over rows `a · b + s⁷ = c`

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, Phase 2, and
`paper/decisions/DR-019-cubic-rows.md`. The permutation re-proved in the circuit framework, in the
row of DR-018's `F'`. `Implementation.CCS.Computation.Poseidon2` has the same permutation in the degree-`α` shape, one row
per S-box, for the golden vector (DR-009). Both reuse its rounds over any additive type (`sboxIn`,
`layer`) and its run on values (`traceRun`).

* `sboxRow x k`: `x ↦ x⁷` on the form `x` in one row, `x⁷ = y`, with `y` in column `k`.
* `permRun P xs n`: the permutation on the input forms `xs`, from column `n`: each S-box records its
  input form and returns the form of its column. `permRows`: every S-box's row.
  `permValues`: the prover's values, from `traceRun` on the inputs' values.
* `perm P xs`: the program, one witness of one column per S-box, then the rows; its result is the
  output state's forms. `permCircuit P hα xs`: the formal circuit, for inputs that depend only on
  the columns below where it starts.

The proofs:

* `tracks_of_sbox`: if each S-box's column holds the seventh power of its input on the run on values, the
  run on forms evaluates to the run on values. The rows give that hypothesis (`sound`), and so does
  the prover's assignment (`complete`).
* `permCircuit`'s soundness: the rows imply that the output forms evaluate to `permute P` of the
  inputs. Its completeness: the prover's assignment makes every row hold and changes only its own
  `#S` columns.
-/

namespace ProtogaLattice.Exec.Circuit

open Poseidon2 Fin.CommRing

variable {q : ℕ} [NeZero q]

/-- `x ↦ x⁷` on the form `x`, with `x⁷` in column `k`. -/
def sboxRow (x : Lin q) (k : ℕ) : Row q :=
  Row.pow7 x (.var k)

/-- The run on forms: the state's forms, the next free column and the S-box inputs so far. -/
structure PermRun (q : ℕ) where
  forms : List (Lin q)
  next : ℕ
  inputs : List (Lin q)

/-- Round `r` on forms: each S-box records its input form and returns its column. The
round's forms are compacted, so a partial round's sums of all 16 forms stay one term per column. -/
def permRound (P : Poseidon2.Params) (r : ℕ) (st : PermRun q) : PermRun q :=
  let g := sboxIn (fun f c => f + Lin.ofConst c) P r st.forms
  ⟨(layer Lin.smul P r st.forms
      ((List.range g.length).map fun i => Lin.var (st.next + i))).map Lin.compact,
    st.next + g.length, st.inputs ++ g⟩

/-- The run on forms after `k` rounds, from the inputs `xs` and column `n`. -/
def permAt (P : Poseidon2.Params) (xs : List (Lin q)) (n k : ℕ) : PermRun q :=
  (List.range k).foldl (fun st r => permRound P r st) ⟨externalG Lin.smul xs, n, []⟩

/-- The run on forms through every round. -/
def permRun (P : Poseidon2.Params) (xs : List (Lin q)) (n : ℕ) : PermRun q :=
  permAt P xs n (P.fullRounds + P.partialRounds)

/-- Every S-box's row, S-box `j` at column `n + j`. -/
def permRows (P : Poseidon2.Params) (xs : List (Lin q)) (n : ℕ) : List (Row q) :=
  let st := permRun P xs n
  (List.range st.inputs.length).map fun j => sboxRow (st.inputs.getD j 0) (n + j)

/-- The prover's values: column `i` from `n` is S-box `i`'s seventh power, from the run on the inputs'
values. -/
def permValues (P : Poseidon2.Params) (xs : List (Lin q)) (env : Env q) (i : ℕ) : Fin q :=
  (traceRun P (xs.map (·.eval env))).2.getD i 0 ^ 7

/-- The permutation as a program: the prover's `#S` columns, then the rows. -/
def perm (P : Poseidon2.Params) (xs : List (Lin q)) : Program q (List (Lin q)) := fun n =>
  let st := permRun P xs n
  (st.forms, st.next, .witness n st.inputs.length (.perm P xs) :: (permRows P xs n).map .row)

/-! ## The run on forms follows the run on values -/

section Track

variable (P : Poseidon2.Params) (xs : List (Lin q)) (n : ℕ) (env : Env q)

/-- The run on forms, at `env`, is the run on values `t`, and its next free column follows the S-boxes
so far. -/
def PTracks (st : PermRun q) (t : List (Fin q) × List (Fin q)) : Prop :=
  st.forms.map (·.eval env) = t.1 ∧ st.inputs.map (·.eval env) = t.2 ∧ st.next = n + t.2.length

theorem permAt_succ (k : ℕ) : permAt (q := q) P xs n (k + 1) = permRound P k (permAt P xs n k) := by
  simp only [permAt, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]

theorem permAt_inputs_append (k m : ℕ) :
    ∃ extra, (permAt (q := q) P xs n (k + m)).inputs = (permAt P xs n k).inputs ++ extra := by
  induction m with
  | zero => exact ⟨[], by simp⟩
  | succ m ih =>
    obtain ⟨extra, he⟩ := ih
    refine ⟨extra ++ sboxIn (fun f c => f + Lin.ofConst c) P (k + m) (permAt P xs n (k + m)).forms, ?_⟩
    rw [← Nat.add_assoc, permAt_succ]
    simp only [permRound, he, List.append_assoc]

variable {P xs n env}

theorem sboxIn_eval (r : ℕ) (fs : List (Lin q)) :
    (sboxIn (fun f c => f + Lin.ofConst c) P r fs).map (·.eval env) =
      sboxIn (· + ·) P r (fs.map (·.eval env)) :=
  sboxIn_map (e := fun f : Lin q => f.eval env) (Lin.eval_zero env)
    (fun f c => by rw [Lin.eval_add, Lin.eval_ofConst]) P r fs

theorem ptracks_zero : PTracks n env ⟨externalG Lin.smul xs, n, []⟩ (external (xs.map (·.eval env)), []) := by
  refine ⟨?_, rfl, by simp⟩
  show (externalG Lin.smul xs).map (·.eval env) = external (xs.map (·.eval env))
  rw [externalG_map (e := fun f : Lin q => f.eval env) (sm' := (· * ·)) (Lin.eval_zero env)
    (Lin.eval_add env) (Lin.eval_smul env), externalG_mul]

theorem ptracks_succ (hα : P.alpha = 7) (r : ℕ) {st : PermRun q} {t : List (Fin q) × List (Fin q)}
    (h : PTracks n env st t)
    (hout : ∀ i, i < (sboxIn (· + ·) P r t.1).length →
      env (n + t.2.length + i) = ((sboxIn (· + ·) P r t.1).getD i 0) ^ 7) :
    PTracks n env (permRound P r st) (traceRound P r t) := by
  obtain ⟨hf, hi, hn⟩ := h
  have hg := sboxIn_eval (env := env) (P := P) r st.forms
  rw [hf] at hg
  have hlen : (sboxIn (fun f c => f + Lin.ofConst c) P r st.forms).length =
      (sboxIn (· + ·) P r t.1).length := by rw [← hg, List.length_map]
  refine ⟨?_, ?_, ?_⟩
  · simp only [permRound, traceRound]
    rw [Lin.map_eval_compact, layer_map (e := fun f : Lin q => f.eval env) (sm' := (· * ·))
      (Lin.eval_zero env) (Lin.eval_add env) (Lin.eval_smul env), hf]
    congr 1
    apply List.ext_getElem (by simp [hlen])
    intro i h₁ _
    simp only [List.map_map, Function.comp_def, List.getElem_map, List.getElem_range, Lin.eval_var,
      hn]
    simp only [List.length_map, List.length_range] at h₁
    rw [hlen] at h₁
    rw [hout i h₁, List.getD_eq_getElem _ _ h₁]
    simp only [pow_eq, hα]
  · simp only [permRound, traceRound, List.map_append, hi, hg]
  · simp only [permRound, traceRound, hn, hlen, List.length_append, Nat.add_assoc]

/-- If, whenever the run on forms tracks the run on values up to round `k`, round `k`'s S-box
columns hold the seventh powers of its inputs, then it tracks it through round `R`. -/
theorem tracks_of_sbox (hα : P.alpha = 7) {R : ℕ}
    (hout : ∀ k, k < R →
      PTracks n env (permAt P xs n k) (traceAt P (xs.map (·.eval env)) k) →
      ∀ i, i < (sboxIn (· + ·) P k (traceAt P (xs.map (·.eval env)) k).1).length →
        env (n + (traceAt P (xs.map (·.eval env)) k).2.length + i) =
          ((sboxIn (· + ·) P k (traceAt P (xs.map (·.eval env)) k).1).getD i 0) ^ 7) :
    ∀ k, k ≤ R → PTracks n env (permAt P xs n k) (traceAt P (xs.map (·.eval env)) k)
  | 0, _ => ptracks_zero
  | k + 1, h => by
    have ih := tracks_of_sbox hα hout k (Nat.le_of_succ_le h)
    rw [permAt_succ, traceAt_succ]
    exact ptracks_succ hα k ih (hout k h ih)

end Track

/-! ## Lengths -/

section Lengths

variable (P : Poseidon2.Params) {xs : List (Lin q)} (n : ℕ)

theorem length_permAt (h4 : 4 ∣ xs.length) :
    ∀ k, (permAt P xs n k).forms.length = xs.length ∧
      (permAt P xs n k).inputs.length = sboxCount P xs.length k ∧
      (permAt P xs n k).next = n + (permAt P xs n k).inputs.length
  | 0 => ⟨by
      show (externalG Lin.smul xs).length = xs.length
      rw [length_externalG, Nat.mul_div_cancel' h4], rfl, rfl⟩
  | k + 1 => by
    obtain ⟨h1, h2, h3⟩ := length_permAt h4 k
    rw [permAt_succ, sboxCount_succ]
    simp only [permRound, length_layer, List.length_map, List.length_range, length_sboxIn,
      List.length_append, h1, h2, h3]
    refine ⟨?_, trivial, by ring⟩
    split <;> simp [Nat.mul_div_cancel' h4]

/-- The run on forms has as many S-boxes as the run on values of any inputs of the same length. -/
theorem length_permRun_inputs (h4 : 4 ∣ xs.length) (env : Env q) :
    (permRun P xs n).inputs.length = (traceRun P (xs.map (·.eval env))).2.length := by
  rw [permRun, (length_permAt P n h4 _).2.1, traceRun,
    (length_traceAt P (x := xs.map (·.eval env)) (by simpa using h4) _).2, List.length_map]

theorem next_permRun (h4 : 4 ∣ xs.length) :
    (permRun P xs n).next = n + (permRun P xs n).inputs.length :=
  (length_permAt P n h4 _).2.2

end Lengths

/-! ## The program's steps -/

section Steps

variable (P : Poseidon2.Params) (xs : List (Lin q)) (n : ℕ)

theorem rows_perm : rows ((perm P xs).ops n) = permRows P xs n := by
  show rows (.witness _ _ _ :: _) = _
  rw [show (Op.witness n (permRun P xs n).inputs.length (.perm P xs) ::
      (permRows P xs n).map Op.row) = [Op.witness n _ (.perm P xs)] ++ (permRows P xs n).map Op.row
    from rfl, rows_append, rows_map_row]
  rfl

theorem width_perm : width ((perm P xs).ops n) = (permRun P xs n).inputs.length := by
  show width ([Op.witness n _ (.perm P xs)] ++ (permRows P xs n).map Op.row) = _
  rw [width_append, width_map_row]
  simp [width, Op.width]

/-- The prover's assignment: the witness's values over its columns, nothing else changed. -/
theorem fill_perm (env : Env q) (i : ℕ) :
    fill ((perm P xs).ops n) env i =
      if n ≤ i ∧ i < n + (permRun P xs n).inputs.length then permValues P xs env (i - n)
      else env i := by
  show fill ([Op.witness n _ (.perm P xs)] ++ (permRows P xs n).map Op.row) env i = _
  rw [fill_append, fill_map_row]
  rfl

end Steps

/-! ## The S-box's row -/

/-- The row holds exactly when column `k` holds `x⁷`. -/
theorem sboxRow_iff (x : Lin q) (k : ℕ) (env : Env q) :
    (sboxRow x k).Holds env ↔ env k = x.eval env ^ 7 := by
  rw [sboxRow, Row.pow7_holds, Lin.eval_var, eq_comm]

/-! ## Soundness and completeness -/

section Proofs

variable {P : Poseidon2.Params} {xs : List (Lin q)} {n : ℕ} {env : Env q}

/-- S-box `i` of round `k` is S-box `#S_k + i` of the whole run, below its count, with the input the
run on values gives it, once the run on forms tracks the run on values to round `k`. -/
theorem permRun_input {k i : ℕ} (hk : k < P.fullRounds + P.partialRounds)
    (ht : PTracks n env (permAt P xs n k) (traceAt P (xs.map (·.eval env)) k))
    (hi : i < (sboxIn (· + ·) P k (traceAt P (xs.map (·.eval env)) k).1).length) :
    (traceAt P (xs.map (·.eval env)) k).2.length + i < (permRun P xs n).inputs.length ∧
      ((permRun P xs n).inputs.getD ((traceAt P (xs.map (·.eval env)) k).2.length + i) 0).eval env =
        (sboxIn (· + ·) P k (traceAt P (xs.map (·.eval env)) k).1).getD i 0 := by
  obtain ⟨hf, hin, -⟩ := ht
  obtain ⟨extra, hex⟩ := permAt_inputs_append (q := q) P xs n (k + 1)
    (P.fullRounds + P.partialRounds - (k + 1))
  rw [show k + 1 + (P.fullRounds + P.partialRounds - (k + 1)) = P.fullRounds + P.partialRounds by
    omega, permAt_succ] at hex
  have hg := sboxIn_eval (env := env) (P := P) k (permAt P xs n k).forms
  rw [hf] at hg
  have hglen : (sboxIn (fun f c => f + Lin.ofConst c) P k (permAt P xs n k).forms).length =
      (sboxIn (· + ·) P k (traceAt P (xs.map (·.eval env)) k).1).length := by
    rw [← hg, List.length_map]
  have hlen : (permAt P xs n k).inputs.length = (traceAt P (xs.map (·.eval env)) k).2.length := by
    rw [← hin, List.length_map]
  simp only [permRound] at hex
  rw [permRun, hex]
  refine ⟨by simp [hlen, hglen]; omega, ?_⟩
  rw [← hlen, getD_append_mid _ _ _ (by omega) 0, ← getD_map_zero (e := fun f : Lin q => f.eval env)
    (Lin.eval_zero env), hg]

/-- The rows imply that the output forms evaluate to `permute P` of the inputs. -/
theorem perm_sound (hα : P.alpha = 7) (h : RowsHold env (permRows P xs n)) :
    (permRun P xs n).forms.map (·.eval env) = permute P (xs.map (·.eval env)) := by
  have hT := tracks_of_sbox (P := P) (xs := xs) (n := n) (env := env)
    (R := P.fullRounds + P.partialRounds) hα (fun k hk ht i hi => ?_) _ le_rfl
  · rw [← traceRun_fst]
    exact hT.1
  · obtain ⟨hlt, hev⟩ := permRun_input hk ht hi
    have hrow := (sboxRow_iff _ _ env).mp (h _ (List.mem_map.mpr ⟨_, List.mem_range.mpr hlt, rfl⟩))
    rw [hev] at hrow
    rw [← hrow, Nat.add_assoc]

/-- The prover's column `n + j` holds S-box `j`'s seventh power, for `j` below the count. -/
theorem fill_perm_sbox {j : ℕ} (hj : j < (permRun P xs n).inputs.length) :
    fill ((perm P xs).ops n) env (n + j) = (traceRun P (xs.map (·.eval env))).2.getD j 0 ^ 7 := by
  rw [fill_perm, ite_eq_left ⟨by omega, by omega⟩, permValues, Nat.add_sub_cancel_left]

/-- The prover's assignment: it changes only its own columns, and every row holds. -/
theorem perm_complete (hα : P.alpha = 7) (hx : ∀ x ∈ xs, x.DependsBelow n)
    (env : Env q) :
    AgreesOutside env (fill ((perm P xs).ops n) env) n (width ((perm P xs).ops n)) ∧
      RowsHold (fill ((perm P xs).ops n) env) (rows ((perm P xs).ops n)) := by
  set env' := fill ((perm P xs).ops n) env with henv'
  have hagree : AgreesOutside env env' n (width ((perm P xs).ops n)) := by
    intro i hi
    rw [henv', fill_perm, ite_eq_right (by rw [width_perm] at hi; omega)]
  have hxs : xs.map (·.eval env') = xs.map (·.eval env) :=
    List.map_congr_left fun x hxm => (hx x hxm env env' fun i hi => (hagree i (Or.inl hi)).symm).symm
  have hval : ∀ j, j < (permRun P xs n).inputs.length →
      env' (n + j) = (traceRun P (xs.map (·.eval env'))).2.getD j 0 ^ 7 := by
    intro j hj
    rw [hxs]
    exact fill_perm_sbox hj
  have hT := tracks_of_sbox (P := P) (xs := xs) (n := n) (env := env')
    (R := P.fullRounds + P.partialRounds) hα (fun k hk ht i hi => ?_) _ le_rfl
  · refine ⟨hagree, ?_⟩
    rw [rows_perm]
    intro row hrow
    obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hrow
    rw [List.mem_range] at hj
    have hin : ((permRun P xs n).inputs.getD j 0).eval env' =
        (traceRun P (xs.map (·.eval env'))).2.getD j 0 := by
      rw [← getD_map_zero (e := fun f : Lin q => f.eval env') (Lin.eval_zero env')]
      exact congrArg (fun l => l.getD j 0) hT.2.1
    rw [sboxRow_iff, hin]
    exact hval j hj
  · obtain ⟨hlt, -⟩ := permRun_input hk ht hi
    obtain ⟨extra, hex⟩ := traceAt_snd_append P (xs.map (·.eval env')) (k + 1)
      (P.fullRounds + P.partialRounds - (k + 1))
    rw [show k + 1 + (P.fullRounds + P.partialRounds - (k + 1)) = P.fullRounds + P.partialRounds by
      omega, traceAt_succ] at hex
    have ha : (traceRun P (xs.map (·.eval env'))).2.getD
        ((traceAt P (xs.map (·.eval env')) k).2.length + i) 0 =
          (sboxIn (· + ·) P k (traceAt P (xs.map (·.eval env')) k).1).getD i 0 := by
      rw [traceRun, hex]
      simp only [traceRound]
      exact getD_append_mid _ _ _ hi 0
    rw [Nat.add_assoc, hval _ hlt, ha]

/-- The run on forms reads only columns below its next free column, when the inputs depend only on
the columns below `n`. -/
theorem permAt_local (hx : ∀ x ∈ xs, x.DependsBelow n) :
    ∀ k (env env' : Env q), (∀ i < (permAt P xs n k).next, env i = env' i) →
      (permAt P xs n k).forms.map (·.eval env) = (permAt P xs n k).forms.map (·.eval env') ∧
        (permAt P xs n k).inputs.map (·.eval env) = (permAt P xs n k).inputs.map (·.eval env')
  | 0, env, env', h => by
    refine ⟨?_, rfl⟩
    show (externalG Lin.smul xs).map (·.eval env) = (externalG Lin.smul xs).map (·.eval env')
    rw [externalG_map (e := fun f : Lin q => f.eval env) (sm' := (· * ·)) (Lin.eval_zero env)
      (Lin.eval_add env) (Lin.eval_smul env), externalG_map (e := fun f : Lin q => f.eval env')
      (sm' := (· * ·)) (Lin.eval_zero env') (Lin.eval_add env') (Lin.eval_smul env')]
    congr 1
    exact List.map_congr_left fun x hxm => hx x hxm env env' h
  | k + 1, env, env', h => by
    rw [permAt_succ] at h ⊢
    have hle : ∀ i < (permAt P xs n k).next, env i = env' i := fun i hi =>
      h i (by simp only [permRound]; omega)
    obtain ⟨hf, hin⟩ := permAt_local hx k env env' hle
    have hg : (sboxIn (fun f c => f + Lin.ofConst c) P k (permAt P xs n k).forms).map (·.eval env) =
        (sboxIn (fun f c => f + Lin.ofConst c) P k (permAt P xs n k).forms).map (·.eval env') := by
      rw [sboxIn_eval, sboxIn_eval, hf]
    refine ⟨?_, by simp only [permRound, List.map_append, hin, hg]⟩
    simp only [permRound]
    rw [Lin.map_eval_compact, Lin.map_eval_compact,
      layer_map (e := fun f : Lin q => f.eval env) (sm' := (· * ·)) (Lin.eval_zero env)
      (Lin.eval_add env) (Lin.eval_smul env), layer_map (e := fun f : Lin q => f.eval env')
      (sm' := (· * ·)) (Lin.eval_zero env') (Lin.eval_add env') (Lin.eval_smul env'), hf]
    congr 1
    refine List.map_congr_left fun y hy => ?_
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hy
    simp only [List.mem_range] at hi
    simp only [Lin.eval_var]
    exact h _ (by simp only [permRound]; omega)

/-- Each of the permutation's rows reads only the columns below its end. -/
theorem perm_depends (h4 : 4 ∣ xs.length) (hx : ∀ x ∈ xs, x.DependsBelow n) :
    ∀ r ∈ rows ((perm P xs).ops n), r.DependsBelow (n + width ((perm P xs).ops n)) := by
  rw [rows_perm, width_perm]
  intro r hr
  simp only [permRows, List.mem_map, List.mem_range] at hr
  obtain ⟨j, hj, rfl⟩ := hr
  have hin : ((permRun P xs n).inputs.getD j 0).DependsBelow
      (n + (permRun P xs n).inputs.length) := fun env env' h => by
    have hm := (permAt_local hx _ env env' fun i hi => h i (by
      rw [← permRun, next_permRun P n h4] at hi; exact hi)).2
    rw [← getD_map_zero (e := fun f : Lin q => f.eval env) (Lin.eval_zero env),
      ← getD_map_zero (e := fun f : Lin q => f.eval env') (Lin.eval_zero env')]
    exact congrArg (fun l => l.getD j 0) hm
  exact Row.pow7_dependsBelow hin (Lin.dependsBelow_var (by omega))

/-- Poseidon2's permutation as a formal circuit, for inputs that depend only on the columns below its
start: its rows imply that its output forms evaluate to `permute P` of its inputs, and the prover's
assignment makes them hold. -/
def permCircuit (P : Poseidon2.Params) (hα : P.alpha = 7) (xs : List (Lin q))
    (h4 : 4 ∣ xs.length) : FormalCircuit q (List (Lin q)) where
  main := perm P xs
  Assumptions n := ∀ x ∈ xs, x.DependsBelow n
  Spec n env := ((perm P xs).output n).map (·.eval env) = permute P (xs.map (·.eval env))
  next_eq n := by rw [width_perm]; exact next_permRun P n h4
  sound n env _ h := by rw [rows_perm] at h; exact perm_sound hα h
  complete n env ha _ := perm_complete hα ha env
  rows_depend n ha := perm_depends h4 ha

end Proofs

end ProtogaLattice.Exec.Circuit
