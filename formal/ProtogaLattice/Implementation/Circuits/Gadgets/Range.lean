import ProtogaLattice.Implementation.Circuits.Assembly.Canonical

/-!
# A range check over v1's prime

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, Phase 4c, and
`paper/decisions/DR-020-refresh.md` §2. `F'` bounds the fold index `d < 2^k`, which is
the verifier's cap on it for `L = 2^k` (`laneFsCheck`).

* `rangeCircuit x k`: `x < 2^k`, from `x`'s low `k` bits, `k` bit rows and the recomposition
  `x = Σ_{i<k} 2^i b_i`, in `k + 1` rows over `k` columns.
-/

namespace ProtogaLattice.Exec.Circuit

open Fin.CommRing

local notation "Q" => Params.v1Modulus

section Range

variable (x : Lin Q) (k n : ℕ)

/-- `k` bit rows from column `n`, and the recomposition `x = Σ_{i<k} 2^i b_i`. -/
def rangeRows : List (Row Q) :=
  (List.range k).map (fun i => Row.bit (.var (n + i))) ++ [Row.equal x (weighted (2 ^ ·) n k)]

/-- `x < 2^k` as a program: `x`'s low `k` bits in columns `n`, …, `n + k − 1`, then the rows. -/
def range : Program Q Unit :=
  Program.batch (fun _ => k) (.exprs fun j => .ofNat (.lin x) [.div (2 ^ j), .mod 2])
    (rangeRows x k) fun _ => ()

theorem rows_range : rows ((range x k).ops n) = rangeRows x k n := rows_batch _ _ _ _ n

theorem width_range : width ((range x k).ops n) = k := width_batch _ _ _ _ n

theorem fill_range (env : Env Q) (i : ℕ) : fill ((range x k).ops n) env i =
    if n ≤ i ∧ i < n + k then Fin.ofNat Q ((x.eval env).val / 2 ^ (i - n) % 2) else env i :=
  fill_batch _ _ _ _ n env i

theorem range_sound (hk : 2 ^ k < Q) (env : Env Q) (h : RowsHold env (rangeRows x k n)) :
    (x.eval env).val < 2 ^ k := by
  rw [rangeRows, rowsHold_append] at h
  obtain ⟨hbits, hrest⟩ := h
  simp only [rowsHold_cons, rowsHold_nil, and_true] at hrest
  have hb : ∀ i < k, (env (n + i)).val ≤ 1 := by
    intro i hi
    have := hbits _ (List.mem_map.mpr ⟨i, List.mem_range.mpr hi, rfl⟩)
    simp only [Row.bit_holds, Lin.eval_var] at this
    exact val_le_one this
  have hS := wsum_lt_pow (env := env) (n := n) k hb
  have hZ := toZ_eval_weighted (q := Q) (2 ^ ·) env n k
  rw [Row.equal_holds] at hrest
  rw [eq_of_toZ_natCast (lt_trans hS hk) (by rw [hrest, hZ])]
  exact hS

theorem rangeRows_depends (hx : x.DependsBelow n) : ∀ r ∈ rangeRows x k n, r.DependsBelow (n + k) := by
  intro r hr
  rcases List.mem_append.mp hr with hr | hr
  · obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hr
    simp only [List.mem_range] at hi
    exact Row.bit_dependsBelow (Lin.dependsBelow_var (by omega))
  · rw [List.mem_singleton.mp hr]
    exact Row.equal_dependsBelow (hx.mono (Nat.le_add_right n k)) (dependsBelow_weighted _ n k)

theorem range_complete (hx : x.DependsBelow n) (env : Env Q) (hv : (x.eval env).val < 2 ^ k) :
    RowsHold (fill ((range x k).ops n) env) (rangeRows x k n) := by
  have he : x.eval (fill ((range x k).ops n) env) = x.eval env :=
    hx _ _ fun i hi => by rw [fill_range, ite_eq_right (by omega)]
  have hbit : ∀ i < k, fill ((range x k).ops n) env (n + i) =
      Fin.ofNat Q ((x.eval env).val / 2 ^ i % 2) :=
    fun i hi => by rw [fill_range, ite_eq_left (by omega), Nat.add_sub_cancel_left]
  have hbitval : ∀ i < k, (fill ((range x k).ops n) env (n + i)).val = (x.eval env).val / 2 ^ i % 2 :=
    fun i hi => by
      rw [hbit i hi, val_ofNat_small (lt_of_lt_of_le (Nat.mod_lt _ (by norm_num))
        (by rw [Q_val]; norm_num))]
  have hS := wsum_digits (env := fill ((range x k).ops n) env) (n := n) (v := (x.eval env).val) k
    hbitval
  rw [Nat.mod_eq_of_lt hv] at hS
  have hZ := toZ_eval_weighted (q := Q) (2 ^ ·) (fill ((range x k).ops n) env) n k
  rw [hS] at hZ
  rw [rangeRows, rowsHold_append]
  refine ⟨fun r hr => ?_, ?_⟩
  · obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hr
    simp only [List.mem_range] at hi
    simp only [Row.bit_holds, Lin.eval_var, hbit i hi]
    rcases Nat.mod_two_eq_zero_or_one ((x.eval env).val / 2 ^ i) with h | h <;> rw [h]
    · exact Or.inl rfl
    · exact Or.inr rfl
  · simp only [rowsHold_cons, rowsHold_nil, and_true, Row.equal_holds, he]
    apply toZ_injective
    rw [hZ]
    rfl

/-- `x < 2^k` as a formal circuit, for `x` depending only on the columns below its start and
`2^k < q`. -/
def rangeCircuit (hk : 2 ^ k < Q) : FormalCircuit Q Unit where
  main := range x k
  Assumptions n := x.DependsBelow n
  Spec _ env := (x.eval env).val < 2 ^ k
  Pre _ env := (x.eval env).val < 2 ^ k
  next_eq n := next_batch _ _ _ _ n
  sound n env _ h := range_sound x k n hk env (by rwa [rows_range] at h)
  complete n env hx hv :=
    ⟨agreesOutside_batch _ _ _ _ n env, by rw [rows_range]; exact range_complete x k n hx env hv⟩
  rows_depend n hx := by
    rw [rows_range, width_range]
    exact rangeRows_depends x k n hx

end Range

end ProtogaLattice.Exec.Circuit
