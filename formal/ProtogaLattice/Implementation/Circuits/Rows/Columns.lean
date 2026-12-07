import ProtogaLattice.Proofs.Circuits.Rows.Claims
import ProtogaLattice.Proofs.Circuits.Assembly.Bridge

/-!
# Values on columns, and the link rows' public cells

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, Phases 4c-iii and 9b, and
`paper/decisions/DR-027-stacked-claims.md`, unit B1, which moved them here from
`Circuit.FPrimeCCS` so that a step circuit's CCS builds on them without the two slots. A verifier
reads a CCS only through its terms, its width and its public columns' cells, and in `linkedCCS` the
public columns appear only in the link rows, whatever the other rows are.

* `filter_mats_linkedCCS`, `degree_linkedCCS`, `pubValC_linkedCCS`: the public columns' cells, the
  degree and the public values of `linkedCCS` are the link rows' alone.
* `Slot`: a value on consecutive columns, its forms, and the value read back from any assignment
  that holds its coordinates (`Slot.eval_forms`). `linSlot`, `rSlot` and `eSlot` hold an element
  of `F_q`, `R_q` and `E`; `Slot.vec`, `Slot.pair` and `Slot.map` build others from them.
* `circuitEnv`, `ccsOf`: a step circuit's columns in a CCS assignment on 4 public columns, from
  CCS column `9`, and the CCS assignment of circuit columns (`zAt_ccsOf_zero`, `zAt_ccsOf_pub`,
  `zAt_ccsOf_shift`). DR-027's unit B1.6 moved them here from `Circuit.FPrimeCCS`.
-/

namespace ProtogaLattice.Exec.Circuit

open Poseidon2 (Form formRows formCells zAt)

variable {q : ℕ} [NeZero q]

/-! ## The verifier reads the link rows -/

/-- The public columns' cells are the link rows' alone: the rows moved past column `2w` have none. -/
theorem filter_mats_linkedCCS (n w : ℕ) (rows : List (Row q)) (l : Fin 4) {M : ℕ} :
    ((linkedCCS n w rows M).mats l).filter
      (fun c : FqCell q n M => (linkedCCS n w rows M).isPub c.col) =
      ((linkedCCS (q := q) n w [] M).mats l).filter
        (fun c : FqCell q n M => (linkedCCS (q := q) n w [] M).isPub c.col) := by
  have key : ∀ sel : Row q → Lin q, (∀ r, sel (r.shift (1 + w + w)) = (sel r).shift (1 + w + w)) →
      (formRows 0 ((linkRows w ++ rows.map (Row.shift (1 + w + w))).map fun r => (sel r).toForm M) :
        List (FqCell q n M)).filter (fun c => decide (0 < c.col.val ∧ c.col.val ≤ w + w)) =
      (formRows 0 ((linkRows w ++ ([] : List (Row q)).map (Row.shift (1 + w + w))).map
        fun r => (sel r).toForm M) : List (FqCell q n M)).filter
        (fun c => decide (0 < c.col.val ∧ c.col.val ≤ w + w)) := fun sel hsel => by
    have h2 : (formRows (0 + ((linkRows w).map fun r => (sel r).toForm M).length)
        ((rows.map (Row.shift (1 + w + w))).map fun r => (sel r).toForm M) :
          List (FqCell q n M)).filter (fun c => decide (0 < c.col.val ∧ c.col.val ≤ w + w)) = [] :=
      filter_formRows_eq_nil _ _ (fun c : Fin M => decide (0 < c.val ∧ c.val ≤ w + w))
        fun f hf c hc => by
          obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hf
          obtain ⟨r', _, rfl⟩ := List.mem_map.mp hr
          simp only [decide_eq_true_eq] at hc
          rw [hsel]
          exact coeff_toForm_shift M _ _ c (by omega) (by omega)
    rw [List.map_nil, List.append_nil, List.map_append, formRows_append, List.filter_append, h2,
      List.append_nil]
  fin_cases l
  · exact key Row.a fun _ => rfl
  · exact key Row.b fun _ => rfl
  · exact key Row.c fun _ => rfl
  · exact key Row.s fun _ => rfl

theorem degree_linkedCCS (n w : ℕ) (rows : List (Row q)) {M : ℕ} :
    (linkedCCS n w rows M).degree = (linkedCCS (q := q) n w [] M).degree :=
  rfl

section Verify

variable {r μ M κ ℓ₀ ℓ₁ t : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero μ]

theorem pubValC_linkedCCS {ℓ ℓz : ℕ} (w : ℕ) (rows : List (Row q)) :
    pubValC (r := r) (ℓn := ℓ) (linkedCCS (2 ^ ℓ) w rows (2 ^ ℓz)) =
      pubValC (linkedCCS (q := q) (2 ^ ℓ) w [] (2 ^ ℓz)) := by
  funext x u l
  unfold pubValC
  rw [filter_mats_linkedCCS]
  rfl

end Verify

end ProtogaLattice.Exec.Circuit

/-! ## Values on columns -/

namespace ProtogaLattice.Exec.Circuit

local notation "Q" => Params.v1Modulus

/-- A value of `α` on `width` consecutive columns: coordinate `j` of a value, its forms `β` from a
base column, their value at an assignment and their locality. The forms from `c` give the value back
at any assignment that holds its coordinates on columns `c, …, c + width − 1`, and depend only on
the columns below `c + width`. -/
structure Slot (α β : Type) where
  width : ℕ
  coord : α → ℕ → Fin Q
  forms : ℕ → β
  eval : β → Env Q → α
  Depends : β → ℕ → Prop
  eval_forms : ∀ a c env, (∀ j < width, env (c + j) = coord a j) → eval (forms c) env = a
  depends : ∀ c, Depends (forms c) (c + width)
  mono : ∀ b m m', Depends b m → m ≤ m' → Depends b m'

/-- A field element on one column. -/
def linSlot : Slot (Fin Q) (Lin Q) where
  width := 1
  coord a _ := a
  forms c := Lin.var c
  eval f env := f.eval env
  Depends := Lin.DependsBelow
  eval_forms a c env h := by
    simpa only [Lin.eval_var, add_zero] using h 0 Nat.one_pos
  depends _ := Lin.dependsBelow_var (by omega)
  mono _ _ _ h hm := h.mono hm

/-- An element of `R_q` on its `μ = 64` coefficients. -/
def rSlot : Slot (RqC Q 64) (RLin Q 64) where
  width := 64
  coord x j := if h : j < 64 then x.coeff ⟨j, h⟩ else 0
  forms c i := Lin.var (c + i)
  eval x env := x.eval env
  Depends := RLin.DependsBelow
  eval_forms x c env h := by
    show RqC.ofFn (fun i => (Lin.var (c + i)).eval env) = x
    conv_rhs => rw [← RqC.ofFn_coeff x]
    congr 1
    funext i
    rw [Lin.eval_var, h i i.isLt, dite_eq_left i.isLt]
  depends _ _ := Lin.dependsBelow_var (by omega)
  mono _ _ _ h hm := h.mono hm

/-- An element of `E` on its two coordinates. -/
def eSlot (r : ℕ) : Slot (Fq2 Q r) (ELin Q) where
  width := 2
  coord x j := if j = 0 then x.re else x.im
  forms c := ⟨Lin.var c, Lin.var (c + 1)⟩
  eval x env := x.eval env
  Depends := ELin.DependsBelow
  eval_forms x c env h := by
    have h0 := h 0 (by norm_num)
    have h1 := h 1 (by norm_num)
    simp only [add_zero, ite_true, one_ne_zero, ite_false] at h0 h1
    show (⟨(Lin.var c).eval env, (Lin.var (c + 1)).eval env⟩ : Fq2 Q r) = x
    rw [Lin.eval_var, Lin.eval_var, h0, h1]
  depends _ := ⟨Lin.dependsBelow_var (by omega), Lin.dependsBelow_var (by omega)⟩
  mono _ _ _ h hm := h.mono hm

variable {α β α' β' : Type}

/-- `k` values of `S`, value `i` from column `c + i · width`. -/
def Slot.vec (S : Slot α β) (k : ℕ) : Slot (Fin k → α) (Fin k → β) where
  width := k * S.width
  coord f j := if h : j / S.width < k then S.coord (f ⟨j / S.width, h⟩) (j % S.width) else 0
  forms c i := S.forms (c + S.width * i)
  eval fs env i := S.eval (fs i) env
  Depends fs m := ∀ i, S.Depends (fs i) m
  eval_forms f c env h := funext fun i => S.eval_forms (f i) _ env fun j hj => by
    have hi := i.isLt
    have hlt : S.width * i.val + j < k * S.width := by
      calc S.width * i.val + j < S.width * (i.val + 1) := by rw [Nat.mul_succ]; omega
        _ ≤ S.width * k := Nat.mul_le_mul_left _ hi
        _ = k * S.width := Nat.mul_comm _ _
    have hw : 0 < S.width := by omega
    have hdiv : (S.width * i.val + j) / S.width = i.val := by
      rw [Nat.add_comm, Nat.add_mul_div_left _ _ hw, Nat.div_eq_of_lt hj, zero_add]
    have hmod : (S.width * i.val + j) % S.width = j := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hj]
    rw [add_assoc, h _ hlt, dite_eq_left (by rw [hdiv]; exact hi)]
    simp only [hdiv, hmod]
  depends c i := S.mono _ _ _ (S.depends _) (by
    have hi := i.isLt
    have : S.width * (i.val + 1) ≤ S.width * k := Nat.mul_le_mul_left _ hi
    rw [Nat.mul_succ] at this
    rw [Nat.mul_comm k]
    omega)
  mono _ _ _ h hm i := S.mono _ _ _ (h i) hm

/-- A value of `S`, then one of `T`. -/
def Slot.pair (S : Slot α β) (T : Slot α' β') : Slot (α × α') (β × β') where
  width := S.width + T.width
  coord a j := if j < S.width then S.coord a.1 j else T.coord a.2 (j - S.width)
  forms c := (S.forms c, T.forms (c + S.width))
  eval b env := (S.eval b.1 env, T.eval b.2 env)
  Depends b m := S.Depends b.1 m ∧ T.Depends b.2 m
  eval_forms a c env h := Prod.ext
    (S.eval_forms a.1 c env fun j hj => by rw [h j (by omega), ite_eq_left hj])
    (T.eval_forms a.2 _ env fun j hj => by
      rw [add_assoc, h _ (by omega), ite_eq_right (by omega), Nat.add_sub_cancel_left])
  depends c := ⟨S.mono _ _ _ (S.depends c) (by omega), by
    have := T.depends (c + S.width)
    rwa [add_assoc] at this⟩
  mono _ _ _ h hm := ⟨S.mono _ _ _ h.1 hm, T.mono _ _ _ h.2 hm⟩

/-- `S` through a map of values with a right inverse, and a map of forms that commutes with their
values and keeps their locality. -/
def Slot.map (S : Slot α β) (f : α → α') (g : α' → α) (hfg : ∀ a, f (g a) = a) (fb : β → β')
    (ev : β' → Env Q → α') (hev : ∀ b env, ev (fb b) env = f (S.eval b env)) (D : β' → ℕ → Prop)
    (hD : ∀ b m, S.Depends b m → D (fb b) m) (hDm : ∀ b m m', D b m → m ≤ m' → D b m') :
    Slot α' β' where
  width := S.width
  coord a := S.coord (g a)
  forms c := fb (S.forms c)
  eval := ev
  Depends := D
  eval_forms a c env h := by rw [hev, S.eval_forms (g a) c env h, hfg]
  depends c := hD _ _ (S.depends c)
  mono := hDm

/-! ## A step circuit's columns in a CCS assignment -/

section CCSColumns

open Poseidon2 (zAt)

variable {ℓ₁ : ℕ}

/-- The circuit's columns in a CCS assignment: circuit column `c` is CCS column `9 + c`. -/
def circuitEnv (z : Fin (2 ^ ℓ₁) → Fin Q) : Env Q :=
  fun c => zAt z (c + (1 + 4 + 4))

/-- The CCS assignment of circuit columns `E`: `1`, the public states from `E`'s first 8 columns,
then `E`. -/
def ccsOf (E : Env Q) : Fin (2 ^ ℓ₁) → Fin Q :=
  fun c => if c.val = 0 then 1 else if c.val < 1 + 4 + 4 then E (c.val - 1) else E (c.val - (1 + 4 + 4))

theorem zAt_ccsOf_zero (hN : 4 + 4 < 2 ^ ℓ₁) (E : Env Q) : zAt (ccsOf (ℓ₁ := ℓ₁) E) 0 = 1 := by
  rw [zAt, dite_eq_left (by omega)]
  rfl

theorem zAt_ccsOf_pub (hN : 4 + 4 < 2 ^ ℓ₁) (E : Env Q) {j : ℕ} (hj : j < 4 + 4) :
    zAt (ccsOf (ℓ₁ := ℓ₁) E) (1 + j) = E j := by
  rw [zAt, dite_eq_left (by omega)]
  show (if 1 + j = 0 then 1 else if 1 + j < 1 + 4 + 4 then E (1 + j - 1) else _) = _
  rw [ite_eq_right (by omega), ite_eq_left (by omega), Nat.add_sub_cancel_left]

theorem zAt_ccsOf_shift (E : Env Q) {c : ℕ} (hc : c + (1 + 4 + 4) < 2 ^ ℓ₁) :
    zAt (ccsOf (ℓ₁ := ℓ₁) E) (c + (1 + 4 + 4)) = E c := by
  rw [zAt, dite_eq_left hc]
  show (if c + (1 + 4 + 4) = 0 then 1 else if c + (1 + 4 + 4) < 1 + 4 + 4 then _ else
    E (c + (1 + 4 + 4) - (1 + 4 + 4))) = _
  rw [ite_eq_right (by omega), ite_eq_right (by omega), Nat.add_sub_cancel]

end CCSColumns

end ProtogaLattice.Exec.Circuit
