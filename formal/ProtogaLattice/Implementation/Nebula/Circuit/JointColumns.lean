import ProtogaLattice.Implementation.Nebula.Circuit.JointInputs

/-!
# Encoding the joint witness prefix

DR-038. Every application view, memory image, counter and stamp is recovered from
the columns before the routing switches.
-/

namespace ProtogaLattice.Exec.Memory.Joint.Layout

open ProtogaLattice.Protocols.Memory

variable {p : Geometry} {a : AppShape}

def lookup {n : ℕ} (xs : Fin n → F) (i : ℕ) : F :=
  if h : i < n then xs ⟨i,h⟩ else 0

def matrix {m n : ℕ} (xs : Fin m → Fin n → F) (i : ℕ) : F :=
  if h : i/n < m ∧ i%n < n then xs ⟨i/n,h.1⟩ ⟨i%n,h.2⟩ else 0

theorem matrix_at {m n start : ℕ} (xs : Fin m → Fin n → F) (i : Fin m) (k : Fin n) :
    matrix xs (start + i.val * n + k.val - start) = xs i k := by
  have pos : 0 < n := Nat.zero_lt_of_lt k.isLt
  rw [show start + i.val * n + k.val - start = k.val + i.val * n by omega]
  simp [matrix, Nat.add_mul_div_right _ _ pos, Nat.div_eq_of_lt k.isLt, Nat.add_mul_mod_self_right,
    Nat.mod_eq_of_lt k.isLt]

def encode (x : Inputs p a) (i : ℕ) : F :=
  if i < countBase p a then x.app.env i
  else if i < beforeBase p a then lookup x.prior (i - countBase p a)
  else if i < ramBase p a then matrix x.initial (i - beforeBase p a)
  else if i < stampBase p a then matrix x.finalRam (i - ramBase p a)
  else if i < rootBase p a then matrix x.stamp (i - stampBase p a)
  else lookup x.programRoot (i - rootBase p a)

theorem ordered (p : Geometry) (a : AppShape) :
    countBase p a ≤ beforeBase p a ∧ beforeBase p a ≤ ramBase p a ∧
    ramBase p a ≤ stampBase p a ∧ stampBase p a ≤ rootBase p a ∧ rootBase p a ≤ switchBase p a :=
  ⟨Nat.le_add_right _ _, Nat.le_add_right _ _, Nat.le_add_right _ _, Nat.le_add_right _ _,
    Nat.le_add_right _ _⟩

theorem values_app (x : Inputs p a) {v : Env}
    (read : ∀ i < countBase p a, v i = x.app.env i) : (values p a v).app = x.app := by
  have count : countBase p a = 2*a.width + a.aux + p.bOps * Words.opWords p := rfl
  have same : ∀ j, (op p a j).values v = x.app.ops j := by
    intro j
    let u := fun k => x.app.env (AppView.slotStart a + (k - 112))
    have eq := OpSlotBits.ofWords_word (x.app.ops j) u j (by
      intro k hk
      simpa [u, Words.op, Nat.add_assoc] using x.app.env_op j hk)
    refine (show (op p a j).values v = OpSlotBits.ofWords p u j from ?_).trans eq
    let u' := fun k => v (AppView.slotStart a + (k - 112))
    have direct : (op p a j).values v = OpSlotBits.ofWords p u' j := by
      simp only [SlotForm.values, op, Function.comp_def, Expr.eval, OpSlotBits.ofWords, u', Words.op]
      simp [Nat.add_assoc]
    rw [direct]
    apply OpSlotBits.ofWords_word
    intro k hk
    rw [OpSlotBits.word_ofWords _ _ hk]
    have lt := slot_lt j.isLt hk
    simp only [u,u',Words.op,AppView.slotStart]
    rw [read _ (by omega)]
  have first : (fun i : Fin a.width => v i.val) = x.app.appIn := by
    funext i
    rw [read _ (by omega), x.app.env_appIn]
  have second : (fun i : Fin a.width => v (a.width + i.val)) = x.app.appOut := by
    funext i
    rw [read _ (by omega), x.app.env_appOut]
  have aux : (fun i : Fin a.aux => v (2*a.width + i.val)) = x.app.aux := by
    funext i
    rw [read _ (by omega), x.app.env_aux]
  simp only [values, first, second, aux, same]

theorem values_encode (x : Inputs p a) {v : Env}
    (read : ∀ i < switchBase p a, v i = encode x i) : values p a v = x := by
  obtain ⟨a₁,a₂,a₃,a₄,a₅⟩ := ordered p a
  have app := values_app x (v := v) fun i hi => by rw [read _ (by omega), encode, ite_eq_left hi]
  have prior : (values p a v).prior = x.prior := by
    funext j
    change v (countBase p a + j.val) = _
    have b : beforeBase p a = countBase p a + p.bOps := rfl
    rw [read _ (by omega), encode, ite_eq_right (by omega), ite_eq_left (by omega)]
    simp [lookup]
  have ini : (values p a v).initial = x.initial := by
    funext i k
    change v (beforeBase p a + i.val * 32 + k.val) = _
    have b : ramBase p a = beforeBase p a + p.cells * 32 := rfl
    have := slot_lt i.isLt k.isLt
    rw [read _ (by omega), encode, ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_left (by omega), matrix_at]
  have ram : (values p a v).finalRam = x.finalRam := by
    funext i k
    change v (ramBase p a + i.val * 32 + k.val) = _
    have b : stampBase p a = ramBase p a + p.ramSize * 32 := rfl
    have := slot_lt i.isLt k.isLt
    rw [read _ (by omega), encode, ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_left (by omega), matrix_at]
  have stamps : (values p a v).stamp = x.stamp := by
    funext i k
    change v (stampBase p a + i.val * p.wTs + k.val) = _
    have b : rootBase p a = stampBase p a + p.cells * p.wTs := rfl
    have := slot_lt i.isLt k.isLt
    rw [read _ (by omega), encode, ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega), matrix_at]
  have root : (values p a v).programRoot = x.programRoot := by
    funext i
    change v (rootBase p a + i.val) = _
    have b : switchBase p a = rootBase p a + 4 := rfl
    rw [read _ (by omega), encode, ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)]
    simp [lookup]
  exact (show values p a v =
    ⟨(values p a v).app, (values p a v).prior, (values p a v).initial, (values p a v).finalRam,
      (values p a v).stamp,(values p a v).programRoot⟩ from rfl).trans (by
        rw [app,prior,ini,ram,stamps,root])

end ProtogaLattice.Exec.Memory.Joint.Layout
