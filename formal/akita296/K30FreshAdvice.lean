import K30ChangeNativeCertificate

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30.Fresh.Arithmetic.Advice

open Exec Exec.IVC.AdaptiveFoldGame
open Automatic.Authorized (Shape)

local notation "F" => Fin Params.v1Modulus

private def field : F ↪ (Fin 41 → Fin 3) :=
  (Fin.castLEEmb (show Params.v1Modulus ≤ 3 ^ 41 by decide)).trans
    finFunctionFinEquiv.symm.toEmbedding

private def digits : (s : Span) → F → Fin (s.width 41) → Fin 3
  | .lane, x, _ => if centre x = -1 then 2 else if centre x = 0 then 0 else 1
  | .field, x, j => field x j

private theorem digits_inj (s : Span) (x y : F)
    (hx : s = .lane → |centre x| ≤ 1) (hy : s = .lane → |centre y| ≤ 1)
    (h : digits s x = digits s y) : x = y := by
  cases s with
  | field => exact field.injective h
  | lane =>
    have eq := congrFun h ⟨0, by decide⟩
    specialize hx rfl
    specialize hy rfl
    rw [abs_le] at hx hy
    have same : centre x = centre y := by
      simp only [digits] at eq
      split_ifs at eq <;> omega
    apply Fin.ext
    unfold centre at same
    split_ifs at same <;> omega

private def pack : List Span → (ℕ → F) → ℕ → Fin 3
  | [], _, _ => 0
  | s :: ss, w, j =>
    if h : j < s.width 41 then digits s (w 0) ⟨j, h⟩
    else pack ss (fun i => w (i + 1)) (j - s.width 41)

private def Fits (ss : List Span) (w : ℕ → F) : Prop :=
  ∀ j : ℕ, ss[j]? = some .lane → |centre (w j)| ≤ 1

private theorem pack_inj (ss : List Span) (x y : ℕ → F) (hx : Fits ss x) (hy : Fits ss y)
    (h : ∀ j < spanLanes 41 ss, pack ss x j = pack ss y j) :
    ∀ i < ss.length, x i = y i := by
  induction ss generalizing x y with
  | nil => simp
  | cons s ss ih =>
    rw [spanLanes_cons] at h
    intro i hi
    cases i with
    | zero =>
      apply digits_inj s _ _ (fun hs => hx 0 (by simp [hs])) (fun hs => hy 0 (by simp [hs]))
      funext j
      simpa only [pack, dite_eq_left j.isLt] using h j.val (by omega)
    | succ i =>
      apply ih (fun j => x (j + 1)) (fun j => y (j + 1))
        (fun j hj => hx (j + 1) (by simpa using hj))
        (fun j hj => hy (j + 1) (by simpa using hj)) _ i (by simpa using hi)
      intro j hj
      simpa only [pack, dite_eq_right (Nat.not_lt.mpr (Nat.le_add_right (s.width 41) j)),
        Nat.add_sub_cancel_left] using h (s.width 41 + j) (by omega)

private def spans (a : Application) := List.replicate 4 Span.field ++ a.spans

private def extend {n : ℕ} (w : Fin n → F) (i : ℕ) : F :=
  if hi : i < n then w ⟨i, hi⟩ else 0

def encode (a : Application) (w : Fin (4 + a.block.k) → F) (i : Fin 10000000) : Fin 3 :=
  pack (spans a) (extend w) i.val

private theorem valid_fits {a : Application} (fits : a.block.FitsSpans a.spans)
    {z : Fin 4 → F} {w : Fin (4 + a.block.k) → F} (hw : a.block.valid z w) :
    Fits (spans a) (extend w) := by
  intro j hj
  unfold spans at hj
  by_cases small : j < 4
  · rw [List.getElem?_append_left (by simpa)] at hj
    rw [List.getElem?_replicate, ite_eq_left small] at hj
    contradiction
  rw [List.getElem?_append_right (by simp; omega), List.length_replicate] at hj
  have bound : j - 4 < a.block.k := by
    rw [← a.fits.2.2.1]
    exact (List.getElem?_eq_some_iff.mp hj).choose
  have h := fits z w hw (j - 4) bound hj
  simpa only [extend, dite_eq_left (show j < 4 + a.block.k by omega),
    Nat.add_sub_of_le (Nat.le_of_not_gt small)] using h

theorem encode_injective {a : Application} (fits : a.block.FitsSpans a.spans)
    (room : 4 * 41 + spanLanes 41 a.spans ≤ 10000000)
    {z z' : Fin 4 → F} {w w' : Fin (4 + a.block.k) → F}
    (hw : a.block.valid z w) (hw' : a.block.valid z' w')
    (eq : encode a w = encode a w') : w = w' := by
  have size : spanLanes 41 (spans a) ≤ 10000000 := by
    rw [spans, spanLanes_append]
    exact room
  have h := pack_inj _ _ _ (valid_fits fits hw) (valid_fits fits hw')
    (fun j hj => congrFun eq ⟨j, hj.trans_le size⟩)
  funext i
  have length : (spans a).length = 4 + a.block.k := by
    rw [spans, List.length_append, List.length_replicate, a.fits.2.2.1]
  simpa only [extend, dite_eq_left i.isLt] using h i.val (length.symm ▸ i.isLt)

theorem shape_bound (i : Fin 4) :
    4 * 41 + spanLanes 41 (Change.Native.shape i).spans ≤ 10000000 := by
  simp only [Shape.spans, spanLanes, List.count_append, List.count_replicate]
  by_cases h : i = 3 <;> simp only [Change.Native.shape, h, ite_true, ite_false] <;> decide

end ProtogaLattice.Akita.K30.Fresh.Arithmetic.Advice

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Advice.encode
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Advice.encode_injective
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Advice.shape_bound
