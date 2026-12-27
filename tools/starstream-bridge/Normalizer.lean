import PGLApplication

open ProtogaLattice ProtogaLattice.Exec.Circuit PGLApplication

namespace JointBridge

private abbrev L := Lin Params.v1Modulus
private abbrev R := Row Params.v1Modulus
private abbrev Values := Env Params.v1Modulus
private abbrev Term := Nat × F

private def insert (x : Term) : List Term → List Term
  | [] => [x]
  | y :: ys =>
    if x.1 < y.1 then x :: y :: ys
    else if x.1 = y.1 then (x.1, x.2 + y.2) :: ys
    else y :: insert x ys

private def incorporate (x : Term) (f : L) : L :=
  if x.1 = 0 then ⟨f.const + x.2, f.terms⟩ else ⟨f.const, insert x f.terms⟩

private def normalizeForm (f : L) : L :=
  let g := f.terms.foldr incorporate ⟨f.const, []⟩
  ⟨g.const, g.terms.filter fun x => x.2 != 0⟩

private def normalizeRow (r : R) : R :=
  ⟨normalizeForm r.a, normalizeForm r.b, normalizeForm r.c, normalizeForm r.s⟩

private def renameForm (f : Nat → Nat) (l : L) : L :=
  ⟨l.const, l.terms.map fun t => (f t.1, t.2)⟩

private def rename (f : Nat → Nat) (r : R) : R :=
  ⟨renameForm f r.a, renameForm f r.b, renameForm f r.c, renameForm f r.s⟩

private def allTerms (p : Nat → Bool) (l : L) := l.terms.all fun t => p t.1

private def allColumns (p : Nat → Bool) (r : R) : Bool :=
  allTerms p r.a && allTerms p r.b && allTerms p r.c && allTerms p r.s

private theorem insert_sum (z : Values) (x : Term) (ts : List Term) :
    ((insert x ts).map fun t => t.2 * z t.1).sum =
      x.2 * z x.1 + (ts.map fun t => t.2 * z t.1).sum := by
  induction ts with
  | nil => rfl
  | cons y ys ih =>
    unfold insert
    split_ifs with _ h
    · rfl
    · simp only [List.map_cons, List.sum_cons, h, add_mul, add_assoc]
    · rw [List.map_cons, List.sum_cons, ih, List.map_cons, List.sum_cons, add_left_comm]

private theorem fold_eval (z : Values) (h : z 0 = 1) (ts : List Term) (c : F) :
    (ts.foldr incorporate ⟨c, []⟩).eval z = c + (ts.map fun t => t.2 * z t.1).sum := by
  induction ts with
  | nil => rfl
  | cons x xs ih =>
    rw [List.foldr_cons, List.map_cons, List.sum_cons]
    rw [add_left_comm c (x.2 * z x.1), ← ih, incorporate]
    split_ifs with hx
    · simp only [Lin.eval, hx, h, mul_one, add_assoc, add_left_comm]
    · simp only [Lin.eval, insert_sum, add_left_comm]

private theorem filter_sum (z : Values) (ts : List Term) :
    (((ts.filter fun x => x.2 != 0).map fun t => t.2 * z t.1).sum) =
      (ts.map fun t => t.2 * z t.1).sum := by
  induction ts with
  | nil => rfl
  | cons x xs ih =>
    by_cases hx : x.2 = 0 <;> simp [hx, ih]

private theorem normalized (z : Values) (h : z 0 = 1) (l : L) :
    (normalizeForm l).eval z = l.eval z := by
  unfold normalizeForm
  simp only [Lin.eval, filter_sum]
  exact fold_eval z h l.terms l.const

private theorem normalize_holds (z : Values) (h : z 0 = 1) (r : R) :
    (normalizeRow r).Holds z ↔ r.Holds z :=
  Row.holds_congr (normalized z h _) (normalized z h _) (normalized z h _) (normalized z h _)

private theorem rename_eval (z w : Values) (p : Nat → Bool) (f : Nat → Nat)
    (agree : ∀ c, p c = true → z (f c) = w c) (l : L) (hl : allTerms p l = true) :
    (renameForm f l).eval z = l.eval w := by
  simp only [Lin.eval, renameForm, List.map_map, Function.comp_def]
  congr 2
  exact List.map_congr_left fun t ht => by rw [agree _ (List.all_eq_true.mp hl _ ht)]

private theorem rename_holds {z w : Values} {p : Nat → Bool} {f : Nat → Nat}
    (agree : ∀ c, p c = true → z (f c) = w c) (r : R) (hr : allColumns p r = true) :
    (rename f r).Holds z ↔ r.Holds w := by
  simp only [allColumns, Bool.and_eq_true] at hr
  obtain ⟨⟨⟨a, b⟩, c⟩, s⟩ := hr
  exact Row.holds_congr (rename_eval _ _ _ _ agree _ a) (rename_eval _ _ _ _ agree _ b)
    (rename_eval _ _ _ _ agree _ c) (rename_eval _ _ _ _ agree _ s)

private theorem placed (z : Values) (f : Nat → Nat) (r : R) :
    (rename f r).Holds z ↔ r.Holds (z ∘ f) :=
  rename_holds (p := fun _ => true) (fun _ _ => rfl) r (by simp [allColumns, allTerms])

private theorem sameColumns {z w : Values} {p : Nat → Bool} (agree : ∀ c, p c = true → z c = w c)
    (r : R) (hr : allColumns p r = true) : r.Holds z ↔ r.Holds w := by
  have key := rename_holds (f := id) agree r hr
  rwa [placed, Function.comp_id] at key

end JointBridge
