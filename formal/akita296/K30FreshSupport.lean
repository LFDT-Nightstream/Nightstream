import K30FreshMask

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30.Fresh.Arithmetic

variable {K : Type} [Field K] {m n : ℕ}

private def pad (x : Fin n → K) : Fin (n + 1) → K := Fin.cons 0 x

private def eliminate (p x : Fin (n + 1) → K) : Fin n → K :=
  let c := x 0 / p 0
  let row := Vector.ofFn fun i : Fin n => x i.succ - c * p i.succ
  fun i => row[i.val]

private theorem dot_pad (x : Fin n → K) (a : Fin (n + 1) → K) :
    dot (pad x) a = dot x (Fin.tail a) := by
  simp [dot, Fin.sum_univ_succ, pad, Fin.tail]

private theorem dot_eliminate (p x a : Fin (n + 1) → K) (hp : p 0 ≠ 0) (hz : dot p a = 0) :
    dot (eliminate p x) (Fin.tail a) = dot x a := by
  have h : pad (eliminate p x) = x - (x 0 / p 0) • p := by
    funext i
    cases i using Fin.cases
    · simp [pad, div_mul_cancel₀ _ hp]
    · simp [pad, eliminate]
  rw [← dot_pad, h]
  simp only [dot, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, sub_mul, mul_assoc,
    Finset.sum_sub_distrib, ← Finset.mul_sum] at hz ⊢
  rw [hz, mul_zero, sub_zero]

variable [DecidableEq K]

def compressRows : {n : ℕ} → List (Fin n → K) → List (Fin n → K)
  | 0, _ => []
  | _ + 1, xs =>
    match xs.find? (fun x => x 0 != 0) with
    | none => (compressRows (xs.map Fin.tail)).map pad
    | some p => p :: (compressRows (xs.map (eliminate p))).map pad

theorem compressRows_length (xs : List (Fin n → K)) : (compressRows xs).length ≤ n := by
  induction n with
  | zero => simp [compressRows]
  | succ n ih =>
    rw [compressRows]
    split
    · simp only [List.length_map]
      exact (ih _).trans (Nat.le_succ _)
    · simpa only [List.length_cons, List.length_map] using Nat.succ_le_succ (ih _)

theorem compressRows_iff (xs : List (Fin n → K)) (a : Fin n → K) :
    (∀ x ∈ compressRows xs, dot x a = 0) ↔ ∀ x ∈ xs, dot x a = 0 := by
  induction n with
  | zero => simp [compressRows, dot]
  | succ n ih =>
    rw [compressRows]
    split
    next h =>
      simp only [List.forall_mem_map, dot_pad, ih]
      have hz : ∀ x ∈ xs, x 0 = 0 := by simpa using List.find?_eq_none.mp h
      have eq (x) (hx : x ∈ xs) : dot x a = dot (Fin.tail x) (Fin.tail a) := by
        rw [dot, Fin.sum_univ_succ, hz x hx, zero_mul, zero_add]
        rfl
      exact forall_congr' fun x => forall_congr' fun hx => by rw [eq x hx]
    next p h =>
      simp only [List.forall_mem_cons, List.forall_mem_map, dot_pad, ih]
      have hp : p 0 ≠ 0 := by simpa using List.find?_some h
      refine ⟨fun ⟨hz, hall⟩ x hx => ?_, fun hall => ?_⟩
      · rw [← dot_eliminate p x a hp hz]
        exact hall x hx
      · have hz := hall p (List.mem_of_find?_eq_some h)
        exact ⟨hz, fun x hx => (dot_eliminate p x a hp hz).trans (hall x hx)⟩

private def suffixWires (z : Fin n → Wire K (m + 1)) : Fin n → Wire K m :=
  fun j => Fin.tail (z j)

private def branchWeights (z : Fin n → Wire K (m + 1)) (b : Bool)
    (w : Fin n → K) : Fin n → K :=
  fun j => w j * (if b then z j 0 else 1 - z j 0)

omit [DecidableEq K] in
private theorem dot_branch (z : Fin n → Wire K (m + 1)) (w : Fin n → K)
    (b : Bool) (i : Cube m) :
    dot w (fun j => feature (z j) (Fin.cons b i)) =
      dot (branchWeights z b w) (fun j => feature (suffixWires z j) i) := by
  simp [dot, feature, Fin.prod_univ_succ, suffixWires, Fin.tail, branchWeights, mul_assoc]

private def successors (z : Fin n → Wire K (m + 1)) (xs : List (Fin n → K)) :=
  compressRows (xs.map (branchWeights z false) ++ xs.map (branchWeights z true))

private def vanishes : {m : ℕ} → (Fin n → Wire K m) → List (Fin n → K) → Bool
  | 0, _, xs => xs.all fun w => (∑ j, w j) == 0
  | _ + 1, z, xs => vanishes (suffixWires z) (successors z xs)

private theorem vanishes_iff (z : Fin n → Wire K m) (xs : List (Fin n → K)) :
    vanishes z xs = true ↔ ∀ i : Cube m, ∀ w ∈ xs, dot w (fun j => feature (z j) i) = 0 := by
  induction m generalizing xs with
  | zero => simp [vanishes, List.all_eq_true, dot, feature]
  | succ m ih =>
    rw [vanishes, ih]
    simp only [successors, compressRows_iff, List.forall_mem_append, List.forall_mem_map,
      ← dot_branch]
    constructor
    · intro h i
      rw [← Fin.cons_self_tail i]
      cases i 0
      · exact (h _).1
      · exact (h _).2
    · exact fun h i => ⟨h (Fin.cons false i), h (Fin.cons true i)⟩

@[instance_reducible] def cubeOrder (m : ℕ) : LinearOrder (Cube m) :=
  LinearOrder.lift' List.ofFn List.ofFn_injective

private theorem cons_le (b c : Bool) (i k : Cube m)
    (h : b < c ∨ b = c ∧ (cubeOrder m).le i k) :
    (cubeOrder (m + 1)).le (Fin.cons b i) (Fin.cons c k) := by
  change List.ofFn (Fin.cons b i : Cube (m + 1)) ≤ List.ofFn (Fin.cons c k : Cube (m + 1))
  simp only [List.ofFn_succ, Fin.cons_zero, Fin.cons_succ]
  rcases h with lt | ⟨rfl, le⟩
  · exact le_of_lt (List.Lex.rel lt)
  · exact List.cons_le_cons b le

def firstSupport : {m : ℕ} → (Fin n → Wire K m) → (Fin n → K) → Option (Cube m)
  | 0, _, w => if (∑ j, w j) = 0 then none else some Fin.elim0
  | _ + 1, z, w =>
    let b := vanishes (suffixWires z) [branchWeights z false w]
    (firstSupport (suffixWires z) (branchWeights z b w)).map (Fin.cons b)

private theorem choose_true (z : Fin n → Wire K (m + 1)) (w : Fin n → K) :
    vanishes (suffixWires z) [branchWeights z false w] = true ↔
      ∀ i : Cube m, dot w (fun j => feature (z j) (Fin.cons false i)) = 0 := by
  simp [vanishes_iff, dot_branch]

theorem firstSupport_none_iff (z : Fin n → Wire K m) (w : Fin n → K) :
    firstSupport z w = none ↔ ∀ i, (∑ j, w j * feature (z j) i) = 0 := by
  change _ ↔ ∀ i, dot w (fun j => feature (z j) i) = 0
  induction m generalizing w with
  | zero => simp [firstSupport, feature, dot]
  | succ m ih =>
    rw [firstSupport, Option.map_eq_none_iff, ih]
    simp only [← dot_branch]
    refine ⟨fun h i => ?_, fun h i => h _⟩
    cases hb : vanishes (suffixWires z) [branchWeights z false w] with
    | false =>
      rw [hb] at h
      exact (Bool.noConfusion (hb.symm.trans ((choose_true z w).mpr h)))
    | true =>
      rw [hb] at h
      rw [← Fin.cons_self_tail i]
      cases i 0
      · exact (choose_true z w).mp hb _
      · exact h _

theorem firstSupport_spec (z : Fin n → Wire K m) (w : Fin n → K) {i : Cube m}
    (hp : firstSupport z w = some i) :
    (∑ j, w j * feature (z j) i) ≠ 0 ∧
      ∀ k, (∑ j, w j * feature (z j) k) ≠ 0 → (cubeOrder m).le i k := by
  change dot w (fun j => feature (z j) i) ≠ 0 ∧
    ∀ k, dot w (fun j => feature (z j) k) ≠ 0 → (cubeOrder m).le i k
  induction m generalizing w with
  | zero =>
    refine ⟨?_, fun k _ => ?_⟩
    · simp [firstSupport, feature, dot] at hp ⊢
      exact hp.1
    · rw [Subsingleton.elim i k]
      exact (cubeOrder 0).le_refl _
  | succ m ih =>
    rw [firstSupport, Option.map_eq_some_iff] at hp
    obtain ⟨u, hu, rfl⟩ := hp
    obtain ⟨nz, least⟩ := ih _ _ hu
    rw [dot_branch]
    refine ⟨nz, fun k => ?_⟩
    rw [← Fin.cons_self_tail k]
    intro hk
    apply cons_le
    by_cases same : vanishes (suffixWires z) [branchWeights z false w] = k 0
    · rw [← same, dot_branch] at hk
      exact Or.inr ⟨same, least _ hk⟩
    left
    cases hb : vanishes (suffixWires z) [branchWeights z false w] <;>
      cases hc : k 0 <;> simp [hb, hc] at same ⊢
    rw [hc] at hk
    exact (hk ((choose_true z w).mp hb _)).elim

end ProtogaLattice.Akita.K30.Fresh.Arithmetic

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.compressRows
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.compressRows_length
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.compressRows_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.cubeOrder
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.firstSupport
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.firstSupport_none_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.firstSupport_spec
