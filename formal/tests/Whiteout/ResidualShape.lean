import tests.Whiteout.ResidualProof

/-! # Indices and sizes of the residual rows -/

namespace Whiteout.Residual

variable {K : Type} {n : ℕ}

def Affine.indices (a : Affine K) : List ℕ := a.terms.map fun t => t.1.val

structure ProductLayout where
  pairs : List (ℕ × List ℕ)
  target : List ℕ

def ProductRow.layout (q : ProductRow K) : ProductLayout :=
  ⟨(q.first :: q.rest).map fun t => (t.pad.val, t.y.indices), q.z.indices⟩

private theorem indices_accumulate (init : Affine K) (step : Affine K → Fin n → Affine K)
    (f : Fin n → List ℕ) (h : ∀ a i, (step a i).indices = a.indices ++ f i) :
    (accumulate init step).indices = init.indices ++ (List.ofFn f).flatten := by
  suffices go : ∀ (l : List (Fin n)) (a : Affine K),
      (l.foldl step a).indices = a.indices ++ (l.map f).flatten by
    simp only [accumulate, go, List.map_ofFn, Function.comp_id]
  intro l
  induction l with
  | nil => simp
  | cons i is ih =>
    intro a
    rw [List.foldl_cons, ih, h, List.map_cons, List.flatten_cons, List.append_assoc]

variable [Field K]

private theorem indices_slot (wire : Slots K) (i : Fin 359) :
    (slot wire i).indices = [i.val] := rfl

private theorem indices_scale (a : Affine K) (k : K) :
    (a.scale k).indices = a.indices := by
  simp only [Affine.indices, Affine.scale, List.map_map, Function.comp_def]

private theorem indices_addScaled (a b : Affine K) (k : K) :
    (a.addScaled b k).indices = a.indices ++ b.indices := by
  rw [← indices_scale b k]
  exact List.map_append

private theorem indices_powers (init : Affine K) (start ratio : K)
    (step : Affine K → Fin n → K → Affine K) (f : Fin n → List ℕ)
    (h : ∀ a i w, (step a i w).indices = a.indices ++ f i) :
    (powers init start ratio step).indices = init.indices ++ (List.ofFn f).flatten := by
  induction n generalizing init start with
  | zero => simp [powers_zero]
  | succ n ih =>
    rw [powers_succ, ih _ _ _ (fun i => f i.succ) (fun c i w => h c i.succ w), h,
      List.ofFn_succ (f := f), List.flatten_cons, List.append_assoc]

private theorem indices_freshClaim (wire : Slots K) (d : Draw K n) (t : Fin n → Tail (Fin 359)) :
    (freshClaim wire d t).indices =
      (List.ofFn (fun i => (List.ofFn (fun j => [(t i j).val])).flatten)).flatten := by
  unfold freshClaim
  rw [indices_accumulate _ _ (fun i => (List.ofFn (fun j => [(t i j).val])).flatten)]
  · rfl
  · intro a i
    unfold freshStep
    rw [indices_scale, indices_powers _ _ _ _ (fun j => [(t i j).val])]
    intro c j w
    rw [indices_addScaled, indices_slot]

private theorem indices_jointClaim (wire : Slots K) (mu omega : K) :
    (jointClaim wire mu omega).indices = List.range' 287 15 := by
  unfold jointClaim
  rw [indices_powers _ _ _ _ (fun i =>
      (List.ofFn (fun j => [((decode id).named i j).val])).flatten)]
  · rfl
  · intro a i w
    rw [indices_powers _ _ _ _ (fun j => [((decode id).named i j).val])]
    intro c j v
    rw [indices_addScaled, indices_slot]

theorem affine_layout (p : Inputs K) (g : K) (wire : Slots K) :
    (mainClaim wire p g).indices = List.range' 287 59 ++ [358] := by
  unfold mainClaim
  rw [indices_addScaled, indices_slot, indices_accumulate _ _ (fun i =>
    [((decode id).quadratic i 0).val, ((decode id).quadratic i 1).val]), indices_jointClaim]
  · rfl
  · intro c i
    simp only [mainStep, indices_addScaled, indices_slot, indices_scale, List.append_assoc]
    rfl

theorem wasm_layout (wire : Slots K) (d : Draw K 21) :
    (freshClaim wire d (decode id).wasm).indices = List.range 147 := by
  rw [indices_freshClaim]
  rfl

theorem interleaving_layout (wire : Slots K) (d : Draw K 20) :
    (freshClaim wire d (decode id).interleaving).indices = List.range' 147 140 := by
  rw [indices_freshClaim]
  rfl

def auxLayout (n a : ℕ) : List ProductLayout :=
  [⟨[(n, [n])], [a]⟩,
   ⟨[(n + 4, [n + 4])], [a + 1]⟩,
   ⟨[(a + 1, [a + 1])], [a + 2]⟩,
   ⟨[(a + 2, [a + 1])], [a + 3]⟩]

def terminalPairs (n a : ℕ) : List (ℕ × List ℕ) :=
  [(n, [a]), (n + 1, [n + 2]), (n + 4, [a + 3])]

def productLayout : List ProductLayout :=
  auxLayout 287 346 ++ auxLayout 292 350 ++
    [⟨terminalPairs 287 346 ++ terminalPairs 292 350, List.range 147 ++ [290, 295]⟩] ++
  auxLayout 297 354 ++ [⟨terminalPairs 297 354, List.range' 147 140 ++ [300]⟩]

theorem build_layout (p : Inputs K) (eq : Fin 2 → K) (g : K) (wire : Slots K) :
    (build p eq g wire).affine.indices = List.range' 287 59 ++ [358] ∧
    (build p eq g wire).products.map ProductRow.layout = productLayout := by
  refine ⟨affine_layout p g wire, ?_⟩
  simp only [build, List.map_append, List.map_cons, List.map_nil, ProductRow.layout,
    batch, combine, indices_addScaled, wasm_layout, interleaving_layout]
  rfl

theorem build_counts (p : Inputs K) (eq : Fin 2 → K) (g : K) (wire : Slots K) :
    (build p eq g wire).products.length = 14 ∧
    ((build p eq g wire).products.map fun q => q.rest.length + 1) =
      [1, 1, 1, 1, 1, 1, 1, 1, 6, 1, 1, 1, 1, 3] := by
  exact ⟨rfl, rfl⟩

def registeredOperands : List ℕ :=
  (List.range 3).flatMap fun i =>
    let n := 287 + 5 * i
    let a := 346 + 4 * i
    [n, n + 4, a + 1, a + 2, n + 1]

def Relation.firstUses (rel : Relation K) : List ℕ :=
  ((rel.products.map ProductRow.layout).flatMap fun row => row.pairs.map Prod.fst).eraseDups

theorem operand_shape (p : Inputs K) (eq : Fin 2 → K) (g : K) (wire : Slots K) :
    (build p eq g wire).firstUses =
      [287, 291, 347, 348, 292, 296, 351, 352, 288, 293, 297, 301, 355, 356, 298] ∧
    (build p eq g wire).firstUses.Perm registeredOperands := by
  unfold Relation.firstUses
  rw [(build_layout p eq g wire).2]
  exact ⟨rfl, by decide⟩

def ProductLayout.Ordered (l : ProductLayout) : Prop :=
  l.target.Pairwise (· < ·) ∧ ∀ y ∈ l.pairs, y.2.Pairwise (· < ·)

private theorem ordered_layout : ∀ l ∈ productLayout, l.Ordered := by
  simp [productLayout, auxLayout, terminalPairs, ProductLayout.Ordered, List.pairwise_append,
    List.pairwise_lt_range, List.pairwise_lt_range']
  grind

theorem ordered_rows (p : Inputs K) (eq : Fin 2 → K) (g : K) (wire : Slots K) :
    (build p eq g wire).affine.indices.Pairwise (· < ·) ∧
    ∀ q ∈ (build p eq g wire).products, q.layout.Ordered := by
  obtain ⟨affine, products⟩ := build_layout p eq g wire
  rw [affine]
  constructor
  · rw [List.pairwise_append]
    refine ⟨List.pairwise_lt_range', List.pairwise_singleton _ _, ?_⟩
    simp only [List.mem_range'_1, List.mem_singleton]
    omega
  · intro q h
    apply ordered_layout
    rw [← products]
    exact List.mem_map.mpr ⟨q, h, rfl⟩

end Whiteout.Residual
