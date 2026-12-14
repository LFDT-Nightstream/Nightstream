import ProtogaLattice.Proofs.Compression.Fresh.Direct.RegisteredLanes

/-!
# Direct-assignment rows for any number of registered lanes

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 2, unit R2. The rows of
`Rows.lean` for `k` registered lanes in place of three, as the closed PR 90 generalized them: each
lane's CCS rows and uncovered width-one columns read from the packed table (`evalMatrix`), grouped
into batches (`Grouping`, `batch`), bound to the registered rows (`rowBinding`) and of bounded
degree (`degree`).
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes

open ProtogaLattice.Compression ProtogaLattice.Compression.Game Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Compression.Lib ProtogaLattice.Exec ProtogaLattice.Exec.IVC.HeterogeneousFresh
  ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Exec.Memory

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => fieldModulus
local notation "E" => Fq2 Q 2
private abbrev liftQ := algebraMap (ZMod Q) E

variable {k : ℕ} (C : RegisteredLanes k) (P : DirectProfile C.lane) {link : C.HeaderLink}
  (hdr : ∀ c, DirectProfile.DirectHeader (C.lane c) (link c))

private def addr (c : Fin k) (col : Fin (C.cols c) → Bool) :=
  P.chunkOffset c * 2 ^ P.chunkVars + (binEquiv _ col).val

private def live (c : Fin k) (col : Fin (C.cols c) → Bool) : Prop :=
  col ≠ (fun _ => false) ∧ col ∉ (C.lane c).dk.cs.pubSet ∧
    (C.lane c).lay.span.width col ≠ 0 ∧ (binEquiv _ col).val < P.directCols c

def Packed : Prop := ∀ c col, live C P c col → addr C P c col < 2 ^ P.wVars

theorem packed_of_bounds (bounds : ∀ c, P.chunkOffset c * 2 ^ P.chunkVars + P.directCols c ≤ 2 ^ P.wVars) :
    Packed C P := by
  rintro c col ⟨_, _, _, lt⟩
  exact (Nat.add_lt_add_left lt _).trans_le (bounds c)

private noncomputable def cellWeight (c : Fin k) (col : Fin (C.cols c) → Bool) (x : ℕ) : E := by
  classical
  exact if live C P c col ∧ x = addr C P c col then 1 else 0

private noncomputable def constant (c : Fin k) (col : Fin (C.cols c) → Bool) : E :=
  liftQ (toZ (P.directZ (fun _ => 0) c (hdr c).state (binEquiv _ col)))

theorem evalCell (fits : Packed C P) (W : ℕ → ZMod Q) (c : Fin k) (col : Fin (C.cols c) → Bool) :
    constant C P hdr c col + cubeSum P.wVars (fun x => liftQ (W x) * cellWeight C P c col x) =
      liftQ (toZ (P.directZ W c (hdr c).state (binEquiv _ col))) := by
  classical
  by_cases h : live C P c col
  · rcases h with ⟨hc, hp, hw, hv⟩
    have h := fits c col ⟨hc, hp, hw, hv⟩
    unfold addr at h
    simp [constant, DirectProfile.directZ, hc, hp, hw, hv, cellWeight, live, addr,
      cubeSum_eq_sum_range, h, toZ]
  · have vanish : ∀ x, cellWeight C P c col x = 0 := fun x => by simp [cellWeight, h]
    simp only [vanish, mul_zero, cubeSum_eq_sum_range, Finset.sum_const_zero, add_zero]
    unfold constant DirectProfile.directZ
    simp only [Equiv.symm_apply_apply]
    split_ifs with h0 hpub hwidth hcols
    all_goals first | rfl | exact (h ⟨h0, hpub, hwidth, hcols⟩).elim

private abbrev Selector (c : Fin k) := (Fin (C.cols c) → Bool) → E

private noncomputable def linConstant (c : Fin k) (sel : Selector C c) : E :=
  ∑ col, sel col * constant C P hdr c col

private noncomputable def linWeight (c : Fin k) (sel : Selector C c) (x : ℕ) : E :=
  ∑ col, sel col * cellWeight C P c col x

theorem evalForm (fits : Packed C P) (W : ℕ → ZMod Q) (c : Fin k) (sel : Selector C c) :
    linConstant C P hdr c sel + cubeSum P.wVars (fun x => liftQ (W x) * linWeight C P c sel x) =
      ∑ col, sel col * liftQ (toZ (P.directZ W c (hdr c).state (binEquiv _ col))) := by
  simp only [linConstant, linWeight, cubeSum_eq_sum_range, Finset.mul_sum]
  rw [Finset.sum_comm, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun col _ => ?_
  rw [← evalCell C P hdr fits, mul_add, cubeSum_eq_sum_range, Finset.mul_sum]
  congr 1
  refine Finset.sum_congr rfl fun x _ => ?_
  ring

private noncomputable def matrix (c : Fin k) (l : Fin 4) (r : ℕ) : Selector C c := fun col =>
  if h : r < 2 ^ (6 + 19) then
    liftQ ((C.lane c).dk.cs.toSpec.M l ((binEquiv _).symm ⟨r, h⟩) col)
  else 0

theorem evalMatrix (fits : Packed C P) (W : ℕ → ZMod Q) (c : Fin k) (l : Fin 4)
    (r : Fin (2 ^ (6 + 19))) :
    linConstant C P hdr c (matrix C c l r.val) +
      cubeSum P.wVars (fun x => liftQ (W x) * linWeight C P c (matrix C c l r.val) x) =
      liftQ (toZ ((C.lane c).dk.cs.mulVecC l (P.directZ W c (hdr c).state) r)) := by
  rw [evalForm C P hdr fits]
  have h := FqCCS.toZ_mulVecC (C.lane c).dk.cs l (P.directZ W c (hdr c).state) ((binEquiv _).symm r)
  rw [Equiv.apply_symm_apply] at h
  rw [h]
  simp [matrix, FieldCCS.mulVec, map_sum]

structure Grouping (k groups : ℕ) where
  n : Fin groups → ℕ
  d : Fin groups → ℕ
  m : Fin groups → ℕ
  run : ∀ g, Fin (m g) → Fin k
  group : Fin k → Fin groups
  localIndex : ∀ c, Fin (m (group c))
  routes : ∀ g j, group (run g j) = g
  covers : ∀ c, run (group c) (localIndex c) = c
  hasLane : Fin k → Bool

variable {groups : ℕ} (S : Grouping k groups)

private def slots {α : Type} [Zero α] (lane : Bool) (v : α) (matrices : Fin 4 → α) : Fin 5 → α :=
  if lane then Fin.cons v matrices else Fin.snoc matrices 0

private def matIndex (lane : Bool) (l : Fin 4) : Fin 5 :=
  if lane then l.succ else l.castSucc

theorem slots_mat {α : Type} [Zero α] (flag : Bool) (v : α) (matrix : Fin 4 → α) (l : Fin 4) :
    slots flag v matrix (matIndex flag l) = matrix l := by cases flag <;> simp [slots, matIndex]

private def mask (c : Fin k) (i : ℕ) : E := if P.isLane c i then 1 else 0

private noncomputable def laneSelect (c : Fin k) (r : ℕ) : Selector C c := fun col =>
  if P.isLane c r ∧ (binEquiv _ col).val = r then 1 else 0

private noncomputable def selector (c : Fin k) (e : Fin 5) (r : ℕ) : Selector C c :=
  slots (S.hasLane c) (laneSelect C P c r) (fun l => matrix C c l r) e

noncomputable def weights (c : Fin k) (e : Fin 5) (r x : ℕ) : E :=
  linWeight C P c (selector C P S c e r) x

private noncomputable def ccsPoly {m : ℕ} (j : Fin m) (c : Fin k) :
    MvPolynomial (Fin m × Option (Fin 5)) E :=
  (((C.lane c).dk.cs.terms).map fun t => MvPolynomial.C (liftQ (toZ t.1)) *
    (t.2.map fun l => MvPolynomial.X (j, some (matIndex (S.hasLane c) l))).prod).sum

private noncomputable def lanePoly {m : ℕ} (j : Fin m) (c : Fin k) :
    MvPolynomial (Fin m × Option (Fin 5)) E :=
  if S.hasLane c then
    let z := MvPolynomial.X (j, some 0)
    MvPolynomial.X (j, none) * (z * (z ^ 2 - 1))
  else 0

noncomputable def batch (g : Fin groups) : DirectBatch E k 5 where
  n := S.n g
  d := S.d g
  members := S.m g
  run := S.run g
  known p i := p.2.elim (mask C P (S.run g p.1) i) fun e =>
    linConstant C P hdr (S.run g p.1) (selector C P S (S.run g p.1) e i)
  lane j := lanePoly S j (S.run g j)
  ccs j := ccsPoly C S j (S.run g j)

private noncomputable abbrev colsAt (W : ℕ → ZMod Q) (g : Fin groups) :=
  (batch C P hdr S g).columns P.wVars (fun x => liftQ (W x)) (weights C P S)

theorem namedMatrix (fits : Packed C P) (W : ℕ → ZMod Q) (g : Fin groups)
    (j : Fin (S.m g)) (l : Fin 4) (r : Fin (2 ^ (6 + 19))) :
    colsAt C P hdr S W g (j, some (matIndex (S.hasLane (S.run g j)) l)) r.val =
      liftQ (toZ ((C.lane (S.run g j)).dk.cs.mulVecC l
        (P.directZ W (S.run g j) (hdr (S.run g j)).state) r)) := by
  let c := S.run g j
  let sel := selector C P S c (matIndex (S.hasLane c) l) r.val
  change linConstant C P hdr c sel + cubeSum P.wVars (fun x => liftQ (W x) * linWeight C P c sel x) = _
  have hs : sel = matrix C c l r.val := slots_mat _ _ _ _
  rw [hs]
  exact evalMatrix C P hdr fits W (S.run g j) l r

theorem realRow (fits : Packed C P) (W : ℕ → ZMod Q) (g : Fin groups)
    (j : Fin (S.m g)) (r : Fin (2 ^ (6 + 19))) :
    (batch C P hdr S g).residual ((batch C P hdr S g).ccs j) (colsAt C P hdr S W g) r.val =
      liftQ (toZ ((C.lane (S.run g j)).dk.cs.rowValC (P.directZ W (S.run g j) (hdr (S.run g j)).state) r)) := by
  change (MvPolynomial.eval fun p => colsAt C P hdr S W g p r.val) (ccsPoly C S j (S.run g j)) = _
  simp only [ccsPoly, FqCCS.rowValC, toZ_list_sum, toZ_list_prod, toZ_mul, map_list_sum,
    map_list_prod, List.map_map, Function.comp_def, map_mul, MvPolynomial.eval_C,
    MvPolynomial.eval_X, namedMatrix C P hdr S fits]

theorem namedLane (fits : Packed C P) (W : ℕ → ZMod Q) (g : Fin groups)
    (j : Fin (S.m g)) (flag : S.hasLane (S.run g j) = true)
    (col : Fin (C.cols (S.run g j)) → Bool) (used : P.isLane (S.run g j) (binEquiv _ col).val = true) :
    colsAt C P hdr S W g (j, some 0) (binEquiv _ col).val =
      liftQ (toZ (P.directZ W (S.run g j) (hdr (S.run g j)).state (binEquiv _ col))) := by
  let c := S.run g j
  let sel := selector C P S c 0 (binEquiv _ col).val
  change linConstant C P hdr c sel + cubeSum P.wVars (fun x => liftQ (W x) * linWeight C P c sel x) = _
  dsimp only [c, sel]
  rw [evalForm C P hdr fits]
  simp only [selector, flag, slots, ite_true, Fin.cons_zero, laneSelect, used, true_and]
  simp only [Fin.val_inj, EmbeddingLike.apply_eq_iff_eq, ite_mul, one_mul, zero_mul, sum_ite_eq', mem_univ, ite_true]

theorem realLane (fits : Packed C P) (W : ℕ → ZMod Q) (g : Fin groups)
    (j : Fin (S.m g)) (flag : S.hasLane (S.run g j) = true)
    (col : Fin (C.cols (S.run g j)) → Bool) (used : P.isLane (S.run g j) (binEquiv _ col).val = true) :
    let z := toZ (P.directZ W (S.run g j) (hdr (S.run g j)).state (binEquiv _ col))
    (batch C P hdr S g).residual ((batch C P hdr S g).lane j) (colsAt C P hdr S W g) (binEquiv _ col).val =
      liftQ (z * (z ^ 2 - 1)) := by
  dsimp only
  change (MvPolynomial.eval fun p => colsAt C P hdr S W g p (binEquiv _ col).val)
    (lanePoly S j (S.run g j)) = _
  simp only [lanePoly, flag, ite_true, map_mul, map_sub, map_pow, map_one, MvPolynomial.eval_X,
    namedLane C P hdr S fits W g j flag col used]
  change (mask C P _ _ + 0) * _ = _
  simp [mask, used]

/-- Matrix row bounds, nonempty CCS terms and coverage of each active lane selector (DR-034). -/
structure Supports : Prop where
  matrix : ∀ c l cell, cell ∈ (C.lane c).dk.cs.mats l → cell.row.val < 2 ^ S.n (S.group c)
  terms : ∀ c t, t ∈ (C.lane c).dk.cs.terms → t.2 ≠ []
  lane : ∀ c i, i < P.directCols c → P.isLane c i = true → S.hasLane c = true ∧ i < 2 ^ S.n (S.group c)

theorem rowPastEnd (support : Supports C P S) (c : Fin k)
    (z : Fin (2 ^ C.cols c) → Fin Q) (r : Fin (2 ^ (6 + 19))) (past : ¬r.val < 2 ^ S.n (S.group c)) :
    (C.lane c).dk.cs.rowValC z r = 0 := by
  have empty (l : Fin 4) : ((C.lane c).dk.cs.mats l).filter (fun a => decide (a.row = r)) = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro cell mem
    simp only [decide_eq_true_eq]
    intro hr
    exact past (hr ▸ support.matrix c l cell mem)
  have zero (l : Fin 4) : (C.lane c).dk.cs.mulVecC l z r = 0 := by
    exact congrArg (List.foldr (fun cell acc => cell.val * z cell.col + acc) 0) (empty l)
  unfold FqCCS.rowValC
  apply List.sum_eq_zero
  intro term h
  obtain ⟨t, ht, rfl⟩ := List.mem_map.mp h
  cases hls : t.2 with
  | nil => exact (support.terms c t ht hls).elim
  | cons l ls => simp [zero]

theorem rowBinding (fits : Packed C P) (support : Supports C P S) :
    C.RowBinding P hdr (batch C P hdr S) S.group (weights C P S) where
  ccs W c r := by
    let g := S.group c
    let j := S.localIndex c
    refine ⟨j, S.covers c, ?_⟩
    change _ = if r.val < 2 ^ S.n g then (batch C P hdr S g).residual
        ((batch C P hdr S g).ccs j) (colsAt C P hdr S W g) r.val else 0
    split_ifs with lt
    · rw [realRow C P hdr S fits W g j r]
      change _ = liftQ (toZ ((C.lane (S.run (S.group c) (S.localIndex c))).dk.cs.rowValC _ r))
      exact congrArg (fun q => liftQ (toZ ((C.lane q).dk.cs.rowValC
        (P.directZ W q (hdr q).state) r))) (S.covers c).symm
    · rw [rowPastEnd C P S support c _ r lt, toZ_zero, map_zero]
  lane W c col _ _ used inside := by
    let g := S.group c
    let j := S.localIndex c
    refine ⟨j, S.covers c, ?_⟩
    have info := support.lane c _ inside used
    dsimp only
    change _ = if (binEquiv _ col).val < 2 ^ S.n g then (batch C P hdr S g).residual
        ((batch C P hdr S g).lane j) (colsAt C P hdr S W g) (binEquiv _ col).val else 0
    rw [ite_eq_left info.2]
    have bridge (i : Fin k) (id : S.run g j = i) (v : Fin (C.cols i) → Bool)
        (present : S.hasLane i = true) (on : P.isLane i (binEquiv _ v).val = true) :
        let z := toZ (P.directZ W i (hdr i).state (binEquiv _ v))
        (batch C P hdr S g).residual ((batch C P hdr S g).lane j)
          (colsAt C P hdr S W g) (binEquiv _ v).val = liftQ (z * (z ^ 2 - 1)) := by
      subst i
      exact realLane C P hdr S fits W g j present v on
    exact (bridge c (S.covers c) col info.1 used).symm

theorem list_degree {σ : Type} (ts : List (MvPolynomial σ E)) {d : ℕ}
    (h : ∀ t ∈ ts, t.totalDegree ≤ d) : ts.sum.totalDegree ≤ d := by
  induction ts with
  | nil => simp
  | cons t ts ih =>
    rw [List.sum_cons]
    exact (MvPolynomial.totalDegree_add _ _).trans
      (max_le (h _ (by simp)) (ih (fun u hu => h u (by simp [hu]))))

theorem prod_vars_degree {σ : Type} (ls : List (Fin 4)) (x : Fin 4 → σ) :
    ((ls.map fun l => (MvPolynomial.X (x l) : MvPolynomial σ E)).prod).totalDegree ≤ ls.length := by
  induction ls with
  | nil => simp
  | cons l ls ih =>
    rw [List.map_cons, List.prod_cons, List.length_cons]
    exact (MvPolynomial.totalDegree_mul _ _).trans (by simpa [Nat.add_comm] using ih)

theorem ccs_degree {m : ℕ} (j : Fin m) (c : Fin k)
    (d : ℕ) (degree : ∀ t ∈ (C.lane c).dk.cs.terms, t.2.length ≤ d) :
    (ccsPoly C S j c).totalDegree ≤ d := by
  unfold ccsPoly
  apply list_degree
  intro p hp
  obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hp
  apply (MvPolynomial.totalDegree_mul _ _).trans
  simp only [MvPolynomial.totalDegree_C, zero_add]
  exact (prod_vars_degree _ _).trans (degree t ht)

theorem lane_degree {m : ℕ} (j : Fin m) (c : Fin k) :
    (lanePoly S j c).totalDegree ≤ 4 := by
  unfold lanePoly
  split_ifs
  · apply (MvPolynomial.totalDegree_mul _ _).trans
    change _ + _ ≤ 1 + 3
    apply Nat.add_le_add (MvPolynomial.totalDegree_X _).le
    apply (MvPolynomial.totalDegree_mul _ _).trans
    change _ + _ ≤ 1 + 2
    apply Nat.add_le_add (MvPolynomial.totalDegree_X _).le
    apply (MvPolynomial.totalDegree_sub _ _).trans
    simp
  · simp

theorem degree (g : Fin groups) (laneDeg : 5 ≤ S.d g)
    (ccsDeg : ∀ j t, t ∈ (C.lane (S.run g j)).dk.cs.terms → t.2.length < S.d g) :
    (batch C P hdr S g).Degree := by
  intro γ β
  unfold DirectBatch.combination
  apply (MvPolynomial.totalDegree_mul _ _).trans
  simp only [MvPolynomial.totalDegree_X]
  apply Nat.le_trans (Nat.add_le_add_left (MvPolynomial.totalDegree_finsetSum_le (d := S.d g - 1) ?_) 1)
  · change 1 + (S.d g - 1) ≤ S.d g
    omega
  · intro j _
    apply (MvPolynomial.totalDegree_mul _ _).trans
    simp only [MvPolynomial.totalDegree_C, zero_add]
    apply (MvPolynomial.totalDegree_add _ _).trans
    apply max_le
    · apply (MvPolynomial.totalDegree_rename_le _ _).trans
      exact (lane_degree S j _).trans (by omega)
    · apply (MvPolynomial.totalDegree_mul _ _).trans
      simp only [MvPolynomial.totalDegree_C, zero_add]
      apply (MvPolynomial.totalDegree_rename_le _ _).trans
      exact ccs_degree C S j _ _ (fun t ht => by have := ccsDeg j t ht; omega)

end ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes
