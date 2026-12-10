import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Block
import ProtogaLattice.Implementation.Nebula.Circuit.MemorySize
import ProtogaLattice.Implementation.Nebula.Circuit.FreeApp

/-!
# The whole-run block's size

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. The whole-run block's
columns and rows, check by check, with `MemorySize.lean`'s counts: the words, the two state
digests' and each step's three checks.

* `RunBlock.block_sized`: the block's own columns and rows (`RunBlock.blockColumns`,
  `RunBlock.blockRows`).
* `Shape.polySize_eq`, `Shape.chainSize_eq`, `Shape.memoryRows_length`: each memory row is
  `x · y + z` and takes no column, the ops chain's columns, and the memory rows' count.
* `RunBlock.blockColumns_eq`, `RunBlock.blockRows_eq`: both counts in closed form for any
  geometry, application and `n`.
* `RunBlock.small_sized`: one step on Starstream's Small geometry with the free application of 47
  state words.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory
open Circuit FormalCircuit

local notation "Q" => fieldModulus

namespace RunBlock

variable (p : Geometry) (app : PortApp p)

/-- The columns of a run state digest's check. -/
def stateSize (appWords carry : ℕ → ℕ) : ℕ :=
  blockProducts (stateBlocks p app appWords carry) +
    150 * chunkCount ((stateBlocks p app appWords carry).map List.length)

/-- The columns of the ops chain's check. -/
def chainSize : ℕ :=
  blockProducts (chainBlocks p) + 150 * chunkCount ((chainBlocks p).map List.length)

/-- The columns of the challenge transcript's check. -/
def etaSize : ℕ :=
  blockProducts (etaBlocks p) + (150 * chunkCount ((etaBlocks p).map List.length) + 300)

/-- The columns of the compiled polynomial rows. -/
def polySize : ℕ := ((RunRows.polyRows p app).map zeroCols).sum

/-- The columns of a step's three checks, in order. -/
def stepColumns : List ℕ := [chainSize p, etaSize p, polySize p app]

/-- The rows of a step's three checks, in order: one more row per assert. -/
def stepRows : List ℕ :=
  [chainSize p + 4, etaSize p + 3, polySize p app + (RunRows.polyRows p app).length]

variable (n : ℕ)

/-- The columns of the checks of a block of `n` steps, in order. -/
def checkColumns : List ℕ :=
  stateSize p app (RunWords.appIn p) RunWords.carryIn ::
    stateSize p app (RunWords.appOut p app.toAppShape) RunWords.carryOut ::
    (List.replicate n (stepColumns p app)).flatten

/-- The rows of the checks of a block of `n` steps, in order. -/
def checkRows : List ℕ :=
  (stateSize p app (RunWords.appIn p) RunWords.carryIn + 4) ::
    (stateSize p app (RunWords.appOut p app.toAppShape) RunWords.carryOut + 4) ::
    (List.replicate n (stepRows p app)).flatten

/-- The checks of steps `j, …, j + m − 1` take `m` times a step's columns and rows. -/
theorem stepsChecks_sized : ∀ (m j : ℕ),
    (listFC ((List.range' j m).flatMap (stepChecks p app n))).Sized
      (m * (stepColumns p app).sum) (m * (stepRows p app).sum)
  | 0, _ => (pureFC_sized _).congr (by simp) (by simp)
  | m + 1, j => by
    rw [List.range'_succ, List.flatMap_cons]
    simp only [stepChecks, List.cons_append, List.nil_append]
    refine (MemoryApp.listFC_sized_cons (digestCheck_sized _ _ _)
      (MemoryApp.listFC_sized_cons (etaCheck_sized _ _ _)
        (MemoryApp.listFC_sized_cons (MemoryApp.constraintsChecks_sized _ _)
          (stepsChecks_sized m (j + 1))))).congr ?_ ?_
    · simp only [stepColumns, List.sum_cons, List.sum_nil, chainSize, etaSize, polySize]
      ring
    · simp only [stepRows, List.sum_cons, List.sum_nil, chainSize, etaSize, polySize]
      ring

theorem program_sized :
    (program p app n).Sized (checkColumns p app n).sum (checkRows p app n).sum := by
  rw [program, checks, List.range_eq_range']
  refine (MemoryApp.listFC_sized_cons (digestCheck_sized _ _ _)
    (MemoryApp.listFC_sized_cons (digestCheck_sized _ _ _) (stepsChecks_sized p app n n 0))).congr ?_ ?_
  · simp only [checkColumns, List.sum_cons, List.sum_flatten, List.map_replicate,
      List.sum_replicate, smul_eq_mul, stateSize]
  · simp only [checkRows, List.sum_cons, List.sum_flatten, List.map_replicate,
      List.sum_replicate, smul_eq_mul, stateSize]

/-- The block's own columns: the witness words, then the checks'. -/
def blockColumns : ℕ := wordCount p app n + (checkColumns p app n).sum

/-- The block's rows. -/
def blockRows : ℕ := (checkRows p app n).sum

theorem block_sized : (block p app n).k = blockColumns p app n ∧
    (block p app n).rows.length = blockRows p app n :=
  ⟨congrArg (wordCount p app n + ·) ((program_sized p app n).width _),
    (program_sized p app n).rows _⟩

end RunBlock

/-! ### Polynomials that compile to one row -/

namespace Shape

/-- A polynomial that compiles to one row and no column: `x · y + z` with linear `x`, `y` and `z`
(`bilinearForm`). -/
def Bilinear (e : Expr) : Prop := (bilinearForm e).isSome = true

theorem zeroCols_eq_zero {e : Expr} (h : Bilinear e) : zeroCols e = 0 := by
  simp [zeroCols, show (bilinearForm e).isSome = true from h]

theorem linear_add {a b : Expr} (ha : linear a = true) (hb : linear b = true) :
    linear (a + b) = true := by
  show (linear a && linear b) = true
  rw [ha, hb]
  rfl

theorem linear_neg {b : Expr} (hb : linear b = true) : linear (-b) = true := hb

theorem linear_sub {a b : Expr} (ha : linear a = true) (hb : linear b = true) :
    linear (a - b) = true :=
  linear_add ha (linear_neg hb)

theorem linear_constMul (v : F) {b : Expr} (hb : linear b = true) :
    linear (.mul (.const v) b) = true := hb

theorem linear_mulConst {a : Expr} (v : F) (ha : linear a = true) :
    linear (.mul a (.const v)) = true := by
  by_cases h : ∃ u, a = .const u
  · obtain ⟨u, rfl⟩ := h
    rfl
  · rw [linear_mul_right a v fun u e => h ⟨u, e⟩]
    exact ha

theorem linear_chunkFrom : ∀ (acc : Expr) (start : ℕ) (l : List Expr), linear acc = true →
    (∀ b ∈ l, linear b = true) → linear (Expr.chunkFrom acc start l) = true
  | _, _, [], h, _ => h
  | _, _, b :: l, h, hl =>
    linear_chunkFrom _ _ l (linear_add h (linear_constMul _ (hl b (List.mem_cons_self ..))))
      fun x hx => hl x (List.mem_cons_of_mem _ hx)

theorem linear_chunk (l : List Expr) (hl : ∀ b ∈ l, linear b = true) :
    linear (Expr.chunk l) = true := by
  cases l with
  | nil => rfl
  | cons b l =>
    exact linear_chunkFrom b 1 l (hl b (List.mem_cons_self ..))
      fun x hx => hl x (List.mem_cons_of_mem _ hx)

theorem linear_bits {n : ℕ} (f : Fin n → Expr) (hf : ∀ k, linear (f k) = true) :
    linear (Expr.bits f) = true :=
  linear_chunk _ fun b hb => by
    obtain ⟨k, rfl⟩ := List.mem_ofFn.mp hb
    exact hf k

theorem linear_sum : ∀ l : List Expr, (∀ b ∈ l, linear b = true) → linear (Expr.sum l) = true
  | [], _ => rfl
  | b :: l, h => linear_add (h b (List.mem_cons_self ..))
      (linear_sum l fun x hx => h x (List.mem_cons_of_mem _ hx))

theorem bilinear_of_linear {e : Expr} (h : linear e = true) : Bilinear e := by
  induction e with
  | var _ => rfl
  | const _ => rfl
  | add a b _ ihb =>
    simp only [linear, Bool.and_eq_true] at h
    simp only [Bilinear, bilinearForm, h.1, ite_true, Option.isSome_map]
    exact ihb h.2
  | mul a b iha ihb =>
    by_cases ca : ∃ v, a = .const v
    · obtain ⟨v, rfl⟩ := ca
      show ((bilinearForm b).map _).isSome = true
      rw [Option.isSome_map]
      exact ihb h
    by_cases cb : ∃ v, b = .const v
    · obtain ⟨v, rfl⟩ := cb
      rw [linear_mul_right a v fun u e => ca ⟨u, e⟩] at h
      unfold Bilinear
      rw [bilinearForm_mul_right a v fun u e => ca ⟨u, e⟩, Option.isSome_map]
      exact iha h
    · rw [linear_mul a b (fun v e => ca ⟨v, e⟩) fun v e => cb ⟨v, e⟩] at h
      cases h

theorem bilinear_mul {a b : Expr} (ha : linear a = true) (hb : linear b = true) :
    Bilinear (a * b) := by
  show Bilinear (.mul a b)
  by_cases ca : ∃ v, a = .const v
  · obtain ⟨v, rfl⟩ := ca
    show ((bilinearForm b).map _).isSome = true
    rw [Option.isSome_map]
    exact bilinear_of_linear hb
  by_cases cb : ∃ v, b = .const v
  · obtain ⟨v, rfl⟩ := cb
    unfold Bilinear
    rw [bilinearForm_mul_right a v fun u e => ca ⟨u, e⟩, Option.isSome_map]
    exact bilinear_of_linear ha
  · unfold Bilinear
    rw [bilinearForm_mul a b (fun v e => ca ⟨v, e⟩) fun v e => cb ⟨v, e⟩, ha, hb]
    rfl

theorem bilinear_neg {b : Expr} (hb : Bilinear b) : Bilinear (-b) := by
  show ((bilinearForm b).map _).isSome = true
  rw [Option.isSome_map]
  exact hb

theorem bilinear_add_left {a b : Expr} (ha : linear a = true) (hb : Bilinear b) :
    Bilinear (a + b) := by
  show (bilinearForm (.add a b)).isSome = true
  simp only [bilinearForm, ha, ite_true, Option.isSome_map]
  exact hb

theorem bilinear_add_right {a b : Expr} (ha : Bilinear a) (hb : linear b = true) :
    Bilinear (a + b) := by
  show (bilinearForm (.add a b)).isSome = true
  by_cases la : linear a = true
  · simp only [bilinearForm, la, ite_true, Option.isSome_map]
    exact bilinear_of_linear hb
  · simp only [bilinearForm, la, hb, ite_true, Option.isSome_map, Bool.false_eq_true, ite_false]
    exact ha

theorem bilinear_sub_left {a b : Expr} (ha : linear a = true) (hb : Bilinear b) :
    Bilinear (a - b) :=
  bilinear_add_left ha (bilinear_neg hb)

theorem bilinear_sub_right {a b : Expr} (ha : Bilinear a) (hb : linear b = true) :
    Bilinear (a - b) :=
  bilinear_add_right ha (linear_neg hb)

/-- Rows that each compile to one row take no column. -/
theorem sum_zeroCols {l : List Expr} (h : ∀ e ∈ l, Bilinear e) : (l.map zeroCols).sum = 0 :=
  List.sum_eq_zero fun x hx => by
    obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx
    exact zeroCols_eq_zero (h e he)

/-! ### The step's rows -/

variable (p : Geometry)

theorem bilinear_joinChecks {cs : Checks} (h : ∀ c ∈ cs, ∀ e ∈ c.2, Bilinear e) :
    ∀ e ∈ joinChecks cs, Bilinear e := by
  intro e he
  rw [Rows.joinChecks_eq, List.mem_flatMap] at he
  obtain ⟨c, hc, he⟩ := he
  exact h c hc e he

theorem linear_carryWord (base : ℕ → ℕ) (k : ℕ) : linear (Sym.carryWord base k) = true := by
  unfold Sym.carryWord
  split <;> rfl

theorem linear_opLane (j : ℕ) : ∀ x ∈ Sym.opLane p j, linear x = true := by
  simp [Sym.opLane, List.mem_ofFn, or_imp, forall_and, Sym.pad, Sym.isWrite, Sym.isRam,
    Sym.addrBit, Sym.vrBit, Sym.vwBit, Sym.rtBit, Sym.word, linear]

theorem products_opLane (j : ℕ) : ∀ x ∈ Sym.opLane p j, products x = 0 := by
  simp [Sym.opLane, List.mem_ofFn, or_imp, forall_and, Sym.pad, Sym.isWrite, Sym.isRam,
    Sym.addrBit, Sym.vrBit, Sym.vwBit, Sym.rtBit, Sym.word, products]

theorem linear_bitsOf {n : ℕ} (f : Fin n → ℕ) : linear (Expr.bits fun k => Sym.word (f k)) = true :=
  linear_bits _ fun _ => rfl

theorem linear_cntBefore (k : ℕ) : linear (Sym.cntBefore p k) = true := by
  unfold Sym.cntBefore
  split <;> rfl

theorem linear_opsProductAfter (pair copy k : ℕ) :
    linear (Sym.opsProductAfter p pair copy k) = true := by
  unfold Sym.opsProductAfter
  split
  · rfl
  · split <;> rfl

theorem linear_wt (j : ℕ) : linear (Sym.wt p j) = true :=
  linear_add (linear_carryWord _ _) rfl

theorem linear_globalIndex (j : ℕ) : linear (Sym.globalIndex p j) = true :=
  linear_add (linear_bitsOf _) (linear_mulConst _ rfl)

theorem bilinear_bitRow {x : Expr} (hx : linear x = true) : Bilinear (bitRow x) :=
  bilinear_mul hx (linear_sub hx rfl)

theorem bilinear_selectRow {s w a b : Expr} (hs : linear s = true) (hw : linear w = true)
    (ha : linear a = true) (hb : linear b = true) : Bilinear (Rows.selectRow s w a b) :=
  bilinear_sub_left (linear_sub hw hb) (bilinear_mul hs (linear_sub ha hb))

theorem bilinear_productRow (c : ℕ) {prod next t g v : Expr} (hprod : linear prod = true)
    (hnext : linear next = true) (ht : linear t = true) (hg : linear g = true)
    (hv : linear v = true) : Bilinear (Rows.productRow p c prod next t g v) :=
  bilinear_sub_left hnext (bilinear_mul hprod (linear_sub (linear_carryWord _ _)
    (linear_add (linear_add hv (linear_constMul _ ht)) (linear_constMul _ hg))))

theorem bilinear_bitChecks : ∀ e ∈ joinChecks (RunRows.bitChecks p), Bilinear e := by
  refine bilinear_joinChecks ?_
  simp only [RunRows.bitChecks, List.forall_mem_cons, List.not_mem_nil, IsEmpty.forall_iff,
    implies_true, and_true, List.mem_flatMap, List.mem_map, List.mem_finRange, true_and,
    forall_exists_index, and_imp]
  refine ⟨?_, ?_, ?_⟩
  · rintro e j x hx rfl
    exact bilinear_bitRow (linear_opLane p j x hx)
  · rintro e j k rfl
    exact bilinear_bitRow rfl
  · rintro e k rfl
    exact bilinear_bitRow rfl

theorem bilinear_armChecks : ∀ e ∈ joinChecks (RunRows.armChecks p), Bilinear e := by
  refine bilinear_joinChecks ?_
  simp only [RunRows.armChecks, List.forall_mem_cons, List.not_mem_nil, IsEmpty.forall_iff,
    implies_true, and_true, List.mem_flatMap, List.mem_map, List.mem_finRange, true_and,
    forall_exists_index]
  refine ⟨⟨bilinear_mul (linear_carryWord _ _) rfl,
    bilinear_sub_right (bilinear_mul (linear_carryWord _ _) rfl) (linear_sub rfl rfl)⟩, ?_, ?_, ?_, ?_⟩
  · rintro e i rfl
    exact bilinear_sub_left rfl (bilinear_add_left (linear_mulConst _ rfl)
      (bilinear_mul (linear_sub rfl rfl) (linear_carryWord _ _)))
  · rintro e i rfl
    exact bilinear_selectRow rfl (linear_carryWord _ _) rfl (linear_carryWord _ _)
  · rintro e i rfl
    exact bilinear_selectRow rfl (linear_carryWord _ _) rfl (linear_carryWord _ _)
  · rintro e s c rfl
    exact bilinear_sub_left rfl (bilinear_add_right
      (bilinear_mul (linear_sub rfl rfl) (linear_carryWord _ _)) rfl)

theorem bilinear_boundaryChecks : ∀ e ∈ joinChecks (RunRows.boundaryChecks p), Bilinear e := by
  refine bilinear_joinChecks ?_
  simp only [RunRows.boundaryChecks, List.forall_mem_cons, List.not_mem_nil, IsEmpty.forall_iff,
    implies_true, and_true, List.mem_flatMap, List.mem_finRange, true_and,
    forall_exists_index, List.mem_map]
  refine ⟨bilinear_of_linear (linear_sub (linear_carryWord _ _)
      (linear_add (linear_carryWord _ _) (linear_cntBefore p _))),
    bilinear_of_linear (linear_sub (linear_carryWord _ _) (linear_bitsOf _)),
    bilinear_of_linear (linear_sub (linear_carryWord _ _) (linear_add (linear_carryWord _ _) rfl)), ?_,
    bilinear_of_linear (linear_sub (linear_carryWord _ _) (linear_carryWord _ _)), ?_⟩
  · intro e c he
    simp only [List.mem_cons, List.not_mem_nil, or_false] at he
    rcases he with rfl | rfl
    · exact bilinear_of_linear (linear_sub (linear_carryWord _ _) (linear_opsProductAfter p _ _ _))
    · exact bilinear_of_linear (linear_sub (linear_carryWord _ _) (linear_opsProductAfter p _ _ _))
  · rintro e i rfl
    exact bilinear_of_linear (linear_sub (linear_carryWord _ _) (linear_carryWord _ _))

theorem bilinear_slotRows (j : Fin p.bOps) : ∀ e ∈ Rows.slotRows p j, Bilinear e := by
  refine bilinear_joinChecks ?_
  intro c hc e he
  simp only [Rows.slotChecks, List.mem_append, List.mem_cons, List.not_mem_nil, or_false,
    List.mem_flatMap, List.mem_finRange, true_and] at hc
  rcases hc with (rfl | rfl | rfl | rfl | rfl | rfl | rfl) | ⟨a, rfl | rfl⟩
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at he
    subst he
    exact bilinear_of_linear (linear_sub rfl (linear_add (linear_cntBefore p _) (linear_sub rfl rfl)))
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at he
    subst he
    exact bilinear_mul (linear_sub rfl rfl) (linear_sub (linear_bitsOf _) (linear_bitsOf _))
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at he
    subst he
    exact bilinear_mul (linear_sub rfl rfl)
      (linear_sub (linear_sub (linear_sub (linear_wt p _) (linear_bitsOf _)) rfl) (linear_bitsOf _))
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at he
    subst he
    exact bilinear_mul rfl (linear_sub rfl rfl)
  · simp only [List.mem_append, List.mem_map, List.mem_filter] at he
    rcases he with ⟨k, -, rfl⟩ | ⟨k, -, rfl⟩
    · exact bilinear_mul (linear_sub rfl rfl) rfl
    · exact bilinear_mul rfl rfl
  · unfold Rows.paddingRows at he
    split at he
    · simp only [List.mem_cons, List.not_mem_nil, or_false] at he
      subst he
      exact bilinear_mul rfl (linear_sum _ fun b hb => linear_opLane p _ b (List.mem_of_mem_tail hb))
    · obtain ⟨x, hx, rfl⟩ := List.mem_map.mp he
      exact bilinear_mul rfl (linear_opLane p _ x (List.mem_of_mem_tail hx))
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at he
    subst he
    exact bilinear_sub_left rfl (bilinear_mul (linear_sub rfl rfl) (linear_wt p _))
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at he
    subst he
    exact bilinear_productRow p _ (linear_opsProductAfter p _ _ _) (linear_opsProductAfter p _ _ _)
      (linear_bitsOf _) (linear_globalIndex p _) (linear_bitsOf _)
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at he
    subst he
    exact bilinear_productRow p _ (linear_opsProductAfter p _ _ _) (linear_opsProductAfter p _ _ _)
      rfl (linear_globalIndex p _) (linear_bitsOf _)

theorem bilinear_memoryRows : ∀ e ∈ RunRows.memoryRows p, Bilinear e := by
  intro e he
  simp only [RunRows.memoryRows, List.mem_append, List.mem_flatMap, List.mem_finRange,
    true_and] at he
  rcases he with ((h | h) | ⟨j, h⟩) | h
  · exact bilinear_bitChecks p e h
  · exact bilinear_armChecks p e h
  · exact bilinear_slotRows p j e h
  · exact bilinear_boundaryChecks p e h

/-! ### Products and lengths -/

theorem products_chunkFrom : ∀ (acc : Expr) (start : ℕ) (l : List Expr),
    (∀ b ∈ l, products b = 0) → products (Expr.chunkFrom acc start l) = products acc
  | _, _, [], _ => rfl
  | acc, start, b :: l, h => by
    rw [Expr.chunkFrom, products_chunkFrom _ _ l fun x hx => h x (List.mem_cons_of_mem _ hx)]
    show products acc + products b = products acc
    rw [h b (List.mem_cons_self ..), Nat.add_zero]

theorem products_chunk (l : List Expr) (h : ∀ b ∈ l, products b = 0) :
    products (Expr.chunk l) = 0 := by
  cases l with
  | nil => rfl
  | cons b l =>
    rw [Expr.chunk, products_chunkFrom _ _ _ fun x hx => h x (List.mem_cons_of_mem _ hx)]
    exact h b (List.mem_cons_self ..)

theorem pack_length (l : List Expr) : (Expr.pack l).length = (l.length + 62) / 63 := by
  induction hn : l.length using Nat.strong_induction_on generalizing l with
  | _ n ih =>
    rw [Expr.pack]
    split
    · next h =>
      subst h
      simp only [List.length_nil] at hn
      subst hn
      rfl
    · next h =>
      have pos : 0 < l.length := List.length_pos_of_ne_nil h
      rw [List.length_cons, ih (l.drop 63).length (by simp only [List.length_drop]; omega) (l.drop 63)
        rfl, List.length_drop]
      omega

theorem products_pack (l : List Expr) (h : ∀ b ∈ l, products b = 0) :
    ∀ e ∈ Expr.pack l, products e = 0 := by
  induction hn : l.length using Nat.strong_induction_on generalizing l with
  | _ n ih =>
    rw [Expr.pack]
    split
    · simp
    · next hne =>
      have pos : 0 < l.length := List.length_pos_of_ne_nil hne
      intro e he
      rcases List.mem_cons.mp he with rfl | he
      · exact products_chunk _ fun b hb => h b (List.mem_of_mem_take hb)
      · exact ih (l.drop 63).length (by simp only [List.length_drop]; omega) (l.drop 63)
          (fun b hb => h b (List.mem_of_mem_drop hb)) rfl e he

theorem blockProducts_zero {bs : List (List Expr)} (h : ∀ b ∈ bs, ∀ e ∈ b, products e = 0) :
    blockProducts bs = 0 :=
  List.sum_eq_zero fun x hx => by
    obtain ⟨b, hb, rfl⟩ := List.mem_map.mp hx
    exact List.sum_eq_zero fun y hy => by
      obtain ⟨e, he, rfl⟩ := List.mem_map.mp hy
      exact h b hb e he

theorem opLane_length (j : ℕ) : (Sym.opLane p j).length = p.opWidth := by
  simp only [Sym.opLane, List.length_append, List.length_cons, List.length_nil, List.length_ofFn,
    Geometry.opWidth]

theorem opsLanes_length : (MemoryApp.opsLanes p).length = p.bOps * p.opWidth := by
  simp [MemoryApp.opsLanes, List.length_flatten, List.map_ofFn, Function.comp_def, opLane_length]

/-- The ops chain's check: one permutation of `150` columns per rate chunk of its blocks, the tag,
the index and the previous digest, and the slots' lane bits packed `63` to a word. -/
theorem chainSize_eq : RunBlock.chainSize p =
    150 * chunkCount [(textWords (chainTag .ops)).length, 5, (p.bOps * p.opWidth + 62) / 63] := by
  rw [RunBlock.chainSize, blockProducts_zero, Nat.zero_add]
  · simp [RunBlock.chainBlocks, MemoryApp.textE, MemoryApp.wordsE, pack_length, opsLanes_length]
  · intro b hb e he
    simp only [RunBlock.chainBlocks, List.mem_cons, List.not_mem_nil, or_false] at hb
    rcases hb with rfl | rfl | rfl
    · obtain ⟨x, -, rfl⟩ := List.mem_map.mp he
      rfl
    · rcases List.mem_cons.mp he with rfl | he
      · unfold Sym.cIn Sym.carryWord
        split <;> rfl
      · obtain ⟨k, rfl⟩ := List.mem_ofFn.mp he
        rfl
    · refine products_pack _ (fun x hx => ?_) e he
      obtain ⟨y, hy, hxy⟩ := List.mem_flatten.mp hx
      obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hy
      exact products_opLane p j.val x hxy

/-- The memory rows take no column: each compiles to one row. -/
theorem polySize_eq (app : PortApp p) :
    RunBlock.polySize p app = ((Rows.appRows p app).map zeroCols).sum := by
  rw [RunBlock.polySize, RunRows.polyRows, List.map_append, List.sum_append,
    sum_zeroCols (bilinear_memoryRows p), Nat.zero_add]

theorem paddingRows_length (gate : Expr) (bits : List Expr) :
    (Rows.paddingRows gate bits).length = if bits.length < fieldModulus then 1 else bits.length := by
  unfold Rows.paddingRows
  split <;> simp

/-- The rows of one operation slot: O2 to O5, the address range rows, the padding rows, the stamp,
and the two fingerprint steps a copy. -/
def slotLength : ℕ :=
  11 + ((List.finRange p.addrWidth).filter fun k => decide (p.r ≤ k.val)).length +
    ((List.finRange p.addrWidth).filter fun k => decide (p.μ ≤ k.val)).length +
    (if p.opWidth - 1 < fieldModulus then 1 else p.opWidth - 1)

theorem slotRows_length (j : Fin p.bOps) : (Rows.slotRows p j).length = slotLength p := by
  have six : (List.flatMap (fun _ : Fin 3 => ([1, 1] : List ℕ)) (List.finRange 3)).sum = 6 := by
    decide
  simp [Rows.slotRows, joinChecks_length, Rows.slotChecks, paddingRows_length, opLane_length,
    slotLength, List.map_flatMap, six]
  omega

theorem memoryRows_length : (RunRows.memoryRows p).length =
    p.bOps * p.opWidth + p.bOps * p.wTs + p.wTs + 28 + p.bOps * slotLength p + 9 := by
  simp [RunRows.memoryRows, joinChecks_length, RunRows.bitChecks, RunRows.armChecks,
    RunRows.boundaryChecks, List.length_flatMap, opLane_length, slotRows_length]
  omega

end Shape

/-! ### Closed forms -/

namespace RunBlock

variable (p : Geometry) (app : PortApp p) (n : ℕ)

/-- The block's own columns: the words, the two state digests', and each step's ops chain's,
transcript's and the application rows' columns; the memory rows take none. -/
theorem blockColumns_eq : blockColumns p app n =
    wordCount p app n + stateSize p app (RunWords.appIn p) RunWords.carryIn +
      stateSize p app (RunWords.appOut p app.toAppShape) RunWords.carryOut +
      n * (chainSize p + etaSize p + ((Rows.appRows p app).map zeroCols).sum) := by
  simp only [blockColumns, checkColumns, stepColumns, List.sum_cons, List.sum_flatten,
    List.map_replicate, List.sum_replicate, List.sum_nil, smul_eq_mul, Shape.polySize_eq]
  ring

/-- The block's rows: the two state digests', and each step's ops chain's, transcript's, the
application rows' columns and every compiled row. -/
theorem blockRows_eq : blockRows p app n =
    stateSize p app (RunWords.appIn p) RunWords.carryIn + 4 +
      (stateSize p app (RunWords.appOut p app.toAppShape) RunWords.carryOut + 4) +
      n * (chainSize p + 4 + (etaSize p + 3) + (((Rows.appRows p app).map zeroCols).sum +
        (p.bOps * p.opWidth + p.bOps * p.wTs + p.wTs + 28 + p.bOps * Shape.slotLength p + 9 +
          (Rows.appRows p app).length))) := by
  simp only [blockRows, checkRows, stepRows, List.sum_cons, List.sum_flatten, List.map_replicate,
    List.sum_replicate, List.sum_nil, smul_eq_mul, Shape.polySize_eq, RunRows.polyRows,
    List.length_append, Shape.memoryRows_length]
  ring

/-! ### Starstream's Small geometry -/

/-- The free application of 47 state words on Starstream's Small geometry. -/
def smallApp : PortApp Params.WasmSize.small.geometry :=
  freeApp _ 47 (by decide)

/-- The whole-run block of one step on Starstream's Small geometry, with the free application of
47 state words: 583,752 own columns and 612,303 rows. -/
theorem small_sized : (block Params.WasmSize.small.geometry smallApp 1).k = 583752 ∧
    (block Params.WasmSize.small.geometry smallApp 1).rows.length = 612303 := by
  rw [(block_sized _ _ 1).1, (block_sized _ _ 1).2, blockColumns_eq, blockRows_eq,
    Shape.chainSize_eq]
  decide +kernel

end RunBlock

end ProtogaLattice.Exec.Memory.WholeRun
