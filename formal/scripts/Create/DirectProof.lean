import tests.Exec.ExecJointLive
import scripts.Create.DirectReplayProof
import scripts.Create.DirectCheck
import ProtogaLattice.Proofs.Compression.Fresh.Direct.RegisteredRows
import ProtogaLattice.Implementation.Compression.Files.ScheduledFile
import ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
import Batteries.Tactic.OpenPrivate

namespace CreateHistory.DirectCheck
open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC Lane
open CompressedArgument CompressedTranscript CompressedPrefix DirectFile
open Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1
open private RegisteredLane RegisteredLane.uncovered RegisteredLane.pp RegisteredLane.statement
  eqTable readAt width rounds offset initialHash publicColumn
  laneEntries coefficient project select freshResidual evaluateLane terminal checkInitial check checkWithOpening verifyOpening
  from scripts.Create.DirectCheck

private abbrev Submission := DirectFile.File 3 live valid23

private def spike (row i : ℕ) : E := if row = i then 1 else 0

private theorem table_size (p : List E) : (eqTable p).size = 2 ^ p.length := by
  induction p with
  | nil => rfl
  | cons r t ih => simp [eqTable, ih, pow_succ, mul_comm]

private theorem table_get (p : List E) (i : ℕ) (hi : i < (eqTable p).size) :
    (eqTable p)[i] = eqAt p i := by
  induction p generalizing i with
  | nil =>
    change i < 1 at hi
    obtain rfl : i = 0 := by omega
    rfl
  | cons r t ih =>
    simp only [eqTable, Array.size_ofFn] at hi
    have h : i / 2 < (eqTable t).size := by omega
    simp only [eqTable, Array.getElem_ofFn, Array.getElem?_eq_getElem h, Option.getD_some, ih _ h, eqAt]
    split <;> rfl

private theorem table_reads (p : List E) (j : ℕ) :
    readAt (eqTable p) j = mle p (fun i => spike i j) := by
  simp only [readAt, mle_eq_cubeSum, cubeSum_eq_sum_range, spike, mul_ite, mul_one, mul_zero,
    Finset.sum_ite_eq', Finset.mem_range]
  by_cases h : j < (eqTable p).size
  · rw [Array.getElem?_eq_getElem h, Option.getD_some, table_get, ite_eq_left (by rwa [table_size] at h)]
  · rw [Array.getElem?_eq_none (by omega), Option.getD_none, ite_eq_right (by rwa [table_size] at h)]

private theorem mmap {α : Type} (p : List E) (a : List α) (f : α → ℕ → E) :
    mle p (fun i => (a.map fun x => f x i).sum) = (a.map fun x => mle p (f x)).sum := by
  induction a <;> simp_all only [List.map_nil, List.sum_nil, List.map_cons, List.sum_cons, mle_add, mle_const]

private theorem mle_mul_right (p : List E) (f : ℕ → E) (a : E) :
    mle p (fun i => f i * a) = mle p f * a := by
  simp_rw [mul_comm _ a, mle_mul_left]

private theorem list_acc {α : Type} (xs : List α) (f : α → E) (s : E) :
    xs.foldl (fun a i => a + f i) s = s + (xs.map f).sum := by
  induction xs generalizing s <;> simp_all [add_assoc]

private theorem selector_mle (lane : RegisteredLane) (p : List E) :
    select lane (readAt (eqTable p)) = mle p (fun i => select lane (spike i)) := by
  simp only [select, ← Array.foldl_toList, list_acc, zero_add, table_reads, mmap]

private def knownCell (publicValue : ℕ → E) (rows : ℕ → E) (c : Cell) : E :=
  if c.col ≤ 8 then rows c.row * coefficient c * publicValue c.col else 0

private def privateCell (start : ℕ) (rows columns : ℕ → E) (c : Cell) : E :=
  if c.col ≤ 8 then 0 else rows c.row * coefficient c * columns (start + c.col)

private theorem project_eq (lane : RegisteredLane) (input : State) (start : ℕ)
    (rows columns : ℕ → E) (j : Fin 5) :
    project lane input start rows columns j =
      (((laneEntries lane j).toList.map (knownCell (publicColumn lane input) rows)).sum,
       ((laneEntries lane j).toList.map (privateCell start rows columns)).sum) := by
  unfold project
  rw [← Array.foldl_toList]
  generalize (laneEntries lane j).toList = cs
  suffices ∀ a b : E, cs.foldl (fun (p : E × E) c =>
      let w := rows c.row * coefficient c
      if c.col ≤ 8 then (p.1 + w * publicColumn lane input c.col, p.2)
      else (p.1, p.2 + w * columns (start + c.col))) (a,b) =
      (a + (cs.map (knownCell (publicColumn lane input) rows)).sum,
       b + (cs.map (privateCell start rows columns)).sum) by simpa using this 0 0
  induction cs with
  | nil => simp
  | cons c cs ih =>
    intro a b
    simp only [List.foldl_cons, List.map_cons, List.sum_cons]
    by_cases h : c.col ≤ 8 <;> simp [h, ih, knownCell, privateCell, add_assoc]

private theorem mle_known (lane : RegisteredLane) (input : State) (start : ℕ)
    (p : List E) (columns : ℕ → E) (j : Fin 5) :
    (project lane input start (readAt (eqTable p)) columns j).1 =
      mle p (fun i => (project lane input start (spike i) (fun _ => 0) j).1) := by
  simp only [project_eq, mmap]
  apply congrArg List.sum
  apply List.map_congr_left
  intro c _
  by_cases h : c.col ≤ 8 <;> simp only [knownCell, h, ↓reduceIte, mle_const, mle_mul_right, table_reads]

private theorem mle_private (lane : RegisteredLane) (input : State) (start : ℕ)
    (p q : List E) (j : Fin 5) :
    (project lane input start (readAt (eqTable p)) (readAt (eqTable q)) j).2 =
      mle q (fun x => mle p (fun i => (project lane input start (spike i) (spike x) j).2)) := by
  simp only [project_eq, mmap]
  apply congrArg List.sum
  apply List.map_congr_left
  intro c _
  by_cases h : c.col ≤ 8 <;> simp only [privateCell, h, ↓reduceIte, mle_const, mle_mul_right,
    mle_mul_left, table_reads]

private def groupSize : Fin 2 → ℕ := ![2,1]
private def route : ∀ g : Fin 2, Fin (groupSize g) → Fin 3 :=
  Fin.cases ![0,1] (fun g => Fin.cases ![2] (fun i => Fin.elim0 i) g)

private def groupOf : Fin 3 → Fin 2 := ![0,0,1]

private def index : ∀ i, Fin (groupSize (groupOf i)) :=
  Fin.cases ⟨0,by decide⟩ (fun g => Fin.cases ⟨1,by decide⟩
    (fun i => Fin.cases ⟨0,by decide⟩ (fun j => Fin.elim0 j) i) g)

private def grouping : DirectFresh.RegisteredLanes.Grouping 3 2 where
  n := ![22,21]
  d := fun _ => 8
  m := groupSize
  run := route
  group := groupOf
  localIndex := index
  routes := by decide
  covers := by decide
  hasLane := fun _ => true

private def observes (lanes : Fin 3 → RegisteredLane) (i : Fin 3) (channel : Option (Fin 5))
    (row : ℕ) : E :=
  let lane := lanes i
  match channel with
  | none => select lane (spike row)
  | some j => (project lane (initialHash lane) (offset lanes i) (spike row) (fun _ => 0) j).1

private def weight (lanes : Fin 3 → RegisteredLane) (i : Fin 3) (j : Fin 5) (row col : ℕ) : E :=
  let lane := lanes i
  (project lane (initialHash lane) (offset lanes i) (spike row) (spike col) j).2

private def encodeBatch {n : ℕ} (o : DirectFresh.BatchedFreshOut E n) : Batch :=
  ⟨List.ofFn o.1,o.2.1,o.2.2.1,o.2.2.2.1,o.2.2.2.2⟩

private theorem evaluateLane_eq (lanes : Fin 3 → RegisteredLane) (i : Fin 3)
    (named : Chunk 5) (b : Batch) (omega : E) (p : List E) :
    evaluateLane (lanes i) (initialHash (lanes i)) named (offset lanes i) b omega (eqTable p) =
    (freshResidual b.gamma (mle b.rho (observes lanes i none))
      (fun j => mle b.rho (observes lanes i (some j)) + named j),
     ∑ j : Fin 5, mle p (fun x => mle b.rho (fun r => weight lanes i j r x)) * omega ^ j.val) := by
  simp only [evaluateLane, weight, selector_mle]
  have get (f : Fin 5 → E × E) (j : Fin 5) :
      (Array.ofFn f)[j.val]?.getD (0,0) = f j := by
    rw [Array.getElem?_eq_getElem (by simp), Option.getD_some, Array.getElem_ofFn]
  simp only [get, mle_known, mle_private]
  rfl

private abbrev Core := DirectFresh.RegisteredLanes 3
private abbrev Profile (c : Core) := DirectFresh.DirectProfile c.lane
private abbrev Headers (c : Core) := ∀ i, DirectFresh.DirectProfile.DirectHeader (c.lane i)

variable (ls : Fin 3 → RegisteredLane) (c : Core) (p : Profile c) (h : Headers c)

private noncomputable abbrev batches : Fin 2 → DirectFresh.DirectBatch E 3 5 :=
  DirectFresh.RegisteredLanes.batch c p h grouping
private noncomputable abbrev weights : Fin 3 → Fin 5 → ℕ → ℕ → E :=
  DirectFresh.RegisteredLanes.weights c p grouping

private structure Bound : Prop where
  known : ∀ g j ch i, (batches c p h g).known (j,ch) i = observes ls (route g j) ch i
  privateTerms : weights c p = weight ls
  terms : ∀ i, (c.lane i).dk.cs.terms =
    [(1,[0,1]),(-1,[2]),(1,[3,3,3,3,3,3,3])]


open ProtogaLattice.Protocols ProtogaLattice.Math
open private matrix selector laneSelect slots mask linWeight linConstant constant cellWeight addr
  from ProtogaLattice.Proofs.Compression.Fresh.Direct.RegisteredRows

private def entries (i : Fin 3) (j : Fin 5) := (laneEntries (ls i) j).toList

private def untype {n : ℕ} (x : FqCell Params.v1Modulus (2 ^ (6 + 19)) (2 ^ n)) : Cell :=
  ⟨x.row.val,x.col.val,x.val.val⟩

private def entryAt (a : List Cell) (r col : ℕ) :=
  (a.map fun x => if x.row = r ∧ x.col = col then coefficient x else 0).sum

private def column (n i : ℕ) := (binEquiv n).symm (Fin.ofNat _ i)

private theorem column_val (n i : ℕ) (hi : i < 2 ^ n) :
    (binEquiv n (column n i)).val = i := by simp [column,Fin.ofNat,Nat.mod_eq_of_lt hi]

private theorem sparse (n : ℕ) (a : List Cell) (r : ℕ) (v : (Fin n → Bool) → E)
    (size : ∀ x ∈ a, x.col < 2^n) :
    ∑ col, entryAt a r (binEquiv n col).val * v col =
      (a.map fun x => spike r x.row * coefficient x * v (column n x.col)).sum := by
  unfold entryAt
  induction a with
  | nil => simp
  | cons x xs ih =>
    have eq (col : Fin n → Bool) : x.col = (binEquiv n col).val ↔ col = column n x.col := by
      rw [← (binEquiv n).injective.eq_iff, ← Fin.val_inj, column_val _ _ (size x (by simp)), eq_comm]
    simp only [List.map_cons, List.sum_cons, add_mul, Finset.sum_add_distrib, ih (by aesop)]
    by_cases hr : x.row = r
    · simp [hr, eq, spike, ite_mul]
    · simp [hr, Ne.symm hr, spike]

private theorem matrix_eq (i : Fin 3) (j : Fin 4) (r : ℕ) (col : Fin (c.cols i) → Bool) :
    matrix c i j r col = entryAt (((c.lane i).dk.cs.mats j).map untype) r (binEquiv _ col).val := by
  simp only [matrix, FqCCS.toSpec, entryAt, List.map_map, Function.comp_def]
  split_ifs with hr
  · simp only [Equiv.apply_symm_apply]
    generalize (c.lane i).dk.cs.mats j = cells
    induction cells with
    | nil => simp
    | cons x xs ih =>
      have equiv : x.row = ⟨r,hr⟩ ∧ x.col = binEquiv _ col ↔
          (untype x).row = r ∧ (untype x).col = (binEquiv _ col).val := by simp [untype, ← Fin.val_inj]
      by_cases e : x.row = ⟨r,hr⟩ ∧ x.col = binEquiv _ col
      · rw [List.filter_cons_of_pos (by exact decide_eq_true e), List.map_cons,List.sum_cons,map_add,ih,
          List.map_cons,List.sum_cons,ite_eq_left (equiv.mp e)]
        simp [untype, coefficient, ofBase_eq_algebraMap]
      · simp only [List.filter_cons, decide_eq_true_eq, e, mt equiv.mpr e, ↓reduceIte, List.map_cons,
          List.sum_cons, zero_add, ih]
  · symm
    apply List.sum_eq_zero
    intro z hz
    obtain ⟨x,_,rfl⟩ := List.mem_map.mp hz
    apply ite_eq_right
    intro hx
    exact hr (hx.1 ▸ (show (untype x).row < _ from x.row.isLt))

private theorem counted (xs : List ℕ) (r : ℕ) :
    (xs.map (spike r)).sum = ((xs.count r : ℕ) : E) := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    by_cases eq : x = r
    · subst x
      simp [ih, spike, add_comm]
    · simp only [List.map_cons, List.sum_cons, ih]
      simp [spike, eq, Ne.symm eq]

private theorem diag (xs : List ℕ) (r col : ℕ) :
    entryAt (xs.map fun x => ⟨x,x,1⟩) r col =
      if col = r then ((xs.count r : ℕ) : E) else 0 := by
  rw [← counted]
  simp only [entryAt,List.map_map,Function.comp_def]
  by_cases eq : col = r
  · subst col
    have one : ∀ x : ℕ, coefficient ⟨x,x,1⟩ = 1 := by
      intro x
      change (Fq2.ofBase (1 : Fin Params.v1Modulus) : E) = 1
      rw [ofBase_eq_algebraMap, toZ_one, map_one]
    simp only [one, and_self, ↓reduceIte]
    congr 2
    funext x
    simp [spike,eq_comm]
  · rw [ite_eq_right eq]
    apply List.sum_eq_zero
    intro z hz
    obtain ⟨x,_,rfl⟩ := List.mem_map.mp hz
    exact ite_eq_right (fun h => eq (h.2.symm.trans h.1))

private structure Physical : Prop where
  count : ∀ i row, (RegisteredLane.uncovered (ls i)).toList.count row = if p.isLane i row then 1 else 0
  cells : ∀ i (j : Fin 4),
    (((c.lane i).dk.cs.mats j).map untype).Perm (entries ls i j.succ)
  packed : ∀ i, p.chunkOffset i * 2 ^ p.chunkVars = offset ls i
  sized : ∀ i j x, x ∈ entries ls i j → x.col < 2 ^ c.cols i
  active : ∀ i j x, x ∈ entries ls i j → 8 < x.col →
    (c.lane i).lay.span.width (column (c.cols i) x.col) ≠ 0 ∧ x.col < p.directCols i

private theorem mask_eq (raw : Physical ls c p) (i : Fin 3) (r : ℕ) :
    mask c p i r = select (ls i) (spike r) := by
  simp only [mask,select, ← Array.foldl_toList, list_acc, zero_add,counted]
  rw [raw.count i r]
  split_ifs <;> simp

private theorem selector_eq (raw : Physical ls c p) (i : Fin 3) (j : Fin 5)
    (r : ℕ) (col : Fin (c.cols i) → Bool) :
    selector c p grouping i j r col = entryAt (entries ls i j) r (binEquiv _ col).val := by
  induction j using Fin.cases with
  | zero =>
    change laneSelect c p i r col = _
    simp only [laneSelect, entries,laneEntries,Fin.val_zero,↓reduceIte, Array.toList_map, diag]
    rw [raw.count i r]
    split_ifs <;> simp_all
  | succ j =>
    change matrix c i j r col = _
    rw [matrix_eq]
    exact ((raw.cells i j).map _).sum_eq

private def outputHash (lane : RegisteredLane) : State :=
  let s := RegisteredLane.statement lane
  LaneCost.UpdateInput.Fresh.hash (RegisteredLane.pp lane) 1 s.z0 s.zn laneInitAcc

private structure Wired : Prop where
  width : ∀ i, (c.lane i).dk.cs.w = 4
  state : ∀ i j, (h i).state j =
    Fin.append (initialHash (ls i)) (outputHash (ls i)) ⟨j.val,by have := width i; omega⟩

private theorem pub_iff (w : Wired ls c h) (i : Fin 3) (col : Fin (c.cols i) → Bool) :
    col ∈ (c.lane i).dk.cs.pubSet ↔ 0 < (binEquiv _ col).val ∧ (binEquiv _ col).val ≤ 8 := by
  simp only [FqCCS.pubSet,Finset.mem_filter,Finset.mem_univ,true_and,FqCCS.isPub,decide_eq_true_eq,w.width]

private theorem cell_constant (w : Wired ls c h) (i : Fin 3) (j : ℕ) (size : j < 2 ^ c.cols i) :
    constant c p h i (column (c.cols i) j) =
      if j ≤ 8 then publicColumn (ls i) (initialHash (ls i)) j else 0 := by
  have val := column_val _ _ size
  have isZero := (binEquiv_eq_zero_iff _ (column (c.cols i) j)).symm
  rw [val] at isZero
  simp only [constant, DirectFresh.DirectProfile.directZ, Equiv.symm_apply_apply, isZero,
    pub_iff _ _ _ w i,val]
  by_cases hz : j = 0
  · simp [hz,publicColumn,toZ_one]
  by_cases hp : j ≤ 8
  · have pos : 0 < j := by omega
    have bound : j ≤ (c.lane i).dk.cs.w + (c.lane i).dk.cs.w := by rw [w.width]; exact hp
    have get : j-1 < (Array.ofFn (Fin.append (initialHash (ls i)) (outputHash (ls i)))).size := by
      simp only [Array.size_ofFn]
      omega
    simp only [hz, pos, hp, ↓reduceIte, and_self, FqCCS.pubAt, val, bound, w.state, ↓reduceDIte]
    change _ = if j = 0 then 1 else
      Fq2.ofBase ((Array.ofFn (Fin.append (initialHash (ls i)) (outputHash (ls i))))[j-1]?.getD 0)
    rw [ite_eq_right hz,Array.getElem?_eq_getElem get,Option.getD_some,Array.getElem_ofFn,ofBase_eq_algebraMap]
  · simp only [hz,hp,↓reduceIte,and_false]
    split_ifs <;> simp [Exec.toZ]

private theorem cell_weight (raw : Physical ls c p) (w : Wired ls c h) (i : Fin 3) (j : Fin 5)
    (x : Cell) (mem : x ∈ entries ls i j) (k : ℕ) :
    cellWeight c p i (column (c.cols i) x.col) k =
      if x.col ≤ 8 then 0 else spike k (offset ls i + x.col) := by
  classical
  have val := column_val _ _ (raw.sized i j x mem)
  have isZero := (binEquiv_eq_zero_iff _ (column (c.cols i) x.col)).symm
  rw [val] at isZero
  simp only [cellWeight, addr, raw.packed, val, spike]
  by_cases b : x.col ≤ 8
  · rw [ite_eq_left b]
    apply ite_eq_right
    rintro ⟨⟨nz, np, _, _⟩,_⟩
    have hz : x.col ≠ 0 := mt isZero.mpr nz
    exact np ((pub_iff ls c h w _ _).mpr ⟨by omega,by omega⟩)
  · rw [ite_eq_right b]
    obtain ⟨nonzero,small⟩ := raw.active i j x mem (by omega)
    by_cases d : k = offset ls i + x.col
    · rw [ite_eq_left d]
      apply ite_eq_left
      exact ⟨⟨mt isZero.mp (by omega), fun e => b (by
        have := ((pub_iff ls c h w _ _).mp e).2
        rwa [val] at this),nonzero,by rwa [val]⟩,d⟩
    · simp [d]

private theorem physical_bound (raw : Physical ls c p) (w : Wired ls c h)
    (terms : ∀ i, (c.lane i).dk.cs.terms =
      [(1,[0,1]),(-1,[2]),(1,[3,3,3,3,3,3,3])]) : Bound ls c p h where
  terms := terms
  known := by
    intro g j ch r
    cases ch with
    | none => exact mask_eq ls c p raw (route g j) r
    | some e =>
      let i := route g j
      change linConstant c p h i (selector c p grouping i e r) =
        (project (ls i) (initialHash (ls i)) (offset ls i) (spike r) (fun _ => 0) e).1
      simp only [linConstant, selector_eq ls c p raw, project_eq]
      rw [sparse _ _ _ _ (raw.sized i e)]
      apply congrArg List.sum
      apply List.map_congr_left
      intro x mem
      rw [cell_constant ls c p h w _ _ (raw.sized i e x mem)]
      by_cases h : x.col ≤ 8 <;> simp [knownCell,h]
  privateTerms := by
    funext i j r k
    simp only [weights,DirectFresh.RegisteredLanes.weights,linWeight,selector_eq ls c p raw,
      weight, project_eq]
    rw [sparse _ _ _ _ (raw.sized i j)]
    apply congrArg List.sum
    apply List.map_congr_left
    intro x mem
    rw [cell_weight ls c p h raw w i j x mem]
    by_cases h : x.col ≤ 8 <;> simp [privateCell,h]

private def atLane (f : Submission) (d : Replay) (i : Fin 3) (b : Batch) :=
  evaluateLane (ls i) (f.input i) (f.named i) (offset ls i) b d.omega (eqTable d.rho)

private def Inputs (f : Submission) : Prop :=
  ∀ i, f.input i = initialHash (ls i)

private def batchValue (f : Submission) (d : Replay) (g : Fin 2) (b : Batch) : E :=
  eqEval b.alpha b.rho *
    ∑ j : Fin (groupSize g), b.beta ^ j.val * (atLane ls f d (route g j) b).1

private def knownVar (f : Submission) (g : Fin 2) (b : Batch)
    (s : Fin (groupSize g) × Option (Fin 5)) : E :=
  mle b.rho (observes ls (route g s.1) s.2) + s.2.elim 0 (f.named (route g s.1))

private theorem eval_fresh (b : DirectFresh.DirectBatch E 3 5)
    (o : DirectFresh.BatchedFreshOut E b.n) (f : Submission) :
    let v := fun s : Fin b.members × Option (Fin 5) =>
      mle o.2.2.2.1 (b.known s) + s.2.elim 0 (f.named (b.run s.1))
    DirectFresh.terminal b o f.named =
      eqEval (List.ofFn o.1) o.2.2.2.1 *
        ∑ j, o.2.2.1 ^ (j.val : ℕ) *
          (MvPolynomial.eval v (b.lane j) + o.2.1 * MvPolynomial.eval v (b.ccs j)) := by
  simp only [DirectFresh.terminal, DirectFresh.DirectBatch.combination, map_mul, map_add, map_sum,
    MvPolynomial.eval_X, MvPolynomial.eval_C, MvPolynomial.eval_rename, Function.comp_def,
    Option.elim_none, Option.elim_some]

open private lanePoly ccsPoly matIndex liftQ from ProtogaLattice.Proofs.Compression.Fresh.Direct.RegisteredRows

private theorem member_eval (bound : Bound ls c p h) (g : Fin 2) (j : Fin (groupSize g))
    (v : Fin (groupSize g) × Option (Fin 5) → E) (gamma : E) :
    MvPolynomial.eval v ((batches c p h g).lane j) +
      gamma * MvPolynomial.eval v ((batches c p h g).ccs j) =
      freshResidual gamma (v (j,none)) (fun e => v (j,some e)) := by
  change MvPolynomial.eval v (lanePoly grouping j (route g j)) +
    gamma * MvPolynomial.eval v (ccsPoly c grouping j (route g j)) = _
  simp only [lanePoly, ccsPoly, bound.terms, matIndex, show ∀ i, grouping.hasLane i = true from fun _ => rfl,
    ↓reduceIte, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, List.prod_cons, List.prod_nil,
    map_mul, map_add, map_sub, map_pow, map_one, map_zero, MvPolynomial.eval_X,
    toZ_one, toZ_neg, map_neg]
  unfold freshResidual
  ring_nf
  rfl

private theorem fresh_eq (bound : Bound ls c p h) (f : Submission) (input : Inputs ls f)
    (d : Replay) (g : Fin 2) (o : DirectFresh.BatchedFreshOut E (batches c p h g).n) :
    DirectFresh.terminal (batches c p h g) o f.named = batchValue ls f d g (encodeBatch o) := by
  unfold Inputs at input
  rw [eval_fresh _ _ f]
  dsimp only [batchValue, encodeBatch]
  apply congrArg (eqEval (List.ofFn o.1) o.2.2.2.1 * ·)
  refine Finset.sum_congr (s₁ := Finset.univ (α := Fin (groupSize g))) rfl ?_
  intro j _
  apply congrArg (o.2.2.1 ^ j.val * ·)
  let b := encodeBatch o
  have vars :
      (fun s : Fin (groupSize g) × Option (Fin 5) =>
        mle o.2.2.2.1 ((batches c p h g).known s) +
          s.2.elim 0 (f.named ((batches c p h g).run s.1))) = knownVar ls f g b := by
    funext s
    have eq : (batches c p h g).known s = observes ls (route g s.1) s.2 :=
      funext (bound.known g s.1 s.2)
    rw [eq]
    rfl
  erw [vars, member_eval ls c p h bound]
  simp only [atLane, input, evaluateLane_eq]
  unfold knownVar
  simp only [Option.elim_none, add_zero, Option.elim_some]
  rfl

private abbrev Outcomes (c : Core) (p : Profile c) (h : Headers c) :=
  DirectFresh.BatchResults (batches c p h)

private noncomputable def replayed (o : Outcomes c p h) (g : Fin 2) := encodeBatch (o g)

private theorem main_eq (bound : Bound ls c p h) (f : Submission) (input : Inputs ls f)
    (d : Replay) (o : Outcomes c p h) :
    mle d.rho (DirectFresh.combinedG (DirectFresh.scalarWeights (batches c p h) grouping.group
      (weights c p) o) d.omega d.mu) =
      ∑ i : Fin 3, (atLane ls f d i (replayed c p h o (groupOf i))).2 * d.mu ^ i.val := by
  unfold Inputs at input
  unfold DirectFresh.combinedG DirectFresh.scalarWeights
  simp only [mle_finset_sum, mle_mul_right,
    bound.privateTerms, atLane, input, evaluateLane_eq]
  rfl

private def Geometry : Prop :=
  Nat.clog 2 (offset ls 2 + width (ls 2)) = 23 ∧
    rounds (ls 0) = 22 ∧ rounds (ls 1) = 22 ∧ rounds (ls 2) = 21

private def Sizes (d : Replay) : Prop :=
  (d.fresh.map fun b => (b.alpha.length,b.rho.length)) = [(22,22),(21,21)] ∧ d.rho.length = 23

private def Algebra (f : Submission) (d : Replay) : Prop :=
  ∃ o : Outcomes c p h,
    d.fresh = List.ofFn (replayed c p h o) ∧
    (∀ g, (o g).2.2.2.2 = DirectFresh.terminal (batches c p h g) (o g) f.named) ∧
    d.mainValue = f.witnessValue * mle d.rho
      (DirectFresh.combinedG (DirectFresh.scalarWeights (batches c p h)
        grouping.group (weights c p) o) d.omega d.mu)

private theorem outputs (d : Replay) (sizes : Sizes d) :
    ∃ o : Outcomes c p h, d.fresh = List.ofFn (replayed c p h o) := by
  have shape := sizes.1
  cases he : d.fresh with
  | nil => simp [he] at shape
  | cons w t =>
    cases t with
    | nil => simp [he] at shape
    | cons i t =>
      simp only [he, List.map_cons, List.cons.injEq, Prod.mk.injEq, List.map_eq_nil_iff] at shape
      rcases shape with ⟨⟨hw,_⟩,⟨hi,_⟩,rfl⟩
      have recover (b : Batch) (n : ℕ) (ha : b.alpha.length = n) :
          ∃ o : DirectFresh.BatchedFreshOut E n, encodeBatch o = b := by
        subst n
        exact ⟨⟨b.alpha.get,b.gamma,b.beta,b.rho,b.value⟩, by simp [encodeBatch]⟩
      obtain ⟨a,ha⟩ := recover w 22 hw
      obtain ⟨b,hb⟩ := recover i 21 hi
      refine ⟨Fin.cases a (fun g => Fin.cases b (fun j => Fin.elim0 j) g),?_⟩
      change [w,i] = [encodeBatch a,encodeBatch b]
      rw [ha,hb]

private theorem output_injective {o z : Outcomes c p h}
    (eq : List.ofFn (replayed c p h o) = List.ofFn (replayed c p h z)) : o = z := by
  funext i
  have hi := congrFun (List.ofFn_injective eq) i
  simp only [replayed, encodeBatch, Batch.mk.injEq] at hi
  exact Prod.ext (List.ofFn_injective hi.1) (Prod.ext hi.2.1
    (Prod.ext hi.2.2.1 (Prod.ext hi.2.2.2.1 hi.2.2.2.2)))

private theorem terminal_eqs (geometry : Geometry ls)
    (f : Submission) (d : Replay) (sizes : Sizes d)
    (a b : Batch) (he : d.fresh = [a,b]) :
    terminal ls f d = .ok () ↔
    a.value = eqEval a.alpha a.rho *
      ((atLane ls f d 0 a).1 + a.beta * (atLane ls f d 1 a).1) ∧
    b.value = eqEval b.alpha b.rho * (atLane ls f d 2 b).1 ∧
    d.mainValue = f.witnessValue * ((atLane ls f d 0 a).2 + d.mu * (atLane ls f d 1 a).2 +
      d.mu ^ 2 * (atLane ls f d 2 b).2) := by
  rcases geometry with ⟨sz,r0,r1,r2⟩
  rcases sizes with ⟨lengths,main⟩
  simp only [he,List.map_cons,List.map_nil,List.cons.injEq,Prod.mk.injEq] at lengths
  rcases lengths with ⟨⟨ha,ra⟩,⟨hb,rb⟩,_⟩
  simp only [terminal,he,sz,main,live,r0,r1,r2,ha,ra,hb,rb,beq_self_eq_true,Bool.and_self,
    ↓reduceIte, atLane]
  split_ifs <;> simp_all [beq_iff_eq] <;> first | rfl | (intro h; cases h)

private theorem algebra_iff (bound : Bound ls c p h) (f : Submission) (input : Inputs ls f)
    (d : Replay) (o : Outcomes c p h) (he : d.fresh = List.ofFn (replayed c p h o)) :
    Algebra c p h f d ↔
      (∀ g, (replayed c p h o g).value = batchValue ls f d g (replayed c p h o g)) ∧
      d.mainValue = f.witnessValue *
        (∑ i : Fin 3, (atLane ls f d i (replayed c p h o (groupOf i))).2 * d.mu ^ i.val) := by
  rw [← main_eq ls c p h bound f input d o]
  have val (g : Fin 2) : batchValue ls f d g (replayed c p h o g) = DirectFresh.terminal (batches c p h g) (o g) f.named :=
    (fresh_eq ls c p h bound f input d g (o g)).symm
  simp_rw [val]
  constructor
  · rintro ⟨z,hz,ok,main⟩
    cases output_injective c p h (he.symm.trans hz)
    exact ⟨ok,main⟩
  · rintro ⟨ok,main⟩
    exact ⟨o,he,ok,main⟩

private theorem firstValue (f : Submission) (d : Replay) (b : Batch) :
    batchValue ls f d 0 b = eqEval b.alpha b.rho *
      ((atLane ls f d 0 b).1 + b.beta * (atLane ls f d 1 b).1) := by
  unfold batchValue
  apply congrArg (eqEval b.alpha b.rho * ·)
  change (∑ j : Fin 2, b.beta ^ j.val * (atLane ls f d (route 0 j) b).1) = _
  rw [Fin.sum_univ_two]
  simp only [Fin.val_zero, Fin.val_one, pow_zero, pow_one, one_mul]
  rfl

private theorem secondValue (f : Submission) (d : Replay) (b : Batch) :
    batchValue ls f d 1 b = eqEval b.alpha b.rho * (atLane ls f d 2 b).1 := by
  unfold batchValue
  apply congrArg (eqEval b.alpha b.rho * ·)
  change (∑ j : Fin 1, b.beta ^ j.val * (atLane ls f d (route 1 j) b).1) = _
  rw [Fin.sum_univ_one]
  simp only [Fin.val_zero, pow_zero, one_mul]
  rfl

private theorem terminal_iff (bound : Bound ls c p h) (geometry : Geometry ls)
    (f : Submission) (input : Inputs ls f) (d : Replay) (sizes : Sizes d) :
    terminal ls f d = .ok () ↔ Algebra c p h f d := by
  obtain ⟨o,he⟩ := outputs c p h d sizes
  rw [algebra_iff ls c p h bound f input d o he]
  rw [terminal_eqs ls geometry f d sizes (replayed c p h o 0) (replayed c p h o 1) he]
  rw [Fin.forall_fin_two, firstValue, secondValue, Fin.sum_univ_three]
  simp only [Fin.val_zero, Fin.val_one, pow_zero, pow_one, mul_one, and_assoc]
  rw [mul_comm _ d.mu, mul_comm _ (d.mu ^ (↑(2 : Fin 3) : ℕ))]
  rfl

private theorem input_iff (f : Submission) (i : Fin 3) :
    checkInitial ls f i = .ok () ↔ f.input i = initialHash (ls i) := by
  have eq : Array.ofFn (f.input i) = Array.ofFn (initialHash (ls i)) ↔ f.input i = initialHash (ls i) := by
    refine ⟨fun e => List.ofFn_injective ?_, fun e => by rw [e]⟩
    simpa using congrArg Array.toList e
  simp only [checkInitial, ← eq]
  split_ifs with hs
  · exact ⟨fun _ => beq_iff_eq.mp hs, fun _ => rfl⟩
  · exact ⟨fun e => (by cases e), fun e => False.elim (hs (beq_iff_eq.mpr e))⟩

private theorem except_unit {α : Type} (a : Except String Unit) (b : Unit → Except String α) (y : α) :
    (a >>= b) = .ok y ↔ a = .ok () ∧ b () = .ok y := by
  cases a with
  | ok v => cases v; exact iff_of_eq (by simp [bind, Except.bind])
  | error e => simp [bind, Except.bind]

attribute [local irreducible] Key.read key30Bytes DirectFile.read DirectFile.replay

private theorem check_iff (key : Key) (hk : Key.read key30Bytes = some key) (bytes : Bytes)
    (f : Submission) (d : Replay) :
    check ls bytes = .ok (f,d) ↔
      DirectFile.read live valid23 (fun i => RegisteredLane.statement (ls i)) bytes = some f ∧
      DirectFile.replay key (fun i => RegisteredLane.pp (ls i)) (fun i => RegisteredLane.statement (ls i)) f = some d ∧
      Inputs ls f ∧ terminal ls f d = .ok () := by
  unfold check
  rw [hk]
  dsimp only
  cases hfile : DirectFile.read live valid23 (fun i => RegisteredLane.statement (ls i)) bytes with
  | none => exact ⟨fun e => (by cases e), fun e => (by cases e.1)⟩
  | some a =>
    simp only [except_unit, input_iff]
    cases hr : DirectFile.replay key (fun i => RegisteredLane.pp (ls i)) (fun i => RegisteredLane.statement (ls i)) a with
    | none =>
      exact ⟨fun e => (by cases e.2.2.2),fun e => (by cases Option.some.inj e.1; exact nomatch hr.symm.trans e.2.1)⟩
    | some b =>
      simp only [except_unit, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq, Option.some.injEq]
      constructor
      · rintro ⟨h0,h1,h2,ht,rfl,rfl⟩
        refine ⟨rfl, hr, ?_, ht⟩
        intro i
        fin_cases i <;> assumption
      · rintro ⟨rfl,hb,hin,ht⟩
        cases Option.some.inj (hr.symm.trans hb)
        exact ⟨hin 0,hin 1,hin 2,ht,rfl,rfl⟩

private abbrev Opening := Bytes → Bytes → List E → E → Bytes → Bool

private def Opens (opening : Opening) (f : Submission) (d : Replay) : Prop :=
  opening d.session f.witnessCommitment.val.2.val d.rho f.witnessValue f.opening.2.val = true

private theorem opening_iff (opening : Opening) (bytes : Bytes) :
    checkWithOpening ls bytes opening = .ok () ↔
      ∃ f d, check ls bytes = .ok (f,d) ∧ Opens opening f d := by
  unfold checkWithOpening
  cases h : check ls bytes with
  | error e => exact ⟨fun e => (by cases e), fun ⟨_,_,e,_⟩ => (by cases e)⟩
  | ok pair =>
    obtain ⟨f,d⟩ := pair
    simp only [bind, Except.bind, Except.ok.injEq, Prod.mk.injEq, Opens]
    split_ifs with ok
    · exact ⟨fun _ => ⟨f,d,⟨rfl,rfl⟩,ok⟩,fun _ => rfl⟩
    · exact ⟨fun e => (by cases e),fun ⟨_,_,⟨rfl,rfl⟩,ho⟩ => False.elim (ok ho)⟩

private structure OrderedLane where
  geometry : Protocols.Memory.Geometry
  program : Memory.Joint.Program
  rom : Memory.Joint.Rom geometry
  history : State

private def OrderedLane.statement (l : OrderedLane) : Statement := ⟨1,fun _ => 0,l.history⟩

private def OrderedLane.circuit (l : OrderedLane) :=
  Memory.Joint.Ordered.block l.program l.rom

private structure BatchRegistration where
  jobs : Fin 3 → OrderedLane
  cols : ℕ
  h8 : 4 + 4 < 2 ^ cols
  seed : List UInt8
  spans : Fin 3 → List Span
  fits : ∀ i, Circuit.V1LaneFits h8 (jobs i).circuit (spans i)
  key : Key

private def BatchRegistration.frame (b : BatchRegistration) : HeterogeneousFresh.LaneFrame 3 :=
  ⟨b.seed, fun _ => b.cols, fun _ => b.h8, fun i => (b.jobs i).circuit, b.spans, b.fits⟩

private def BatchRegistration.statements (b : BatchRegistration) (i : Fin 3) :=
  (b.jobs i).statement

private abbrev BatchRegistration.circuits (b : BatchRegistration) := b.frame.toRegistered

private structure Registration where
  batch : BatchRegistration
  profile : Profile batch.circuits
  width : profile.wVars = 23
  packed : ∀ i, profile.chunkOffset i * 2 ^ profile.chunkVars + profile.directCols i ≤ 2 ^ profile.wVars
  support : DirectFresh.RegisteredLanes.Supports batch.circuits profile grouping

private noncomputable def Registration.hash (r : Registration) (i : Fin 3) (n : ℕ) (z : State) : State :=
  let L := r.batch.circuits.lane i
  L.scheme.hash ⟨L.scheme.key,n,(r.batch.statements i).z0,z,L.scheme.default⟩

private noncomputable def Registration.header (r : Registration) : Headers r.batch.circuits :=
  fun i =>
    let s := r.batch.statements i
    let input := r.hash i 0 s.z0
    let output := r.hash i 1 s.zn
    { z0 := s.z0
      zn := s.zn
      state := Fin.append input output
      binds := by funext j; exact Fin.append_right input output j }

private def Registration.Passing (r : Registration) (opening : Opening) (f : Submission)
    (d : Replay) : Prop :=
  r.batch.seed = ScheduledFile.pinnedSeed ∧
  (∀ i (j : Fin 4), (r.header i).state (Fin.castAdd 4 j) = f.input i j) ∧
  Algebra r.batch.circuits r.profile r.header f d ∧ Opens opening f d

open Classical in
private noncomputable def Registration.accepts (r : Registration) (opening : Opening)
    (bytes : Bytes) : Prop :=
  (DirectFile.verify live valid23 r.batch.statements r.batch.key
    (fun i => (r.batch.circuits.lane i).ppElems)
    (fun f d => decide (r.Passing opening f d)) bytes).isSome

variable (r : Registration)

private structure Linked : Prop where
  seed : r.batch.seed = ScheduledFile.pinnedSeed
  key : Key.read key30Bytes = some r.batch.key
  st : (fun i => RegisteredLane.statement (ls i)) = r.batch.statements
  pp : (fun i => RegisteredLane.pp (ls i)) = fun i => (r.batch.circuits.lane i).ppElems
  geometry : Geometry ls
  physical : Physical ls r.batch.circuits r.profile

attribute [local irreducible] Duplex.hash LaneIVC.pp in
private theorem hash_eq (link : Linked ls r) (i : Fin 3) (n : ℕ) (z : State) :
    r.hash i n z =
    LaneCost.UpdateInput.Fresh.hash (RegisteredLane.pp (ls i)) n
      (RegisteredLane.statement (ls i)).z0 z laneInitAcc := by
  have stmt : RegisteredLane.statement (ls i) = r.batch.statements i := congrFun link.st i
  have pp : RegisteredLane.pp (ls i) = (r.batch.circuits.lane i).ppElems := congrFun link.pp i
  rw [stmt,pp]
  let L := r.batch.circuits.lane i
  change L.stateHash ⟨L.ppElems,n,(r.batch.statements i).z0,z,laneInitAcc⟩ =
    LaneCost.UpdateInput.Fresh.hash L.ppElems n (r.batch.statements i).z0 z laneInitAcc
  unfold LaneIVC.stateHash LaneIVC.stateTag LaneIVC.stateElems LaneCost.UpdateInput.Fresh.hash
  rfl

attribute [local irreducible] Duplex.hash LaneIVC.pp LaneIVC.stateHash LaneCost.UpdateInput.Fresh.hash in
private theorem initial_eq (link : Linked ls r) (i : Fin 3) (j : Fin 4) :
    (r.header i).state (Fin.castAdd 4 j) = initialHash (ls i) j := by
  have stmt : (RegisteredLane.statement (ls i)).z0 = (r.batch.statements i).z0 :=
    congrArg Statement.z0 (congrFun link.st i)
  let t := r.batch.statements i
  have step := Fin.append_left (r.hash i 0 t.z0) (r.hash i 1 t.zn) j
  have eq := (congrArg (r.hash i 0) stmt.symm).trans
    (hash_eq ls r link i 0 (RegisteredLane.statement (ls i)).z0)
  exact step.trans (congrFun eq j)

private theorem output_eq (link : Linked ls r) (i : Fin 3) :
    (fun j : Fin 4 => (r.header i).state (Fin.natAdd 4 j)) = outputHash (ls i) := by
  have stmt : (RegisteredLane.statement (ls i)).zn = (r.batch.statements i).zn :=
    congrArg Statement.zn (congrFun link.st i)
  exact (r.header i).binds.trans ((congrArg (r.hash i 1) stmt.symm).trans
    (hash_eq ls r link i 1 (RegisteredLane.statement (ls i)).zn))

private theorem wired (link : Linked ls r) :
    Wired ls r.batch.circuits r.header where
  width _ := rfl
  state := by
    intro i j
    change (r.header i).state j = Fin.append (initialHash (ls i)) (outputHash (ls i)) j
    induction j using Fin.addCases with
    | left j => exact (initial_eq ls r link i j).trans (Fin.append_left _ _ _).symm
    | right j => exact (congrFun (output_eq ls r link i) j).trans (Fin.append_right _ _ _).symm

private theorem rows (link : Linked ls r) :
    Bound ls r.batch.circuits r.profile r.header :=
  physical_bound _ _ _ _ link.physical (wired ls r link) (fun _ => rfl)

private theorem passing_iff (link : Linked ls r) (opening : Opening) (f : Submission) (d : Replay)
    (sizes : Sizes d) :
    r.Passing opening f d ↔ Inputs ls f ∧ terminal ls f d = .ok () ∧ Opens opening f d := by
  change r.batch.seed = ScheduledFile.pinnedSeed ∧
    (∀ i j, (r.header i).state (Fin.castAdd 4 j) = f.input i j) ∧
    Algebra r.batch.circuits r.profile r.header f d ∧ Opens opening f d ↔ _
  have input : (∀ i j, (r.header i).state (Fin.castAdd 4 j) = f.input i j) ↔ Inputs ls f := by
    exact ⟨fun hin i => funext fun j => (hin i j).symm.trans (initial_eq ls r link i j),
      fun hin i j => (initial_eq ls r link i j).trans (congrFun (hin i).symm j)⟩
  rw [input, and_iff_right link.seed]
  constructor
  · rintro ⟨hin,ha,op⟩
    exact ⟨hin,(terminal_iff _ _ _ _ (rows ls r link) link.geometry f hin d sizes).mpr ha,op⟩
  · rintro ⟨hin,ht,op⟩
    exact ⟨hin,(terminal_iff _ _ _ _ (rows ls r link) link.geometry f hin d sizes).mp ht,op⟩

private theorem read_sizes (bytes : Bytes) (f : Submission) (d : Replay)
    (decoded : DirectFile.read live valid23 r.batch.statements bytes = some f)
    (replayed : DirectFile.replay r.batch.key (fun i => (r.batch.circuits.lane i).ppElems)
      r.batch.statements f = some d) : Sizes d := by
  have len := replay_lengths replayed
  exact ⟨len.1,len.2.trans ((DirectFile.canonical _ _ _ _ _).mp decoded).2.2.1⟩

open Classical in
private theorem accepted_iff (st : Fin 3 → Statement) (key : Key) (pp : Fin 3 → State)
    (passes : Submission → Replay → Prop) (bytes : Bytes) :
    (DirectFile.verify live valid23 st key pp (fun f d => decide (passes f d)) bytes).isSome ↔
      ∃ f : Submission, ∃ d : Replay, DirectFile.read live valid23 st bytes = some f ∧
        DirectFile.replay key pp st f = some d ∧ passes f d := by
  constructor
  · intro pass
    obtain ⟨⟨f,d⟩,ok⟩ := Option.isSome_iff_exists.mp pass
    obtain ⟨read,replay,terminal⟩ := DirectFile.verified _ _ _ _ _ _ _ _ _ ok
    exact ⟨f,d,read,replay,of_decide_eq_true terminal⟩
  · rintro ⟨f,d,read,replay,pass⟩
    refine Option.isSome_iff_exists.mpr ⟨(f,d),?_⟩
    unfold DirectFile.verify
    refine Option.bind_eq_some_iff.mpr ⟨f,read,?_⟩
    refine Option.bind_eq_some_iff.mpr ⟨d,replay,?_⟩
    refine Option.bind_eq_some_iff.mpr ⟨(),?_,rfl⟩
    simp [guard,pass]

theorem checkWithOpening_iff (link : Linked ls r) (opening : Opening) (bytes : Bytes) :
    checkWithOpening ls bytes opening = .ok () ↔ r.accepts opening bytes := by
  rw [opening_iff,Registration.accepts,accepted_iff]
  refine exists_congr fun f => exists_congr fun d => ?_
  rw [check_iff ls r.batch.key link.key,link.st,link.pp]
  constructor
  · rintro ⟨⟨hd,hr,hin,ht⟩,op⟩
    exact ⟨hd,hr,(passing_iff ls r link opening f d (read_sizes r bytes f d hd hr)).mpr ⟨hin,ht,op⟩⟩
  · rintro ⟨hd,hr,pass⟩
    obtain ⟨hin,ht,op⟩ := (passing_iff ls r link opening f d (read_sizes r bytes f d hd hr)).mp pass
    exact ⟨⟨hd,hr,hin,ht⟩,op⟩

theorem direct_iff (link : Linked ls r) (bytes : Bytes) :
    checkWithOpening ls bytes verifyOpening = .ok () ↔ r.accepts verifyOpening bytes :=
  checkWithOpening_iff ls r link verifyOpening bytes

private def Registration.BindsRows (r : Registration) : Prop :=
  r.batch.circuits.RowBinding r.profile r.header (batches r.batch.circuits r.profile r.header) grouping.group
    (weights r.batch.circuits r.profile)

theorem submitted (bytes : Bytes) (ok : checkWithOpening ls bytes verifyOpening = .ok ()) :
    (∀ reg : Registration, Linked ls reg → reg.accepts verifyOpening bytes ∧ reg.BindsRows) ∧
    ∃ (key : Key) (f : Submission) (d : Replay) (response : AkitaTerminalCheck.Response),
      Key.read key30Bytes = some key ∧
      bytes = DirectFile.header ++ (DirectFile.codec 3 live valid23).encode f ∧
      (∀ i, (RegisteredLane.statement (ls i)).steps = 1) ∧
      DirectFile.replay key (fun i => RegisteredLane.pp (ls i))
        (fun i => RegisteredLane.statement (ls i)) f = some d ∧
      W23.verify d.session f.witnessCommitment.val.2.val d.rho f.witnessValue
        f.opening.2.val = some response ∧ response.remaining = [] := by
  constructor
  · intro reg linked
    exact ⟨(direct_iff ls reg linked bytes).mp ok,DirectFresh.RegisteredLanes.rowBinding _ _ _ _
      (DirectFresh.RegisteredLanes.packed_of_bounds _ _ reg.packed) reg.support⟩
  obtain ⟨f,d,passed,opens⟩ := (opening_iff ls verifyOpening bytes).mp ok
  cases hk : Key.read key30Bytes with
  | none => unfold check at passed; rw [hk] at passed; cases passed
  | some key =>
    obtain ⟨decoded,replayed,_⟩ := (check_iff ls key hk bytes f d).mp passed
    unfold Opens verifyOpening at opens
    obtain ⟨response,verified⟩ := Option.isSome_iff_exists.mp opens
    obtain ⟨encoded,⟨_,one⟩,_⟩ := (DirectFile.canonical ..).mp decoded
    exact ⟨key,f,d,response,rfl,encoded,one,replayed,verified,(W23.verified verified).2.2.2.1⟩


open ProtogaLattice.Tests.ExecJointLive

section
variable {e : ℕ} (b : JointHistory.Batch e 3) (fit : b.Fits)

private def orderedBatch : BatchRegistration where
  jobs i := ⟨(b.jobs i).geometry, (b.jobs i).program, (b.jobs i).rom, (b.jobs i).finish⟩
  cols := e
  h8 := b.h8
  seed := b.seed
  spans := b.spans
  fits := fit.layout
  key := b.key

variable (one : ∀ i, b.counts i = 1) (profile : Profile (orderedBatch b fit).circuits)
  (width23 : profile.wVars = 23)
  (packed : ∀ i, profile.chunkOffset i * 2 ^ profile.chunkVars + profile.directCols i ≤ 2 ^ profile.wVars)
  (support : DirectFresh.RegisteredLanes.Supports (orderedBatch b fit).circuits profile grouping)

private def orderedRegistration : Registration := ⟨orderedBatch b fit, profile, width23, packed, support⟩

private noncomputable def checkpointBase : Base 32 where
  reg := {
    e := e
    k := 3
    batch := b
    fits := fit
    one := one
    profile := profile
    header := (orderedRegistration b fit profile width23 packed support).header
    aligned := fun _ => ⟨rfl, rfl⟩
    groups := 2
    split := grouping
    degree := fun _ => rfl
    size := by decide
    width := by decide
    packed := packed
    support := support }
  commitmentBytes := 471
  valid := valid23
  opening := fun _ _ cm point value data session => verifyOpening session cm point value data

theorem ordered_iff
    (linked : Linked ls (orderedRegistration b fit profile width23 packed support)) (bytes : Bytes) :
    checkWithOpening ls bytes verifyOpening = .ok () ↔
      (checkpointBase b fit one profile width23 packed support).accepts bytes := by
  have tag : kind b.counts = 17 := (kind_iff _ _).mpr (.inl ⟨rfl,one⟩)
  have st : b.registry.statements = (orderedBatch b fit).statements := by
    funext i
    exact congrArg (fun n => Statement.mk n 0 (b.jobs i).finish) (one i)
  constructor
  · intro ok
    have accepted := (direct_iff ls _ linked bytes).mp ok
    obtain ⟨_, f, _, _, _, encoded, _⟩ := (submitted ls bytes ok).2
    refine ⟨?_,?_⟩
    · change bytes[3]? = some (kind b.counts)
      rw [tag, encoded]
      rfl
    · cases profile
      simp only at width23
      subst_vars
      unfold Registration.accepts orderedRegistration at accepted
      erw [← st] at accepted
      exact accepted
  · intro ok
    apply (direct_iff ls _ linked bytes).mpr
    cases profile
    simp only at width23
    subst_vars
    unfold Registration.accepts orderedRegistration
    erw [← st]
    exact ok.2

end

end CreateHistory.DirectCheck

#audit_axioms CreateHistory.DirectCheck.checkWithOpening_iff
#audit_axioms CreateHistory.DirectCheck.direct_iff
#audit_axioms CreateHistory.DirectCheck.submitted
#audit_axioms CreateHistory.DirectCheck.ordered_iff
