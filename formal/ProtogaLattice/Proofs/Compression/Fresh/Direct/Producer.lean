import Std.Data.HashSet.Lemmas
import ProtogaLattice.Proofs.Compression.Fresh.Direct.Split
import ProtogaLattice.Proofs.Compression.Argument.HonestRounds

/-! # Executable DirectFresh messages for the degree-eight sum-check -/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Compression.Lib Reference

namespace Split

variable {E : Type} [Field E] {m n k : ℕ}

private def basis (k i : ℕ) : UPoly E :=
  let others := (List.range k).filter fun j => j != i
  let denom := (others.map fun j : ℕ => (i : E) - j).prod
  denom⁻¹ • UPoly.prod (others.map fun j : ℕ => ⟨[-(j : E), 1]⟩)

private theorem basis_eq (k i : ℕ) :
    (basis (E := E) k i).toPoly = Lagrange.basis (range k) (fun n => (n : E)) i := by
  let others := (List.range k).filter fun j => j != i
  have unique : others.Nodup := List.nodup_range.filter _
  have erased : others.toFinset = (range k).erase i := by
    ext j
    simp [others, and_comm]
  rw [basis, UPoly.toPoly_smul, UPoly.toPoly_prod, Lagrange.basis, ← erased]
  simp only [Lagrange.basisDivisor, prod_mul_distrib, ← map_prod]
  rw [prod_inv_distrib]
  simp only [List.prod_toFinset _ unique, List.map_map, Function.comp_def, UPoly.toPoly_cons,
    UPoly.toPoly_nil, map_one, mul_zero, add_zero, mul_one, map_neg, neg_add_eq_sub]
  rfl

/-- Interpolate at the natural nodes from zero through `k - 1`. -/
def interpolate (v : Vector E k) : UPoly E :=
  UPoly.sum (List.ofFn fun i : Fin k => v[i.val] • basis k i.val)

theorem interpolate_eq (v : Vector E k) (sample : ℕ → E)
    (agree : ∀ i : Fin k, v[i.val] = sample i.val) :
    (interpolate v).toPoly = Lagrange.interpolate (range k) (fun n => (n : E)) sample := by
  rw [interpolate, UPoly.toPoly_sum, List.map_ofFn, List.sum_ofFn, Lagrange.interpolate_apply,
    ← Fin.sum_univ_eq_sum_range]
  simp only [Function.comp_def, UPoly.toPoly_smul, basis_eq, agree]

variable (lane : Fin m → Bool) (T : Fin m × Option (Fin 5) → ℕ → E)

/-- Prepare each member once, then combine the quotient samples at all eight nodes. -/
def samples (γ β : E) (point pre suffix : List E) (plan : Fin m → Schedule) : Vector E 8 :=
  let pairs := 2 ^ suffix.length
  let t := fun j l => fold point (T (j, l))
  let gates := Vector.ofFn fun j : Fin m =>
    let col := fun l => t j (some (wire (lane j) l))
    prepare pairs (eqAt suffix) (col 0) (col 1) (col 2) (col 3) (plan j)
  let weights := Vector.ofFn fun j : Fin m => β ^ j.val
  let prefixWeight := eqEval pre point
  Vector.ofFn fun x : Fin 8 =>
    prefixWeight * ∑ j : Fin m, weights[j.val] *
      ((if lane j then ∑ i ∈ range pairs, eqAt suffix i *
        laneGate true (fun l => bindLow (x.val : E) (t j l) i) else 0) +
        γ * gates[j.val].eval x.val)

/-- A degree-eight round after the challenges in `point`, or zero once there are no more rounds.
The schedule refers to the original row pairs. -/
def round (α : Fin n → E) (γ β : E) (point : List E) (plan : Fin m → Schedule := fun _ => {}) :
    UPoly E :=
  let coords := List.ofFn α
  match coords.drop point.length with
  | [] => 0
  | r :: suffix =>
    let v := samples lane T γ β point (coords.take point.length) suffix (fun j => (plan j).after point.length)
    (⟨[1 - r, 2 * r - 1]⟩ : UPoly E) * interpolate v

/-- Full round message, constant coefficient first. -/
def message (α : Fin n → E) (γ β : E) (point : List E) (plan : Fin m → Schedule := fun _ => {}) :
    Vector E 9 :=
  let p := round lane T α γ β point plan
  Vector.ofFn fun i : Fin 9 => p.coeff i.val

/-- The message at each round uses only earlier draws. -/
def messages (α : Fin n → E) (γ β : E) (draws : Fin n → E) (plan : Fin m → Schedule := fun _ => {}) :
    Vector (Vector E 9) n :=
  let path := List.ofFn draws
  let plans := Vector.ofFn plan
  Vector.ofFn fun i : Fin n => message lane T α γ β (path.take i.val) (fun j => plans[j.val])

def coefficients (v : Vector (Vector E 9) n) (i : Fin n) : Fin 9 → E := fun j => v[i.val][j.val]

end Split

namespace DirectBatch

open Split

variable {E : Type} [Field E] {k : ℕ} (B : DirectBatch E k 5)
  (lane : Fin B.members → Bool) (T : Fin B.members × Option (Fin 5) → ℕ → E)

theorem samples_eq (γ β : E) (point pre suffix : List E) (plan : Fin B.members → Schedule)
    (x : Fin 8) : (Split.samples lane T γ β point pre suffix plan)[x.val] =
      B.splitSample lane T γ β point pre suffix plan x.val := by
  simp only [samples, Vector.getElem_ofFn, splitSample, gateSample]
  congr 1
  refine sum_congr rfl fun j _ => ?_
  cases h : lane j <;> simp [laneGate]

theorem round_toPoly (α : Fin B.n → E) (γ β r : E) (point pre suffix : List E)
    (split : List.ofFn α = pre ++ r :: suffix) (len : pre.length = point.length)
    (plan : Fin B.members → Schedule) :
    (Split.round lane T α γ β point plan).toPoly =
      B.splitRound lane T γ β r point pre suffix (fun j => (plan j).after point.length) := by
  simp only [Split.round, split, ← len, List.drop_left, List.take_left, UPoly.toPoly_mul,
    UPoly.toPoly_cons, UPoly.toPoly_nil, mul_zero, add_zero, splitRound]
  rw [mul_comm X, interpolate_eq _ _ (B.samples_eq lane T γ β point pre suffix _)]

end DirectBatch

namespace RegisteredLanes

open Split Memory Lane.CompressedArgument

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "F" => Fq2 fieldModulus 2

variable {k groups : ℕ} (C : RegisteredLanes k) (P : DirectProfile C.lane) {link : C.HeaderLink}
  (hdr : ∀ c, DirectProfile.DirectHeader (C.lane c) (link c)) (S : Grouping k groups) (g : Fin groups)

theorem round_eq (terms : HasPowerRows C S g)
    (T : Fin (S.m g) × Option (Fin 5) → ℕ → F) (α : Fin (S.n g) → F)
    (γ β : F) (point : List F) (short : point.length < S.n g) (plan : Fin (S.m g) → Schedule)
    (valid : (batch C P hdr S g).InitialSchedule (fun j => S.hasLane (S.run g j)) T plan) :
    (Split.round (fun j => S.hasLane (S.run g j)) T α γ β point plan).toPoly =
      (batch C P hdr S g).rounds T α γ β point := by
  have room : point.length < (List.ofFn α).length := by simpa using short
  have split := (List.take_append_drop point.length (List.ofFn α)).symm
  rw [List.drop_eq_getElem_cons room] at split
  have len : ((List.ofFn α).take point.length).length = point.length :=
    List.length_take.trans (min_eq_left room.le)
  exact (DirectBatch.round_toPoly (batch C P hdr S g) _ T α γ β _ point _ _ split len plan).trans
    (batch_splitRound_eq C P hdr S g terms T α γ β _ point _ _ split len plan valid)

theorem degree_eight (terms : HasPowerRows C S g) (width : S.d g = 8) :
    (batch C P hdr S g).Degree := by
  refine degree C P hdr S g (by omega) ?_
  intro j t ht
  rw [terms j] at ht
  simp only [List.mem_cons, List.not_mem_nil, or_false] at ht
  rcases ht with rfl | rfl | rfl <;> simp [width]

theorem checkRounds_messages (terms : HasPowerRows C S g) (width : S.d g = 8)
    (T : Fin (S.m g) × Option (Fin 5) → ℕ → F) (α : Fin (S.n g) → F) (γ β : F)
    (draws : Fin (S.n g) → F) (plan : Fin (S.m g) → Schedule)
    (valid : (batch C P hdr S g).InitialSchedule (fun j => S.hasLane (S.run g j)) T plan) :
    checkRounds (coefficients (messages (fun j => S.hasLane (S.run g j)) T α γ β draws plan)) draws
      ((batch C P hdr S g).truth T α γ β []) =
      some ((batch C P hdr S g).truth T α γ β (List.ofFn draws)) := by
  let B := batch C P hdr S g
  have model : RoundTruth 8 (S.n g) (B.truth T α γ β) (B.rounds T α γ β) := by
    rw [← width]
    exact (B.roundTruth T (degree_eight C P hdr S g terms width)).roundTruth α γ β
  refine checkRounds_honest _ draws model [] (by simp) ?_
  intro i
  have short : ((List.ofFn draws).take i.val).length < S.n g :=
    List.length_take.trans_lt ((min_le_left _ _).trans_lt i.isLt)
  unfold coefficients
  simp only [messages, message, Vector.getElem_ofFn, List.nil_append, ← UPoly.coeff_toPoly,
    round_eq C P hdr S g terms T α γ β _ short plan valid]
  exact coeffPoly_coeff _ (model.degree _ short)

/-- Rows that may have a power term, from the public fourth matrix of each batch member. -/
def powerSchedule (j : Fin (S.m g)) : Schedule :=
  let cells := (C.lane (S.run g j)).dk.cs.mats 3
  let pairs := Std.HashSet.ofList (cells.map fun c => c.row.val / 2)
  { power := pairs.contains }

theorem powerSchedule_valid (fits : Packed C P) (size : S.n g ≤ 25) (W : ℕ → ZMod fieldModulus) :
    (batch C P hdr S g).InitialSchedule (fun j => S.hasLane (S.run g j))
      ((batch C P hdr S g).columns P.wVars (embedTable W)
        (weights C P S)) (powerSchedule C S g) := by
  intro j
  constructor
  · intro i hi absent
    change i < 2 ^ (S.n g - 1) at hi
    have small : i < 2 ^ 24 := hi.trans_le (Nat.pow_le_pow_right (by decide) (by omega))
    have zero (r : Fin (2 ^ (6 + 19))) (pair : r.val / 2 = i) :
        (batch C P hdr S g).columns P.wVars (embedTable W)
          (weights C P S) (j, some (wire (S.hasLane (S.run g j)) 3)) r.val = 0 := by
      have empty : ((C.lane (S.run g j)).dk.cs.mats 3).filter (fun c => decide (c.row = r)) = [] := by
        refine List.filter_eq_nil_iff.mpr fun c hc => ?_
        simp only [decide_eq_true_eq]
        intro eq
        have member : (powerSchedule C S g j).power i = true := by
          simp only [powerSchedule, Std.HashSet.contains_ofList,
            List.contains_iff_mem, List.mem_map]
          exact ⟨c, hc, eq ▸ pair⟩
        simp [absent] at member
      refine (namedMatrix C P hdr S fits W g j 3 r).trans ?_
      rw [FqCCS.mulVecC, empty, List.foldr_nil, toZ_zero, map_zero]
    exact ⟨zero ⟨2 * i, by omega⟩ (by simp), zero ⟨2 * i + 1, by omega⟩ (by simp; omega)⟩
  · intro _ _ h
    cases h

theorem checkRounds_zero (terms : HasPowerRows C S g) (width : S.d g = 8)
    (fits : Packed C P) (size : S.n g ≤ 25) (W : ℕ → ZMod fieldModulus)
    (clear : Cleared (batch C P hdr S) (weights C P S) (embedTable W) P.wVars)
    (α : Fin (S.n g) → F) (γ β : F) (draws : Fin (S.n g) → F) :
    let B := batch C P hdr S g
    let T := B.columns P.wVars (embedTable W) (weights C P S)
    let lanes := fun j => S.hasLane (S.run g j)
    let v := messages lanes T α γ β draws (powerSchedule C S g)
    checkRounds (coefficients v) draws 0 = some (B.truth T α γ β (List.ofFn draws)) := by
  intro B T lanes v
  have zero (t : ℕ → F) (ok : ∀ i < 2 ^ B.n, t i = 0) : mle (List.ofFn α) t = 0 := by
    rw [← mle_const (List.ofFn α) 0]
    exact mle_congr _ (fun i hi => ok i (by simpa using! hi))
  have start : B.truth T α γ β [] = 0 := by
    refine ((B.roundTruth T (degree_eight C P hdr S g terms width)).start α γ β).trans ?_
    refine sum_eq_zero fun j _ => ?_
    erw [zero _ (clear g j).1, zero _ (clear g j).2, mul_zero, add_zero, zero_mul]
  rw [← start]
  exact checkRounds_messages C P hdr S g terms width T α γ β draws _ (powerSchedule_valid C P hdr S g fits size W)

end RegisteredLanes

end ProtogaLattice.Exec.IVC.DirectFresh
