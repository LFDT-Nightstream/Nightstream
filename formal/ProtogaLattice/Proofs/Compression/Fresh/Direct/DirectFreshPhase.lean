import ProtogaLattice.Foundations.Sumcheck.Refinement
import ProtogaLattice.Proofs.Compression.Fresh.Direct.ScalarSubstitution
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SplitFile

/-! # Base-to-extension DirectFresh rounds and registered file substitution -/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Lane.CompressedArgument Lane.DirectFile.Fresh RegisteredLanes Reference
open Polynomial ProtogaLattice.Compression.Lib
open Finset hiding fold
attribute [local instance] Circuit.fact_nonSquare_v1

local notation "embed" => algebraMap Base E

private theorem baseToExt_transition (a b : Base) (r : E) :
    embed a + r * embed (b - a) = (1 - r) * embed a + r * embed b := by
  rw [map_sub]
  ring

variable {m n : ℕ} (lane : Fin m → Bool) (T : Fin m × Option (Fin 5) → ℕ → Base)
  (α : Fin n → E) (γ β : E)

private theorem quotient_degree (point : List E) :
    (atPrefix lane (embedTable ∘ T) α γ β point).toPoly.natDegree ≤ 7 := by
  let B : DirectBatch E m 5 :=
    { n, d := 8, members := m, run := id, known := 0
      lane := fun j => laneGate (lane j) (fun l => MvPolynomial.X (j, l))
      ccs := fun j => powerGate (lane j) (fun l => MvPolynomial.X (j, l)) }
  have shape : B.PowerRows lane := ⟨fun _ => rfl, fun _ => rfl⟩
  unfold atPrefix
  erw [Reference.quotient_eq B lane _ shape]
  exact B.quotient_degree lane _ shape ..

noncomputable def directFreshRoundSpec : RoundSpec E n where
  round := (Reference.prover lane (embedTable ∘ T) α γ β).toSpec

private abbrev Tables (K : Type) (m : ℕ) := Vector (Vector (Array K) 6) m

private def pack {K : Type} (bits : ℕ) (t : Fin m × Option (Fin 5) → ℕ → K) : Tables K m :=
  Vector.ofFn fun j => Vector.ofFn fun l =>
    Array.ofFn fun y : Fin (2 ^ bits) => t (j, Fin.cases none some l) y.val

private def cell {K : Type} [Zero K] (t : Tables K m) (c : Fin m × Option (Fin 5)) (y : ℕ) : K :=
  ((t.get c.1).get (c.2.elim 0 Fin.succ))[y]?.getD 0

private theorem cell_pack {K : Type} [Zero K] (bits : ℕ) (t : Fin m × Option (Fin 5) → ℕ → K)
    (c : Fin m × Option (Fin 5)) (y : ℕ) (hy : y < 2 ^ bits) :
    cell (pack bits t) c y = t c y := by
  rcases c with ⟨j, _ | l⟩ <;> simp [cell, pack, Vector.get, hy] <;> rfl

private inductive Phase (m : ℕ) : ℕ → Type
  | base (t : Tables Base m) : Phase m 0
  | ext {i : ℕ} (scale : E) (t : Tables E m) : Phase m (i + 1)

namespace Phase

variable {i : ℕ}

private def scale : Phase m i → E
  | .base _ => 1
  | .ext s _ => s

private def column : Phase m i → Fin m × Option (Fin 5) → ℕ → E
  | .base t => fun c => embedTable (cell t c)
  | .ext _ t => cell t

private def halve (r : E) : Phase m i → Fin m × Option (Fin 5) → ℕ → E
  | .base t => fun c y =>
    let a := cell t c (2 * y)
    embed a + r * embed (cell t c (2 * y + 1) - a)
  | .ext _ t => fun c => bindLow r (cell t c)

private theorem halve_eq (r : E) (st : Phase m i) (c : Fin m × Option (Fin 5)) (y : ℕ) :
    halve r st c y = bindLow r (column st c) y := by
  cases st with
  | base => exact baseToExt_transition ..
  | ext => rfl

private def gate (st : Phase m i) (j : Fin m) (y x : ℕ) : E :=
  match st with
  | .base t =>
    let v := fun l => bindLow (x : Base) (cell t (j, l)) y
    embed (laneGate (lane j) v) + γ * embed (powerGate (lane j) v)
  | .ext _ t =>
    let v := fun l => bindLow (x : E) (cell t (j, l)) y
    laneGate (lane j) v + γ * powerGate (lane j) v

private theorem gate_eq (st : Phase m i) (j : Fin m) (y x : ℕ) :
    gate lane γ st j y x =
      let v := fun l => bindLow (x : E) (column st (j, l)) y
      laneGate (lane j) v + γ * powerGate (lane j) v := by
  cases st with
  | base => simp [gate, column, laneGate, powerGate, embedTable, bindLow, apply_ite]
  | ext => rfl

private def samples (st : Phase m i) (suffix : List E) : Vector E 8 :=
  Vector.ofFn fun x => ∑ y ∈ range (2 ^ suffix.length), (st.scale * eqAt suffix y) *
    ∑ j, β ^ j.val * gate lane γ st j y x.val

private def Valid (st : Phase m i) (pre : Fin i → E) : Prop :=
  st.scale = eqEval ((List.ofFn α).take i) (List.ofFn pre) ∧
    ∀ c y, y < 2 ^ (n - i) → st.column c y = fold (List.ofFn pre) (embedTable (T c)) y

private theorem Valid.pair {i : Fin n} {st : Phase m i.val} {pre : Fin i → E}
    (h : Valid T α st pre) (x : E) (c : Fin m × Option (Fin 5)) {y : ℕ}
    (hy : y < 2 ^ (n - (i.val + 1))) :
    bindLow x (st.column c) y = bindLow x (fold (List.ofFn pre) (embedTable (T c))) y := by
  have size : 2 ^ (n - i.val) = 2 ^ (n - (i.val + 1)) * 2 := by
    rw [← pow_succ, show n - (i.val + 1) + 1 = n - i.val by omega]
  rw [bindLow, bindLow, h.2 _ _ (by omega), h.2 _ _ (by omega)]

private theorem samples_eq (i : Fin n) (st : Phase m i.val) (pre : Fin i → E)
    (h : Valid T α st pre) (x : Fin 8) :
    (samples lane γ β st ((List.ofFn α).drop (i.val + 1)))[x.val] =
      (atPrefix lane (embedTable ∘ T) α γ β (List.ofFn pre)).toPoly.eval (x.val : E) := by
  rw [samples, Vector.getElem_ofFn, h.1, atPrefix, Reference.quotient, UPoly.toPoly_sum,
    List.map_map, List.length_ofFn, ← List.sum_toFinset _ List.nodup_range, List.toFinset_range]
  simp only [Function.comp_def, UPoly.toPoly_smul, UPoly.toPoly_sum, List.map_ofFn, List.sum_ofFn,
    Reference.gate_eq, line_eq, eval_finsetSum, eval_mul, eval_C, eval_add]
  refine sum_congr rfl fun y hy => congrArg (_ * ·) (sum_congr rfl fun j _ => ?_)
  simp only [mem_range, List.length_drop, List.length_ofFn] at hy
  simp only [gate_eq, laneGate, powerGate, apply_ite (eval _), eval_mul, eval_add, eval_sub,
    eval_pow, eval_one, eval_zero, lineAt_eval, h.pair T α _ _ hy]

private theorem scale_step (p q : List E) (len : p.length = q.length) (a r : E) :
    eqEval (p ++ [a]) (q ++ [r]) = eqEval p q * (r * a + (1 - r) * (1 - a)) := by
  induction p generalizing q with
  | nil =>
    obtain rfl : q = [] := List.length_eq_zero_iff.mp len.symm
    simp [eqEval, mul_comm]
  | cons b p ih =>
    cases q with
    | nil => simp at len
    | cons x q => simp only [List.cons_append, eqEval, ih q (Nat.succ.inj len), mul_assoc]

private def step (i : Fin n) (st : Phase m i.val) (r : E) : Phase m (i.val + 1) :=
  .ext (st.scale * (r * α i + (1 - r) * (1 - α i))) (pack (n - (i.val + 1)) (halve r st))

private theorem step_valid (i : Fin n) (st : Phase m i.val) (pre : Fin i → E)
    (h : Valid T α st pre) (r : E) : Valid T α (step α i st r) (Fin.snoc pre r) := by
  simp only [Valid, step, column, ofFn_snoc]
  constructor
  · rw [List.take_succ_eq_append_getElem (by simp), List.getElem_ofFn,
      scale_step _ _ (by simp), h.1]
    rfl
  · intro c y hy
    rw [cell_pack _ _ _ _ hy, halve_eq, fold_append_single, h.pair T α _ _ hy]

private def quotient (i : Fin n) (st : Phase m i.val) : UPoly E :=
  Split.interpolate (samples lane γ β st ((List.ofFn α).drop (i.val + 1)))

private theorem quotient_eq (i : Fin n) (st : Phase m i.val) (pre : Fin i → E)
    (h : Valid T α st pre) :
    (quotient lane α γ β i st).toPoly =
      (atPrefix lane (embedTable ∘ T) α γ β (List.ofFn pre)).toPoly := by
  let q := (atPrefix lane (embedTable ∘ T) α γ β (List.ofFn pre)).toPoly
  rw [quotient, Split.interpolate_eq _ (fun x => q.eval (x : E)) (samples_eq lane T α γ β i st pre h)]
  refine (Lagrange.eq_interpolate_of_eval_eq _ (natCast_injOn_fq2 (by decide)) ?_
    (fun _ _ => rfl)).symm
  rw [card_range]
  refine degree_le_natDegree.trans_lt ?_
  exact_mod_cast Nat.lt_succ_of_le (quotient_degree lane T α γ β (List.ofFn pre))

end Phase

def directFreshPhaseRefinement : Refinement (directFreshRoundSpec lane T α γ β) where
  State := Phase m
  init := .base (pack n T)
  emit i st := (⟨[1 - α i, 2 * α i - 1]⟩ : UPoly E) *
    Phase.quotient lane α γ β i st
  bind := Phase.step α
  Inv _ := Phase.Valid T α
  initial := by
    refine ⟨rfl, fun c y hy => ?_⟩
    simp [Phase.column, embedTable, cell_pack n T c y hy, fold]
  correct i st pre h := by
    rw [UPoly.toPoly_mul, Phase.quotient_eq lane T α γ β i st pre h]
    exact (UPoly.toPoly_mul ..).symm
  preserve := Phase.step_valid T α

def directFreshPhaseSend : Send n :=
  fromPrefix fun α γ β i pre =>
    let st := (directFreshPhaseRefinement lane T α γ β).stateAt i.isLt.le pre
    let q := Phase.quotient lane α γ β i st
    Vector.ofFn fun j => q.coeff (j.val + 1)

theorem directFreshPhase_agrees :
    Agrees (directFreshPhaseSend (n := n) lane T) (Reference.tail lane (embedTable ∘ T)) := by
  apply fromPrefix_agrees
  intro α γ β i pre
  have ok := (directFreshPhaseRefinement lane T α γ β).stateAt_inv i.isLt.le pre
  funext j
  change (Vector.ofFn _)[j.val] = _
  rw [Vector.getElem_ofFn, ← UPoly.coeff_toPoly, Phase.quotient_eq lane T α γ β i _ pre ok,
    UPoly.coeff_toPoly]
  rfl

private theorem tail_congr {U V : Fin m × Option (Fin 5) → ℕ → E}
    (same : ∀ c y, y < 2 ^ n → U c y = V c y) :
    Agrees (Reference.tail (n := n) lane U) (Reference.tail lane V) := by
  intro α γ β point short
  have eq : atPrefix lane U α γ β point = atPrefix lane V α γ β point := by
    unfold atPrefix Reference.quotient
    apply congrArg UPoly.sum
    refine List.map_congr_left fun i hi => ?_
    simp only [List.mem_range, List.length_drop, List.length_ofFn] at hi
    have size : 2 ^ (n - point.length) = 2 ^ (n - (point.length + 1)) * 2 := by
      rw [← pow_succ, show n - (point.length + 1) + 1 = n - point.length by omega]
    have lines (c) : line (fold point (U c)) i = line (fold point (V c)) i := by
      have h := fold_congr point (n - point.length) (t := U c) (u := V c)
        (by rw [Nat.add_sub_of_le short.le]; exact same c)
      rw [line, line, h _ (by omega), h _ (by omega)]
    simp only [lines]
  unfold Reference.tail
  rw [eq]

namespace Joint.Registered

variable {budget : ℕ} (r : Registered budget)
  (tables : ∀ g, Fin (r.split.m g) × Option (Fin 5) → ℕ → Base)

def phaseSender : r.Sender := fun g => directFreshPhaseSend (r.laneFlags g) (tables g)

theorem phaseSender_agrees_split (W : ℕ → Base)
    (columns : ∀ g c y, y < 2 ^ (r.split.n g) → embedTable (tables g c) y = r.columns g W c y)
    (g : Fin r.groups) :
    Agrees (r.phaseSender tables g) (r.splitSend (fun i => r.columns i W) g) := by
  rw [r.splitSend_eq]
  have h := directFreshPhase_agrees (n := r.split.n g) (r.laneFlags g) (tables g)
  intro α γ β point short
  exact (h α γ β point short).trans
    (tail_congr (r.laneFlags g) (U := embedTable ∘ tables g) (V := r.columns g W)
      (columns g) α γ β point short)

theorem phase_file (W : ℕ → Base)
    (columns : ∀ g c y, y < 2 ^ (r.split.n g) → embedTable (tables g c) y = r.columns g W c y)
    {bytes : ℕ} {valid : Bytes → Bool} (file : Lane.DirectFile.File r.k (r.fileProfile bytes) valid)
    (fits : r.profile.wVars < Params.v1Modulus) :
    r.fileBy W file fits (r.phaseSender tables) = r.withScalar W file fits :=
  (r.fileBy_congr W file fits (r.phaseSender_agrees_split tables W columns)).trans
    (r.split_file W file fits)

end Joint.Registered
end ProtogaLattice.Exec.IVC.DirectFresh
