import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Histogram
import Mathlib.Algebra.BigOperators.ModEq
import Mathlib.Tactic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.Data.Fintype.BigOperators
import NightstreamFPrime.Spec.Compression.Akita.ChallengeFamily

/-! The packed histogram counts the assignments of a sparse family by their score, and the
assignments are the members of `SparseFamily` (Akita Appendix H.2, (291)). -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.PackedTail
open Finset

def pack {α : Type} (s : Finset α) (base : ℕ) (score : α → ℕ) : ℕ :=
  ∑ a ∈ s, base ^ score a

theorem tail {α : Type} (s : Finset α) (base cut : ℕ) (score : α → ℕ)
    (bounded : s.card < base-1) :
    (pack s base score / base^cut) % (base-1) = (s.filter (fun x => cut ≤ score x)).card := by
  classical
  let high := s.filter fun x => cut ≤ score x
  let low := s.filter fun x => ¬ cut ≤ score x
  have pos : 0 < base := by omega
  have high_le : high.card ≤ s.card := card_le_card (filter_subset ..)
  have low_le : low.card ≤ s.card := card_le_card (filter_subset ..)
  have parts : pack s base score = pack low base score + base^cut * pack high base (fun x => score x - cut) := by
    rw [pack,← sum_filter_add_sum_filter_not s (fun x => cut ≤ score x)]
    rw [add_comm]
    apply congrArg₂ (·+·) rfl
    rw [pack,mul_sum]
    apply sum_congr rfl
    intro a ha
    have le := (mem_filter.mp ha).2
    rw [←pow_add,Nat.add_sub_of_le le]
  have small : pack low base score < base^cut := by
    cases cut with
    | zero => simp [low,pack]
    | succ k =>
      calc
        _ ≤ ∑ _x ∈ low, base ^ k := by
          apply sum_le_sum
          intro a ha
          have below := (mem_filter.mp ha).2
          exact Nat.pow_le_pow_right pos (by omega)
        _ = low.card * base^k := by simp
        _ < base * base^k := Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos pos)
        _ = base^(k+1) := by rw [pow_succ,Nat.mul_comm]
  rw [parts,Nat.add_mul_div_left _ _ (Nat.pow_pos pos),Nat.div_eq_of_lt small,zero_add]
  have base_one : base ≡ 1 [MOD base-1] := by
    obtain ⟨n,rfl⟩ := Nat.exists_eq_succ_of_ne_zero pos.ne'
    simp only [Nat.succ_sub_one]
    show (n+1)%n = 1%n
    simp
  have same : pack high base (fun x => score x - cut) ≡ high.card [MOD base-1] := by
    unfold pack
    have he : ∀ i ∈ high, base ^ (score i-cut) ≡ 1 [MOD base-1] := by
      intro i _
      simpa only [one_pow] using base_one.pow (score i-cut)
    simpa using Nat.ModEq.sum he
  exact Eq.trans same (Nat.mod_eq_of_lt (high_le.trans_lt bounded))
end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.PackedTail

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Histogram

open Finset

abbrev Digit := Fin 5

def one : Digit → Nat := ![0,1,1,0,0]
def two : Digit → Nat := ![0,0,0,1,1]
def weight (w : Weights) : Digit → Nat :=
  ![0,w.posOne,w.negOne,w.posTwo,w.negTwo]

def countOne {n : Nat} (f : Fin n → Digit) : Nat :=
  ∑ j, one (f j)

def countTwo {n : Nat} (f : Fin n → Digit) : Nat :=
  ∑ j, two (f j)

def score {n : Nat} (ws : Fin n → Weights) (f : Fin n → Digit) : Nat :=
  ∑ j, weight (ws j) (f j)

def assignments (n u v : Nat) : Finset (Fin n → Digit) :=
  univ.filter fun f => countOne f = u ∧ countTwo f = v

def packed {n : Nat} (ws : Fin n → Weights) (base u v : Nat) : Nat :=
  ∑ f ∈ assignments n u v, base ^ score ws f

def stepVal (base : Nat) (w : Weights) (before : Nat → Nat → Nat) (u v : Nat) : Nat :=
  before u v + (if u=0 then 0 else
    (base ^ w.posOne) * before (u-1) v + (base ^ w.negOne) * before (u-1) v) +
    (if v=0 then 0 else
    (base ^ w.posTwo) * before u (v-1) + (base ^ w.negTwo) * before u (v-1))

theorem packed_nil (ws : Fin 0 → Weights) (base u v : Nat) :
    packed ws base u v = if u=0 ∧ v=0 then 1 else 0 := by
  by_cases h : u = 0 ∧ v = 0 <;>
    simp [packed, assignments, countOne, countTwo, score, eq_comm, h]

theorem splitCounts (x y u v : Nat) {a b : Nat} (ha : a ≤ u) (hb : b ≤ v) :
    (a+x=u ∧ b+y=v) ↔ (x=u-a ∧ y=v-b) := by omega

theorem packed_cons {n : Nat} (ws : Fin n → Weights) (base u v : Nat) (w : Weights) :
    packed (Fin.cons w ws) base u v = stepVal base w (packed ws base) u v := by
  classical
  let E := Fin.consEquiv (fun _ : Fin (n+1) => Digit)
  have combined (a : Digit) (f : Fin n → Digit) :
      (if countOne (E (a,f)) = u ∧ countTwo (E (a,f)) = v
        then base ^ score (Fin.cons w ws) (E (a,f)) else 0) =
      if one a ≤ u ∧ two a ≤ v then
        base ^ weight w a * (if countOne f = u-one a ∧ countTwo f = v-two a
          then base ^ score ws f else 0)
      else 0 := by
    simp only [E, Fin.consEquiv_apply, countOne, countTwo, score, Fin.sum_univ_succ,
      Fin.cons_zero, Fin.cons_succ]
    by_cases ok : one a ≤ u ∧ two a ≤ v
    · have same := splitCounts (∑ j, one (f j)) (∑ j, two (f j)) u v ok.1 ok.2
      by_cases equal : (∑ j, one (f j)) = u-one a ∧ (∑ j, two (f j)) = v-two a
      · simp [ok, equal, pow_add]
      · simp [ok, same, equal]
    · have bad : ¬(one a + (∑ j, one (f j)) = u ∧ two a + (∑ j, two (f j)) = v) := by
        omega
      simp [ok, bad]
  have lift (a : Digit) :
      (∑ f : Fin n → Digit, if one a ≤ u ∧ two a ≤ v then
        base ^ weight w a * (if countOne f = u-one a ∧ countTwo f = v-two a
          then base ^ score ws f else 0) else 0) =
      if one a ≤ u ∧ two a ≤ v then
        base ^ weight w a * packed ws base (u-one a) (v-two a) else 0 := by
    split_ifs with h
    · simp only [packed, assignments, Finset.sum_filter, Finset.mul_sum]
    · simp
  conv_lhs => rw [packed, assignments, Finset.sum_filter, ← E.sum_comp]
  rw [Fintype.sum_prod_type]
  simp_rw [combined, lift]
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ,
    Fin.sum_univ_succ]
  simp only [Finset.univ_eq_empty, Finset.sum_empty, add_zero, one, two, weight,
    Matrix.cons_val_zero, Matrix.cons_val_succ, pow_zero, one_mul,
    Nat.zero_le, true_and, and_true, ite_true, Nat.sub_zero]
  unfold stepVal
  by_cases hu : u=0 <;> by_cases hv : v=0
  all_goals simp [hu, hv, show 1 ≤ u ↔ u ≠ 0 by omega, show 1 ≤ v ↔ v ≠ 0 by omega]
  omega

def Models {n : Nat} (bits U V : Nat) (hist : Array (Array Nat)) (ws : Fin n → Weights) : Prop :=
  ∀ u ≤ U, ∀ v ≤ V, (hist[u]!).getD v 0 = packed ws (2^bits) u v

theorem initial_models (bits U V : Nat) :
    Models bits U V (initial U V) Fin.elim0 := by
  intro u hu v hv
  rw [packed_nil, initial]
  simp [getElem!_pos, Array.getD, show u < U+1 by omega, show v < V+1 by omega]

theorem next_models {n : Nat} {ws : Fin n → Weights} {bits U V : Nat}
    {hist : Array (Array Nat)} (models : Models bits U V hist ws) (w : Weights) :
    Models bits U V (next bits U V hist w) (Fin.cons w ws) := by
  intro u hu v hv
  rw [packed_cons, next]
  simp only [getElem!_pos, Array.size_ofFn, show u < U+1 by omega, Array.getElem_ofFn,
    Array.getD_eq_getD_getElem?, Array.getElem?_ofFn, show v < V+1 by omega, dite_true,
    Option.getD_some]
  simp only [← Array.getD_eq_getD_getElem?, Nat.shiftLeft_eq, pow_mul, stepVal,
    models u hu v hv, models (u-1) (by omega) v hv, models u hu (v-1) (by omega), Nat.mul_comm]

theorem compute_models (bits U V : Nat) (rows : List Weights) :
    Models bits U V (compute bits U V rows) rows.get := by
  induction rows with
  | nil =>
    have same : ([] : List Weights).get = Fin.elim0 := funext fun i => Fin.elim0 i
    rw [same]
    exact initial_models bits U V
  | cons w rows ih =>
    have same : (w :: rows).get = Fin.cons w rows.get := by
      funext i
      exact Fin.cases rfl (fun _ => rfl) i
    rw [same]
    exact next_models ih w

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Histogram

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Histogram

open Finset

theorem extracted_count {n bits U V cut : Nat} {ws : Fin n → Weights}
    {hist : Array (Array Nat)} (models : Models bits U V hist ws)
    (bounded : (assignments n U V).card < 2^bits - 1) :
    (((hist[U]!).getD V 0) >>> (bits*cut)) % ((1 <<< bits)-1) =
      ((assignments n U V).filter (fun f => cut ≤ score ws f)).card := by
  rw [models U le_rfl V le_rfl, Nat.shiftRight_eq_div_pow, Nat.one_shiftLeft, pow_mul]
  exact PackedTail.tail _ _ _ _ bounded

def digitValue : Digit → ℤ := ![0,1,-1,2,-2]

def digit (v : ℤ) : Digit :=
  if v=0 then 0 else if v=1 then 1 else if v = -1 then 2 else if v=2 then 3 else 4

theorem digit_correct {v : ℤ} (small : v.natAbs ≤ 2) : digitValue (digit v) = v := by
  have lo : -2 ≤ v := by omega
  have hi : v ≤ 2 := by omega
  interval_cases v <;> decide

theorem digit_iffOne (a : Digit) : one a = if (digitValue a).natAbs=1 then 1 else 0 := by
  fin_cases a <;> decide

theorem digit_iffTwo (a : Digit) : two a = if (digitValue a).natAbs=2 then 1 else 0 := by
  fin_cases a <;> decide

theorem digit_bijective : Function.Injective digitValue := by
  intro a b same
  fin_cases a <;> fin_cases b <;> revert same <;> decide

theorem cast_centered (a : Digit) : (digitValue a : Zq).valMinAbs = digitValue a := by
  fin_cases a <;> decide +kernel

variable {d u v : Nat} [NeZero d]

theorem finite_rq (n : Nat) [NeZero n] : Finite (Rq n) :=
  Finite.of_injective (fun c (i : Fin n) => coeff c i) fun _ _ same =>
    ext_coeff fun i hi => congrFun same ⟨i,hi⟩

attribute [local instance] finite_rq

noncomputable def digits (c : Rq d) : Fin d → Digit := fun j => digit (coeff c j).valMinAbs

noncomputable def challenge (f : Fin d → Digit) : Rq d :=
  ofCoeffs fun j => if h : j < d then (digitValue (f ⟨j,h⟩) : Zq) else 0

theorem centered_challenge (f : Fin d → Digit) (j : Fin d) :
    (coeff (challenge f) j).valMinAbs = digitValue (f j) := by
  rw [challenge, coeff_ofCoeffs _ j.isLt, dite_eq_left j.isLt, cast_centered]

theorem value_digits {c : Rq d} (inside : c ∈ SparseFamily d u v) (j : Fin d) :
    digitValue (digits c j) = (coeff c j).valMinAbs :=
  digit_correct ((normInf_le_iff c 2).mp inside.1 j j.isLt)

theorem counts_match {f : Fin d → Digit} {c : Rq d}
    (coeffs : ∀ j : Fin d, (coeff c j).valMinAbs = digitValue (f j)) :
    countOne f = ((range d).filter (fun j => magnitude (coeff c j) = 1)).card ∧
    countTwo f = ((range d).filter (fun j => magnitude (coeff c j) = 2)).card := by
  constructor
  · rw [countOne,card_filter,← Fin.sum_univ_eq_sum_range]
    exact sum_congr rfl fun j _ => by rw [digit_iffOne,magnitude,coeffs]
  · rw [countTwo,card_filter,← Fin.sum_univ_eq_sum_range]
    exact sum_congr rfl fun j _ => by rw [digit_iffTwo,magnitude,coeffs]

theorem digits_mem {c : Rq d} (inside : c ∈ SparseFamily d u v) : digits c ∈ assignments d u v := by
  have counts := counts_match (fun j => (value_digits inside j).symm)
  exact mem_filter.mpr ⟨mem_univ _, counts.1.trans inside.2.1, counts.2.trans inside.2.2⟩

theorem challenge_mem {f : Fin d → Digit} (inside : f ∈ assignments d u v) :
    challenge f ∈ SparseFamily d u v := by
  have counts := counts_match (centered_challenge f)
  have values := (mem_filter.mp inside).2
  refine ⟨(normInf_le_iff _ _).mpr fun j hj => ?_, counts.1.symm.trans values.1, counts.2.symm.trans values.2⟩
  rw [magnitude, show (coeff (challenge f) j).valMinAbs = digitValue (f ⟨j,hj⟩) from
    centered_challenge f ⟨j,hj⟩]
  generalize f ⟨j,hj⟩ = a
  fin_cases a <;> decide

noncomputable def assignment_equiv :
    {c // c ∈ SparseFamily d u v} ≃ {f // f ∈ assignments d u v} where
  toFun c := ⟨digits c.1, digits_mem c.2⟩
  invFun f := ⟨challenge f.1, challenge_mem f.2⟩
  left_inv c := Subtype.ext (ext_coeff fun j hj => by
    have eq := centered_challenge (digits c.1) ⟨j,hj⟩
    rw [value_digits c.2] at eq
    simpa only [ZMod.coe_valMinAbs] using congrArg (fun x : ℤ => (x : Zq)) eq)
  right_inv f := Subtype.ext (funext fun j => by
    apply digit_bijective
    rw [value_digits (challenge_mem f.2), centered_challenge])

theorem digits_injective {c c' : Rq d}
    (hc : c ∈ SparseFamily d u v) (hc' : c' ∈ SparseFamily d u v)
    (same : digits c = digits c') : c = c' := by
  let e := assignment_equiv (d := d) (u := u) (v := v)
  have eq : e ⟨c,hc⟩ = e ⟨c',hc'⟩ := Subtype.ext same
  exact congrArg (fun x : {c // c ∈ SparseFamily d u v} => x.val) (e.injective eq)

theorem assignments_card : (assignments d u v).card = Nat.card (SparseFamily d u v) := by
  rw [Nat.card_congr (assignment_equiv (d := d) (u := u) (v := v)), Nat.card_eq_fintype_card,
    Fintype.card_coe]

omit [NeZero d] in
theorem score_eq_offset {ws : Fin d → Weights} {w : Fin d → Digit → ℤ} (scale : ℕ)
    (offset : ∀ j a, (weight (ws j) a : ℤ) = w j a + scale * ((one a : ℤ)+2*two a))
    {f : Fin d → Digit} (inside : f ∈ assignments d u v) :
    (score ws f : ℤ) = (∑ j, w j (f j)) + scale * ((u : ℤ)+2*v) := by
  obtain ⟨first, second⟩ := (mem_filter.mp inside).2
  simp only [score, Nat.cast_sum, offset, sum_add_distrib, ← Finset.mul_sum]
  simp only [← Nat.cast_sum]
  rw [← countOne, ← countTwo, first, second]

theorem weighted_cover_card {m cut : Nat} {ws : Fin m → Fin d → Weights} {bad : Rq d → Prop}
    (covered : ∀ c ∈ SparseFamily d u v, bad c → ∃ r, cut ≤ score (ws r) (digits c)) :
    Nat.card {c ∈ SparseFamily d u v | bad c} ≤
      ∑ r, ((assignments d u v).filter (fun f => cut ≤ score (ws r) f)).card := by
  classical
  let tails := fun r => (assignments d u v).filter fun f => cut ≤ score (ws r) f
  let pool := univ.biUnion tails
  have sub : Nat.card {c ∈ SparseFamily d u v | bad c} ≤ pool.card := by
    rw [← Fintype.card_coe, ← Nat.card_eq_fintype_card]
    apply Nat.card_le_card_of_injective (fun c => (⟨digits c.1, by
      obtain ⟨r, hit⟩ := covered c.1 c.2.1 c.2.2
      exact mem_biUnion.mpr ⟨r, mem_univ _, mem_filter.mpr ⟨digits_mem c.2.1, hit⟩⟩⟩ :
        {f // f ∈ pool}))
    intro a b same
    apply Subtype.ext
    exact digits_injective a.2.1 b.2.1 (congrArg (fun x : {f // f ∈ pool} => x.val) same)
  exact sub.trans card_biUnion_le

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Histogram
