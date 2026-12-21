import ProtogaLattice.Proofs.Compression.Fresh.Direct.Reference
import ProtogaLattice.Implementation.Folding.Lane.Computation.Extend
import Mathlib.LinearAlgebra.Lagrange
import Mathlib.Data.Nat.Factorial.Cast

/-!
# Direct fresh rounds with separate quadratic samples and seventh moments

`Split.gateSample` evaluates the gate part of one member's quotient.
`DirectBatch.splitRound_eq` restores the equality factor and identifies the resulting
polynomial with `DirectBatch.rounds` for a batch of quadratic plus seventh-power gates.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Compression.Lib

namespace Split

variable {E : Type} [Field E]

/-- Public information about pairs of adjacent rows. The default uses all four columns. -/
structure Schedule where
  power : ℕ → Bool := fun _ => true
  boolean : ℕ → Bool := fun _ => false

/-- The selection must be valid at both endpoints, including after binding earlier rounds. -/
structure Schedule.Valid (plan : Schedule) (pairs : ℕ) (a b c s : ℕ → E) : Prop where
  absent : ∀ i < pairs, plan.power i = false → s (2 * i) = 0 ∧ s (2 * i + 1) = 0
  binary : ∀ i < pairs, plan.boolean i = true →
    b (2 * i) = a (2 * i) - 1 ∧ b (2 * i + 1) = a (2 * i + 1) - 1 ∧
    c (2 * i) = 0 ∧ c (2 * i + 1) = 0

theorem Schedule.dense (pairs : ℕ) (a b c s : ℕ → E) :
    Schedule.Valid {} pairs a b c s := by
  constructor <;> simp

/-- Merging adjacent pairs preserves an omission only when both inputs justify it. -/
def Schedule.bind (plan : Schedule) : Schedule where
  power i := plan.power (2 * i) || plan.power (2 * i + 1)
  boolean i := plan.boolean (2 * i) && plan.boolean (2 * i + 1)

def Schedule.after (plan : Schedule) : ℕ → Schedule
  | 0 => plan
  | n + 1 => plan.bind.after n

theorem Schedule.dense_after (n : ℕ) : ({} : Schedule).after n = {} := by
  induction n with
  | zero => rfl
  | succ n ih => exact ih

theorem Schedule.Valid.bind {plan : Schedule} {pairs : ℕ} {a b c s : ℕ → E}
    (valid : plan.Valid (2 * pairs) a b c s) (r : E) :
    plan.bind.Valid pairs (bindLow r a) (bindLow r b) (bindLow r c) (bindLow r s) := by
  constructor
  · intro i hi absent
    obtain ⟨hl, hr⟩ := Bool.or_eq_false_iff.mp absent
    obtain ⟨u, v⟩ := valid.absent (2 * i) (by omega) hl
    obtain ⟨w, z⟩ := valid.absent (2 * i + 1) (by omega) hr
    simp [bindLow, u, v, w, z]
  · intro i hi binary
    obtain ⟨hl, hr⟩ := Bool.and_eq_true_iff.mp binary
    obtain ⟨bl, bl', cl, cl'⟩ := valid.binary (2 * i) (by omega) hl
    obtain ⟨br, br', cr, cr'⟩ := valid.binary (2 * i + 1) (by omega) hr
    simp only [bindLow, bl, bl', cl, cl', br, br', cr, cr']
    exact ⟨by ring, by ring, by ring, by ring⟩

theorem Schedule.Valid.after {plan : Schedule} {pairs : ℕ} {a b c s : ℕ → E} (point : List E)
    (valid : plan.Valid (2 ^ point.length * pairs) a b c s) :
    (plan.after point.length).Valid pairs (fold point a) (fold point b) (fold point c) (fold point s) := by
  induction point generalizing plan a b c s with
  | nil => simpa [Schedule.after, ProtogaLattice.Compression.Lib.fold] using valid
  | cons r point ih =>
    rw [List.length_cons, pow_succ', mul_assoc] at valid
    exact ih (valid.bind r)

def monomials (u v : E) : Fin 8 → E :=
  let l := u ^ 2
  let r := v ^ 2
  let cubic := ![l * u, l * v, u * r, v * r]
  ![l ^ 2 * cubic 0, l ^ 2 * cubic 1, l ^ 2 * cubic 2, l ^ 2 * cubic 3,
    r ^ 2 * cubic 0, r ^ 2 * cubic 1, r ^ 2 * cubic 2, r ^ 2 * cubic 3]

def moments (pairs : ℕ) (h s : ℕ → E) (k : Fin 8) (plan : Schedule := {}) : E :=
  ∑ i ∈ range pairs, if plan.power i then h i * monomials (s (2 * i)) (s (2 * i + 1)) k else 0

def seventhSample (M : Fin 8 → E) (x : ℕ) : E :=
  if x = 0 then M 0 else if x = 1 then M 7 else
  ∑ k : Fin 8, (Nat.choose 7 k.val : E) * (1 - (x : E)) ^ (7 - k.val) * (x : E) ^ k.val * M k

def low (a b c : ℕ → E) (i x : ℕ) (boolean : Bool) : E :=
  let u := bindLow (x : E) a i
  if boolean then u * (u - 1) else u * bindLow (x : E) b i - bindLow (x : E) c i

def quadratic (pairs : ℕ) (h a b c : ℕ → E) (x : ℕ) (plan : Schedule := {}) : E :=
  ∑ i ∈ range pairs, h i * low a b c i x (plan.boolean i)

/-- Extend the three quadratic samples at 0, 1 and 2 by forward differences. -/
def extrapolate (q : Fin 3 → E) (x : ℕ) : E :=
  let first := q 1 - q 0
  q 0 + x * first + x.choose 2 * ((q 2 - q 1) - first)

structure Samples (E : Type) where
  low : Vector E 3
  high : Vector E 8

def Samples.eval (v : Samples E) (x : ℕ) : E :=
  extrapolate (fun j => v.low[j.val]) x + seventhSample (fun k => v.high[k.val]) x

def accumulate (h a b c s : ℕ → E) (plan : Schedule) (v : Samples E) (i : ℕ) : Samples E :=
  let w := h i
  let a₀ := a (2 * i)
  let a₁ := a (2 * i + 1)
  let a₂ := a₁ + (a₁ - a₀)
  let q : Vector E 3 :=
    if plan.boolean i then
      #v[v.low[0] + w * (a₀ * (a₀ - 1)), v.low[1] + w * (a₁ * (a₁ - 1)),
        v.low[2] + w * (a₂ * (a₂ - 1))]
    else
      let b₀ := b (2 * i)
      let b₁ := b (2 * i + 1)
      let c₀ := c (2 * i)
      let c₁ := c (2 * i + 1)
      #v[v.low[0] + w * (a₀ * b₀ - c₀), v.low[1] + w * (a₁ * b₁ - c₁),
        v.low[2] + w * (a₂ * (b₁ + (b₁ - b₀)) - (c₁ + (c₁ - c₀)))]
  let m : Vector E 8 :=
    if plan.power i then
      let u := s (2 * i)
      let t := s (2 * i + 1)
      let l := u * u
      let r := t * t
      let x := w * (l * l)
      let y := w * (r * r)
      let c₀ := l * u
      let c₁ := l * t
      let c₂ := u * r
      let c₃ := t * r
      #v[v.high[0] + x * c₀, v.high[1] + x * c₁, v.high[2] + x * c₂, v.high[3] + x * c₃,
        v.high[4] + y * c₀, v.high[5] + y * c₁, v.high[6] + y * c₂, v.high[7] + y * c₃]
    else v.high
  ⟨q, m⟩

theorem accumulate_low (h a b c s : ℕ → E) (plan : Schedule) (v : Samples E) (i : ℕ) (j : Fin 3) :
    (accumulate h a b c s plan v i).low[j.val] =
      v.low[j.val] + h i * low a b c i j.val (plan.boolean i) := by
  cases hb : plan.boolean i <;> fin_cases j <;>
    simp [accumulate, low, bindLow, hb, -mul_eq_mul_left_iff] <;> ring

theorem accumulate_high (h a b c s : ℕ → E) (plan : Schedule) (v : Samples E) (i : ℕ) (k : Fin 8) :
    (accumulate h a b c s plan v i).high[k.val] =
      v.high[k.val] + if plan.power i then h i * monomials (s (2 * i)) (s (2 * i + 1)) k else 0 := by
  cases hp : plan.power i
  · simp [accumulate, hp]
  · fin_cases k <;> simp [accumulate, monomials, hp] <;> ring

/-- Read the pairs once. The eleven accumulated values suffice for every quotient sample. -/
def prepare (pairs : ℕ) (h a b c s : ℕ → E) (plan : Schedule := {}) : Samples E :=
  (List.range pairs).foldl (accumulate h a b c s plan) ⟨Vector.replicate 3 0, Vector.replicate 8 0⟩

theorem prepare_eq (pairs : ℕ) (h a b c s : ℕ → E) (plan : Schedule) :
    (∀ j : Fin 3, (prepare pairs h a b c s plan).low[j.val] = quadratic pairs h a b c j.val plan) ∧
    (∀ k : Fin 8, (prepare pairs h a b c s plan).high[k.val] = moments pairs h s k plan) := by
  induction pairs with
  | zero => simp [prepare, quadratic, moments]
  | succ n ih =>
    have step : prepare (n + 1) h a b c s plan =
        accumulate h a b c s plan (prepare n h a b c s plan) n := by
      simp [prepare, List.range_succ]
    rw [step]
    constructor
    · intro j
      simp only [accumulate_low, ih.1, quadratic, sum_range_succ]
    · intro k
      simp only [accumulate_high, ih.2, moments, sum_range_succ]

/-- Given one weight per pair and two adjacent endpoints per wire, evaluate the gate
quotient at a natural node. `Schedule.Valid` states when omitting inputs is safe. -/
def gateSample (pairs : ℕ) (h a b c s : ℕ → E) (x : ℕ) (plan : Schedule := {}) : E :=
  (prepare pairs h a b c s plan).eval x

theorem monomials_eq (u v : E) (k : Fin 8) :
    monomials u v k = u ^ (7 - k.val) * v ^ k.val := by
  fin_cases k <;> norm_num [monomials] <;> ring

theorem seventhSample_eq (M : Fin 8 → E) (x : ℕ) :
    seventhSample M x = ∑ k : Fin 8,
      (Nat.choose 7 k.val : E) * (1 - (x : E)) ^ (7 - k.val) * (x : E) ^ k.val * M k := by
  unfold seventhSample
  split_ifs with h0 h1
  · subst x
    rw [Fin.sum_univ_eight]
    norm_num
  · subst x
    rw [Fin.sum_univ_eight]
    norm_num
  · rfl

theorem seventhSample_moments {pairs : ℕ} {h a b c s : ℕ → E} {plan : Schedule}
    (valid : plan.Valid pairs a b c s) (x : ℕ) :
    seventhSample (fun k => moments pairs h s k plan) x =
      ∑ i ∈ range pairs, h i * (bindLow (x : E) s i) ^ 7 := by
  rw [seventhSample_eq]
  simp only [moments, Finset.mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun i hi => ?_
  cases hp : plan.power i with
  | false =>
    obtain ⟨u, v⟩ := valid.absent i (mem_range.mp hi) hp
    simp [bindLow, u, v]
  | true =>
    simp only [ite_true, monomials_eq, bindLow]
    rw [add_comm ((1 - (x : E)) * s (2 * i)), add_pow, Finset.mul_sum,
      ← Fin.sum_univ_eq_sum_range]
    refine sum_congr rfl fun k _ => ?_
    rw [mul_pow, mul_pow]
    ring

theorem quadratic_eq {pairs : ℕ} {h a b c s : ℕ → E} {plan : Schedule}
    (valid : plan.Valid pairs a b c s) (x : ℕ) :
    quadratic pairs h a b c x plan =
      ∑ i ∈ range pairs, h i * (bindLow (x : E) a i * bindLow (x : E) b i - bindLow (x : E) c i) := by
  refine sum_congr rfl fun i hi => ?_
  unfold low
  dsimp only
  split
  · rename_i hb
    obtain ⟨b₀, b₁, c₀, c₁⟩ := valid.binary i (mem_range.mp hi) hb
    simp only [bindLow, b₀, b₁, c₀, c₁]
    ring
  · rfl

theorem extrapolate_quadratic {pairs : ℕ} {h a b c s : ℕ → E} {plan : Schedule}
    (valid : plan.Valid pairs a b c s) (x : ℕ) :
    extrapolate (fun t => quadratic pairs h a b c t.val plan) x =
      ∑ i ∈ range pairs, h i * (bindLow (x : E) a i * bindLow (x : E) b i - bindLow (x : E) c i) := by
  simp only [extrapolate, Fin.val_zero, Fin.val_one, Fin.val_two, quadratic_eq valid, ← sum_sub_distrib, Finset.mul_sum,
    ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  have hc : 2 * (x.choose 2 : E) = (x : E) * (x - 1 : E) := by
    rw [← Nat.cast_descFactorial_two, Nat.descFactorial_eq_factorial_mul_choose,
      Nat.factorial_two, Nat.cast_mul, Nat.cast_ofNat]
  simp only [bindLow, Nat.cast_zero, Nat.cast_one, Nat.cast_ofNat]
  linear_combination h i * (a (2 * i + 1) - a (2 * i)) * (b (2 * i + 1) - b (2 * i)) * hc

/-- Evaluate every pair directly at one node of the quotient. -/
def denseSample (pairs : ℕ) (h a b c s : ℕ → E) (x : ℕ) : E :=
  ∑ i ∈ range pairs, h i * (bindLow (x : E) a i * bindLow (x : E) b i -
    bindLow (x : E) c i + (bindLow (x : E) s i) ^ 7)

theorem gateSample_eq {pairs : ℕ} {h a b c s : ℕ → E} {plan : Schedule}
    (valid : plan.Valid pairs a b c s) (x : ℕ) :
    gateSample pairs h a b c s x plan = denseSample pairs h a b c s x := by
  obtain ⟨small, high⟩ := prepare_eq pairs h a b c s plan
  simp only [gateSample, Samples.eval, small, high, denseSample]
  rw [extrapolate_quadratic valid, seventhSample_moments valid]
  simp only [mul_add, sum_add_distrib]

end Split

namespace DirectBatch

open Reference Split

variable {E : Type} [Field E] {k : ℕ} (B : DirectBatch E k 5)
  (lane : Fin B.members → Bool) (T : Fin B.members × Option (Fin 5) → ℕ → E)

/-- Per-member samples with the shared equality factor taken out. -/
def splitSample (γ β : E) (point pre suffix : List E) (plan : Fin B.members → Schedule)
    (x : ℕ) : E :=
  let pairs := 2 ^ suffix.length
  eqEval pre point * ∑ j, β ^ j.val *
    (let t := fun l => fold point (T (j, l))
     let m := fun l => t (some (wire (lane j) l))
     (∑ i ∈ range pairs, eqAt suffix i * laneGate (lane j) (fun l => bindLow (x : E) (t l) i)) +
       γ * gateSample pairs (eqAt suffix) (m 0) (m 1) (m 2) (m 3) x (plan j))

def ValidSchedule (point suffix : List E) (plan : Fin B.members → Schedule) : Prop :=
  ∀ j, let m := fun l => fold point (T (j, some (wire (lane j) l)))
       (plan j).Valid (2 ^ suffix.length) (m 0) (m 1) (m 2) (m 3)

def InitialSchedule (plan : Fin B.members → Schedule) : Prop :=
  ∀ j, let m := fun l => T (j, some (wire (lane j) l))
       (plan j).Valid (2 ^ (B.n - 1)) (m 0) (m 1) (m 2) (m 3)

theorem initial_dense : B.InitialSchedule lane T (fun _ => {}) := fun _ => Schedule.dense ..

theorem schedule_after (point suffix : List E) (len : B.n - 1 = point.length + suffix.length)
    {plan : Fin B.members → Schedule} (valid : B.InitialSchedule lane T plan) :
    B.ValidSchedule lane T point suffix (fun j => (plan j).after point.length) := by
  intro j
  have hj := valid j
  rw [len, pow_add] at hj
  exact Schedule.Valid.after point hj

theorem splitSample_eq (shape : B.PowerRows lane) (γ β : E) (point pre suffix : List E)
    (plan : Fin B.members → Schedule) (valid : B.ValidSchedule lane T point suffix plan) (x : ℕ) :
    B.splitSample lane T γ β point pre suffix plan x = (B.quotient T γ β point pre suffix).eval (x : E) := by
  unfold splitSample quotient
  simp only [eval_finsetSum, eval_mul, eval_C, eval_add, eval_aeval, lineAt_eval]
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm (s := range (2 ^ suffix.length))]
  refine sum_congr rfl fun j _ => ?_
  rw [gateSample_eq (valid j), denseSample]
  simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [shape.rangeCheck, shape.ccs]
  simp only [powerGate, laneGate, apply_ite (MvPolynomial.eval _), map_mul, map_add, map_pow,
    map_sub, map_one, map_zero, MvPolynomial.eval_X]
  ring

/-- Recover the degree-seven quotient from its eight samples, then restore the equality factor. -/
noncomputable def splitRound (γ β r : E) (point pre suffix : List E) (plan : Fin B.members → Schedule) : E[X] :=
  (C (1 - r) + C (2 * r - 1) * X) *
    Lagrange.interpolate (range 8) (fun i => (i : E)) (B.splitSample lane T γ β point pre suffix plan)

theorem splitRound_eq (shape : B.PowerRows lane) (nodes : Set.InjOn (fun n : ℕ => (n : E)) (range 8))
    (α : Fin B.n → E) (γ β r : E) (point pre suffix : List E)
    (split : List.ofFn α = pre ++ r :: suffix) (len : pre.length = point.length)
    (plan : Fin B.members → Schedule) (valid : B.ValidSchedule lane T point suffix plan) :
    B.splitRound lane T γ β r point pre suffix plan = B.rounds T α γ β point := by
  rw [splitRound, B.rounds_eq_quotient T α γ β r point pre suffix split len]
  congr 1
  refine (Lagrange.eq_interpolate_of_eval_eq _ nodes ?_ (fun i _ =>
    (B.splitSample_eq lane T shape γ β point pre suffix plan valid i).symm)).symm
  rw [card_range]
  refine degree_le_natDegree.trans_lt ?_
  exact_mod_cast Nat.lt_succ_of_le (B.quotient_degree lane T shape γ β point pre suffix)

end DirectBatch

namespace RegisteredLanes

open Reference Split Memory

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 fieldModulus 2

variable {k groups : ℕ} (C : RegisteredLanes k) (P : DirectProfile C.lane) {link : C.HeaderLink}
  (hdr : ∀ c, DirectProfile.DirectHeader (C.lane c) (link c)) (S : Grouping k groups) (g : Fin groups)

theorem batch_splitRound_eq (terms : HasPowerRows C S g)
    (T : Fin (S.m g) × Option (Fin 5) → ℕ → E) (α : Fin (S.n g) → E)
    (γ β r : E) (point pre suffix : List E)
    (split : List.ofFn α = pre ++ r :: suffix) (len : pre.length = point.length)
    (plan : Fin (S.m g) → Schedule)
    (valid : (batch C P hdr S g).InitialSchedule (fun j => S.hasLane (S.run g j)) T plan) :
    (batch C P hdr S g).splitRound (fun j => S.hasLane (S.run g j)) T γ β r point pre suffix
      (fun j => (plan j).after point.length) = (batch C P hdr S g).rounds T α γ β point := by
  refine DirectBatch.splitRound_eq _ _ _ (batch_powerRows C P hdr S g terms)
    (natCast_injOn_fq2 (by decide)) α γ β r point pre suffix split len _
    (DirectBatch.schedule_after _ _ _ point suffix ?_ valid)
  change S.n g - 1 = _
  have h := congrArg List.length split
  simp only [List.length_ofFn, List.length_append, List.length_cons] at h
  omega

end RegisteredLanes

end ProtogaLattice.Exec.IVC.DirectFresh
