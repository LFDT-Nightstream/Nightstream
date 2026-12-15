import K30RomSealFit

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold

open NightstreamFPrime.Spec.Compression.Akita
open Extract
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

open NightstreamFPrime.Spec.RandomOracle (mass mass_mono)
open K30V29W29 (level₁ decode₁ decode₁_mem shapeW₁)
open NightstreamFPrime.Spec.RandomOracle (mass_nonnegative)

abbrev View := Coord → Replay.CodeSlot E

def fits (g : Fin 2) (src : Fin (level₁.shape g).blocks → (level₁.shape g).Source)
    (v : View) : Prop :=
  Encodable (level₁.fold g).responseBase (level₁.fold g).responseDigits
    (response (level₁.opening g) (fun i =>
      (decode₁ E g (v (V29W29.index₁ ⟨g,i⟩))).getD 0) src)

def setup (s : Supply) := fits 0 (V29W29.registry (supply .v29w29 s)).2.source

def screen {X : Type} (ok : X → Prop) (sample : Fin 128 → X) : Prop :=
  48 ≤ (Finset.univ.filter fun i => ok (sample i)).card

theorem screening {X : Type} [Fintype X] [Nonempty X] (ok : X → Prop)
    (low : mass {x | ok x} ≤ 1/8) :
    mass {sample | screen ok sample} < 1/2^37 := by
  let score (x : X) : ℝ := if ok x then 4 else 1
  have one : (𝔼 x, score x) ≤ 11/8 := by
    have eq (x : X) : score x = 1 + 3 * (if x ∈ {x | ok x} then (1 : ℝ) else 0) := by
      by_cases e : ok x <;> norm_num [score,e]
    simp only [eq]
    rw [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty, ← Finset.mul_expect]
    unfold NightstreamFPrime.Spec.RandomOracle.mass at low
    linarith
  refine lt_of_le_of_lt (mass_le_expect _ (fun t => (∏ i, score (t i)) / 4^48) ?_ ?_) ?_
  · intro t
    have pos (x) : 0 ≤ score x := by unfold score; split <;> norm_num
    exact div_nonneg (Finset.prod_nonneg fun i _ => pos _) (by norm_num)
  · intro t e
    rw [le_div_iff₀ (by norm_num), one_mul]
    unfold score
    rw [← Finset.prod_filter, Finset.prod_const]
    exact pow_le_pow_right₀ (by norm_num) e
  · rw [← Finset.expect_div, expect_prod_points (fun _ : Fin 128 => score),
        Finset.prod_const, Finset.card_univ, Fintype.card_fin]
    have pos : 0 ≤ 𝔼 x, score x := Finset.expect_nonneg fun x _ => by unfold score; split <;> norm_num
    calc
      _ ≤ (11/8 : ℝ)^128 / 4^48 := by gcongr
      _ < _ := by norm_num

abbrev Blocks := Fin (level₁.shape 1).blocks → (level₁.shape 1).Source

def bounded (src : Blocks) : Prop := ∀ i col, normInf (src i col) ≤ 4

theorem wide (src : Blocks) (small : bounded src) :
    mass {v | ¬ fits 1 src v} ≤ 1/2^25 := by
  have apart : Function.Injective (fun i => V29W29.index₁ ⟨1,i⟩) :=
    fun _ _ eq => eq_of_heq (Sigma.mk.inj (V29W29.index₁.injective eq)).2
  have fair : SignFair (decode₁ E 1) := Replay.signFair_open K30Decoder.open256_fits rfl
  have sparse : ∀ slot c, decode₁ E 1 slot = some c → normSq c ≤ 23 :=
    fun _ _ found => (normSq_of_mem (decode₁_mem found)).le
  have le := response_unfit_le (level₁.opening 1) (fun i => V29W29.index₁ ⟨1,i⟩) apart
    (fun _ => decode₁ E 1) (fun _ => fair) (fun _ => sparse) src small
    (b := 8) (δ := 4) (k := 47) (ℓ := 34) (by decide) (by decide) (by decide) (by decide)
  refine le.trans ?_
  norm_num [level₁,shapeW₁]

def bits := foldWorkBits (Fintype.card level₁.Block) level₁.familyBits

theorem work_bits : bits = 5 := by
  have count : Fintype.card level₁.Block = 186 := by
    unfold Batch.Block
    rw [Fintype.card_sigma, Fin.sum_univ_two]
    simp only [Fintype.card_fin]
    rfl
  rw [bits, count]
  decide

def keep (s : Supply) (src : Blocks) (a : Reply) : Prop :=
  a none ∈ workZeros (Replay.CodeSlot E) bits ∧ setup s (Extract.view a) ∧ fits 1 src (Extract.view a)

private theorem factor (a b k : ℕ) (le : k ≤ 131) : 2^k ∣ a * (2^131 * b) :=
  dvd_mul_of_dvd_right (dvd_mul_of_dvd_left (pow_dvd_pow 2 le) b) a

theorem work_mass (k : ℕ) (le : k ≤ 131) : mass (workZeros (Replay.CodeSlot E) k : Set (Replay.CodeSlot E)) =
    1/2^k := by
  have eq := mass_view (Coord := Coord) (workZeros (Replay.CodeSlot E) k) (Set.univ : Set View)
  have one : mass (Set.univ : Set View) = 1 := by unfold mass; simp
  rw [one,mul_one] at eq
  rw [← eq]
  have dvd : 2^k ∣ Fintype.card (Replay.CodeSlot E) := by
    rw [Fintype.card_prod, Fintype.card_prod, Fintype.card_fin]
    exact factor _ _ k le
  have miss := one_draw k dvd (none : Option Coord) 1
  have sum : mass {a : Reply | a none ∈ workZeros (Replay.CodeSlot E) k ∧
      Extract.view a ∈ (Set.univ : Set View)} +
      (𝔼 a : Reply, if a none ∈ workZeros (Replay.CodeSlot E) k then (0 : ℝ) else 1) = 1 := by
    unfold mass
    rw [← Finset.expect_add_distrib]
    refine Eq.trans (Finset.expect_congr rfl ?_) (Finset.expect_const Finset.univ_nonempty (1 : ℝ))
    intro a _
    by_cases good : a none ∈ workZeros (Replay.CodeSlot E) k <;> simp [good]
  linarith

theorem chance (s : Supply) (high : 1/8 ≤ mass {v | setup s v}) (src : Blocks)
    (small : bounded src) : 1/257 ≤ mass {a | keep s src a} := by
  have lower : mass {v | setup s v} ≤ mass {v | setup s v ∧ fits 1 src v} + 1/2^25 := by
    refine (mass_mono ?_).trans ((mass_or_le {v | setup s v ∧ fits 1 src v}
      {v | ¬ fits 1 src v}).trans (add_le_add le_rfl (wide src small)))
    intro v hv
    by_cases pass : fits 1 src v
    · exact .inl ⟨hv,pass⟩
    · exact .inr pass
  have law := mass_view (workZeros (Replay.CodeSlot E) bits) {v | setup s v ∧ fits 1 src v}
  have rate : mass (workZeros (Replay.CodeSlot E) bits : Set (Replay.CodeSlot E)) = 1/32 := by
    rw [work_bits, work_mass 5 (by decide)]
    norm_num
  rw [rate] at law
  refine le_trans ?_ law.ge
  linarith

structure Input where
  targets : Targets
  cert : Certificate
  slots : Wire.Opening.Slot
  table : Table

def Input.src (x : Input) : Blocks :=
  fun i => decompose (level₁.shape 1).sourceBase ((level₁.shape 1).pack x.table i)

theorem Input.small (x : Input) : bounded x.src := by
  intro i col
  have radix : Radix (level₁.shape 1).sourceBase := by constructor <;> decide
  have digits := decompose_balanced_of_radix radix (level₁.shape 1).sourceDigits
    ((level₁.shape 1).pack x.table i)
  exact (vecNormInf_le_iff _ _).mp digits.vecNormInf_le col

variable (s : Supply)

def plan (x : Input) : Pages.Plan :=
  ⟨x.targets, x.cert, x.slots, fun a => decide (keep s x.src a)⟩

def search (x : Input) (h : Oracle Body) :=
  Pages.find x.targets x.cert 86 x.slots (fun a => (plan s x).keep a = true) h

theorem kept (x : Input) (h : Oracle Body) {n : Fin 4096} (found : search s x h = some n)
    (test : Path E (Word Body) maxStages → Prop) :
    let c := Pages.put x.cert 86 x.slots n
    let point := (transcript maxStages test).final (.done (stream (present x.targets c))) h
    ∃ a, point.reply 144 = some a ∧ keep s x.src a := by
  have hit := Pages.accepted x.targets x.cert 86 x.slots (fun a => (plan s x).keep a = true)
    h found test
  exact ⟨_, Registered.recorded _ _ _ _ (by decide), of_decide_eq_true hit⟩

private theorem miss (high : 1/8 ≤ mass {v | setup s v}) (x : Input) :
    (𝔼 a : Reply, if (plan s x).keep a then (0 : ℝ) else 1)^4096 ≤ (256/257 : ℝ)^4096 := by
  have sum : (𝔼 a : Reply, if (plan s x).keep a then (0 : ℝ) else 1) +
      mass {a | keep s x.src a} = 1 := by
    unfold mass
    rw [← Finset.expect_add_distrib]
    refine Eq.trans (Finset.expect_congr rfl ?_) (Finset.expect_const Finset.univ_nonempty (1 : ℝ))
    intro a _
    by_cases ok : keep s x.src a <;> simp [plan,ok]
  apply pow_le_pow_left₀
  · exact Finset.expect_nonneg fun _ _ => by split <;> norm_num
  · linarith [chance s high x.src x.small]

variable (gen : Oracle Body → Input)
    (prior : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 144 → h k = g k) → gen h = gen g)

include prior in
theorem exhausted (high : 1/8 ≤ mass {v | setup s v}) :
    mass {h | search s (gen h) h = none} ≤ ((256/257 : ℝ)^64)^64 := by
  rw [← pow_mul, show 64 * 64 = 4096 by decide]
  have law := Pages.adaptive 86 (fun h => plan s (gen h)) (fun h g eq =>
    congrArg (plan s) (prior h g eq))
  unfold mass
  refine le_trans (le_of_eq (Eq.trans (Finset.expect_congr rfl ?_) law)) ?_
  · intro h _
    unfold search
    simp only [Set.mem_ofPred_eq,plan]
    exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)
  · exact le_trans (Finset.expect_le_expect fun h _ => miss s high (gen h))
      (Finset.expect_const Finset.univ_nonempty _).le

theorem allowance : ((256/257 : ℝ)^64)^64 < 1/2^22 := by
  have a : (256/257 : ℝ)^64 < 98/125 := by norm_num
  calc
    _ < (98/125 : ℝ)^64 := by gcongr
    _ < _ := by norm_num

private theorem product {X Y : Type} [Fintype X] [Fintype Y] (f : X → Prop) (g : Y → Prop) :
    mass {p : X × Y | f p.1 ∧ g p.2} = mass {x | f x} * mass {y | g y} := by
  unfold mass
  rw [Fintype.expect_mul_expect, ← Finset.univ_product_univ, Finset.expect_product]
  refine Finset.expect_congr rfl fun x _ => Finset.expect_congr rfl fun y _ => ?_
  by_cases a : f x <;> by_cases b : g y <;> simp [a,b]

private theorem at_most_one {X : Type} [Fintype X] [Nonempty X] (S : Set X) : mass S ≤ 1 := by
  unfold mass
  refine le_trans (Finset.expect_le_expect (g := fun _ => (1 : ℝ)) ?_)
    (Finset.expect_const Finset.univ_nonempty _).le
  intro x _
  split <;> norm_num

def Joint {X Y : Type} [Fintype X] [Fintype Y] (ok : X → Prop) (fail : Y → Prop) : Prop :=
  mass {pair : (Fin 128 → X) × Y | screen ok pair.1 ∧ fail pair.2} < 1/2^22

def Frequent {X : Type} [Fintype X] (ok : X → Prop) := 1/8 ≤ mass {x | ok x}
def Rare {Y : Type} [Fintype Y] (fail : Y → Prop) := mass {y | fail y} < 1/2^22

private theorem combine {X Y : Type} [Fintype X] [Nonempty X] [Fintype Y] [Nonempty Y]
    (ok : X → Prop) (fail : Y → Prop)
    (lowRisk : Frequent ok → Rare fail) :
    Joint ok fail := by
  unfold Frequent Rare at lowRisk
  unfold Joint
  rw [product (screen ok) fail]
  rcases le_total (1/8 : ℝ) (mass {x | ok x}) with high | low
  · exact lt_of_le_of_lt (mul_le_of_le_one_left (mass_nonnegative _) (at_most_one _)) (lowRisk high)
  · exact lt_of_le_of_lt (mul_le_of_le_one_right (mass_nonnegative _) (at_most_one _))
      ((screening ok low).trans (by norm_num))

private theorem small_of_le {x : ℝ} (h : x ≤ ((256/257 : ℝ)^64)^64) : x < 1/2^22 :=
  lt_of_le_of_lt h allowance

attribute [local irreducible] Joint Frequent Rare
include prior in
theorem joint : Joint (setup s) (fun h => search s (gen h) h = none) := by
  have r : Frequent (setup s) → Rare (fun h => search s (gen h) h = none) := by
    intro high
    unfold Frequent at high
    unfold Rare
    exact small_of_le (exhausted s gen prior high)
  exact combine (setup s) (fun h => search s (gen h) h = none) r

theorem rejection {X : Type} [Fintype X] [Nonempty X] (ok : X → Prop)
    (high : 1/2 ≤ mass {x | ok x}) :
    mass {batch | ¬ screen ok batch} < 1/64 := by
  let score (x : X) : ℝ := if ok x then 3/5 else 1
  have one : (𝔼 x, score x) ≤ 4/5 := by
    have eq (x : X) : score x = 1 - 2/5 * (if x ∈ {x | ok x} then (1 : ℝ) else 0) := by
      by_cases e : ok x <;> norm_num [score,e]
    simp only [eq]
    rw [Finset.expect_sub_distrib, Finset.expect_const Finset.univ_nonempty, ← Finset.mul_expect]
    unfold mass at high
    linarith
  have pos (x) : 0 ≤ score x := by unfold score; split <;> norm_num
  refine lt_of_le_of_lt (mass_le_expect _ (fun t => (∏ i, score (t i)) / (3/5)^47) ?_ ?_) ?_
  · intro t
    exact div_nonneg (Finset.prod_nonneg fun i _ => pos _) (by norm_num)
  · intro t e
    rw [le_div_iff₀ (by norm_num), one_mul]
    unfold score
    rw [← Finset.prod_filter, Finset.prod_const]
    exact pow_le_pow_of_le_one (by norm_num) (by norm_num) (Nat.le_of_not_lt e)
  · rw [← Finset.expect_div, expect_prod_points (fun _ : Fin 128 => score),
        Finset.prod_const, Finset.card_univ, Fintype.card_fin]
    have nonneg : 0 ≤ 𝔼 x, score x := Finset.expect_nonneg fun x _ => pos x
    calc
      _ ≤ (4/5 : ℝ)^128 / (3/5)^47 := by gcongr
      _ < _ := by norm_num

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.View
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.fits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.setup
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.screen
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.screening
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.Blocks
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.bounded
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.wide
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.bits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.work_bits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.keep
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.chance
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.Input
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.plan
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.search
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.kept
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.exhausted
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.allowance
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.Joint
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.Frequent
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.Rare
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.joint
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.rejection
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.Input.src
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.Input.small
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.work_mass
