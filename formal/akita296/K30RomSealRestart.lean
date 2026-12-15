import K30RomSealPages

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart

open NightstreamFPrime.Spec.Compression.Akita
open Extract
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section
open Wire.Opening

def nonce (b : Fin 4) (n : Fin 1024) : Fin 4096 := ⟨1024*b.val+n.val, by omega⟩

theorem separate {a b : Fin 4} {m n : Fin 1024} (eq : nonce a m = nonce b n) :
    a = b ∧ m = n := by
  have := congrArg Fin.val eq
  simp only [nonce] at this
  constructor <;> apply Fin.ext <;> omega

def pick (V : Targets) (c : Certificate) (h : Oracle Body) (b : Fin 4) : Option (Fin 1024) :=
  (List.finRange 1024).find? fun n =>
    decide (h (rootKey V c (nonce b n)) none ∈ workZeros (Replay.CodeSlot E) 2)

private theorem factor (a b : ℕ) (k : ℕ) (small : k ≤ 131) : 2^k ∣ a * (2^131 * b) :=
  dvd_mul_of_dvd_right (dvd_mul_of_dvd_left (pow_dvd_pow 2 small) b) a

theorem group_failure (gen : Oracle Body → Targets × Certificate)
    (early : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 57 → h k = g k) → gen h = gen g)
    (b : Fin 4) :
    (𝔼 h : Oracle Body, if pick (gen h).1 (gen h).2 h b = none then (1 : ℝ) else 0) =
      (3/4 : ℝ)^1024 := by
  have fits : 2^2 ∣ Fintype.card (Replay.CodeSlot E) := by
    rw [Fintype.card_prod, Fintype.card_prod, Fintype.card_fin]
    exact factor _ _ _ (by decide)
  rw [exchange (fun k : Key Body => k.rest.length = 57)]
  refine Eq.trans (b := 𝔼 _ : Oracle Body, (3/4 : ℝ)^1024)
    (Finset.expect_congr rfl ?_) (Finset.expect_const Finset.univ_nonempty _)
  intro h _
  have stable (g : Oracle Body) :
      gen (fun k => if k.rest.length = 57 then g k else h k) = gen h :=
    early _ _ fun k hk => ite_eq_right hk.ne
  simp only [stable, pick, show ∀ x y n, (rootKey x y n).rest.length = 57 from
    fun x y n => by simp [rootKey], ↓reduceIte]
  have inj : Function.Injective (fun n => rootKey (gen h).1 (gen h).2 (nonce b n)) :=
    fun _ _ eq => (separate (distinct _ _ eq)).2
  simpa only [List.find?_eq_none, List.mem_finRange, forall_const, decide_eq_true_eq,
    Finset.mem_univ, Finset.card_univ, Fintype.card_fin] using
    missed (fun a : Reply => a none ∈ workZeros (Replay.CodeSlot E) 2) (3/4)
      (by rw [show (3/4 : ℝ) = 1 - 1/2^2 by norm_num]; exact one_draw 2 fits (none : Option Coord))
      _ inj Finset.univ

structure Branch where
  targets : Targets
  cert : Certificate
  slot : Slot
  index : Fin 1024

def branchKey (plan : Fin 4 → Branch) (p : Fin 4 × Fin 4096) : Key Body :=
  let w := plan p.1
  Pages.key w.targets (retry w.cert (nonce p.1 w.index)) 0 w.slot p.2

theorem fresh (plan : Fin 4 → Branch) : Function.Injective (branchKey plan) := by
  rintro ⟨a,m⟩ ⟨b,n⟩ eq
  have same := congrArg (fun x : Key Body => x.rest[56]?) eq
  simp only [branchKey, Pages.key, Fin.val_zero, Nat.add_zero, List.getElem?_map, List.getElem?_range, Nat.reduceLT,
    Option.map_some, Option.some.injEq] at same
  have indices : nonce a (plan a).index = nonce b (plan b).index := by
    apply Fin.ext
    exact congrArg (fun w : Word Body => reader.nonce w.body) same
  have ab := (separate indices).1
  subst b
  exact Prod.ext rfl (Pages.injective (plan a).targets (retry (plan a).cert
    (nonce a (plan a).index)) 0 (plan a).slot eq)

def attempt (plan : Fin 4 → Branch) (h : Oracle Body) :=
  ((List.finRange 4).product (List.finRange 4096)).find? fun p =>
    decide (h (branchKey plan p) none ∈ workZeros (Replay.CodeSlot E) 10)

theorem exhausted (gen : Oracle Body → Fin 4 → Branch)
    (early : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 58 → h k = g k) → gen h = gen g) :
    (𝔼 h : Oracle Body, if attempt (gen h) h = none then (1 : ℝ) else 0) =
      (1023/1024 : ℝ)^16384 := by
  have fits : 2^10 ∣ Fintype.card (Replay.CodeSlot E) := by
    rw [Fintype.card_prod, Fintype.card_prod, Fintype.card_fin]
    exact factor _ _ _ (by decide)
  rw [exchange (fun k : Key Body => k.rest.length = 58)]
  refine Eq.trans (b := 𝔼 _ : Oracle Body, (1023/1024 : ℝ)^16384)
    (Finset.expect_congr rfl ?_) (Finset.expect_const Finset.univ_nonempty _)
  intro h _
  have stable (g : Oracle Body) :
      gen (fun k => if k.rest.length = 58 then g k else h k) = gen h :=
    early _ _ fun k hk => ite_eq_right hk.ne
  simp only [stable, attempt, show ∀ x n, (branchKey x n).rest.length = 58 from
    fun x n => by simp [branchKey, Pages.key], ↓reduceIte]
  have mem (x : Fin 4 × Fin 4096) : x ∈ (List.finRange 4).product (List.finRange 4096) := by
    obtain ⟨a,b⟩ := x; simp
  simpa only [List.find?_eq_none, mem,
    forall_const, decide_eq_true_eq, Finset.mem_univ, Finset.card_univ,
    Fintype.card_prod, Fintype.card_fin, Nat.reduceMul] using
    missed (fun a : Reply => a none ∈ workZeros (Replay.CodeSlot E) 10) (1023/1024)
      (by rw [show (1023/1024 : ℝ) = 1 - 1/2^10 by norm_num]; exact one_draw 10 fits (none : Option Coord))
      _ (fresh (gen h)) Finset.univ

theorem allowance : 4*(3/4 : ℝ)^1024 + ((1023/1024 : ℝ)^64)^256 < 1/2^22 := by
  have a : (3/4 : ℝ)^16 < 1/2 := by norm_num
  have b : (1023/1024 : ℝ)^64 < 47/50 := by norm_num
  have c : (3/4 : ℝ)^1024 < (1/2 : ℝ)^64 := by
    rw [show 1024 = 16*64 by decide, pow_mul]
    gcongr
  have d : ((1023/1024 : ℝ)^64)^256 < (47/50 : ℝ)^256 := by
    gcongr
  calc
    _ < 4*(1/2 : ℝ)^64 + (47/50 : ℝ)^256 := add_lt_add (mul_lt_mul_of_pos_left c (by norm_num)) d
    _ < _ := by norm_num

variable (gen : Oracle Body → Targets × Certificate)
    (early : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 57 → h k = g k) → gen h = gen g)

def weights (r : Reply) : Fin 3 → E :=
  sample (Coord → Replay.CodeSlot E) (Fin 3 → E) (Extract.view r)

def assign (c : Certificate) (r : Reply) : Certificate :=
  {c with opening := {c.opening with weight := weights r}}

theorem before (V : Targets) (c : Certificate) (r : Reply) (n : Fin 4096) :
    rootKey V (assign c r) n = rootKey V c n := by
  have same (k : ℕ) (hk : k ≤ 57) :
      stream (present V (retry (assign c r) n)) k = stream (present V (retry c n)) k := by
    rw [staged _ _ _ (by omega), staged _ _ _ (by omega)]
    have lt : ¬166 ≤ 108+k := by omega
    simp only [Wire.visible, lt, ite_false]
    rfl
  apply Address.ext
  · exact same 0 (by decide)
  · dsimp only [rootKey]
    apply List.map_congr_left
    intro j hj
    exact same _ (List.mem_range.mp hj)

def plan (h : Oracle Body) (b : Fin 4) : Branch :=
  let V := (gen h).1
  let c := (gen h).2
  let n := (pick V c h b).getD 0
  ⟨V, assign c (h (rootKey V c (nonce b n))), fun _ => none, n⟩

include early in
theorem stable (h g : Oracle Body) (agree : ∀ k : Key Body, k.rest.length < 58 → h k = g k) :
    plan gen h = plan gen g := by
  have same := early h g fun k hk => agree k (by omega)
  have eq (x : Targets) (c : Certificate) (n : Fin 4096) :
      h (rootKey x c n) = g (rootKey x c n) := agree _ (by simp [rootKey])
  funext b
  simp only [plan, same, pick, eq]

def run (h : Oracle Body) : Option (Fin 4 × Fin 4096) :=
  if ∀ b, pick (gen h).1 (gen h).2 h b ≠ none then attempt (plan gen h) h else none

include early in
theorem bound :
    (𝔼 h : Oracle Body, if run gen h = none then (1 : ℝ) else 0) < 1/2^22 := by
  refine lt_of_le_of_lt ?_ Restart.allowance
  let fail (h : Oracle Body) (b : Fin 4) : ℝ := if pick (gen h).1 (gen h).2 h b = none then 1 else 0
  have sum : (𝔼 h, ∑ b, fail h b) = 4*(3/4 : ℝ)^1024 := by
    rw [Finset.expect_sum_comm]
    simp only [fail, group_failure gen early, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, Nat.cast_ofNat]
  rw [← pow_mul (1023/1024 : ℝ), show 64 * 256 = 16384 by decide, ← sum, ← exhausted (plan gen) (stable gen early), ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun h _ => ?_
  have nn (b : Fin 4) (_ : b ∈ Finset.univ) : 0 ≤ fail h b := by unfold fail; split <;> norm_num
  unfold run
  split
  · exact le_add_of_nonneg_left (Finset.sum_nonneg nn)
  · rename_i bad
    push Not at bad
    obtain ⟨b,miss⟩ := bad
    have le := Finset.single_le_sum nn (Finset.mem_univ b)
    have one : fail h b = 1 := ite_eq_left miss
    rw [one] at le
    simp only [↓reduceIte]
    exact le_add_of_le_of_nonneg le (by split <;> norm_num)

def select (h : Oracle Body) (p : Fin 4 × Fin 4096) : Certificate :=
  let w := plan gen h p.1
  Pages.put (retry w.cert (nonce p.1 w.index)) 0 w.slot p.2

theorem selected_key (h : Oracle Body) (p : Fin 4 × Fin 4096)
    (test : Path E (Word Body) maxStages → Prop) :
    ((transcript maxStages test).path (stream (present (gen h).1 (select gen h p))) h 57).address =
      rootKey (gen h).1 (gen h).2 (nonce p.1 (plan gen h p.1).index) := by
  let w := plan gen h p.1
  let c := retry w.cert (nonce p.1 w.index)
  have first : ((transcript maxStages test).path
      (stream (present (gen h).1 (select gen h p))) h 57).address =
        rootKey (gen h).1 w.cert (nonce p.1 w.index) := by
    rw [path_key _ _ _ _ (by decide)]
    apply Address.ext
    · exact Pages.prior (gen h).1 c 0 w.slot p.2 0 (by decide)
    · dsimp only [rootKey]
      apply List.map_congr_left
      intro j hj
      have : j < 57 := List.mem_range.mp hj
      exact Pages.prior (gen h).1 c 0 w.slot p.2 (j+1) (by simp; omega)
  have unchanged : rootKey (gen h).1 w.cert (nonce p.1 w.index) =
      rootKey (gen h).1 (gen h).2 (nonce p.1 w.index) := before _ _ _ _
  exact first.trans unchanged

theorem worked (h : Oracle Body) (p : Fin 4 × Fin 4096) (found : run gen h = some p)
    (test : Path E (Word Body) maxStages → Prop) :
    let stream' := stream (present (gen h).1 (select gen h p))
    let path := (transcript maxStages test).path stream' h
    h (path 57).address none ∈ workZeros (Replay.CodeSlot E) (Root.rootBits 3) ∧
    h (path 58).address none ∈ workZeros (Replay.CodeSlot E) Pages.firstBits := by
  dsimp only
  unfold run at found
  split at found
  · rename_i all
    let w := plan gen h p.1
    rw [selected_key, work_bits, Pages.first_bits, path_key _ _ _ _ (by decide)]
    constructor
    · have picked : pick (gen h).1 (gen h).2 h p.1 = some w.index := by
        have good := all p.1
        simp only [w, plan]
        cases eq : pick (gen h).1 (gen h).2 h p.1 with
        | none => exact (good eq).elim
        | some _ => rfl
      exact of_decide_eq_true (List.find?_some (p := fun n => decide
        (h (rootKey (gen h).1 (gen h).2 (nonce p.1 n)) none ∈ workZeros (Replay.CodeSlot E) 2)) picked)
    · exact of_decide_eq_true (List.find?_some (p := fun t => decide
        (h (branchKey (plan gen h) t) none ∈ workZeros (Replay.CodeSlot E) 10)) found)
  · contradiction

theorem selected_weights (h : Oracle Body) (p : Fin 4 × Fin 4096)
    (test : Path E (Word Body) maxStages → Prop) :
    let c := select gen h p
    c.opening.weight = weights (h ((transcript maxStages test).path
      (stream (present (gen h).1 c)) h 57).address) := by
  dsimp only
  rw [selected_key]
  rfl

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.nonce
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.separate
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.pick
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.group_failure
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.Branch
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.branchKey
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.fresh
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.attempt
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.exhausted
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.allowance
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.plan
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.stable
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.run
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.bound
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.select
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.worked
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.weights
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.assign
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.before
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.selected_weights
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Restart.selected_key
