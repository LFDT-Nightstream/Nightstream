import K30RomSealRepackTensor

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Filtered

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (mass)
open Extract Retry
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

def exponent : Fin 4 → ℕ := ![187,381,789,789]

def miss (p : ℝ) := (1-p)^4096

def allowance (j : Fin 4) : ℝ := 1/2^(exponent j)

private theorem numeric (j : Fin 4) :
    miss (1 / 2^Retry.bits j.succ) < allowance j := by
  unfold miss allowance
  rw [show 4096 = 64*64 by decide,pow_mul]
  fin_cases j
  · change ((1 - 1 / 2^5 : ℝ)^64)^64 < 1/2^187
    have h : (1 - 1 / 2^5 : ℝ)^64 < 131085/1000000 := by norm_num
    calc
      _ ≤ (131085/1000000 : ℝ)^64 := by gcongr
      _ < _ := by norm_num
  · change ((1 - 1 / 2^4 : ℝ)^64)^64 < 1/2^381
    have h : (1 - 1 / 2^4 : ℝ)^64 < 16076/1000000 := by norm_num
    calc
      _ ≤ (16076/1000000 : ℝ)^64 := by gcongr
      _ < _ := by rw [show 381 = 190 + 191 by decide,pow_add]; norm_num
  · change ((1 - 1 / 2^3 : ℝ)^64)^64 < 1/2^789
    have h : (1 - 1 / 2^3 : ℝ)^64 < 19432/100000000 := by norm_num
    calc
      _ ≤ (19432/100000000 : ℝ)^64 := by gcongr
      _ < _ := by rw [show 789 = 197*4+1 by decide,pow_add,pow_mul]; norm_num
  · change ((1 - 1 / 2^3 : ℝ)^64)^64 < 1/2^789
    have h : (1 - 1 / 2^3 : ℝ)^64 < 19432/100000000 := by norm_num
    calc
      _ ≤ (19432/100000000 : ℝ)^64 := by gcongr
      _ < _ := by rw [show 789 = 197*4+1 by decide,pow_add,pow_mul]; norm_num

attribute [local irreducible] miss allowance Retry.rate Retry.bounded
variable (s : Supply) (A : Fresh.Key) (z : Layers.Branch) (j : Fin 4)

theorem conditional (kept : Key20.Kept) (ok : Retry.bounded s A z j.succ) :
    miss (Retry.rate s A z j.succ) < allowance j := by
  have eq : Retry.rate s A z j.succ = (1 / 2^Retry.bits j.succ : ℝ) := by
    unfold Retry.rate
    rw [Retry.filtered s A z j.succ kept (Fin.succ_ne_zero j) ok,mul_one]
  rw [eq]
  exact numeric j

private theorem cap (kept : Key20.Kept) :
    miss (Retry.rate s A z j.succ) ≤
      (if Retry.bounded s A z j.succ then (0:ℝ) else 1) + allowance j := by
  split
  · rename_i ok
    rw [zero_add]
    exact le_of_lt (conditional s A z j kept ok)
  · unfold miss allowance
    refine le_trans ?_ (le_add_of_nonneg_right (by positivity))
    unfold Retry.rate
    rw [← Retry.chance]
    apply pow_le_one₀
    · apply sub_nonneg.mpr
      unfold mass
      exact le_trans (Finset.expect_le_expect fun _ _ => by split <;> norm_num)
        (Finset.expect_const Finset.univ_nonempty _).le
    · apply sub_le_self
      unfold mass
      exact Finset.expect_nonneg fun _ _ => by split <;> norm_num

variable (V : Targets) (seed : Oracle Body → Retry.Seed)

def outside (u : Oracle Body) :=
  ¬Retry.bounded s A (Retry.before s A V j.succ u seed) j.succ

theorem exhausted (early : Retry.Causal seed) (kept : Key20.Kept) :
    mass {u | ¬Retry.success s A V (seed u).branch u (seed u).messages j.succ} ≤
      mass {u | outside s A j V seed u} + allowance j := by
  rw [Retry.exact_failure s A V j.succ seed early]
  have upper := fun u => cap s A (Retry.before s A V j.succ u seed) j kept
  unfold miss Retry.rate at upper
  refine le_trans (Finset.expect_le_expect fun u _ => upper u) ?_
  rw [Finset.expect_add_distrib,Finset.expect_const Finset.univ_nonempty]
  refine add_le_add (le_of_eq ?_) le_rfl
  unfold mass
  apply Finset.expect_congr rfl
  intro u _
  by_cases ok : Retry.bounded s A (Retry.before s A V j.succ u seed) j.succ <;> simp [outside,ok]

theorem limits :
    allowance 0 = 1/2^187 ∧ allowance 1 = 1/2^381 ∧
    allowance 2 = 1/2^789 ∧ allowance 3 = 1/2^789 := by
  unfold allowance exponent
  exact ⟨rfl,rfl,rfl,rfl⟩

structure Prefix (i : Fin 4) where
  certificate : Certificate
  table : Table
  replies : Fin (Tensor.stop i.castSucc) → Reply

variable (gen : Adaptive.History j.succ → Prefix j) (h : Oracle Body)

def extend (x : Prefix j) : Wire.Opening.Replies :=
  fun k => if hk : k < Tensor.stop j.castSucc then x.replies ⟨k,hk⟩ else Classical.ofNonempty

def message (x : Prefix j) :=
  Tensor.finalSlot (extend j x) j.castSucc
    (Tensor.output (extend j x) s A x.certificate x.table j.castSucc)

theorem message_eq (x : Prefix j) (answers : Wire.Opening.Replies)
    (matchesPrefix : ∀ i, x.replies i = answers i.val) :
    message s A j x = Tensor.finalSlot answers j.castSucc
      (Tensor.output answers s A x.certificate x.table j.castSucc) := by
  apply Tensor.final_fixed j.castSucc s A x.certificate x.table (k := Tensor.stop j.castSucc) _ le_rfl
  intro a ha
  exact (dite_eq_left ha).trans (matchesPrefix ⟨a,ha⟩)

def source (x : Prefix j) := Tensor.branch (extend j x) x.certificate x.table

def input := gen (Adaptive.history j.succ h)

def search :=
  let x := input j gen h
  Retry.find s A V (source j x) j.succ (message s A j x) h

theorem chosen (ok : search s A j V gen h ≠ none) :
    let x := input j gen h
    let z := source j x
    let y := Retry.advance s A V z j.succ (message s A j x) h
    Retry.keep s A z j.succ (y.answers j.succ) :=
  Retry.chosen s A V _ j.succ _ h ok

theorem exact :
    mass {u | search s A j V gen u = none} =
      𝔼 u : Oracle Body, miss (Retry.rate s A (source j (input j gen u)) j.succ) := by
  let plan := fun u => Retry.plan s A V (source j (input j gen u)) j.succ
    (message s A j (input j gen u))
  have causal (u v : Oracle Body)
      (agree : ∀ k : Key Body, k.rest.length < 58+(Retry.page j.succ).val → u k = v k) :
      plan u = plan v := by
    have eq : Adaptive.history j.succ u = Adaptive.history j.succ v := by
      funext k
      exact agree _ (by rw [← Retry.time];exact k.property)
    unfold plan input
    rw [eq]
  unfold mass
  refine Eq.trans (Finset.expect_congr rfl ?_) (Eq.trans (Pages.adaptive _ plan causal)
    (Finset.expect_congr rfl ?_))
  · intro u _
    simp only [Set.mem_ofPred_eq,search,Retry.find,plan,Retry.plan]
    exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)
  · intro u _
    unfold plan miss Retry.rate
    rw [Retry.misses]

theorem generated_failure (kept : Key20.Kept) :
    mass {u | search s A j V gen u = none} ≤
      mass {u | ¬Retry.bounded s A (source j (input j gen u)) j.succ} + allowance j := by
  rw [exact]
  refine le_trans (Finset.expect_le_expect fun u _ =>
    cap s A (source j (input j gen u)) j kept) ?_
  rw [Finset.expect_add_distrib,Finset.expect_const Finset.univ_nonempty]
  refine add_le_add (le_of_eq ?_) le_rfl
  unfold mass
  apply Finset.expect_congr rfl
  intro u _
  by_cases ok : Retry.bounded s A (source j (input j gen u)) j.succ <;> simp [ok]

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Filtered
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Filtered.exponent
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Filtered.miss
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Filtered.allowance
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Filtered.conditional
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Filtered.outside
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Filtered.exhausted
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Filtered.limits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Filtered.Prefix
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Filtered.extend
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Filtered.message
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Filtered.message_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Filtered.source
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Filtered.input
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Filtered.search
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Filtered.chosen
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Filtered.exact
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Filtered.generated_failure
