import K30RomSealRepackRetry
import K30RomSealRepackStages

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack

open NightstreamFPrime.Spec.Compression.Akita
open Extract
open K30V29W29 (root rootVars rootBatch root_sized quotientDigits₀ rootDecode)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

open NightstreamFPrime.Spec.RandomOracle (mass mass_mono)

namespace Adaptive

abbrev History (j : Fin 5) := {k : Key Body // k.rest.length < Draws.stage j} → Reply

def history (j : Fin 5) (h : Oracle Body) : History j := fun k => h k.val

structure Writer where
  fold : (j : Fin 5) → History j → Wire.Opening.Slot
  terminal : ({k : Key Body // k.rest.length < 626} → Reply) → Wire.Opening.Slot

def start (x : Coefficient.Input) : Layers.Branch :=
  ⟨x.cert,x.table,fun _ => Classical.ofNonempty,x.slots⟩

def schedule (input : Oracle Body → Coefficient.Input) (write : Writer)
    (h : Oracle Body) : Retry.Seed :=
  ⟨start (input h),fun j => if j = 0 then (input h).slots else write.fold j (history j h),
    write.terminal (fun k => h k.val)⟩

theorem scheduled (input : Oracle Body → Coefficient.Input) (write : Writer)
    (fixed : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 200 → h k = g k) →
      input h = input g) : Retry.Causal (schedule input write) := by
  constructor
  · intro h g agree
    exact congrArg start (fixed h g agree)
  · intro j h g agree
    have eq : history j h = history j g := funext fun k => agree _ k.property
    simp only [schedule,eq]
    split
    · subst j
      rw [fixed h g agree]
    · rfl
  · intro h g agree
    exact congrArg write.terminal (funext fun k => agree _ k.property)

variable (s : Supply) (A : Fresh.Key) (tables : Fin 3 → Table)
    (points : (g : Fin 3) → Point (root.opening g) E)
    (gen : Oracle Body → Targets × Certificate)
    (early : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 57 → h k = g k) → gen h = gen g)
    (test : Path E (Word Body) maxStages → Prop)
    (pages : Oracle Body → SetupFold.PrefixInput)
    (prior : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 143 → h k = g k) → pages h = pages g)
    (β : ∀ g, Module.Basis (Fin (batch.planes g)) Zq E)
    (point : Oracle Body → (g : Fin 2) → Point (batch.opening g) E)
    (next : Oracle Body → Coefficient.Input)
    (fixed : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 200 → h k = g k) →
      point h = point g ∧ next h = next g)

variable (write : Writer) (V : Targets)

def seed := schedule (feed s A tables points gen pages β point next) write

include early prior fixed in
theorem causal_seed : Retry.Causal (seed s A tables points gen pages β point next write) :=
  scheduled _ write (causal s A tables points gen early pages prior β point next fixed)

theorem suitable_first (h : Oracle Body) (ok : Both s A tables points gen test pages β point h) :
    Suitable (Retry.before s A V 0 h
      (seed s A tables points gen pages β point next write)).table :=
  carried (supply .v29w29 s) (prepared s A tables points gen pages h) β (point h)
    (prepared s A tables points gen pages h).cert.opening.weight₁ h test ok.2.2

private theorem transfer (x : Oracle Body → Retry.Seed) (p : Oracle Body → Prop)
    (good : ∀ h, p h → Suitable (Retry.before s A V 0 h x).table) :
    mass {h | Retry.low s A V 0 x h} ≤ mass {h | ¬p h} := by
  apply mass_mono
  intro h
  simp only [Set.mem_ofPred_eq,Retry.low]
  exact mt ((Retry.coefficient_rate s A (Retry.before s A V 0 h x)) ∘ good h) ∘ not_le_of_gt

include early prior in
theorem first_low :
    mass {h | Retry.low s A V 0 (seed s A tables points gen pages β point next write) h} <
      1/2^20 := by
  let test : Path E (Word Body) maxStages → Prop := fun _ => True
  exact lt_of_le_of_lt (transfer s A V _ _
    (suitable_first s A tables points gen test pages β point next write V))
    (both_bound s A tables points gen early test pages prior β point)

include early prior fixed in
theorem retry_bound :
    let x := seed s A tables points gen pages β point next write
    mass {h | ¬Retry.allFound s A V h x} <
      1/2^20 + (∑ j : Fin 4, mass {h | Retry.low s A V j.succ x h}) + 5/2^43 := by
  let x := seed s A tables points gen pages β point next write
  have law := Retry.joint s A V x
    (causal_seed s A tables points gen early pages prior β point next fixed write)
  rw [Fin.sum_univ_succ] at law
  exact lt_of_le_of_lt law (add_lt_add_left
    (add_lt_add_left (first_low s A tables points gen early pages prior β point next write V) _) _)

open scoped BigOperators
open K30V29W29 (level₃ level₄ level₅ level₆ norm₃ norm₄ norm₅ norm₆)
open Layers (source₃ source₄ source₅ source₆)

def tail (value limit power : ℕ) : ℝ := ((value : ℝ) / (limit + 1)) ^ power

private theorem over {v b k : ℕ} (bad : b < v) : 1 ≤ tail v b k := by
  apply one_le_pow₀
  rw [le_div_iff₀ (by positivity),one_mul]
  exact_mod_cast Nat.succ_le_of_lt bad

def cost {S : Shape} (fold : Descriptor) (cap : ℕ) (v : Fin S.blocks → S.Source)
    (c : Fin S.blocks → Rq S.innerDegree) (k l : ℕ) : ℝ :=
  let r := traceResponse c v
  let b := fold.responseBase
  let limit := (b / 2 - 1) * ∑ u ∈ Finset.range fold.responseDigits, b ^ u
  max (tail (vecNormInf r) limit k) (tail (vecNormSq r) cap l)

theorem admission {S : Shape} (fold : Descriptor) (cap : ℕ) (v : Fin S.blocks → S.Source)
    (c : Fin S.blocks → Rq S.innerDegree) (k l : ℕ) (two : 2 ≤ fold.responseBase) :
    1 ≤ (if Retry.Fits fold cap v c then (1:ℝ) else 0) + cost fold cap v c k l := by
  split
  · refine le_add_of_nonneg_right ?_
    unfold cost
    dsimp only
    exact le_max_of_le_left (by unfold tail; positivity)
  · rename_i bad
    rw [zero_add]
    by_contra! small
    obtain ⟨left,right⟩ := max_lt_iff.mp small
    apply bad
    refine ⟨encodable_of_magnitude two ?_,le_of_not_gt (fun gt => right.not_ge (over gt))⟩
    intro col j hj
    have bound := le_of_not_gt (fun gt => left.not_ge (over gt))
    exact (normInf_le_iff _ _).mp ((vecNormInf_le_iff _ _).mp bound col) j hj

section

variable (z : Layers.Branch) (k l : ℕ)

def charge (j : Fin 4) (v : SetupFold.View) : ℝ :=
  match j with
  | 0 =>
    let c := fun b => (Replay.CodeSlot.kept128 (v ((Registered.tower s A).block₃ b))).getD 0
    cost level₃.fold norm₃.limit (source₃ s A z) c k l
  | 1 =>
    let c := fun b => (Replay.CodeSlot.kept64 (v ((Registered.tower s A).block₄ b))).getD 0
    cost level₄.fold norm₄.limit (source₄ s A z) c k l
  | 2 =>
    let c := fun b => (Replay.CodeSlot.kept64 (v ((Registered.tower s A).block₅ b))).getD 0
    cost level₅.fold norm₅.limit (source₅ s A z) c k l
  | 3 =>
    let c := fun b => (Replay.CodeSlot.kept64 (v ((Registered.tower s A).block₆ b))).getD 0
    cost level₆.fold norm₆.limit (source₆ s A z) c k l

theorem chance (j : Fin 4) :
    1 ≤ Retry.fitRate s A z j.succ + 𝔼 v, charge s A z k l j v := by
  unfold Retry.fitRate mass
  rw [← Finset.expect_add_distrib]
  refine le_trans (Finset.expect_const Finset.univ_nonempty (1:ℝ)).ge
    (Finset.expect_le_expect ?_)
  intro v _
  simp only [Set.mem_ofPred_eq]
  fin_cases j
  · exact admission level₃.fold norm₃.limit (source₃ s A z)
      (fun b => (Replay.CodeSlot.kept128 (v ((Registered.tower s A).block₃ b))).getD 0) k l (by decide)
  · exact admission level₄.fold norm₄.limit (source₄ s A z)
      (fun b => (Replay.CodeSlot.kept64 (v ((Registered.tower s A).block₄ b))).getD 0) k l (by decide)
  · exact admission level₅.fold norm₅.limit (source₅ s A z)
      (fun b => (Replay.CodeSlot.kept64 (v ((Registered.tower s A).block₅ b))).getD 0) k l (by decide)
  · exact admission level₆.fold norm₆.limit (source₆ s A z)
      (fun b => (Replay.CodeSlot.kept64 (v ((Registered.tower s A).block₆ b))).getD 0) k l (by decide)

def cutoff (j : Fin 4) : ℝ := 1 - 2 ^ Retry.bits j.succ / 137

theorem sufficient (j : Fin 4) (ok : (𝔼 v, charge s A z k l j v) ≤ cutoff j) :
    1/137 ≤ Retry.rate s A z j.succ := by
  have law := chance s A z k l j
  unfold Retry.rate
  rw [one_div (2 ^ Retry.bits j.succ : ℝ),inv_mul_eq_div,le_div_iff₀ (by positivity)]
  unfold cutoff at ok
  linarith

end

def moment (x : Oracle Body → Retry.Seed) (j : Fin 4) (k l m : ℕ) : ℝ :=
  𝔼 h : Oracle Body,
    ((𝔼 v, charge s A (Retry.before s A V j.succ h x) k l j v) / cutoff j) ^ m

private theorem markov {x b p : ℝ} {m : ℕ} [Decidable (p < 1/137)]
    (pos : 0 < b) (nn : 0 ≤ x) (ok : x ≤ b → 1/137 ≤ p) :
    (if p < 1/137 then (1:ℝ) else 0) ≤ (x / b)^m := by
  split
  · rename_i low
    have high := lt_of_not_ge (mt ok (not_le_of_gt low))
    exact one_le_pow₀ ((le_div_iff₀ pos).mpr (by rw [one_mul]; exact high.le))
  · exact pow_nonneg (div_nonneg nn pos.le) _

private theorem nonnegative (z : Layers.Branch) (j : Fin 4) (k l : ℕ) :
    0 ≤ 𝔼 v, charge s A z k l j v := by
  refine Finset.expect_nonneg fun v _ => ?_
  fin_cases j <;> simp only [charge,cost] <;>
    exact le_max_of_le_left (by unfold tail; positivity)

theorem filtered_low (x : Oracle Body → Retry.Seed) (j : Fin 4) (k l m : ℕ) :
    mass {h | Retry.low s A V j.succ x h} ≤ moment s A V x j k l m := by
  have pos : 0 < cutoff j := by fin_cases j <;> norm_num [cutoff,Retry.bits]
  unfold moment mass
  refine Finset.expect_le_expect fun h _ => ?_
  simp only [Set.mem_ofPred_eq,Retry.low]
  exact markov pos (nonnegative s A _ j k l)
    (sufficient s A (Retry.before s A V j.succ h x) k l j)

include early prior fixed in
theorem honest_bound (k l m : Fin 4 → ℕ) :
    let x := seed s A tables points gen pages β point next write
    mass {h | ¬Retry.allFound s A V h x} <
      1/2^20 + (∑ j : Fin 4, moment s A V x j (k j) (l j) (m j)) + 5/2^43 := by
  refine lt_of_lt_of_le (retry_bound s A tables points gen early pages prior β point next fixed write V)
    (add_le_add (add_le_add le_rfl (Finset.sum_le_sum ?_)) le_rfl)
  intro j _
  exact filtered_low s A V _ j (k j) (l j) (m j)

end Adaptive
end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.History
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.history
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.Writer
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.start
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.schedule
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.scheduled
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.seed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.causal_seed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.suitable_first
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.first_low
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.retry_bound
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.tail
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.cost
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.admission
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.charge
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.chance
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.cutoff
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.sufficient
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.moment
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.filtered_low
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Adaptive.honest_bound

namespace ProtogaLattice.Akita.K30.Change.Rom.Seal

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC Live
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

variable (b : Setup) (i : Seed)
variable (s : Supply) (h : Oracle) (test : Serialized.Test) (fs : Serialized.Oracle b i)
  (hash : Compact.Hash)

noncomputable section

open NightstreamFPrime.Spec.RandomOracle (mass mass_mono)
variable (w : Inputs b i)

open Ajtai.Repack
open Extract
open K30V29W29 (root)

attribute [local irreducible] registered

variable (tables : Fin 3 → Table)
    (points : (g : Fin 3) → Point (root.opening g) Ajtai.E)
    (gen : Oracle → Ajtai.Targets × Ajtai.Certificate)
    (early : ∀ h g : Oracle, (∀ k : Ajtai.Key Ajtai.Body, k.rest.length < 57 → h k = g k) → gen h = gen g)
    (pages : Oracle → Ajtai.SetupFold.PrefixInput)
    (prior : ∀ h g : Oracle, (∀ k : Ajtai.Key Ajtai.Body, k.rest.length < 143 → h k = g k) → pages h = pages g)
    (β : ∀ g, Module.Basis (Fin (Ajtai.Repack.batch.planes g)) Zq Ajtai.E)
    (point : Oracle → (g : Fin 2) → Point (Ajtai.Repack.batch.opening g) Ajtai.E)
    (next : Oracle → Ajtai.Coefficient.Input)
    (fixed : ∀ h g : Oracle, (∀ k : Ajtai.Key Ajtai.Body, k.rest.length < 200 → h k = g k) →
      point h = point g ∧ next h = next g)

variable (write : Adaptive.Writer)

include early prior fixed in
theorem adaptive_failure (k l m : Fin 4 → ℕ) (raw : Serialized.Submission) (v : Compact.Reading Serialized.Parsed)
    (read : (Compact.verify (Serialized.config b i s) raw).eval fs hash = some v)
    (run : matchesRun b i w v.packet)
    (base : ∀ u, registered b i s u test fs hash .kind15 (.inl raw))
    (kept : Key20.Kept) :
    let A := Origin.key (matrix b i)
    let V := targets b i (headers b i w)
    let seed := Adaptive.seed s A tables points gen pages β point next write
    let select := fun u => Retry.assemble s A V u seed
    let input := fun u => finalInput b i s w (select u)
    mass {u | ¬issued b i s u test fs hash w select raw} <
      (1/2^20 + (∑ j : Fin 4, Adaptive.moment s A V seed j (k j) (l j) (m j)) + 5/2^43 +
        mass {u | Retry.allFound s A V u seed ∧ ∃ n,
          Ajtai.Repack.Last.search s (input u) u = some n ∧ ¬played b i s u w (select u) n}) +
      (mass {u | Ajtai.Repack.Last.rate (input u) < 1/16} + 1/2^46) := by
  let A := Origin.key (matrix b i)
  let V := targets b i (headers b i w)
  let x := Adaptive.seed s A tables points gen pages β point next write
  have law := registered_retry_failure b i s test fs hash w x raw v read run base
    (Adaptive.causal_seed s A tables points gen early pages prior β point next fixed write) kept
  dsimp only at law
  rw [Fin.sum_univ_succ] at law
  refine lt_of_le_of_lt law (add_lt_add_left (add_lt_add_left (add_lt_add_left ?_ _) _) _)
  exact add_lt_add_of_lt_of_le
    (Adaptive.first_low s A tables points gen early pages prior β point next write V)
    (Finset.sum_le_sum fun j _ => Adaptive.filtered_low s A V x j (k j) (l j) (m j))

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.adaptive_failure
