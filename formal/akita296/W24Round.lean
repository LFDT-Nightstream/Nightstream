import W24Projection
import ProtogaLattice.Implementation.Nebula.Circuit.Field
import ProtogaLattice.Spec.Parameters.Memory

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Round
open ProtogaLattice.Exec.Memory ProtogaLattice.Protocols.Memory
open ProtogaLattice.Compression.Game
open NightstreamFPrime.Spec.RandomOracle (expect_update)
open Starstream
open Fin.CommRing
open scoped BigOperators Classical

noncomputable section

abbrev Draw := Fin 3 → F
abbrev View := SegmentView Digest
abbrev Tape (Q : ℕ) := Fin Q → Draw
abbrev Visit (Id : Type) := Id × Fin 3 × View
abbrev Strategy (Id : Type) (Q : ℕ) :=
  (i : Fin Q) → (Fin i.val → Draw) → Option (Visit Id)

variable {Id : Type} {Q bits : ℕ} (registry : Id → Statement)

def geometry (id : Id) (c : Fin 3) := (memory (registry id) c).ctx.plan.toGeometry

def Gates (bits : ℕ) : Prop :=
  ∀ id c, let p := geometry registry id c
          p.FitsWord fieldModulus ∧ p.maxTuples ^ 3 * 2 ^ bits ≤ fieldModulus ^ 3

theorem secure (valid : ∀ id c, let p := geometry registry id c
                                p.FitsWord fieldModulus ∧ p.Secure fieldModulus) :
    Gates registry 120 := by
  intro id c
  obtain ⟨fits, bound⟩ := valid id c
  have pos : 0 < (geometry registry id c).sMax :=
    (memory (registry id) c).planValid.positive.2.2.2
  exact ⟨fits, le_trans (Nat.mul_le_mul_right _ (Nat.le_mul_of_pos_left _ pos)) bound⟩

theorem small (profile : ∀ id c, geometry registry id c = Params.WasmSize.small.geometry ∨
    geometry registry id c = Params.interleaving) : Gates registry 150 := by
  intro id c
  dsimp only
  rcases profile id c with h | h <;> rw [h] <;> decide +kernel

private theorem ratio (gate : Gates registry bits) (id : Id) (c : Fin 3) :
    (((memory (registry id) c).ctx.plan.maxTuples : ℝ) / fieldModulus) ^ 3 ≤ 1 / 2 ^ bits := by
  have pos : 0 < fieldModulus := by decide +kernel
  rw [div_pow, div_le_div_iff₀ (by positivity) (by positivity), one_mul]
  exact_mod_cast (gate id c).2

theorem restore_le (gate : Gates registry bits) (id : Id) (c : Fin 3)
    (s : ProtogaLattice.Compression.Game.Strategy (Option (View × Draw))) (q : ℕ) :
    let ctx := (memory (registry id) c).ctx
    prob s (restore (memoryRound ctx) q [])
        (fun r => ¬ ∀ a, r = some a → ¬ RoundBad ctx a.1 a.2) ≤
      q * (1 / (2 : ℝ) ^ bits) := by
  exact (field_memoryRound_sound _ (memory (registry id) c).planValid (gate id c).1 s q).trans
    (mul_le_mul_of_nonneg_left (ratio registry gate id c) (Nat.cast_nonneg _))

def Bad : Option (Visit Id) → Draw → Prop
  | none, _ => False
  | some (id, c, v), η => RoundBad (memory (registry id) c).ctx v η

private theorem visit_le (gate : Gates registry bits) (visit : Option (Visit Id)) :
    (𝔼 η, if Bad registry visit η then (1 : ℝ) else 0) ≤ 1 / 2 ^ bits := by
  rcases visit with _ | ⟨id, c, v⟩
  · refine Finset.expect_le Finset.univ_nonempty fun η _ => ?_
    rw [ite_eq_right (show ¬ Bad registry none η from id)]
    positivity
  have density := (memoryRound_density _ (memory (registry id) c).planValid (gate id c).1 v).1
  rw [field_card] at density
  apply le_trans _ (density.trans (ratio registry gate id c))
  rw [← expect_mem]
  simp only [Bad, roundBadSet, Finset.mem_filter, Finset.mem_univ, true_and]
  exact le_rfl

def prior (t : Tape Q) (i : Fin Q) : Fin i.val → Draw :=
  fun j => t ⟨j.val, j.isLt.trans i.isLt⟩

private theorem prior_update (t : Tape Q) (i : Fin Q) (η : Draw) :
    prior (Function.update t i η) i = prior t i := by
  funext j
  exact Function.update_of_ne (Fin.ne_of_lt j.isLt) _ _

def AnyBad (s : Strategy Id Q) (t : Tape Q) : Prop :=
  ∃ i, Bad registry (s i (prior t i)) (t i)

private theorem index_le (gate : Gates registry bits) (s : Strategy Id Q) (i : Fin Q) :
    (𝔼 t : Tape Q, if Bad registry (s i (prior t i)) (t i) then (1 : ℝ) else 0) ≤
      1 / 2 ^ bits := by
  rw [expect_update i]
  refine Finset.expect_le Finset.univ_nonempty fun t _ => ?_
  simp only [prior_update, Function.update_self]
  exact visit_le registry gate _

theorem adaptive_le (gate : Gates registry bits) (s : Strategy Id Q) :
    (𝔼 t : Tape Q, if AnyBad registry s t then (1 : ℝ) else 0) ≤ Q * (1 / 2 ^ bits) := by
  let loss (t : Tape Q) (i : Fin Q) : ℝ :=
    if Bad registry (s i (prior t i)) (t i) then 1 else 0
  have pos (t : Tape Q) (i : Fin Q) : 0 ≤ loss t i := by
    unfold loss
    split <;> norm_num
  calc
    _ ≤ 𝔼 t : Tape Q, ∑ i, loss t i := by
      refine Finset.expect_le_expect fun t _ => ?_
      split
      · rename_i hit
        obtain ⟨i, bad⟩ := hit
        have one : loss t i = 1 := ite_eq_left bad
        rw [← one]
        exact Finset.single_le_sum (fun j _ => pos t j) (Finset.mem_univ _)
      · exact Finset.sum_nonneg (fun j _ => pos t j)
    _ ≤ ∑ _i : Fin Q, (1 : ℝ) / 2 ^ bits := by
      rw [Finset.expect_sum_comm]
      exact Finset.sum_le_sum (fun i _ => index_le registry gate s i)
    _ = _ := by simp

def RoundWin (packet : Packet registry) : Prop :=
  ∃ c, Application.RoundHit (memory (registry packet.1) c) (packet.2 c)

def Won (out : Option (Packet registry)) : Prop :=
  ∃ packet, out = some packet ∧ RoundWin registry packet

structure Eligible (ctx : Context Draw Digest) (v : View) : Prop where
  unbalanced : ¬ (v.multisets ctx.plan.toGeometry).Balanced
  length : v.records.length = ctx.plan.n
  rows : SegmentRows ctx.plan.toGeometry v.openTs v.records
  opsRoot : chainRoot ctx.hash .ops ctx.planDigest (v.opsLanes ctx.plan.toGeometry) = v.proposal.1
  initialRoot : chainRoot ctx.hash .mem ctx.planDigest (v.initialLanes ctx.plan.toGeometry) = v.memIn
  finalRoot : chainRoot ctx.hash .mem ctx.planDigest (v.finalLanes ctx.plan.toGeometry) = v.proposal.2

def targets {T : Protocols.IVC.Types} {σ W : Type} :
    Application.Report T Digest σ W → List View
  | .lane _ _ => []
  | .memory _ _ _ vs => vs

def Covered (s : Strategy Id Q) (t : Tape Q) (out : Option (Packet registry)) : Prop :=
  ∀ packet, out = some packet → ∀ c, ∀ v ∈ targets (packet.2 c),
    Eligible (memory (registry packet.1) c).ctx v →
      ∃ i, s i (prior t i) = some (packet.1, c, v) ∧ t i = v.eta (memory (registry packet.1) c).ctx

theorem covered_bad {s : Strategy Id Q} {t : Tape Q} {out : Option (Packet registry)}
    (cover : Covered registry s t out) (win : Won registry out) : AnyBad registry s t := by
  obtain ⟨packet, got, c, bad⟩ := win
  have lane := cover packet got c
  cases h : packet.2 c with
  | lane a b => rw [h] at bad; contradiction
  | memory first last chain vs =>
    rw [h] at lane bad
    obtain ⟨v, inside, closes, unequal⟩ := bad
    obtain ⟨i, consulted, drawn⟩ := lane v inside
      ⟨unequal, closes.length, closes.rows, closes.opsRoot, closes.initialRoot, closes.finalRoot⟩
    refine ⟨i, ?_⟩
    rw [consulted, drawn]
    exact ⟨closes, unequal⟩

variable {World Seed : Type} [Fintype World] [Fintype Seed] [Nonempty Seed]
  (run : World → Option (Packet registry))

/-- The real marginal is the complete world consumed by the stopped run.
The simulated strategy sees only its own coins and the strictly earlier draws. -/
structure Coupling (Q : ℕ) (Seed : Type) [Fintype Seed] where
  real : Seed → Tape Q → World
  marginal : ∀ f : World → ℝ, (𝔼 w, f w) = 𝔼 seed, 𝔼 t, f (real seed t)
  strategy : Seed → Strategy Id Q
  exception : Seed → Tape Q → Prop
  covers : ∀ seed t, ¬ exception seed t →
    Covered registry (strategy seed) t (run (real seed t))

variable {registry run} in
def Coupling.loss (coupling : Coupling registry run Q Seed) : ℝ :=
  𝔼 seed, 𝔼 t, if coupling.exception seed t then 1 else 0

theorem coupled_le (gate : Gates registry bits) (coupling : Coupling registry run Q Seed) :
    (𝔼 w, if Won registry (run w) then (1 : ℝ) else 0) ≤
      Q * (1 / (2 : ℝ) ^ bits) + coupling.loss := by
  rw [coupling.marginal, Coupling.loss]
  let hit (seed : Seed) (t : Tape Q) : ℝ :=
    if AnyBad registry (coupling.strategy seed) t then 1 else 0
  let exc (seed : Seed) (t : Tape Q) : ℝ := if coupling.exception seed t then 1 else 0
  calc
    _ ≤ 𝔼 seed, 𝔼 t, (hit seed t + exc seed t) := by
      refine Finset.expect_le_expect fun seed _ => Finset.expect_le_expect fun t _ => ?_
      unfold hit exc
      split_ifs <;> norm_num
      exact (‹¬ AnyBad registry (coupling.strategy seed) t›
        (covered_bad registry (coupling.covers seed t (by assumption)) (by assumption))).elim
    _ = (𝔼 seed, 𝔼 t, hit seed t) + (𝔼 seed, 𝔼 t, exc seed t) := by
      simp only [Finset.expect_add_distrib]
    _ ≤ _ := add_le_add_left
      (Finset.expect_le Finset.univ_nonempty fun seed _ => adaptive_le registry gate (coupling.strategy seed)) _

theorem secure_le (gate : Gates registry 120) (coupling : Coupling registry run Q Seed)
    (cap : Q ≤ 2 ^ 104) :
    (𝔼 w, if Won registry (run w) then (1 : ℝ) else 0) ≤ 1 / 2 ^ 16 + coupling.loss := by
  apply (coupled_le registry run gate coupling).trans
  have q : (Q : ℝ) ≤ 2 ^ 104 := by exact_mod_cast cap
  gcongr
  norm_num
  linarith

theorem small_le (gate : Gates registry 150) (coupling : Coupling registry run Q Seed)
    (cap : Q ≤ 2 ^ 104) :
    (𝔼 w, if Won registry (run w) then (1 : ℝ) else 0) ≤ 1 / 2 ^ 46 + coupling.loss := by
  apply (coupled_le registry run gate coupling).trans
  have q : (Q : ℝ) ≤ 2 ^ 104 := by exact_mod_cast cap
  gcongr
  norm_num
  linarith

#audit_axioms ProtogaLattice.Akita.Fresh24.Round.secure
#audit_axioms ProtogaLattice.Akita.Fresh24.Round.small
#audit_axioms ProtogaLattice.Akita.Fresh24.Round.restore_le
#audit_axioms ProtogaLattice.Akita.Fresh24.Round.adaptive_le
#audit_axioms ProtogaLattice.Akita.Fresh24.Round.covered_bad
#audit_axioms ProtogaLattice.Akita.Fresh24.Round.coupled_le
#audit_axioms ProtogaLattice.Akita.Fresh24.Round.secure_le
#audit_axioms ProtogaLattice.Akita.Fresh24.Round.small_le

end
end ProtogaLattice.Akita.Fresh24.Round
