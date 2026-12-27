import tests.Whiteout.Generate
import tests.Whiteout.Retry

/-! # Existence of honest messages for registered inputs -/

namespace Whiteout
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.Circuit
open ProtogaLattice.Math ProtogaLattice.Exec
noncomputable section

variable {K : Type} [Field K]

inductive RegisteredLayout (p : Inputs K) :
    {k g : ℕ} → (Fin g → DirectBatch K k 5) → (Fin k → Fin g) →
      (Fin k → Fin 5 → ℕ → ℕ → K) → ℕ → Prop where
  | create {B : Fin 2 → DirectBatch K 3 5} {owner : Fin 3 → Fin 2} {A : Matrices K}
      {o : BatchResults B} (layout : Layout p B owner A o) :
      RegisteredLayout p B owner A 22

theorem exists_messages {p : Inputs K} {W : ℕ → K} {k g w : ℕ}
    {B : Fin g → DirectBatch K k 5} {owner : Fin k → Fin g} {A : Fin k → Fin 5 → ℕ → ℕ → K}
    (deg : ∀ j, (B j).Degree) (eight : ∀ j, (B j).d = 8) (routing : ∀ j i, owner ((B j).run i) = j)
    (layout : RegisteredLayout p B owner A w) (ok : Cleared B A W w) :
    ∃ v, Source p W v ∧ v.named = valuesAt p W ∧ ∀ pads, Satisfied p W pads (send p v pads) := by
  cases layout with
  | create h =>
    obtain ⟨v, source, named⟩ := make_source W deg eight routing h ok
    exact ⟨v, source, named, fun pads => complete p W v pads source⟩

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => ProtogaLattice.Params.v1Modulus
local notation "E" => Fq2 Q 2

theorem registered_completeness {draws : ℕ} (r : Joint.Registered draws) (W : ℕ → ZMod Q)
    (p : Inputs E)
    (layout : RegisteredLayout p r.batches r.split.group r.weights r.profile.wVars)
    (ok : Cleared r.batches r.weights (RegisteredLanes.embedTable W) r.profile.wVars) :
    ∃ v, Source p (RegisteredLanes.embedTable W) v ∧
      v.named = valuesAt p (RegisteredLanes.embedTable W) ∧
      ∀ pads, Satisfied p (RegisteredLanes.embedTable W) pads (send p v pads) :=
  exists_messages r.batchDegree r.degree r.split.routes layout ok

structure Candidate (K : Type) where
  inputs : Inputs K
  values : Values K
  pads : Slots K

theorem attempts_complete {Ω : Type} [Fintype Ω] (W : ℕ → K) {μ : Retry.Law Ω}
    {a : Ω → Retry.Attempts (Candidate K)} {δ ε : ℝ}
    (hδ : 0 ≤ δ) (hε : 0 ≤ ε) (bounds : Retry.Bounds μ a δ ε)
    (produced : ∀ ω, (a ω).Checked (fun c => Source c.inputs W c.values)) :
    μ.prob (fun ω => ¬ ∃ c, (a ω).run = some c ∧
      Satisfied c.inputs W c.pads (send c.inputs c.values c.pads)) ≤
        δ * (1 + ε + ε^2) + ε^3 := by
  apply Retry.honest_failure_le hδ hε bounds
  intro ω
  obtain ⟨one, two, three⟩ := produced ω
  exact ⟨fun c h => complete _ _ _ _ (one c h),
    fun r c h => complete _ _ _ _ (two r c h),
    fun r c h => complete _ _ _ _ (three r c h)⟩

end
end Whiteout
