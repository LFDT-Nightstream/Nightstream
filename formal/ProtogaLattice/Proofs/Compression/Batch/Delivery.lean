import ProtogaLattice.Proofs.Compression.Batch.Advice

/-! # The charged circuit returns every application witness and every outer mask -/

namespace ProtogaLattice.RoK.Batch.Profile

open Gates
set_option maxRecDepth 4096
attribute [local irreducible] solution readTables project

variable {e k : ℕ} (P : Profile e k) (A : Prover k) {m : ℕ} (T : Fin m → Coins)

theorem unmask_cost (small : k ≤ 32) {Γ : Wires (Query k)}
    (h : Build id Γ A 0) (w : Build id Γ (fun ω => readTables A ω T) 0) :
    Build id Γ (fun ω => unmask (A ω) (ω.2 (A ω).1) (readTables A ω T)) (2^55) := by
  refine Build.pad (a := fee + (2^53 + Fintype.card (Fin 9) * (Fintype.card (Row k)*2^28))) ?_ ?_
  · refine (Build.query (key := fun ω => (A ω).1) h.fst).save fun Δ sub coin => ?_
    refine ((h.keep sub).snd.read_responses (row_bound small)).save fun _ sub' y => ?_
    apply Build.tab
    intro i
    apply Build.tab
    intro j
    have scalar := Build.apply (.scalarOfIndex (by decide : 128 ≤ 2^64)) ((coin.keep sub').get i)
    have scaled := Build.apply .scale (scalar.pair (((w.keep sub).keep sub').get j))
    exact (Build.apply .sub (((y.get i).get j).pair scaled)).pad (by decide)
  · rw [Fintype.card_fin]
    have := row_bound small
    unfold fee
    omega

noncomputable def extract (ω : SampleSpace (Row k)) :=
  let W := readTables A ω T
  ((A ω,W,solution A ω T),P.project W,unmask (A ω) (ω.2 (A ω).1) W)

theorem extract_cost (plan : ReplayPlan) (T : Fin plan.attempts → Coins) (adm : Admitted A plan.cap) :
    Build id ∅ (P.extract A T) solverBudget := by
  have small := row_bound P.lanes.2
  refine Build.pad ?_ (reduction_bound plan small)
  refine (reduction A T small adm).save fun Γ _ result => ?_
  have w := result.snd.fst
  exact (result.pair ((P.project_cost w).pair (unmask_cost A T P.lanes.2 result.fst w))).pad
    (by decide)

end ProtogaLattice.RoK.Batch.Profile
