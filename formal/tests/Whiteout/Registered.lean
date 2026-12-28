import tests.Whiteout.Public

/-! # From the registered lane checks to execution extraction -/

namespace Whiteout
open ProtogaLattice.Compression ProtogaLattice.Compression.Game
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.Circuit
open ProtogaLattice.Math ProtogaLattice.Exec
noncomputable section

variable {K : Type} [Field K] [Fintype K] [DecidableEq K]

def BatchMatch (b : DirectBatch K 3 5) (A : Matrices K) (W : ℕ → K)
    {n : ℕ} (d : Draw K n) (t : Fin n → Tail K) (y : K) (o : BatchedFreshOut K b.n) : Prop :=
  ∃ hn : n = b.n, b.d = 8 ∧ o = (hn ▸ d : Draw K b.n).output y ∧
    FreshGood (fun j => b.residual (b.lane j) (b.columns 22 W A))
      (fun j => b.residual (b.ccs j) (b.columns 22 W A))
      (b.rounds (b.columns 22 W A)) (hn ▸ d) (hn ▸ t)

theorem batch_path {b : DirectBatch K 3 5} {A : Matrices K} {W : ℕ → K}
    {n : ℕ} {d : Draw K n} {t : Fin n → Tail K} {y : K} {o : BatchedFreshOut K b.n}
    (matchRows : BatchMatch b A W d t y o) (checked : replay 8 (d.rounds t) 0 y) :
    Reach (batchedFreshGame b.n b.d b.members
      (fun j => b.residual (b.lane j) (b.columns 22 W A))
      (fun j => b.residual (b.ccs j) (b.columns 22 W A))
      (b.rounds (b.columns 22 W A))) (some o) ∧ o.2.2.2.2 = y := by
  obtain ⟨hn, hd, ho, good⟩ := matchRows
  subst n
  rw [hd, ho]
  exact ⟨followFresh checked good, rfl⟩

structure Matches (p : Inputs K) (W : ℕ → K) (v : Values K)
    (B : Fin 2 → DirectBatch K 3 5) (owner : Fin 3 → Fin 2) (A : Matrices K)
    (o : BatchResults B) : Prop where
  layout : Layout p B owner A o
  first : BatchMatch (B 0) A W p.wasm v.wasm (p.first v) (o 0)
  second : BatchMatch (B 1) A W p.interleaving v.interleaving (p.second v) (o 1)
  main : MainGood p W v

theorem cleared_of_match {p : Inputs K} {W : ℕ → K} {v : Values K}
    {B : Fin 2 → DirectBatch K 3 5} {owner : Fin 3 → Fin 2} {A : Matrices K}
    {o : BatchResults B} (degrees : ∀ g, (B g).Degree)
    (routing : ∀ g j, owner ((B g).run j) = g)
    (matchRows : Matches p W v B owner A o) (source : Source p W v) : Cleared B A W 22 := by
  have first := batch_path matchRows.first source.1
  have second := batch_path matchRows.second source.2.1
  apply joint_clear B owner A W degrees routing o v.named
  · intro g
    fin_cases g
    · exact first.1
    · exact second.1
  · intro g
    fin_cases g
    · exact first.2.trans (matchRows.layout.firstForm v).symm
    · exact second.2.trans (matchRows.layout.secondForm v).symm
  · rw [← matchRows.layout.weights]
    exact ⟨_, followMain source matchRows.main⟩

inductive RegisteredPath (p : Inputs K) (W : ℕ → K) (v : Values K) :
    {k g : ℕ} → (Fin g → DirectBatch K k 5) → (Fin k → Fin g) →
      (Fin k → Fin 5 → ℕ → ℕ → K) → ℕ → Prop where
  | create {B : Fin 2 → DirectBatch K 3 5} {owner : Fin 3 → Fin 2} {A : Matrices K}
      {o : BatchResults B} (matchesRows : Matches p W v B owner A o) :
      RegisteredPath p W v B owner A 22

theorem clear_rows {p : Inputs K} {W : ℕ → K} {pads wire : Slots K}
    {k g w : ℕ} {B : Fin g → DirectBatch K k 5} {owner : Fin k → Fin g}
    {A : Fin k → Fin 5 → ℕ → ℕ → K} (degrees : ∀ j, (B j).Degree)
    (routing : ∀ j i, owner ((B j).run i) = j)
    (sat : Satisfied p W pads wire)
    (path : RegisteredPath p W (decode (wire - pads)) B owner A w) : Cleared B A W w := by
  cases path with
  | create h => exact cleared_of_match degrees routing h (sound _ _ _ _ sat).1

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => ProtogaLattice.Params.v1Modulus
local notation "E" => Fq2 Q 2

theorem registered_execution {draws : ℕ} (r : Joint.Registered draws) (W : ℕ → ZMod Q)
    (p : Inputs E) (pads wire : Slots E)
    (sat : Satisfied p (RegisteredLanes.embedTable W) pads wire)
    (path : RegisteredPath p (RegisteredLanes.embedTable W) (decode (wire - pads))
      r.batches r.split.group r.weights r.profile.wVars) :
    r.Extracted W ∧ (r.FalseClaim → r.Collision W) := by
  have found := r.extracted W (clear_rows r.batchDegree r.split.routes sat path)
  exact ⟨found, fun h => r.collision h found⟩

end
end Whiteout
