import ProtogaLattice.Proofs.Compression.Transfer.Direct.FoldInput
import ProtogaLattice.Proofs.Compression.Transfer.Direct.FoldPair

/-! # The checkpoint extractor at a single reached fold -/

namespace ProtogaLattice.Exec.IVC.Lane.FoldInput

open AdaptiveFoldGame InteractiveGame InteractiveGame.Checkpoint InteractiveGame.Checkpoint.Ideal
  Protocols.IVC Compression.Game RoK ChallengeWords Finset
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
set_option maxRecDepth 4096

variable (app : Application) (seed : List UInt8)
  (A : NifsAdversary (app.lane seed).types) {q : ℕ} (M : Tree seed q)
  (align : Equiv.Perm (A.Tape × M.Map))

def mismatch (r : A.Tape × M.Map) : Prop :=
  ∃ c, A.claim r.1 = some c ∧ c.Accepted (app.scheme seed) (app.relation seed) ∧
    ¬ M.Matches app (align r).2 c

noncomputable def extractor (m n : ℕ) : NifsExtractor A where
  Coins := M.Map × M.Coins m n
  run r t := (M.output m n (align (r,t.1)).2 t.2).1.getD (.inl (0,0))

theorem step (m n : ℕ) {δ : ℝ} (transfer : chance (mismatch app seed A M align) ≤ δ) :
    let E := extractor app seed A M align m n
    ((E.failures (app.scheme seed) (app.relation seed)).card : ℝ) ≤
      (Adaptive.lossBound q m n + δ) * Fintype.card (A.Tape × E.Coins) := by
  let E := extractor app seed A M align m n
  apply count_le
  refine (paired align (fun t => t ∈ E.failures (app.scheme seed) (app.relation seed))
    _ _ ?_).trans (add_le_add (M.failure m n) transfer)
  intro r g t bad
  obtain ⟨c,hc,ok,no⟩ := (mem_filter.mp bad).2
  by_cases same : M.Matches app (align (r,g)).2 c
  · left
    refine ⟨same.1,?_⟩
    cases h : (M.output m n (align (r,g)).2 t).1 with
    | none => rfl
    | some o =>
      exfalso
      apply no
      change c.Extracted _ ((M.output m n (align (r,g)).2 t).1.getD (.inl (0,0)))
      rw [h,Option.getD_some]
      exact M.good app m n _ t c same o h
  · exact Or.inr ⟨c,hc,ok,same⟩

end ProtogaLattice.Exec.IVC.Lane.FoldInput
