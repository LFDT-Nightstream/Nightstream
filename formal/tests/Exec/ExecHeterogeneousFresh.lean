import ProtogaLattice.Proofs.Compression.Heterogeneous.Fresh
import tests.Meta.AxiomAudit

/-!
# Joint extraction for the live create circuit dimensions
-/


namespace ProtogaLattice.Tests.ExecHeterogeneousFresh

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.HeterogeneousFresh ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Compression ProtogaLattice.Compression.Game

attribute [local instance] Circuit.fact_nonSquare_v1

def createColumns (c : Fin 5) : ℕ := if c.val = 4 then 21 else 22

theorem createFits (c : Fin 5) : 4 + 4 < 2 ^ createColumns c := by
  unfold createColumns
  split <;> decide

def createIVCs (seed : List UInt8) (blocks : Fin 5 → Circuit.Block Params.v1Modulus 4)
    (spans : Fin 5 → List Span) (c : Fin 5) :
    LaneIVC Params.v1Modulus 2 64 64 17 6 19 (createColumns c) 4 3 1 :=
  v1LaneIVC (createFits c) seed (blocks c) (spans c)

noncomputable def createProfile (seed : List UInt8)
    (blocks : Fin 5 → Circuit.Block Params.v1Modulus 4) (spans : Fin 5 → List Span)
    (layout : Compress.Layout 5) : Profile (ℓ₀ := 6) (createIVCs seed blocks spans) :=
  Profile.ofSeed seed (fun _ => rfl) layout 5 4 2 0

example (seed : List UInt8) (blocks : Fin 5 → Circuit.Block Params.v1Modulus 4)
    (spans : Fin 5 → List Span) (layout : Compress.Layout 5)
    (valid : ∀ c, Circuit.V1LaneFits (createFits c) (blocks c) (spans c))
    {ε : ℝ} (nonneg : 0 ≤ ε) (fits : (createProfile seed blocks spans layout).Fits ε)
    (st : Strategy (Profile.Result (ℓ₀ := 6) (createIVCs seed blocks spans))) (queries : ℕ) :
    let read := fun c => v1LaneLayout (createFits c) seed (blocks c) (spans c)
    let g := restore (createProfile seed blocks spans layout).game queries []
    (Nat.card {tape : Draws st g // (createProfile seed blocks spans layout).Failed read
      (play st g tape)} : ℝ) ≤ queries * ε * Nat.card (Draws st g) :=
  (createProfile seed blocks spans layout).extraction_common_tape nonneg fits _
    (fun c => Circuit.laneFprime_v1_sound (createFits c) seed (blocks c) (spans c) (valid c))
    st queries

def mixedBlocks (c : Fin 2) : ℕ := c.val + 4

example {q r : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
    {X : ∀ c, LaneIVC q r 64 64 17 6 (mixedBlocks c) 12 4 3 1} (P : Profile (ℓ₀ := 6) X) :
    (P.paramsOf.shape 0).blocks = 16 ∧ (P.paramsOf.shape 1).blocks = 32 :=
  ⟨rfl, rfl⟩

end ProtogaLattice.Tests.ExecHeterogeneousFresh

#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.oneStepEvidence_valid
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.collect_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.collect_avoids
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.Profile.verifierData_matrix
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.Profile.localRelation
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.Profile.localMatrix
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.Profile.game_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.Profile.game_avoids
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.Profile.freshRun_avoids
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.Profile.extraction_probability
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.Profile.extractOn_of_accepts
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.Profile.countsNonzero
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.Profile.clearOne
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.Profile.extraction_common_tape

#audit_axioms ProtogaLattice.Tests.ExecHeterogeneousFresh.createFits
