import ProtogaLattice.Proofs.IVC.Scheme.Knowledge

/-! # Reverse extraction at the v1 parameters -/

namespace ProtogaLattice.Claims.IVC

open ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC ProtogaLattice.Exec.Circuit

attribute [local instance] fact_nonSquare_v1

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)

/-- The v1 verifier checks the running witness in the clear. Given fold extraction and closure
under extraction, the failure bound for an admitted adversary of depth at most n is nε.
A valid extraction gives run witnesses, a state-hash collision, or a Module-SIS solution. -/
theorem v1_knowledge_sound (seed : List UInt8) (B : Block Params.v1Modulus 4) (spans : List Exec.Span)
    (hB : V1LaneFits h8 B spans)
    {Admitted : NifsAdversary (v1LaneIVC h8 seed B spans).types → Prop}
    {StageAdmitted :
      Stage (v1LaneIVC h8 seed B spans).types (v1LaneIVC h8 seed B spans).types.RunningWitness → Prop}
    {Efficient : (A : NifsAdversary (v1LaneIVC h8 seed B spans).types) → NifsExtractor A → Prop}
    {ε : ℝ}
    (hA : Assumption1 (v1LaneIVC h8 seed B spans).scheme (v1LaneRelations h8 seed B spans) Admitted
      Efficient ε)
    (hcl : Closed (v1LaneIVC h8 seed B spans).scheme (v1LaneRelations h8 seed B spans) Admitted
      StageAdmitted Efficient)
    (A : Adversary (v1LaneIVC h8 seed B spans).types (v1LaneIVC h8 seed B spans).types.RunningWitness)
    (n : ℕ) (hs : StageAdmitted (A.stage (v1LaneIVC h8 seed B spans).scheme fun _ _ W => W))
    (hn : ∀ t, (A.claim t).steps ≤ n) :
    ∃ ch : Chain (v1LaneIVC h8 seed B spans).scheme (v1LaneRelations h8 seed B spans)
        (A.stage (v1LaneIVC h8 seed B spans).scheme fun _ _ W => W) n,
      ch.Efficient Efficient ∧
        ((ch.last.failures (v1LaneIVC h8 seed B spans).scheme (v1LaneRelations h8 seed B spans)
          (v1LaneIVC h8 seed B spans).finalCheck).card : ℝ) ≤ n * ε * Fintype.card ch.last.Tape :=
  v1Lane_knowledgeSound h8 seed B spans hB hA hcl A n hs hn

end ProtogaLattice.Claims.IVC
