import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Initial
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Reads
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Round
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Witness

/-! # A failed v1 candidate meets a fixed-candidate bad challenge

Akita, ePrint 2026/1983, Definition 10.16(vii) and Appendix E.2, Claim 1. -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint
open AdaptiveFoldGame Math Relations Protocols Protocols.IVC RoK FoldSegment Finset Fintype
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "C" => Params.nega64ChallengeSet.C

private theorem path_set : paths = stepTuples (stackPaths fieldChallenges 6 25 3 ×ˢ C) C := rfl

attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
variable (seed : List UInt8) (s : Statement seed) (pr : Strategy) (π : Front) (o : Openings)

def fieldHit : Prop :=
  let X := s.1.lane seed
  let cr := negaCoeffRep Q 64
  let rt := negaRingTwist Q 64
  let ctw := negaCtTwist E 64
  let pos := binEquiv 19
  let lay := X.lay.span.toLayout Q
  let cs := X.dk.cs.toSpec
  let P := X.dk.cs.pubSet
  let x := X.dk.cs.pubVals s.2.fresh.2
  let inst := toLaneAcc X.idx X.bits s.2.running
  let L := inst.toLin Fq2.basis rt
  let (α,β,γ,r) := π.1
  let f := fun y => algebraMap (ZMod Q) E (freshNC cr X.idx pos 2 (o 1) y)
  let g := fun y => algebraMap (ZMod Q) E (laneCCS cr lay cs P x (o 1) y)
  let h : Table E 6 := coeffs cr X.idx (laneAccZ Fq2.basis rt pos lay (cs.priv P) L.r L.ω L.c0 L.u (o 0))
  let front := pr.rp 0
  let reads := laneReads cr ctw X.idx Fq2.basis rt pos lay cs P L β r
  α ∈ hide fieldChallenges f g ∨ β ∈ hide fieldChallenges h 0 ∨
    γ ∈ batchBad fieldChallenges ![check f α,check g α,check h β] ∨
    SumcheckSegment.hit fieldChallenges (laneDeg 25 2 cs.degree)
      (laneQ cr ctw X.idx Fq2.basis rt pos lay 2 cs P x L α β γ (o 0) (o 1))
      (γ^2 * vAccL cr ctw X.idx β L.c0) (front.sc α β γ) r ∨
    π.2 ∈ readBad X.bits fieldChallenges (front.v1 α β γ r) (reads 1 (o 1))
      (front.v0 α β γ r) (reads inst.u (o 0))

theorem field_detected (mem : π ∈ stackPaths fieldChallenges 6 25 3)
    (ok : let X := s.1.lane seed
          (pr.rp 0).LaneAccepts (negaCoeffRep Q 64) (negaCtTwist E 64) X.idx Fq2.basis
            (negaRingTwist Q 64) X.bits 2 X.dk.cs.toSpec X.dk.cs.pubSet (X.dk.cs.pubVals s.2.fresh.2)
            (toLaneAcc X.idx X.bits s.2.running) π)
    (exact : exactRows (rows seed s pr π o).1 (rows seed s pr π o).2)
    (wrong : ¬Good seed s o) : fieldHit seed s pr π o := by
  let X := s.1.lane seed
  let L := (toLaneAcc X.idx X.bits s.2.running).toLin Fq2.basis (negaRingTwist Q 64)
  obtain ⟨⟨α,β,γ,r⟩,lam⟩ := π
  simp only [stackPaths,mergedPaths,mem_product] at mem
  obtain ⟨⟨ma,mb,mg,mr⟩,ml⟩ := mem
  have step := check_reads (negaCoeffRep Q 64) (negaCtTwist E 64) X.idx Fq2.basis
    (negaRingTwist Q 64) (binEquiv 19) (X.lay.span.toLayout Q) X.bits le_rfl 2 fieldChallenges
    X.dk.cs.toSpec X.dk.cs.pubSet (X.dk.cs.pubVals s.2.fresh.2) (toLaneAcc X.idx X.bits s.2.running)
    (pr.rp 0) (o 0) (o 1) ((α,β,γ,r),lam) ml ok exact
  rcases step with pass | hit
  · by_cases eq : γ^2 * vAccL (negaCoeffRep Q 64) (negaCtTwist E 64) X.idx β L.c0 =
        cubeSum (laneQ (negaCoeffRep Q 64) (negaCtTwist E 64) X.idx Fq2.basis (negaRingTwist Q 64)
          (binEquiv 19) (X.lay.span.toLayout Q) 2 X.dk.cs.toSpec X.dk.cs.pubSet
          (X.dk.cs.pubVals s.2.fresh.2) L α β γ (o 0) (o 1))
    · have hit := initial_check (negaCoeffRep Q 64) (negaCtTwist E 64) X.idx Fq2.basis
        (negaRingTwist Q 64) (binEquiv 19) (X.lay.span.toLayout Q) 2 X.dk.cs.toSpec X.dk.cs.pubSet
        (X.dk.cs.pubVals s.2.fresh.2) L (o 0) (o 1) fieldChallenges le_rfl α β γ ma mb mg wrong eq
      rcases hit with a | b | c
      · exact .inl a
      · exact .inr (.inl b)
      · exact .inr (.inr (.inl c))
    · exact .inr (.inr (.inr (.inl (SumcheckSegment.detected fieldChallenges _ _ _ _ r
        (mem_piFinset.mp mr) eq pass))))
  · exact .inr (.inr (.inr (.inr hit)))

variable {seed s} (cert : Certificate seed s)

def Hit (o : Openings) : Prop :=
  let v := rows seed s cert.prover cert.pre.1.1 o
  fieldHit seed s cert.prover cert.pre.1.1 o ∨
    cert.pre.1.2 ∈ sigmaBad v.1 v.2 1 C ∨
    cert.pre.2.2 ∈ alphaBad v.1 v.2 1 C cert.pre.1.2 cert.pre.2.1 (coeff cert)

set_option maxRecDepth 3000 in
theorem detected (mem : (cert.pre.1,cert.pre.2.1,cert.pre.2.2,cert.c.val) ∈ paths)
    (wrong : ¬Good seed s (candidate cert)) : Hit cert (candidate cert) := by
  rw [path_set] at mem
  simp only [stepTuples,mem_product] at mem
  by_cases good : exactRows (values cert).1 (values cert).2
  · exact .inl (field_detected seed s _ _ _ mem.1.1 cert.first.1 good wrong)
  · exact .inr (bad_challenge cert mem.1.2 mem.2.2.1 good)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint
