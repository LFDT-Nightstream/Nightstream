import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Fixed
import tests.Meta.AxiomAudit

set_option autoImplicit false
set_option maxRecDepth 3000

namespace ProtogaLattice.Akita.K30.Line

open Exec Exec.IVC Exec.IVC.InteractiveGame Math Relations Protocols Protocols.IVC RoK FoldSegment Finset
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "R" => NegaQ Q 64
local notation "C" => Params.nega64ChallengeSet.C

theorem path_set : paths = stepTuples (stackPaths fieldChallenges 6 25 3 ×ˢ C) C := rfl
#audit_axioms ProtogaLattice.Akita.K30.Line.path_set

attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet

variable (seed : List UInt8) (s : InteractiveGame.Statement seed) (pr : Strategy)
  (pre : Prefix) (o : Checkpoint.Openings)

noncomputable def multipliers (π : Checkpoint.Front) :=
  let X := s.1.lane seed
  let inst := toLaneAcc X.idx X.bits s.2.running
  laneMult (negaCoeffRep Q 64) (negaCtTwist E 64) X.idx Fq2.basis X.bits
    (inst.toLin Fq2.basis (negaRingTwist Q 64)) π.1.2.1 π.1.2.2.2 π.2

def trial (r : R) : Prop :=
  let X := s.1.lane seed
  let inst := toLaneAcc X.idx X.bits s.2.running
  let rt := negaRingTwist Q 64
  let π := pre.1.1
  let row := laneStackRow Fq2.basis rt (binEquiv 19) (X.lay.span.toLayout Q)
    (X.dk.cs.toSpec.priv X.dk.cs.pubSet) π.1.2.2.2 (multipliers seed s π)
  let inp := laneFoldInput inst (fun i => RqC.toRq (s.2.fresh.1 i)) (pr.rp 0) pre.1
  let back := pr.fold fun _ => pre.1
  let acc := hfoldVerifier inp pre.2.1 pre.2.2 (back.F pre.2.1) (back.G pre.2.1 pre.2.2) fun _ => r
  ∑ i : Fin 2, pow acc.β i * row i acc.u acc.x (o 0 + r • o 1) = acc.e

noncomputable def lastBad : Finset R :=
  let v := Checkpoint.rows seed s pr pre.1.1 o
  let back := pr.fold fun _ => pre.1
  (C).filter fun r => ¬ atAlpha v.1 v.2 pre.1.2 pre.2.1 (back.F pre.2.1) pre.2.2 ∧
    hfoldChecks 1 (back.G pre.2.1 pre.2.2) ∧ trial seed s pr pre o r

theorem last_bound : (lastBad seed s pr pre o).card ≤ 1 := by
  by_contra! two
  let S := lastBad seed s pr pre o
  obtain ⟨r,hr⟩ : S.Nonempty := card_pos.mp (lt_trans Nat.zero_lt_one two)
  have sub : S ⊆ C := filter_subset _ _
  have sep : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R :=
    fun a ha b hb ne => Checkpoint.separated a (sub ha) b (sub hb) ne
  obtain ⟨_,wrong,checks,_⟩ := mem_filter.mp hr
  let X := s.1.lane seed
  let inst := toLaneAcc X.idx X.bits s.2.running
  let rt := negaRingTwist Q 64
  let π := pre.1.1
  have hat := rowFold_identity_at sep two
    (totalDegree_laneStackRowPoly_le Fq2.basis rt (binEquiv 19) (X.lay.span.toLayout Q)
      (X.dk.cs.toSpec.priv X.dk.cs.pubSet) π.1.2.2.2 (multipliers seed s π))
    (inp := laneFoldInput inst (fun i => RqC.toRq (s.2.fresh.1 i)) (pr.rp 0) pre.1)
    (δ := pre.2.1) (α := pre.2.2) (F := (pr.fold fun _ => pre.1).F pre.2.1)
    checks (w0 := o 0) (w1 := o 1) fun c hc => by
      simp only [HAccEq, eval_homogenize_laneStackRowPoly]
      exact (mem_filter.mp hc).2.2.2
  simp only [eval_laneStackRowPoly, eval_homogenize_laneStackRowPoly] at hat
  exact wrong hat

#audit_axioms ProtogaLattice.Akita.K30.Line.last_bound

def Hit (y : Path) (o : Checkpoint.Openings) : Prop :=
  let v := Checkpoint.rows seed s pr y.1.1 o
  Checkpoint.fieldHit seed s pr y.1.1 o ∨
    y.1.2 ∈ sigmaBad v.1 v.2 1 C ∨
    y.2.2.1 ∈ alphaBad v.1 v.2 1 C y.1.2 y.2.1 ((pr.fold fun _ => y.1).F y.2.1) ∨
    y.2.2.2 ∈ lastBad seed s pr (y.1,y.2.1,y.2.2.1) o

theorem detected (y : Path) (o : Checkpoint.Openings) (mem : y ∈ paths)
    (accepted : InteractiveGame.accepts seed s pr y) (line : OnLine pr o y)
    (wrong : ¬ Checkpoint.Good seed s o) : Hit seed s pr y o := by
  rw [path_set] at mem
  simp only [stepTuples,mem_product] at mem
  let v := Checkpoint.rows seed s pr y.1.1 o
  let back := pr.fold fun _ => y.1
  by_cases good : exactRows v.1 v.2
  · exact .inl (Checkpoint.field_detected seed s pr y.1.1 o mem.1.1 accepted.2.1 good wrong)
  refine .inr ?_
  by_cases sigma : y.1.2 ∈ sigmaBad v.1 v.2 1 C
  · exact .inl sigma
  refine .inr ?_
  by_cases alpha : y.2.2.1 ∈ alphaBad v.1 v.2 1 C y.1.2 y.2.1 (back.F y.2.1)
  · exact .inl alpha
  have fail := persist_sigma _ _ _ _ mem.1.2 sigma good
  refine .inr (mem_filter.mpr ⟨mem.2.2.2,
    persist_alpha _ _ _ _ _ _ _ mem.2.2.1 alpha fail, accepted.2.2.1, ?_⟩)
  have eqn := accepted.2.2.2.2.2.2.2
  have output : ((pr.fold fun _ => y.1).out y.2.1 y.2.2.1 fun _ => y.2.2.2).w =
    o 0 + y.2.2.2 • o 1 := line
  rw [output] at eqn
  simp only [HAccEq, eval_homogenize_laneStackRowPoly] at eqn
  exact eqn

#audit_axioms ProtogaLattice.Akita.K30.Line.detected

end ProtogaLattice.Akita.K30.Line
