import ProtogaLattice.Proofs.History.Checkpoint.Replay.Prefix.Projection
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Prefix.Opening

/-! # Comparing adaptive saved openings across two completions of one logged prefix -/

namespace ProtogaLattice.Exec.IVC.CheckpointAdaptiveRow
open LaneCost Protocols.IVC Math AdaptiveFoldGame CheckpointPrefixProjection CheckpointFullOutput
  CheckpointPermutation CheckpointBlockLeaf CheckpointRoundCausal Finset Fintype Matrix
open CheckpointFinalBlock (finalInput absorbProgram beforeF)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed

def differenceBytes (left right : Option k.lane.types.RunningWitness) :=
  match left, right with
  | some W, some V => seedBits (RqC.encodeVec (fun j => W j - V j))
  | _, _ => []

def opens (cm : Fin 17 → RqC Q 64) (radius : ℕ) (W : k.lane.types.RunningWitness) : Prop :=
  k.lane.key *ᵥ W = cm ∧ (negaNorm Q 64).vecNorm (fun j => RqC.toRq (W j)) ≤ radius

theorem saved_opening (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (w : k.lane.types.FreshWitness) (opened : f.Extracted (k.app.relation seed) (.inl (W,w))) :
    opens k f.running.cm 16384 W := by
  have rel := (laneDecide_iff k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs k.lane.key
    (v1LaneGamma f.folds) f.running W).mp opened.1
  have bound : v1LaneGamma f.folds ≤ 16384 := by
    unfold v1LaneGamma
    rw [Params.v1_bounds.2.2.2.1]
    omega
  refine ⟨?_, rel.2.1.trans bound⟩
  have check := opened.1
  change laneDecide _ _ _ _ _ _ _ _ = true at check
  simp only [laneDecide,withTab,Bool.and_eq_true,decide_eq_true_eq] at check
  exact check.1.1

theorem different (cm : Fin 17 → RqC Q 64) (radius : ℕ) (room : radius + radius ≤ Params.v1.chainMSIS)
    (W V : k.lane.types.RunningWitness) (left : opens k cm radius W) (right : opens k cm radius V) (ne : W ≠ V) :
    keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (differenceBytes k (some W) (some V)) := by
  apply CheckpointPrefixOpening.difference k W V radius radius left.2 right.2 room _ ne
  funext i
  rw [← RqC.toRq_commit,← RqC.toRq_commit,RqC.commit_eq_mulVec,RqC.commit_eq_mulVec,left.1,right.1]

def passes (inp : Input k.lane.types) (early : Challenges) (cm : Fin 17 → RqC Q 64) (radius : ℕ)
    (q : Equiv.Perm Block) (chosen : Option k.lane.types.RunningWitness) : Prop :=
  ∃ W, chosen = some W ∧ opens k cm radius W ∧ verifierRow k inp W q ∧
    ∃ a c, residual k inp early W a c ≠ 0

noncomputable def flag (P : Prop) : ℝ := if P then 1 else 0

theorem adaptive_bound (inp : Input k.lane.types) (key : inp.key = k.lane.scheme.key)
    (h : Hist Block) (p : Completion h) (cm : Fin 17 → RqC Q 64) (radius : ℕ)
    (short : radius + radius ≤ Params.v1.chainMSIS)
    (pick : Completion h → Option k.lane.types.RunningWitness) :
    let f := embeddedFile k inp
    let early := ch k.app seed (leafOracle k.app seed p.val) f
    let x := finalInput k.app seed f p.val
    let pass (q : Completion h) := passes k inp early cm radius q.val (pick q)
    let chance := 𝔼 q : Completion h, flag (pass q)
    (∀ e ∈ (absorbProgram (tag k.app seed) (beforeF k.app seed f) (RqC.encodeVec inp.proof.F)).trace p.val, e ∈ h) →
    x ∉ h.map Prod.fst → h.length < Q^16 →
    chance^2 ≤ chance * (2*((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-h.length : ℕ))) +
      𝔼 q : Completion h, 𝔼 s : Completion h,
        flag (keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (differenceBytes k (pick q) (pick s))) := by
  intro f early x pass chance logged fresh room
  let B : ℝ := 2*((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-h.length : ℕ))
  let win (q s : Completion h) :=
    flag (keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (differenceBytes k (pick q) (pick s)))
  have conditional (q : Completion h) : flag (pass q) * chance ≤ flag (pass q) * B + 𝔼 s, win q s := by
    by_cases yes : pass q
    · obtain ⟨W,choose,opening,_,a,c,bad⟩ := yes
      have bound := logged_row_bound k inp W key h p a c logged fresh room bad
      have each (s : Completion h) : flag (pass s) ≤ flag (verifierRow k inp W s.val) + win q s := by
        by_cases success : pass s
        · have succeeded := success
          obtain ⟨V,read,op,row,_⟩ := succeeded
          by_cases same : W = V
          · subst V
            simp only [flag,success,row,ite_true]
            unfold win flag
            split <;> norm_num
          · have found := different k cm radius short W V opening op same
            simp only [win,choose,read,flag,success,found,ite_true]
            split <;> norm_num
        · simp only [flag,success,ite_false,win]
          split <;> split <;> norm_num
      have good : pass q := ⟨W,choose,opening,by assumption,a,c,bad⟩
      simp only [flag,good,ite_true,one_mul]
      exact (expect_le_expect (fun s _ => each s)).trans
        ((expect_add_distrib _ _ _).le.trans (add_le_add bound le_rfl))
    · simp only [flag,yes,ite_false,zero_mul,zero_add]
      apply expect_nonneg
      intro s _
      unfold win flag
      split <;> norm_num
  have av := expect_le_expect (fun q (_ : q ∈ (univ : Finset (Completion h))) => conditional q)
  rw [expect_add_distrib, ← expect_mul univ (fun q => flag (pass q)) chance,
    ← expect_mul univ (fun q => flag (pass q)) B] at av
  rw [pow_two]
  exact av

end ProtogaLattice.Exec.IVC.CheckpointAdaptiveRow
