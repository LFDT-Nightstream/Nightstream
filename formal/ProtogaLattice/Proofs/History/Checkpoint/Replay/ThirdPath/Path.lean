import ProtogaLattice.Proofs.History.Submission.ChosenFile

/-! # A third interactive path for commitment openings recovered by replay -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile

open Math Relations Protocols Protocols.IVC InteractiveGame HistoryFoldCollision HistoryFoldFork Finset
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
local notation "R" => NegaQ Q 64
local notation "C" => Params.nega64ChallengeSet.C

set_option maxRecDepth 6000

variable (a : Application) (seed : List UInt8) (f : File a seed)

abbrev Leaf := R × RingVector

def Bounded (leaf : Leaf) : Prop :=
  leaf.1 ∈ C ∧ ((a.lane seed).key.map RqC.toRq) *ᵥ leaf.2 =
    (fun i => RqC.toRq (f.running.cm i)) + leaf.1 • (fun i => RqC.toRq (f.fresh.1 i)) ∧
    (negaNorm Q 64).vecNorm leaf.2 ≤ 16384

theorem gamma_bound (depth : Nat) : v1LaneGamma (depth+1) ≤ 16384 := by
  change 8192 + (64 - (depth+1)) * 128 ≤ 16384
  omega

theorem fork_bounded (xs : Words) (w : (a.lane seed).types.RunningWitness)
    (opened : (a.relation seed).running (f.folds+1) (forkOutput a seed f xs) w) :
    Bounded a seed f (RqC.toRq (challengeOfDraw xs),fun j => RqC.toRq (w j)) := by
  let X := a.lane seed
  refine ⟨?_,fork_equation a seed f xs w opened,?_⟩
  · rw [Params.nega64ChallengeSet_C]
    exact toRq_challengeOfDraw_mem (by decide) _
  · exact ((laneDecide_iff X.lay X.idx X.bits X.dk.cs X.key _ _ _).mp opened).2.1.trans (gamma_bound _)

attribute [local irreducible] Params.nega64ChallengeSet paths fieldChallenges stackPaths in
theorem path_bounded (pr : Strategy) (y : Path) (inside : y ∈ paths)
    (accept : foldChecks seed ⟨a,f.folds,f.running,f.fresh⟩ pr y) :
    Bounded a seed f (y.2.2.2,stepOut1 pr y) := by
  obtain ⟨eqn,small⟩ := accept.isAffOpening
  simp only [paths_eq,stepTuples,mem_product] at inside
  refine ⟨inside.2.2.2,?_,small.trans (gamma_bound _)⟩
  simpa only [Fin.sum_univ_one,Fin.cons_zero,Fin.cons_succ,toLaneAcc] using eqn

noncomputable def thirdAnswer (l r h : Leaf) : Opening (2^19) := by
  classical
  let d := (l.1-r.1) • h.2 + (r.1-h.1) • l.2 + (h.1-l.1) • r.2
  exact if d = 0 then asOpening (interpolate l.1 r.1 l.2 r.2) else .inr (fun j => RqC.ofRq (d j))

open Classical in
noncomputable def missRate (l r : Leaf) (pr : Strategy) : ℚ :=
  ((paths.filter (fun y => foldChecks seed ⟨a,f.folds,f.running,f.fresh⟩ pr y ∧
    ¬ f.Extracted (a.relation seed) (thirdAnswer l r (y.2.2.2,stepOut1 pr y)))).card : ℚ) / paths.card

attribute [local irreducible] paths Params.nega64ChallengeSet in
set_option maxRecDepth 4000 in
theorem third_loss (l r : Leaf) (left : Bounded a seed f l) (right : Bounded a seed f r)
    (distinct : l.1 ≠ r.1) (cap : f.folds < 64) (pr : Strategy) :
    missRate a seed f l r pr ≤ 3/(5^64) + 236/(Q : ℚ)^2 := by
  classical
  let uv := interpolate l.1 r.1 l.2 r.2
  have unit := Params.nega64ChallengeSet.isUnit_sub _ left.1 _ right.1 distinct
  obtain ⟨open0,open1⟩ := interpolate_open _ unit left.2.1 right.2.1
  let misses := paths.filter (fun y => foldChecks seed ⟨a,f.folds,f.running,f.fresh⟩ pr y ∧
    ¬ f.Extracted (a.relation seed) (thirdAnswer l r (y.2.2.2,stepOut1 pr y)))
  have missed {y : Path} (hy : y ∈ misses) :
      ¬ f.Extracted (a.relation seed) (asOpening uv) ∧ foldChecks seed ⟨a,f.folds,f.running,f.fresh⟩ pr y ∧
      OnLine pr (Fin.cons uv.1 (fun _ : Fin 1 => uv.2)) y := by
    obtain ⟨inside,accepted,bad⟩ := mem_filter.mp hy
    have third := path_bounded a seed f pr y inside accepted
    let z := y.2.2.2
    let w := stepOut1 pr y
    let d := (l.1-r.1) • w + (r.1-z) • l.2 + (z-l.1) • r.2
    by_cases zero : d = 0
    · have on := (on_line l.1 r.1 z l.2 r.2 w unit).mp zero
      change ¬ f.Extracted _ (if d = 0 then asOpening uv else _) at bad
      simp only [zero, ↓reduceIte] at bad
      exact ⟨bad,accepted,on⟩
    · have br := (three_openings Params.nega64ChallengeSet ((a.lane seed).key.map RqC.toRq) 16384
        left.1 right.1 third.1 left.2.1 right.2.1 third.2.1 left.2.2 right.2.2 third.2.2).resolve_left zero
      apply False.elim (bad ?_)
      change f.Extracted _ (if d = 0 then _ else _)
      simp only [zero, ↓reduceIte]
      change IsMSISSolution _ _ Params.v1.chainMSIS (fun j => RqC.toRq (RqC.ofRq (d j)))
      simp only [RqC.toRq_ofRq]
      exact ⟨br.1,br.2.1,br.2.2.trans radius⟩
  rcases equations_or_sparse a seed f uv cap open0 open1 pr with good | sparse
  · have empty : misses = ∅ := eq_empty_iff_forall_notMem.mpr (fun _ hy => (missed hy).1 good)
    change (misses.card : ℚ) / _ ≤ _
    rw [empty,card_empty,Nat.cast_zero,zero_div]
    positivity
  · apply le_trans _ sparse
    apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
    apply Nat.cast_le.mpr
    apply card_le_card
    intro y hy
    exact mem_filter.mpr ⟨(mem_filter.mp hy).1,(missed hy).2⟩

open OracleComp OracleSpec HistoryCheckpointGame
open scoped ENNReal
attribute [local instance] measure
attribute [local irreducible] Params.nega64ChallengeSet paths wordEquiv

noncomputable def thirdReady (k : ℕ) (out : Option (Trace a seed k × Trace a seed k)) : Prop :=
  ∃ t u f g l r, out = some (t,u) ∧ readLeaf a seed k t = some (f,l) ∧ readLeaf a seed k u = some (g,r) ∧
    ((f.running ≠ g.running ∧ (a.lane seed).xof.digest f.running = (a.lane seed).xof.digest g.running) ∨
      ∀ pr, missRate a seed f l r pr ≤ 3/(5^64) + 236/(Q : ℚ)^2)

theorem third_ready_of_fork (k : ℕ) (driver : OracleComp Spec (Option (Report a seed k)))
    {t u : Trace a seed k} (ok : some (t,u) ∈ support (experiment a seed k driver)) :
    thirdReady a seed k (some (t,u)) := by
  obtain ⟨slot,f,g,w,v,prior,b,i,j,ret,ret',pr,pr',block,idx,idx',same,diff,cap,first,second⟩ :=
    aligned a seed k driver ok
  let xs := wordEquiv (.inl (b,i))
  let ys := wordEquiv (.inl (b,j))
  let l : Leaf := (RqC.toRq (challengeOfDraw xs),fun m => RqC.toRq (w m))
  let r : Leaf := (RqC.toRq (challengeOfDraw ys),fun m => RqC.toRq (v m))
  refine ⟨t,u,f,g,l,r,rfl,by simp [readLeaf,ret,pr,block,idx,l,xs],
    by simp [readLeaf,ret',pr',block,idx',r,ys],?_⟩
  obtain ⟨digest,fresh⟩ := checkpoint_commitments a seed f g same
  by_cases equal : f.running = g.running
  · right
    have left := fork_bounded a seed f xs w first
    have right := fork_bounded a seed g ys v second
    change Bounded a seed g r at right
    unfold Bounded at right
    rw [← equal,← fresh] at right
    exact third_loss a seed f l r left right (different_blocks diff) cap
  · exact Or.inl ⟨equal,digest⟩

theorem third_reduction (k : ℕ) (submit : OracleComp Source (Option (Submission a seed))) :
    let driver := run a seed k submit
    let p := mass a seed k driver
    p * (p / (k+1 : ℕ) - ((5^64 : ℕ) : ℝ≥0∞)⁻¹) ≤
      Pr{let out ← experiment a seed k driver}[thirdReady a seed k out] := by
  intro driver p
  refine (fork_rate a seed k driver).trans (prEvent_mono_of_support _ _ _ ?_)
  rintro (_ | ⟨t,u⟩) ok retained
  · contradiction
  exact third_ready_of_fork a seed k driver ok

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile
