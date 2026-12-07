import ProtogaLattice.Proofs.History.Checkpoint.Replay.Cost

/-! # Opening or digest collision for the original replayed fold file -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile

open HistoryFoldFork HistoryCheckpointGame Protocols.IVC InteractiveGame
open Finset Fintype OracleComp
open scoped BigOperators ENNReal
attribute [local instance] Circuit.fact_nonSquare_v1 measure
attribute [local irreducible] paths
set_option maxRecDepth 5000

variable (a : Application) (seed : List UInt8) (k : ℕ)

abbrev Result := Opening (2^19) ⊕ (File a seed × File a seed)

def ValidFor (f : File a seed) : Option (Result a seed) → Prop
  | none => False
  | some (.inl opening) => f.Extracted (a.relation seed) opening
  | some (.inr (g,h)) => f = g ∧ g.running ≠ h.running ∧ (a.lane seed).xof.digest g.running = (a.lane seed).xof.digest h.running

abbrev Plan := File a seed → Strategy

noncomputable def conclude (plan : Plan a seed) (slack n : ℕ) (t u : Trace a seed k)
    (bits : Retry.Tape (Retry.Bits slack) n) : Option (Result a seed) := by
  classical
  exact do
    let (f,l) ← readLeaf a seed k t
    let (g,r) ← readLeaf a seed k u
    if f.running ≠ g.running ∧ (a.lane seed).xof.digest f.running = (a.lane seed).xof.digest g.running then
      return .inr (f,g)
    let pr := plan f
    let b ← (Retry.search (Retry.acceptsPath a seed f pr ∘ Retry.draw slack) n bits).1
    let y := (Retry.draw slack b).val
    return .inl (thirdAnswer l r (y.2.2.2,Protocols.stepOut1 pr y))

open Classical in
noncomputable def risk (plan : Plan a seed) (slack n : ℕ) (f : File a seed) (t u : Trace a seed k) : ℝ :=
  𝔼 bits, if ValidFor a seed f (conclude a seed k plan slack n t u bits) then 0 else 1

noncomputable def pathLoss (plan : Plan a seed) (slack n : ℕ) (f : File a seed) : ℝ :=
  let ρ := Retry.rejects (Retry.acceptsPath a seed f (plan f) ∘ Retry.draw slack)
  ρ^n + (3/(5^64) + 236/(Params.v1Modulus : ℝ)^2 + 1/2^slack) * Retry.calls ρ n

theorem conclude_loss (plan : Plan a seed) (slack n : ℕ) {t u : Trace a seed k} (ready : Retry.ready a seed k (some (t,u))) :
    ∃ f l, readLeaf a seed k t = some (f,l) ∧ risk a seed k plan slack n f t u ≤ pathLoss a seed plan slack n f := by
  classical
  obtain ⟨t',u',f,g,l,r,pair,left,right,good⟩ := ready
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj pair)
  refine ⟨f,l,left,?_⟩
  by_cases collision : f.running ≠ g.running ∧ (a.lane seed).xof.digest f.running = (a.lane seed).xof.digest g.running
  · have zero : risk a seed k plan slack n f t u = 0 := by simp [risk,conclude,left,right,collision,ValidFor]
    rw [zero]
    let ρ := Retry.rejects (Retry.acceptsPath a seed f (plan f) ∘ Retry.draw slack)
    have nonneg : 0 ≤ ρ := expect_nonneg fun _ _ => by split <;> norm_num
    exact add_nonneg (pow_nonneg nonneg _) (mul_nonneg (by positivity) (Retry.calls_nonneg nonneg _))
  · have bound := ((good.resolve_left collision) (plan f) slack n).1
    refine le_trans (le_of_eq ?_) bound
    unfold risk
    apply expect_congr rfl
    intro bits _
    simp only [conclude,left,right,Option.bind_eq_bind,Option.bind_some,collision,↓reduceIte]
    cases found : (Retry.search (Retry.acceptsPath a seed f (plan f) ∘ Retry.draw slack) n bits).1 with
    | none => simp [Retry.miss,ValidFor]
    | some b =>
      simp [Retry.miss,Retry.badPath,ValidFor]

theorem read_file {t : Trace a seed k} {f : File a seed} {l : Leaf}
    (read : readLeaf a seed k t = some (f,l)) :
    ∃ j w, t.1 = some (j,f,w) := by
  simp only [readLeaf,Option.bind_eq_bind,Option.bind_eq_some_iff,Prod.exists] at read
  obtain ⟨j,g,w,ret,_,_,_,_,_,_,_,eq⟩ := read
  cases (Prod.mk.inj (Option.some.inj eq)).1
  exact ⟨j,w,ret⟩

theorem original_answer (driver : OracleComp Spec (Option (Report a seed k))) (plan : Plan a seed)
    (slack n m : ℕ) (t : Trace a seed k) (seen : t ∈ support driver.withQueryLog)
    {j : Fin (k+1)} {f : File a seed} {w : W a seed} (first : t.1 = some (j,f,w)) {x y : Trace a seed k}
    (retained : some (x,y) ∈ support (retryLog a seed k driver t.2 m)) :
    x = t ∧ risk a seed k plan slack n f x y ≤ pathLoss a seed plan slack n f := by
  obtain ⟨rfl,ready⟩ := (observed_retries a seed k driver t seen m).2 x y retained
  obtain ⟨g,l,read,bound⟩ := conclude_loss a seed k plan slack n ready
  obtain ⟨j',w',report⟩ := read_file a seed k read
  have fg := (Prod.mk.inj (Prod.mk.inj (Option.some.inj (first.symm.trans report))).2).1
  exact ⟨rfl,fg ▸ bound⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile
