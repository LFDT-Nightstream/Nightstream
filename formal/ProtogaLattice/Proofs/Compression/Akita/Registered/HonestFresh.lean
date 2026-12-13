import ProtogaLattice.Implementation.IVC.Verifier.Final
import ProtogaLattice.Proofs.Compression.Game.ReachSumcheck

/-! # Honest fresh sum-checks on the witnesses in the shared table -/

namespace ProtogaLattice.Exec.IVC.Lane.CompressSetup

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Verifier ProtogaLattice.Compression.Lib ProtogaLattice.Exec.Compress
  ProtogaLattice.Exec.Compress.Lane

variable {δ : ℝ}

theorem reach_allOf {α : Type} {n : ℕ} (pos : 0 ≤ δ) :
    ∀ (k : ℕ) (g : Fin k → Game (Option α)) (P : Fin k → α → Prop),
      (∀ c, Reach δ (g c) (fun r => ∃ a, r = some a ∧ P c a) n 0) →
      Reach δ (allOf k g) (fun r => ∃ f, r = some f ∧ ∀ c, P c (f c)) (k*n) 0
  | 0, _, _, _ => ⟨Fin.elim0,rfl,fun c => c.elim0⟩
  | k+1, g, P, each => by
    rw [allOf,Nat.succ_mul,Nat.add_comm (k*n) n]
    refine (each 0).bind (m:=k*n) (l:=0) pos _ ?_
    rintro _ ⟨a,rfl,first⟩
    refine (reach_allOf pos k (fun c => g c.succ) (fun c => P c.succ)
      (fun c => each c.succ)).bind (m:=0) (l:=0) pos _ ?_
    rintro _ ⟨f,rfl,rest⟩
    refine ⟨Fin.cons (α:=fun _ => α) a f,rfl,?_⟩
    intro c
    exact Fin.cases first (fun j => rest j) c

theorem reach_freshGame {E σ : Type} [Field E] [Fintype E] [DecidableEq E]
    {n d : ℕ} (H F : ℕ → E) (tables : (Fin n → E) → σ → ℕ → E)
    (comb : E → MvPolynomial σ E) (pos : 0 ≤ δ)
    (degree : ∀ γ, (comb γ).totalDegree ≤ d)
    (start : ∀ α γ, combTruth n (tables α) (comb γ) [] = 0) :
    Reach δ (freshGame n d H F tables comb)
      (fun r => ∃ a, r = some a ∧ a.2.2.1.length = n ∧
        a.2.2.2 = combTruth n (tables a.1) (comb a.2.1) a.2.2.1) (n+2) 0 := by
  unfold freshGame
  apply Reach.draw
  intro α
  apply Reach.draw
  intro γ
  have honest := Reach.sumcheck_complete δ (combRound_truth n d (tables α) _ (degree γ)) n []
    (Nat.zero_add n)
  rw [start] at honest
  refine honest.bind (m:=0) (l:=0) pos _ ?_
  rintro _ ⟨p,rfl,len⟩
  exact ⟨(α,γ,p,_),rfl,len,rfl⟩

variable {q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t k : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
    {X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} (S : CompressSetup X)

omit [Fact (NonSquare q r)] in
theorem honest_fresh_slice (runs : Runs X) (wr wf : (c : Fin k) → Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀))
    (W : ℕ → ZMod q)
    (fits : ∀ i, 2 ^ ℓ₀ * 2 ^ ℓ₁ ≤ 2 ^ ((S.layout (stepsOf runs)).witness i).vars)
    (holds : ∀ i, ∀ y < 2 ^ ((S.layout (stepsOf runs)).witness i).vars,
      W (((S.layout (stepsOf runs)).witness i).offset + y) =
        witnessCell (claimWit wr wf (claimAt (stepsOf runs) i)) y)
    (c : Fin k) :
    S.freshSlice (stepsOf runs) W c = fun j => RqC.toRq (wf c j) := by
  funext j
  apply (Nega.cf (ZMod q) (2 ^ ℓ₀)).injective
  rw [freshSlice,sliceWitness,LinearEquiv.apply_symm_apply]
  funext h
  let i := claimIndex (stepsOf runs) (c,false) (mem_fresh _ c)
  have cell : 2^ℓ₀ * j.val + h.val < 2^((S.layout (stepsOf runs)).witness i).vars := by
    refine lt_of_lt_of_le ?_ (fits i)
    have bound := Nat.mul_le_mul_left (2^ℓ₀) (show j.val + 1 ≤ 2^ℓ₁ from j.isLt)
    rw [Nat.mul_succ] at bound
    exact lt_of_lt_of_le (Nat.add_lt_add_left h.isLt _) bound
  rw [holds _ _ cell,claimAt_claimIndex,witnessCell_block _ _ h.isLt,claimWit,cells,dite_eq_left h.isLt]

theorem reach_fresh_runs (runs : Runs X) (wr wf : (c : Fin k) → Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀))
    (W : ℕ → ZMod q) (fresh : ∀ c, FreshOK (X c) (runs c).fresh (wf c))
    (fits : ∀ i, 2 ^ ℓ₀ * 2 ^ ℓ₁ ≤ 2 ^ ((S.layout (stepsOf runs)).witness i).vars)
    (holds : ∀ i, ∀ y < 2 ^ ((S.layout (stepsOf runs)).witness i).vars,
      W (((S.layout (stepsOf runs)).witness i).offset + y) =
        witnessCell (claimWit wr wf (claimAt (stepsOf runs) i)) y)
    (hb : ∀ c, 1 ≤ (X c).b)
    (pos : 0 ≤ δ) :
    Reach δ (allOf k (S.freshRun runs W))
      (fun res => ∃ f, res = some f ∧ ∀ c, (f c).2.2.1.length = ℓ₀ + ℓ₁ ∧
        (f c).2.2.2 = combTruth (ℓ₀ + ℓ₁)
          (freshTablesOf runs c (fun j => RqC.toRq (wf c j)) (f c).1)
          (freshComb (X c).dk.cs.toSpec (X c).b (f c).2.1) (f c).2.2.1)
      (k*(ℓ₀+ℓ₁+2)) 0 := by
  refine reach_allOf pos k (S.freshRun runs W) (fun c a => a.2.2.1.length = ℓ₀ + ℓ₁ ∧
    a.2.2.2 = combTruth (ℓ₀ + ℓ₁) (freshTablesOf runs c (fun j => RqC.toRq (wf c j)) a.1)
      (freshComb (X c).dk.cs.toSpec (X c).b a.2.1) a.2.2.1) ?_
  intro c
  rw [freshRun,S.honest_fresh_slice runs wr wf W fits holds c]
  refine reach_freshGame _ _ _ _ pos (totalDegree_freshComb_le _ _) ?_
  intro α γ
  obtain ⟨_,norm,sat⟩ := freshOK_spec (fresh c)
  obtain ⟨hNC,hCCS⟩ := fresh_zero (E := Fq2 q r) (X c).dk.cs.toSpec (X c).dk.cs.pubSet
    ((X c).dk.cs.pubVals (runs c).fresh.2) (layOf X c) (hb c) _ norm sat
  rw [freshTruth_start, mle_congr (List.ofFn α) fun i lt =>
      hNC i (by rwa [List.length_ofFn] at lt),
    mle_congr (List.ofFn α) fun i lt => hCCS i (by rwa [List.length_ofFn] at lt), mle_const,
    mul_zero, add_zero]

end ProtogaLattice.Exec.IVC.Lane.CompressSetup
