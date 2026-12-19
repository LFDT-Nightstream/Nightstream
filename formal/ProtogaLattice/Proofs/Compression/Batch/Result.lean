import ProtogaLattice.Proofs.Compression.Batch.Delivery
import ProtogaLattice.Proofs.Compression.Batch.LinkedTables

/-! # Knowledge of the original terminal openings and complete application histories -/

namespace ProtogaLattice.RoK.Batch.Profile

open Exec.IVC.Lane Gates Finset
open scoped Classical BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

noncomputable section

variable {e k : ℕ} (P : Profile e k) (enc : Encoding P.Paths P.Index)

def Recovered (s : Request k) (M : Key) (O : Oracle k) (out : Output k) (W : Tables k) : Prop :=
  let H := (decode enc out.1).statement
  s = P.statement H ∧ P.Readback enc M O out W ∧ P.TerminalOpen H W ∧
    P.RegisteredTables H W ∧
    ∀ c, let S := (v1Runs P.h8 ScheduledFile.pinnedSeed P.app P.spans c).scheme
         let ws := P.source s (P.project W) c
         ws.length = (s c).steps ∧ S.ValidRun (s c).z0 ws ∧ ws.foldl S.step (s c).z0 = (s c).zn

def Lost (A : Prover k) (s : Request k) (ω : SampleSpace (Row k)) {m : ℕ} (T : Fin m → Coins) :=
  P.Verify enc ω.1 ω.2 s (A ω) ∧
    ¬P.Recovered enc s ω.1 ω.2 (A ω) (readTables A ω T)

theorem recovery (A : Prover k) (s : Request k) (M : Key) (O : Oracle k)
    {m : ℕ} (T : Fin m → Coins) (ok : P.Verify enc M O s (A (M,O))) (good : P.Extracts enc A M O T) :
    P.Recovered enc s M O (A (M,O)) (readTables A (M,O) T) := by
  rw [ok.1]
  have opened := P.terminal_open _ _ good.1
  refine ⟨rfl,good,opened,P.registered_tables _ _ opened,?_⟩
  intro c
  simp only [P.source_eq]
  exact P.valid _ _ good.1 c

theorem lost_bound (A : Prover k) (plan : ReplayPlan) (adm : Admitted A plan.cap)
    (s : SampleSpace (Row k) → Request k) {δ : ℝ} (hard : MatrixMSIS solverBudget δ) :
    (𝔼 M, 𝔼 O, 𝔼 T : Fin plan.attempts → Coins,
      if P.Lost enc A (s (M,O)) (M,O) T then (1:ℝ) else 0) ≤ plan.rate + δ := by
  refine le_trans ?_ (P.extraction enc A plan adm hard)
  refine expect_le_expect fun M _ => expect_le_expect fun O _ => expect_le_expect fun T _ => ?_
  split_ifs with miss bad
  · exact le_rfl
  · exact False.elim (bad ⟨miss.1.2,fun good => miss.2 (P.recovery enc A _ M O T miss.1 good)⟩)
  · norm_num
  · exact le_rfl

theorem reject_noncanonical (M : Key) (O : Oracle k) (s : Request k) (out : Output k)
    (junk : ¬Canonical enc out.1) : ¬P.Verify enc M O s out :=
  fun ok => junk ok.2.1.1

theorem reject_response_bits (M : Key) (O : Oracle k) (s : Request k) (out : Output k)
    (bad : writeResponses (readResponses out.2) ≠ out.2) : ¬P.Verify enc M O s out :=
  fun ok => bad ok.2.1.2

theorem reject_mismatch (M : Key) (O : Oracle k) (s : Request k) (out : Output k) (c : Fin k)
    (mismatch : s c ≠ P.statement (decode enc out.1).statement c) :
    ¬P.Verify enc M O s out :=
  fun ok => mismatch (congrFun ok.1 c)

theorem reject_norm (M : Key) (O : Oracle k) (s : Request k) (out : Output k)
    (i : Fin 9) (j : Row k) (tooLarge : 2^14 < norm64.vecNorm (readResponses out.2 i j)) :
    ¬P.Verify enc M O s out :=
  fun ok => (not_le.mpr tooLarge) (((ok.2.2.2 i).1 j).1)

end
end ProtogaLattice.RoK.Batch.Profile
