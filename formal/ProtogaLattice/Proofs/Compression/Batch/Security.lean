import ProtogaLattice.Proofs.Compression.Batch.Boundaries
import ProtogaLattice.Proofs.Compression.Batch.Commitments
import ProtogaLattice.Proofs.Compression.Batch.Probability

/-! # Joint false-acceptance and extraction error for the registered batch verifier -/

namespace ProtogaLattice.RoK.Batch.Profile

open Exec.IVC.Lane Gates Finset
open scoped Classical BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

set_option maxRecDepth 4096
attribute [local irreducible] Check readTables solution decode verify

noncomputable section

variable {e k : ℕ} (P : Profile e k)

abbrev Query (k : ℕ) := Serialized (Row k)
abbrev Prover (k : ℕ) := Producer (Row k)
abbrev Output (k : ℕ) := Attempt (Row k)
abbrev Request (k : ℕ) := Fin k → CompressedPrefix.Statement
abbrev Oracle (k : ℕ) := Query k → Coins

variable (enc : Encoding P.Paths P.Index)

def Verify (M : Key) (O : Oracle k) (s : Request k) (out : Output k) : Prop :=
  s = P.statement (decode enc out.1).statement ∧
    verify enc P.pre P.equations M out.1 (O out.1) out.2

def Invalid (s : Request k) : Prop :=
  ∃ c, let S := (v1Runs P.h8 ScheduledFile.pinnedSeed P.app P.spans c).scheme
       ¬∃ ws, ws.length = (s c).steps ∧ S.ValidRun (s c).z0 ws ∧
         ws.foldl S.step (s c).z0 = (s c).zn

def recovered (A : Prover k) (M : Key) (O : Oracle k) {m : ℕ} (T : Fin m → Coins) : Tables k :=
  readTables A (M,O) T

def Extracts (A : Prover k) (M : Key) (O : Oracle k) {m : ℕ} (T : Fin m → Coins) : Prop :=
  P.Readback enc M O (A (M,O)) (recovered A M O T)

theorem binds (A : Prover k) (M : Key) (O : Oracle k) (s : Request k)
    {m : ℕ} (T : Fin m → Coins) (ok : P.Verify enc M O s (A (M,O))) (good : P.Extracts enc A M O T) :
    ¬P.Invalid s := by
  rw [ok.1]
  rintro ⟨c,bad⟩
  exact bad (P.history _ _ good.1 c)

theorem extraction (A : Prover k) (plan : ReplayPlan) (adm : Admitted A plan.cap)
    {δ : ℝ} (hard : MatrixMSIS solverBudget δ) :
    (𝔼 M, 𝔼 O, 𝔼 T : Fin plan.attempts → Coins,
      if accepted enc P.pre P.equations A (M,O) ∧ ¬P.Extracts enc A M O T then (1:ℝ) else 0)
      ≤ plan.rate + δ :=
  extraction_loss enc P.pre P.equations A plan (row_bound P.lanes.2) P.degree adm hard
    (fun ω W => P.Readback enc ω.1 ω.2 (A ω) W)
    (fun ω W => P.readback W enc ω.1 ω.2 (A ω))

theorem false_bound (A : Prover k) (plan : ReplayPlan) (adm : Admitted A plan.cap)
    (s : SampleSpace (Row k) → Request k) {δ : ℝ} (hard : MatrixMSIS solverBudget δ) :
    (𝔼 M, 𝔼 O, if P.Verify enc M O (s (M,O)) (A (M,O)) ∧ P.Invalid (s (M,O))
      then (1:ℝ) else 0) ≤ plan.rate + δ := by
  refine le_trans ?_ (P.extraction enc A plan adm hard)
  refine expect_le_expect fun M _ => expect_le_expect fun O _ => ?_
  refine le_trans (Fintype.expect_const (ι := Fin plan.attempts → Coins) _).symm.le ?_
  refine expect_le_expect fun T _ => ?_
  split_ifs with bad missed
  · exact le_rfl
  · exact False.elim (missed ⟨bad.1.2,fun good => P.binds enc A M O _ T bad.1 good bad.2⟩)
  · norm_num
  · exact le_rfl

def success {Tape : Type} [Fintype Tape] (A : Tape → Prover k)
    (s : Tape → SampleSpace (Row k) → Request k) : ℝ :=
  𝔼 r, 𝔼 M, 𝔼 O, if P.Verify enc M O (s r (M,O)) (A r (M,O)) ∧ P.Invalid (s r (M,O))
    then (1:ℝ) else 0

theorem bound {Tape : Type} [Fintype Tape] [Nonempty Tape] (A : Tape → Prover k)
    (adm : ∀ r, Admitted (A r) circuitBudget)
    (s : Tape → SampleSpace (Row k) → Request k) {δ : ℝ} (hard : MatrixMSIS solverBudget δ) :
    P.success enc A s ≤ replayError + δ :=
  (expect_le_expect (g := fun _ => replayError + δ)
    (fun r _ => P.false_bound enc (A r) regular (adm r) (s r) hard)).trans_eq (Fintype.expect_const _)

end

end ProtogaLattice.RoK.Batch.Profile
