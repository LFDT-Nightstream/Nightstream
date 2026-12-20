import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.DeadlineChance

/-! # A fixed tape and a hard deadline for a successful adaptive producer -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Deadline
open Protocols.IVC Producer Kind14History CheckpointChosenApplication CheckpointChosenTape
open scoped Classical BigOperators
local notation "fixed" => CheckpointDeployedWorld.world
set_option maxRecDepth 4096

noncomputable def win (z : Seed) (d : Raw) : ℝ :=
  if falseFile (List.ofFn z) (d.run fixed) then 1 else 0

variable {p : MachineProfile} {bits : ℕ → ℕ} {A : Run bits} {q : ℕ}

theorem rate (A : Run bits) (q : ℕ) :
    (𝔼 r : Tape bits, 𝔼 z : Seed, win z (original A q z r)) =
      (evidenceChance 32 (Producer.execute A q fixed) falseFile : ℝ) :=
  by
    rw [average]
    simp only [mass,win,original_eq]
    rfl

attribute [local irreducible] density evidenceChance falseFile Producer.execute

theorem deadline (adm : TabulatedControl.Admits p bits A) (q T : ℕ) :
    ∃ (D : Device) (r : Fin D.width → Bool),
      D.bill + p.time.eval 256 ≤ cost p q + T ∧ D.replies = widths bits q 256 ∧
      (evidenceChance 32 (Producer.execute A q fixed) falseFile : ℝ) ≤
        density D r win + p.time.eval 256 / (T+1:ℝ) := by
  obtain ⟨tape,C,size⟩ := adm
  obtain ⟨r,bound⟩ := choose_tape C tape q T win (by
    intro z d
    unfold win
    split <;> simp)
  rw [rate] at bound
  exact ⟨_,r,bill C tape size q T,rfl,bound⟩

theorem half (adm : TabulatedControl.Admits p bits A)
    (success : 1/2 ≤ evidenceChance 32 (Producer.execute A q fixed) falseFile) :
    ∃ (D : Device) (r : Fin D.width → Bool), D.bill ≤ 4 * cost p q ∧
      D.replies = widths bits q 256 ∧ 1/4 < density D r win := by
  obtain ⟨D,r,price,shape,hit⟩ := deadline adm q (4 * p.time.eval 256)
  have low : p.time.eval 256 ≤ cost p q := by unfold cost Kind14Work.price; omega
  refine ⟨D,r,by omega,shape,?_⟩
  have loss : (↑(p.time.eval 256) : ℝ) / (↑(4 * p.time.eval 256 : ℕ) + 1 : ℝ) < 1/4 := by
    rw [div_lt_iff₀ (by positivity)]
    push_cast
    linarith
  have ok : (1:ℝ)/2 ≤ evidenceChance 32 (Producer.execute A q fixed) falseFile := by have h := (Rat.cast_le (K := ℝ)).mpr success; push_cast at h; exact h
  linarith only [ok.trans hit,loss]

theorem transfer (W : ℕ)
    (hard : ∀ D : Device, D.bill < 4 * W → ∀ r, density D r win ≤ 1/4) :
    (W : ℕ∞) ≤ Producer.minimum (1/2) := by
  apply le_iInf
  rintro ⟨w,p,b,A,q,fit,adm,hit⟩
  obtain ⟨D,r,cost,_,success⟩ := half adm hit
  suffices W ≤ w by exact_mod_cast this
  by_contra! lt
  exact success.not_ge (hard D (by omega) r)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Deadline
