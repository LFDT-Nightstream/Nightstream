import tests.Research.CycloRefresh.Split
import tests.Research.CycloRefresh.PathWork

/-! # Two-refresh extraction loss with checkpoint, range and timeout costs -/

namespace ProtogaLattice.Research.CycloRefresh.Checkpoint
open ProtogaLattice.Params ProtogaLattice.Exec ProtogaLattice.Exec.IVC
open ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Compression.Game
open Nested Finset Classical
noncomputable section
set_option maxRecDepth 8000
set_option maxHeartbeats 1800000
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance] CheckpointOpening.finite

variable {k κ l z s r d : ℕ}
  {X : Fin k → LaneIVC v1Modulus 2 (2^6) (2^6) κ 6 l z s r d}
  (S : CompressSetup X) (c : Fin k) {queries : ℕ} {Cert Break : Type}
  (cp : CheckpointOpening S.game queries Cert Break)
  (p : Transcript 1 κ) (scale : R) (D : Finset R) (accept : Tape 1 → Prop)
  (tape : Tape 1 → cp.Tape)

def mass (event : Trial 1 D → Prop) : ℝ :=
  let Ω := Replay.trials D (Site 1)
  (#{w ∈ Ω | event w} : ℝ) / #Ω

def Marginal (bias : ℝ) : Prop :=
  ∀ event : cp.Tape → Prop, mass D (fun w => accept w.1 ∧ event (tape w.1)) ≤
    chance event + bias

theorem positive (pos : 0 < #D) : 0 < (#(Replay.trials D (Site 1)) : ℝ) := by
  obtain ⟨x, hx⟩ := card_pos.mp pos
  have nonempty : (Replay.trials D (Site 1)).Nonempty :=
    ⟨(fun _ => x, fun _ => x), mem_product.mpr ⟨Fintype.mem_piFinset.mpr (fun _ => hx),
      Fintype.mem_piFinset.mpr (fun _ => hx)⟩⟩
  exact_mod_cast card_pos.mpr nonempty

theorem raw_loss (inside : D ⊆ C) (pos : 0 < #D) (unit : IsUnit scale)
    (bound : Bound S c cp p scale D accept tape)
    {parent hard : Vec κ} (link : parentCm p parent hard)
    {ε bias : ℝ} (prem : S.Premises ε) (law : Marginal S cp D accept tape bias) :
    mass D (aborts S c cp p scale D accept tape parent hard) ≤
      47 / (#D : ℝ) + 48 * (queries * ε + chance cp.Miss + chance cp.Collision + bias) := by
  let Ω := Replay.trials D (Site 1)
  have den : (0 : ℝ) < #Ω := positive D pos
  have size : (0 : ℝ) < #D := by exact_mod_cast pos
  have single := (law (issue S cp)).trans (add_le_add (issue_loss S cp prem) (le_refl _))
  refine le_trans ?_ (add_le_add (le_refl _) (mul_le_mul_of_nonneg_left single (by norm_num)))
  let bad := #{w ∈ Ω | aborts S c cp p scale D accept tape parent hard w}
  let one := #{w ∈ Ω | accept w.1 ∧ issue S cp (tape w.1)}
  have count : (bad : ℝ) * #D ≤ (#Ω : ℝ) * 47 + 48 * one * #D := by
    exact_mod_cast failure_count S c cp p scale D accept tape inside unit bound link
  have same : mass D (fun w => accept w.1 ∧ issue S cp (tape w.1)) = (one : ℝ) / #Ω := by
    unfold mass one
    dsimp only
    congr 3
    ext v
    simp only [mem_filter]
    rfl
  rw [same]
  change (bad : ℝ) / #Ω ≤ 47 / (#D : ℝ) + 48 * (one / (#Ω : ℝ))
  field_simp
  linarith

def rangeMiss (parent hard : Vec κ) (w : Trial 1 D) :=
  accept w.1 ∧ ¬aborts S c cp p scale D accept tape parent hard w ∧
    ∃ i : Fin 11, i ≠ 0 ∧ 1 < N.vecNorm ((extracted S c cp p scale D accept tape w).column i)

def shortFailure (parent hard : Vec κ) (w : Trial 1 D) :=
  let q := extracted S c cp p scale D accept tape w
  aborts S c cp p scale D accept tape parent hard w ∨
    (accept w.1 ∧ ¬Opens (key S) parent hard q.digits.opening)

theorem short_loss (inside : D ⊆ C) (pos : 0 < #D) (unit : IsUnit scale)
    (bound : Bound S c cp p scale D accept tape)
    {parent hard : Vec κ} (link : parentCm p parent hard)
    {ε bias : ℝ} (prem : S.Premises ε) (law : Marginal S cp D accept tape bias) :
    mass D (shortFailure S c cp p scale D accept tape parent hard) ≤
      47 / (#D : ℝ) + 48 * (queries * ε + chance cp.Miss + chance cp.Collision + bias) +
      mass D (rangeMiss S c cp p scale D accept tape parent hard) := by
  let Ω := Replay.trials D (Site 1)
  let lost := {w ∈ Ω | aborts S c cp p scale D accept tape parent hard w}
  let large := {w ∈ Ω | rangeMiss S c cp p scale D accept tape parent hard w}
  have incl : {w ∈ Ω | shortFailure S c cp p scale D accept tape parent hard w} ⊆ lost ∪ large := by
    intro w hw
    obtain ⟨mem, fail⟩ := mem_filter.mp hw
    by_cases stop : aborts S c cp p scale D accept tape parent hard w
    · exact mem_union_left _ (mem_filter.mpr ⟨mem, stop⟩)
    obtain ⟨pass, no⟩ := fail.resolve_left stop
    have good : success S c cp p scale D accept tape w parent hard := by
      by_contra bad
      exact stop ⟨pass, fun h => bad h.2.2⟩
    refine mem_union_right _ (mem_filter.mpr ⟨mem, pass, stop, ?_⟩)
    by_contra! small
    exact no (good.2.2.2.2.2.1 small).1
  have count := (card_le_card incl).trans (card_union_le _ _)
  refine le_trans ?_ (add_le_add
    (raw_loss S c cp p scale D accept tape inside pos unit bound link prem law) (le_refl _))
  unfold mass
  dsimp only
  rw [← add_div]
  exact div_le_div_of_nonneg_right (by exact_mod_cast count) (positive D pos).le

end
end ProtogaLattice.Research.CycloRefresh.Checkpoint
