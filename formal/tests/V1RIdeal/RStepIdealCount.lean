import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepIdealSize
import tests.V1R.RStepCount

/-!
# The ideal step circuits of variant R at variant R's sizes

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). The
ideal refresh circuit, `rStepFC` over the refresh fold verifier with the update `idealMidFC`,
counted on the lane dimensions of `tests.V1R.RStepCount` with the compiled step at `RSizes`.
Every number is closed arithmetic on the counts of `Proofs.FPrime.TwoSlot.RStepIdealSize`: no
circuit is unfolded. The ideal light circuit is the deployed light circuit (`idealSides_light`),
so `rLight_sized`, `rLight_inputs` and `rLight_end` count it.

* `idealMid`, `idealOpen_width`: the ideal refresh update is 26,101 columns and 26,109 rows, and
  its inputs take 1,016 columns.
* `idealRefresh_sized`, `idealRefresh_inputs`, `idealRefresh_end`: **the ideal refresh
  circuit** is 312,999 columns and 314,301 rows after 17,802 input columns, so its columns end
  at 330,801.
* `idealRefresh_fits`: **the ideal refresh circuit fits.** With the constant and the 8 public
  columns its 330,810 columns leave 1,305,991 of the capacity of a key of `2^20` ring elements;
  its rows with the 8 link rows leave 66,794,555 of `2^26`.
* `idealRefresh_saves`: the deployed refresh circuit has 1,053,694 more columns, the compiled
  verifier's, and 61,344 more input columns.
-/

namespace ProtogaLattice.Tests.RStepIdealCount

open ProtogaLattice.RoK ProtogaLattice.Exec ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Exec.IVC
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Tests.AccVerifierCount
  ProtogaLattice.Tests.RStepCount

local notation "Q" => ProtogaLattice.Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

/-- The ideal circuits' light update is the deployed one. -/
theorem idealSides_light (T : RConsts) (w d m κ ν : ℕ) :
    idealSides T w d m κ ν .light = lightSide :=
  rfl

/-- The ideal refresh update at variant R's sizes: 26,101 columns and 26,109 rows. -/
theorem idealMid : idealMidWidth 65 4 26 8 25 = 26101 ∧ idealMidHeight 65 4 26 8 25 = 26109 := by
  simp only [idealMidWidth, idealMidHeight, digestSize, hashCalls_twelve]
  norm_num

/-- **The ideal refresh update's input columns at variant R's sizes**: 1,016. -/
theorem idealOpen_width : (openRaw 65 4 26 8 25).width = 1016 := by
  rw [openRaw_width]

variable {r : ℕ} [Fact (NonSquare Q r)] {M ℓz : ℕ} (X : LaneTwoSlotIVC Q r 64 M 17 6 20 ℓz 4 3 1)
  (h8 : 4 + 4 < 2 ^ ℓz) (hX : X.sponge = Duplex.v1) (hK : X.K + 1 < 2 ^ 32) (hcap : X.cap < Q)

local notation "𝐆" => stepRefresh X h8 hX (by norm_num) (by norm_num) hK le_rfl hcap

set_option maxRecDepth 100000 in
/-- **The ideal refresh step circuit of variant R** at `2^20` with 9 children: 312,999 columns
and 314,301 rows. -/
theorem idealRefresh_sized (hb : X.b = 2) (hzw : X.zw = 4) (hK9 : X.K = 9) (T : RConsts) :
    (rStepOn (𝐆) T (idealRefreshSide T 65 4 26 8 25)).Sized 312999 314301 := by
  obtain ⟨hg, hf⟩ := refresh_parts X h8 hX hK hcap hb
  have hs := rStepFC_sized (𝐆) hg hf T (idealRefreshSide T 65 4 26 8 25)
    (fun F p e sel pa => idealMidFC_sized T F p e sel pa)
    (inputForms (𝐆)) (sideAt (stepInSlot (𝐆)).width) (sideAt ((stepInSlot (𝐆)).width + 13))
    (openOf 65 4 26 8 25 ((stepInSlot (𝐆)).width + 13 + 13))
  rw [show (stepShape X h8).zw = 4 from hzw, show (stepShape X h8).w = 4 from rfl,
    idealMid.1, idealMid.2, hK9] at hs
  have hw : rStepWidth 64 17 6 20 4 3 1 4 4 0
      (laneRefreshVerifierCols .products 64 17 6 20 4 3 1 2 4 (mergedKh 2 7) 76 21 9) 0 =
      286898 := by
    rw [rStepWidth, laneRefreshVerifierCols, refreshStepCalls_r]
    decide +kernel
  have hh : rStepHeight 64 17 6 20 4 3 1 4 4 1
      (laneRefreshVerifierRows .products 64 17 6 20 4 3 1 2 4 (mergedKh 2 7) 76 21 9) 0 =
      288192 := by
    rw [rStepHeight, laneRefreshVerifierRows, refreshStepCalls_r]
    decide +kernel
  exact hs.congr (by rw [rStepWidth_mid, hw]) (by rw [rStepHeight_mid, hh])

/-- The ideal refresh circuit's inputs take 17,802 columns: the two-slot circuit's 16,760, the
side state's 26 and 1,016 for what the statement opens. -/
theorem idealRefresh_inputs (hb : X.b = 2) (hzw : X.zw = 4) (hK9 : X.K = 9) (T : RConsts) :
    rStart (𝐆) (idealRefreshSide T 65 4 26 8 25) = 17802 := by
  rw [rStart, stepInSlot_refresh_r X h8 hX hK hcap hb hzw, hK9,
    show (idealRefreshSide T 65 4 26 8 25).width = (openRaw 65 4 26 8 25).width from rfl,
    idealOpen_width]

/-- The ideal refresh circuit's columns end at 330,801, and it has 314,301 rows. -/
theorem idealRefresh_end (hb : X.b = 2) (hzw : X.zw = 4) (hK9 : X.K = 9) (T : RConsts) :
    rEnd (𝐆) T (idealRefreshSide T 65 4 26 8 25) = 330801 ∧
      (rRows (𝐆) T (idealRefreshSide T 65 4 26 8 25)).length = 314301 := by
  refine ⟨?_, (idealRefresh_sized X h8 hX hK hcap hb hzw hK9 T).rows _⟩
  rw [rEnd, (idealRefresh_sized X h8 hX hK hcap hb hzw hK9 T).next,
    idealRefresh_inputs X h8 hX hK hcap hb hzw hK9 T]

/-- **The ideal refresh circuit of variant R fits its key and its row count.** Its columns with
the constant's and the 8 public ones are 330,810: 1,305,991 below the capacity of a key of
`2^20` ring elements. Its rows with the 8 link rows are 314,309: 66,794,555 below `2^26`. -/
theorem idealRefresh_fits :
    1 + (4 + 4) + 330801 = 330810 ∧ 330810 + 1305991 = laneCapacity (2 ^ 20) ∧
      4 + 4 + 314301 + 66794555 = 2 ^ 26 := by
  rw [laneCapacity_r]
  norm_num

/-- **What the compiled verifier costs the deployed refresh circuit**: 1,053,694 columns and
1,059,742 rows of its own, and 61,344 input columns for the rest of the certificate. -/
theorem idealRefresh_saves :
    312999 + 1053694 = 1366693 ∧ 314301 + 1059742 = 1374043 ∧ 17802 + 61344 = 79146 := by
  norm_num

end ProtogaLattice.Tests.RStepIdealCount
