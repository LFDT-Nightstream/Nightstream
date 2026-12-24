import tests.V1RIdeal.RStepIdealCount
import tests.Meta.AxiomAudit

/-!
# The refresh circuits of variant R with 10 children

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). The
counts of `tests.V1R.RStepCount` and `tests.V1RIdeal.RStepIdealCount` at 10 children a refresh,
on the same lane dimensions. Every number is closed arithmetic on the library's counts: no
circuit is unfolded.

* `refreshStepCalls_ten`: the refresh step's Poseidon2 calls with 10 children, 1,195.
* `refreshBase_ten`: the refresh step circuit with no update of the side state, 305,476 columns
  and 306,784 rows.
* `rRefresh_end_ten`: **the deployed refresh circuit with 10 children** ends at column
  1,465,645 and has 1,392,635 rows.
* `idealRefresh_end_ten`: the ideal refresh circuit with 10 children ends at column 350,607 and
  has 332,893 rows.
* `rRefresh_fits_ten`: **both fit**: the deployed circuit's 1,465,654 columns leave 171,147 of
  the capacity of a key of `2^20` ring elements, and its rows leave 65,716,221 of `2^26`.
-/

namespace ProtogaLattice.Tests.RStepCountTen

open ProtogaLattice.RoK ProtogaLattice.Exec ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Exec.IVC
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Tests.AccVerifierCount
  ProtogaLattice.Tests.RStepCount ProtogaLattice.Tests.RStepIdealCount

local notation "Q" => ProtogaLattice.Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

set_option maxRecDepth 100000 in
/-- The refresh step's Poseidon2 calls at `2^20` with 10 children: 1,195. -/
theorem refreshStepCalls_ten :
    refreshStepCalls 64 17 6 20 (mergedKh 2 7) (4 + 2) 3 1 4 10 = 1195 := by
  decide +kernel

set_option maxRecDepth 100000 in
/-- The refresh step circuit with 10 children and no update of the side state: 305,476 columns
and 306,784 rows. -/
theorem refreshBase_ten :
    rStepWidth 64 17 6 20 4 3 1 4 4 0
        (laneRefreshVerifierCols .products 64 17 6 20 4 3 1 2 4 (mergedKh 2 7) 76 21 10) 0 =
        305476 ∧
      rStepHeight 64 17 6 20 4 3 1 4 4 1
        (laneRefreshVerifierRows .products 64 17 6 20 4 3 1 2 4 (mergedKh 2 7) 76 21 10) 0 =
        306784 := by
  constructor
  · rw [rStepWidth, laneRefreshVerifierCols, refreshStepCalls_ten]
    decide +kernel
  · rw [rStepHeight, laneRefreshVerifierRows, refreshStepCalls_ten]
    decide +kernel

variable {r : ℕ} [Fact (NonSquare Q r)] {M ℓz : ℕ} (X : LaneTwoSlotIVC Q r 64 M 17 6 20 ℓz 4 3 1)
  (h8 : 4 + 4 < 2 ^ ℓz) (hX : X.sponge = Duplex.v1) (hK : X.K + 1 < 2 ^ 32) (hcap : X.cap < Q)

local notation "𝐆" => stepRefresh X h8 hX (by norm_num) (by norm_num) hK le_rfl hcap

/-- The ideal refresh circuit with 10 children: 331,577 columns and 332,893 rows. -/
theorem idealRefresh_sized_ten (hb : X.b = 2) (hzw : X.zw = 4) (hK10 : X.K = 10) (T : RConsts) :
    (rStepOn (𝐆) T (idealRefreshSide T 65 4 26 8 25)).Sized 331577 332893 := by
  obtain ⟨hg, hf⟩ := refresh_parts X h8 hX hK hcap hb
  have hs := rStepFC_sized (𝐆) hg hf T (idealRefreshSide T 65 4 26 8 25)
    (fun F p e sel pa => idealMidFC_sized T F p e sel pa)
    (inputForms (𝐆)) (sideAt (stepInSlot (𝐆)).width) (sideAt ((stepInSlot (𝐆)).width + 13))
    (openOf 65 4 26 8 25 ((stepInSlot (𝐆)).width + 13 + 13))
  rw [show (stepShape X h8).zw = 4 from hzw, show (stepShape X h8).w = 4 from rfl,
    idealMid.1, idealMid.2, hK10] at hs
  exact hs.congr (by rw [rStepWidth_mid, refreshBase_ten.1])
    (by rw [rStepHeight_mid, refreshBase_ten.2])

/-- The ideal refresh circuit's columns with 10 children end at 350,607, and it has 332,893
rows. -/
theorem idealRefresh_end_ten (hb : X.b = 2) (hzw : X.zw = 4) (hK10 : X.K = 10) (T : RConsts) :
    rEnd (𝐆) T (idealRefreshSide T 65 4 26 8 25) = 350607 ∧
      (rRows (𝐆) T (idealRefreshSide T 65 4 26 8 25)).length = 332893 := by
  refine ⟨?_, (idealRefresh_sized_ten X h8 hX hK hcap hb hzw hK10 T).rows _⟩
  rw [rEnd, (idealRefresh_sized_ten X h8 hX hK hcap hb hzw hK10 T).next, rStart,
    stepInSlot_refresh_r X h8 hX hK hcap hb hzw, hK10,
    show (idealRefreshSide T 65 4 26 8 25).width = (openRaw 65 4 26 8 25).width from rfl,
    idealOpen_width]

variable [Fact (TowerNonSquare Q r)] {s : ℕ}
  {Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 26 8 (2 ^ ℓz) 25 7 1 s 132 8}

/-- The deployed refresh circuit with 10 children and the compiled step at `RSizes`: 1,385,271
columns and 1,392,635 rows. -/
theorem rRefresh_sized_ten (hb : X.b = 2) (hzw : X.zw = 4) (hK10 : X.K = 10) (h : RSizes Z)
    (T : RConsts) (η₀ : Fq4 Q r) (hold : 0 < 1) (hν : 25 ≤ 64) :
    (rStepOn (𝐆) T (refreshSide T (rArities h) η₀ hold hν)).Sized 1385271 1392635 := by
  obtain ⟨hg, hf⟩ := refresh_parts X h8 hX hK hcap hb
  have hs := rStepFC_sized (𝐆) hg hf T (refreshSide T (rArities h) η₀ hold hν)
    (fun F p e sel pa => refreshMidFC_sized T (rArities h) η₀ hold h.accWidth rMid_pos F p e sel pa)
    (inputForms (𝐆)) (sideAt (stepInSlot (𝐆)).width) (sideAt ((stepInSlot (𝐆)).width + 13))
    (certOf Z ((stepInSlot (𝐆)).width + 13 + 13))
  rw [show (stepShape X h8).zw = 4 from hzw, show (stepShape X h8).w = 4 from rfl,
    (rRefreshMid h).1, (rRefreshMid h).2, hK10] at hs
  exact hs.congr (by rw [rStepWidth_mid, refreshBase_ten.1])
    (by rw [rStepHeight_mid, refreshBase_ten.2])

/-- **The deployed refresh circuit's columns with 10 children end at 1,465,645**, and it has
1,392,635 rows. -/
theorem rRefresh_end_ten (hb : X.b = 2) (hzw : X.zw = 4) (hK10 : X.K = 10) (h : RSizes Z)
    (T : RConsts) (η₀ : Fq4 Q r) (hold : 0 < 1) (hν : 25 ≤ 64) :
    rEnd (𝐆) T (refreshSide T (rArities h) η₀ hold hν) = 1465645 ∧
      (rRows (𝐆) T (refreshSide T (rArities h) η₀ hold hν)).length = 1392635 := by
  refine ⟨?_, (rRefresh_sized_ten X h8 hX hK hcap hb hzw hK10 h T η₀ hold hν).rows _⟩
  rw [rEnd, (rRefresh_sized_ten X h8 hX hK hcap hb hzw hK10 h T η₀ hold hν).next, rStart,
    stepInSlot_refresh_r X h8 hX hK hcap hb hzw, hK10,
    show (refreshSide T (rArities h) η₀ hold hν).width = (certRaw Z).width from rfl,
    rCert_width h]

/-- **Both refresh circuits with 10 children fit their key and their row count.** The deployed
circuit's columns with the constant's and the 8 public ones are 1,465,654, 171,147 below the
capacity of a key of `2^20` ring elements, and its rows with the 8 link rows are 1,392,643,
65,716,221 below `2^26`. The ideal circuit's are 350,616 columns and 332,901 rows. -/
theorem rRefresh_fits_ten :
    1 + (4 + 4) + 1465645 = 1465654 ∧ 1465654 + 171147 = laneCapacity (2 ^ 20) ∧
      1465654 ≤ 2 ^ 21 ∧ 4 + 4 + 1392635 + 65716221 = 2 ^ 26 ∧
      1 + (4 + 4) + 350607 = 350616 ∧ 4 + 4 + 332893 = 332901 := by
  rw [laneCapacity_r]
  norm_num

end ProtogaLattice.Tests.RStepCountTen

#audit_axioms ProtogaLattice.Tests.RStepCountTen.refreshStepCalls_ten
#audit_axioms ProtogaLattice.Tests.RStepCountTen.refreshBase_ten
#audit_axioms ProtogaLattice.Tests.RStepCountTen.idealRefresh_sized_ten
#audit_axioms ProtogaLattice.Tests.RStepCountTen.idealRefresh_end_ten
#audit_axioms ProtogaLattice.Tests.RStepCountTen.rRefresh_sized_ten
#audit_axioms ProtogaLattice.Tests.RStepCountTen.rRefresh_end_ten
#audit_axioms ProtogaLattice.Tests.RStepCountTen.rRefresh_fits_ten
