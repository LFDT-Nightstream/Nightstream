import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepSize
import ProtogaLattice.Proofs.FPrime.TwoSlot.RefreshSize
import tests.V1R.AccVerifierCount

/-!
# The step circuits of variant R at variant R's sizes

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). Roadmap
of variant R, unit U6. `rStepFC` counted on the lane dimensions of variant R: `κ = 17`,
`ℓ₀ = 6`, `ℓ₁ = 20` (a key of `2^20` ring elements and `2^26` equations), `b = 2`, a state of 4
elements, a cap `2^6` and 9 children a refresh, with the compiled step at `RSizes`. Every number
is closed arithmetic on the counts of `Proofs.FPrime.TwoSlot.RStepSize`: no circuit is unfolded.

* `lanePubSize_linked_r`, `laneStepCalls_r`, `refreshStepCalls_r`: the fold verifiers' public
  cells and Poseidon2 calls at `ℓ₁ = 20`.
* `rLight_sized`, `rLight_inputs`, `rLight_end`: **the light circuit** is 120,188 columns and
  120,270 rows after 5,874 input columns, so its columns end at 126,062.
* `rLight_growth`: the two-slot light circuit at the same dimensions is 119,223 columns; variant
  R adds 965 columns and 26 input columns.
* `rRefreshMid`, `rCert_width`: the refresh update is 1,079,795 columns and 1,085,851 rows, and
  the certificate takes 62,360 input columns.
* `rRefresh_sized`, `rRefresh_inputs`, `rRefresh_end`: **the refresh circuit** is 1,366,693
  columns and 1,374,043 rows after 79,146 input columns, so its columns end at 1,445,839.
* `laneCapacity`, `laneCapacity_r`: the field columns that a span layout holds on `m` ring
  elements, 41 coefficients a column (`Exec.spanLayoutC`): 1,636,801 at `2^20`.
* `rRefresh_fits`: **the refresh circuit fits.** With the constant and the 8 public columns its
  1,445,848 columns leave 190,953 of the capacity and are below `2^21`; its rows with the 8 link
  rows leave 65,734,813 of `2^26`. The application's block takes its columns and rows from that
  room.
-/

namespace ProtogaLattice.Tests.RStepCount

open ProtogaLattice.RoK ProtogaLattice.Exec ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Exec.IVC
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Tests.AccVerifierCount

local notation "Q" => ProtogaLattice.Params.v1Modulus

attribute [local instance high] neZero_64

/-- The linked shape's public cells at `2^26` equations cost 76. -/
theorem lanePubSize_linked_r {q : ℕ} [NeZero q] [Fact q.Prime] {z : ℕ} (hwidth : 9 ≤ 2 ^ z) :
    (∑ l : Fin 4, lanePubSize 6 20
      (((linkedCCS (q := q) (2 ^ (6 + 20)) 4 [] (2 ^ z)).mats l).filter
        fun c => (linkedCCS (q := q) (2 ^ (6 + 20)) 4 [] (2 ^ z)).isPub c.col)) = 76 := by
  let C := linkedCCS (q := q) (2 ^ (6 + 20)) 4 [] (2 ^ z)
  have hrow (l : Fin 4) (c : FqCell q (2 ^ (6 + 20)) (2 ^ z)) (hc : c ∈ C.mats l) :
      c.row.val < 2 ^ 6 := by
    let rs := linkRows (q := q) 4 ++ ([] : List (Row q)).map (Row.shift 9)
    have bound (f : Row q → Lin q)
        (h : c ∈ Poseidon2.formRows 0 (rs.map fun a => (f a).toForm (2 ^ z))) :
        c.row.val < 2 ^ 6 := by
      have := (Poseidon2.row_mem_formRows h).2
      simp only [List.length_map, rs, List.map_nil, List.append_nil, linkRows, List.length_map,
        List.length_range, Nat.zero_add] at this
      omega
    fin_cases l
    · exact bound Row.a hc
    · exact bound Row.b hc
    · exact bound Row.c hc
    · exact bound Row.s hc
  have low (l : Fin 4) :
      (((C.mats l).filter fun c => C.isPub c.col).all fun c => c.row.val < 2 ^ 6) = true := by
    apply List.all_eq_true.mpr
    intro c hc
    exact decide_eq_true (hrow l c (List.mem_filter.mp hc).1)
  change (∑ l : Fin 4, lanePubSize 6 20 ((C.mats l).filter fun c => C.isPub c.col)) = 76
  simp only [lanePubSize, usePublicPrefix, low, Bool.and_true, C,
    pubCells_linkedCCS (by decide : 4 + 4 + 1 ≤ 2 ^ (6 + 20)) hwidth, Fin.sum_univ_four]
  decide

set_option maxRecDepth 100000 in
/-- The light step's Poseidon2 calls at `2^20`: 180. -/
theorem laneStepCalls_r :
    stackStepCalls 64 17 6 20 (mergedKh 2 7) (mergedKh 2 7) (4 + 2) 3 1 4 = 180 := by
  decide +kernel

set_option maxRecDepth 100000 in
/-- The refresh step's Poseidon2 calls at `2^20` with 9 children: 1,093. -/
theorem refreshStepCalls_r :
    refreshStepCalls 64 17 6 20 (mergedKh 2 7) (4 + 2) 3 1 4 9 = 1093 := by
  decide +kernel

variable {r : ℕ} [Fact (NonSquare Q r)] {M ℓz : ℕ} (X : LaneTwoSlotIVC Q r 64 M 17 6 20 ℓz 4 3 1)
  (h8 : 4 + 4 < 2 ^ ℓz) (hX : X.sponge = Duplex.v1)

/-! ## The light circuit -/

section Light

variable (hk : 2 ^ 6 + 1 < Q) (hcap : X.cap = 2 ^ 6)

local notation "𝐋" => stepLight X h8 hX (by norm_num) (by norm_num) le_rfl 6 hk hcap

theorem light_parts (hb : X.b = 2) :
    (∀ e d, ((𝐋).guard e d).Sized (1 + 6) (1 + (6 + 1))) ∧
      ∀ e x dig π, dig.length = 4 → ((𝐋).fc e x dig π).Sized
        (laneVerifierCols .products 64 17 6 20 4 3 1 2 4 (mergedKh 2 7) 76 21)
        (laneVerifierRows .products 64 17 6 20 4 3 1 2 4 (mergedKh 2 7) 76 21) := by
  have hpub : (∑ l : Fin 4, lanePubSize 6 20 ((((stepShape X h8).cs .light).mats l).filter
      fun c => ((stepShape X h8).cs .light).isPub c.col)) = 76 :=
    lanePubSize_linked_r (by omega)
  have hb' : (stepShape X h8).b = 2 := hb
  have hw : (stepShape X h8).w = 4 := rfl
  have hdeg : ((stepShape X h8).cs .light).degree = 7 := rfl
  have hterms : 3 * (((stepShape X h8).cs .light).terms.map fun T => T.2.length - 1).sum = 21 :=
    rfl
  refine ⟨fun e d => lightGuard_sized 6 hk e d, fun e x dig π hdig => ?_⟩
  have h := lightGadget_fc_sized (stepShape X h8) hX rfl (by norm_num) (by norm_num) le_rfl 6 hk
    hcap (by norm_num) e x dig hdig π
  rw [hpub, hdeg, hterms, hb', hw] at h
  exact h

set_option maxRecDepth 100000 in
/-- **The light step circuit of variant R** at `2^20`: 120,188 columns and 120,270 rows. -/
theorem rLight_sized (hb : X.b = 2) (hzw : X.zw = 4) (T : RConsts) :
    (rStepOn (𝐋) T lightSide).Sized 120188 120270 := by
  obtain ⟨hg, hf⟩ := light_parts X h8 hX hk hcap hb
  have h := rStepFC_sized (𝐋) hg hf T lightSide (fun _ _ _ sel pa => lightMidFC_sized sel pa)
    (inputForms (𝐋)) (sideAt (stepInSlot (𝐋)).width) (sideAt ((stepInSlot (𝐋)).width + 13)) ()
  rw [show (stepShape X h8).zw = 4 from hzw, show (stepShape X h8).w = 4 from rfl] at h
  refine h.congr ?_ ?_
  · rw [rStepWidth, laneVerifierCols, laneStepCalls_r]
    decide +kernel
  · rw [rStepHeight, laneVerifierRows, laneStepCalls_r]
    decide +kernel

set_option maxRecDepth 100000 in
/-- The two-slot light circuit's inputs at `2^20` take 5,848 columns. -/
theorem stepInSlot_light_r (hb : X.b = 2) (hzw : X.zw = 4) : (stepInSlot (𝐋)).width = 5848 := by
  have hb' : (stepShape X h8).b = 2 := hb
  have hdeg : ((stepShape X h8).cs .light).degree = 7 := rfl
  simp only [stepInSlot, stepLight, lightGadget, laneAccSlot, proofSlot, Slot.pair, Slot.vec,
    Slot.map, linSlot, rSlot, eSlot, hzw, hb', hdeg]
  decide

/-- The light circuit's inputs take 5,874 columns: the two-slot circuit's 5,848 and the side
state's 26. -/
theorem rLight_inputs (hb : X.b = 2) (hzw : X.zw = 4) : rStart (𝐋) lightSide = 5874 := by
  rw [rStart, stepInSlot_light_r X h8 hX hk hcap hb hzw]
  rfl

/-- The light circuit's columns end at 126,062, and it has 120,270 rows. -/
theorem rLight_end (hb : X.b = 2) (hzw : X.zw = 4) (T : RConsts) :
    rEnd (𝐋) T lightSide = 126062 ∧ (rRows (𝐋) T lightSide).length = 120270 := by
  refine ⟨?_, (rLight_sized X h8 hX hk hcap hb hzw T).rows _⟩
  rw [rEnd, (rLight_sized X h8 hX hk hcap hb hzw T).next, rLight_inputs X h8 hX hk hcap hb hzw]

set_option maxRecDepth 100000 in
/-- **What variant R adds to the light circuit**: the two-slot light circuit at the same
dimensions is 119,223 columns and 119,295 rows, so variant R adds 965 columns and 975 rows, and
26 input columns. -/
theorem rLight_growth :
    stepWidth 64 17 6 20 4 3 1 4 4 (1 + 6)
        (laneVerifierCols .products 64 17 6 20 4 3 1 2 4 (mergedKh 2 7) 76 21) = 119223 ∧
      stepHeight 64 17 6 20 4 3 1 4 4 (1 + (6 + 1))
        (laneVerifierRows .products 64 17 6 20 4 3 1 2 4 (mergedKh 2 7) 76 21) = 119295 ∧
      119223 + 965 = 120188 ∧ 119295 + 975 = 120270 := by
  refine ⟨?_, ?_, rfl, rfl⟩
  · rw [stepWidth, laneVerifierCols, laneStepCalls_r]
    decide +kernel
  · rw [stepHeight, laneVerifierRows, laneStepCalls_r]
    decide +kernel

end Light

/-! ## The refresh circuit -/

section Refresh

attribute [local instance] fact_five_lt_v1

variable (hK : X.K + 1 < 2 ^ 32) (hcap : X.cap < Q)

local notation "𝐆" => stepRefresh X h8 hX (by norm_num) (by norm_num) hK le_rfl hcap

theorem refresh_parts (hb : X.b = 2) :
    (∀ e d, ((𝐆).guard e d).Sized 0 1) ∧
      ∀ e x dig π, dig.length = 4 → ((𝐆).fc e x dig π).Sized
        (laneRefreshVerifierCols .products 64 17 6 20 4 3 1 2 4 (mergedKh 2 7) 76 21 X.K)
        (laneRefreshVerifierRows .products 64 17 6 20 4 3 1 2 4 (mergedKh 2 7) 76 21 X.K) := by
  have hpub : (∑ l : Fin 4, lanePubSize 6 20 ((((stepShape X h8).cs .light).mats l).filter
      fun c => ((stepShape X h8).cs .light).isPub c.col)) = 76 :=
    lanePubSize_linked_r (by omega)
  have hb' : (stepShape X h8).b = 2 := hb
  have hw : (stepShape X h8).w = 4 := rfl
  have hK' : (stepShape X h8).K = X.K := rfl
  have hdeg : ((stepShape X h8).cs .light).degree = 7 := rfl
  have hterms : 3 * (((stepShape X h8).cs .light).terms.map fun T => T.2.length - 1).sum = 21 :=
    rfl
  refine ⟨fun e d => refreshGuard_sized _ e d, fun e x dig π hdig => ?_⟩
  have h := refreshGadget_fc_sized (stepShape X h8) hX rfl (by norm_num) (by norm_num) hK le_rfl
    hcap (by norm_num) e x dig hdig π
  rw [hpub, hdeg, hterms, hb', hw, hK'] at h
  exact h

/-- The two-slot refresh circuit's inputs at `2^20` take `5,708 + 1,228 K` columns. -/
theorem stepInSlot_refresh_r (hb : X.b = 2) (hzw : X.zw = 4) :
    (stepInSlot (𝐆)).width = 5708 + 1228 * X.K := by
  have hb' : (stepShape X h8).b = 2 := hb
  have hK' : (stepShape X h8).K = X.K := rfl
  have hdeg : ((stepShape X h8).cs .light).degree = 7 := rfl
  simp only [stepInSlot, stepRefresh, refreshGadget, laneAccSlot, refreshProofSlot, Slot.pair,
    Slot.vec, Slot.map, linSlot, rSlot, eSlot, hzw, hb', hdeg, hK']
  have h8' : mergedKh 2 7 = 8 := by decide
  rw [h8']
  ring

variable [Fact (TowerNonSquare Q r)] {s : ℕ}
  {Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 26 8 (2 ^ ℓz) 25 7 1 s 132 8}

/-- The refresh update at variant R's sizes: 1,079,795 columns and 1,085,851 rows. -/
theorem rRefreshMid (h : RSizes Z) :
    refreshMidWidth Z = 1079795 ∧ refreshMidHeight Z = 1085851 := by
  rw [refreshMidWidth, refreshMidHeight, rAccVerifierColumns h, rAccVerifierRows h, h.freshWidth,
    h.accDigestLen]
  simp only [digestSize, hashCalls_twelve]
  norm_num

/-- **The certificate's input columns at variant R's sizes**: 62,360. -/
theorem rCert_width (h : RSizes Z) : (certRaw Z).width = 62360 := by
  simp only [certRaw_width, h.freshWidth, h.freshDigestLen, h.accDigestLen, h.roundDegree,
    h.freshHeight, h.freshArity, h.accWidth, h.accHeight, h.accArity]

set_option maxRecDepth 100000 in
/-- **The refresh step circuit of variant R** at `2^20` with 9 children and the compiled step at
`RSizes`: 1,366,693 columns and 1,374,043 rows. -/
theorem rRefresh_sized (hb : X.b = 2) (hzw : X.zw = 4) (hK9 : X.K = 9) (h : RSizes Z)
    (T : RConsts) (η₀ : Fq4 Q r) (hold : 0 < 1) (hν : 25 ≤ 64) :
    (rStepOn (𝐆) T (refreshSide T (rArities h) η₀ hold hν)).Sized 1366693 1374043 := by
  obtain ⟨hg, hf⟩ := refresh_parts X h8 hX hK hcap hb
  have hs := rStepFC_sized (𝐆) hg hf T (refreshSide T (rArities h) η₀ hold hν)
    (fun F p e sel pa => refreshMidFC_sized T (rArities h) η₀ hold h.accWidth rMid_pos F p e sel pa)
    (inputForms (𝐆)) (sideAt (stepInSlot (𝐆)).width) (sideAt ((stepInSlot (𝐆)).width + 13))
    (certOf Z ((stepInSlot (𝐆)).width + 13 + 13))
  rw [show (stepShape X h8).zw = 4 from hzw, show (stepShape X h8).w = 4 from rfl,
    (rRefreshMid h).1, (rRefreshMid h).2, hK9] at hs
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

/-- The refresh circuit's inputs take 79,146 columns: the two-slot circuit's 16,760, the side
state's 26 and the certificate's 62,360. -/
theorem rRefresh_inputs (hb : X.b = 2) (hzw : X.zw = 4) (hK9 : X.K = 9) (h : RSizes Z)
    (T : RConsts) (η₀ : Fq4 Q r) (hold : 0 < 1) (hν : 25 ≤ 64) :
    rStart (𝐆) (refreshSide T (rArities h) η₀ hold hν) = 79146 := by
  rw [rStart, stepInSlot_refresh_r X h8 hX hK hcap hb hzw, hK9,
    show (refreshSide T (rArities h) η₀ hold hν).width = (certRaw Z).width from rfl, rCert_width h]

/-- The refresh circuit's columns end at 1,445,839, and it has 1,374,043 rows. -/
theorem rRefresh_end (hb : X.b = 2) (hzw : X.zw = 4) (hK9 : X.K = 9) (h : RSizes Z)
    (T : RConsts) (η₀ : Fq4 Q r) (hold : 0 < 1) (hν : 25 ≤ 64) :
    rEnd (𝐆) T (refreshSide T (rArities h) η₀ hold hν) = 1445839 ∧
      (rRows (𝐆) T (refreshSide T (rArities h) η₀ hold hν)).length = 1374043 := by
  refine ⟨?_, (rRefresh_sized X h8 hX hK hcap hb hzw hK9 h T η₀ hold hν).rows _⟩
  rw [rEnd, (rRefresh_sized X h8 hX hK hcap hb hzw hK9 h T η₀ hold hν).next,
    rRefresh_inputs X h8 hX hK hcap hb hzw hK9 h T η₀ hold hν]

end Refresh

/-! ## The fit -/

/-- The field columns that a span layout holds on `m` ring elements of 64 coefficients, 41
coefficients a column (`Exec.spanLayoutC` at `w = 41`). -/
def laneCapacity (m : ℕ) : ℕ :=
  m * 64 / 41

theorem laneCapacity_r : laneCapacity (2 ^ 20) = 1636801 := by
  decide

/-- **The refresh circuit of variant R fits its key and its row count.** Its columns with the
constant's and the 8 public ones are 1,445,848: 190,953 below the capacity of a key of `2^20`
ring elements, and below `2^21`. Its rows with the 8 link rows are 1,374,051: 65,734,813 below
`2^26`. -/
theorem rRefresh_fits :
    1 + (4 + 4) + 1445839 = 1445848 ∧ 1445848 + 190953 = laneCapacity (2 ^ 20) ∧
      1445848 ≤ 2 ^ 21 ∧ 4 + 4 + 1374043 + 65734813 = 2 ^ 26 := by
  rw [laneCapacity_r]
  norm_num

end ProtogaLattice.Tests.RStepCount
