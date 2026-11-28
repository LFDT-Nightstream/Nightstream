import NightstreamFPrime.Export.BoundedDepth.FinalVerifier

open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression.Verifier
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.HyperNova.Construction2.Paper
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier
open scoped NightstreamFPrime.Spec.Compression.Production

namespace Nightstream.Admission

variable {logicalWidth : Nat}
  {publicFits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth logicalWidth}

noncomputable def slot (v : ClaimValues F K) (extent : v.point.length = cubeVariables) :
    SlotClaim logicalWidth publicFits where
  commitment e l := v.commitment e l
  publicInput y := v.publicInput y
  point := ⟨v.point, extent⟩
  evaluations := ⟨fun l => v.evalK l, fun m l => v.evalA m l⟩

noncomputable def claims (mode : Mode) (pc : ℕ)
    (active : Fin mode.slots → SlotData logicalWidth publicFits)
    (commitment : PaperAlgebra.Commitment) : Claims logicalWidth publicFits where
  pc := pc
  running i := if inside : i.val < mode.slots then active ⟨i, inside⟩ else (defaultSlot, 0)
  commitment := commitment

theorem slotValues (v : ClaimValues F K) (extent : v.point.length = cubeVariables) :
    CompressionSlot.claimValues (slot (publicFits := publicFits) v extent) =
    ⟨fun e l => if e < 18 ∧ l < 64 then v.commitment e l else 0,
      fun y => if y < 320 then v.publicInput y else 0, v.point,
      fun l => if l < 64 then v.evalK l else 0,
      fun m l => if m < 4 ∧ l < 64 then v.evalA m l else 0⟩ := by
  unfold CompressionSlot.claimValues slot
  congr 1
  · funext e l
    change (if _ : e < 18 then Compression.Claim.cell (fun i : Fin 64 => v.commitment e i) else fun _ => 0) l = _
    by_cases h : e < 18 <;> simp [h, Compression.Claim.cell]
  · funext m l
    change (if _ : m < 4 then Compression.Claim.cell (fun i : Fin 64 => v.evalA m i) else fun _ => 0) l = _
    by_cases h : m < 4 <;> simp [h, Compression.Claim.cell]

theorem activeSlot (mode : Mode) (pc : ℕ) (active : Fin mode.slots → SlotData logicalWidth publicFits)
    (commitment : PaperAlgebra.Commitment) (i : Fin mode.slots) :
    (claims mode pc active commitment).running (mode.slot i) = active i := by
  simp [claims, Mode.slot, i.isLt]

theorem inactiveSlot (pc : ℕ) (active : Fin Mode.light.slots → SlotData logicalWidth publicFits)
    (commitment : PaperAlgebra.Commitment) :
    (claims .light pc active commitment).running 1 = (defaultSlot, 0) := by
  simp [claims, Mode.slots]

theorem checks {mode : Mode} {pc : ℕ} {active : Fin mode.slots → SlotData logicalWidth publicFits}
    {commitment : PaperAlgebra.Commitment} {statement : TerminalStatement AppState}
    (valid : Terminal.StatementValid statement) (positive : 0 < statement.iteration)
    (counter : InRange 2 pc) (depth : ∀ i, (active i).2 ≤ 64) (light : mode = .light → pc = 1) :
    Checks mode statement (claims mode pc active commitment) := by
  refine ⟨valid, positive, counter, ?_, ?_⟩
  · intro i
    by_cases bound : i.val < mode.slots
    · simpa [claims, bound, Folding.Schedule.productionLightFoldCap] using depth ⟨i, bound⟩
    · simp [claims, bound]
  · cases mode with
    | both => trivial
    | light => exact ⟨light rfl, inactiveSlot _ _ _⟩

end Nightstream.Admission
