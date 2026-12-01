import NightstreamFPrime.Export.BoundedDepth.Shipped
import NightstreamFPrime.Spec.Compression.Rust.Both

/-! Closed forms of the hypotheses on the setup of the final verifier for the shipped key of `2^19`
blocks (SPEC.md Algorithm 10, step 5).

- `laid_both`, `row_both`: in the mode `both`, a shape passes the layout of step 5 when each
  relation has 5 to `2^19` blocks, and for the block counts of the shipped packages the count of
  variables of `W` is 26 when the fresh instance is of circuit 1 and 27 when it is of circuit 2.
- `row_of_laid`: each shape that passes the layout under the key of `2^19` blocks has the variables
  of a row of `crates/ns-compress/artifacts/key30.aks`.
- `laid_guard`: a closed instance of `keyBlocks`, `laid` and `row` for each row of `key30.aks`.
- `Shipped.packageSetup`: the setup whose rows are the rows of the two packages of the capacity
  facts. `Shipped.packageSetup_rows`, `Shipped.packageSetup_premises`: it has the hypotheses
  `rows`, `keyBlocks` and `premises` of the bounds of the final verifier. The capacity facts
  `EmittedPackages.Emitted` have no proof in Lean: the function `SpecializedCircuit.prepare` is
  opaque to the kernel, and the emitter checks the capacity of its output. -/

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FinalVerifier

open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.Folding.Schedule (productionLightFoldCap)
open NightstreamFPrime.Spec.HyperNova.Construction2.Paper
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open FinalCommon (laidSetup)
open scoped NightstreamFPrime.Spec.Compression.Production

variable {logicalWidth : Nat}
  {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
    RingCarrierLayout.carrierWidth logicalWidth}
  (setup : Setup .both logicalWidth publicFits) (claims : Claims logicalWidth publicFits)

/-- In the mode `both`, the layout of step 5 is `layoutNew` on the claims of both circuits. -/
theorem placed_both (valid : InRange 2 claims.pc) : setup.placed claims =
    Compression.Rust.layoutNew (Compression.Rust.bothClaims (setup.blocks 0) (setup.blocks 1)
      (freshIndex claims) (slotDepths .both claims)) setup.keyBlocks := by
  obtain ⟨low, high⟩ := valid
  have fresh : which .both claims 2 = freshIndex claims := by
    unfold which freshIndex
    rw [ite_eq_right (show ¬ ((2 : Fin (Mode.both.slots + 1)) : ℕ) < Mode.both.slots by decide)]
    rcases (show claims.pc = 1 ∨ claims.pc = 2 by omega) with one | two
    · rw [one]
      decide
    · rw [two]
      decide
  have same : Compression.Rust.claimsOf (fun c => (setup.rows (which .both claims c)).matrices)
      (slotDepths .both claims) = Compression.Rust.bothClaims (setup.blocks 0) (setup.blocks 1)
      (freshIndex claims) (slotDepths .both claims) := by
    unfold Compression.Rust.claimsOf Compression.Rust.bothClaims Compression.Rust.productionClaims
    congr 1
    funext c
    fin_cases c
    · rfl
    · rfl
    · show (setup.rows (which .both claims 2)).matrices.columns / ringDegree = _
      rw [fresh]
      generalize freshIndex claims = j
      fin_cases j <;> rfl
  unfold Setup.placed
  rw [same]

/-- `laid` in the mode `both`: the shape passes the layout of step 5 under the key of `2^19` blocks
when each relation has 5 to `2^19` blocks. -/
theorem laid_both (keyBlocks : setup.keyBlocks = 2 ^ 19) (cells : ∀ j : Fin 2, 5 ≤ setup.blocks j)
    (fits : ∀ j : Fin 2, setup.blocks j ≤ 2 ^ 19) (valid : InRange 2 claims.pc)
    (depths_le : ∀ s, (claims.running s).2 ≤ productionLightFoldCap) : setup.Laid claims := by
  refine ⟨?_, fun c => ?_⟩
  · rw [placed_both setup claims valid, keyBlocks]
    obtain ⟨l, ok, -⟩ := Compression.Rust.layoutNew_both (freshIndex claims)
      (slotDepths .both claims) (Nat.lt_of_lt_of_le (by norm_num) (cells 0))
      (Nat.lt_of_lt_of_le (by norm_num) (cells 1)) (fits 0) (fits 1) (fun s => depths_le _)
    exact ⟨l, ok⟩
  · have inside : which .both claims c < 2 := by
      obtain ⟨low, high⟩ := valid
      unfold which
      split_ifs with slot
      · exact slot
      · omega
    have five := cells ⟨_, inside⟩
    unfold Setup.blocks at five
    simp only [ringDegree] at five ⊢
    omega

/-- `row` in the mode `both` for the block counts of the shipped packages: `W` has 26 variables when
the fresh instance is of circuit 1, and 27 when it is of circuit 2. -/
theorem row_both (keyBlocks : setup.keyBlocks = 2 ^ 19) (l₀ : 2 ^ 16 < setup.blocks 0)
    (u₀ : setup.blocks 0 ≤ 2 ^ 17) (l₁ : 2 ^ 18 < setup.blocks 1) (u₁ : setup.blocks 1 ≤ 2 ^ 19)
    (valid : InRange 2 claims.pc)
    (depths_le : ∀ s, (claims.running s).2 ≤ productionLightFoldCap) :
    ((laidSetup setup claims).params claims).witnessVars = ![26, 27] (freshIndex claims) := by
  obtain ⟨l, ok, vars⟩ := Compression.Rust.layoutNew_shipped (freshIndex claims)
    (slotDepths .both claims) l₀ u₀ l₁ u₁ (fun s => depths_le _)
  have placed : (laidSetup setup claims).placed claims = .ok l := by
    show setup.placed claims = .ok l
    rw [placed_both setup claims valid, keyBlocks]
    exact ok
  show ((laidSetup setup claims).layout claims).witnessVars = _
  simp only [Setup.layout, placed]
  exact vars

/-- `laid` with the key of `2^19` blocks gives a row of `key30.aks` with `row`. -/
theorem row_of_laid {mode : Mode} (setup : Setup mode logicalWidth publicFits)
    (keyBlocks : setup.keyBlocks = 524288) (laid : setup.Laid claims) :
    ∃ r ∈ Key30.rows, ((laidSetup setup claims).params claims).witnessVars = r.vars := by
  obtain ⟨⟨l, ok⟩, -⟩ := laid
  have placed : (laidSetup setup claims).placed claims = .ok l := ok
  have vars : ((laidSetup setup claims).params claims).witnessVars = l.witnessVars := by
    show ((laidSetup setup claims).layout claims).witnessVars = _
    simp only [Setup.layout, placed]
    rfl
  unfold Setup.placed at ok
  rw [keyBlocks] at ok
  obtain ⟨schedule, member, blocks, -, row, inRow, -, rfl⟩ := Compression.Rust.layoutNew_ok ok
  have each : ∀ s ∈ Compression.Rust.schedules, s.blocks = 524288 → ∀ x ∈ s.rows,
      x.1 = 26 ∨ x.1 = 27 := by decide
  rw [vars]
  rcases each schedule member blocks row inRow with small | large
  · exact ⟨Key30.w26, List.mem_cons_self, small⟩
  · exact ⟨Key30.w27, List.mem_cons_of_mem _ List.mem_cons_self, large⟩

/-- A closed instance of `keyBlocks`, `laid` and `row` for each row of `key30.aks`, with the block
counts 73281 and 424534 of the two packages of the reference application and empty matrices: the
layout reads only the block counts. -/
theorem laid_guard (ajtai : Shipped.Ajtai) (identity : List F)
    (relations : Fin 2 → Shipped.Relation) (minimum : ℕ) (commitment : PaperAlgebra.Commitment) :
    let setup := Shipped.setup .both ajtai identity relations
      (fun j => ⟨0, ringDegree * ![73281, 424534] (Fin.ofNat 2 j), fun _ _ => [], fun _ => 0,
        fun _ => 0, 3⟩) minimum
    setup.keyBlocks = 524288 ∧ ∀ r ∈ Key30.rows, ∃ shape : Claims StepRelation.keyWidth
      StepRelation.keyPublicFits, setup.Laid shape ∧
        ((laidSetup setup shape).params shape).witnessVars = r.vars := by
  intro setup
  have b₀ : setup.blocks 0 = 73281 := by
    show ringDegree * 73281 / ringDegree = 73281
    exact Nat.mul_div_cancel_left _ (by decide)
  have b₁ : setup.blocks 1 = 424534 := by
    show ringDegree * 424534 / ringDegree = 424534
    exact Nat.mul_div_cancel_left _ (by decide)
  have each : ∀ pc, InRange 2 pc → ∀ running : Fin 2 → SlotData StepRelation.keyWidth
      StepRelation.keyPublicFits, (∀ s, (running s).2 ≤ productionLightFoldCap) →
      setup.Laid ⟨pc, running, commitment⟩ ∧
        ((laidSetup setup ⟨pc, running, commitment⟩).params ⟨pc, running, commitment⟩).witnessVars =
          ![26, 27] (freshIndex (⟨pc, running, commitment⟩ : Claims _ _)) := by
    intro pc valid running depths_le
    refine ⟨laid_both setup _ rfl (fun j => ?_) (fun j => ?_) valid depths_le,
      row_both setup _ rfl (by omega) (by omega) (by omega) (by omega) valid depths_le⟩
    · fin_cases j
      · exact (show 5 ≤ setup.blocks 0 by omega)
      · exact (show 5 ≤ setup.blocks 1 by omega)
    · fin_cases j
      · exact (show setup.blocks 0 ≤ 2 ^ 19 by omega)
      · exact (show setup.blocks 1 ≤ 2 ^ 19 by omega)
  refine ⟨rfl, fun r member => ?_⟩
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact ⟨⟨1, fun _ => (defaultSlot, 0), commitment⟩,
      each 1 ⟨le_rfl, by norm_num⟩ _ fun _ => Nat.zero_le _⟩
  · exact ⟨⟨2, fun _ => (defaultSlot, 0), commitment⟩,
      each 2 ⟨by norm_num, le_rfl⟩ _ fun _ => Nat.zero_le _⟩

end NightstreamFPrime.Export.BoundedDepth.FinalVerifier

namespace NightstreamFPrime.Export.BoundedDepth.Shipped

open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier

open scoped NightstreamFPrime.Spec.Compression.Production

variable {application : Lifecycle.Stage1.Application.Program} {ajtai : Ajtai}

/-- The relations of the two packages. -/
def packageRelations (facts : Facts application ajtai) : Fin 2 → Relation :=
  ![lightRelation facts, refreshRelation facts]

/-- The bundle of the two packages for the keys of an identity with their relations. -/
def packageExports (facts : Facts application ajtai) (identity : List F) :
    TerminalBridge.Exports StepRelation.keyRelation ajtai (keys identity (packageRelations facts))
      application.step StepRelation.keyCubeFits :=
  exports facts identity (packageRelations facts) rfl rfl

/-- The completeness bundle of the two packages. -/
def packageComplete (facts : Facts application ajtai) (identity : List F) :
    StepExtend.Complete (packageExports facts identity) :=
  complete facts identity (packageRelations facts) rfl rfl

/-- The setup whose rows are the rows of the packages. -/
def packageSetup (facts : Facts application ajtai) (mode : Mode) (identity : List F)
    (minimum : ℕ) : Setup mode StepRelation.keyWidth StepRelation.keyPublicFits :=
  setup mode ajtai identity (packageRelations facts)
    (fun j => FinalRows.packageRows (packageExports facts identity)
      (packageComplete facts identity) (Fin.ofNat 2 j)) minimum

/-- `rows` and `keyBlocks` hold for the capacity facts. -/
theorem packageSetup_rows (facts : Facts application ajtai) (mode : Mode) (identity : List F)
    (minimum : ℕ) : (packageSetup facts mode identity minimum).keyBlocks = 524288 ∧
      ∀ circuit : Fin 2, ((packageSetup facts mode identity minimum).rows circuit).matrices =
        (FinalRows.packageRows (packageExports facts identity) (packageComplete facts identity)
          circuit).matrices := by
  refine ⟨rfl, fun circuit => ?_⟩
  exact congrArg (fun j => (FinalRows.packageRows (packageExports facts identity)
    (packageComplete facts identity) j).matrices)
    (show Fin.ofNat 2 circuit.val = circuit from Fin.ext (Nat.mod_eq_of_lt circuit.isLt))

/-- `premises` holds for the capacity facts (`FinalRows.premises_of_rows`). -/
theorem packageSetup_premises (facts : Facts application ajtai) (mode : Mode) (identity : List F)
    (minimum : ℕ) : Premises (packageSetup facts mode identity minimum)
      (packageComplete facts identity).packageWidth :=
  FinalRows.premises_of_rows (packageSetup facts mode identity minimum)
    (packageExports facts identity) (packageComplete facts identity)
    (packageSetup_rows facts mode identity minimum).2

end NightstreamFPrime.Export.BoundedDepth.Shipped
