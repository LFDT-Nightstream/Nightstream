import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedLaneForm
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedClaimComplete
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCompactComplete
import tests.V1R.TwoSlotRDirectCloseCompact

/-!
# Variant R at its sizes: the shared step lanes of the compact direct close

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 9, "Shared
lanes". The shared lane of `Proofs.Compression.Fresh.Direct.SharedLane` on each kind's step
circuit of variant R, for any circuits, block and side gadgets: the deployed step circuits and
the ideal ones.

* `rSharedLongest`, `rSharedTerms`: **each kind's C((rSteps children hK params seed circuits B T Ms lays words).cs kind) has a longest term of 7 matrices and no
  empty term**, so `rCompactBundle`'s rounds have degree 8.
* `rSharedMember`: a member of a batch that is a kind's shared lane has polynomials of degree
  at most 7, whatever the number of slots.
* `rSharedSound`: **soundness of sharing at the deployed instance.** If the lane's residuals
  vanish on the batch's rows, every step that is the public-input cells and the witness of a
  slot whose gate holds `1` satisfies the kind's equation system, the one that `LaneChecked`
  asks of each uncertified step.
* `rSharedComplete`: **completeness.** If each slot has the gate `1` and satisfies the kind's
  system, or reads zeros alone, every residual of the lane vanishes.
* `rSharedCount`: **the count.** A shared lane of `2^index` slots is `26 + index` rounds of 7
  elements and 4 named values; each index variable adds 14 elements of `ℤ_q`; and reading the
  public inputs and the gates where they are held adds none. The counts of
  `compactBeforeRefresh` and `compactPastRefresh` stand.
* `rSharedDraws`: the rounds, the degree and the members at `2^7` slots are within the 300 that
  `RDirectCloseCompact` asks.
-/

namespace ProtogaLattice.Tests.TwoSlotRSharedLane

open ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance
  ProtogaLattice.Tests.TwoSlotRSteps ProtogaLattice.Tests.TwoSlotRRun
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompact
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **Each kind's C((rSteps children hK params seed circuits B T Ms lays words).cs kind) of variant R has a longest term of 7 matrices**, whatever the circuits,
the block and the side gadgets. So the bundled sum's rounds of `rCompactBundle` have degree 8,
and so has a batch of shared lanes. -/
theorem rSharedLongest (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (Ms : CircuitKind → SideGadget)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (kind : CircuitKind) :
    ((rSteps children hK params seed circuits B T Ms lays words).cs kind).longest = 7 := by
  cases kind <;> rfl

/-- **No term of a kind's C((rSteps children hK params seed circuits B T Ms lays words).cs kind) of variant R is empty**, so a slot of zeros satisfies the shared
lane's rows. -/
theorem rSharedTerms (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (Ms : CircuitKind → SideGadget)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (kind : CircuitKind) :
    ∀ t ∈ ((rSteps children hK params seed circuits B T Ms lays words).cs kind).terms,
      t.2 ≠ [] := by
  cases kind <;>
  · intro t ht
    change t ∈ [(_, [_, _]), (_, [_]), (_, [_, _, _, _, _, _, _])] at ht
    simp only [List.mem_cons, List.not_mem_nil, or_false] at ht
    rcases ht with rfl | rfl | rfl <;> simp

variable {E : Type} [Field E] [Algebra (ZMod Q) E] {k : ℕ}

/-- **A member of a batch that is a kind's shared lane has polynomials of degree at most 7**,
whatever the number of slots and whatever they read. With every member such and `d = 8`, the
batch has its degree (`SharedLane.degree_of_members`). -/
theorem rSharedMember (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (Ms : CircuitKind → SideGadget)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (kind : CircuitKind)
    {D : DirectBatch E k 4} {A : Fin k → Fin 4 → ℕ → ℕ → E} {j : Fin D.members} {count : ℕ}
    {read : ℕ → Fin (2 ^ 21) → Option ℕ}
    (host : Hosts D A j ((rSteps children hK params seed circuits B T Ms lays words).cs kind)
      count read) :
    (D.lane j).totalDegree ≤ 7 ∧ (D.ccs j).totalDegree ≤ 7 := by
  rw [host.lane, host.ccs, ← rSharedLongest children hK params seed T circuits B Ms lays words
    kind]
  exact ⟨by simp, poly_degree _ j⟩

/-- **Soundness of sharing at the deployed instance.** Member `j` of a batch is the shared lane
of a kind's C((rSteps children hK params seed circuits B T Ms lays words).cs kind) with `count` slots. Slot `t` reads its gate where `unit t` says, its public
input at the cells `cell t`, and its other columns at the cells `block t`, all inside a table of
`2^w` base-field cells. If the lane's residuals vanish on the batch's rows, then every step that
is the public-input cells and the witness of a slot below `count` whose gate holds `1`
satisfies the kind's equation system. This is what `LaneChecked` asks of each uncertified step
of the kind. No claim is added for the public inputs. -/
theorem rSharedSound (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (Ms : CircuitKind → SideGadget)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (kind : CircuitKind)
    {D : DirectBatch E k 4} {A : Fin k → Fin 4 → ℕ → ℕ → E} {j : Fin D.members} {count w : ℕ}
    {unit : ℕ → Option ℕ} {block : ℕ → Fin (2 ^ 21) → ℕ} {cell : ℕ → Fin (4 + 4) → ℕ}
    (host : Hosts D A j ((rSteps children hK params seed circuits B T Ms lays words).cs kind)
      count (readAt (4 + 4) unit block cell))
    (units : ∀ t < count, ∀ x, unit t = some x → x < 2 ^ w)
    (blocks : ∀ t < count, ∀ c, block t c < 2 ^ w) (cells : ∀ t < count, ∀ a, cell t a < 2 ^ w)
    (W : ℕ → ZMod Q) (rows : count * 2 ^ (6 + 20) ≤ 2 ^ D.n)
    (cleared : ∀ i < 2 ^ D.n, D.residual (D.ccs j)
      (D.columns w (fun x => algebraMap (ZMod Q) E (W x)) A) i = 0)
    (steps : List ((Fin (4 + 4) → ZMod Q) × (Fin (2 ^ 21) → ZMod Q)))
    (held : ∀ e ∈ steps, ∃ t < count, (unit t).elim 1 W = 1 ∧
      e = (fun a => W (cell t a), slotWit W (readAt (4 + 4) unit block cell) t)) :
    ∀ e ∈ steps, ((rScheme children hK params seed circuits B T Ms lays words).steps
      kind).step.system.Sat e.1 e.2 :=
  steps_sat (C := ((rSteps children hK params seed circuits B T Ms lays words).cs kind)) host
    (show 4 + 4 < 2 ^ 21 by decide) units blocks cells W rows cleared steps held

/-- **Completeness of sharing at the deployed instance.** If every slot below `count` either
has the gate `1` and satisfies the kind's equation system at what it reads, or reads zeros
alone, then every residual of the lane vanishes on every row. -/
theorem rSharedComplete (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (Ms : CircuitKind → SideGadget)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (kind : CircuitKind)
    {D : DirectBatch E k 4} {A : Fin k → Fin 4 → ℕ → ℕ → E} {j : Fin D.members} {count w : ℕ}
    {read : ℕ → Fin (2 ^ 21) → Option ℕ}
    (host : Hosts D A j ((rSteps children hK params seed circuits B T Ms lays words).cs kind)
      count read)
    (fits : ∀ t < count, ∀ c x, read t c = some x → x < 2 ^ w) (W : ℕ → E)
    (sat : ∀ t < count, ((∀ c : Fin (2 ^ 21), c.val = 0 → slotVal W read t c = 1) ∧
        ((rSteps children hK params seed circuits B T Ms lays words).cs kind).toSystem.Sat
          (slotPub ((rSteps children hK params seed circuits B T Ms lays words).cs kind)
            (show 4 + 4 < 2 ^ 21 by decide) W read t) (slotWit W read t)) ∨
      ∀ c, slotVal W read t c = 0) (i : ℕ) :
    D.residual (D.lane j) (D.columns w W A) i = 0 ∧
      D.residual (D.ccs j) (D.columns w W A) i = 0 :=
  cleared_of_sat host (show 4 + 4 < 2 ^ 21 by decide) fits W
    (rSharedTerms children hK params seed T circuits B Ms lays words kind) sat i

/-- **The count of the shared lanes.** Before the first refresh a shared lane of `2^index`
slots is `26 + index` rounds of the one sum-check, of 7 elements a round for a batch of degree
8, and 4 named values beside the closing lane's 4. Each index variable adds one round, 14
elements of `ℤ_q`, and the public inputs and the gates add none, since the lane reads them
where the closing lane holds them. A run of one step is the lane with no index variable. Past
the first refresh the lanes of `2^7` slots are 33 rounds, and the count is `679 + 224 a`
whatever the number of uncertified steps. -/
theorem rSharedCount (index main a : ℕ) :
    (compactBeforeRefresh index main).sumRounds = (6 + 20) + index ∧
      (compactBeforeRefresh index main).roundElements = 7 ∧
      (compactBeforeRefresh index main).named = 4 + 4 ∧
      (compactBeforeRefresh index main).elements =
        (compactBeforeRefresh 0 main).elements + 2 * (index * 7) ∧
      (compactBeforeRefresh index main).elements = 391 + 14 * index + 4 * main ∧
      compactBeforeRefresh 0 22 = compactOneStep ∧
      (compactPastRefresh a).sumRounds = (6 + 20) + 7 ∧
      (compactPastRefresh a).named = 3 * 4 + a * (2 * 4) ∧
      (compactPastRefresh a).elements = 679 + 224 * a := by
  refine ⟨rfl, rfl, rfl, ?_, (compactBeforeRefresh_elements index main).1, rfl, rfl, ?_,
    (compactPastRefresh_elements a).1⟩
  · simp only [CompactShape.elements, compactBeforeRefresh]
    ring
  · simp only [compactPastRefresh]
    ring

/-- **The draws at the deployed sizes.** A batch of three members of `2^7` slots has 33 rounds
and degree 8, and `33 + 8 + 3` is within the 300 that `RDirectCloseCompact` asks of the rounds,
the degree and the members together. The index variables are 7 of the 44. -/
theorem rSharedDraws : (6 + 20) + 7 + 8 + 3 = 44 ∧ 44 ≤ 300 ∧ 64 + 1 ≤ 2 ^ 7 := by
  decide

end ProtogaLattice.Tests.TwoSlotRSharedLane

#audit_axioms ProtogaLattice.Tests.TwoSlotRSharedLane.rSharedLongest
#audit_axioms ProtogaLattice.Tests.TwoSlotRSharedLane.rSharedTerms
#audit_axioms ProtogaLattice.Tests.TwoSlotRSharedLane.rSharedMember
#audit_axioms ProtogaLattice.Tests.TwoSlotRSharedLane.rSharedSound
#audit_axioms ProtogaLattice.Tests.TwoSlotRSharedLane.rSharedComplete
#audit_axioms ProtogaLattice.Tests.TwoSlotRSharedLane.rSharedCount
#audit_axioms ProtogaLattice.Tests.TwoSlotRSharedLane.rSharedDraws
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.aeval_linPoly
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.aeval_colVar
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.div_slot
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.mod_slot
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.column_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.column_live
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.eval_termComb_zero
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.lane_residual
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.residual_live
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.residual_idle
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.residual_pad
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.sat_of_cleared
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.cleared_of_sat
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.slotVal_algebraMap
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.sat_base
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.slotPub_readAt
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.slotVal_readAt_zero
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.readAt_fits
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.sat_routed
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.steps_sat
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.poly_degree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.degree_of_members
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.form_split
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.form_slots
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.mle_point
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.form_eval
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.block_eval
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.slots_eval
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.form_eval_block
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.SharedLane.draws_index
#audit_axioms ProtogaLattice.Compression.Game.codedSumcheck_complete
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.compactMainGame_complete
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.sharedGame_complete
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.sharedGame_complete_prob
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.derived_encodes_rounds
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.DirectBatch.inner_degree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.DirectBatch.rounds_eq_factor
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.DirectBatch.cofactor_natDegree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.quotient_encodes_rounds
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.argument_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.game_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact.game_complete_prob
