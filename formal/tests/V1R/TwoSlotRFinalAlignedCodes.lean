import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenSolvedTable
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedImage
import tests.V1R.TwoSlotRFinalAlignedWitness
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the canonical codes of the game of the register of degree 4 on an
aligned map are within bounds and faithful

Decision records: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`,
section 1, and `paper/decisions/DR-051-final-proof-size-reduction.md`, section 20.

`tests/V1R/TwoSlotRDirectCloseCanonicalCodes.lean` and `tests/V1R/TwoSlotRFinalWitness.lean`
prove, for the first register, that its canonical codes are within bounds and read every
prover within the bounds of the final verifier. Here are the same theorems for `v1AlignedCodes`,
the canonical codes of the game of `v1AlignedSolved`.

* `v1AlignedSolved_reads`, `v1AlignedCut`: **the game does not read a main table from cell
  `2^29` on**, and the relabelling that cuts each main table there.
* `v1AlignedMessageCodes_total`: every coin, round message and sent message is sized.
* `v1AlignedBitCodes_within`: **every node is at most `2^35 + 129` bits wide and the game is
  at most 138 nodes deep.**
* `V1AlignedCanonicalCodes`, `v1AlignedCanonicalCodes`: **what makes the codes canonical.**
* `v1AlignedCodes_prints_of_sized`: every family of sized provers is printed within some
  profile.
* `v1AlignedCodes_faithful`: **the codes read every prover within the bounds of the final
  verifier.**
-/

namespace ProtogaLattice.Tests.TwoSlotRFinalAlignedCodes

open Finset Equiv ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSteps
  ProtogaLattice.Tests.TwoSlotRRun ProtogaLattice.Tests.TwoSlotRIdeal
  ProtogaLattice.Tests.TwoSlotRNonVacuity
  ProtogaLattice.Tests.TwoSlotRTransferPremises
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseTransfer
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAligned
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedHonest
  ProtogaLattice.Tests.TwoSlotRBlockFit
  ProtogaLattice.Tests.TwoSlotRFinalComposition
  ProtogaLattice.Exec.Poseidon2.Pinned ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Claims ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedTransfer
  ProtogaLattice.Tests.TwoSlotRFinalAlignedSolved
  ProtogaLattice.Tests.TwoSlotRFinalAlignedMilestone
  ProtogaLattice.Tests.TwoSlotRFinalWitness ProtogaLattice.Tests.TwoSlotRFinalAlignedWitness
  ProtogaLattice.Tests.TwoSlotRDirectCloseTableCut ProtogaLattice.Compression.Game.Interaction
  ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus


/-- **The game of the register does not read a main table from cell `2^29` on**: the map that
cuts the main table there keeps the body, the depths, the first `2^29` cells of the table
committed with the main message and the four sums (`hiddenSolved_reads`,
`Solved.Reads.moved`). -/
theorem v1AlignedSolved_reads (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase) (seed : List UInt8) :
    (v1AlignedSolved base circuits B lays words s bases seed).Reads fun _ m => (m.1, cutTable 29 m.2) :=
  DirectCloseCoin.Solved.Reads.moved
    (hiddenSolved_reads _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _) _ _

/-- The same for the game around the argument with the clear part without the points. -/
theorem v1Reduced_reads (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase) (seed : List UInt8) :
    (v1Reduced base circuits B lays words s bases seed).Reads fun _ m => (m.1, cutTable 29 m.2) :=
  ⟨(v1AlignedSolved_reads base circuits B lays words s bases seed).body, (v1AlignedSolved_reads base circuits B lays words s bases seed).argument⟩

/-- **The relabelling of the register's game that cuts each main table at `2^29`.** -/
noncomputable def v1AlignedCut (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase) (seed : List UInt8) :
    Relabel (v1Reduced base circuits B lays words s bases seed).game :=
  (v1Reduced base circuits B lays words s bases seed).relabel _ (v1Reduced_reads base circuits B lays words s bases seed)

theorem fieldCode_total (e : Fq2 Q 2) : fieldCode.Sized e :=
  ⟨trivial, trivial, trivial⟩

/-- **Every coin, round message and sent message of the register's game is sized.** -/
theorem v1AlignedMessageCodes_total (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase) (seed : List UInt8) :
    (v1AlignedMessageCodes base circuits B lays words s bases seed).Total where
  spot _ := ⟨fun _ => trivial, fun _ => trivial⟩
  field := fieldCode_total
  head _ _ _ _ := fieldCode_total _
  tail _ _ _ _ _ := fieldCode_total _
  sent _ := ⟨⟨fun _ _ => fieldCode_total _, fun _ => fieldCode_total _,
      fun _ _ _ => fieldCode_total _⟩,
    ⟨fun _ => fieldCode_total _, fun _ _ => fieldCode_total _⟩,
    fun _ _ => fieldCode_total _, fun _ _ => fieldCode_total _, fun _ _ => fieldCode_total _⟩

/-- **Every node of the register's game is at most `2^35 + 129` bits wide, and the game is
at most 138 nodes deep**: the main message with its bit is the widest node, and the depth is
five nodes, the mixing challenge, four challenges, the sum-check of 33 rounds in two phases
with the element between them, the sent values, and the main sum-check of 29 rounds with its
two challenges. -/
theorem v1AlignedBitCodes_within (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase) (seed : List UInt8) :
    BitCodes.Within _ (v1AlignedBitCodes base circuits B lays words s bases seed) (2 ^ 35 + 129) 138 := by
  have hosted := s.le
  have first : 1 + firstCode.width ≤ 2 ^ 35 + 129 := by rw [firstCode_width]; norm_num
  have main : 1 + mainCode.width ≤ 2 ^ 35 + 129 := by rw [mainCode_width]; norm_num
  have spot : ((BitCode.vec baseCode 134).prod (BitCode.vec baseCode 134)).width ≤
      2 ^ 35 + 129 := by simp [baseCode]
  have point : 21 * fieldCode.width ≤ 2 ^ 35 + 129 := by rw [fieldCode_width]; norm_num
  have alpha : 33 * fieldCode.width ≤ 2 ^ 35 + 129 := by rw [fieldCode_width]; norm_num
  have wide : 2 * fieldCode.width ≤ 2 ^ 35 + 129 := by rw [fieldCode_width]; norm_num
  have head : (BitCode.vec fieldCode 4).width ≤ 2 ^ 35 + 129 := by
    rw [BitCode.vec_width, fieldCode_width]; norm_num
  have tail : (BitCode.vec fieldCode 3).width ≤ 2 ^ 35 + 129 := by
    rw [BitCode.vec_width, fieldCode_width]; norm_num
  have sent : (v1AlignedMessageCodes base circuits B lays words s bases seed).sent.width ≤ 2 ^ 35 + 129 := by
    show (((BitCode.vec (BitCode.vec fieldCode 4) 3).prod ((BitCode.vec fieldCode 2).prod
      (BitCode.vec (BitCode.vec (BitCode.vec fieldCode 4) 2) s.hosted))).prod
      (((BitCode.vec fieldCode 3).prod (BitCode.vec (BitCode.vec fieldCode 2) s.hosted)).prod
        ((BitCode.vec (BitCode.vec fieldCode 4) 2).prod
          ((BitCode.vec (BitCode.vec fieldCode 2) s.hosted).prod
            (BitCode.vec (BitCode.vec fieldCode 4) s.hosted))))).width ≤ _
    simp only [BitCode.prod_width, BitCode.vec_width, fieldCode_width]
    omega
  exact DirectCloseCoin.Solved.bitCodes_within (v1AlignedMessageCodes base circuits B lays words s bases seed) (n := 33)
    (fun _ => le_of_eq rfl) first main spot point alpha wide (fun _ _ => head)
    (fun _ _ _ => tail) sent

/-- **What makes the codes of the register's game canonical.** At every base list, block,
shape, aligned map and seed, with `K` the codes of the nodes:

* a sized move is read back from its code;
* two lists of sized events with one view are equal;
* a position's code has at most `138 (2^35 + 130) + 1` bits, an event's and a move's are that
  and a constant more, and a view of `n` events has at most `n` events' bits;
* the view of no event is the empty string, and the view of a list is its events' codes in
  order, so the view holds the events and nothing of a later move;
* every sized move is read by the decoder. -/
def V1AlignedCanonicalCodes : Prop :=
  ∀ (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase) (seed : List UInt8),
    (∀ m, BitCodes.SizedMove (v1AlignedBitCodes base circuits B lays words s bases seed) queryCode BitCode.unit m →
      (v1AlignedCodes base circuits B lays words s bases seed).move
        (BitCodes.moveBits (v1AlignedBitCodes base circuits B lays words s bases seed) queryCode BitCode.unit m) = some m) ∧
    (∀ es es',
      (∀ e ∈ es, BitCodes.SizedEvent (v1AlignedBitCodes base circuits B lays words s bases seed) blockCode e) →
      (∀ e ∈ es', BitCodes.SizedEvent (v1AlignedBitCodes base circuits B lays words s bases seed) blockCode e) →
      (v1AlignedCodes base circuits B lays words s bases seed).view es = (v1AlignedCodes base circuits B lays words s bases seed).view es' → es = es') ∧
    (∀ p, (BitCodes.pos _ (v1AlignedBitCodes base circuits B lays words s bases seed) p).length ≤
      138 * (2 ^ 35 + 130) + 1) ∧
    (∀ es, ((v1AlignedCodes base circuits B lays words s bases seed).view es).length ≤
      es.length * (2 ^ 35 + 1155 + 138 * (2 ^ 35 + 130))) ∧
    (∀ m, (BitCodes.moveBits (v1AlignedBitCodes base circuits B lays words s bases seed) queryCode BitCode.unit m).length ≤
      1028 + 138 * (2 ^ 35 + 130)) ∧
    (v1AlignedCodes base circuits B lays words s bases seed).view [] = [] ∧
    (∀ es es', (v1AlignedCodes base circuits B lays words s bases seed).view (es ++ es') =
      (v1AlignedCodes base circuits B lays words s bases seed).view es ++ (v1AlignedCodes base circuits B lays words s bases seed).view es') ∧
    ∀ m, BitCodes.SizedMove (v1AlignedBitCodes base circuits B lays words s bases seed) queryCode BitCode.unit m →
      ∃ bits, (v1AlignedCodes base circuits B lays words s bases seed).move bits = some m

theorem v1AlignedCanonicalCodes : V1AlignedCanonicalCodes := by
  intro base circuits B lays words s fbase tbase bases seed
  have within := v1AlignedBitCodes_within base circuits B lays words s bases seed
  refine ⟨fun m sized => BitCodes.readMove_moveBits _ _ _ sized,
    BitCodes.view_injective _ _, BitCodes.pos_length_le _ _ within, fun es => ?_, fun m => ?_,
    rfl, BitCodes.view_append _ _, fun m sized => BitCodes.codes_reads _ _ _ _ sized⟩
  · refine (BitCodes.view_length_le _ blockCode within es).trans (le_of_eq ?_)
    unfold BitCodes.eventBound
    rw [blockCode_width]
    norm_num
  · refine (BitCodes.moveBits_length_le _ queryCode BitCode.unit within m).trans (le_of_eq ?_)
    rw [queryCode_width, BitCode.unit_width]
    norm_num

/-- **Every family of sized provers of the register's game is printed within some profile at
the canonical codes.** The profile's machine is a table of the family's moves. -/
theorem v1AlignedCodes_prints_of_sized (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase) (tape : ℕ)
    (prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (v1AlignedSolved base circuits B lays words s bases seed).game Unit)
    (sized : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool) es m,
      Restorer.Plays (prover (List.ofFn z) r) es m →
        (∀ e ∈ es, BitCodes.SizedEvent (v1AlignedBitCodes base circuits B lays words s bases (List.ofFn z)) blockCode e) ∧
        BitCodes.SizedMove (v1AlignedBitCodes base circuits B lays words s bases (List.ofFn z)) queryCode BitCode.unit m) :
    ∃ profile : MachineProfile,
      Restorer.Prints profile tape (v1AlignedCodes base circuits B lays words s bases) prover :=
  BitCodes.exists_prints_of_sized (fun seed => v1AlignedBitCodes base circuits B lays words s bases seed) queryCode blockCode
    BitCode.unit tape prover sized

/-- **The canonical codes of the register's game are faithful within the bounds of the final
verifier**, at every seed: a step count below `q` and depths within `v1Sized`. The
relabelling cuts each main table at `2^29` cells, which the game does not read
(`v1AlignedSolved_reads`). Every move at a position within the bounds is read once its table
is cut, and two lists of events at such positions with one view are equal. -/
theorem v1AlignedCodes_faithful (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    {fbase tbase : ℕ} (bases : AlignedBases s.hosted fbase tbase) (seed : List UInt8) :
    (v1AlignedCodes base circuits B lays words s bases seed).Faithful
      (Argued.FinalWithin (σ := fieldPermutation) (v1Reduced base circuits B lays words s bases) v1Sized seed) := by
  have total := v1AlignedMessageCodes_total base circuits B lays words s bases seed
  have argument := fun pl f point m batch =>
    DirectCloseCoin.Solved.argumentCodes_total total pl f point m batch
  have sizedPos : ∀ p, Argued.FinalWithin (σ := fieldPermutation) (v1Reduced base circuits B lays words s bases) v1Sized
      seed p →
      BitCodes.SizedPos _ (v1AlignedBitCodes base circuits B lays words s bases seed)
        (Relabel.pos _ (v1AlignedCut base circuits B lays words s bases seed) p) := fun p within =>
    DirectCloseCoin.Argued.sizedPos_relabel total.spot total.field argument _
      (v1Reduced_reads base circuits B lays words s bases seed) p
      (DirectCloseCoin.Argued.PosOn.mono
        (fun (f : V1First) (small : f.1 < Q) =>
          (firstCode_sized f).mpr (small.trans_le modulus_le))
        (fun _ (m : Slots ℕ × (ℕ → ZMod Q)) _ (depths : v1Sized m.1) =>
          (mainCode_sized_cut m).mpr
            ⟨(depths .light).trans_lt (by norm_num [Params.TwoSlot.cap]),
              (depths .refresh).trans_lt (by norm_num [Params.TwoSlot.cap])⟩) p within)
  refine ⟨v1AlignedCut base circuits B lays words s bases seed, fun m on => ?_, fun es es' sized sized' =>
    BitCodes.view_injective _ blockCode es es' (fun e member => ?_) fun e member => ?_⟩
  · refine BitCodes.codes_reads _ _ _ _ ?_
    cases m with
    | query t => exact queryCode_total t
    | restore p => exact sizedPos p on
    | name p a => exact ⟨sizedPos p on, trivial⟩
  all_goals
    have at' := (by assumption : ∀ e ∈ _, Restorer.Event.On _ e) e member
    cases e with
    | answer u => exact blockCode_total u
    | coins p c =>
      obtain ⟨p₀, within, rfl⟩ := at'
      exact ⟨sizedPos p₀ within,
        (DirectCloseCoin.Argued.gameCodes_drawsTotal
          (A := v1Reduced base circuits B lays words s bases seed) total.spot total.field
          argument).drawn
          _ _ _ c⟩

end ProtogaLattice.Tests.TwoSlotRFinalAlignedCodes

#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedCodes.v1AlignedSolved_reads
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedCodes.v1Reduced_reads
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedCodes.fieldCode_total
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedCodes.v1AlignedMessageCodes_total
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedCodes.v1AlignedBitCodes_within
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedCodes.v1AlignedCanonicalCodes
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedCodes.v1AlignedCodes_prints_of_sized
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalAlignedCodes.v1AlignedCodes_faithful
