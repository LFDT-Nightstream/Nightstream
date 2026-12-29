import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedParts
import tests.V1R.TwoSlotRFinalFreeSeparated
import tests.Meta.AxiomAudit

/-!
# The two-slot IVC at the v1 sizes: the top soundness statement

Decision record: `paper/decisions/DR-052-two-slot-ivc-sound.md`.

One conditional theorem for the final verifier of the two-slot IVC of variant R at the v1
sizes with nine refresh children and the key of `2^20` ring elements, for the register of
the game on any first table. Classical adversaries. No zero knowledge.

* `V1FinalParts`: **the parts of the final proof that are not Lean definitions yet**
  (`Argued.FinalParts`): the two commitments, the opening argument, the key, the tags and
  the decoder of the proof string.
* `Argued.Reduction`: the objects that the assumed statements name: the codes of the
  committed game, the relaxed openings, the predicate of a solution, the rewinding strategy,
  the two classes of printed provers, and the error terms.
* `v1Budget`, `v1Restorations`, `v1Attack`: **the budget of the error terms, the number of
  restorations and the profile of the adversary.**
* `budget_arithmetic`, `v1Budget_bound`, `bound_le_of_within`: **the arithmetic**: the bound
  at the budget is `445840 / 2^119`, and error terms within the budget give a bound of at
  most `2^−100`.
* `cap_arithmetic`, `restorations_le_of_target`: the target caps the restorations at 7280,
  whatever the other numbers.
* `two_slot_ivc_sound`: **the theorem.**
* `V1RTwoSlotIvcSound`, `v1RTwoSlotIvcSound`: the same statement as a proposition, for the
  status table.
* `two_slot_ivc_sound_of_separated`: the separated milestone at the profile and the number
  of restorations of the theorem, with error terms within the budget, gives the bound.
* `v1Attack_time`, `v1Attack_weak_printer`: the profile has the time of the separated
  milestone's floor, and it admits a machine that prints an accepted honest proof with
  positive probability where one honest proof has at most `2^64 − 14` bits.

What is assumed. The four hypotheses `table`, `opening`, `fs` and `lift` are not proved, and
`budget` asks seven numbers of them. No evidence supports any of the seven at its number.
That the five hold together is not provable here and is the assumption. The parts of
`V1FinalParts` are parameters: nothing says that they are succinct, binding or the 80,000 B
object.
-/

namespace ProtogaLattice.Tests.TwoSlotIvcSound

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
  ProtogaLattice.Tests.TwoSlotRFinalFreeSolved
  ProtogaLattice.Tests.TwoSlotRFinalFreeMilestone
  ProtogaLattice.Tests.TwoSlotRFinalWitness ProtogaLattice.Tests.TwoSlotRFinalFreeWitness
  ProtogaLattice.Tests.TwoSlotRFinalFreeCodes ProtogaLattice.Tests.TwoSlotRFinalNonVacuity
  ProtogaLattice.Tests.TwoSlotRDirectCloseTableCut ProtogaLattice.Tests.TwoSlotRFinalFreeHonest
  ProtogaLattice.Tests.TwoSlotRFinalFreeDegenerate
  ProtogaLattice.Tests.TwoSlotRFinalFreeSeparated ProtogaLattice.Compression.Game.Interaction
  ProtogaLattice.RoK.PermQuery

open ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **The budget of DR-052**: a Fiat-Shamir factor of 2 and error `2^−101`, an extraction
error `2^−113`, a setup loss `2^−105`, a kernel term `2^−105`, a table-game bound `2^−104`
and a lift error `2^−105`. Each is an assumption. -/
noncomputable def v1Budget : ErrorTerms :=
  ⟨2, 1 / 2 ^ 101, 1 / 2 ^ 113, 1 / 2 ^ 105, 1 / 2 ^ 105, 1 / 2 ^ 104, 1 / 2 ^ 105⟩

/-- **The restorations of the committed game's provers**: 72, the count of the honest family
(`v1_free_truncated_honest`). -/
def v1Restorations : ℕ := 72

/-- **The profile of the adversary**: a control of `2^64`, and `n + 2` expected transitions
and coins on an input of `n` bits. -/
noncomputable def v1Attack : MachineProfile :=
  ⟨2 ^ 64, Polynomial.X + 2, Polynomial.X + 2⟩

/-- **The arithmetic of the budget, in units of one stage error `u`.** With a factor between
0 and 2, an inner sum of at most `91848 u` and a Fiat-Shamir error of at most `262144 u`,
the bound is at most `524288 u`. -/
theorem budget_arithmetic (u slack fserr εopen δsetup kernel table lifterr : ℝ) (unit : 0 ≤ u)
    (factor : 0 ≤ slack) (hslack : slack ≤ 2) (hfserr : fserr ≤ 262144 * u)
    (hεopen : εopen ≤ 64 * u) (hδsetup : δsetup ≤ 16384 * u) (hkernel : kernel ≤ 16384 * u)
    (htable : table ≤ 32768 * u) (hlifterr : lifterr ≤ 16384 * u) :
    slack * ((73 * (εopen + 72 * u) + δsetup) + kernel + table + lifterr) + fserr ≤
      524288 * u := by
  have inner : (73 * (εopen + 72 * u) + δsetup) + kernel + table + lifterr ≤ 91848 * u := by
    linarith
  have scaled : slack * ((73 * (εopen + 72 * u) + δsetup) + kernel + table + lifterr) ≤
      2 * (91848 * u) := by
    by_cases sign : 0 ≤ (73 * (εopen + 72 * u) + δsetup) + kernel + table + lifterr
    · exact (mul_le_mul_of_nonneg_right hslack sign).trans
        (mul_le_mul_of_nonneg_left inner zero_le_two)
    · exact (mul_nonpos_of_nonneg_of_nonpos factor (not_le.mp sign).le).trans (by positivity)
  linarith

/-- **The bound at the budget is `445840 / 2^119`.** -/
theorem v1Budget_bound :
    finalBound v1Budget.slack v1Budget.fserr v1Budget.εopen v1Budget.δsetup v1Budget.kernel
      v1Budget.table v1Budget.lifterr (List.replicate 72 (1 / 2 ^ 119)) v1Restorations =
      445840 / 2 ^ 119 := by
  simp only [finalBound, v1Budget, v1Restorations, List.sum_replicate, nsmul_eq_mul]
  norm_num

/-- **Error terms within the budget give a bound of at most `2^−100`** at 72 restorations
and the 72 stages of `2^−119`, for a factor that is not negative. -/
theorem bound_le_of_within (e : ErrorTerms) (factor : 0 ≤ e.slack)
    (within : e.Within v1Budget) :
    finalBound e.slack e.fserr e.εopen e.δsetup e.kernel e.table e.lifterr
      (List.replicate 72 (1 / 2 ^ 119)) v1Restorations ≤ 1 / 2 ^ 100 := by
  obtain ⟨slack, fserr, εopen, δsetup, kernel, table, lifterr⟩ := within
  simp only [v1Budget] at slack fserr εopen δsetup kernel table lifterr
  simp only [finalBound, v1Restorations, List.sum_replicate, nsmul_eq_mul]
  have arithmetic := budget_arithmetic (1 / 2 ^ 119) e.slack e.fserr e.εopen e.δsetup e.kernel
    e.table e.lifterr (by positivity) factor slack (fserr.trans_eq (by norm_num))
    (εopen.trans_eq (by norm_num)) (δsetup.trans_eq (by norm_num))
    (kernel.trans_eq (by norm_num)) (table.trans_eq (by norm_num))
    (lifterr.trans_eq (by norm_num))
  refine (le_of_eq ?_).trans (arithmetic.trans_eq (by norm_num))
  push_cast
  ring

/-- **The arithmetic of the cap, in units of one stage error `u`.** With a factor of at
least 1 and no negative term, a bound of at most `524288 u` over 72 stages of `u` forces
`(n + 1) · 72 ≤ 524288`. -/
theorem cap_arithmetic (u slack fserr εopen δsetup kernel table lifterr steps : ℝ)
    (unit : 0 < u) (count : 0 ≤ steps) (factor : 1 ≤ slack) (hfserr : 0 ≤ fserr)
    (hεopen : 0 ≤ εopen) (hδsetup : 0 ≤ δsetup) (hkernel : 0 ≤ kernel) (htable : 0 ≤ table)
    (hlifterr : 0 ≤ lifterr)
    (below : slack * ((steps * (εopen + 72 * u) + δsetup) + kernel + table + lifterr) + fserr ≤
      524288 * u) : steps * 72 ≤ 524288 := by
  have stage : steps * (72 * u) ≤
      (steps * (εopen + 72 * u) + δsetup) + kernel + table + lifterr := by
    nlinarith [mul_nonneg count hεopen]
  have nonneg : 0 ≤ steps * (72 * u) := by positivity
  have scaled : steps * (72 * u) ≤
      slack * ((steps * (εopen + 72 * u) + δsetup) + kernel + table + lifterr) :=
    (le_mul_of_one_le_left nonneg factor).trans
      (mul_le_mul_of_nonneg_left stage (zero_le_one.trans factor))
  have total : (steps * 72) * u ≤ 524288 * u := by linarith
  exact le_of_mul_le_mul_right total unit

/-- **The target caps the restorations at 7280.** With a Fiat-Shamir factor of at least 1
and no negative error term, a bound of at most `2^−100` over the 72 stages of `2^−119`
forces `n ≤ 7280`: the stage term alone is `(n + 1) · 72 / 2^119`. -/
theorem restorations_le_of_target (e : ErrorTerms) (n : ℕ) (factor : 1 ≤ e.slack)
    (fserr : 0 ≤ e.fserr) (εopen : 0 ≤ e.εopen) (δsetup : 0 ≤ e.δsetup) (kernel : 0 ≤ e.kernel)
    (table : 0 ≤ e.table) (lifterr : 0 ≤ e.lifterr)
    (below : finalBound e.slack e.fserr e.εopen e.δsetup e.kernel e.table e.lifterr
      (List.replicate 72 (1 / 2 ^ 119)) n ≤ 1 / 2 ^ 100) : n ≤ 7280 := by
  simp only [finalBound, List.sum_replicate, nsmul_eq_mul] at below
  have scaled := cap_arithmetic (1 / 2 ^ 119) e.slack e.fserr e.εopen e.δsetup e.kernel e.table
    e.lifterr ((n + 1 : ℕ) : ℝ) (by positivity) (Nat.cast_nonneg _) factor fserr εopen δsetup
    kernel table lifterr ((le_of_eq (by push_cast; ring)).trans (below.trans_eq (by norm_num)))
  have natural : (n + 1) * 72 ≤ 524288 := by exact_mod_cast scaled
  omega

section Parts

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap)
  (s : AccShape) (host : Hosts μ s)

/-- **The parts of the final proof that are parameters, at the v1 sizes with nine
children**, for one base list, pair of step circuits, block, layouts, words, aligned map and
shape: `Argued.FinalParts` for the register of the game on any first table and the bound
`v1Sized`. Its fields are the type of keys and of the two commitments, `commit₁`, `commit₂`,
`argue`, `key`, `tag` and the decoder `cod`. -/
abbrev V1FinalParts : Type 1 :=
  Argued.FinalParts (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host)
    v1Sized

variable {base circuits B lays words μ s host}

instance V1FinalParts.nonempty₁ (P : V1FinalParts base circuits B lays words μ s host) :
    Nonempty P.Com₁ :=
  P.inhabited₁

instance V1FinalParts.nonempty₂ (P : V1FinalParts base circuits B lays words μ s host) :
    Nonempty P.Com₂ :=
  P.inhabited₂

/-- **Soundness of the two-slot IVC at the v1 sizes, conditional on four assumed statements
at a numeric budget.**

The object. The final verifier `Argued.directCloseFinalVerify` of the register of the game
on any first table (`v1FreeReduced`), at the deployed instance of variant R with nine
refresh children and the key of `2^20` ring elements (`v1Scheme`), on the fixed Poseidon2
permutation `fieldPermutation`, for every base list, pair of step circuits, block, layouts,
words, aligned map and shape that the map hosts. The commitments, the opening argument, the
key, the tags and the decoder are the parameters `P`.

The adversary. Every classical machine that `v1Attack` admits: a control of at most `2^64`
and at most 258 expected transitions and 258 coins on the 256 bits of a seed. It reads a
uniform 32-byte seed and its coins and prints bits. It has no oracle.

The hypotheses, none of them proved.

* `table`: the bound `X.table` on the table game at the canonical codes `v1FreeCodes`, for
  provers that a machine within `X.attackT` prints (`TableGameSound`).
* `opening`: the opening assumption with a second commitment after the first coins
  (`two_checkpoint_opening_assumption`). It extends ePrint 2026/1983, Theorem 10.45, and is
  not that theorem.
* `fs`: the Fiat-Shamir step at the fixed permutation, at 72 restorations
  (`fiat_shamir_fixed`). A heuristic.
* `lift`: the lift from the committed game to the table game at the map of the two trees
  (`Argued.direct_close_aligned_lift`). An unfinished proof.
* `budget`: the seven error terms are within `v1Budget`. No evidence supports any of the
  seven at its number.

The conclusion. The probability, over the seed and the coins, that the machine prints a
proof string that the final verifier accepts for a statement with no valid run of the
application (`Argued.FinalBreak`) is at most `2^−100`.

What it does not say. It excludes no parts: for parts whose verifier rejects everything the
conclusion holds with nothing assumed, and what excludes them is the honest side of
`V1FreeSeparatedMilestone`. That the five hypotheses hold together for parts that accept an
honest proof is not proved. The honest prover is not shown to be a machine that `v1Attack`
admits. Nothing here is zero knowledge, and no adversary is quantum. -/
theorem two_slot_ivc_sound (P : V1FinalParts base circuits B lays words μ s host)
    (X : Argued.Reduction P)
    (table : TableGameSound
      (fun seed => (v1FreeSolved base circuits B lays words μ s host seed).game)
      (v1FreeCodes base circuits B lays words μ s host) X.attackT fieldPermutation X.table)
    (opening : two_checkpoint_opening_assumption P.protocol P.key
      (fun _ : Unit => answer fieldPermutation) X.rel X.Solves X.tree X.εopen X.δsetup X.codes
      X.kernel X.strategy)
    (fs : fiat_shamir_fixed P.protocol P.key P.tag P.cod (answer fieldPermutation)
      (Argued.FinalBad (σ := fieldPermutation)
        (v1FreeReduced base circuits B lays words μ s host))
      X.codes v1Attack X.attackC v1Restorations X.slack X.fserr)
    (lift : Argued.direct_close_aligned_lift (σ := fieldPermutation)
      (v1FreeReduced base circuits B lays words μ s host) v1Sized P.commit₁ P.commit₂ P.argue
      P.key X.codes (v1FreeCodes base circuits B lays words μ s host) X.strategy X.attackC
      X.attackT v1Restorations X.tableRestorations X.lifterr)
    (budget : (X.terms v1Restorations).Within v1Budget)
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : v1Attack.Admits bits Adv) :
    ((evidenceChance 32 Adv (Argued.FinalBreak (σ := fieldPermutation)
        (v1FreeReduced base circuits B lays words μ s host) v1Sized P.commit₁ P.commit₂ P.argue
        P.key P.tag P.cod) : ℚ) : ℝ) ≤ 1 / 2 ^ 100 :=
  (v1_free_final_composition base circuits B lays words μ s host P.commit₁ P.commit₂ P.argue
    P.key P.tag P.cod X.codes (v1FreeCodes base circuits B lays words μ s host) X.rel X.Solves
    X.strategy X.kernel v1Attack X.attackC X.attackT table opening fs
    (Argued.explained_path_lift_of_direct_close_aligned (σ := fieldPermutation)
      (v1FreeReduced base circuits B lays words μ s host) v1Sized P.commit₁ P.commit₂ P.argue
      P.key X.codes (v1FreeCodes base circuits B lays words μ s host) X.rel X.strategy X.attackC
      X.attackT lift) Adv admitted).trans
    (bound_le_of_within (X.terms v1Restorations) (zero_le_one.trans fs.1) budget)

/-- **The separated milestone at the profile and the restorations of the theorem gives its
bound**, where the error terms are within the budget. The honest side, the floor and the
milestone's own target are not read. -/
theorem two_slot_ivc_sound_of_separated (P : V1FinalParts base circuits B lays words μ s host)
    (X : Argued.Reduction P) {honest honestC honestT : MachineProfile} {floor : ℕ} {target : ℝ}
    (milestone : V1FreeSeparatedMilestone base circuits B lays words μ s host P.commit₁
      P.commit₂ P.argue P.key P.tag P.cod X.codes X.rel X.Solves X.strategy X.kernel v1Attack
      X.attackC X.attackT honest honestC honestT floor v1Restorations X.tableRestorations
      X.tree X.slack X.fserr X.εopen X.δsetup X.lifterr X.table target)
    (budget : (X.terms v1Restorations).Within v1Budget)
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : v1Attack.Admits bits Adv) :
    ((evidenceChance 32 Adv (Argued.FinalBreak (σ := fieldPermutation)
        (v1FreeReduced base circuits B lays words μ s host) v1Sized P.commit₁ P.commit₂ P.argue
        P.key P.tag P.cod) : ℚ) : ℝ) ≤ 1 / 2 ^ 100 :=
  two_slot_ivc_sound P X milestone.table milestone.opening milestone.fs milestone.lift budget
    Adv admitted

end Parts

/-- **The profile of the adversary has the time of the separated milestone's floor.** -/
theorem v1Attack_time (k : ℕ) : k + 2 ≤ v1Attack.time.eval k := by
  simp [v1Attack]

/-- **The profile of the adversary admits a machine that prints an accepted honest proof
with positive probability**, for every parts for which one honest proof at one seed has at
most `2^64 − 14` bits. So the class of the theorem is not empty of such machines, and a
break of that length at one seed is printed within it. -/
theorem v1Attack_weak_printer {base : List ℕ}
    {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)} {B : Block Q 4}
    {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)} {words : Slots (List ℕ)} {μ : AlignedMap}
    {s : AccShape} {host : Hosts μ s} (P : V1FinalParts base circuits B lays words μ s host)
    (z₀ : Fin 32 → UInt8) (out : List Bool)
    (honest : Argued.FinalHonest (σ := fieldPermutation)
      (v1FreeReduced base circuits B lays words μ s host) v1Sized P.commit₁ P.commit₂ P.argue
      P.key P.tag P.cod (List.ofFn z₀) out)
    (short : out.length + 14 ≤ 2 ^ 64) :
    ∃ (bits : ℕ → ℕ) (Adv : Run bits), v1Attack.Admits bits Adv ∧
      0 < evidenceChance 32 Adv (Argued.FinalHonest (σ := fieldPermutation)
        (v1FreeReduced base circuits B lays words μ s host) v1Sized P.commit₁ P.commit₂ P.argue
        P.key P.tag P.cod) :=
  Argued.weak_printer_of_floor z₀ out honest short v1Attack_time

/-- **The top soundness statement of the two-slot IVC at the v1 sizes, as a proposition**:
`two_slot_ivc_sound` for every base list, pair of step circuits, block, layouts, words,
aligned map, shape, parts and reduction. It is conditional on the bound of the table game,
the opening assumption, the Fiat-Shamir step, the lift and the budget. -/
def V1RTwoSlotIvcSound : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap)
    (s : AccShape) (host : Hosts μ s) (P : V1FinalParts base circuits B lays words μ s host)
    (X : Argued.Reduction P),
    TableGameSound (fun seed => (v1FreeSolved base circuits B lays words μ s host seed).game)
      (v1FreeCodes base circuits B lays words μ s host) X.attackT fieldPermutation X.table →
    two_checkpoint_opening_assumption P.protocol P.key
      (fun _ : Unit => answer fieldPermutation) X.rel X.Solves X.tree X.εopen X.δsetup X.codes
      X.kernel X.strategy →
    fiat_shamir_fixed P.protocol P.key P.tag P.cod (answer fieldPermutation)
      (Argued.FinalBad (σ := fieldPermutation)
        (v1FreeReduced base circuits B lays words μ s host))
      X.codes v1Attack X.attackC v1Restorations X.slack X.fserr →
    Argued.direct_close_aligned_lift (σ := fieldPermutation)
      (v1FreeReduced base circuits B lays words μ s host) v1Sized P.commit₁ P.commit₂ P.argue
      P.key X.codes (v1FreeCodes base circuits B lays words μ s host) X.strategy X.attackC
      X.attackT v1Restorations X.tableRestorations X.lifterr →
    (X.terms v1Restorations).Within v1Budget →
    ∀ {bits : ℕ → ℕ} (Adv : Run bits), v1Attack.Admits bits Adv →
      ((evidenceChance 32 Adv (Argued.FinalBreak (σ := fieldPermutation)
        (v1FreeReduced base circuits B lays words μ s host) v1Sized P.commit₁ P.commit₂ P.argue
        P.key P.tag P.cod) : ℚ) : ℝ) ≤ 1 / 2 ^ 100

theorem v1RTwoSlotIvcSound : V1RTwoSlotIvcSound :=
  fun _ _ _ _ _ _ _ _ P X table opening fs lift budget _ Adv admitted =>
    two_slot_ivc_sound P X table opening fs lift budget Adv admitted

end ProtogaLattice.Tests.TwoSlotIvcSound

#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.budget_arithmetic
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.v1Budget_bound
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.cap_arithmetic
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.bound_le_of_within
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.restorations_le_of_target
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.two_slot_ivc_sound
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.two_slot_ivc_sound_of_separated
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.v1Attack_time
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.v1Attack_weak_printer
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.v1RTwoSlotIvcSound
