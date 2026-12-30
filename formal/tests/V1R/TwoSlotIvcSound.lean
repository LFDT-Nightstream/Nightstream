import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedParts
import ProtogaLattice.Proofs.Compression.Opening.IdealPermutationAdvice
import tests.V1R.TwoSlotRFinalFreeSeparated
import tests.Meta.AxiomAudit

/-!
# The two-slot IVC at the v1 sizes: the top soundness statement

Decision records: `paper/decisions/DR-052-two-slot-ivc-sound.md` and
`paper/decisions/DR-053-opening-argument-objects.md`.

One conditional theorem, `two_slot_ivc_sound`, for the final verifier of the two-slot IVC
of variant R that reads the final proof's bytes, at the v1 sizes with nine refresh children
and the key of `2^20` ring elements, for the register of the game on any first table. It
is in the ideal-permutation model: the outer transcript's permutation and the oracle of the
opening verifier's channel are uniform, and the adversary is bounded by its queries of
each. No hypothesis is a Fiat-Shamir statement about a fixed permutation. Classical
adversaries. No zero knowledge.

The verifier on bytes.

* `V1Row`, `V1IdealRow`: **what no source fixes of the final proof's bytes and their
  verifier** (`OpeningInstance.Row`), each field an interface, and the row with an inner
  oracle (`OpeningInstance.IdealRow`).
* `v1ProofLimit`, `accepted_length`: the verifier refuses a string above 80,000 bytes, so
  **every accepted string has at most 80,000 bytes.**
* `v1IdealRestorations`: the restorations of the committed game's provers at the queries.
* `two_slot_ivc_sound`: **the theorem.**
* `two_slot_ivc_sound_with_advice`: the bound times `2^S` for `S` bits of advice.
* `two_slot_ivc_knowledge`: **knowledge soundness at the committed tables.**
* `v1ByteBudget`, `v1ByteBudget_within`, `v1Ground_le`, `two_slot_ivc_sound_within`: the
  budget outside the grinding term, that **the grinding term at a number of hash calls is at
  most that number over `2^102`**, and the bound at the budget.
* `rejecting_ideal_sound`: a verifier that rejects everything has the conclusion at 0 and
  fails `_accepting`.
* `V1RTwoSlotIvcSound`, `v1RTwoSlotIvcSound`: the same statement as a proposition, for the
  status table.

The numbers shared by both verifiers.

* `v1Attack`, `v1Work`, `v1Runs`, `v1Budget`: the profile of the adversary at the work
  parameter, its work, the bound on the runs of draws, and the budget of the error terms at
  a number of permutation calls.
* `v1Work_eq`, `statement_le_control`, `v1Attack_work`, `v1Attack_mono`, `v1Attack_time`:
  what the class bounds.
* `budget_arithmetic`, `v1Budget_bound`, `v1Budget_mono`, `bound_le_of_within`,
  `bound_lt_one`: the arithmetic: error terms within the budget give a bound of at most
  `N / 2^100`, and that is below 1 for `k ≤ 91`.
* `cap_arithmetic`, `restorations_le_of_target`: a fixed target of `2^−100` caps the
  restorations at 7280. This is why the bound is stated over the queries.

The verifier of field elements on one sponge, kept for the truncated tables.

* `V1FinalParts`, `v1Restorations`, `honest_le_v1Restorations`,
  `two_slot_ivc_sound_elements`, `two_slot_ivc_sound_elements_of_separated`: the statement
  of the same form for `Argued.directCloseFinalVerify`, whose commitments, key, opening
  argument, tags and decoder are parameters (`Argued.FinalParts`).
* `rejecting_never_broken`: for parts whose committed game accepts at no end the conclusion
  of `two_slot_ivc_sound_elements` holds at 0 with no hypothesis.
* `v1TruncatedParts`, `v1TruncatedReduction`, `two_slot_ivc_sound_truncated`: **that
  statement at the truncated tables**, where the runs of draws, the opening assumption and
  the lift are proved. A truncated table is no commitment of 32 coefficients, so this
  instance is one of the verifier of field elements and none of `V1Row`.
* `v1Attack_weak_printer`: the profile admits a machine that prints an accepted honest
  proof of the verifier of field elements where one honest proof has at most `2^k − 14`
  bits.

What is assumed in `two_slot_ivc_sound`. The four hypotheses `step`, `opening`, `lift` and
`table` are not proved. `step` is the inner step of the Fiat-Shamir transformation; the
outer step is proved (`IdealRow.viewChance_le_hybrid`). `positive` and `outerRuns` are facts
of the row's outer codec and of the instance. The row and the class of adversaries are
parameters: nothing says that the row is the pinned verifier's, that its commit maps are
binding, or that a named class satisfies `step`. `tests/V1R/TwoSlotIvcSoundToy.lean` gives
one row, `v1ToyRow`, a broken verifier of the fixed permutation; its accepted strings are
those of Poseidon2, so it is not shown to have `_accepting` here. No row is known at which
every hypothesis holds.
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

/-- **The work of the adversary at the parameter `k`**: `258 · 2^k`, the control `2^k` times
the 258 expected transitions on the 256 bits of a seed (`v1Work_eq`). -/
def v1Work (k : ℕ) : ℕ := 258 * 2 ^ k

/-- **The profile of the adversary at the work parameter `k`**: a control of `2^k`, and
`n + 2` expected transitions and coins on an input of `n` bits. -/
noncomputable def v1Attack (k : ℕ) : MachineProfile :=
  ⟨2 ^ k, Polynomial.X + 2, Polynomial.X + 2⟩

/-- **The bound on the runs of draws of the committed game**: 72. No more than 72 draws
follow one another with no message between them (the hypothesis `runs` of the theorem). -/
def v1Runs : ℕ := 72

/-- **The budget of DR-052 at `N` permutation calls**, the adversary's work plus the final
verifier's own calls: a Fiat-Shamir factor of 2 and error `N / 2^101`, an extraction error
`2^−113` for each restoration, a setup loss `N / 2^105`, a kernel term `N / 2^105`, a
table-game bound `N / 2^104` and a lift error `N / 2^105`. Each is an assumption. -/
noncomputable def v1Budget (N : ℕ) : ErrorTerms :=
  ⟨2, N / 2 ^ 101, 1 / 2 ^ 113, N / 2 ^ 105, N / 2 ^ 105, N / 2 ^ 104, N / 2 ^ 105⟩

/-- **The work is the control times the expected transitions on a 32-byte seed.** -/
theorem v1Work_eq (k : ℕ) : v1Work k = (v1Attack k).control * (v1Attack k).time.eval 256 := by
  simp [v1Work, v1Attack, Nat.mul_comm]

/-- **The statement tree of a label has at most as many nodes as the control.** -/
theorem statement_le_control (tm : Turing.FinTM2) (l : tm.Λ) :
    statementSize tm (tm.m l) ≤ controlSize tm := by
  let _ := tm.kFin
  let _ := tm.ΛFin
  unfold controlSize
  exact (Finset.single_le_sum (f := fun l => statementSize tm (tm.m l))
    (fun _ _ => Nat.zero_le _) (Finset.mem_univ l)).trans (Nat.le_add_left _ _)

/-- **What the class of `v1Attack k` bounds.** Every admitted machine has a certificate in
which the statement tree of every label has at most `2^k` nodes, and whose transitions on an
input of 256 bits, each counted as `2^k` nodes and summed over the tapes, are at most
`v1Work k` for each tape. So on a 32-byte seed the machine runs at most `v1Work k` statement
nodes in expectation. A node is one push, pop, peek, load, branch, jump or halt, on symbols
and states of at most `2^k` values each; it is no bit operation. -/
theorem v1Attack_work {k : ℕ} {bits : ℕ → ℕ} {Adv : Run bits}
    (admitted : (v1Attack k).Admits bits Adv) :
    ∃ cert : ExpectedTime (v1Attack k).time bits Adv,
      (∀ l, statementSize cert.machine.tm (cert.machine.tm.m l) ≤ 2 ^ k) ∧
      ∀ x : List Bool, x.length = 256 →
        ∑ r, cert.steps x r * 2 ^ k ≤ v1Work k * 2 ^ bits x.length := by
  obtain ⟨-, cert, small⟩ := admitted
  refine ⟨cert, fun l => (statement_le_control _ l).trans small, fun x length => ?_⟩
  have expected := cert.expected x
  have time : (v1Attack k).time.eval x.length = 258 := by rw [length]; simp [v1Attack]
  rw [time] at expected
  rw [← Finset.sum_mul]
  calc (∑ r, cert.steps x r) * 2 ^ k ≤ 258 * 2 ^ bits x.length * 2 ^ k :=
        Nat.mul_le_mul_right _ expected
    _ = v1Work k * 2 ^ bits x.length := by unfold v1Work; ring

/-- **The classes are nested**: a machine within the profile at `k` is within the profile at
every larger parameter. -/
theorem v1Attack_mono {k k' : ℕ} (le : k ≤ k') {bits : ℕ → ℕ} {Adv : Run bits}
    (admitted : (v1Attack k).Admits bits Adv) : (v1Attack k').Admits bits Adv := by
  obtain ⟨tape, cert, small⟩ := admitted
  exact ⟨tape, cert, small.trans (Nat.pow_le_pow_right two_pos le)⟩

/-- **The arithmetic of the budget, in units of one stage error `u`.** At `N ≥ 1`
permutation calls and at most `72 N + 1` in `steps`, with a factor between 0 and 2, an
extraction error of at most `64 u`, three terms of at most `16384 N u`, a table term of at
most `32768 N u` and a Fiat-Shamir error of at most `262144 N u`, the bound is at most
`524288 N u`. -/
theorem budget_arithmetic (u N steps slack fserr εopen δsetup kernel table lifterr : ℝ)
    (unit : 0 ≤ u) (calls : 1 ≤ N) (count : 0 ≤ steps) (hsteps : steps ≤ 72 * N + 1)
    (factor : 0 ≤ slack) (hslack : slack ≤ 2) (hfserr : fserr ≤ 262144 * N * u)
    (hεopen : εopen ≤ 64 * u) (hδsetup : δsetup ≤ 16384 * N * u)
    (hkernel : kernel ≤ 16384 * N * u) (htable : table ≤ 32768 * N * u)
    (hlifterr : lifterr ≤ 16384 * N * u) :
    slack * ((steps * (εopen + 72 * u) + δsetup) + kernel + table + lifterr) + fserr ≤
      524288 * N * u := by
  have product : 0 ≤ N * u := mul_nonneg (zero_le_one.trans calls) unit
  have stages : steps * (εopen + 72 * u) ≤ (72 * N + 1) * (136 * u) := by
    by_cases sign : 0 ≤ εopen + 72 * u
    · exact mul_le_mul hsteps (by linarith) sign (by linarith)
    · exact (mul_nonpos_of_nonneg_of_nonpos count (not_le.mp sign).le).trans (by positivity)
  have inner : (steps * (εopen + 72 * u) + δsetup) + kernel + table + lifterr ≤
      91712 * (N * u) + 136 * u := by
    linarith
  have scaled : slack * ((steps * (εopen + 72 * u) + δsetup) + kernel + table + lifterr) ≤
      2 * (91712 * (N * u) + 136 * u) := by
    by_cases sign : 0 ≤ (steps * (εopen + 72 * u) + δsetup) + kernel + table + lifterr
    · exact (mul_le_mul_of_nonneg_right hslack sign).trans
        (mul_le_mul_of_nonneg_left inner zero_le_two)
    · exact (mul_nonpos_of_nonneg_of_nonpos factor (not_le.mp sign).le).trans (by positivity)
  have room : 272 * u ≤ 78720 * (N * u) := by nlinarith
  linarith

/-- **The bound at the budget at `N` permutation calls and `72 N` restorations is
`(445568 N + 272) / 2^119`.** -/
theorem v1Budget_bound (N : ℕ) :
    finalBound (v1Budget N).slack (v1Budget N).fserr (v1Budget N).εopen (v1Budget N).δsetup
      (v1Budget N).kernel (v1Budget N).table (v1Budget N).lifterr
      (List.replicate 72 (1 / 2 ^ 119)) (v1Runs * N) = (445568 * N + 272) / 2 ^ 119 := by
  simp only [finalBound, v1Budget, v1Runs, List.sum_replicate, nsmul_eq_mul]
  push_cast
  ring

/-- **The budget grows with the permutation calls**: the budget at `N` is within the budget
at every larger number. -/
theorem v1Budget_mono {N N' : ℕ} (le : N ≤ N') : (v1Budget N).Within (v1Budget N') := by
  have cast : (N : ℝ) ≤ N' := Nat.cast_le.mpr le
  refine ⟨le_rfl, ?_, le_rfl, ?_, ?_, ?_, ?_⟩ <;>
    exact div_le_div_of_nonneg_right cast (by positivity)

/-- **Error terms within the budget at `N` permutation calls give a bound of at most
`N / 2^100`**, at every number of restorations up to `72 N` and the 72 stages of `2^−119`,
for `N ≥ 1` and a factor that is not negative. -/
theorem bound_le_of_within (e : ErrorTerms) (N n : ℕ) (calls : 1 ≤ N) (count : n ≤ v1Runs * N)
    (factor : 0 ≤ e.slack) (within : e.Within (v1Budget N)) :
    finalBound e.slack e.fserr e.εopen e.δsetup e.kernel e.table e.lifterr
      (List.replicate 72 (1 / 2 ^ 119)) n ≤ N / 2 ^ 100 := by
  obtain ⟨slack, fserr, εopen, δsetup, kernel, table, lifterr⟩ := within
  simp only [v1Budget] at slack fserr εopen δsetup kernel table lifterr
  simp only [finalBound, List.sum_replicate, nsmul_eq_mul]
  have steps : ((n + 1 : ℕ) : ℝ) ≤ 72 * N + 1 := by
    have h : n + 1 ≤ 72 * N + 1 := Nat.succ_le_succ count
    exact_mod_cast h
  have arithmetic := budget_arithmetic (1 / 2 ^ 119) N ((n + 1 : ℕ) : ℝ) e.slack e.fserr
    e.εopen e.δsetup e.kernel e.table e.lifterr (by positivity) (by exact_mod_cast calls)
    (Nat.cast_nonneg _) steps factor slack (fserr.trans_eq (by ring))
    (εopen.trans_eq (by norm_num)) (δsetup.trans_eq (by ring)) (kernel.trans_eq (by ring))
    (table.trans_eq (by ring)) (lifterr.trans_eq (by ring))
  refine (le_of_eq ?_).trans (arithmetic.trans_eq (by ring))
  push_cast
  ring

/-- **The bound is below 1 for `k ≤ 91`**, where the verifier's calls are below `2^98`. -/
theorem bound_lt_one {k calls : ℕ} (range : k ≤ 91) (few : calls < 2 ^ 98) :
    ((v1Work k + calls : ℕ) : ℝ) / 2 ^ 100 < 1 := by
  have work : v1Work k ≤ 258 * 2 ^ 91 :=
    Nat.mul_le_mul_left _ (Nat.pow_le_pow_right two_pos range)
  have total : v1Work k + calls < 2 ^ 100 :=
    (Nat.add_lt_add_of_le_of_lt work few).trans_le (by norm_num)
  have pow : (((2 : ℕ) ^ 100 : ℕ) : ℝ) = (2 : ℝ) ^ 100 :=
    (Nat.cast_pow 2 100).trans (congrArg (· ^ 100) Nat.cast_ofNat)
  rw [div_lt_one (by positivity), ← pow]
  exact Nat.cast_lt.mpr total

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

/-- **A fixed target of `2^−100` caps the restorations at 7280.** With a Fiat-Shamir factor of
at least 1 and no negative error term, a bound of at most `2^−100` over the 72 stages of
`2^−119` forces `n ≤ 7280`: the stage term alone is `(n + 1) · 72 / 2^119`. -/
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

/-- **The restorations of the committed game's provers at the work parameter `k`**:
`P.runs · (v1Work k + P.calls)`, the count of the proved Fiat-Shamir step over a uniform
permutation (`Argued.FinalParts.uniform_atMost`) with the adversary's queries at its work.
`P.runs` and `P.calls` are definitions from the parts. -/
noncomputable def v1Restorations (P : V1FinalParts base circuits B lays words μ s host)
    (k : ℕ) : ℕ :=
  P.restorations (v1Work k)

/-- **The restorations at the work parameter hold the 72 of the honest family** where the
committed game has a run of at least one draw. -/
theorem honest_le_v1Restorations (P : V1FinalParts base circuits B lays words μ s host)
    (k : ℕ) (draws : 1 ≤ P.runs) : 72 ≤ v1Restorations P k := by
  have work : 72 ≤ v1Work k + P.calls :=
    (show 72 ≤ 258 * 1 by norm_num).trans
      ((Nat.mul_le_mul_left _ (Nat.one_le_two_pow (n := k))).trans (Nat.le_add_right _ _))
  exact work.trans (Nat.le_mul_of_pos_left _ draws)

/-- **Soundness of the two-slot IVC at the v1 sizes, as a bound of work over `2^100`,
conditional on four assumed statements at a budget that grows with the work.**

The object. The final verifier `Argued.directCloseFinalVerify` of the register of the game
on any first table (`v1FreeReduced`), at the deployed instance of variant R with nine
refresh children and the key of `2^20` ring elements (`v1Scheme`), on the fixed Poseidon2
permutation `fieldPermutation`, for every base list, pair of step circuits, block, layouts,
words, aligned map and shape that the map hosts. The commitments, the opening argument, the
key, the tags and the decoder are the parameters `P`.

The adversary, for every work parameter `k`. Every classical machine that `v1Attack k`
admits: a control of at most `2^k` and at most 258 expected transitions and 258 coins on the
256 bits of a seed. It reads a uniform 32-byte seed and its coins and prints bits. It has no
oracle. One transition runs a statement tree of up to `2^k` nodes, so the machine runs up
to `v1Work k = 258 · 2^k` nodes in expectation (`v1Attack_work`). That product is its work,
and the 258 is no bound on it.

The restorations. `v1Restorations P k = P.runs · (v1Work k + P.calls)`: the count of the
proved Fiat-Shamir step over a uniform permutation, with the queries of the adversary at
its work. `P.calls` is the final verifier's own permutation calls and `P.runs` the least
bound on the runs of draws of the committed game; both are definitions from `P`.

The hypotheses, none of them proved.

* `runs`: the committed game of every 32-byte seed has runs of at most 72 draws. A fact of
  the parts, provable once the opening argument is a definition.
* `table`: the bound `X.table` on the table game at the canonical codes `v1FreeCodes`, for
  provers that a machine within `X.attackT` prints (`TableGameSound`).
* `opening`: the opening assumption with a second commitment after the first coins
  (`two_checkpoint_opening_assumption`). It extends ePrint 2026/1983, Theorem 10.45, and is
  not that theorem.
* `fs`: the Fiat-Shamir step at the fixed permutation, at the profile `v1Attack k` and
  `v1Restorations P k` restorations (`fiat_shamir_fixed`). A heuristic.
* `lift`: the lift from the committed game to the table game at the map of the two trees
  (`Argued.direct_close_aligned_lift`). An unfinished proof.
* `budget`: the seven error terms are within `v1Budget` at `v1Work k + P.calls` permutation
  calls. No evidence supports any of the seven at its number.

The reduction `X` is chosen after `k`, so its codes, strategy, profiles and error terms may
depend on the work.

The conclusion. The probability, over the seed and the coins, that the machine prints a
proof string that the final verifier accepts for a statement with no valid run of the
application (`Argued.FinalBreak`) is at most `(v1Work k + P.calls) / 2^100`. It is below 1
for `k ≤ 91` (`bound_lt_one`) and says nothing above.

What it does not say. It excludes no parts: for parts whose verifier rejects everything the
conclusion holds with nothing assumed (`rejecting_never_broken`), and what excludes them is
the honest side of `V1FreeSeparatedMilestone`. That the hypotheses hold together for parts that accept an
honest proof is not proved. The honest prover is not shown to be a machine that `v1Attack k`
admits. Nothing here is zero knowledge, and no adversary is quantum. -/
theorem two_slot_ivc_sound_elements (k : ℕ) (P : V1FinalParts base circuits B lays words μ s host)
    (X : Argued.Reduction P)
    (runs : ∀ z : Fin 32 → UInt8,
      RunsLe v1Runs ((P.protocol (List.ofFn z)).real (P.key (List.ofFn z))) 0)
    (table : TableGameSound
      (fun seed => (v1FreeSolved base circuits B lays words μ s host seed).game)
      (v1FreeCodes base circuits B lays words μ s host) X.attackT fieldPermutation X.table)
    (opening : two_checkpoint_opening_assumption P.protocol P.key
      (fun _ : Unit => answer fieldPermutation) X.rel X.Solves X.tree X.εopen X.δsetup X.codes
      X.kernel X.strategy)
    (fs : fiat_shamir_fixed P.protocol P.key P.tag P.cod (answer fieldPermutation)
      (Argued.FinalBad (σ := fieldPermutation)
        (v1FreeReduced base circuits B lays words μ s host))
      X.codes (v1Attack k) X.attackC (v1Restorations P k) X.slack X.fserr)
    (lift : Argued.direct_close_aligned_lift (σ := fieldPermutation)
      (v1FreeReduced base circuits B lays words μ s host) v1Sized P.commit₁ P.commit₂ P.argue
      P.key X.codes (v1FreeCodes base circuits B lays words μ s host) X.strategy X.attackC
      X.attackT (v1Restorations P k) X.tableRestorations X.lifterr)
    (budget : (X.terms (v1Restorations P k)).Within (v1Budget (v1Work k + P.calls)))
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : (v1Attack k).Admits bits Adv) :
    ((evidenceChance 32 Adv (Argued.FinalBreak (σ := fieldPermutation)
        (v1FreeReduced base circuits B lays words μ s host) v1Sized P.commit₁ P.commit₂ P.argue
        P.key P.tag P.cod) : ℚ) : ℝ) ≤ ((v1Work k + P.calls : ℕ) : ℝ) / 2 ^ 100 :=
  (v1_free_final_composition base circuits B lays words μ s host P.commit₁ P.commit₂ P.argue
    P.key P.tag P.cod X.codes (v1FreeCodes base circuits B lays words μ s host) X.rel X.Solves
    X.strategy X.kernel (v1Attack k) X.attackC X.attackT table opening fs
    (Argued.explained_path_lift_of_direct_close_aligned (σ := fieldPermutation)
      (v1FreeReduced base circuits B lays words μ s host) v1Sized P.commit₁ P.commit₂ P.argue
      P.key X.codes (v1FreeCodes base circuits B lays words μ s host) X.rel X.strategy X.attackC
      X.attackT lift) Adv admitted).trans
    (bound_le_of_within (X.terms (v1Restorations P k)) (v1Work k + P.calls)
      (v1Restorations P k)
      ((Nat.mul_pos (by norm_num) (Nat.two_pow_pos k)).trans_le (Nat.le_add_right _ _))
      (P.restorations_le runs (v1Work k)) (zero_le_one.trans fs.1) budget)

/-- **The separated milestone at the profile and the restorations of the theorem gives its
bound**, where the committed game has runs of at most 72 draws and the error terms are
within the budget. The honest side, the floor and the milestone's own target are not
read. -/
theorem two_slot_ivc_sound_elements_of_separated (k : ℕ)
    (P : V1FinalParts base circuits B lays words μ s host)
    (X : Argued.Reduction P) {honest honestC honestT : MachineProfile} {floor : ℕ} {target : ℝ}
    (runs : ∀ z : Fin 32 → UInt8,
      RunsLe v1Runs ((P.protocol (List.ofFn z)).real (P.key (List.ofFn z))) 0)
    (milestone : V1FreeSeparatedMilestone base circuits B lays words μ s host P.commit₁
      P.commit₂ P.argue P.key P.tag P.cod X.codes X.rel X.Solves X.strategy X.kernel
      (v1Attack k) X.attackC X.attackT honest honestC honestT floor (v1Restorations P k)
      X.tableRestorations X.tree X.slack X.fserr X.εopen X.δsetup X.lifterr X.table target)
    (budget : (X.terms (v1Restorations P k)).Within (v1Budget (v1Work k + P.calls)))
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : (v1Attack k).Admits bits Adv) :
    ((evidenceChance 32 Adv (Argued.FinalBreak (σ := fieldPermutation)
        (v1FreeReduced base circuits B lays words μ s host) v1Sized P.commit₁ P.commit₂ P.argue
        P.key P.tag P.cod) : ℚ) : ℝ) ≤ ((v1Work k + P.calls : ℕ) : ℝ) / 2 ^ 100 :=
  two_slot_ivc_sound_elements k P X runs milestone.table milestone.opening milestone.fs milestone.lift
    budget Adv admitted

/-- **The degenerate reading: parts whose committed game accepts at no end are never
broken.** For such parts, among them every parts with the opening argument that rejects
everything (`Argued.direct_close_rejectAll_rejecting`), the conclusion of
`two_slot_ivc_sound_elements` holds at 0 for every machine of every profile, with none of its
hypotheses. So the theorem says nothing of such parts, and it does not exclude them. -/
theorem rejecting_never_broken (P : V1FinalParts base circuits B lays words μ s host)
    (rejects : Rejecting P.protocol P.key) {bits : ℕ → ℕ} (Adv : Run bits) :
    evidenceChance 32 Adv (Argued.FinalBreak (σ := fieldPermutation)
      (v1FreeReduced base circuits B lays words μ s host) v1Sized P.commit₁ P.commit₂ P.argue
      P.key P.tag P.cod) = 0 := by
  classical
  have never : Argued.FinalBreak (σ := fieldPermutation)
      (v1FreeReduced base circuits B lays words μ s host) v1Sized P.commit₁ P.commit₂ P.argue
      P.key P.tag P.cod = fun _ _ => False := by
    funext seed out
    refine eq_false ?_
    rintro ⟨proof, stmt, -, verified, -⟩
    obtain ⟨v, result, -⟩ := (finalVerify_eq_true_iff _ _ _ _ _ _ _ _ _).mp verified
    exact rejects.finalResult P.tag P.cod (answer fieldPermutation) seed _ v result
  rw [never]
  unfold evidenceChance
  rw [Finset.sum_eq_zero, zero_div]
  intro z _
  dsimp only
  rw [Finset.filter_false, Finset.card_empty, Nat.cast_zero, zero_div]

end Parts

section Truncated

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
  (words : Slots (List ℕ)) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
  {Key : Type} (key : List UInt8 → Key) (tag : List UInt8 → Fin 4 → ZMod Q)

local notation "A₀" =>
  v1FreeReduced base circuits chainApp.block (rLays chainApp.block.fields) words μ s host
local notation "U₀" =>
  v1FreeTruncation base circuits chainApp.block (rLays chainApp.block.fields) words μ s host
local notation "C₀" =>
  v1FreeCodes base circuits chainApp.block (rLays chainApp.block.fields) words μ s host
local notation "P₀" =>
  Argued.truncatedProtocol (σ := fieldPermutation) (A := A₀) U₀

/-- **The truncated tables as parts of the final proof**, at the reference block: a
commitment is the table cut at `2^29` cells, and the opening argument checks the two tables
in the clear. The key, the tags and the decoder are any. These parts are not succinct. -/
noncomputable def v1TruncatedParts (cod : ∀ seed, Codec (ZMod Q) ((P₀ seed).real (key seed))) :
    V1FinalParts base circuits chainApp.block (rLays chainApp.block.fields) words μ s host where
  Key := Key
  Com₁ := Option V1FreeCut₁
  Com₂ := Option V1Cut₂
  commit₁ := fun seed => (U₀ seed).commit₁
  commit₂ := fun seed => (U₀ seed).commit₂
  argue := fun seed => (U₀ seed).argue
  key := key
  tag := tag
  cod := cod

/-- **The reduction of the truncated tables**: the codes of the committed games read through
the maps, exact openings, the strategy that returns the tables of the commitments, one
profile `attackC` and one number `n` of restorations for both games, a kernel term 0, the
bound `ε` of the table game, the factor and the error of the Fiat-Shamir step, and the
errors 0 of the opening argument and the lift. -/
noncomputable def v1TruncatedReduction
    (cod : ∀ seed, Codec (ZMod Q) ((P₀ seed).real (key seed))) (attackC : MachineProfile)
    (n : ℕ) (slack fserr : ℝ) (ε : ℕ → ℝ) :
    Argued.Reduction (v1TruncatedParts base circuits words μ s host key tag cod) where
  α := Unit
  Sol := Empty
  codes := Argued.truncatedCodes (σ := fieldPermutation) (A := A₀) U₀ key C₀
  rel := fun _ => CommitProtocol.Relaxation.exact _
  Solves := fun _ _ => False
  strategy := PathExtractor.reader P₀ key Unit Empty
    (Argued.truncatedTables (σ := fieldPermutation) (A := A₀) U₀ Key)
  tree := 0
  attackC := attackC
  attackT := attackC
  tableRestorations := n
  kernel := fun _ _ => 0
  table := ε
  slack := slack
  fserr := fserr
  εopen := 0
  δsetup := 0
  lifterr := 0

set_option maxRecDepth 8192 in
/-- **The theorem at the truncated tables, with three of its hypotheses proved.** At the
reference block, for every shape that hosts an accumulator, each aligned map, every key,
tags and codec, and every work parameter `k`: the bound `(v1Work k + calls) / 2^100` on
every machine that `v1Attack k` admits follows from three statements.

* `table`: the bound `ε` on the table game for machines within `attackC`. Not proved.
* `fs`: the Fiat-Shamir step of the committed game at Poseidon2, at the restorations of the
  theorem. Not proved.
* `budget`: the factor, the Fiat-Shamir error and `ε` at the restorations are within the
  budget; the four other terms are 0.

The runs of draws are proved (`v1_free_truncated_runs`), and so are the opening assumption
and the lift, at errors 0, where the committed class holds a family (`inhabited`). So the
hypotheses of `two_slot_ivc_sound_elements` other than `table`, `fs` and `budget` can be met by
parts whose verifier accepts an honest proof. These parts are not succinct: a commitment is
a table. -/
theorem two_slot_ivc_sound_truncated (k : ℕ) (hosted : 1 ≤ s.hosted)
    (cod : ∀ seed, Codec (ZMod Q) ((P₀ seed).real (key seed)))
    {slack fserr : ℝ} {ε : ℕ → ℝ} {attackC : MachineProfile}
    (inhabited : ∃ (tape : ℕ) (prover : CommittedProvers (PermQuery (RoK.Block (ZMod Q) 12 4))
        (RoK.Block (ZMod Q) 12 4) P₀ key Unit tape),
      Restorer.Prints (g := fun seed => (P₀ seed).real (key seed)) attackC tape
        (Argued.truncatedCodes (σ := fieldPermutation) (A := A₀) U₀ key C₀) prover ∧
      ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool), (prover (List.ofFn z) b).AtMost
        (v1Restorations (v1TruncatedParts base circuits words μ s host key tag cod) k))
    (table : TableGameSound (fun seed => (A₀ seed).game) C₀ attackC fieldPermutation ε)
    (fs : fiat_shamir_fixed P₀ key tag cod (answer fieldPermutation)
      (Argued.FinalBad (σ := fieldPermutation) A₀)
      (Argued.truncatedCodes (σ := fieldPermutation) (A := A₀) U₀ key C₀) (v1Attack k) attackC
      (v1Restorations (v1TruncatedParts base circuits words μ s host key tag cod) k) slack
      fserr)
    (budget : (⟨slack, fserr, 0, 0, 0,
        ε (v1Restorations (v1TruncatedParts base circuits words μ s host key tag cod) k),
        0⟩ : ErrorTerms).Within
      (v1Budget (v1Work k + (v1TruncatedParts base circuits words μ s host key tag cod).calls)))
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : (v1Attack k).Admits bits Adv) :
    ((evidenceChance 32 Adv (Argued.FinalBreak (σ := fieldPermutation) A₀ v1Sized
        (fun seed => (U₀ seed).commit₁) (fun seed => (U₀ seed).commit₂)
        (fun seed => (U₀ seed).argue) key tag cod) : ℚ) : ℝ) ≤
      ((v1Work k + (v1TruncatedParts base circuits words μ s host key tag cod).calls : ℕ) : ℝ) /
        2 ^ 100 :=
  two_slot_ivc_sound_elements k (v1TruncatedParts base circuits words μ s host key tag cod)
    (v1TruncatedReduction base circuits words μ s host key tag cod attackC
      (v1Restorations (v1TruncatedParts base circuits words μ s host key tag cod) k) slack
      fserr ε)
    (fun z => v1_free_truncated_runs base circuits words μ s host key hosted cod (List.ofFn z))
    table
    (Argued.truncated_opening (σ := fieldPermutation) (A := A₀) U₀ key
      (fun (_ : Key) (_ : Empty) => False) 0 _)
    fs
    (Argued.truncated_aligned_lift (σ := fieldPermutation) (A := A₀) U₀ key C₀ attackC _
      inhabited)
    budget Adv admitted

end Truncated

/-- **The profile of the adversary has the time of the separated milestone's floor**, at
every work parameter. -/
theorem v1Attack_time (k j : ℕ) : j + 2 ≤ (v1Attack k).time.eval j := by
  simp [v1Attack]

/-- **The profile of the adversary at `k` admits a machine that prints an accepted honest
proof with positive probability**, for every parts for which one honest proof at one seed
has at most `2^k − 14` bits. So the class of the theorem at such a `k` is not empty of such
machines, and a break of that length at one seed is printed within it. Below that `k` no
machine of the class is shown to print an honest proof. -/
theorem v1Attack_weak_printer (k : ℕ) {base : List ℕ}
    {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)} {B : Block Q 4}
    {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)} {words : Slots (List ℕ)} {μ : AlignedMap}
    {s : AccShape} {host : Hosts μ s} (P : V1FinalParts base circuits B lays words μ s host)
    (z₀ : Fin 32 → UInt8) (out : List Bool)
    (honest : Argued.FinalHonest (σ := fieldPermutation)
      (v1FreeReduced base circuits B lays words μ s host) v1Sized P.commit₁ P.commit₂ P.argue
      P.key P.tag P.cod (List.ofFn z₀) out)
    (short : out.length + 14 ≤ 2 ^ k) :
    ∃ (bits : ℕ → ℕ) (Adv : Run bits), (v1Attack k).Admits bits Adv ∧
      0 < evidenceChance 32 Adv (Argued.FinalHonest (σ := fieldPermutation)
        (v1FreeReduced base circuits B lays words μ s host) v1Sized P.commit₁ P.commit₂ P.argue
        P.key P.tag P.cod) :=
  Argued.weak_printer_of_floor z₀ out honest short (v1Attack_time k)

section Row

open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance ProtogaLattice.Exec.IVC.Lane
  ProtogaLattice.Exec.IVC.Lane.OpeningVerifier

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap)
  (s : AccShape) (host : Hosts μ s)

/-- **The row of the direct close at the v1 sizes with nine children**, for one base list,
pair of step circuits, block, layouts, words, aligned map and shape: `OpeningInstance.Row`
for the register of the game on any first table and the bound `v1Sized`. It holds what no
source fixes of the final proof's bytes and their verifier; each field is an interface. -/
abbrev V1Row : Type 1 :=
  OpeningInstance.Row (σ := fieldPermutation)
    (v1FreeReduced base circuits B lays words μ s host) v1Sized

variable {base circuits B lays words μ s host}

/-- **The limit of the final verifier**: it refuses a string of more than 80,000 bytes. -/
def v1ProofLimit : ℕ := 80000

/-- **The budget of the error terms outside the grinding term, at `N` queries and calls**:
`v1Budget` with the Fiat-Shamir error `N / 2^102`. The other `N / 2^102` of the
`N / 2^101` of `v1Budget` is left to the grinding term. -/
noncomputable def v1ByteBudget (N : ℕ) : ErrorTerms :=
  ⟨2, N / 2 ^ 102, 1 / 2 ^ 113, N / 2 ^ 105, N / 2 ^ 105, N / 2 ^ 104, N / 2 ^ 105⟩

/-- **Error terms within the byte budget, with a grinding term of at most `N / 2^102` added
to the Fiat-Shamir error, are within `v1Budget`.** -/
theorem v1ByteBudget_within (e : ErrorTerms) (N : ℕ) (ground : ℝ)
    (within : e.Within (v1ByteBudget N)) (small : ground ≤ N / 2 ^ 102) :
    (⟨e.slack, e.fserr + ground, e.εopen, e.δsetup, e.kernel, e.table, e.lifterr⟩ :
      ErrorTerms).Within (v1Budget N) := by
  refine ⟨within.slack, ?_, within.εopen, within.δsetup, within.kernel, within.table,
    within.lifterr⟩
  have fserr : e.fserr ≤ N / 2 ^ 102 := within.fserr
  show e.fserr + ground ≤ N / 2 ^ 101
  calc e.fserr + ground ≤ N / 2 ^ 102 + N / 2 ^ 102 := add_le_add fserr small
    _ = N / 2 ^ 101 := by ring

/-- **The grinding term at a number of hash calls is at most that number over `2^102`**,
for a row with at most `2^26` proofs of work: each call at each site errs with probability
at most `2^−128` (`OpeningVerifier.grind_error`). -/
theorem v1Ground_le (P : V1Row base circuits B lays words μ s host) (hashCalls : ℕ)
    (grinds : (grindBits P.steps).length ≤ 2 ^ 26) :
    P.ground hashCalls ≤ (hashCalls : ℕ) / 2 ^ 102 := by
  have cast : ((grindBits P.steps).length : ℝ) ≤ 2 ^ 26 := by exact_mod_cast grinds
  have work : (0 : ℝ) ≤ (hashCalls : ℕ) := Nat.cast_nonneg _
  calc P.ground hashCalls ≤ (hashCalls : ℕ) * (grindBits P.steps).length / 2 ^ 128 :=
        P.ground_le _
    _ ≤ (hashCalls : ℕ) * 2 ^ 26 / 2 ^ 128 :=
        div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left cast work) (by positivity)
    _ = (hashCalls : ℕ) / 2 ^ 102 := by ring

/-- **Every string that the final verifier accepts has at most 80,000 bytes and is the
encoding of a final proof of the row's format.** The bound is the verifier's own check of
the length: the format alone allows more (`OpeningFinalProof.length_encode_le`). -/
theorem accepted_length (P : V1Row base circuits B lays words μ s host) (seed : List UInt8)
    (stmt : Claim (v1Scheme base circuits B lays words seed).types Unit) (bytes : List UInt8)
    (accepted : P.verify v1ProofLimit seed stmt bytes = true) :
    bytes.length ≤ 80000 ∧ ∃ p, bytes = OpeningFinalProof.encode P.format p :=
  P.verify_length v1ProofLimit seed stmt bytes accepted

variable (base circuits B lays words μ s host) in
/-- **The row of the direct close at the v1 sizes in the ideal-permutation model**: a row
`V1Row` and an inner oracle that fixes the opening verifier's channel
(`OpeningInstance.IdealRow`). The field `channel` of the row is not read. -/
abbrev V1IdealRow : Type 1 :=
  OpeningInstance.IdealRow (σ := fieldPermutation)
    (v1FreeReduced base circuits B lays words μ s host) v1Sized

/-- **The restorations of the committed game's provers at the adversary's queries**:
`P.row.runs · (outer + inner + P.row.calls)`, one run of draws for each query of either
oracle and each of the outer verifier's own calls. `P.row.runs` is the least bound on the
runs of draws of the committed game, the opening argument's challenges included. The outer
step alone is proved at `73 · (outer + P.row.calls)`; this number is the one that the inner
step is assumed at. -/
noncomputable def v1IdealRestorations (P : V1IdealRow base circuits B lays words μ s host)
    (outer inner : ℕ) : ℕ :=
  P.row.restorations (outer + inner)

set_option maxRecDepth 8192 in
/-- **Soundness of the two-slot IVC at the v1 sizes for the verifier that reads the final
proof's bytes, in the ideal-permutation model, as a bound in the adversary's queries.**

The model, stated once. The outer transcript's permutation is uniform over the
permutations of 16 field elements, and the opening verifier's channel is fixed by an inner
oracle that is uniform over a finite type; the two are independent. The deployed verifier
uses Poseidon2 for the first and Keccak for the second. Replacing the ideal permutations by
Poseidon2 and Keccak is a heuristic step, and it is the only one that this statement leaves
to a fixed function in the two transcripts. Section 8 of DR-052 lists what stays about
Poseidon2 inside the instance.

The object. The final verifier `OpeningInstance.IdealRow.verify` at the limit of 80,000
bytes, for the register of the game on any first table (`v1FreeReduced`), at the deployed
instance of variant R with nine refresh children and the key of `2^20` ring elements
(`v1Scheme`). It is `OpeningInstance.Row.verify` with the outer transcript on the outer
permutation and the opening verifier on the channel of the inner oracle. What no source
fixes is the row `P`: the commit maps, the steps, the bad sets, the check, the grinding
plan, the format's numbers, the tag, the outer codec and the outer elements, and the inner
oracle with its channel.

The adversary. A member of the class `admits` with no advice, at most `outer` forward and
inverse queries of the outer permutation and at most `inner` queries of the inner oracle.
It gets a uniform 32-byte seed and its coins and prints a byte string. The class replaces
the profile `v1Attack k` of the earlier statement: the queries are counted and no longer
part of a machine's work. The class is a parameter because the model does not bound what an
adversary computes between queries, and `step` can hold only for a class whose members the
profile `X.attackC` can simulate. The empty class satisfies `step` and the statement then
says nothing: nothing here shows that a named class satisfies it.
`two_slot_ivc_sound_with_advice` is the statement for `S` bits of advice.

The hypotheses.

* `_accepting`: the verifier accepts some string at every seed, permutation and oracle
  (`IdealRow.Accepting`). The proof does not use it. A verifier that rejects everything
  has the conclusion at 0 with no hypothesis (`rejecting_ideal_sound`) and is excluded.
  No row is known to have it.
* `positive`: every draw of the outer game is decoded from at least one squeezed element.
  A property of the row's outer codec.
* `outerRuns`: the outer game of every seed has runs of at most 73 draws. A fact of the
  instance: it follows where some pair of tables exists (`IdealRow.shape_runsLe`).
* `few`: the outer queries and calls are at most `Q^12`.
* `step`: the inner step of the Fiat-Shamir transformation (`IdealRow.InnerStep`), over
  the uniform permutation and oracle, at `v1IdealRestorations` restorations, with the error
  `X.fserr` plus the grinding term at the inner queries. Not proved.
* `opening`: the opening assumption with a second commitment after the first coins
  (`two_checkpoint_opening_assumption`), for provers whose oracle is the uniform outer
  permutation. Not proved.
* `lift`: the lift from the committed game to the table game at the map of the two trees
  (`aligned_path_lift` at `DirectCloseCoin.fineEmb`), over the same permutation. An
  unfinished proof.
* `table`: the bound `X.table` on the table game for provers whose oracle is the uniform
  outer permutation (`IdealRow.TableGameUniform`). Not proved. The game's register hashes
  by rows on Poseidon2, so this hypothesis is still about a fixed function.

The conclusion. With `N = outer + P.row.calls` and `n = v1IdealRestorations P outer inner`,
the probability that the adversary prints a byte string that the final verifier accepts for
a statement with no valid run of the application (`IdealRow.Break`) is at most

    permSlack(Q^16, N) · finalBound(n) + ((N² + N) / (Q^4 − 1))

where `finalBound(n)` is
`X.slack · (((n + 1) · (X.εopen + 72 / 2^119) + X.δsetup) + kernel + table + lifterr) +
X.fserr + ground(inner)`. Proved in it: the outer step, that is the factor `permSlack`, the
term `Duplex.spongeError` and the count `73 · N` of the simulator's restorations
(`IdealRow.viewChance_le_hybrid`), and the 72 stage errors of `2^−119`. The other terms are
the numbers of the hypotheses.

What it does not say. The row is a parameter: nothing says that it is the pinned
verifier's, that its commit maps are binding, or that an honest prover's proof is within
80,000 bytes. Nothing says that the hypotheses hold together for one row and one class.
Nothing here is zero knowledge, and no adversary is quantum. -/
theorem two_slot_ivc_sound (outer inner : ℕ)
    (P : V1IdealRow base circuits B lays words μ s host) (X : P.row.Reduction)
    (admits : P.Class) (_accepting : P.Accepting v1ProofLimit)
    (positive : ∀ z : Fin 32 → UInt8,
      Codec.Positive (P.shape (List.ofFn z)) (P.row.codec (List.ofFn z)))
    (outerRuns : ∀ z : Fin 32 → UInt8, RunsLe (v1Runs + 1) (P.shape (List.ofFn z)) 0)
    (few : outer + P.row.calls ≤ Fintype.card (ZMod Q) ^ 12)
    (step : P.InnerStep X.codes admits
      (Argued.FinalBad (σ := fieldPermutation)
        (v1FreeReduced base circuits B lays words μ s host)) v1ProofLimit
      (v1Runs + 1) outer inner (v1IdealRestorations P outer inner) X.attackC X.slack
      (X.fserr + P.row.ground inner))
    (opening : two_checkpoint_opening_assumption P.row.protocol (fixedKey P.row.key)
      (fun τ : Perm (Block (ZMod Q) 12 4) => answer τ) X.rel X.Solves X.tree X.εopen X.δsetup
      X.codes X.kernel X.strategy)
    (lift : aligned_path_lift P.row.protocol (fixedKey P.row.key)
      (fun τ : Perm (Block (ZMod Q) 12 4) => answer τ) X.strategy
      (fun seed => (v1FreeReduced base circuits B lays words μ s host seed).game)
      (fun seed w => (v1FreeReduced base circuits B lays words μ s host seed).fineEmb v1Sized
        (P.row.commitMain seed) (P.row.argue seed) (fixedKey P.row.key seed)
        (P.row.commitFirst seed) w)
      (fun seed T => (v1Scheme base circuits B lays words seed).NoValidRun
        T.close.claim.statement)
      X.codes (v1FreeCodes base circuits B lays words μ s host) X.attackC X.attackT
      (v1IdealRestorations P outer inner) X.tableRestorations X.lifterr)
    (table : IdealRow.TableGameUniform
      (σ := fieldPermutation) (A := v1FreeReduced base circuits B lays words μ s host) (v1FreeCodes base circuits B lays words μ s host)
      X.attackT X.table) :
    P.Sound admits v1ProofLimit outer inner
      (permSlack (Fintype.card (Block (ZMod Q) 12 4)) (outer + P.row.calls) *
          finalBound X.slack (X.fserr + P.row.ground inner) X.εopen X.δsetup
            (X.kernel X.attackC (v1IdealRestorations P outer inner))
            (X.table X.tableRestorations) X.lifterr (List.replicate 72 (1 / 2 ^ 119))
            (v1IdealRestorations P outer inner) +
        ((Duplex.spongeError 1 0 (Fintype.card (ZMod Q) ^ 12) (Fintype.card (ZMod Q) ^ 4)
          (outer + P.row.calls) : ℚ) : ℝ)) :=
  P.ideal_composition X.codes (v1FreeCodes base circuits B lays words μ s host) X.rel X.Solves
    X.strategy X.kernel X.attackC X.attackT admits v1ProofLimit positive outerRuns
    (by norm_num) few
    (by rw [ZMod.card]; exact (show 2 ≤ Q by decide).trans (Nat.le_self_pow (by norm_num) Q))
    step opening
    (explained_path_lift_of_aligned
      (fun seed r w y accepted explained =>
        (v1FreeReduced base circuits B lays words μ s host seed).fine_explained_aligned v1Sized
          (P.row.commitMain seed) (P.row.argue seed) (fixedKey P.row.key seed)
          (P.row.commitFirst seed) (X.rel seed) r w y accepted explained)
      lift)
    table (v1FreeReduced_fits base circuits B lays words μ s host)
    (fun _ _ => ZMod.val_injective Q) (fun _ _ x => by rw [ZMod.card]; exact ZMod.val_lt x)

/-- **The same bound for an adversary with `advice` bits of advice that may depend on the
outer permutation and the inner oracle, at `2^advice` times the bound.** It is the guessing
bound (`IdealRow.Sound.advice`), for adversaries whose versions at each advice string are
of the class. It is useful below about 100 bits of advice and says nothing above. The
bound of the literature for a random permutation with advice, of the form
`(S · T + T²) / 2^c` in ePrint 2018/226, is not proved here for this verifier. -/
theorem two_slot_ivc_sound_with_advice (advice outer inner : ℕ)
    (P : V1IdealRow base circuits B lays words μ s host) (admits : P.Class) {bound : ℝ}
    (sound : P.Sound admits v1ProofLimit outer inner bound) :
    P.SoundWithAdvice admits v1ProofLimit advice outer inner (2 ^ advice * bound) :=
  sound.advice advice

set_option maxRecDepth 8192 in
/-- **Knowledge soundness of the same verifier at the committed tables, in the same
model.** For every event `Bad` of the accepted view and every adversary of the class with
no advice and at most `outer` and `inner` queries, there is a family of state-restoration
provers of the committed games, printed within `X.attackC`, with at most
`v1IdealRestorations` restorations, such that the strategy `X.strategy` reruns it at most
`2 (n + 2) X.tree` times in expectation and the probability that the verifier accepts the
adversary's string with a view in `Bad` is at most the bound of `two_slot_ivc_sound` with
the terms of the lift and the table game replaced by the probability that the strategy's
tables explain an accepted path with a view in `Bad`.

Assumed: `step` for `Bad` and `opening`. The lift and the table game are not used. The
extractor is the rewinding strategy of the opening assumption; it rewinds the composed
prover of the committed game, and the simulator of the outer step answers each query of
the adversary once. What it returns is the tables of the two commitments along the
accepted path, not the witnesses of a run of the application: a valid run from the tables
is what `lift` and `table` assume in `two_slot_ivc_sound`, and no extractor of a run is
stated. -/
theorem two_slot_ivc_knowledge (outer inner : ℕ)
    (P : V1IdealRow base circuits B lays words μ s host) (X : P.row.Reduction)
    (admits : P.Class)
    (Bad : ∀ seed, (v1FreeReduced base circuits B lays words μ s host seed).FineView → Prop)
    (positive : ∀ z : Fin 32 → UInt8,
      Codec.Positive (P.shape (List.ofFn z)) (P.row.codec (List.ofFn z)))
    (outerRuns : ∀ z : Fin 32 → UInt8, RunsLe (v1Runs + 1) (P.shape (List.ofFn z)) 0)
    (few : outer + P.row.calls ≤ Fintype.card (ZMod Q) ^ 12)
    (step : P.InnerStep X.codes admits Bad v1ProofLimit (v1Runs + 1) outer inner
      (v1IdealRestorations P outer inner) X.attackC X.slack (X.fserr + P.row.ground inner))
    (opening : two_checkpoint_opening_assumption P.row.protocol (fixedKey P.row.key)
      (fun τ : Perm (Block (ZMod Q) 12 4) => answer τ) X.rel X.Solves X.tree X.εopen X.δsetup
      X.codes X.kernel X.strategy)
    {tape : ℕ} (Adv : IdealAdversary P 0 tape) (admitted : admits tape Adv)
    (queries : Adv.Queries outer inner) :
    ∃ (tape' : ℕ) (prover : CommittedProvers (PermQuery (Block (ZMod Q) 12 4))
        (Block (ZMod Q) 12 4) P.row.protocol (fixedKey P.row.key) X.α tape'),
      Restorer.Prints (g := fun seed => (P.row.protocol seed).real (fixedKey P.row.key seed))
        X.attackC tape' X.codes prover ∧
      (∀ (z : Fin 32 → UInt8) (coins : Fin tape' → Bool),
        (prover (List.ofFn z) coins).AtMost (v1IdealRestorations P outer inner)) ∧
      pathReruns P.row.protocol (fixedKey P.row.key)
        (fun τ : Perm (Block (ZMod Q) 12 4) => answer τ) prover X.strategy ≤
          2 * ((v1IdealRestorations P outer inner : ℝ) + 2) * X.tree ∧
      P.viewChance Bad v1ProofLimit Adv ≤
        permSlack (Fintype.card (Block (ZMod Q) 12 4)) (outer + P.row.calls) *
            (X.slack * ((((v1IdealRestorations P outer inner : ℝ) + 1) *
                (X.εopen + (List.replicate 72 ((1 : ℝ) / 2 ^ 119)).sum) + X.δsetup) +
              X.kernel X.attackC (v1IdealRestorations P outer inner) +
              pathShare P.row.protocol (fixedKey P.row.key)
                (fun τ : Perm (Block (ZMod Q) 12 4) => answer τ) prover X.strategy
                (fun seed z => ∃ y, Committed.PathExplained (X.rel seed)
                  (fixedKey P.row.key seed) z y ∧ Bad seed y.1)) +
              (X.fserr + P.row.ground inner)) +
          ((Duplex.spongeError 1 0 (Fintype.card (ZMod Q) ^ 12) (Fintype.card (ZMod Q) ^ 4)
            (outer + P.row.calls) : ℚ) : ℝ) :=
  P.ideal_knowledge X.codes X.rel X.Solves X.strategy X.kernel X.attackC admits Bad
    v1ProofLimit positive outerRuns (by norm_num) few
    (by rw [ZMod.card]; exact (show 2 ≤ Q by decide).trans (Nat.le_self_pow (by norm_num) Q))
    step opening (v1FreeReduced_fits base circuits B lays words μ s host)
    (fun _ _ => ZMod.val_injective Q) (fun _ _ x => by rw [ZMod.card]; exact ZMod.val_lt x)
    Adv admitted queries

set_option maxRecDepth 8192 in
/-- **The bound at the byte budget**: where the committed game has runs of at most 72 draws,
the row has at most `2^26` proofs of work and the seven error terms are within
`v1ByteBudget` at `M = outer + inner + P.row.calls`, the bound of `two_slot_ivc_sound` is
at most `permSlack(Q^16, N) · M / 2^100 + (N² + N) / (Q^4 − 1)`. No evidence supports any of
the seven numbers; the budget is the one of the earlier statement with the queries in the
place of the work `258 · 2^k`. -/
theorem two_slot_ivc_sound_within {outer inner : ℕ}
    {P : V1IdealRow base circuits B lays words μ s host} {X : P.row.Reduction}
    {admits : P.Class}
    (sound : P.Sound admits v1ProofLimit outer inner
      (permSlack (Fintype.card (Block (ZMod Q) 12 4)) (outer + P.row.calls) *
          finalBound X.slack (X.fserr + P.row.ground inner) X.εopen X.δsetup
            (X.kernel X.attackC (v1IdealRestorations P outer inner))
            (X.table X.tableRestorations) X.lifterr (List.replicate 72 (1 / 2 ^ 119))
            (v1IdealRestorations P outer inner) +
        ((Duplex.spongeError 1 0 (Fintype.card (ZMod Q) ^ 12) (Fintype.card (ZMod Q) ^ 4)
          (outer + P.row.calls) : ℚ) : ℝ)))
    (asked : 1 ≤ outer + inner + P.row.calls) (factor : 0 ≤ X.slack)
    (grinds : (grindBits P.row.steps).length ≤ 2 ^ 26)
    (runs : ∀ z : Fin 32 → UInt8,
      RunsLe v1Runs ((P.row.protocol (List.ofFn z)).real (fixedKey P.row.key (List.ofFn z))) 0)
    (budget : (X.terms (v1IdealRestorations P outer inner)).Within
      (v1ByteBudget (outer + inner + P.row.calls))) :
    P.Sound admits v1ProofLimit outer inner
      (permSlack (Fintype.card (Block (ZMod Q) 12 4)) (outer + P.row.calls) *
          (((outer + inner + P.row.calls : ℕ) : ℝ) / 2 ^ 100) +
        ((Duplex.spongeError 1 0 (Fintype.card (ZMod Q) ^ 12) (Fintype.card (ZMod Q) ^ 4)
          (outer + P.row.calls) : ℚ) : ℝ)) := by
  have ground : P.row.ground inner ≤ ((outer + inner + P.row.calls : ℕ) : ℝ) / 2 ^ 102 :=
    (v1Ground_le P.row inner grinds).trans (div_le_div_of_nonneg_right
      (Nat.cast_le.mpr (by omega)) (by positivity))
  exact sound.mono (add_le_add (mul_le_mul_of_nonneg_left
    (bound_le_of_within
      ⟨X.slack, X.fserr + P.row.ground inner, X.εopen, X.δsetup,
        X.kernel X.attackC (v1IdealRestorations P outer inner), X.table X.tableRestorations,
        X.lifterr⟩
      (outer + inner + P.row.calls) (v1IdealRestorations P outer inner) asked
      (P.row.restorations_le runs (outer + inner)) factor
      (v1ByteBudget_within (X.terms (v1IdealRestorations P outer inner)) _ _ budget ground))
    (permSlack_nonneg _ _)) le_rfl)

/-- **A verifier that rejects everything has the conclusion at 0 with no hypothesis.** So
the conclusion of `two_slot_ivc_sound` alone does not tell a sound verifier from one that
accepts nothing; `_accepting` excludes this one. -/
theorem rejecting_ideal_sound (P : V1IdealRow base circuits B lays words μ s host)
    (admits : P.Class) (outer inner : ℕ)
    (rejects : ∀ τ ρ seed stmt bytes, P.verify τ ρ v1ProofLimit seed stmt bytes = false) :
    P.Sound admits v1ProofLimit outer inner 0 ∧ ¬ P.Accepting v1ProofLimit := by
  classical
  refine ⟨fun tape Adv _ _ => le_of_eq ?_, fun accepting => ?_⟩
  · unfold IdealRow.chance
    have none : ∀ (z : Fin 32 → UInt8) (coins : Fin tape → Bool) (ρ : P.Inner),
        #{τ : Perm (Block (ZMod Q) 12 4) | P.Break τ ρ v1ProofLimit (List.ofFn z)
          (Adv.output τ ρ (List.ofFn z) coins)} = 0 := fun z coins ρ =>
      Finset.card_eq_zero.mpr (Finset.filter_eq_empty_iff.mpr fun τ _ ⟨stmt, verified, _⟩ =>
        Bool.false_ne_true ((rejects τ ρ _ stmt _).symm.trans verified))
    simp only [none, Nat.cast_zero, zero_div, Finset.expect_const_zero]
    simp [seedMean]
  · obtain ⟨stmt, bytes, verified⟩ := accepting 1 P.inhabited.some fun _ => 0
    exact Bool.false_ne_true ((rejects _ _ _ stmt bytes).symm.trans verified)

end Row

/-- **The top soundness statement of the two-slot IVC at the v1 sizes, as a proposition**:
`two_slot_ivc_sound` for every number of queries, base list, pair of step circuits, block,
layouts, words, aligned map, shape, row with its inner oracle, reduction and class of
adversaries. It is in the ideal-permutation model and about the verifier that reads the
final proof's bytes. It is conditional on the verifier accepting a string at every seed,
the outer codec's draws, the runs of draws of the outer game, the number of queries, the
inner step of the Fiat-Shamir transformation, the opening assumption, the lift and the
bound of the table game. -/
def V1RTwoSlotIvcSound : Prop :=
  ∀ (outer inner : ℕ) (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))
    (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (P : V1IdealRow base circuits B lays words μ s host) (X : P.row.Reduction)
    (admits : P.Class),
    P.Accepting v1ProofLimit →
    (∀ z : Fin 32 → UInt8,
      Codec.Positive (P.shape (List.ofFn z)) (P.row.codec (List.ofFn z))) →
    (∀ z : Fin 32 → UInt8, RunsLe (v1Runs + 1) (P.shape (List.ofFn z)) 0) →
    outer + P.row.calls ≤ Fintype.card (ZMod Q) ^ 12 →
    P.InnerStep X.codes admits
      (Argued.FinalBad (σ := fieldPermutation)
        (v1FreeReduced base circuits B lays words μ s host)) v1ProofLimit
      (v1Runs + 1) outer inner (v1IdealRestorations P outer inner) X.attackC X.slack
      (X.fserr + P.row.ground inner) →
    two_checkpoint_opening_assumption P.row.protocol (OpeningInstance.fixedKey P.row.key)
      (fun τ : Perm (Block (ZMod Q) 12 4) => answer τ) X.rel X.Solves X.tree X.εopen X.δsetup
      X.codes X.kernel X.strategy →
    aligned_path_lift P.row.protocol (OpeningInstance.fixedKey P.row.key)
      (fun τ : Perm (Block (ZMod Q) 12 4) => answer τ) X.strategy
      (fun seed => (v1FreeReduced base circuits B lays words μ s host seed).game)
      (fun seed w => (v1FreeReduced base circuits B lays words μ s host seed).fineEmb v1Sized
        (P.row.commitMain seed) (P.row.argue seed) (OpeningInstance.fixedKey P.row.key seed)
        (P.row.commitFirst seed) w)
      (fun seed T => (v1Scheme base circuits B lays words seed).NoValidRun
        T.close.claim.statement)
      X.codes (v1FreeCodes base circuits B lays words μ s host) X.attackC X.attackT
      (v1IdealRestorations P outer inner) X.tableRestorations X.lifterr →
    OpeningInstance.IdealRow.TableGameUniform
      (σ := fieldPermutation) (A := v1FreeReduced base circuits B lays words μ s host)
      (v1FreeCodes base circuits B lays words μ s host) X.attackT X.table →
    P.Sound admits v1ProofLimit outer inner
      (permSlack (Fintype.card (Block (ZMod Q) 12 4)) (outer + P.row.calls) *
          finalBound X.slack (X.fserr + P.row.ground inner) X.εopen X.δsetup
            (X.kernel X.attackC (v1IdealRestorations P outer inner))
            (X.table X.tableRestorations) X.lifterr (List.replicate 72 (1 / 2 ^ 119))
            (v1IdealRestorations P outer inner) +
        ((Duplex.spongeError 1 0 (Fintype.card (ZMod Q) ^ 12) (Fintype.card (ZMod Q) ^ 4)
          (outer + P.row.calls) : ℚ) : ℝ))

theorem v1RTwoSlotIvcSound : V1RTwoSlotIvcSound :=
  fun outer inner _ _ _ _ _ _ _ _ P X admits accepting positive outerRuns few step opening
      lift table =>
    two_slot_ivc_sound outer inner P X admits accepting positive outerRuns few step opening
      lift table

end ProtogaLattice.Tests.TwoSlotIvcSound

#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.v1Work_eq
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.statement_le_control
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.v1Attack_work
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.v1Attack_mono
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.budget_arithmetic
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.v1Budget_bound
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.v1Budget_mono
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.bound_le_of_within
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.bound_lt_one
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.cap_arithmetic
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.restorations_le_of_target
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.honest_le_v1Restorations
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.two_slot_ivc_sound_elements
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.two_slot_ivc_sound_elements_of_separated
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.rejecting_never_broken
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.two_slot_ivc_sound_truncated
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.v1Attack_time
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.v1Attack_weak_printer
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.v1ByteBudget_within
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.v1Ground_le
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.accepted_length
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.two_slot_ivc_sound
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.two_slot_ivc_sound_with_advice
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.two_slot_ivc_knowledge
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.two_slot_ivc_sound_within
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.rejecting_ideal_sound
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSound.v1RTwoSlotIvcSound
#audit_axioms ProtogaLattice.Compression.acceptedShare_le_of_table
#audit_axioms ProtogaLattice.Compression.Game.calls_leaves
#audit_axioms ProtogaLattice.Compression.Game.callsFrom_leaves
#audit_axioms ProtogaLattice.Compression.Game.callsFrom_map
#audit_axioms ProtogaLattice.Compression.Game.compiledRun_map
#audit_axioms ProtogaLattice.Compression.Game.compiledRun_unerase
#audit_axioms ProtogaLattice.Compression.Game.compiledRun_unerase_cast
#audit_axioms ProtogaLattice.Compression.Game.leaves_map_value
#audit_axioms ProtogaLattice.Compression.Game.map_map
#audit_axioms ProtogaLattice.Compression.Game.positive_leaves
#audit_axioms ProtogaLattice.Compression.Game.positive_map
#audit_axioms ProtogaLattice.Compression.Game.runsLe_erase
#audit_axioms ProtogaLattice.Compression.Game.runsLe_leaves
#audit_axioms ProtogaLattice.Compression.Game.runsLe_map
#audit_axioms ProtogaLattice.Compression.seedMean_affine
#audit_axioms ProtogaLattice.Compression.two_transcripts_uniform_le_sim
#audit_axioms ProtogaLattice.Compression.TwoOracle.queryBound_fixInner
#audit_axioms ProtogaLattice.Compression.TwoOracle.run_fixInner
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.IdealAdversary.fix_queries
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.IdealRow.break_iff
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.IdealRow.chance_eq_viewChance
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.IdealRow.chance_le_sum_fix
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.IdealRow.ideal_composition
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.IdealRow.ideal_knowledge
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.IdealRow.shape_runsLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.IdealRow.Sound.advice
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.IdealRow.Sound.mono
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.IdealRow.viewChance_le_hybrid
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.Row.accepts_eq_acceptsOn
#audit_axioms ProtogaLattice.Compression.Game.bind_bind private_in ProtogaLattice.Proofs.Compression.Opening.IdealLeaves
#audit_axioms ProtogaLattice.Compression.Game.bind_pure_map private_in ProtogaLattice.Proofs.Compression.Opening.IdealLeaves
