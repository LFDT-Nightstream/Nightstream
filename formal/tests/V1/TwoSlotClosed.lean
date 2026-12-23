import ProtogaLattice.Proofs.FPrime.TwoSlot.V1Gadgets
import tests.V1.TwoSlotIVC

/-!
# The two-slot IVC at v1 over its two step circuits, with no step-circuit hypothesis

Decision record: `paper/decisions/DR-020-refresh.md`, section 5. `v1Steps` is `v1TwoSlot` with the
light and the refresh step circuit as its two circuits: each is the link rows, `stepFC` over that
kind's fold verifier (`v1Gadgets`) and the application's block. Both are sound and complete for
their layouts (`v1StepLayout`), so the targets of `tests.V1.TwoSlotIVC` hold of `v1Steps` without
`StepSound` or `StepComplete` as a hypothesis. Each `def … : Prop` states one claim, and the
`theorem` after it proves it from the library.

* `V1TwoSlotStepsShape`: `v1Steps` is `v1TwoSlot` at the two assembled circuits.
* `V1TwoSlotRefreshStepSize`: the refresh step circuit takes 285,568 columns and 286,852 rows
  after 16,740 input columns with 9 children, and 304,146 and 305,444 after 17,968 with 10. A
  block's rows start at 286,860 and its own columns at 302,317 with 9 children, and at 305,452 and
  322,123 with 10.
* `V1StepFits`: a block fits both step circuits with its spans. `V1TwoSlotStepsFit`: the reference
  block fits from `2^19` columns.
* `V1TwoSlotStepsSound`, `V1TwoSlotStepsComplete`: both step circuits are sound, and complete, for
  their layouts.
* `V1TwoSlotStepsKnowledge`, `V1TwoSlotStepsKnowledgeAt`: Lemma 17's conclusion from the fold's
  knowledge soundness (`Assumption1`), closure and the block's rows fitting.
* `V1TwoSlotStepsIVCComplete`, `V1TwoSlotStepsLongRun`: the honest final proof of every valid run
  of fewer than `q` steps is accepted, for every block that fits.
-/

namespace ProtogaLattice.Tests.TwoSlotClosed

open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotIVC

attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

theorem nine_children : 9 + 1 < 2 ^ 32 := by norm_num

theorem ten_children : 10 + 1 < 2 ^ 32 := by norm_num

/-- v1's cap of `64` on a slot's depth is below `q`. -/
theorem cap_lt : Params.TwoSlot.cap < Q := by decide

/-- Both fold verifiers on the shape of `v1TwoSlot`: the light one with the guard `depth < 2^6`
and the refresh one with the guard `depth = 2^6` and `K` children. -/
def v1Folds {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (K : ℕ) (hK : K + 1 < 2 ^ 32) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4) :
    ∀ kind, FoldGadget (stepShape (v1TwoSlot h8 K seed circuits B) h8) kind :=
  v1Gadgets (v1TwoSlot h8 K seed circuits B) h8 rfl hK rfl

/-- The two-slot IVC at v1 with `K` children over its two step circuits: each kind's circuit is
the link rows, `stepFC` over that kind's fold verifier and the block `B`, under the lane layouts
`lays` with the words `words`. -/
def v1Steps {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (K : ℕ) (hK : K + 1 < 2 ^ 32) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)) :
    LaneTwoSlotIVC Q 2 64 64 17 6 19 ℓz 4 3 1 :=
  stepIVC (v1TwoSlot h8 K seed circuits B) h8 (v1Folds h8 K hK seed circuits B) lays words

/-- A kind's layout of `v1Steps`: it reads the inputs, the application's witness and the outputs
off the circuit's columns and writes the prover's assignment. -/
def v1StepLayout {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (K : ℕ) (hK : K + 1 < 2 ^ 32) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)) (kind : CircuitKind) :
    (v1Steps h8 K hK seed circuits B lays words).Layout kind :=
  stepLayout (v1TwoSlot h8 K seed circuits B) h8 (v1Folds h8 K hK seed circuits B) lays words kind

/-! ## The scheme and the refresh step circuit's size -/

/-- `v1Steps` is `v1TwoSlot` under the same seed and application whose light and refresh circuits
are the link rows and each kind's assembled rows, under that kind's layout and words. -/
def V1TwoSlotStepsShape (K : ℕ) (hK : K + 1 < 2 ^ 32) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)),
    v1Steps h8 K hK seed circuits B lays words =
      v1TwoSlot h8 K seed
        ⟨LaneTwoSlotIVC.linkedCircuit 4 (stepBlock (v1Folds h8 K hK seed circuits B .light))
            lays.light words.light,
          LaneTwoSlotIVC.linkedCircuit 4 (stepBlock (v1Folds h8 K hK seed circuits B .refresh))
            lays.refresh words.refresh⟩ B

theorem v1TwoSlotStepsShape (K : ℕ) (hK : K + 1 < 2 ^ 32) : V1TwoSlotStepsShape K hK :=
  fun _ _ _ _ _ _ => rfl

/-- At v1 with `K` children, for any seed, circuits and application: the refresh step circuit
takes `cols` columns and `rows` rows from any start; its inputs take `ins` columns; and in its
assembly, after the 8 link rows and the constant and 8 public columns, a block's rows start at
`firstRow` and its own columns at `firstCol`. -/
def V1TwoSlotRefreshStepSize (K : ℕ) (hK : K + 1 < 2 ^ 32) (cols rows ins firstRow firstCol : ℕ) :
    Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4),
    (stepOn (v1Folds h8 K hK seed circuits B .refresh)).Sized cols rows ∧
      (stepInSlot (v1Folds h8 K hK seed circuits B .refresh)).width = ins ∧
      4 + 4 + (stepRows (v1Folds h8 K hK seed circuits B .refresh)).length = firstRow ∧
      1 + 4 + 4 + stepEnd (v1Folds h8 K hK seed circuits B .refresh) = firstCol

set_option maxRecDepth 100000 in
theorem v1TwoSlotRefreshStepSize :
    V1TwoSlotRefreshStepSize 9 nine_children 285568 286852 16740 286860 302317 ∧
      V1TwoSlotRefreshStepSize 10 ten_children 304146 305444 17968 305452 322123 := by
  refine ⟨fun h8 seed circuits B => ⟨?_, ?_, ?_, ?_⟩, fun h8 seed circuits B => ⟨?_, ?_, ?_, ?_⟩⟩
  · exact stepRefresh_v1_sized_nine (v1TwoSlot h8 9 seed circuits B) h8 rfl nine_children cap_lt
      rfl rfl rfl _
  · exact stepInSlot_refresh_v1 (v1TwoSlot h8 9 seed circuits B) h8 rfl nine_children cap_lt rfl
      rfl
  · exact congrArg (4 + 4 + ·) (stepRows_refresh_v1_nine (v1TwoSlot h8 9 seed circuits B) h8 rfl
      nine_children cap_lt rfl rfl rfl)
  · exact congrArg (1 + 4 + 4 + ·) (stepEnd_refresh_v1_nine (v1TwoSlot h8 9 seed circuits B) h8
      rfl nine_children cap_lt rfl rfl rfl)
  · exact stepRefresh_v1_sized_ten (v1TwoSlot h8 10 seed circuits B) h8 rfl ten_children cap_lt
      rfl rfl rfl _
  · exact stepInSlot_refresh_v1 (v1TwoSlot h8 10 seed circuits B) h8 rfl ten_children cap_lt rfl
      rfl
  · exact congrArg (4 + 4 + ·) (stepRows_refresh_v1_ten (v1TwoSlot h8 10 seed circuits B) h8 rfl
      ten_children cap_lt rfl rfl rfl)
  · exact congrArg (1 + 4 + 4 + ·) (stepEnd_refresh_v1_ten (v1TwoSlot h8 10 seed circuits B) h8
      rfl ten_children cap_lt rfl rfl rfl)

/-! ## A block that fits -/

/-- A block on a state of 4 fits both step circuits with its spans: its rows from `firstRow` end
within `2^25`, its own columns from `firstCol` within `2^{ℓz}`, it has one span an own column, the
span layout from `firstCol` on 41 digits takes at most the key's `2^19` elements, and every own
column on a `lane` span holds `−1`, `0` or `1` in every valid witness. -/
def V1StepFits (firstRow firstCol ℓz : ℕ) (B : Block Q 4) (spans : List Span) : Prop :=
  firstRow + B.rows.length ≤ 2 ^ 25 ∧ firstCol + B.k ≤ 2 ^ ℓz ∧ spans.length = B.k ∧
    spanElements 64 41 firstCol spans ≤ 2 ^ 19 ∧ B.FitsSpans spans

/-- The reference block, a Poseidon2 hash chain of 150 own columns and 154 rows on `field` spans,
fits both step circuits with 9 and with 10 children from `2^19` columns. -/
def V1TwoSlotStepsFit : Prop :=
  ∀ ℓz, 19 ≤ ℓz → V1StepFits 286860 302317 ℓz chainApp.block chainApp.block.fields ∧
    V1StepFits 305452 322123 ℓz chainApp.block chainApp.block.fields

theorem v1TwoSlotStepsFit : V1TwoSlotStepsFit := by
  intro ℓz h19
  have hpow : 2 ^ 19 ≤ 2 ^ ℓz := Nat.pow_le_pow_right (by norm_num) h19
  have hcount : spanLanes 41 chainApp.block.fields = 41 * 150 := by
    rw [spanLanes, Block.fields, chainApp_block_sized.1, List.count_replicate,
      List.count_replicate]
    decide
  unfold V1StepFits spanElements
  rw [chainApp_block_sized.1, chainApp_block_sized.2, Block.length_fields,
    chainApp_block_sized.1, hcount]
  exact ⟨⟨by norm_num, le_trans (by norm_num) hpow, rfl, by norm_num,
      chainApp.block.fitsSpans_fields⟩,
    ⟨by norm_num, le_trans (by norm_num) hpow, rfl, by norm_num,
      chainApp.block.fitsSpans_fields⟩⟩

/-! ## Both step circuits are sound and complete -/

/-- At v1 with `K` children, under any lane layouts: each kind's step circuit is sound for its
layout (`StepSound`) for every block whose rows from `firstRow` end within `2^25`. -/
def V1TwoSlotStepsSound (K : ℕ) (hK : K + 1 < 2 ^ 32) (firstRow : ℕ) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)),
    firstRow + B.rows.length ≤ 2 ^ 25 →
    ∀ kind, (v1Steps h8 K hK seed circuits B lays words).StepSound kind
      (v1StepLayout h8 K hK seed circuits B lays words kind)

theorem v1TwoSlotStepsSound :
    V1TwoSlotStepsSound 9 nine_children 286860 ∧ V1TwoSlotStepsSound 10 ten_children 305452 :=
  ⟨fun h8 seed circuits B lays words hR =>
      v1Gadgets_sound (v1TwoSlot h8 9 seed circuits B) h8 rfl nine_children rfl rfl rfl
        (stepRows_refresh_v1_nine (v1TwoSlot h8 9 seed circuits B) h8 rfl nine_children
          cap_lt rfl rfl rfl) (by norm_num) lays words hR,
    fun h8 seed circuits B lays words hR =>
      v1Gadgets_sound (v1TwoSlot h8 10 seed circuits B) h8 rfl ten_children rfl rfl rfl
        (stepRows_refresh_v1_ten (v1TwoSlot h8 10 seed circuits B) h8 rfl ten_children
          cap_lt rfl rfl rfl) (by norm_num) lays words hR⟩

/-- At v1 with `K` children, on the span layouts from column 124,701 for the light kind and
`firstCol` for the refresh kind: each kind's step circuit is complete for its layout
(`StepComplete`) for every block that fits with its spans. -/
def V1TwoSlotStepsComplete (K : ℕ) (hK : K + 1 < 2 ^ 32) (firstRow firstCol : ℕ) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4) (spans : List Span)
    (words : Slots (List ℕ)), V1StepFits firstRow firstCol ℓz B spans →
    ∀ kind, (v1Steps h8 K hK seed circuits B (stepSpanLays ℓz firstCol spans) words).StepComplete
      kind (v1StepLayout h8 K hK seed circuits B (stepSpanLays ℓz firstCol spans) words kind)

theorem v1TwoSlotStepsComplete :
    V1TwoSlotStepsComplete 9 nine_children 286860 302317 ∧
      V1TwoSlotStepsComplete 10 ten_children 305452 322123 :=
  ⟨fun h8 seed circuits B spans words fits =>
      v1Gadgets_complete (v1TwoSlot h8 9 seed circuits B) h8 rfl nine_children rfl rfl rfl
        (stepRows_refresh_v1_nine (v1TwoSlot h8 9 seed circuits B) h8 rfl nine_children
          cap_lt rfl rfl rfl)
        (stepEnd_refresh_v1_nine (v1TwoSlot h8 9 seed circuits B) h8 rfl nine_children
          cap_lt rfl rfl rfl) (by norm_num) (by norm_num) spans words fits.2.2.1
        fits.2.2.2.1 fits.2.2.2.2 fits.1 fits.2.1,
    fun h8 seed circuits B spans words fits =>
      v1Gadgets_complete (v1TwoSlot h8 10 seed circuits B) h8 rfl ten_children rfl rfl rfl
        (stepRows_refresh_v1_ten (v1TwoSlot h8 10 seed circuits B) h8 rfl ten_children
          cap_lt rfl rfl rfl)
        (stepEnd_refresh_v1_ten (v1TwoSlot h8 10 seed circuits B) h8 rfl ten_children
          cap_lt rfl rfl rfl) (by norm_num) (by norm_num) spans words fits.2.2.1
        fits.2.2.2.1 fits.2.2.2.2 fits.1 fits.2.1⟩

/-! ## Knowledge soundness -/

/-- IVC knowledge soundness of the two-slot scheme at v1 with `K` children over its two step
circuits, in Lemma 17's shape, for claims of at most `n` steps at any `n`, under any lane layouts.
Hypotheses: the block's rows from `firstRow` end within `2^25`; the fold of either kind is
knowledge sound for the running relation at `gamma K` with error `ε` (`Assumption1`); and the
stages of the reverse extraction stay admitted (`Closed`). No hypothesis is left on either step
circuit. Conclusion: as `V1TwoSlotKnowledge`. -/
def V1TwoSlotStepsKnowledge (K : ℕ) (hK : K + 1 < 2 ^ 32) (firstRow : ℕ) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)),
    firstRow + B.rows.length ≤ 2 ^ 25 →
    let X := v1Steps h8 K hK seed circuits B lays words
    let lay := v1StepLayout h8 K hK seed circuits B lays words
    ∀ (βf β : ℕ) (Admitted : NifsAdversary X.types → Prop)
      (StageAdmitted : Stage X.types (Slots X.shape.AccWitness) → Prop)
      (Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop) (ε : ℝ),
      Assumption1 X.scheme (X.relations βf β lay) Admitted Efficient ε →
      Closed X.scheme (X.relations βf β lay) Admitted StageAdmitted Efficient →
      ∀ (A : Adversary X.types (Slots X.shape.AccWitness)) (n : ℕ),
        StageAdmitted (A.stage X.scheme fun _ _ W => W) → (∀ t, (A.claim t).steps ≤ n) →
        ∃ ch : Chain X.scheme (X.relations βf β lay) (A.stage X.scheme fun _ _ W => W) n,
          ch.Efficient Efficient ∧
            ((ch.last.failures X.scheme (X.relations βf β lay) X.finalCheck).card : ℝ) ≤
              n * ε * Fintype.card ch.last.Tape

theorem v1TwoSlotStepsKnowledge :
    V1TwoSlotStepsKnowledge 9 nine_children 286860 ∧
      V1TwoSlotStepsKnowledge 10 ten_children 305452 :=
  ⟨fun h8 seed circuits B lays words hR βf β _ _ _ _ hA hcl A n hs hn =>
      (v1Steps h8 9 nine_children seed circuits B lays words).knowledgeSound
        (v1StepLayout h8 9 nine_children seed circuits B lays words)
        (v1TwoSlotStepsSound.1 h8 seed circuits B lays words hR) le_rfl
        Params.TwoSlot.fits_nine βf β hA hcl A n hs hn,
    fun h8 seed circuits B lays words hR βf β _ _ _ _ hA hcl A n hs hn =>
      (v1Steps h8 10 ten_children seed circuits B lays words).knowledgeSound
        (v1StepLayout h8 10 ten_children seed circuits B lays words)
        (v1TwoSlotStepsSound.2 h8 seed circuits B lays words hR) le_rfl
        Params.TwoSlot.fits_ten βf β hA hcl A n hs hn⟩

/-- `V1TwoSlotStepsKnowledge` against a class of stages per number of stages left, in place of
one class closed under extraction, as `V1TwoSlotKnowledgeAt`. -/
def V1TwoSlotStepsKnowledgeAt (K : ℕ) (hK : K + 1 < 2 ^ 32) (firstRow : ℕ) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)),
    firstRow + B.rows.length ≤ 2 ^ 25 →
    let X := v1Steps h8 K hK seed circuits B lays words
    let lay := v1StepLayout h8 K hK seed circuits B lays words
    ∀ (βf β : ℕ) (Admitted : NifsAdversary X.types → Prop)
      (StageAdmittedAt : ℕ → Stage X.types (Slots X.shape.AccWitness) → Prop)
      (Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop) (ε : ℝ),
      Assumption1 X.scheme (X.relations βf β lay) Admitted Efficient ε →
      (∀ k st, StageAdmittedAt (k + 1) st → Admitted st.nifs) →
      (∀ k st (E : NifsExtractor st.nifs), StageAdmittedAt (k + 1) st → Efficient st.nifs E →
        StageAdmittedAt k (st.next X.scheme (X.relations βf β lay) E)) →
      ∀ (A : Adversary X.types (Slots X.shape.AccWitness)) (n : ℕ),
        StageAdmittedAt n (A.stage X.scheme fun _ _ W => W) → (∀ t, (A.claim t).steps ≤ n) →
        ∃ ch : Chain X.scheme (X.relations βf β lay) (A.stage X.scheme fun _ _ W => W) n,
          ch.Efficient Efficient ∧
            ((ch.last.failures X.scheme (X.relations βf β lay) X.finalCheck).card : ℝ) ≤
              n * ε * Fintype.card ch.last.Tape

theorem v1TwoSlotStepsKnowledgeAt :
    V1TwoSlotStepsKnowledgeAt 9 nine_children 286860 ∧
      V1TwoSlotStepsKnowledgeAt 10 ten_children 305452 :=
  ⟨fun h8 seed circuits B lays words hR βf β _ _ _ _ hA nifs next A n hs hn =>
      (v1Steps h8 9 nine_children seed circuits B lays words).knowledgeSoundAt
        (v1StepLayout h8 9 nine_children seed circuits B lays words)
        (v1TwoSlotStepsSound.1 h8 seed circuits B lays words hR) le_rfl
        Params.TwoSlot.fits_nine βf β hA nifs next A n hs hn,
    fun h8 seed circuits B lays words hR βf β _ _ _ _ hA nifs next A n hs hn =>
      (v1Steps h8 10 ten_children seed circuits B lays words).knowledgeSoundAt
        (v1StepLayout h8 10 ten_children seed circuits B lays words)
        (v1TwoSlotStepsSound.2 h8 seed circuits B lays words hR) le_rfl
        Params.TwoSlot.fits_ten βf β hA nifs next A n hs hn⟩

/-! ## Completeness -/

/-- IVC completeness of the two-slot scheme at v1 with `K` children over its two step circuits, on
the span layouts from column 124,701 for the light kind and `firstCol` for the refresh kind: for
every block that fits with its spans, the honest prover's final proof, with both slot witnesses,
is accepted for every valid run of at most `bound < q` steps. No hypothesis is left on either step
circuit or either fold. -/
def V1TwoSlotStepsIVCComplete (K : ℕ) (hK : K + 1 < 2 ^ 32) (firstRow firstCol : ℕ) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4) (spans : List Span)
    (words : Slots (List ℕ)), V1StepFits firstRow firstCol ℓz B spans →
    let X := v1Steps h8 K hK seed circuits B (stepSpanLays ℓz firstCol spans) words
    let lay := v1StepLayout h8 K hK seed circuits B (stepSpanLays ℓz firstCol spans) words
    ∀ bound < Q, X.scheme.Complete X.finalCheck ((X.prover lay).prove X.config) bound

theorem v1TwoSlotStepsIVCComplete :
    V1TwoSlotStepsIVCComplete 9 nine_children 286860 302317 ∧
      V1TwoSlotStepsIVCComplete 10 ten_children 305452 322123 :=
  ⟨fun h8 seed circuits B spans words fits _ hbound =>
      v1TwoSlot_complete h8 9 Params.TwoSlot.fits_nine seed _ B
        (v1StepLayout h8 9 nine_children seed circuits B (stepSpanLays _ 302317 spans) words)
        (v1TwoSlotStepsComplete.1 h8 seed circuits B spans words fits) hbound,
    fun h8 seed circuits B spans words fits _ hbound =>
      v1TwoSlot_complete h8 10 Params.TwoSlot.fits_ten seed _ B
        (v1StepLayout h8 10 ten_children seed circuits B (stepSpanLays _ 322123 spans) words)
        (v1TwoSlotStepsComplete.2 h8 seed circuits B spans words fits) hbound⟩

/-- A run that passes a refresh, as `V1TwoSlotLongRun`. At v1 with `K` children over its two step
circuits, for every block that fits with its spans, the honest final proof of every valid run of
`n` steps with `130 ≤ n < q` is accepted. Its fold at index `64` is the refresh of the light slot
(`V1TwoSlotLongRun`). -/
def V1TwoSlotStepsLongRun (K : ℕ) (hK : K + 1 < 2 ^ 32) (firstRow firstCol : ℕ) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4) (spans : List Span)
    (words : Slots (List ℕ)), V1StepFits firstRow firstCol ℓz B spans →
    let X := v1Steps h8 K hK seed circuits B (stepSpanLays ℓz firstCol spans) words
    let lay := v1StepLayout h8 K hK seed circuits B (stepSpanLays ℓz firstCol spans) words
    ∀ (z0 : Fin 4 → Fin Q) (ws : List (Fin X.ww → Fin Q)), X.scheme.ValidRun z0 ws →
      130 ≤ ws.length → ws.length < Q →
      X.scheme.Accepts X.finalCheck
        ⟨ws.length, z0, ws.foldl X.scheme.step z0, (X.prover lay).prove X.config z0 ws⟩

theorem v1TwoSlotStepsLongRun :
    V1TwoSlotStepsLongRun 9 nine_children 286860 302317 ∧
      V1TwoSlotStepsLongRun 10 ten_children 305452 322123 :=
  ⟨fun h8 seed circuits B spans words fits z0 ws valid _ short =>
      v1TwoSlotStepsIVCComplete.1 h8 seed circuits B spans words fits _ short z0 ws valid le_rfl,
    fun h8 seed circuits B spans words fits z0 ws valid _ short =>
      v1TwoSlotStepsIVCComplete.2 h8 seed circuits B spans words fits _ short z0 ws valid le_rfl⟩

end ProtogaLattice.Tests.TwoSlotClosed

#audit_axioms ProtogaLattice.Tests.TwoSlotClosed.nine_children
#audit_axioms ProtogaLattice.Tests.TwoSlotClosed.ten_children
#audit_axioms ProtogaLattice.Tests.TwoSlotClosed.cap_lt
#audit_axioms ProtogaLattice.Tests.TwoSlotClosed.v1TwoSlotStepsShape
#audit_axioms ProtogaLattice.Tests.TwoSlotClosed.v1TwoSlotRefreshStepSize
#audit_axioms ProtogaLattice.Tests.TwoSlotClosed.v1TwoSlotStepsFit
#audit_axioms ProtogaLattice.Tests.TwoSlotClosed.v1TwoSlotStepsSound
#audit_axioms ProtogaLattice.Tests.TwoSlotClosed.v1TwoSlotStepsComplete
#audit_axioms ProtogaLattice.Tests.TwoSlotClosed.v1TwoSlotStepsKnowledge
#audit_axioms ProtogaLattice.Tests.TwoSlotClosed.v1TwoSlotStepsKnowledgeAt
#audit_axioms ProtogaLattice.Tests.TwoSlotClosed.v1TwoSlotStepsIVCComplete
#audit_axioms ProtogaLattice.Tests.TwoSlotClosed.v1TwoSlotStepsLongRun
