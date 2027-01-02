import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotComplete
import ProtogaLattice.Proofs.Folding.TwoSlot.OpenedCoverage
import tests.Meta.AxiomAudit

/-!
# The two-slot IVC over the steps on the lane cube at v1's sizes, with `K = 9` and `K = 10`

Decision records: `paper/decisions/DR-020-refresh.md`, sections 2, 3 and 5, and
`paper/decisions/DR-018-recursive-verifier.md`, items 1, 3 and 5. `v1TwoSlot` is `LaneTwoSlotIVC`
at v1: the ring `F_q[X]/(X^64 + 1)`, a key of `2^19` ring elements at `κ = 17`, `b = 2`, a cap of
`64` and a refresh of `K` children at radix `3`. The two step circuits, their layouts and the
application are parameters: the circuits are a later unit, and each target takes what it needs of
them as a hypothesis. Each `def … : Prop` states one claim, and the `theorem` after it proves it
from the library.

* `V1TwoSlotBounds`: the running relation is both depths within `64` and `laneDecide` on each slot
  at `gamma K` of its depth, and the final check is the same at `limit K`.
* `V1TwoSlotStateHashBinds`: two different inputs of the state hash with one hash give a sponge
  collision or a digest collision on a slot.
* `V1TwoSlotKnowledge`, `V1TwoSlotKnowledgeAt`: Lemma 17's conclusion for claims of any number of
  steps, from the soundness of both step circuits, the fold's knowledge soundness and closure.
* `V1TwoSlotComplete`: the honest final proof of every valid run of fewer than `q` steps is
  accepted, from the completeness of both step circuits.
* `V1TwoSlotLongRun`: under the same hypothesis, a valid run of at least `130` steps is accepted,
  and its fold number `65` is the refresh of the light slot.
* `V1TwoSlotOpened`: the scheme's verifier on checked terminal witnesses accepts only claims on
  the deterministic schedule of cap `64`.
-/

namespace ProtogaLattice.Tests.TwoSlotIVC

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.TwoSlot.Coverage
open ProtogaLattice.Params.TwoSlot (limit gamma digitRange)

attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

/-- `LaneTwoSlotIVC` at v1: DR-008's sponge, v1's parameter words, `κ = 17` and `2^19` ring
elements of `64` coefficients, the state of 4, `b = 2`, a cap of `64` on a slot's depth, a refresh
of `K` children, the coefficient slots `binEquiv 6` and the readings' points `binBits` in
`{0,1}^3`, for any seed, any two step circuits on `2^25` rows and `2^{ℓz}` columns, and any
application on states of 4. -/
def v1TwoSlot {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (K : ℕ) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4) :
    LaneTwoSlotIVC Q 2 64 64 17 6 19 ℓz 4 3 1 where
  sponge := Duplex.v1
  params := Params.v1.words
  seed := seed
  circuits := circuits
  w := 4
  two_w_lt := h8
  b := 2
  cap := Params.TwoSlot.cap
  K := K
  idx := binEquiv 6
  bits := Protocols.binBits (by norm_num : 4 + 2 ≤ 2 ^ 3)
  zw := 4
  app := B

/-! ## The bounds -/

/-- At v1 with `K` children, for any fresh and Module-SIS bounds: a running instance is in the
running relation exactly when both depths are within `64` and `laneDecide` accepts each slot, under
its kind's CCS and layout, at `gamma K = (3^K − 1) / 2 + (64 − d) · 128` of its depth `d`; and the
final check is the same at `limit K = (K + 1) · 128 + 128 d`. -/
def V1TwoSlotBounds (K : ℕ) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4),
    let X := v1TwoSlot h8 K seed circuits B
    ∀ (lay : ∀ kind, X.Layout kind) (βf β k : ℕ) (U : Running X.shape.Acc)
      (W : Slots X.shape.AccWitness),
      ((X.relations βf β lay).running k U W ↔
        U.schedule.within 64 ∧ ∀ slot,
          laneDecide (X.lay slot) X.idx X.bits (X.cs slot) X.key
            ((3 ^ K - 1) / 2 + (64 - U.schedule.depths.get slot) * 128) (U.slots.get slot)
            (W.get slot) = true) ∧
      (X.finalCheck k U W ↔
        U.schedule.within 64 ∧ ∀ slot,
          laneDecide (X.lay slot) X.idx X.bits (X.cs slot) X.key
            ((K + 1) * 128 + 128 * U.schedule.depths.get slot) (U.slots.get slot)
            (W.get slot) = true)

theorem v1TwoSlotBounds (K : ℕ) : V1TwoSlotBounds K :=
  fun _ _ _ _ _ _ _ _ _ _ => ⟨Iff.rfl, Iff.rfl⟩

/-- At `K = 9` and `K = 10` the honest bound of each depth up to `64` is inside the extraction
bound, and the loosest extraction bounds are `18033` and `37716`. -/
def V1TwoSlotFits : Prop :=
  (∀ d ≤ 64, limit 9 d ≤ gamma 9 d) ∧ (∀ d ≤ 64, limit 10 d ≤ gamma 10 d) ∧
    gamma 9 0 = 18033 ∧ gamma 10 0 = 37716

theorem v1TwoSlotFits : V1TwoSlotFits :=
  ⟨fun _ h => Params.TwoSlot.limit_le_gamma Params.TwoSlot.fits_nine h,
    fun _ h => Params.TwoSlot.limit_le_gamma Params.TwoSlot.fits_ten h,
    Params.TwoSlot.table_nine.2.2, Params.TwoSlot.table_ten.2.2⟩

/-! ## The state hash -/

/-- At v1 with `K` children: two different inputs of the state hash, with iterations and depths
below `q`, that have one hash give two different element lists with one sponge output, or two
different accumulators of one slot with one digest. The inputs differ in a key, `i`, `z_0`, `z_i`,
the schedule or a slot. -/
def V1TwoSlotStateHashBinds (K : ℕ) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4),
    let X := v1TwoSlot h8 K seed circuits B
    ∀ a b : HashInput X.types, a ≠ b → a.iteration < Q → b.iteration < Q →
      (∀ slot, a.running.schedule.depths.get slot < Q) →
      (∀ slot, b.running.schedule.depths.get slot < Q) → X.stateHash a = X.stateHash b →
      (X.stateElems a ≠ X.stateElems b ∧
        Duplex.hash X.sponge X.stateTag (X.stateElems a) X.w =
          Duplex.hash X.sponge X.stateTag (X.stateElems b) X.w) ∨
        ∃ slot, a.running.slots.get slot ≠ b.running.slots.get slot ∧
          X.digest (a.running.slots.get slot) = X.digest (b.running.slots.get slot)

theorem v1TwoSlotStateHashBinds (K : ℕ) : V1TwoSlotStateHashBinds K :=
  fun h8 seed circuits B a b => (v1TwoSlot h8 K seed circuits B).stateHash_binds a b

/-! ## Knowledge soundness -/

/-- IVC knowledge soundness of the two-slot scheme at v1 with `K` children, in Lemma 17's shape,
for claims of at most `n` steps at any `n`. Hypotheses: each step circuit is sound for its layout
(`StepSound`); the fold of either kind is knowledge sound for the running relation at `gamma K`
with error `ε` (`Assumption1`); and the stages of the reverse extraction stay admitted (`Closed`).
Conclusion: `n` stages of efficient extractors after which at most an `n ε` share of the tapes and
coins carry an accepted claim, with both terminal slot witnesses passing the final check at
`limit K`, without the witnesses of a valid run, a collision of the state hash or a Module-SIS
solution at `β`. -/
def V1TwoSlotKnowledge (K : ℕ) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4),
    let X := v1TwoSlot h8 K seed circuits B
    ∀ (lay : ∀ kind, X.Layout kind), (∀ kind, X.StepSound kind (lay kind)) →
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

theorem v1TwoSlotKnowledge : V1TwoSlotKnowledge 9 ∧ V1TwoSlotKnowledge 10 :=
  ⟨fun h8 seed circuits B lay sound βf β _ _ _ _ hA hcl A n hs hn =>
      (v1TwoSlot h8 9 seed circuits B).knowledgeSound lay sound le_rfl Params.TwoSlot.fits_nine
        βf β hA hcl A n hs hn,
    fun h8 seed circuits B lay sound βf β _ _ _ _ hA hcl A n hs hn =>
      (v1TwoSlot h8 10 seed circuits B).knowledgeSound lay sound le_rfl Params.TwoSlot.fits_ten
        βf β hA hcl A n hs hn⟩

/-- `V1TwoSlotKnowledge` against a class of stages per number of stages left, in place of one
class closed under extraction: a stage with `k + 1` stages left gives an admitted fold adversary,
and an efficient extractor leaves a stage of the class with `k` left. -/
def V1TwoSlotKnowledgeAt (K : ℕ) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4),
    let X := v1TwoSlot h8 K seed circuits B
    ∀ (lay : ∀ kind, X.Layout kind), (∀ kind, X.StepSound kind (lay kind)) →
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

theorem v1TwoSlotKnowledgeAt : V1TwoSlotKnowledgeAt 9 ∧ V1TwoSlotKnowledgeAt 10 :=
  ⟨fun h8 seed circuits B lay sound βf β _ _ _ _ hA nifs next A n hs hn =>
      (v1TwoSlot h8 9 seed circuits B).knowledgeSoundAt lay sound le_rfl Params.TwoSlot.fits_nine
        βf β hA nifs next A n hs hn,
    fun h8 seed circuits B lay sound βf β _ _ _ _ hA nifs next A n hs hn =>
      (v1TwoSlot h8 10 seed circuits B).knowledgeSoundAt lay sound le_rfl Params.TwoSlot.fits_ten
        βf β hA nifs next A n hs hn⟩

/-! ## Completeness -/

/-- IVC completeness of the two-slot scheme at v1 with `K` children: when each step circuit is
complete for its layout (`StepComplete`), the honest prover's final proof, with both slot
witnesses, is accepted for every valid run of at most `bound < q` steps. No hypothesis is left on
either fold. -/
def V1TwoSlotComplete (K : ℕ) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4),
    let X := v1TwoSlot h8 K seed circuits B
    ∀ (lay : ∀ kind, X.Layout kind), (∀ kind, X.StepComplete kind (lay kind)) →
      ∀ bound < Q, X.scheme.Complete X.finalCheck ((X.prover lay).prove X.config) bound

set_option maxRecDepth 100000 in
/-- v1's field, challenge set and bounds meet `LaneTwoSlotIVC.complete`'s hypotheses at any `K`
whose honest bound fits its digits. -/
theorem v1TwoSlot_complete {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (K : ℕ)
    (fits : limit K Params.TwoSlot.cap ≤ digitRange K) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lay : ∀ kind, (v1TwoSlot h8 K seed circuits B).Layout kind)
    (hlay : ∀ kind, (v1TwoSlot h8 K seed circuits B).StepComplete kind (lay kind)) {bound : ℕ}
    (hbound : bound < Q) :
    (v1TwoSlot h8 K seed circuits B).scheme.Complete (v1TwoSlot h8 K seed circuits B).finalCheck
      (((v1TwoSlot h8 K seed circuits B).prover lay).prove (v1TwoSlot h8 K seed circuits B).config)
      bound :=
  by
  have hq : Q ≤ 2 ^ 64 := by norm_num [Params.v1Modulus]
  have h5 : 5 ≤ Q := by norm_num [Params.v1Modulus]
  have hC : ∀ x ∈ negaChallenges Q 64 2, x ∈ Params.nega64ChallengeSet.C := fun x hx => by
    rw [Params.nega64ChallengeSet_C]
    exact hx
  have hT : Params.nega64ChallengeSet.T * ((v1TwoSlot h8 K seed circuits B).b - 1) ≤
      Params.TwoSlot.expansion := by
    rw [Params.nega64ChallengeSet_T]
    exact le_refl 128
  exact (v1TwoSlot h8 K seed circuits B).complete hq h5 le_rfl (le_refl 2)
    Params.nega64ChallengeSet hC hT le_rfl fits lay hlay hbound

theorem v1TwoSlotComplete : V1TwoSlotComplete 9 ∧ V1TwoSlotComplete 10 :=
  ⟨fun h8 seed circuits B lay hlay _ hbound =>
      v1TwoSlot_complete h8 9 Params.TwoSlot.fits_nine seed circuits B lay hlay hbound,
    fun h8 seed circuits B lay hlay _ hbound =>
      v1TwoSlot_complete h8 10 Params.TwoSlot.fits_ten seed circuits B lay hlay hbound⟩

/-- A run that passes a refresh. At v1 with `K` children and both step circuits complete for their
layouts, the honest final proof of every valid run of `n` steps with `130 ≤ n < q` is accepted.
Such a run takes `n` folds, the first at fold index `0`. Its fold at index `64` meets the light
slot at depth `64`, so the schedule selects the refresh there, and the folds before and after it
are light. -/
def V1TwoSlotLongRun (K : ℕ) : Prop :=
  (∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4),
    let X := v1TwoSlot h8 K seed circuits B
    ∀ (lay : ∀ kind, X.Layout kind), (∀ kind, X.StepComplete kind (lay kind)) →
      ∀ (z0 : Fin 4 → Fin Q) (ws : List (Fin X.ww → Fin Q)), X.scheme.ValidRun z0 ws →
        130 ≤ ws.length → ws.length < Q →
        X.scheme.Accepts X.finalCheck
          ⟨ws.length, z0, ws.foldl X.scheme.step z0, (X.prover lay).prove X.config z0 ws⟩) ∧
  (afterFolds 64 64).kind 64 = .refresh ∧ (afterFolds 64 64).previous = .light ∧
    (afterFolds 64 63).kind 64 = .light ∧ (afterFolds 64 65).kind 64 = .light

set_option maxRecDepth 100000 in
theorem v1TwoSlotLongRun : V1TwoSlotLongRun 9 ∧ V1TwoSlotLongRun 10 :=
  ⟨⟨fun h8 seed circuits B lay hlay z0 ws valid _ short =>
        v1TwoSlot_complete h8 9 Params.TwoSlot.fits_nine seed circuits B lay hlay short z0 ws valid
          le_rfl, by decide⟩,
    ⟨fun h8 seed circuits B lay hlay z0 ws valid _ short =>
        v1TwoSlot_complete h8 10 Params.TwoSlot.fits_ten seed circuits B lay hlay short z0 ws valid
          le_rfl, by decide⟩⟩

/-! ## The verifier on checked terminal witnesses -/

/-- At v1 with `K` children, for the scheme with the setup seed as its commitment seed and any
reading of a fold's challenge and a refresh proof's coins: the verifier whose claim carries both
terminal slot witnesses accepts exactly the frames of folds that `NIFS.V` accepts in a row from
the start, with a terminal state of the result that passes the final check on those witnesses; and
it accepts only claims on the deterministic schedule of cap `64`. -/
def V1TwoSlotOpened (K : ℕ) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4),
    let X := v1TwoSlot h8 K seed circuits B
    ∀ (lay : ∀ kind, X.Layout kind)
      (challenge : Running X.shape.Acc → Fresh X.shape.Inst → List UInt8 ⊕ List UInt8 →
        TwoSlot.Word)
      (coins : List UInt8 → TwoSlot.Block 10),
      (∀ setup frames last w, (laneOpened X lay challenge coins).accepts setup frames last w ↔
        ∃ U, Chained (laneAt X setup).config (laneView X challenge coins)
            (laneAt X setup).config.default frames U ∧
          last = (laneView X challenge coins).terminal U ∧
          (laneAt X setup).finalCheck frames.length U w) ∧
      ∀ setup frames last w, (laneOpened X lay challenge coins).accepts setup frames last w →
        OnSchedule 64 frames last

theorem v1TwoSlotOpened (K : ℕ) : V1TwoSlotOpened K :=
  fun h8 seed circuits B lay challenge coins =>
    ⟨laneOpened_accepts (v1TwoSlot h8 K seed circuits B) lay challenge coins,
      laneOpened_enforced (v1TwoSlot h8 K seed circuits B) lay challenge coins⟩

end ProtogaLattice.Tests.TwoSlotIVC

#audit_axioms ProtogaLattice.Tests.TwoSlotIVC.v1TwoSlotBounds
#audit_axioms ProtogaLattice.Tests.TwoSlotIVC.v1TwoSlotFits
#audit_axioms ProtogaLattice.Tests.TwoSlotIVC.v1TwoSlotStateHashBinds
#audit_axioms ProtogaLattice.Tests.TwoSlotIVC.v1TwoSlotKnowledge
#audit_axioms ProtogaLattice.Tests.TwoSlotIVC.v1TwoSlotKnowledgeAt
#audit_axioms ProtogaLattice.Tests.TwoSlotIVC.v1TwoSlot_complete
#audit_axioms ProtogaLattice.Tests.TwoSlotIVC.v1TwoSlotComplete
#audit_axioms ProtogaLattice.Tests.TwoSlotIVC.v1TwoSlotLongRun
#audit_axioms ProtogaLattice.Tests.TwoSlotIVC.v1TwoSlotOpened
