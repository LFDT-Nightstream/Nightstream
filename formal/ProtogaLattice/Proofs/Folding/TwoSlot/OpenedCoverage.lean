import ProtogaLattice.Proofs.Folding.TwoSlot.ScheduleEnforced
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotKnowledge

/-!
# Trace coverage for a verifier that checks the terminal slot witnesses

`Proofs.Folding.TwoSlot.Coverage` states trace coverage for a verifier whose verdict reads frames
and a terminal state. `schemeVerifier` fits that form by saying that some terminal witnesses pass.
This module states the form in which the prover's claim carries both terminal slot witnesses and
the verifier checks them.

* `OpenedWire`, `OpenedVerifier`: the claim's encoding with the two witnesses, and a verdict that
  reads them. `OpenedVerifier.forget` is the `Verifier` that says some witnesses pass.
* `opened_schedule_enforced`, `missingOpenedTrace`, `two_slot_opened_coverage`: the schedule
  property, the miss event and trace coverage in this form. The reader is `Coverage`'s `extract`.
* `opened_needs_verifier`: a verifier that accepts every claim and every witness leaves no
  extractor.
* `covered_of_empty`, `openedEmptyRun`, `opened_empty_run_covered`: a verifier that accepts, within
  the depth, only the empty run from the initial cursor is covered with no loss.
* `openedVerifier`, `openedVerifier_forget`, `opened_scheme_enforced`: the two-slot scheme's
  verifier in this form is `Opened` on the claim's witnesses. It accepts only claims on the
  deterministic schedule, and forgetting the witnesses gives `schemeVerifier`.
* `laneAt`, `laneKey`, `laneView`, `laneOpened`: the form for `LaneTwoSlotIVC` at v1's ring. The
  setup seed is the scheme's commitment seed, and a frame shows each commitment.
  `laneOpened_accepts` reads its verdict as the scheme's `finalCheck` on both witnesses,
  `laneOpened_enforced` is the schedule property, and `laneOpened_depth_zero` is coverage with no
  loss at depth `0`.
-/

namespace ProtogaLattice.Exec.TwoSlot.Coverage
open ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec ProtogaLattice.Params

variable {κ m : ℕ} {W : Type}

/-- Encodings of the prover's claim, which is its frames, its terminal state and the two terminal
slot witnesses, and of the extractor's private stream. -/
structure OpenedWire (κ m : ℕ) (W : Type) where
  claim : Encoding ((List (Frame κ) × Terminal κ) × Slots W)
  mixed : Encoding (List (Block m))

/-- The seed-dependent commitment key and the verifier's verdict on frames, a terminal state and
the two terminal slot witnesses. -/
structure OpenedVerifier (κ m : ℕ) (W : Type) where
  key : List UInt8 → Key κ m
  accepts : List UInt8 → List (Frame κ) → Terminal κ → Slots W → Prop

/-- The verifier on frames and a terminal state that says some witnesses pass. -/
def OpenedVerifier.forget (verifier : OpenedVerifier κ m W) : Verifier κ m :=
  ⟨verifier.key, fun seed frames last => ∃ w, verifier.accepts seed frames last w⟩

/-- The verifier accepts only claims on the deterministic schedule, whatever the witnesses. -/
def opened_schedule_enforced (verifier : OpenedVerifier κ m W) (cap : ℕ) : Prop :=
  ∀ seed frames last w, verifier.accepts seed frames last w → OnSchedule cap frames last

/-- The schedule property does not depend on whether the witnesses are an argument. -/
theorem OpenedVerifier.forget_enforced (verifier : OpenedVerifier κ m W) (cap : ℕ) :
    two_slot_schedule_enforced verifier.forget cap ↔ opened_schedule_enforced verifier cap :=
  ⟨fun h seed frames last w accepted => h seed frames last ⟨w, accepted⟩,
    fun h seed frames last ⟨w, accepted⟩ => h seed frames last w accepted⟩

/-- The verifier accepts a decoded claim of at most `depth` frames on the deterministic schedule
with the claim's own terminal witnesses, and the extracted bytes do not decode to a stream on which
the reader succeeds. -/
def missingOpenedTrace (wire : OpenedWire κ m W) (verifier : OpenedVerifier κ m W)
    (cap depth : ℕ) (seed : List UInt8) (attackOutput extracted : List Bool) : Prop :=
  ∃ frames last w, wire.claim.decode attackOutput = some ((frames, last), w) ∧
    frames.length ≤ depth ∧ OnSchedule cap frames last ∧ verifier.accepts seed frames last w ∧
    ¬ ∃ mixed fresh, wire.mixed.decode extracted = some mixed ∧
      extract (verifier.key seed) cap last frames mixed = some fresh

/-- Every prover within `attackCost` has an extractor within `extractCost` whose stream the reader
accepts on all but an `ε` share of seeds, prover tapes and extractor coins on which the verifier
accepts at most `depth` frames on the deterministic schedule with the claim's terminal
witnesses. -/
def two_slot_opened_coverage (wire : OpenedWire κ m W) (verifier : OpenedVerifier κ m W)
    (cap depth : ℕ) (attackCost extractCost : MachineProfile) (ε : ℚ) : Prop :=
  ∀ (aBits : ℕ → ℕ) (A : Run aBits), attackCost.Admits aBits A →
    ∃ (eBits : ℕ → ℕ) (E : Run eBits), extractCost.Admits eBits E ∧
      advantage 32 (missingOpenedTrace wire verifier cap depth) A E ≤ ε

/-- A verifier that accepts every claim with every pair of witnesses leaves no extractor: once the
prover's budget covers one hardwired claim on the schedule with any witnesses `w`, every bound is
at least one. -/
theorem opened_needs_verifier (wire : OpenedWire κ m W) (key : List UInt8 → Key κ m)
    (cap depth : ℕ) (attackCost extractCost : MachineProfile) (ε : ℚ) (positive : 1 ≤ depth)
    (w : Slots W)
    (space : (wire.claim.encode (unopenable cap κ, w)).length + 14 ≤ attackCost.control)
    (time : ∀ n, n + 2 ≤ attackCost.time.eval n)
    (covered : two_slot_opened_coverage wire ⟨key, fun _ _ _ _ => True⟩ cap depth attackCost
      extractCost ε) :
    1 ≤ ε := by
  obtain ⟨eBits, E, -, bound⟩ := covered _ _
    (ConstantOutput.admitted_within (wire.claim.encode (unopenable cap κ, w)) attackCost space
      time)
  refine le_trans (le_of_eq (Eq.symm (advantage_of_certain _ _ _ fun seed r coins => ?_))) bound
  refine ⟨_, _, w, (wire.claim.canonical _ _).mpr rfl, positive, unopenable_scheduled cap κ,
    trivial, ?_⟩
  rintro ⟨mixed, fresh, -, accepted⟩
  exact unopenable_rejected _ cap mixed fresh accepted

/-- A verifier that accepts, among claims of at most `depth` frames, only the empty run from the
initial cursor is covered with no loss: an extractor that writes the empty stream misses nothing
once its budget covers that hardwired stream. -/
theorem covered_of_empty (wire : OpenedWire κ m W) (verifier : OpenedVerifier κ m W)
    (cap depth : ℕ) (attackCost extractCost : MachineProfile)
    (only : ∀ seed frames last w, frames.length ≤ depth → verifier.accepts seed frames last w →
      frames = [] ∧ last = endpoint (verifier.key seed) (initial m))
    (space : (wire.mixed.encode []).length + 14 ≤ extractCost.control)
    (time : ∀ n, n + 2 ≤ extractCost.time.eval n) :
    two_slot_opened_coverage wire verifier cap depth attackCost extractCost 0 := by
  intro aBits A _
  refine ⟨fun _ => 0, fun _ _ => wire.mixed.encode [],
    ConstantOutput.admitted_within _ extractCost space time, le_of_eq ?_⟩
  apply advantage_of_impossible
  rintro seed r coins ⟨frames, last, w, -, short, -, accepted, missing⟩
  obtain ⟨rfl, rfl⟩ := only seed frames last w short accepted
  refine missing ⟨[], [], (wire.mixed.canonical _ _).mpr rfl, ?_⟩
  simp [extract, consume]

/-- The verifier that accepts only the empty run from the initial cursor, with any witnesses. -/
def openedEmptyRun (key : List UInt8 → Key κ m) : OpenedVerifier κ m W :=
  ⟨key, fun seed frames last _ => frames = [] ∧ last = endpoint (key seed) (initial m)⟩

/-- `empty_run_covered` in this form. The verifier does not read the witnesses, so the statement
says nothing about them. -/
theorem opened_empty_run_covered (wire : OpenedWire κ m W) (key : List UInt8 → Key κ m)
    (cap depth : ℕ) (attackCost extractCost : MachineProfile)
    (space : (wire.mixed.encode []).length + 14 ≤ extractCost.control)
    (time : ∀ n, n + 2 ≤ extractCost.time.eval n) :
    two_slot_opened_coverage wire (openedEmptyRun key) cap depth attackCost extractCost 0 :=
  covered_of_empty wire (openedEmptyRun key) cap depth attackCost extractCost
    (fun _ _ _ _ _ accepted => accepted) space time

/-! ## The two-slot scheme -/

variable {X : Shape}

/-- The two-slot scheme's verifier on frames, a terminal state and the two terminal slot
witnesses: `Opened` for the scheme, the view and the openings that the seed selects. It runs the
final check on the claim's witnesses. -/
def openedVerifier (key : List UInt8 → Key κ m) (S : List UInt8 → Config X)
    (V : List UInt8 → View X κ) (limit : ℕ → ℕ) (O : List UInt8 → Opens X) :
    OpenedVerifier κ m X.AccWitness :=
  ⟨key, fun seed frames last w => Opened (S seed) (V seed) limit (O seed) frames last w⟩

/-- Forgetting the witnesses of the scheme's verifier gives `schemeVerifier`. -/
theorem openedVerifier_forget (key : List UInt8 → Key κ m) (S : List UInt8 → Config X)
    (V : View X κ) (limit : ℕ → ℕ) (O : Opens X) :
    (openedVerifier key S (fun _ => V) limit fun _ => O).forget =
      schemeVerifier key S V limit O :=
  rfl

/-- The two-slot scheme's verifier on checked witnesses accepts only claims on the deterministic
schedule of its cap. -/
theorem opened_scheme_enforced (key : List UInt8 → Key κ m) (S : List UInt8 → Config X)
    (V : List UInt8 → View X κ) (limit : ℕ → ℕ) (O : List UInt8 → Opens X) (cap : ℕ)
    (fixed : ∀ seed, (S seed).cap = cap) :
    opened_schedule_enforced (openedVerifier key S V limit O) cap :=
  fun seed _ _ _ opened => fixed seed ▸ opened.scheduled.1

/-! ## The scheme over the steps on the lane cube -/

variable {r M ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [Fact (NonSquare v1Modulus r)]
  (Y : LaneTwoSlotIVC v1Modulus r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- The scheme with the setup seed as its commitment seed. Its circuits, and so its types, are
`Y`'s. -/
abbrev laneAt (seed : List UInt8) : LaneTwoSlotIVC v1Modulus r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t :=
  { Y with seed := seed }

/-- DR-011's commitment key from the setup seed, as the reader's blocks. -/
def laneKey (κ ℓ₁ : ℕ) (seed : List UInt8) : Key κ (2 ^ ℓ₁) :=
  Vector.ofFn fun i => Vector.ofFn fun j => deriveKey v1Modulus 64 κ (2 ^ ℓ₁) seed i j

/-- The public part of the lane scheme's data: the commitment of an accumulator and of a fresh
instance. How a fold's challenge and a refresh proof's coins are read is a parameter. -/
def laneView
    (challenge : Running Y.shape.Acc → Fresh Y.shape.Inst → List UInt8 ⊕ List UInt8 → Word)
    (coins : List UInt8 → Block 10) : View Y.shape κ :=
  ⟨fun a => Vector.ofFn a.cm, fun u => Vector.ofFn u.1, challenge, coins⟩

/-- The lane scheme's verifier on frames, a terminal state and the two terminal slot witnesses,
at the honest bounds `Params.TwoSlot.limit K`. The final check reads no layout: `lay` only
completes the scheme's openings. -/
noncomputable def laneOpened (lay : ∀ kind, Y.Layout kind)
    (challenge : Running Y.shape.Acc → Fresh Y.shape.Inst → List UInt8 ⊕ List UInt8 → Word)
    (coins : List UInt8 → Block 10) :
    OpenedVerifier κ (2 ^ ℓ₁) (Fin (2 ^ ℓ₁) → Word) :=
  openedVerifier (laneKey κ ℓ₁) (fun seed => (laneAt Y seed).config)
    (fun _ => laneView Y challenge coins) (Params.TwoSlot.limit Y.K)
    fun seed => (laneAt Y seed).opens 0 0 fun kind =>
      ⟨(lay kind).read, (lay kind).write, (lay kind).read_priv⟩

variable (lay : ∀ kind, Y.Layout kind)
  (challenge : Running Y.shape.Acc → Fresh Y.shape.Inst → List UInt8 ⊕ List UInt8 → Word)
  (coins : List UInt8 → Block 10)

/-- The lane scheme's verifier accepts exactly when the frames are those of folds that `NIFS.V`
accepts in a row from both slots at `laneInitAcc`, the terminal state shows the result's schedule
and commitments, and the scheme's final check accepts the result with the claim's two witnesses:
`laneDecide` on each slot at `limit K` of its depth. -/
theorem laneOpened_accepts (seed : List UInt8) (frames : List (Frame κ)) (last : Terminal κ)
    (w : Slots (Fin (2 ^ ℓ₁) → Word)) :
    (laneOpened Y lay challenge coins).accepts seed frames last w ↔
      ∃ U, Chained (laneAt Y seed).config (laneView Y challenge coins)
          (laneAt Y seed).config.default frames U ∧
        last = (laneView Y challenge coins).terminal U ∧
        (laneAt Y seed).finalCheck frames.length U w :=
  Iff.rfl

/-- The lane scheme's verifier on checked witnesses accepts only claims on the deterministic
schedule of its cap. -/
theorem laneOpened_enforced :
    opened_schedule_enforced (laneOpened Y lay challenge coins) Y.cap :=
  opened_scheme_enforced _ _ _ _ _ Y.cap fun _ => rfl

/-- The commitment of the zero block is zero. -/
theorem commit_zero (A : Key κ m) :
    commit A (Vector.replicate m 0) = Vector.ofFn (0 : Fin κ → Word) := by
  refine congrArg Vector.ofFn (funext fun i => ?_)
  rw [RqC.commit_eq_mulVec (fun i j => A[i][j])]
  simp [Matrix.mulVec, dotProduct]

/-- At depth `0` the lane scheme's verifier accepts only the empty run from the initial cursor:
both slots are `laneInitAcc`, whose commitment is the zero block's. -/
theorem laneOpened_empty (seed : List UInt8) (frames : List (Frame κ)) (last : Terminal κ)
    (w : Slots (Fin (2 ^ ℓ₁) → Word)) (short : frames.length ≤ 0)
    (accepted : (laneOpened Y lay challenge coins).accepts seed frames last w) :
    frames = [] ∧ last = endpoint (laneKey κ ℓ₁ seed) (initial (2 ^ ℓ₁)) := by
  obtain rfl : frames = [] := List.length_eq_zero_iff.mp (Nat.le_zero.mp short)
  obtain ⟨U, chained, rfl, -⟩ := accepted
  cases chained
  refine ⟨rfl, ?_⟩
  simp only [endpoint, initial, commit_zero]
  rfl

/-- At depth `0` the lane scheme's verifier on checked witnesses is covered with no loss. This is
the empty run alone: it shows that the statement has a verifier of the scheme that satisfies it,
and bounds nothing about a fold. -/
theorem laneOpened_depth_zero (wire : OpenedWire κ (2 ^ ℓ₁) (Fin (2 ^ ℓ₁) → Word))
    (attackCost extractCost : MachineProfile)
    (space : (wire.mixed.encode []).length + 14 ≤ extractCost.control)
    (time : ∀ n, n + 2 ≤ extractCost.time.eval n) :
    two_slot_opened_coverage wire (laneOpened Y lay challenge coins) Y.cap 0 attackCost
      extractCost 0 :=
  covered_of_empty wire _ Y.cap 0 attackCost extractCost
    (laneOpened_empty Y lay challenge coins) space time

end ProtogaLattice.Exec.TwoSlot.Coverage
