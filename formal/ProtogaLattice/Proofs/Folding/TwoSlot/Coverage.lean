import ProtogaLattice.Implementation.Folding.TwoSlot.History
import ProtogaLattice.Implementation.Machines.Tapes.ConstantOutput
import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.ClassLimits

/-!
# Trace coverage for a two-slot prover: the open obligation and its limits

A prover receives the setup seed and a uniform tape and writes an encoded list of frames with a
terminal state. An extractor receives the same seed and tape, plus private coins, and writes an
encoded stream of mixed openings. The pair misses when a supplied verifier accepts the prover's
frames and terminal state and the reader rejects the extractor's stream.

`two_slot_trace_coverage` bounds the miss probability for every admitted prover by one admitted extractor.
It also states that the error is not negative and that the prover's profile has a machine: without
the two it held at every error, a negative one included, at a profile with no control.
It is unproved for any verifier that the deployed protocol runs. The two limits below show that
the statement depends on the verifier: it fails for a verifier that accepts every claim, and it
holds with no loss for a verifier that accepts only the empty run.

* `trace_coverage_one`: it holds at the error 1 where both profiles have a machine.
* `trace_coverage_false_of_no_control`, `trace_coverage_false_of_neg`: it is false at a prover's
  profile with no control and at a negative error.
-/

namespace ProtogaLattice.Exec.TwoSlot.Coverage
open ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Protocols.TwoSlot

variable {κ m : ℕ}

/-- Encodings of the prover's public claim and of the extractor's private stream. -/
structure Wire (κ m : ℕ) where
  claim : Encoding (List (Frame κ) × Terminal κ)
  mixed : Encoding (List (Block m))

/-- The seed-dependent commitment key and the verifier's verdict on frames and a terminal state. -/
structure Verifier (κ m : ℕ) where
  key : List UInt8 → Key κ m
  accepts : List UInt8 → List (Frame κ) → Terminal κ → Prop

/-- Each frame names the slot and the fold kind that the deterministic schedule selects. -/
def Scheduled (cap : ℕ) : Schedule → List (Frame κ) → Prop
  | _, [] => True
  | s, f :: fs =>
    f.source = s.previous ∧ f.mode.kind = s.kind cap ∧ Scheduled cap (s.advance cap) fs

/-- The frames follow the deterministic schedule from the base state and the terminal state names
the schedule after them. -/
def OnSchedule (cap : ℕ) (frames : List (Frame κ)) (last : Terminal κ) : Prop :=
  Scheduled cap base frames ∧ last.schedule = afterFolds cap frames.length

/-- The verifier accepts only claims on the deterministic schedule. SuperNeo's relation at
`96fddfbc` does not have this property: its prover may run the refresh circuit at any depth
(SPEC.md Algorithm 3, SECURITY_MODEL.md trust item 4). -/
def two_slot_schedule_enforced (verifier : Verifier κ m) (cap : ℕ) : Prop :=
  ∀ seed frames last, verifier.accepts seed frames last → OnSchedule cap frames last

/-- The verifier accepts a decoded claim of at most `depth` frames on the deterministic schedule,
and the extracted bytes do not decode to a stream on which the reader succeeds. -/
def missingTrace (wire : Wire κ m) (verifier : Verifier κ m) (cap depth : ℕ) (seed : List UInt8)
    (attackOutput extracted : List Bool) : Prop :=
  ∃ frames last, wire.claim.decode attackOutput = some (frames, last) ∧ frames.length ≤ depth ∧
    OnSchedule cap frames last ∧ verifier.accepts seed frames last ∧
    ¬ ∃ mixed fresh, wire.mixed.decode extracted = some mixed ∧
      extract (verifier.key seed) cap last frames mixed = some fresh

/-- Three statements. `ε` is not negative. Some machine is within `attackCost`
(`MachineProfile.HasMachine`). And every prover within `attackCost` has an extractor within
`extractCost` whose stream the reader accepts on all but an `ε` share of seeds, prover tapes and
extractor coins on which the verifier accepts at most `depth` frames on the deterministic
schedule. The bound covers acquiring the stream, which the reader's work bounds do not price.

Without the first two the third holds at every `ε`, a negative one included, at a profile that
admits no machine (`trace_coverage_false_of_no_control`, `trace_coverage_false_of_neg`). The
class is asked to hold a machine and not an honest prover: the verifier is a parameter, and no
verifier of frames is deployed whose accepted claims an honest machine could print. -/
def two_slot_trace_coverage (wire : Wire κ m) (verifier : Verifier κ m) (cap depth : ℕ)
    (attackCost extractCost : MachineProfile) (ε : ℚ) : Prop :=
  0 ≤ ε ∧ attackCost.HasMachine ∧
    ∀ (aBits : ℕ → ℕ) (A : Run aBits), attackCost.Admits aBits A →
      ∃ (eBits : ℕ → ℕ) (E : Run eBits), extractCost.Admits eBits E ∧
        advantage 32 (missingTrace wire verifier cap depth) A E ≤ ε

/-- **Trace coverage holds at the error 1** where each profile has a machine: the extractor is
any machine of its profile, and a chance is at most one. -/
theorem trace_coverage_one (wire : Wire κ m) (verifier : Verifier κ m) (cap depth : ℕ)
    {attackCost extractCost : MachineProfile} (attackers : attackCost.HasMachine)
    (extractors : extractCost.HasMachine) :
    two_slot_trace_coverage wire verifier cap depth attackCost extractCost 1 :=
  let ⟨eBits, E, admitted⟩ := extractors
  ⟨zero_le_one, attackers, fun _ A _ => ⟨eBits, E, admitted, advantage_le_one 32 _ A E⟩⟩

/-- **Trace coverage is false at a prover's profile with no control**, at every error: the
class is empty. Before the class was asked to hold a machine, it held there at every error. -/
theorem trace_coverage_false_of_no_control (wire : Wire κ m) (verifier : Verifier κ m)
    (cap depth : ℕ) (tape time : Polynomial ℕ) (extractCost : MachineProfile) (ε : ℚ) :
    ¬ two_slot_trace_coverage wire verifier cap depth ⟨0, tape, time⟩ extractCost ε :=
  fun covered => MachineProfile.not_hasMachine_of_no_control tape time covered.2.1

/-- **Trace coverage is false at a negative error.** -/
theorem trace_coverage_false_of_neg (wire : Wire κ m) (verifier : Verifier κ m) (cap depth : ℕ)
    (attackCost extractCost : MachineProfile) {ε : ℚ} (neg : ε < 0) :
    ¬ two_slot_trace_coverage wire verifier cap depth attackCost extractCost ε :=
  fun covered => absurd covered.1 (not_le.mpr neg)

def scheduledMode (cap : ℕ) : Mode :=
  match base.kind cap with
  | .light => .light
  | .refresh => .refresh (Vector.replicate 10 0)

/-- One frame on the schedule with a zero challenge, which the reader rejects. -/
def unopenable (cap κ : ℕ) : List (Frame κ) × Terminal κ :=
  ([⟨.light, scheduledMode cap, 0, Vector.replicate κ 0, Vector.replicate κ 0⟩],
    ⟨afterFolds cap 1, Vector.replicate κ 0, Vector.replicate κ 0⟩)

theorem unopenable_scheduled (cap κ : ℕ) :
    OnSchedule cap (unopenable cap κ).1 (unopenable cap κ).2 := by
  refine ⟨⟨rfl, ?_, trivial⟩, rfl⟩
  simp only [scheduledMode]
  split <;> simp_all [Mode.kind]

theorem unopenable_rejected (A : Key κ m) (cap : ℕ) (mixed fresh : List (Block m)) :
    extract A cap (unopenable cap κ).2 (unopenable cap κ).1 mixed ≠ some fresh := by
  intro accepted
  cases (extract_iff A cap _ _ mixed fresh).mp accepted with
  | more step _ => exact (Frame.usable _ _ step.inputs).2 rfl

theorem advantage_of_certain {aBits eBits : ℕ → ℕ}
    (event : List UInt8 → List Bool → List Bool → Prop) (A : Run aBits) (E : Run eBits)
    (certain : ∀ seed r coins,
      event seed (A (seedBits seed) r) (E (extractorInput (seedBits seed) (List.ofFn r)) coins)) :
    advantage 32 event A E = 1 := by
  classical
  have full (seed : List UInt8) (r : Fin (aBits (seedBits seed).length) → Bool) :
      loss event A E seed r = 1 := by
    simp only [loss, certain, Finset.filter_true, Finset.card_univ, Fintype.card_fun,
      Fintype.card_bool, Fintype.card_fin, Nat.cast_pow, Nat.cast_ofNat]
    exact div_self (by positivity)
  have each (z : Fin 32 → UInt8) :
      (∑ r, loss event A E (List.ofFn z) r) / 2 ^ aBits (seedBits (List.ofFn z)).length = 1 := by
    simp only [full, Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_bool,
      Fintype.card_fin, nsmul_eq_mul, mul_one, Nat.cast_pow, Nat.cast_ofNat]
    exact div_self (by positivity)
  simp only [advantage, each, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]
  exact div_self (by exact_mod_cast Fintype.card_ne_zero)

theorem advantage_of_impossible {aBits eBits : ℕ → ℕ}
    (event : List UInt8 → List Bool → List Bool → Prop) (A : Run aBits) (E : Run eBits)
    (never : ∀ seed r coins,
      ¬ event seed (A (seedBits seed) r) (E (extractorInput (seedBits seed) (List.ofFn r)) coins)) :
    advantage 32 event A E = 0 := by
  classical
  have empty (seed : List UInt8) (r : Fin (aBits (seedBits seed).length) → Bool) :
      loss event A E seed r = 0 := by
    simp only [loss, never, Finset.filter_false, Finset.card_empty, Nat.cast_zero, zero_div]
  simp only [advantage, empty, Finset.sum_const_zero, zero_div]

/-- A verifier that accepts every claim leaves no extractor: once the prover's budget covers one
hardwired claim on the schedule, every bound is at least one. -/
theorem needs_verifier (wire : Wire κ m) (key : List UInt8 → Key κ m) (cap depth : ℕ)
    (attackCost extractCost : MachineProfile) (ε : ℚ) (positive : 1 ≤ depth)
    (space : (wire.claim.encode (unopenable cap κ)).length + 14 ≤ attackCost.control)
    (time : ∀ n, n + 2 ≤ attackCost.time.eval n)
    (covered : two_slot_trace_coverage wire ⟨key, fun _ _ _ => True⟩ cap depth attackCost extractCost ε) :
    1 ≤ ε := by
  obtain ⟨eBits, E, -, bound⟩ := covered.2.2 _ _
    (ConstantOutput.admitted_within (wire.claim.encode (unopenable cap κ)) attackCost space time)
  refine le_trans (le_of_eq (Eq.symm (advantage_of_certain _ _ _ fun seed r coins => ?_))) bound
  refine ⟨_, _, (wire.claim.canonical _ _).mpr rfl, positive, unopenable_scheduled cap κ,
    trivial, ?_⟩
  rintro ⟨mixed, fresh, -, accepted⟩
  exact unopenable_rejected _ cap mixed fresh accepted

/-- The verifier that accepts only the empty run from the initial cursor. -/
def emptyRun (key : List UInt8 → Key κ m) : Verifier κ m :=
  ⟨key, fun seed frames last => frames = [] ∧ last = endpoint (key seed) (initial m)⟩

/-- For the verifier that accepts only the empty run, an extractor that writes the empty stream
misses nothing once its budget covers that hardwired stream, at a prover's profile that has a
machine. -/
theorem empty_run_covered (wire : Wire κ m) (key : List UInt8 → Key κ m) (cap depth : ℕ)
    (attackCost extractCost : MachineProfile) (attackers : attackCost.HasMachine)
    (space : (wire.mixed.encode []).length + 14 ≤ extractCost.control)
    (time : ∀ n, n + 2 ≤ extractCost.time.eval n) :
    two_slot_trace_coverage wire (emptyRun key) cap depth attackCost extractCost 0 := by
  refine ⟨le_rfl, attackers, fun aBits A _ => ?_⟩
  refine ⟨fun _ => 0, fun _ _ => wire.mixed.encode [],
    ConstantOutput.admitted_within _ extractCost space time, le_of_eq ?_⟩
  apply advantage_of_impossible
  rintro seed r coins ⟨frames, last, -, -, -, ⟨rfl, rfl⟩, missing⟩
  refine missing ⟨[], [], (wire.mixed.canonical _ _).mpr rfl, ?_⟩
  simp [extract, consume, emptyRun]

theorem empty_run_scheduled (key : List UInt8 → Key κ m) (cap : ℕ) :
    two_slot_schedule_enforced (emptyRun key) cap := by
  rintro seed frames last ⟨rfl, rfl⟩
  exact ⟨trivial, rfl⟩

end ProtogaLattice.Exec.TwoSlot.Coverage
