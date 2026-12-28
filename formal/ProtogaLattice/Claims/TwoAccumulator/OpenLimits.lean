import ProtogaLattice.Claims.Security.Open.Security

/-! # The open propositions of variant R and of the fixed sponges: where each holds trivially and what refutes it

`OpenSecurity.two_slot_sponge_collision`, `two_slot_ideal_sponge_collision` and
`two_slot_recursion_transfer` each bound every machine of a class. Each states that its error
is not negative and that the class has a member. For each: it holds at the error 1 under the
conditions its lemma names, it is false at a profile with no control, and it is false at a
negative error. The lemmas for `two_slot_direct_close_transfer` are beside its statement
(`LaneTwoSlotIVC.direct_close_transfer_one`). None of these proves an open proposition at an
error below one. -/

namespace ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

section Sponge

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  (X : Exec.IVC.LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) [Fact (Exec.NonSquare q r)] [NeZero N]
  (pair : Encoding (HashInput X.types × HashInput X.types))

/-- `OpenSecurity.two_slot_sponge_collision` holds at the bound 1 at a profile with a machine: a
chance is at most one. -/
theorem sponge_collision_one {attackCost : MachineProfile} (attackers : attackCost.HasMachine) :
    OpenSecurity.two_slot_sponge_collision X pair attackCost 1 :=
  ⟨zero_le_one, attackers, fun _ A _ => evidenceChance_le_one 0 A _⟩

/-- `OpenSecurity.two_slot_sponge_collision` is false at a profile with no control, at every
bound: no machine is within that profile. -/
theorem sponge_collision_false_of_no_control (tape time : Polynomial ℕ) (δ : ℚ) :
    ¬ OpenSecurity.two_slot_sponge_collision X pair ⟨0, tape, time⟩ δ :=
  fun resistant => MachineProfile.not_hasMachine_of_no_control tape time resistant.2.1

/-- `OpenSecurity.two_slot_sponge_collision` is false at a negative bound. -/
theorem sponge_collision_false_of_neg (attackCost : MachineProfile) {δ : ℚ} (neg : δ < 0) :
    ¬ OpenSecurity.two_slot_sponge_collision X pair attackCost δ :=
  fun resistant => absurd resistant.1 (not_le.mpr neg)

end Sponge

section IdealSponge

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  [Fact (Exec.NonSquare q r)] [NeZero N] {K : Type} [Field K] [Algebra (ZMod q) K]
  {cp ν lam l₂ sp tq ρ : ℕ}
  (X : List UInt8 → Exec.IVC.LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
  (R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ) (base : List ℕ)

/-- `OpenSecurity.two_slot_ideal_sponge_collision` holds at the bound 1 at a profile with a
machine: a chance is at most one. -/
theorem ideal_sponge_collision_one {attackCost : MachineProfile}
    (attackers : attackCost.HasMachine) :
    OpenSecurity.two_slot_ideal_sponge_collision X R base attackCost 1 :=
  fun _ _ _ => ⟨zero_le_one, attackers, fun _ A _ => evidenceChance_le_one 32 A _⟩

/-- `OpenSecurity.two_slot_ideal_sponge_collision` is false at a profile with no control, at
every bound, where its three hypotheses hold: no machine is within that profile. -/
theorem ideal_sponge_collision_false_of_no_control
    (params : ∀ seed, (X seed).params = base ++ seed.map UInt8.toNat)
    (outputs : ∀ seed, 0 < (X seed).w) (word : q ≤ 2 ^ 64) (tape time : Polynomial ℕ) (δ : ℚ) :
    ¬ OpenSecurity.two_slot_ideal_sponge_collision X R base ⟨0, tape, time⟩ δ :=
  fun resistant =>
    MachineProfile.not_hasMachine_of_no_control tape time (resistant params outputs word).2.1

/-- `OpenSecurity.two_slot_ideal_sponge_collision` is false at a negative bound, where its three
hypotheses hold. -/
theorem ideal_sponge_collision_false_of_neg
    (params : ∀ seed, (X seed).params = base ++ seed.map UInt8.toNat)
    (outputs : ∀ seed, 0 < (X seed).w) (word : q ≤ 2 ^ 64) (attackCost : MachineProfile)
    {δ : ℚ} (neg : δ < 0) :
    ¬ OpenSecurity.two_slot_ideal_sponge_collision X R base attackCost δ :=
  fun resistant => absurd (resistant params outputs word).1 (not_le.mpr neg)

end IdealSponge

section Transfer

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  [Fact (Exec.NonSquare q r)] [NeZero N] {K : Type} [Field K] [Fintype K] [DecidableEq K]
  [Algebra (ZMod q) K] {ν lam l₂ sp tq ρ : ℕ}
  {X : List UInt8 → Exec.IVC.LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {R : ∀ seed, (X seed).VariantR K 4 ν lam l₂ sp tq ρ}
  {lay : ∀ seed kind, (R seed).Layout kind} {base : List ℕ}
  {C₀ : RoK.Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {err : Protocols.TwoSlot.CircuitKind → ℕ → ℝ}
  {claim : ∀ seed, Encoding
    (Claim (R seed).types (Protocols.TwoSlot.Slots (X seed).shape.AccWitness × (R seed).Final))}
  {depth : ℕ} {attackCost extractCost : MachineProfile}

/-- `OpenSecurity.two_slot_recursion_transfer` holds at `ε = 1` where each kind's compiled step
is sound within `err kind` at every seed, the class of `attackCost` holds an honest machine and
`extractCost` has a machine: the extractor is any machine of its profile, and a chance is at
most one. -/
theorem recursion_transfer_one
    (sound : ∀ seed kind, ((R seed).steps kind).SoundWithin C₀ ec 12 (err kind))
    (honest : HonestWithin attackCost
      (fun seed output => (R seed).HonestOutput (claim seed) depth output))
    (extractors : extractCost.HasMachine) :
    OpenSecurity.two_slot_recursion_transfer X R lay base C₀ ec err claim depth attackCost
      extractCost 1 :=
  fun _ _ _ _ _ _ =>
    let ⟨eBits, E, admitted⟩ := extractors
    ⟨sound, zero_le_one, honest, fun _ A _ => ⟨eBits, E, admitted, advantage_le_one 32 _ A E⟩⟩

/-- `OpenSecurity.two_slot_recursion_transfer` is false at an adversary's profile with no
control, at every `ε`, where its six hypotheses hold: the class is empty, so it holds no honest
machine. -/
theorem recursion_transfer_false_of_no_control {ε : ℚ}
    (params : ∀ seed, (X seed).params = base ++ seed.map UInt8.toNat)
    (outputs : ∀ seed, 0 < (X seed).w) (word : q ≤ 2 ^ 64)
    (stepSound : ∀ seed kind,
      (R seed).StepSound kind (lay seed kind) ((R seed).Certified (Exec.Duplex.poseidonZ q)))
    (ranged : ∀ seed kind, (R seed).StepRanged kind (lay seed kind))
    (compiles : ∀ seed, (X seed).Compiles (R seed).steps) (tape time : Polynomial ℕ) :
    ¬ OpenSecurity.two_slot_recursion_transfer X R lay base C₀ ec err claim depth
      ⟨0, tape, time⟩ extractCost ε :=
  fun transfer => not_honestWithin_of_no_control tape time _
    (transfer params outputs word stepSound ranged compiles).2.2.1

/-- `OpenSecurity.two_slot_recursion_transfer` is false at a negative `ε`, where its six
hypotheses hold. -/
theorem recursion_transfer_false_of_neg {ε : ℚ}
    (params : ∀ seed, (X seed).params = base ++ seed.map UInt8.toNat)
    (outputs : ∀ seed, 0 < (X seed).w) (word : q ≤ 2 ^ 64)
    (stepSound : ∀ seed kind,
      (R seed).StepSound kind (lay seed kind) ((R seed).Certified (Exec.Duplex.poseidonZ q)))
    (ranged : ∀ seed kind, (R seed).StepRanged kind (lay seed kind))
    (compiles : ∀ seed, (X seed).Compiles (R seed).steps) (neg : ε < 0) :
    ¬ OpenSecurity.two_slot_recursion_transfer X R lay base C₀ ec err claim depth attackCost
      extractCost ε :=
  fun transfer => absurd
    (transfer params outputs word stepSound ranged compiles).2.1 (not_le.mpr neg)

/-- `OpenSecurity.two_slot_recursion_transfer` is false where a compiled step is not sound
within `err`, at every `ε` and every pair of profiles, where its six hypotheses hold. An `err`
with a negative value at a number of queries that some adversary keeps is one
(`CompiledStep.not_soundWithin_of_neg`). -/
theorem recursion_transfer_false_of_unsound {ε : ℚ}
    (params : ∀ seed, (X seed).params = base ++ seed.map UInt8.toNat)
    (outputs : ∀ seed, 0 < (X seed).w) (word : q ≤ 2 ^ 64)
    (stepSound : ∀ seed kind,
      (R seed).StepSound kind (lay seed kind) ((R seed).Certified (Exec.Duplex.poseidonZ q)))
    (ranged : ∀ seed kind, (R seed).StepRanged kind (lay seed kind))
    (compiles : ∀ seed, (X seed).Compiles (R seed).steps)
    {seed : List UInt8} {kind : Protocols.TwoSlot.CircuitKind}
    (unsound : ¬ ((R seed).steps kind).SoundWithin C₀ ec 12 (err kind)) :
    ¬ OpenSecurity.two_slot_recursion_transfer X R lay base C₀ ec err claim depth attackCost
      extractCost ε :=
  fun transfer => unsound ((transfer params outputs word stepSound ranged compiles).1 seed kind)

end Transfer

end ProtogaLattice.Claims.TwoAccumulator
