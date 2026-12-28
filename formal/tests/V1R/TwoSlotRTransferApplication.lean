import tests.V1R.TwoSlotRDirectCloseTransferTen
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotScheduled

/-!
# The open transfers of variant R give the application's own run

Decision record: `paper/decisions/DR-046-application-free-refresh.md`.

`OpenSecurity.two_slot_recursion_transfer` and `OpenSecurity.two_slot_direct_close_transfer`
conclude that an extractor prints the witnesses of a run on the schedule of the claim's length
or a collision of a fixed sponge. Here that conclusion is read for the application: the
extractor's string is the witnesses of the claim's `n` steps, and those of its light steps are
a valid run of the application from `z_0` to `z_n` of exactly `n − restCount cap base n`
steps. Each open proposition implies this at the deployed instance, with the same extractor
and the same error. The converse is not stated: the application's reading asks nothing of the
witnesses at the refresh steps, and a run on the schedule has a rest there.

* `ApplicationRunCode`, `SpongeCollisionCode`: the two strings.
* `applicationRunCode_of_scheduled`: the code of a run on the schedule is an
  `ApplicationRunCode`.
* `V1RDeployedApplicationSound`, `V1RTransferGivesApplication`: **the open transfer of the
  deployed scheme with 9 children gives the application's run.**
* `V1RDirectCloseDeployedApplicationSound`, `V1RDirectCloseTransferGivesApplication`, and the
  same with `Ten`: **the open transfer of the direct close gives the application's run**, with
  9 and 10 children.

Nothing here proves an open proposition, and no theorem assumes one: each target is an
implication between two unproved statements.
-/

namespace ProtogaLattice.Tests.TwoSlotRTransferApplication

open ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance
  ProtogaLattice.Tests.TwoSlotRSteps ProtogaLattice.Tests.TwoSlotRRun
  ProtogaLattice.Tests.TwoSlotRIdeal ProtogaLattice.Tests.TwoSlotRTen
  ProtogaLattice.Tests.TwoSlotRTransferPremises
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseTransfer
  ProtogaLattice.Tests.TwoSlotRDirectCloseTransferTen
open ProtogaLattice.Claims ProtogaLattice.Exec.IVC.AdaptiveFoldGame

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

section Codes

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  [Fact (NonSquare q r)] [NeZero N] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type}
  [Field K] [Algebra (ZMod q) K] {cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)

/-- **A string is the code of the application's run of a claim** of `n` steps from `z0` to
`zn`: the bits of the 8-byte words of `n` witnesses `ws`, of which the light steps
(`applicationSteps`) are a valid run of the application from `z0` to `zn` of exactly
`n − restCount cap base n` steps. -/
def ApplicationRunCode (_ : X.VariantR K cp ν lam l₂ sp tq ρ) (n : ℕ)
    (z0 zn : Fin X.zw → Fin q) (extracted : List Bool) : Prop :=
  ∃ ws : List (Fin X.ww → Fin q),
    extracted = seedBits (Duplex.bytesOfElems (ws.flatMap List.ofFn)) ∧ ws.length = n ∧
      (X.applicationSteps ws).length = n - restCount X.cap base n ∧
      X.scheme.ValidRun z0 (X.applicationSteps ws) ∧
      (X.applicationSteps ws).foldl X.F z0 = zn

/-- **A string is the code of a collision of a fixed sponge that the scheme absorbs**: the bits
of the 8-byte words of `a ++ b` for two lists of one length that collide under the sponge and
are two inputs of the state hash, of the lattice digest, of the pending digest, of a kind's
accumulator digest or of the export digest. It is the second string of
`OpenSecurity.two_slot_recursion_transfer`. -/
def SpongeCollisionCode (extracted : List Bool) : Prop :=
  ∃ a b : List (Fin q), extracted = seedBits (Duplex.bytesOfElems (a ++ b)) ∧
    a.length = b.length ∧
    ((Duplex.HashCollision X.sponge R.stateTag X.w a b ∧
        ∃ x y, a = R.stateElems x ∧ b = R.stateElems y) ∨
      (Duplex.HashCollision X.sponge X.digestTag 4 a b ∧
        ∃ x y, a = X.digestInput x ∧ b = X.digestInput y) ∨
      (Duplex.HashCollision X.sponge R.pendTag 4 a b ∧
        ∃ x y, a = R.pendInput x ∧ b = R.pendInput y) ∨
      (∃ kind, Duplex.HashCollision X.sponge (R.accTag kind) 4 a b ∧
        ∃ x y, a = R.accInput kind x ∧ b = R.accInput kind y) ∨
      (Duplex.HashCollision X.sponge R.expTag 4 a b ∧
        ∃ kind x y, a = R.expInput kind x ∧ b = R.expInput kind y))

/-- **The code of a run on the schedule is the code of the application's run**
(`LaneTwoSlotIVC.scheduledRun_application`). -/
theorem applicationRunCode_of_scheduled {n : ℕ} {z0 zn : Fin X.zw → Fin q}
    {extracted : List Bool}
    (h : ∃ ws : List (Fin X.ww → Fin q),
      extracted = seedBits (Duplex.bytesOfElems (ws.flatMap List.ofFn)) ∧
        ws.length = n ∧ R.ScheduledRun base z0 ws ∧ ws.foldl R.scheme.step z0 = zn) :
    ApplicationRunCode R n z0 zn extracted := by
  obtain ⟨ws, code, len, run, last⟩ := h
  obtain ⟨count, valid, fold⟩ := X.scheduledRun_application run
  exact ⟨ws, code, len, len ▸ count, valid, fold.trans last⟩

end Codes

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
  (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- **Knowledge soundness of the deployed scheme of variant R with 9 children for the application's
run**, at the error `ε`. Every machine `A` that `attackCost` admits has a machine `E` that
`extractCost` admits such that, over a uniform 32-byte seed and the two machines' tapes, the chance
of this event is at most `ε`: the output of `A` decodes by `claim seed` to a claim of at most
`depth` steps that the deployed final verifier of the seed's instance accepts on Poseidon2, and the
output of `E` is neither the code of the application's run of the claim (`ApplicationRunCode`) nor
the code of a collision of a fixed sponge (`SpongeCollisionCode`). Nothing proves the proposition
for an `ε` below one. -/
def V1RDeployedApplicationSound
    (claim : ∀ seed, Encoding (Claim (v1Scheme base circuits B lays words seed).types
      (Slots (v1Instance base circuits B lays words seed).shape.AccWitness ×
        (v1Scheme base circuits B lays words seed).Final)))
    (depth : ℕ) (attackCost extractCost : MachineProfile) (ε : ℚ) : Prop :=
  ∀ (aBits : ℕ → ℕ) (A : Run aBits), attackCost.Admits aBits A →
    ∃ (eBits : ℕ → ℕ) (E : Run eBits), extractCost.Admits eBits E ∧
      advantage 32 (fun seed attackOutput extracted =>
        ∃ c, (claim seed).decode attackOutput = some c ∧ c.steps ≤ depth ∧
          (v1Scheme base circuits B lays words seed).RAccepts (Duplex.poseidonZ Q) c ∧
          ¬ (ApplicationRunCode (v1Scheme base circuits B lays words seed) c.steps c.z0 c.zn
              extracted ∨
            SpongeCollisionCode (v1Scheme base circuits B lays words seed) extracted)) A E ≤ ε

/-- **The open transfer of the deployed scheme of variant R with 9 children gives the application's
run.** For every base list, every block that fits from row 120,278, every encoding of claims, bound
on the steps, pair of machine profiles and error: if `OpenSecurity.two_slot_recursion_transfer`
holds at the deployed v1 instance of variant R with 9 children, then `V1RDeployedApplicationSound`
holds there, with the same extractor and the same error. The extractor's run on the schedule of `n`
steps holds a valid run of the application from `z_0` to `z_n` of exactly
`n − restCount 64 base n` steps. The implication is between two unproved statements. -/
def V1RTransferGivesApplication : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    ∀ (claim : ∀ seed, Encoding (Claim (v1Scheme base circuits B lays words seed).types
      (Slots (v1Instance base circuits B lays words seed).shape.AccWitness ×
        (v1Scheme base circuits B lays words seed).Final)))
      (depth : ℕ) (attackCost extractCost : MachineProfile) (ε : ℚ),
      OpenSecurity.two_slot_recursion_transfer
          (fun seed => v1Instance base circuits B lays words seed)
          (fun seed => v1Scheme base circuits B lays words seed)
          (fun seed kind => rDeployedLayout 9 nine_children (rWords base seed) seed circuits B
            (rCertTags (rWords base seed)) lays words kind)
          base rStepCode (rStepCorrector RField) rStepError claim depth attackCost extractCost
          ε →
        V1RDeployedApplicationSound base circuits B lays words claim depth attackCost extractCost ε

theorem v1RTransferGivesApplication : V1RTransferGivesApplication := by
  intro base circuits B lays words hR claim depth attackCost extractCost ε open_ aBits A admitsA
  obtain ⟨eBits, E, admitsE, le⟩ := ((v1RTransferGives base circuits B lays words hR claim depth
    attackCost extractCost ε).mp open_).2.2 aBits A admitsA
  refine ⟨eBits, E, admitsE, (advantage_mono 32 A E fun seed _ _ => ?_).trans le⟩
  rintro ⟨c, decoded, short, accepts, neither⟩
  exact ⟨c, decoded, short, accepts, fun either => neither (either.imp
    (applicationRunCode_of_scheduled _) id)⟩

/-- **Knowledge soundness of the direct close of deployed variant R with 9 children for the
application's run**, at the error `ε`. Every machine `A` that `attackCost` admits has a machine `E`
that `extractCost` admits such that, over a uniform 32-byte seed and the two machines' tapes, the
chance of this event is at most `ε`: the output of `A` decodes by `claim seed` to a claim of at
most `depth` steps that the clear direct close of the seed's instance accepts on Poseidon2, and the
output of `E` is neither the code of the application's run of the claim (`ApplicationRunCode`) nor
the code of a collision of a fixed sponge (`SpongeCollisionCode`). Nothing proves the proposition
for an `ε` below one. -/
def V1RDirectCloseDeployedApplicationSound
    (claim : ∀ seed, Encoding
      ((v1Scheme base circuits B lays words seed).DirectCloseClaim (v1Deciders base seed)))
    (depth : ℕ) (attackCost extractCost : MachineProfile) (ε : ℚ) : Prop :=
  ∀ (aBits : ℕ → ℕ) (A : Run aBits), attackCost.Admits aBits A →
    ∃ (eBits : ℕ → ℕ) (E : Run eBits), extractCost.Admits eBits E ∧
      advantage 32 (fun seed attackOutput extracted =>
        ∃ c, (claim seed).decode attackOutput = some c ∧ c.steps ≤ depth ∧
          (v1Scheme base circuits B lays words seed).DirectCloseAccepts (v1Deciders base seed)
            (Duplex.poseidonZ Q) c ∧
          ¬ (ApplicationRunCode (v1Scheme base circuits B lays words seed) c.steps c.z0 c.zn
              extracted ∨
            SpongeCollisionCode (v1Scheme base circuits B lays words seed) extracted)) A E ≤ ε

/-- **The open transfer of the direct close of deployed variant R with 9 children gives the
application's run.** For every base list, every block that fits from row 120,278, every encoding of
claims, bound on the steps, pair of machine profiles and error: if
`OpenSecurity.two_slot_direct_close_transfer` holds at the deployed v1 instance of variant R with 9
children, then `V1RDirectCloseDeployedApplicationSound` holds there, with the same extractor and
the same error. The extractor's run on the schedule of `n` steps holds a valid run of the
application from `z_0` to `z_n` of exactly `n − restCount 64 base n` steps. The implication is
between two unproved statements. -/
def V1RDirectCloseTransferGivesApplication : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    ∀ (claim : ∀ seed, Encoding
        ((v1Scheme base circuits B lays words seed).DirectCloseClaim (v1Deciders base seed)))
      (depth : ℕ) (attackCost extractCost : MachineProfile) (ε : ℚ),
      OpenSecurity.two_slot_direct_close_transfer
          (fun seed => v1Instance base circuits B lays words seed)
          (fun seed => v1Scheme base circuits B lays words seed)
          (fun seed => v1Deciders base seed)
          (fun seed kind => rDeployedLayout 9 nine_children (rWords base seed) seed circuits B
            (rCertTags (rWords base seed)) lays words kind)
          base rStepCode (rStepCorrector RField) rStepError claim depth attackCost extractCost
          ε →
        V1RDirectCloseDeployedApplicationSound base circuits B lays words claim depth attackCost
          extractCost ε

theorem v1RDirectCloseTransferGivesApplication : V1RDirectCloseTransferGivesApplication := by
  intro base circuits B lays words hR claim depth attackCost extractCost ε open_ aBits A admitsA
  obtain ⟨eBits, E, admitsE, le⟩ := ((v1RDirectCloseTransferGives base circuits B lays words hR
    claim depth attackCost extractCost ε).mp open_).2.2 aBits A admitsA
  refine ⟨eBits, E, admitsE, (advantage_mono 32 A E fun seed _ _ => ?_).trans le⟩
  rintro ⟨c, decoded, short, accepts, neither⟩
  exact ⟨c, decoded, short, accepts, fun either => neither (either.imp
    (applicationRunCode_of_scheduled _) id)⟩

/-- **Knowledge soundness of the direct close of deployed variant R with 10 children for the
application's run**, at the error `ε`. Every machine `A` that `attackCost` admits has a machine `E`
that `extractCost` admits such that, over a uniform 32-byte seed and the two machines' tapes, the
chance of this event is at most `ε`: the output of `A` decodes by `claim seed` to a claim of at
most `depth` steps that the clear direct close of the seed's instance accepts on Poseidon2, and the
output of `E` is neither the code of the application's run of the claim (`ApplicationRunCode`) nor
the code of a collision of a fixed sponge (`SpongeCollisionCode`). Nothing proves the proposition
for an `ε` below one. -/
def V1RDirectCloseDeployedApplicationSoundTen
    (claim : ∀ seed, Encoding
      ((v1SchemeTen base circuits B lays words seed).DirectCloseClaim (v1Deciders base seed)))
    (depth : ℕ) (attackCost extractCost : MachineProfile) (ε : ℚ) : Prop :=
  ∀ (aBits : ℕ → ℕ) (A : Run aBits), attackCost.Admits aBits A →
    ∃ (eBits : ℕ → ℕ) (E : Run eBits), extractCost.Admits eBits E ∧
      advantage 32 (fun seed attackOutput extracted =>
        ∃ c, (claim seed).decode attackOutput = some c ∧ c.steps ≤ depth ∧
          (v1SchemeTen base circuits B lays words seed).DirectCloseAccepts (v1Deciders base seed)
            (Duplex.poseidonZ Q) c ∧
          ¬ (ApplicationRunCode (v1SchemeTen base circuits B lays words seed) c.steps c.z0 c.zn
              extracted ∨
            SpongeCollisionCode (v1SchemeTen base circuits B lays words seed) extracted)) A E ≤ ε

/-- **The open transfer of the direct close of deployed variant R with 10 children gives the
application's run.** For every base list, every block that fits from row 120,278, every encoding of
claims, bound on the steps, pair of machine profiles and error: if
`OpenSecurity.two_slot_direct_close_transfer` holds at the deployed v1 instance of variant R with
10 children, then `V1RDirectCloseDeployedApplicationSoundTen` holds there, with the same extractor
and the same error. The extractor's run on the schedule of `n` steps holds a valid run of the
application from `z_0` to `z_n` of exactly `n − restCount 64 base n` steps. The implication is
between two unproved statements. -/
def V1RDirectCloseTransferGivesApplicationTen : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    ∀ (claim : ∀ seed, Encoding
        ((v1SchemeTen base circuits B lays words seed).DirectCloseClaim (v1Deciders base seed)))
      (depth : ℕ) (attackCost extractCost : MachineProfile) (ε : ℚ),
      OpenSecurity.two_slot_direct_close_transfer
          (fun seed => v1InstanceTen base circuits B lays words seed)
          (fun seed => v1SchemeTen base circuits B lays words seed)
          (fun seed => v1Deciders base seed)
          (fun seed kind => rDeployedLayout 10 ten_children (rWords base seed) seed circuits B
            (rCertTags (rWords base seed)) lays words kind)
          base rStepCode (rStepCorrector RField) rStepError claim depth attackCost extractCost
          ε →
        V1RDirectCloseDeployedApplicationSoundTen base circuits B lays words claim depth attackCost
          extractCost ε

theorem v1RDirectCloseTransferGivesApplicationTen : V1RDirectCloseTransferGivesApplicationTen := by
  intro base circuits B lays words hR claim depth attackCost extractCost ε open_ aBits A admitsA
  obtain ⟨eBits, E, admitsE, le⟩ := ((v1RDirectCloseTransferGivesTen base circuits B lays words hR
    claim depth attackCost extractCost ε).mp open_).2.2 aBits A admitsA
  refine ⟨eBits, E, admitsE, (advantage_mono 32 A E fun seed _ _ => ?_).trans le⟩
  rintro ⟨c, decoded, short, accepts, neither⟩
  exact ⟨c, decoded, short, accepts, fun either => neither (either.imp
    (applicationRunCode_of_scheduled _) id)⟩

end ProtogaLattice.Tests.TwoSlotRTransferApplication

#audit_axioms ProtogaLattice.Tests.TwoSlotRTransferApplication.applicationRunCode_of_scheduled
#audit_axioms ProtogaLattice.Tests.TwoSlotRTransferApplication.v1RTransferGivesApplication
#audit_axioms ProtogaLattice.Tests.TwoSlotRTransferApplication.v1RDirectCloseTransferGivesApplication
#audit_axioms ProtogaLattice.Tests.TwoSlotRTransferApplication.v1RDirectCloseTransferGivesApplicationTen
