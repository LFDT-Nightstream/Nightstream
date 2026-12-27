import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinIdeal
import ProtogaLattice.Proofs.Compression.Game.RestorerMachine

/-!
# The compressed direct close of variant R: its open security obligation

Decision record: `paper/decisions/DR-048-ideal-closing-lane.md`.

`two_slot_direct_close_transfer` is the obligation of the deployed step circuits with the clear
direct close. `two_slot_direct_close_compressed_transfer` is the wider one, for the deployed
step circuits with the compressed final proof: the game with drawn positions whose closing lane
hashes each opened path on Poseidon2 by rows. `Claims.OpenSecurity` exports it.

What is proved is for the ideal objects alone: the ideal step circuits, which verify no
certificate, and the ideal closing lane, which has no hash of an accumulator's tree and whose
final verifier checks the opened paths' hashes on the permutation in the clear. For these one
setup, one game and one prover are in one experiment over a uniform permutation
(`DirectCloseCoin.composed_certified_ideal`, `ideal_prover_no_run`). The proposition here states
the soundness of the deployed game outright with a free error. It transfers nothing by its
statement: the ideal theorem is evidence for it and not a premise.

* `DirectCloseCompressedSound`: **the deployed statement.**
* `two_slot_direct_close_compressed_transfer`: **the open proposition**: seven hypotheses and
  then the deployed statement.
* `two_slot_direct_close_compressed_transfer.mono`, `compressed_transfer_one`: it passes to a
  larger error, and it holds at the error 1.
* `compressed_transfer_iff`: **what it yields**: where the seven hypotheses hold, it is
  `DirectCloseCompressedSound`, no more and no less.
* `DirectCloseCompressedSound.certified`: the deployed statement bounds the event of the bounds
  for every prover, `CoinCertified` with `NoValidRun`.
* `compressed_transfer_false_of_family`: **what refutes it**: one family of the class whose
  mean probability of the event is above the error.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  [NeZero N] {K : Type} [Field K] [DecidableEq K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {E Shown : Type} [Field E] [Fintype E] [DecidableEq E]
  [Algebra E K]

/-- **Soundness of the deployed compressed final proof, over a sampled seed and a bounded
machine.** Fixed before the prover: a family of instances and of variant R's parameters that a
seed keys, each seed's deciders, a setup `S seed` of the game with drawn positions for each
seed, all on the one permutation `σ` (at v1, Poseidon2), which is never sampled; an output
type, the codes `wire` by which a machine reads a view and writes a move; a profile; and `ε`, a
function of a number of restorations.

Sampled: a uniform 32-byte seed and a uniform tape. The prover is a family of state-restoration
provers of the seed's game, one tree for each seed and tape, that one machine within
`attackCost` computes (`Restorer.Computes`), each with at most `n` restorations on every path.

The statement: the mean over the seed and the tape of the probability, over the game's coins on
`σ`, that the game accepts a transcript whose claim of `k` steps has no valid run of the
application of `k − restCount cap base k` steps from `z_0` to `z_n` (`NoValidRun`) is at most
`ε n`. The event is the prover's own. It reads no query and names no extractor. -/
def DirectCloseCompressedSound
    {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
    {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
    {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
    {σ : Perm (Block (ZMod q) rt cp)}
    (S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E) {α : Type}
    (wire : ∀ seed, Restorer.Wire (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (S seed).game α)
    (attackCost : MachineProfile) (ε : ℕ → ℝ) : Prop :=
  ∀ (tape : ℕ)
    (prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game α)
    (n : ℕ), Restorer.Computes attackCost tape wire prover →
    (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) →
      seedMean tape (fun z r =>
        prob (answer σ) ((prover (List.ofFn z) r).erase [])
          (fun _ y => ∃ T, y.2 = some (some T) ∧
            (R (List.ofFn z)).NoValidRun T.close.claim.statement)) ≤ ε n

/-- **Soundness of the deployed step circuits of variant R with the compressed final proof,
past the first refresh, up to a free error.** An assumption, not a provable step. It is the
sibling of `two_slot_direct_close_transfer` for the compressed final proof and transfers
nothing by its statement: it states the deployed game's soundness outright with a free `ε`, and
nothing in it refers to the ideal objects or to their bound.

The seven hypotheses, each for every seed. The first three say that the seed keys every tag, as
in `two_slot_direct_close_poseidon_terms_seeded`: the instance's parameter words are `base`
and then the seed's bytes, each kind's four tree tags of the certificates are `certTags` of
those words, and each kind's decider tag is `spotTag` of them. The next three are on the step
circuits, as in `two_slot_direct_close_transfer`: each kind's step circuit is sound for its
layout with `VariantR.Certified` on `σ`, the layouts read depths below `q`, and each kind's
compiled step is on the equation system of that kind's deployed circuit (`Compiles`). The
seventh is on the deciders: each opens at least `directClosePositions = 134` positions. The
setup `S seed` is one whose register binds the opened paths on `σ`: that is a field of
`DirectCloseCoin` at its default binding, so the closing lane is one that hashes the paths by
rows.

The conclusion is `DirectCloseCompressedSound`: for every family of state-restoration provers
that one machine within `attackCost` computes from a 32-byte seed and a tape, with at most `n`
restorations, the mean probability that the seed's game accepts a transcript whose claim has no
valid run of the application is at most `ε n`.

What is assumed, beyond `two_slot_direct_close_transfer`. Three uses of Poseidon2 stand where
the proved bound has an ideal permutation.

* The certificates that the refresh circuits verify by rows. The proved bound is for the ideal
  step circuits, which verify none, with every exported certificate given to the final verifier.
* The opened paths that the closing lane hashes by rows. The proved bound is for the ideal
  lane, whose final verifier checks those hashes on the oracle in the clear
  (`PathsHashOn`). At Poseidon2 the deployed rows are that check
  (`DirectCloseCoin.deployed_gives_ideal`), and on no other function do they say anything of it.
  This step is the one of ePrint 2023/1646, sections 1.1.2 and 2.3: remove the oracle's gates,
  read the query-answer pairs from the instance, check them against the oracle. Its last step,
  back to the circuit that computes the hash, is a conjecture there as well.
* The fixed sponges of the instance, whose collisions the proved bound leaves as a term with no
  number (`CoinCollisionExtracted`).

Why this form and not the terms on the fixed permutation.
`two_slot_direct_close_poseidon_terms_seeded` bounds two events of a fixed extractor that reads
the prover's queries. On a fixed computable permutation a prover computes every hash itself and
asks no query, so the extractor reads nothing of that prover's hashes and has no run to
return, for an honest prover of a valid run as well. A review found that proposition expected
false for this reason, and no theorem here refutes it. The event here names no extractor: it is
that the game accepts a claim with no valid run, which a prover of a valid run does not
cause.

Scope, one check a sentence. `ε` is free, and the proposition holds at `ε = 1`
(`compressed_transfer_one`), so the content is in the `ε` and the profile that a statement
names. It is plain soundness and not knowledge soundness: it asserts no extractor. The class of
provers is not empty at any wire (`Restorer.exists_computes`). A profile whose control holds a
table over the seeds computes every family, a collision of each seed's sponge included, so the
proposition is expected false at such a profile, and its content is at profiles below a table.
The codes `wire` are parameters and nothing is asked of them. A deployment that fixes its seed
is one seed of this experiment, so the bound is a mean over seeds and not a statement about
that deployment. The commitments of the compressed proof are not in this game: its messages are
the tables. The proposition is unproved for every `ε` below 1. -/
def two_slot_direct_close_compressed_transfer
    (X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ)
    (Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp)
    {σ : Perm (Block (ZMod q) rt cp)}
    (S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E)
    (lay : ∀ seed kind, (R seed).Layout kind) (base : List ℕ)
    (certTags : List ℕ → CircuitKind → Fin 4 → Fin cp → ZMod q)
    (spotTag : List ℕ → CircuitKind → Fin cp → ZMod q) {α : Type}
    (wire : ∀ seed, Restorer.Wire (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (S seed).game α)
    (attackCost : MachineProfile) (ε : ℕ → ℝ) : Prop :=
  (∀ seed, (X seed).params = base ++ seed.map UInt8.toNat) →
  (∀ seed kind, ((R seed).steps kind).fresh.leafRoot = certTags (X seed).params kind 0 ∧
    ((R seed).steps kind).fresh.nodeRoot = certTags (X seed).params kind 1 ∧
    ((R seed).steps kind).acc.leafRoot = certTags (X seed).params kind 2 ∧
    ((R seed).steps kind).acc.nodeRoot = certTags (X seed).params kind 3) →
  (∀ seed kind, (Ds seed kind).tag = spotTag (X seed).params kind) →
  (∀ seed kind, (R seed).StepSound kind (lay seed kind) ((R seed).Certified σ)) →
  (∀ seed kind, (R seed).StepRanged kind (lay seed kind)) →
  (∀ seed, (X seed).Compiles (R seed).steps) →
  (∀ seed kind, directClosePositions ≤ (Ds seed kind).queries) →
    DirectCloseCompressedSound S wire attackCost ε

section Sanity

variable {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
  {σ : Perm (Block (ZMod q) rt cp)}
  {S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E}
  {lay : ∀ seed kind, (R seed).Layout kind} {base : List ℕ}
  {certTags : List ℕ → CircuitKind → Fin 4 → Fin cp → ZMod q}
  {spotTag : List ℕ → CircuitKind → Fin cp → ZMod q} {α : Type}
  {wire : ∀ seed, Restorer.Wire (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (S seed).game α}
  {attackCost : MachineProfile}

/-- The deployed statement passes to every larger `ε`. -/
theorem DirectCloseCompressedSound.mono {ε ε' : ℕ → ℝ}
    (sound : DirectCloseCompressedSound S wire attackCost ε) (le : ∀ n, ε n ≤ ε' n) :
    DirectCloseCompressedSound S wire attackCost ε' :=
  fun tape prover n computes atMost => (sound tape prover n computes atMost).trans (le n)

/-- **The deployed statement holds at `ε = 1`**: the event's probability is one. Its content
is in a smaller `ε`. -/
theorem directCloseCompressedSound_one
    (S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E)
    (wire : ∀ seed, Restorer.Wire (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (S seed).game α)
    (attackCost : MachineProfile) :
    DirectCloseCompressedSound S wire attackCost fun _ => 1 :=
  fun tape _ _ _ _ =>
    (seedMean_mono fun _ _ => Interaction.prob_le_one _ _ _).trans (seedMean_const tape 1).le

/-- The proposition passes to every larger `ε`. -/
theorem two_slot_direct_close_compressed_transfer.mono {ε ε' : ℕ → ℝ}
    (transfer : two_slot_direct_close_compressed_transfer X R Ds S lay base certTags spotTag
      wire attackCost ε) (le : ∀ n, ε n ≤ ε' n) :
    two_slot_direct_close_compressed_transfer X R Ds S lay base certTags spotTag wire
      attackCost ε' :=
  fun params tags spot sound ranged compiles positions =>
    (transfer params tags spot sound ranged compiles positions).mono le

/-- **The proposition holds at `ε = 1`.** -/
theorem compressed_transfer_one (X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ)
    (Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp)
    (S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E)
    (lay : ∀ seed kind, (R seed).Layout kind) (base : List ℕ)
    (certTags : List ℕ → CircuitKind → Fin 4 → Fin cp → ZMod q)
    (spotTag : List ℕ → CircuitKind → Fin cp → ZMod q)
    (wire : ∀ seed, Restorer.Wire (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (S seed).game α)
    (attackCost : MachineProfile) :
    two_slot_direct_close_compressed_transfer X R Ds S lay base certTags spotTag wire
      attackCost fun _ => 1 :=
  fun _ _ _ _ _ _ _ => directCloseCompressedSound_one S wire attackCost

/-- **What the proposition yields: exactly the deployed statement.** Where its seven hypotheses
hold, the proposition holds if and only if `DirectCloseCompressedSound` does. From left to
right the hypotheses are discharged. From right to left they are not read. This is an
equivalence of two unproved statements and proves neither. -/
theorem compressed_transfer_iff {ε : ℕ → ℝ}
    (params : ∀ seed, (X seed).params = base ++ seed.map UInt8.toNat)
    (tags : ∀ seed kind,
      ((R seed).steps kind).fresh.leafRoot = certTags (X seed).params kind 0 ∧
      ((R seed).steps kind).fresh.nodeRoot = certTags (X seed).params kind 1 ∧
      ((R seed).steps kind).acc.leafRoot = certTags (X seed).params kind 2 ∧
      ((R seed).steps kind).acc.nodeRoot = certTags (X seed).params kind 3)
    (spot : ∀ seed kind, (Ds seed kind).tag = spotTag (X seed).params kind)
    (sound : ∀ seed kind, (R seed).StepSound kind (lay seed kind) ((R seed).Certified σ))
    (ranged : ∀ seed kind, (R seed).StepRanged kind (lay seed kind))
    (compiles : ∀ seed, (X seed).Compiles (R seed).steps)
    (positions : ∀ seed kind, directClosePositions ≤ (Ds seed kind).queries) :
    two_slot_direct_close_compressed_transfer X R Ds S lay base certTags spotTag wire
        attackCost ε ↔ DirectCloseCompressedSound S wire attackCost ε :=
  ⟨fun transfer => transfer params tags spot sound ranged compiles positions,
    fun deployed _ _ _ _ _ _ _ => deployed⟩

/-- **The deployed statement bounds the event of the bounds for every prover.** Under
`DirectCloseCompressedSound` at `ε`, for every family of provers that one machine within the
profile computes, with at most `n` restorations at every seed and tape, every bound on the
exported certificates and every map from outputs to ideal claims: the mean over a uniform
32-byte seed and a uniform tape of the probability that the seed's game accepts the prover with
valid certificates for a claim with no valid run of the application (`CoinCertified` and
`NoValidRun`) is at most `ε n`. This is the event of
`DirectCloseCoin.seeded_no_run_of_terms`. -/
theorem DirectCloseCompressedSound.certified {ε : ℕ → ℝ}
    (deployed : DirectCloseCompressedSound S wire attackCost ε) (bound : CircuitKind → ℕ)
    (claimOf : ∀ seed, α → (R seed).DirectCloseIdealClaim (Ds seed)) {tape : ℕ}
    {prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game α}
    {n : ℕ} (computes : Restorer.Computes attackCost tape wire prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      (prover (List.ofFn z) r).AtMost n) :
    seedMean tape (fun z r =>
        prob (answer σ) ((prover (List.ofFn z) r).erase [])
          (fun _ y => (R (List.ofFn z)).CoinCertified (Ds (List.ofFn z)) bound Prod.snd
              (claimOf (List.ofFn z) ∘ Prod.fst) σ y ∧
            (R (List.ofFn z)).NoValidRun (claimOf (List.ofFn z) y.1).1.statement)) ≤ ε n :=
  (seedMean_mono fun z r => Interaction.prob_mono _ _ fun _ y both => by
    obtain ⟨⟨T, accepted, named, -⟩, none⟩ := both
    exact ⟨T, accepted, by
      have same : (claimOf (List.ofFn z) y.1).1 = T.close.claim := named
      rwa [same] at none⟩).trans (deployed tape prover n computes atMost)

/-- **What refutes the proposition**: its seven hypotheses and one family that a machine within
the profile computes, with at most `n` restorations, whose mean probability of being accepted
on a claim with no valid run of the application is above `ε n`. A tree that wins at one seed
is no such family at an `ε n` above `2^−256`. -/
theorem compressed_transfer_false_of_family {ε : ℕ → ℝ}
    (params : ∀ seed, (X seed).params = base ++ seed.map UInt8.toNat)
    (tags : ∀ seed kind,
      ((R seed).steps kind).fresh.leafRoot = certTags (X seed).params kind 0 ∧
      ((R seed).steps kind).fresh.nodeRoot = certTags (X seed).params kind 1 ∧
      ((R seed).steps kind).acc.leafRoot = certTags (X seed).params kind 2 ∧
      ((R seed).steps kind).acc.nodeRoot = certTags (X seed).params kind 3)
    (spot : ∀ seed kind, (Ds seed kind).tag = spotTag (X seed).params kind)
    (sound : ∀ seed kind, (R seed).StepSound kind (lay seed kind) ((R seed).Certified σ))
    (ranged : ∀ seed kind, (R seed).StepRanged kind (lay seed kind))
    (compiles : ∀ seed, (X seed).Compiles (R seed).steps)
    (positions : ∀ seed kind, directClosePositions ≤ (Ds seed kind).queries)
    {tape : ℕ}
    {prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game α}
    {n : ℕ} (computes : Restorer.Computes attackCost tape wire prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      (prover (List.ofFn z) r).AtMost n)
    (cheats : ¬ seedMean tape (fun z r =>
        prob (answer σ) ((prover (List.ofFn z) r).erase [])
          (fun _ y => ∃ T, y.2 = some (some T) ∧
            (R (List.ofFn z)).NoValidRun T.close.claim.statement)) ≤ ε n) :
    ¬ two_slot_direct_close_compressed_transfer X R Ds S lay base certTags spotTag wire
      attackCost ε := fun transfer =>
  cheats (transfer params tags spot sound ranged compiles positions tape prover n computes
    atMost)

end Sanity

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
