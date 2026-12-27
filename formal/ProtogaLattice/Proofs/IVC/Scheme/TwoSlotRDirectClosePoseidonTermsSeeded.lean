import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectClosePoseidonTerms
import ProtogaLattice.Proofs.Compression.Game.RestorerMachine

/-!
# The two terms on the fixed permutation, over a sampled seed and a bounded machine

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12.

`two_slot_direct_close_poseidon_terms` bounds two probabilities of every strategy tree at one
fixed instance, and one tree that holds a collision of a fixed sponge refutes it
(`terms_false_of_one_tree`). `two_slot_direct_close_poseidon_terms_seeded` is the form that
replaces it: the instance is keyed by a sampled 32-byte seed that is in the parameter words of
every tag, the prover is a family that one machine within a profile computes
(`Restorer.Computes`), and the two probabilities are averaged over the seed and the machine's
tape. `Claims.OpenSecurity` exports it. It is an assumption, and no step of a proof.

* `two_slot_direct_close_poseidon_terms_seeded`: **the open proposition.**
* `two_slot_direct_close_poseidon_terms_seeded.mono`, `poseidon_terms_seeded_two`: it passes
  to a larger `ε`, and it holds at `ε = 2`.
* `DirectCloseCoin.seeded_no_run_of_terms`: **under the proposition, a prover that a machine
  within the profile computes is accepted with valid certificates for a claim with no valid
  run of the application with mean probability at most `n · ε₀ + ε n m`.**
* `poseidon_terms_seeded_of_all_but`: **a prover that wins on few seeds does not refute it.**
  If every prover of the class has the two probabilities at most `δ` off a set `bad` of
  seeds, the proposition holds at `δ + 2 · |bad| / 2^256`, whatever the provers do on `bad`.
* `poseidon_terms_seeded_false_of_family`: what does refute it: one family of the class whose
  mean probability of the prover's own event is above `n · ε₀ + ε n m`.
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

section Terms

variable {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
  {σ : Perm (Block (ZMod q) rt cp)}

/-- **The sum of the two terms at one seed and one tape**: for the prover `prover` of the game
of the seed's setup, padded to `n` restorations and lifted, the probability on `σ` of
`AnchoredExtractionFails` plus that of `CoinCollisionExtracted`. -/
noncomputable def seededTerms (S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E)
    (lay : ∀ seed kind, (R seed).Layout kind) (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (bound : CircuitKind → ℕ) {α : Type}
    (claimOf : ∀ seed, α → (R seed).DirectCloseIdealClaim (Ds seed)) (n : ℕ)
    (seed : List UInt8)
    (prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (S seed).game α) : ℝ :=
  prob (answer σ) (((S seed).lift (prover.padTo n)).erase [])
      ((R seed).AnchoredExtractionFails (lay seed) C₀ ec bound Prod.snd
        (claimOf seed ∘ Prod.fst) σ) +
    prob (answer σ) (((S seed).lift (prover.padTo n)).erase [])
      ((R seed).CoinCollisionExtracted (Ds seed) (lay seed) C₀ ec bound Prod.snd
        (claimOf seed ∘ Prod.fst) σ)

/-- **The terms of the direct close on the setup's permutation, past the first refresh, over a
sampled seed and a bounded machine.** An assumption, not a provable step: it is of the kind
of collision resistance of the seeded Poseidon2 sponge together with the heuristic step of
recursive proof composition, and no proof of it is possible while the closing lane
arithmetises Poseidon2.

Fixed before the prover: a family of instances `X` and of variant R's parameters `R` that a
seed keys, the spot-check deciders `Ds` of each seed, a setup `S seed` of the game with drawn
positions for each seed, all on the one permutation `σ` (at v1, Poseidon2 as
`Poseidon2.Pinned.fieldPermutation`), which is never sampled; the layouts, the base code, the
corrector, a bound on the exported certificates a kind; the base words `base` and the maps
`certTags` and `spotTag` from parameter words to tags; an output type `α`, the codes `wire` by
which a machine reads a view and writes a move, the map `claimOf` from outputs to ideal
claims; a profile `attackCost`; and `ε`, a function of a number of restorations and a number
of queries.

Three hypotheses say that the seed keys every tag. Each instance's parameter words are `base`
and then the seed's bytes, as in `two_slot_direct_close_transfer`: the state, digest, pending,
accumulator and export tags are DR-008's `Duplex.tag` of a label, these words and a pattern.
Each kind's four tree tags of the certificates are `certTags` of the instance's parameter
words. Each kind's decider tag is `spotTag` of them. The last two restrict nothing for free
maps, since the words determine the seed: their content is in the maps that a statement names,
at v1 `rCertTags` and `directCloseRoot` (`V1RDirectCloseAccSeededPremises`).

The experiment. Sampled: a uniform 32-byte seed and a uniform tape of `tape` bits. The prover
is a family, one tree for each seed and tape, that one machine within `attackCost` computes
(`Restorer.Computes`): on the seed, the tape and the answers and coins read so far, the
machine prints the next query, the next position to restore at, or the final path with the
output. Every tree of the family has at most `n` restorations on every path and asks at most
`m` queries of `σ`, forwards and backwards.

The proposition: the mean over the seed and the tape (`seedMean`) of the sum of the two terms
(`seededTerms`) is at most `ε n m`. The first term is the probability that the game accepts
the lift of the padded prover with a transcript that is anchored and relaxed at the drawn
positions, with valid certificates, while the extractor returns neither a run nor a collision.
The second is the probability that the game accepts and the extractor returns a collision of
a fixed sponge.

Why the seed and the machine. The form without them,
`two_slot_direct_close_poseidon_terms`, ranges over every tree at one instance. A tree may
hold a collision of that instance's sponge or tree hash in its messages, with the
permutation's answers written in and no query asked, and one such tree that the game accepts
refutes that form at every `ε` below the tree's probability (`terms_false_of_one_tree`). Here
a collision in the machine's control is one of the tags of one seed. Where the provers of the
class win on a set `bad` of seeds and nowhere else, the proposition holds with
`2 · |bad| / 2^256` added (`poseidon_terms_seeded_of_all_but`), so a prover that wins at one
seed costs `2^−255`. That a collision at one seed's tags is none at another's is not proved:
no theorem bounds how many seeds have one tag, and it is part of what is assumed.

Why it is assumed. On a uniform permutation the first term is at most the composed error
(`DirectCloseCoin.composed_extraction_every`), but there the setup must bind on every
permutation, and the closing lane's rows compute `σ`, so no setup with an accumulator does.
On the fixed `σ` the nodes of the opened paths are fixed by the rows and never queried by the
verifier, so there is nothing to program. The second term is finding a collision of the
seed's Poseidon2 sponge.

Scope, one check a sentence. `ε` is free, and the proposition holds at `ε = 2`
(`poseidon_terms_seeded_two`), so the content is in the `ε` and the profile that a statement
names. At a game that has a wire, every family is computed within some profile
(`Restorer.exists_computes`). At variant R's sizes no wire exists: a position of the
constructed setup's game holds a table, which has no injective code
(`Restorer.not_injective_of_tables`, `rAccSetup_no_wire` in
`tests/V1R/TwoSlotRDirectCloseIdealLaneRegression.lean`), so the class is empty there, the
proposition says nothing, and `V1RDirectCloseAccSeededNonVacuous`, which is stated for every
wire, is over none. Where the class is not empty, that every family is computed is also
a limit: a profile whose control holds a table over the seeds computes every family, a
collision a seed included, so the proposition is expected false at such a profile, as
`SeedTableLimit.floor` shows for the seeded primitives, and its content is at profiles below
a table. The codes `wire` and the map `claimOf` are parameters and nothing is asked of them:
a decoder chosen with the seed can read one string as a move or a claim that no machine within
the profile finds, so the proposition has meaning only for codes that one machine computes.
A deployment that fixes its seed is one seed of this experiment, so the bound is a mean over
seeds and not a statement about that deployment. The proposition is unproved for every `ε`
below 2.

Warning: expected false, and listed for deletion
(`paper/decisions/DR-048-ideal-closing-lane.md`). The two terms are events of one fixed
extractor that reads the prover's queries. On a fixed computable permutation a prover computes
every hash itself and asks no query, so that extractor reads nothing of the prover's hashes
and finds no run, for an honest prover of a valid run as well. The first term is then not
small for a prover within the profile. No theorem here refutes the proposition. Its
replacement is `two_slot_direct_close_compressed_transfer`, whose event names no extractor. -/
def two_slot_direct_close_poseidon_terms_seeded
    (X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ)
    (Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp)
    {σ : Perm (Block (ZMod q) rt cp)}
    (S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E)
    (lay : ∀ seed kind, (R seed).Layout kind) (base : List ℕ)
    (certTags : List ℕ → CircuitKind → Fin 4 → Fin cp → ZMod q)
    (spotTag : List ℕ → CircuitKind → Fin cp → ZMod q)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (bound : CircuitKind → ℕ) {α : Type}
    (wire : ∀ seed, Restorer.Wire (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (S seed).game α)
    (claimOf : ∀ seed, α → (R seed).DirectCloseIdealClaim (Ds seed))
    (attackCost : MachineProfile) (ε : ℕ → ℕ → ℝ) : Prop :=
  (∀ seed, (X seed).params = base ++ seed.map UInt8.toNat) →
  (∀ seed kind, ((R seed).steps kind).fresh.leafRoot = certTags (X seed).params kind 0 ∧
    ((R seed).steps kind).fresh.nodeRoot = certTags (X seed).params kind 1 ∧
    ((R seed).steps kind).acc.leafRoot = certTags (X seed).params kind 2 ∧
    ((R seed).steps kind).acc.nodeRoot = certTags (X seed).params kind 3) →
  (∀ seed kind, (Ds seed kind).tag = spotTag (X seed).params kind) →
  ∀ (tape : ℕ)
    (prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game α)
    (m n : ℕ), Restorer.Computes attackCost tape wire prover →
    (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).Asks m) →
    (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) →
      seedMean tape (fun z r => seededTerms S lay C₀ ec bound claimOf n (List.ofFn z)
        (prover (List.ofFn z) r)) ≤ ε n m

variable {S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E}
  {lay : ∀ seed kind, (R seed).Layout kind} {base : List ℕ}
  {certTags : List ℕ → CircuitKind → Fin 4 → Fin cp → ZMod q}
  {spotTag : List ℕ → CircuitKind → Fin cp → ZMod q}
  {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)} {bound : CircuitKind → ℕ}
  {α : Type}
  {wire : ∀ seed, Restorer.Wire (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (S seed).game α}
  {claimOf : ∀ seed, α → (R seed).DirectCloseIdealClaim (Ds seed)}
  {attackCost : MachineProfile}

theorem seededTerms_le_two (n : ℕ) (seed : List UInt8)
    (prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (S seed).game α) :
    seededTerms S lay C₀ ec bound claimOf n seed prover ≤ 2 := by
  have first := Interaction.prob_le_one (answer σ) (((S seed).lift (prover.padTo n)).erase [])
    ((R seed).AnchoredExtractionFails (lay seed) C₀ ec bound Prod.snd
      (claimOf seed ∘ Prod.fst) σ)
  have second := Interaction.prob_le_one (answer σ)
    (((S seed).lift (prover.padTo n)).erase [])
    ((R seed).CoinCollisionExtracted (Ds seed) (lay seed) C₀ ec bound Prod.snd
      (claimOf seed ∘ Prod.fst) σ)
  unfold seededTerms
  linarith

/-- The proposition passes to every larger `ε`. -/
theorem two_slot_direct_close_poseidon_terms_seeded.mono {ε ε' : ℕ → ℕ → ℝ}
    (terms : two_slot_direct_close_poseidon_terms_seeded X R Ds S lay base certTags spotTag C₀
      ec bound wire claimOf attackCost ε)
    (le : ∀ n m, ε n m ≤ ε' n m) :
    two_slot_direct_close_poseidon_terms_seeded X R Ds S lay base certTags spotTag C₀ ec bound
      wire claimOf attackCost ε' :=
  fun params tags spot tape prover m n computes asks atMost =>
    (terms params tags spot tape prover m n computes asks atMost).trans (le n m)

/-- **The proposition holds at `ε = 2`**: each of the two terms is a probability. Its content
is in a smaller `ε`. -/
theorem poseidon_terms_seeded_two (S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E)
    (lay : ∀ seed kind, (R seed).Layout kind) (base : List ℕ)
    (certTags : List ℕ → CircuitKind → Fin 4 → Fin cp → ZMod q)
    (spotTag : List ℕ → CircuitKind → Fin cp → ZMod q)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (bound : CircuitKind → ℕ)
    (wire : ∀ seed, Restorer.Wire (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (S seed).game α)
    (claimOf : ∀ seed, α → (R seed).DirectCloseIdealClaim (Ds seed))
    (attackCost : MachineProfile) :
    two_slot_direct_close_poseidon_terms_seeded X R Ds S lay base certTags spotTag C₀ ec bound
      wire claimOf attackCost fun _ _ => 2 :=
  fun _ _ _ tape prover _ n _ _ _ =>
    (seedMean_mono fun z r => seededTerms_le_two n (List.ofFn z) (prover (List.ofFn z) r)).trans
      (seedMean_const tape 2).le

/-- **A prover that wins on few seeds does not refute the proposition.** Let `bad` be a set of
32-byte seeds and `δ` a nonnegative bound. If every family of the class has the sum of its two
terms at most `δ n m` at every seed outside `bad` and every tape, then the proposition holds at
`δ n m + 2 · |bad| / 2^256`: on `bad` nothing is asked of the provers, which may hold a
collision of each of those seeds' sponges and be accepted there with probability 1. So one
tree that the game accepts at one instance, which refutes the form without a seed
(`terms_false_of_one_tree`), moves this one by `2^−255`. The hypothesis is the proposition's
content off `bad` and is not proved. -/
theorem poseidon_terms_seeded_of_all_but (bad : Finset (Fin 32 → UInt8)) {δ : ℕ → ℕ → ℝ}
    (hδ : ∀ n m, 0 ≤ δ n m)
    (off : ∀ (tape : ℕ)
      (prover : ∀ seed, (Fin tape → Bool) →
        Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game α)
      (m n : ℕ), Restorer.Computes attackCost tape wire prover →
      (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).Asks m) →
      (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) →
      ∀ z, z ∉ bad → ∀ r, seededTerms S lay C₀ ec bound claimOf n (List.ofFn z)
        (prover (List.ofFn z) r) ≤ δ n m) :
    two_slot_direct_close_poseidon_terms_seeded X R Ds S lay base certTags spotTag C₀ ec bound
      wire claimOf attackCost fun n m =>
        δ n m + 2 * ((bad.card : ℝ) / Fintype.card (Fin 32 → UInt8)) :=
  fun _ _ _ tape prover m n computes asks atMost =>
    seedMean_le_of_all_but bad (hδ n m) (off tape prover m n computes asks atMost)
      fun z r => seededTerms_le_two n (List.ofFn z) (prover (List.ofFn z) r)

end Terms

namespace VariantR.DirectCloseCoin

variable {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
  {σ : Perm (Block (ZMod q) rt cp)}
  {S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E}
  {lay : ∀ seed kind, (R seed).Layout kind} {base : List ℕ}
  {certTags : List ℕ → CircuitKind → Fin 4 → Fin cp → ZMod q}
  {spotTag : List ℕ → CircuitKind → Fin cp → ZMod q}
  {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)} {bound : CircuitKind → ℕ}
  {α : Type}
  {wire : ∀ seed, Restorer.Wire (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (S seed).game α}
  {claimOf : ∀ seed, α → (R seed).DirectCloseIdealClaim (Ds seed)}
  {attackCost : MachineProfile}

/-- **A machine-bounded prover, at a statement with no valid run of the application, under
the seeded open proposition.** Let each seed's setup be on the permutation `σ` with draws that
fit `ε₀`, let the three hypotheses on the seed's tags hold, and assume
`two_slot_direct_close_poseidon_terms_seeded` at the profile `attackCost` and at `ε`. For every
family of state-restoration provers that one machine within `attackCost` computes
(`Restorer.Computes`), with at most `n` restorations and at most `m` queries at every seed and
tape, the mean over a uniform 32-byte seed and a uniform tape of the probability that the
seed's game accepts the prover with valid certificates for a claim with no valid run of the
application (`CoinCertified` and `NoValidRun`) is at most `n · ε₀ + ε n m`. The event is the
prover's own and reads no query. -/
theorem seeded_no_run_of_terms {ε₀ : ℝ} {ε : ℕ → ℕ → ℝ}
    (fits : ∀ seed, (S seed).Fits ε₀)
    (hval : ∀ seed kind, Function.Injective ((R seed).steps kind).val)
    (hlt : ∀ seed kind x, ((R seed).steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ seed kind, ((R seed).steps kind).acc.digest ≤ rt)
    (hary : ∀ seed kind, 0 < ((R seed).steps kind).acc.arity)
    (params : ∀ seed, (X seed).params = base ++ seed.map UInt8.toNat)
    (tags : ∀ seed kind,
      ((R seed).steps kind).fresh.leafRoot = certTags (X seed).params kind 0 ∧
      ((R seed).steps kind).fresh.nodeRoot = certTags (X seed).params kind 1 ∧
      ((R seed).steps kind).acc.leafRoot = certTags (X seed).params kind 2 ∧
      ((R seed).steps kind).acc.nodeRoot = certTags (X seed).params kind 3)
    (spot : ∀ seed kind, (Ds seed kind).tag = spotTag (X seed).params kind)
    (terms : two_slot_direct_close_poseidon_terms_seeded X R Ds S lay base certTags spotTag C₀
      ec bound wire claimOf attackCost ε)
    {tape : ℕ}
    {prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game α}
    {m n : ℕ} (computes : Restorer.Computes attackCost tape wire prover)
    (asks : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).Asks m)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      (prover (List.ofFn z) r).AtMost n) :
    seedMean tape (fun z r =>
        prob (answer σ) ((prover (List.ofFn z) r).erase [])
          (fun _ y => (R (List.ofFn z)).CoinCertified (Ds (List.ofFn z)) bound Prod.snd
              (claimOf (List.ofFn z) ∘ Prod.fst) σ y ∧
            (R (List.ofFn z)).NoValidRun (claimOf (List.ofFn z) y.1).1.statement)) ≤
      n * ε₀ + ε n m := by
  have each : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      prob (answer σ) ((prover (List.ofFn z) r).erase [])
          (fun _ y => (R (List.ofFn z)).CoinCertified (Ds (List.ofFn z)) bound Prod.snd
              (claimOf (List.ofFn z) ∘ Prod.fst) σ y ∧
            (R (List.ofFn z)).NoValidRun (claimOf (List.ofFn z) y.1).1.statement) ≤
        n * ε₀ + seededTerms S lay C₀ ec bound claimOf n (List.ofFn z)
          (prover (List.ofFn z) r) := fun z r => by
    have bounded := every_prover_no_run_atMost (lay := lay (List.ofFn z)) (C₀ := C₀) (ec := ec)
      bound (S (List.ofFn z)) (fits _) (hval _) (hlt _) (har _) (hary _)
      (claimOf (List.ofFn z)) (atMost z r)
    unfold seededTerms
    linarith
  have named := terms params tags spot tape prover m n computes asks atMost
  refine (seedMean_mono each).trans ?_
  rw [seedMean_add, seedMean_const]
  linarith

/-- **What refutes the seeded proposition**: one family that a machine within the profile
computes whose mean probability of being accepted with valid certificates for a claim with no
valid run of the application is above `n · ε₀ + ε n m`. A tree that wins at one seed is no
such family. -/
theorem poseidon_terms_seeded_false_of_family {ε₀ : ℝ} {ε : ℕ → ℕ → ℝ}
    (fits : ∀ seed, (S seed).Fits ε₀)
    (hval : ∀ seed kind, Function.Injective ((R seed).steps kind).val)
    (hlt : ∀ seed kind x, ((R seed).steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ seed kind, ((R seed).steps kind).acc.digest ≤ rt)
    (hary : ∀ seed kind, 0 < ((R seed).steps kind).acc.arity)
    (params : ∀ seed, (X seed).params = base ++ seed.map UInt8.toNat)
    (tags : ∀ seed kind,
      ((R seed).steps kind).fresh.leafRoot = certTags (X seed).params kind 0 ∧
      ((R seed).steps kind).fresh.nodeRoot = certTags (X seed).params kind 1 ∧
      ((R seed).steps kind).acc.leafRoot = certTags (X seed).params kind 2 ∧
      ((R seed).steps kind).acc.nodeRoot = certTags (X seed).params kind 3)
    (spot : ∀ seed kind, (Ds seed kind).tag = spotTag (X seed).params kind)
    {tape : ℕ}
    {prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game α}
    {m n : ℕ} (computes : Restorer.Computes attackCost tape wire prover)
    (asks : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).Asks m)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      (prover (List.ofFn z) r).AtMost n)
    (cheats : ¬ seedMean tape (fun z r =>
        prob (answer σ) ((prover (List.ofFn z) r).erase [])
          (fun _ y => (R (List.ofFn z)).CoinCertified (Ds (List.ofFn z)) bound Prod.snd
              (claimOf (List.ofFn z) ∘ Prod.fst) σ y ∧
            (R (List.ofFn z)).NoValidRun (claimOf (List.ofFn z) y.1).1.statement)) ≤
      n * ε₀ + ε n m) :
    ¬ two_slot_direct_close_poseidon_terms_seeded X R Ds S lay base certTags spotTag C₀ ec
      bound wire claimOf attackCost ε := fun terms =>
  cheats
    (seeded_no_run_of_terms fits hval hlt har hary params tags spot terms computes asks atMost)

end VariantR.DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
