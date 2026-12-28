import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArgued

/-!
# The table game of any register of variant R: its open security obligation

Decision records: `paper/decisions/DR-048-ideal-closing-lane.md` and
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 19.

`two_slot_direct_close_compressed_transfer` states the soundness of the interactive table
game of the first register with the deployed step circuits, after seven hypotheses on the
instance. Its game is `(S seed).game`. The final composition for a register with every
reduction of its message takes the same bound for that register's game (`TableGameSound`).
This file states the proposition for any family of games with the result of the game with
drawn positions, with the same seven hypotheses and the same three conclusions, and has the
theorems that say what it yields and what refutes it. It proves the proposition at no error
below 1.

* `two_slot_table_game_transfer`: **the open proposition** for a family of games.
* `compressed_transfer_iff_table_game`: at the first register's game it is
  `two_slot_direct_close_compressed_transfer`.
* `TableGameSound.mono`, `two_slot_table_game_transfer.mono`, `table_game_transfer_one`,
  `table_game_transfer_one_of_family`: it passes to a larger error, and it holds at the error
  1 at a profile that prints an accepted family.
* `table_game_transfer_iff`: **what it yields**: where the seven hypotheses hold, it is its
  three conclusions.
* `TableGameSound.certified`: the bound is on the event of the bounds for every prover,
  `CoinCertified` with `NoValidRun`.
* `table_game_transfer_false_of_family`, `table_game_transfer_false_of_no_control`,
  `table_game_transfer_false_of_neg`: **what refutes it.**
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

/-- **Soundness of the interactive table game of a register of variant R, with the deployed
step circuits, past the first refresh, up to a free error.** An assumption, not a provable
step. It is `two_slot_direct_close_compressed_transfer` with the family `g` of games in the
place of the first register's `(S seed).game`: the seven hypotheses are the same, and the
three conclusions are the same for `g`. It transfers nothing by its statement: it states the
soundness of `g` outright with a free `ε`, and nothing in it refers to the ideal objects or to
their bound.

The seven hypotheses, each for every seed, are on the instance and not on the game: the
seed keys the parameter words, each kind's four tree tags and each kind's decider tag; each
kind's step circuit is sound for its layout with `VariantR.Certified` on `σ`; the layouts read
depths below `q`; each kind's compiled step is on the equation system of that kind's deployed
circuit; each decider opens at least `directClosePositions = 134` positions.

The three conclusions. `ε` is not negative. The class of provers holds an honest family
(`TableGameHonest`). And `TableGameSound`: for every family of state-restoration provers of
the seed's game that one machine within `attackCost` prints from a 32-byte seed and a tape,
with at most `n` restorations, the mean probability that the seed's game accepts a transcript
whose claim has no valid run of the application is at most `ε n`.

Nothing in the statement ties `g` to a register: a family of games that accepts every
transcript makes the bound false at every error below 1. Its content is at the game of a
register whose closing lane hashes the opened paths by rows, where the ideal objects have a
proved bound. `ε` is free, and the proposition holds at `ε = 1` at a profile that prints an
accepted family (`table_game_transfer_one_of_family`). It is plain soundness and asserts no
extractor. The codes are parameters. No theorem proves the proposition at an `ε` below 1 with
a profile that prints an honest family. -/
def two_slot_table_game_transfer
    (X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ)
    (Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp)
    (σ : Perm (Block (ZMod q) rt cp))
    (g : ∀ seed, Game (Option ((R seed).CoinTranscript (Ds seed) E)))
    (lay : ∀ seed kind, (R seed).Layout kind) (base : List ℕ)
    (certTags : List ℕ → CircuitKind → Fin 4 → Fin cp → ZMod q)
    (spotTag : List ℕ → CircuitKind → Fin cp → ZMod q) {α : Type}
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (g seed) α)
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
    (∀ n, 0 ≤ ε n) ∧ TableGameHonest g codes attackCost σ ∧
      TableGameSound g codes attackCost σ ε

section Sanity

variable {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
  {σ : Perm (Block (ZMod q) rt cp)}
  {g : ∀ seed, Game (Option ((R seed).CoinTranscript (Ds seed) E))}
  {lay : ∀ seed kind, (R seed).Layout kind} {base : List ℕ}
  {certTags : List ℕ → CircuitKind → Fin 4 → Fin cp → ZMod q}
  {spotTag : List ℕ → CircuitKind → Fin cp → ZMod q} {α : Type}
  {codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (g seed) α}
  {attackCost : MachineProfile}

/-- **At the first register's game the proposition is
`two_slot_direct_close_compressed_transfer`.** -/
theorem compressed_transfer_iff_table_game
    (S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E)
    (lay : ∀ seed kind, (R seed).Layout kind) (base : List ℕ)
    (certTags : List ℕ → CircuitKind → Fin 4 → Fin cp → ZMod q)
    (spotTag : List ℕ → CircuitKind → Fin cp → ZMod q)
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (S seed).game α)
    (attackCost : MachineProfile) (ε : ℕ → ℝ) :
    two_slot_direct_close_compressed_transfer X R Ds S lay base certTags spotTag codes
        attackCost ε ↔
      two_slot_table_game_transfer X R Ds σ (fun seed => (S seed).game) lay base certTags
        spotTag codes attackCost ε :=
  Iff.rfl

omit [DecidableEq K] [Field E] [Fintype E] [DecidableEq E] [Algebra E K] in
/-- The bound passes to every larger `ε`. -/
theorem TableGameSound.mono {ε ε' : ℕ → ℝ} (sound : TableGameSound g codes attackCost σ ε)
    (le : ∀ n, ε n ≤ ε' n) : TableGameSound g codes attackCost σ ε' :=
  fun tape prover n prints atMost => (sound tape prover n prints atMost).trans (le n)

omit [DecidableEq K] [Field E] [Fintype E] [DecidableEq E] [Algebra E K] in
/-- The proposition passes to every larger `ε`. -/
theorem two_slot_table_game_transfer.mono {ε ε' : ℕ → ℝ}
    (transfer : two_slot_table_game_transfer X R Ds σ g lay base certTags spotTag codes
      attackCost ε) (le : ∀ n, ε n ≤ ε' n) :
    two_slot_table_game_transfer X R Ds σ g lay base certTags spotTag codes attackCost ε' :=
  fun params tags spot sound ranged compiles positions =>
    ⟨fun n => ((transfer params tags spot sound ranged compiles positions).1 n).trans (le n),
      (transfer params tags spot sound ranged compiles positions).2.1,
      (transfer params tags spot sound ranged compiles positions).2.2.mono le⟩

omit [DecidableEq K] [Field E] [Fintype E] [DecidableEq E] [Algebra E K] in
/-- **The proposition holds at `ε = 1` at a profile whose class holds an honest family.** -/
theorem table_game_transfer_one (X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ)
    (Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp)
    (σ : Perm (Block (ZMod q) rt cp))
    (g : ∀ seed, Game (Option ((R seed).CoinTranscript (Ds seed) E)))
    (lay : ∀ seed kind, (R seed).Layout kind) (base : List ℕ)
    (certTags : List ℕ → CircuitKind → Fin 4 → Fin cp → ZMod q)
    (spotTag : List ℕ → CircuitKind → Fin cp → ZMod q)
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (g seed) α)
    (attackCost : MachineProfile) (honest : TableGameHonest g codes attackCost σ) :
    two_slot_table_game_transfer X R Ds σ g lay base certTags spotTag codes attackCost
      fun _ => 1 :=
  fun _ _ _ _ _ _ _ => ⟨fun _ => zero_le_one, honest, tableGameSound_one g codes attackCost⟩

omit [DecidableEq K] [Field E] [Fintype E] [DecidableEq E] [Algebra E K] in
/-- **The proposition holds at `ε = 1` at some profile, for every accepted family**: a family
with at most `n` restorations that the game accepts with probability 1 on claims with a valid
run, at codes that tell its nodes apart and read its moves, is printed within the profile of
`Restorer.exists_prints`, whose control holds a table of the family. -/
theorem table_game_transfer_one_of_family
    (X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ)
    (Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp)
    (σ : Perm (Block (ZMod q) rt cp))
    (g : ∀ seed, Game (Option ((R seed).CoinTranscript (Ds seed) E)))
    (lay : ∀ seed kind, (R seed).Layout kind) (base : List ℕ)
    (certTags : List ℕ → CircuitKind → Fin 4 → Fin cp → ZMod q)
    (spotTag : List ℕ → CircuitKind → Fin cp → ZMod q)
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (g seed) α) {tape : ℕ}
    (prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (g seed) α)
    {n : ℕ}
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n)
    (accepted : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      prob (answer σ) ((prover (List.ofFn z) r).erase [])
        (fun _ y => ∃ T, y.2 = some (some T) ∧
          ¬ (R (List.ofFn z)).NoValidRun T.close.claim.statement) = 1)
    (told : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool)
      (es es' : List (Restorer.Event (Block (ZMod q) rt cp) (g (List.ofFn z))))
      (m m' : Restorer.Move (PermQuery (Block (ZMod q) rt cp)) (g (List.ofFn z)) α),
      Restorer.Plays (prover (List.ofFn z) r) es m →
      Restorer.Plays (prover (List.ofFn z) r) es' m' →
      (codes (List.ofFn z)).view es = (codes (List.ofFn z)).view es' → m = m')
    (coded : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool)
      (es : List (Restorer.Event (Block (ZMod q) rt cp) (g (List.ofFn z))))
      (m : Restorer.Move (PermQuery (Block (ZMod q) rt cp)) (g (List.ofFn z)) α),
      Restorer.Plays (prover (List.ofFn z) r) es m →
      ∃ bits, (codes (List.ofFn z)).move bits = some m) :
    ∃ attackCost : MachineProfile,
      two_slot_table_game_transfer X R Ds σ g lay base certTags spotTag codes attackCost
        fun _ => 1 := by
  obtain ⟨attackCost, prints⟩ := Restorer.exists_prints tape codes prover told coded
  exact ⟨attackCost, table_game_transfer_one X R Ds σ g lay base certTags spotTag codes
    attackCost ⟨tape, prover, n, prints, atMost, accepted⟩⟩

omit [DecidableEq K] [Field E] [Fintype E] [DecidableEq E] [Algebra E K] in
/-- **What the proposition yields: exactly its three conclusions.** Where its seven hypotheses
hold, the proposition holds if and only if `ε` is not negative, the class holds an honest
family and the bound holds. This is an equivalence of two unproved statements and proves
neither. -/
theorem table_game_transfer_iff {ε : ℕ → ℝ}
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
    two_slot_table_game_transfer X R Ds σ g lay base certTags spotTag codes attackCost ε ↔
      (∀ n, 0 ≤ ε n) ∧ TableGameHonest g codes attackCost σ ∧
        TableGameSound g codes attackCost σ ε :=
  ⟨fun transfer => transfer params tags spot sound ranged compiles positions,
    fun deployed _ _ _ _ _ _ _ => deployed⟩

omit [DecidableEq K] [Field E] [Fintype E] [DecidableEq E] [Algebra E K] in
/-- **The bound is on the event of the bounds for every prover.** Under `TableGameSound` at
`ε`, for every family of provers that one machine within the profile prints, with at most `n`
restorations at every seed and tape, every bound on the exported certificates and every map
from outputs to ideal claims: the mean over a uniform 32-byte seed and a uniform tape of the
probability that the seed's game accepts the prover with valid certificates for a claim with
no valid run of the application (`CoinCertified` and `NoValidRun`) is at most `ε n`. -/
theorem TableGameSound.certified {ε : ℕ → ℝ}
    (deployed : TableGameSound g codes attackCost σ ε) (bound : CircuitKind → ℕ)
    (claimOf : ∀ seed, α → (R seed).DirectCloseIdealClaim (Ds seed)) {tape : ℕ}
    {prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (g seed) α}
    {n : ℕ} (prints : Restorer.Prints attackCost tape codes prover)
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
      rwa [same] at none⟩).trans (deployed tape prover n prints atMost)

omit [DecidableEq K] [Field E] [Fintype E] [DecidableEq E] [Algebra E K] in
/-- **What refutes the proposition**: its seven hypotheses and one family that a machine within
the profile prints, with at most `n` restorations, whose mean probability of being accepted
on a claim with no valid run of the application is above `ε n`. -/
theorem table_game_transfer_false_of_family {ε : ℕ → ℝ}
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
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (g seed) α}
    {n : ℕ} (prints : Restorer.Prints attackCost tape codes prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      (prover (List.ofFn z) r).AtMost n)
    (cheats : ¬ seedMean tape (fun z r =>
        prob (answer σ) ((prover (List.ofFn z) r).erase [])
          (fun _ y => ∃ T, y.2 = some (some T) ∧
            (R (List.ofFn z)).NoValidRun T.close.claim.statement)) ≤ ε n) :
    ¬ two_slot_table_game_transfer X R Ds σ g lay base certTags spotTag codes attackCost ε :=
  fun transfer =>
    cheats ((transfer params tags spot sound ranged compiles positions).2.2 tape prover n
      prints atMost)

omit [DecidableEq K] [Field E] [Fintype E] [DecidableEq E] [Algebra E K] in
/-- **The proposition is false at a profile with no control**, at every `ε`, where its seven
hypotheses hold: the class of provers is empty, so it holds no honest family. -/
theorem table_game_transfer_false_of_no_control {ε : ℕ → ℝ}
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
    (tape time : Polynomial ℕ) :
    ¬ two_slot_table_game_transfer X R Ds σ g lay base certTags spotTag codes
      ⟨0, tape, time⟩ ε := fun transfer => by
  obtain ⟨-, ⟨_, prover, -, prints, -⟩, -⟩ :=
    transfer params tags spot sound ranged compiles positions
  exact Restorer.not_prints_of_no_control tape time _ codes prover prints

omit [DecidableEq K] [Field E] [Fintype E] [DecidableEq E] [Algebra E K] in
/-- **The proposition is false at an `ε` with a negative value**, where its seven hypotheses
hold. -/
theorem table_game_transfer_false_of_neg {ε : ℕ → ℝ}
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
    {n : ℕ} (neg : ε n < 0) :
    ¬ two_slot_table_game_transfer X R Ds σ g lay base certTags spotTag codes attackCost ε :=
  fun transfer =>
    absurd ((transfer params tags spot sound ranged compiles positions).1 n) (not_le.mpr neg)

end Sanity

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
