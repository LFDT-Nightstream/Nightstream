import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinIdeal
import ProtogaLattice.Proofs.Compression.Game.RestorerMachine

/-!
# The table game of the deployed register of variant R: its open security obligation

Decision record: `paper/decisions/DR-048-ideal-closing-lane.md`.

`two_slot_direct_close_transfer` is the obligation of the deployed step circuits with the clear
direct close. `two_slot_direct_close_compressed_transfer` is the wider one, for the deployed
step circuits with the interactive table game of the deployed register: the game with drawn
positions whose messages are the two tables and whose closing lane hashes each opened path on
Poseidon2 by rows. `Claims.OpenSecurity` exports it. It is not the soundness of the final
output: the game has no commitment, no opening argument and no Fiat-Shamir step.

What is proved is for the ideal objects alone: the ideal step circuits, which verify no
certificate, and the ideal closing lane, which has no hash of an accumulator's tree and whose
final verifier checks the opened paths' hashes on the permutation in the clear
(`DirectCloseCoin.composed_certified_ideal`, `coin_composed_knowledge_ideal`). The proposition
here states the soundness of the deployed table game outright with a free error. It transfers
nothing by its statement: the ideal theorem is evidence for it and not a premise.

* `Restorer.not_injective_of_tables`, `Restorer.Codes`, `Restorer.Prints`,
  `Restorer.exists_prints`, `Restorer.not_prints_of_no_control`: **the class of provers.** A
  position of the table game holds a table, a function on `ℕ`, so no injective code of the
  game's moves exists and `Restorer.Wire` has no element at such a game. `Codes` reads a
  machine's output by a decoder.
* `DirectCloseCompressedSound`: the bound for every family of the class.
* `DirectCloseCompressedHonest`: the class holds a family that the game accepts with
  probability 1 on claims with a valid run.
* `two_slot_direct_close_compressed_transfer`: **the open proposition**: seven hypotheses and
  then an error that is not negative, the honest family and the bound.
* `two_slot_direct_close_compressed_transfer.mono`, `compressed_transfer_one`,
  `compressed_transfer_one_of_family`: it passes to a larger error, and it holds at the error 1
  at a profile that prints an accepted family.
* `compressed_transfer_iff`: **what it yields**: where the seven hypotheses hold, it is its
  three conclusions, no more and no less.
* `DirectCloseCompressedSound.certified`: the bound is on the event of the bounds for every
  prover, `CoinCertified` with `NoValidRun`.
* `compressed_transfer_false_of_family`, `compressed_transfer_false_of_no_control`,
  `compressed_transfer_false_of_neg`: **what refutes it**: one family of the class whose mean
  probability of the event is above the error, a profile with no control, whose class is
  empty, or a negative error.
-/

namespace ProtogaLattice.Compression.Game.Restorer

open ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FiniteStageAdvance

variable {T F α β : Type}

/-- **Tables have no injective code.** No function from the tables `ℕ → A` of a type with two
elements to bit strings is injective. A position of a game whose message is such a table
holds one, so the game's moves have no `Encoding` and `Restorer.Wire` has no element there. -/
theorem not_injective_of_tables {A : Type} [Nontrivial A] (code : (ℕ → A) → List Bool) :
    ¬ Function.Injective code := by
  classical
  intro injective
  obtain ⟨a, b, ne⟩ := exists_pair_ne A
  refine Function.cantor_injective
    (fun s : Set ℕ => Encodable.encode (code fun n => if n ∈ s then a else b)) fun s t same => ?_
  have tables := injective (Encodable.encode_injective same)
  ext n
  have at_n := congrFun tables n
  by_cases hs : n ∈ s <;> by_cases ht : n ∈ t <;> simp only [hs, ht, ite_true, ite_false] at at_n
  · exact iff_of_true hs ht
  · exact absurd at_n ne
  · exact absurd at_n.symm ne
  · exact iff_of_false hs ht

/-- **The codes by which a machine reads a prover's view and its output is read as a move.**
`view` writes the answers and coins read so far as bits. `move` reads bits as a move, and
reads nothing from a string that is no move's code. A move is read and not written because a
position can hold a table, which has no code (`not_injective_of_tables`).

Nothing is asked of the two functions. A decoder chosen with the seed can read one string as a
move that no machine within a profile finds, so a statement over `Prints` has meaning only for
codes that one machine computes from the seed. -/
structure Codes (T F : Type) (g : Game β) (α : Type) where
  view : List (Event F g) → List Bool
  move : List Bool → Option (Move T g α)

/-- **A family of provers that one machine within a profile prints.** `Computes` with the
codes `Codes`: the profile's tape bound at the 256 bits of a seed is at least `tape`, and one
machine that `profile` admits prints at every node of every prover of the family, on the
seed's bits, the tape and the view's bits, a string that `move` reads as the node's move. -/
def Prints {β : List UInt8 → Type} {g : ∀ seed, Game (β seed)} (profile : MachineProfile)
    (tape : ℕ) (codes : ∀ seed, Codes T F (g seed) α)
    (prover : ∀ seed, (Fin tape → Bool) → Restorer T F (g seed) α) : Prop :=
  tape ≤ profile.tape.eval 256 ∧
    ∃ play : Run (fun _ => 0), profile.Admits (fun _ => 0) play ∧
      ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool) (es : List (Event F (g (List.ofFn z))))
        (m : Move T (g (List.ofFn z)) α), Plays (prover (List.ofFn z) r) es m →
        (codes (List.ofFn z)).move
            (play (extractorInput (extractorInput (seedBits (List.ofFn z)) (List.ofFn r))
              ((codes (List.ofFn z)).view es)) Fin.elim0) = some m

/-- **A family is printed within some profile** at codes that tell its nodes apart and read
its moves: two nodes of one prover with one view's bits have one move (`told`), and each move
is read from some string (`coded`). The machine is a table of the family's moves, and the
profile's control pays for it. -/
theorem exists_prints [Fintype F] {β : List UInt8 → Type} {g : ∀ seed, Game (β seed)}
    (tape : ℕ) (codes : ∀ seed, Codes T F (g seed) α)
    (prover : ∀ seed, (Fin tape → Bool) → Restorer T F (g seed) α)
    (told : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool)
      (es es' : List (Event F (g (List.ofFn z)))) (m m' : Move T (g (List.ofFn z)) α),
      Plays (prover (List.ofFn z) r) es m → Plays (prover (List.ofFn z) r) es' m' →
      (codes (List.ofFn z)).view es = (codes (List.ofFn z)).view es' → m = m')
    (coded : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool)
      (es : List (Event F (g (List.ofFn z)))) (m : Move T (g (List.ofFn z)) α),
      Plays (prover (List.ofFn z) r) es m → ∃ bits, (codes (List.ofFn z)).move bits = some m) :
    ∃ profile : MachineProfile, Prints profile tape codes prover := by
  classical
  let input := fun (z : Fin 32 → UInt8) (r : Fin tape → Bool)
      (es : List (Event F (g (List.ofFn z)))) =>
    extractorInput (extractorInput (seedBits (List.ofFn z)) (List.ofFn r))
      ((codes (List.ofFn z)).view es)
  choose n hn using fun (z : Fin 32 → UInt8) (r : Fin tape → Bool) =>
    Plays.exists_bound (prover (List.ofFn z) r) fun es => (input z r es).length
  obtain ⟨N, hN⟩ := exists_le_of_fintype n
  let table : Prefix N → List Bool := fun x =>
    if h : ∃ out, ∃ z r es m, Plays (prover (List.ofFn z) r) es m ∧ input z r es = x.val ∧
        (codes (List.ofFn z)).move out = some m then h.choose else []
  obtain ⟨-, cert, cost⟩ := table_admitted table
  refine ⟨⟨(FiniteStageAdvance.profile table).control, Polynomial.C tape,
    (FiniteStageAdvance.profile table).time⟩, Polynomial.eval_C.ge, fun xs _ => table (take N xs),
    ⟨fun _ => Nat.zero_le _, cert, cost⟩, fun z r es m plays => ?_⟩
  have le : (input z r es).length ≤ N := (hn z r es m plays).trans (hN z r)
  have whole : (take N (input z r es)).val = input z r es := List.take_of_length_le le
  obtain ⟨bits, code⟩ := coded z r es m plays
  have hit : ∃ out, ∃ z' r' es' m', Plays (prover (List.ofFn z') r') es' m' ∧
      input z' r' es' = (take N (input z r es)).val ∧
      (codes (List.ofFn z')).move out = some m' := ⟨bits, z, r, es, m, plays, whole.symm, code⟩
  show (codes (List.ofFn z)).move (table (take N (input z r es))) = some m
  simp only [table]
  rw [dite_eq_left hit]
  obtain ⟨z', r', es', m', plays', same, out⟩ := hit.choose_spec
  obtain ⟨outer, views⟩ := extractorInput_injective (same.trans whole)
  obtain ⟨seeds, tapes⟩ := extractorInput_injective outer
  obtain rfl : z' = z := seedBits_ofFn_injective seeds
  obtain rfl : r' = r := List.ofFn_injective tapes
  rw [out, told z' r' es' es m' m plays' plays views]

/-- **A profile with no control prints no family**: every machine has a state. -/
theorem not_prints_of_no_control {β : List UInt8 → Type} {g : ∀ seed, Game (β seed)}
    (tape' time : Polynomial ℕ) (tape : ℕ) (codes : ∀ seed, Codes T F (g seed) α)
    (prover : ∀ seed, (Fin tape → Bool) → Restorer T F (g seed) α) :
    ¬ Prints ⟨0, tape', time⟩ tape codes prover := by
  rintro ⟨-, play, ⟨-, cert, cost⟩, -⟩
  have states : 0 < Nat.card cert.machine.tm.Λ :=
    Nat.card_pos_iff.mpr ⟨⟨cert.machine.tm.main⟩, @Finite.of_fintype _ cert.machine.tm.ΛFin⟩
  have size : controlSize cert.machine.tm ≤ 0 := cost
  unfold controlSize at size
  omega

end ProtogaLattice.Compression.Game.Restorer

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

/-- **The bound of the deployed table game, over a sampled seed and a bounded machine.**
Fixed before the prover: a family of instances and of variant R's parameters that a seed keys,
each seed's deciders, a setup `S seed` of the game with drawn positions for each seed, all on
the one permutation `σ` (at v1, Poseidon2), which is never sampled; an output type, the codes
`codes` by which a machine reads a view and its output is read as a move; a profile; and `ε`,
a function of a number of restorations.

Sampled: a uniform 32-byte seed and a uniform tape. The prover is a family of state-restoration
provers of the seed's game, one tree for each seed and tape, that one machine within
`attackCost` prints (`Restorer.Prints`), each with at most `n` restorations on every path.

The statement: the mean over the seed and the tape of the probability, over the game's coins on
`σ`, that the game accepts a transcript whose claim of `k` steps has no valid run of the
application of `k − restCount cap base k` steps from `z_0` to `z_n` (`NoValidRun`) is at most
`ε n`. The event is the prover's own. It reads no query and names no extractor.

The game is the interactive one whose messages are the two tables. This is not a statement
about the final output, which holds commitments and an opening argument and is not
interactive. -/
def DirectCloseCompressedSound
    {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
    {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
    {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
    {σ : Perm (Block (ZMod q) rt cp)}
    (S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E) {α : Type}
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (S seed).game α)
    (attackCost : MachineProfile) (ε : ℕ → ℝ) : Prop :=
  ∀ (tape : ℕ)
    (prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game α)
    (n : ℕ), Restorer.Prints attackCost tape codes prover →
    (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) →
      seedMean tape (fun z r =>
        prob (answer σ) ((prover (List.ofFn z) r).erase [])
          (fun _ y => ∃ T, y.2 = some (some T) ∧
            (R (List.ofFn z)).NoValidRun T.close.claim.statement)) ≤ ε n

/-- **The class holds an honest family.** One machine within `attackCost` prints, at the codes
`codes`, a family of provers with at most `n` restorations that, at every seed and tape, the
seed's game accepts with probability 1 on a transcript whose claim has a valid run of the
application. A profile with no control has no such family
(`Restorer.not_prints_of_no_control`), and neither has a setup whose game accepts nothing. -/
def DirectCloseCompressedHonest
    {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
    {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
    {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
    {σ : Perm (Block (ZMod q) rt cp)}
    (S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E) {α : Type}
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (S seed).game α)
    (attackCost : MachineProfile) : Prop :=
  ∃ (tape : ℕ)
    (prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game α)
    (n : ℕ), Restorer.Prints attackCost tape codes prover ∧
    (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) ∧
    ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      prob (answer σ) ((prover (List.ofFn z) r).erase [])
        (fun _ y => ∃ T, y.2 = some (some T) ∧
          ¬ (R (List.ofFn z)).NoValidRun T.close.claim.statement) = 1

/-- **Soundness of the interactive table game of the deployed register of variant R, with the
deployed step circuits, past the first refresh, up to a free error.** An assumption, not a
provable step. It is the sibling of `two_slot_direct_close_transfer` for the game with drawn
positions and transfers nothing by its statement: it states that game's soundness outright
with a free `ε`, and nothing in it refers to the ideal objects or to their bound.

It is not the soundness of the final output. The game's messages are the two tables. The
final output replaces them by commitments with an opening argument
(`paper/decisions/DR-047-opening-argument-assumption.md`) and is not interactive, and no
theorem composes this proposition with either step.

The seven hypotheses, each for every seed. The first three say that the seed keys every tag:
the instance's parameter words are `base` and then the seed's bytes, each kind's four tree
tags of the certificates are `certTags` of those words, and each kind's decider tag is
`spotTag` of them. The next three are on the step circuits, as in
`two_slot_direct_close_transfer`: each kind's step circuit is sound for its layout with
`VariantR.Certified` on `σ`, the layouts read depths below `q`, and each kind's compiled step
is on the equation system of that kind's deployed circuit (`Compiles`). The seventh is on the
deciders: each opens at least `directClosePositions = 134` positions. The setup `S seed` is one
whose register binds the opened paths on `σ`: that is a field of `DirectCloseCoin` at its
default binding, so the closing lane is one that hashes the paths by rows.

The three conclusions. `ε` is not negative. The class of provers holds an honest family
(`DirectCloseCompressedHonest`). And `DirectCloseCompressedSound`: for every family of
state-restoration provers that one machine within `attackCost` prints from a 32-byte seed and
a tape, with at most `n` restorations, the mean probability that the seed's game accepts a
transcript whose claim has no valid run of the application is at most `ε n`. Without the
first two the third holds at every `ε`, a negative one included, at a profile whose class is
empty (`compressed_transfer_false_of_no_control`, `compressed_transfer_false_of_neg`).

What is assumed, beyond `two_slot_direct_close_transfer`. Three uses of Poseidon2 stand where
the proved bound has an ideal permutation.

* The certificates that the refresh circuits verify by rows. The proved bound is for the ideal
  step circuits, which verify none, with every exported certificate given to the final verifier.
* The opened paths that the closing lane hashes by rows. The proved bound is for the ideal
  lane, whose final verifier checks those hashes on the oracle in the clear
  (`PathsHashOn`). At Poseidon2 a table that clears the deployed rows has that check
  (`DirectCloseCoin.deployed_gives_ideal`), and on no other function do they say anything of it.
  This step is the one of ePrint 2023/1646, sections 1.1.2 and 2.3: remove the oracle's gates,
  read the query-answer pairs from the instance, check them against the oracle. Its last step,
  back to the circuit that computes the hash, is a conjecture there as well.
* The fixed sponges of the instance. The proved bound is knowledge soundness, whose extractor
  returns a run or a collision of those sponges, so collision resistance of the fixed sponges
  is assumed here as well.

Scope, one check a sentence. `ε` is free, and the proposition holds at `ε = 1` at a profile
that prints an accepted family (`compressed_transfer_one_of_family`), so the content is in the
`ε` and the profile that a statement names. It is plain soundness and not knowledge soundness:
it asserts no extractor. A profile whose control holds a table over the seeds prints every
family, a collision of each seed's sponge included, so the proposition is expected false at
such a profile, and its content is at profiles below a table. The codes `codes` are parameters
and nothing is asked of them: a decoder chosen with the seed can read one string as a move
that no machine within the profile finds, so the proposition has meaning only for codes that
one machine computes. A deployment that fixes its seed is one seed of this experiment, so the
bound is a mean over seeds and not a statement about that deployment. No theorem proves the
proposition at an `ε` below 1 with a profile that prints an honest family, and none proves
that some profile prints an honest family of the deployed step circuits. -/
def two_slot_direct_close_compressed_transfer
    (X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ)
    (Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp)
    {σ : Perm (Block (ZMod q) rt cp)}
    (S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E)
    (lay : ∀ seed kind, (R seed).Layout kind) (base : List ℕ)
    (certTags : List ℕ → CircuitKind → Fin 4 → Fin cp → ZMod q)
    (spotTag : List ℕ → CircuitKind → Fin cp → ZMod q) {α : Type}
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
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
    (∀ n, 0 ≤ ε n) ∧ DirectCloseCompressedHonest S codes attackCost ∧
      DirectCloseCompressedSound S codes attackCost ε

section Sanity

variable {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
  {σ : Perm (Block (ZMod q) rt cp)}
  {S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E}
  {lay : ∀ seed kind, (R seed).Layout kind} {base : List ℕ}
  {certTags : List ℕ → CircuitKind → Fin 4 → Fin cp → ZMod q}
  {spotTag : List ℕ → CircuitKind → Fin cp → ZMod q} {α : Type}
  {codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (S seed).game α}
  {attackCost : MachineProfile}

/-- The bound passes to every larger `ε`. -/
theorem DirectCloseCompressedSound.mono {ε ε' : ℕ → ℝ}
    (sound : DirectCloseCompressedSound S codes attackCost ε) (le : ∀ n, ε n ≤ ε' n) :
    DirectCloseCompressedSound S codes attackCost ε' :=
  fun tape prover n prints atMost => (sound tape prover n prints atMost).trans (le n)

/-- **The bound holds at `ε = 1`**: the event's probability is at most one. Its content is in
a smaller `ε`. -/
theorem directCloseCompressedSound_one
    (S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E)
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (S seed).game α)
    (attackCost : MachineProfile) :
    DirectCloseCompressedSound S codes attackCost fun _ => 1 :=
  fun tape _ _ _ _ =>
    (seedMean_mono fun _ _ => Interaction.prob_le_one _ _ _).trans (seedMean_const tape 1).le

/-- The proposition passes to every larger `ε`. -/
theorem two_slot_direct_close_compressed_transfer.mono {ε ε' : ℕ → ℝ}
    (transfer : two_slot_direct_close_compressed_transfer X R Ds S lay base certTags spotTag
      codes attackCost ε) (le : ∀ n, ε n ≤ ε' n) :
    two_slot_direct_close_compressed_transfer X R Ds S lay base certTags spotTag codes
      attackCost ε' :=
  fun params tags spot sound ranged compiles positions =>
    ⟨fun n => ((transfer params tags spot sound ranged compiles positions).1 n).trans (le n),
      (transfer params tags spot sound ranged compiles positions).2.1,
      (transfer params tags spot sound ranged compiles positions).2.2.mono le⟩

/-- **The proposition holds at `ε = 1` at a profile whose class holds an honest family.** -/
theorem compressed_transfer_one (X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ)
    (Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp)
    (S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E)
    (lay : ∀ seed kind, (R seed).Layout kind) (base : List ℕ)
    (certTags : List ℕ → CircuitKind → Fin 4 → Fin cp → ZMod q)
    (spotTag : List ℕ → CircuitKind → Fin cp → ZMod q)
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (S seed).game α)
    (attackCost : MachineProfile) (honest : DirectCloseCompressedHonest S codes attackCost) :
    two_slot_direct_close_compressed_transfer X R Ds S lay base certTags spotTag codes
      attackCost fun _ => 1 :=
  fun _ _ _ _ _ _ _ =>
    ⟨fun _ => zero_le_one, honest, directCloseCompressedSound_one S codes attackCost⟩

/-- **The proposition holds at `ε = 1` at some profile, for every accepted family**: a family
with at most `n` restorations that the game accepts with probability 1 on claims with a valid
run, at codes that tell its nodes apart and read its moves, is printed within the profile of
`Restorer.exists_prints`, whose control holds a table of the family. -/
theorem compressed_transfer_one_of_family
    (X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ)
    (Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp)
    (S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E)
    (lay : ∀ seed kind, (R seed).Layout kind) (base : List ℕ)
    (certTags : List ℕ → CircuitKind → Fin 4 → Fin cp → ZMod q)
    (spotTag : List ℕ → CircuitKind → Fin cp → ZMod q)
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (S seed).game α) {tape : ℕ}
    (prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game α)
    {n : ℕ}
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n)
    (accepted : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      prob (answer σ) ((prover (List.ofFn z) r).erase [])
        (fun _ y => ∃ T, y.2 = some (some T) ∧
          ¬ (R (List.ofFn z)).NoValidRun T.close.claim.statement) = 1)
    (told : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool)
      (es es' : List (Restorer.Event (Block (ZMod q) rt cp) (S (List.ofFn z)).game))
      (m m' : Restorer.Move (PermQuery (Block (ZMod q) rt cp)) (S (List.ofFn z)).game α),
      Restorer.Plays (prover (List.ofFn z) r) es m →
      Restorer.Plays (prover (List.ofFn z) r) es' m' →
      (codes (List.ofFn z)).view es = (codes (List.ofFn z)).view es' → m = m')
    (coded : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool)
      (es : List (Restorer.Event (Block (ZMod q) rt cp) (S (List.ofFn z)).game))
      (m : Restorer.Move (PermQuery (Block (ZMod q) rt cp)) (S (List.ofFn z)).game α),
      Restorer.Plays (prover (List.ofFn z) r) es m →
      ∃ bits, (codes (List.ofFn z)).move bits = some m) :
    ∃ attackCost : MachineProfile,
      two_slot_direct_close_compressed_transfer X R Ds S lay base certTags spotTag codes
        attackCost fun _ => 1 := by
  obtain ⟨attackCost, prints⟩ := Restorer.exists_prints tape codes prover told coded
  exact ⟨attackCost, compressed_transfer_one X R Ds S lay base certTags spotTag codes
    attackCost ⟨tape, prover, n, prints, atMost, accepted⟩⟩

/-- **What the proposition yields: exactly its three conclusions.** Where its seven hypotheses
hold, the proposition holds if and only if `ε` is not negative, the class holds an honest
family and the bound holds. From left to right the hypotheses are discharged. From right to
left they are not read. This is an equivalence of two unproved statements and proves
neither. -/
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
    two_slot_direct_close_compressed_transfer X R Ds S lay base certTags spotTag codes
        attackCost ε ↔
      (∀ n, 0 ≤ ε n) ∧ DirectCloseCompressedHonest S codes attackCost ∧
        DirectCloseCompressedSound S codes attackCost ε :=
  ⟨fun transfer => transfer params tags spot sound ranged compiles positions,
    fun deployed _ _ _ _ _ _ _ => deployed⟩

/-- **The bound is on the event of the bounds for every prover.** Under
`DirectCloseCompressedSound` at `ε`, for every family of provers that one machine within the
profile prints, with at most `n` restorations at every seed and tape, every bound on the
exported certificates and every map from outputs to ideal claims: the mean over a uniform
32-byte seed and a uniform tape of the probability that the seed's game accepts the prover with
valid certificates for a claim with no valid run of the application (`CoinCertified` and
`NoValidRun`) is at most `ε n`. -/
theorem DirectCloseCompressedSound.certified {ε : ℕ → ℝ}
    (deployed : DirectCloseCompressedSound S codes attackCost ε) (bound : CircuitKind → ℕ)
    (claimOf : ∀ seed, α → (R seed).DirectCloseIdealClaim (Ds seed)) {tape : ℕ}
    {prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game α}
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

/-- **What refutes the proposition**: its seven hypotheses and one family that a machine within
the profile prints, with at most `n` restorations, whose mean probability of being accepted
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
    {n : ℕ} (prints : Restorer.Prints attackCost tape codes prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      (prover (List.ofFn z) r).AtMost n)
    (cheats : ¬ seedMean tape (fun z r =>
        prob (answer σ) ((prover (List.ofFn z) r).erase [])
          (fun _ y => ∃ T, y.2 = some (some T) ∧
            (R (List.ofFn z)).NoValidRun T.close.claim.statement)) ≤ ε n) :
    ¬ two_slot_direct_close_compressed_transfer X R Ds S lay base certTags spotTag codes
      attackCost ε := fun transfer =>
  cheats ((transfer params tags spot sound ranged compiles positions).2.2 tape prover n prints
    atMost)

/-- **The proposition is false at a profile with no control**, at every `ε`, where its seven
hypotheses hold: the class of provers is empty, so it holds no honest family. Before the
honest family was asked, the proposition held there at every `ε`. -/
theorem compressed_transfer_false_of_no_control {ε : ℕ → ℝ}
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
    ¬ two_slot_direct_close_compressed_transfer X R Ds S lay base certTags spotTag codes
      ⟨0, tape, time⟩ ε := fun transfer => by
  obtain ⟨-, ⟨_, prover, -, prints, -⟩, -⟩ :=
    transfer params tags spot sound ranged compiles positions
  exact Restorer.not_prints_of_no_control tape time _ codes prover prints

/-- **The proposition is false at an `ε` with a negative value**, where its seven hypotheses
hold. -/
theorem compressed_transfer_false_of_neg {ε : ℕ → ℝ}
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
    ¬ two_slot_direct_close_compressed_transfer X R Ds S lay base certTags spotTag codes
      attackCost ε := fun transfer =>
  absurd ((transfer params tags spot sound ranged compiles positions).1 n) (not_le.mpr neg)

end Sanity

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
