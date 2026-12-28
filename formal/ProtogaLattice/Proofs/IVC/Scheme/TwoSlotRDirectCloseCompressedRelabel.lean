import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseIdealLaneTransfer
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinSized

/-!
# The bound of the table game reaches the provers with main messages past the declared size

Decision record: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`, section 1.

`DirectCloseCompressedSound` bounds the families of provers that one machine prints at the
codes. At the canonical codes a main message past the declared size is read by no decoder, so
a family that plays one is in no class. This file shows that such a family is bounded all the
same: where a map of the main messages keeps what the game reads (`DirectCloseCoin.Reads`),
every prover has the experiment of the prover with its main messages mapped, and the bound of
the mapped family is the bound of the family.

* `DirectCloseCompressedSound.relabel`: **the bound holds of every family whose relabelled
  family is printed within the profile**, with the family's own probability.
* `DirectCloseCompressedSound.reaches`: **at the canonical codes, every family whose first
  messages are sized and whose mapped main messages are sized is bounded at some profile**:
  its relabelled family is printed within a profile, and the bound at that profile at any
  error is a bound on the family.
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
  {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
  {σ : Perm (Block (ZMod q) rt cp)}
  {S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E} {α : Type}
  {codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (S seed).game α}
  {attackCost : MachineProfile}

/-- **The bound holds of every family whose relabelled family is printed within the
profile.** Under `DirectCloseCompressedSound` at `ε`, take a relabelling of each seed's game
and any family of provers, of any size, with at most `n` restorations. If one machine within
the profile prints the family with its messages relabelled, the mean probability that the
seed's game accepts the family itself on a claim with no valid run is at most `ε n`. -/
theorem DirectCloseCompressedSound.relabel {ε : ℕ → ℝ}
    (sound : DirectCloseCompressedSound S codes attackCost ε)
    (L : ∀ seed, Relabel (S seed).game) {tape : ℕ}
    {prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game α}
    {n : ℕ}
    (prints : Restorer.Prints attackCost tape codes fun seed r =>
      (prover seed r).relabel (L seed))
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      (prover (List.ofFn z) r).AtMost n) :
    seedMean tape (fun z r =>
        prob (answer σ) ((prover (List.ofFn z) r).erase [])
          (fun _ y => ∃ T, y.2 = some (some T) ∧
            (R (List.ofFn z)).NoValidRun T.close.claim.statement)) ≤ ε n := by
  have bound := sound tape (fun seed r => (prover seed r).relabel (L seed)) n prints
    fun z r => (atMost z r).relabel (L (List.ofFn z))
  simpa only [Restorer.erase_relabel] using bound

/-- **At the canonical codes, a family is bounded at some profile whatever its main messages
hold past what the game reads.** Take message codes with every coin, round message and named
message sized, a map `norm` of the main messages that keeps what each seed's game reads, and
codes of the queries and the answers under which each is sized. For every family of provers
with at most `n` restorations whose first messages are sized and whose main messages are
sized once mapped by `norm`, some profile prints the relabelled family, and
`DirectCloseCompressedSound` at that profile and any `ε` bounds the family's own mean
probability by `ε n`. Nothing is asked of the main messages before they are mapped. -/
theorem DirectCloseCompressedSound.reaches
    (C : ∀ seed, (S seed).MessageCodes) (total : ∀ seed, (C seed).Total)
    (norm : ∀ seed, (S seed).First → (S seed).Main → (S seed).Main)
    (reads : ∀ seed, (S seed).Reads (norm seed))
    (cT : BitCode (PermQuery (Block (ZMod q) rt cp))) (cF : BitCode (Block (ZMod q) rt cp))
    [Fintype (Block (ZMod q) rt cp)]
    (queries : ∀ t, cT.Sized t) (answers : ∀ u, cF.Sized u) {tape : ℕ}
    (prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game Unit)
    {n : ℕ}
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      (prover (List.ofFn z) r).AtMost n)
    (names : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      (prover (List.ofFn z) r).Names ((S (List.ofFn z)).PosOn (C (List.ofFn z)).first.Sized
        fun f m => (C (List.ofFn z)).main.Sized (norm (List.ofFn z) f m))) :
    ∃ profile : MachineProfile,
      Restorer.Prints profile tape
        (fun seed => BitCodes.codes (DirectCloseCoin.bitCodes (C seed)) cT cF BitCode.unit)
        (fun seed r => (prover seed r).relabel ((S seed).relabel (norm seed) (reads seed))) ∧
      ∀ ε : ℕ → ℝ,
        DirectCloseCompressedSound S
          (fun seed => BitCodes.codes (DirectCloseCoin.bitCodes (C seed)) cT cF BitCode.unit)
          profile ε →
        seedMean tape (fun z r =>
          prob (answer σ) ((prover (List.ofFn z) r).erase [])
            (fun _ y => ∃ T, y.2 = some (some T) ∧
              (R (List.ofFn z)).NoValidRun T.close.claim.statement)) ≤ ε n := by
  obtain ⟨profile, prints⟩ := BitCodes.exists_prints_of_sized
    (fun seed => DirectCloseCoin.bitCodes (C seed)) cT cF BitCode.unit tape
    (fun seed r => (prover seed r).relabel ((S seed).relabel (norm seed) (reads seed)))
    fun z r es m plays =>
      BitCodes.sized_of_names _ cT cF BitCode.unit queries answers (fun _ => trivial)
        (DirectCloseCoin.bitCodes_drawsTotal (total (List.ofFn z)))
        (Restorer.names_relabel _ (Restorer.Names.mono
          (DirectCloseCoin.sizedPos_relabel (total (List.ofFn z)) _ (reads (List.ofFn z)))
          (names z r))) plays
  exact ⟨profile, prints, fun ε sound => sound.relabel _ prints atMost⟩

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
