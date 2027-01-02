import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedMilestone
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedTruncated
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalWitness

/-!
# Variant R: the final composition around any argument with public rounds, for truncated
tables as their own commitments

Decision records: `paper/decisions/DR-050-final-composition.md` and
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 20.

`TwoSlotRFinalWitness` proves, for the first register's argument, two of the four statements
of the final composition at the instance whose commitments are truncated tables and whose
opening argument checks their tables in the clear. Here are the same theorems for the game
around any argument with public rounds and one test (`DirectCloseCoin.Argued`), at the
truncated tables of `Argued.Truncation`.

The instance is not succinct: a commitment is a table. It is no candidate for the final
output. Its whole soundness error is the bound on the table game, so it has no security
content beyond that bound and the Fiat-Shamir step, which is a heuristic at a fixed
permutation. The codes of the committed games are those of the table games read through the
map of the trees (`Argued.truncatedCodes`), and the two games are charged to one profile
`attackC` with one number `n` of restorations.

* `Argued.truncatedProtocol`, `Argued.truncatedTables`, `Argued.truncatedCodes`: the
  protocol, the tables of the commitments, and the codes.
* `Argued.truncated_argueComplete`: **the opening argument is complete.**
* `Argued.truncated_opening`: **the opening assumption, proved**, at the errors 0.
* `Argued.truncated_aligned_lift`, `Argued.truncated_lift`: **the lift, proved**, at the map
  of the two trees and at the error 0, where the class holds a family.
* `Argued.truncated_final_composition`: **the bound from the table game's bound and the
  Fiat-Shamir step.**
* `Argued.truncated_milestone`: **the milestone from those two**, an accepted proof, a machine
  that prints one, faithful codes of the table game and an honest family in each class.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  [NeZero N] {K : Type} [Field K] [DecidableEq K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {E Shown : Type} [Field E] [Fintype E] [DecidableEq E]
  [Algebra E K]
  {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
  {σ : Perm (Block (ZMod q) rt cp)}
  {Paths : ∀ seed, (∀ kind, Fin (Ds seed kind).queries → Fin ν → Bool) →
    (R seed).CloseTranscript (Ds seed) E → Prop}
  {S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E (Paths seed)}
  {A : ∀ seed, (S seed).Argued} {sized : Shown → Prop}
  {T₁ T₂ : Type} (U : ∀ seed, (A seed).Truncation sized T₁ T₂) {Key : Type}
  (key : List UInt8 → Key) (tag : List UInt8 → Fin cp → ZMod q)

/-- The committed protocol of each seed's setup with the truncated tables as commitments. -/
noncomputable abbrev truncatedProtocol (seed : List UInt8) :
    Committed Key (A seed).FineView ((R seed).CoinTranscript (Ds seed) E) :=
  finalProtocol A sized (fun seed => (U seed).commit₁) (fun seed => (U seed).commit₂)
    (fun seed => (U seed).argue) seed

variable (Key) in
/-- The tables read off the commitments, at each seed. -/
noncomputable def truncatedTables (seed : List UInt8) :
    (truncatedProtocol U (Key := Key) seed).protocol.Tables :=
  (U seed).tables Key

variable {α : Type}
  (codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (A seed).game α)

/-- **The codes of the committed games**: those of the table games, read through the map of
the trees along the tables of the commitments (`Restorer.Codes.pull`). -/
noncomputable def truncatedCodes (seed : List UInt8) :
    Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      ((truncatedProtocol U seed).real (key seed)) α :=
  (codesT seed).pull ((A seed).fineEmb sized (U seed).commit₂ (U seed).argue (key seed)
    (U seed).commit₁ (truncatedTables U Key seed))

/-- **The opening argument is complete**, at every seed. -/
theorem truncated_argueComplete (seed : List UInt8) :
    (truncatedProtocol U seed).protocol.ArgueComplete (key seed) () () :=
  (U seed).fine_argueComplete (key seed)

variable {Sol : Type} (Solves : Key → Sol → Prop)

/-- **The opening assumption, proved, for the truncated tables.** At the errors `εopen = 0`
and `δsetup = 0`, at the kernel term 0, with no slack in the openings, for the strategy that
returns the tables of the commitments, at any codes, any `tree` and any predicate of a
solution. -/
theorem truncated_opening (tree : ℕ)
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      ((truncatedProtocol U seed).real (key seed)) α) :
    two_checkpoint_opening_assumption (truncatedProtocol U) key (fun _ : Unit => answer σ)
      (fun _ => CommitProtocol.Relaxation.exact _) Solves tree 0 0 codes (fun _ _ => 0)
      (PathExtractor.reader (truncatedProtocol U) key α Sol (truncatedTables U Key)) :=
  two_checkpoint_opening_of_reads _ key _ _ _ (fun seed => (U seed).fine_reads (key seed))
    Solves tree codes

/-- **The lift at the map of the trees, proved, for the truncated tables.** At the error 0,
at the codes of the committed games read through the maps, with one profile and one number
of restorations for both games, where the committed class holds a family. -/
theorem truncated_aligned_lift (attackC : MachineProfile) (n : ℕ)
    (inhabited : ∃ (tape : ℕ) (prover : CommittedProvers (PermQuery (Block (ZMod q) rt cp))
        (Block (ZMod q) rt cp) (truncatedProtocol U) key α tape),
      Restorer.Prints (g := fun seed => (truncatedProtocol U seed).real (key seed)) attackC tape
        (truncatedCodes U key codesT) prover ∧
      ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool), (prover (List.ofFn z) b).AtMost n) :
    direct_close_aligned_lift A sized (fun seed => (U seed).commit₁)
      (fun seed => (U seed).commit₂) (fun seed => (U seed).argue) key
      (truncatedCodes U key codesT) codesT
      (PathExtractor.reader (truncatedProtocol U) key α Sol (truncatedTables U Key))
      attackC attackC n n 0 :=
  aligned_path_lift_reader
    (e := fun seed w => (A seed).fineEmb sized (U seed).commit₂ (U seed).argue (key seed)
      (U seed).commit₁ w)
    (truncatedTables U Key) codesT inhabited

/-- **The lift, proved, for the truncated tables.** It is `truncated_aligned_lift` read as
the lift of the composition. -/
theorem truncated_lift (attackC : MachineProfile) (n : ℕ)
    (inhabited : ∃ (tape : ℕ) (prover : CommittedProvers (PermQuery (Block (ZMod q) rt cp))
        (Block (ZMod q) rt cp) (truncatedProtocol U) key α tape),
      Restorer.Prints (g := fun seed => (truncatedProtocol U seed).real (key seed)) attackC tape
        (truncatedCodes U key codesT) prover ∧
      ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool), (prover (List.ofFn z) b).AtMost n) :
    explained_path_lift (truncatedProtocol U) key (fun _ : Unit => answer σ)
      (fun _ => CommitProtocol.Relaxation.exact _)
      (PathExtractor.reader (truncatedProtocol U) key α Sol (truncatedTables U Key))
      (fun seed => (A seed).game)
      (fun seed T => (R seed).NoValidRun T.close.claim.statement)
      (truncatedCodes U key codesT) codesT attackC attackC n n 0 :=
  explained_path_lift_of_direct_close_aligned A sized _ _ _ key _ codesT _ _ attackC attackC
    (truncated_aligned_lift U key codesT attackC n inhabited)

variable (cod : ∀ seed, Codec (ZMod q) ((truncatedProtocol U seed).real (key seed)))

/-- **The bound for the truncated tables, from the table game's bound and the Fiat-Shamir
step.** The two statements it takes, neither proved:

* `table`: the bound `ε` on the table game for machines within `attackC`
  (`TableGameSound`).
* `fs`: the Fiat-Shamir step of the committed game at the fixed permutation
  (`fiat_shamir_fixed`), at the codes `truncatedCodes` and the profile `attackC`.

The opening assumption and the lift are theorems of this instance (`truncated_opening`,
`truncated_lift`). The conclusion: every machine that `attack` admits prints a proof string
that the final verifier accepts for a statement with no valid run with probability at most

`slack · ((n + 1) · stages · ε₀ + ε n) + fserr`,

with `stages = draws + 3`, where `draws` bounds the draws of a path of the rounds. -/
theorem truncated_final_composition {n draws : ℕ} {slack fserr ε₀ : ℝ} {ε : ℕ → ℝ}
    {attack attackC : MachineProfile}
    (table : TableGameSound (fun seed => (A seed).game) codesT attackC σ ε)
    (fs : fiat_shamir_fixed (truncatedProtocol U) key tag cod (answer σ) (FinalBad A)
      (truncatedCodes U key codesT) attack attackC n slack fserr)
    (fits : ∀ seed, (A seed).Fits ε₀ draws)
    (hval : ∀ seed kind, Function.Injective ((R seed).steps kind).val)
    (hlt : ∀ seed kind x, ((R seed).steps kind).val x < Fintype.card (ZMod q))
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : attack.Admits bits Adv) :
    ((evidenceChance 32 Adv (FinalBreak A sized (fun seed => (U seed).commit₁)
        (fun seed => (U seed).commit₂) (fun seed => (U seed).argue) key tag cod) : ℚ) : ℝ) ≤
      finalBound slack fserr 0 0 0 (ε n) 0 (List.replicate (draws + 3) ε₀) n := by
  obtain ⟨tape, prover, prints, atMost, -⟩ := fs.2.2 bits Adv admitted
  exact direct_close_final_composition A sized _ _ _ key tag cod (truncatedCodes U key codesT)
    codesT (fun _ => CommitProtocol.Relaxation.exact _) (fun (_ : Key) (_ : Empty) => False)
    (PathExtractor.reader (truncatedProtocol U) key α Empty (truncatedTables U Key))
    (fun _ _ => 0) attack attackC attackC table
    (truncated_opening U key (fun (_ : Key) (_ : Empty) => False) 0 _) fs
    (truncated_lift U key codesT attackC n ⟨tape, prover, prints, atMost⟩)
    fits hval hlt Adv admitted

/-- **The milestone for the truncated tables, from the table game's bound and the
Fiat-Shamir step.** Beside those two statements it takes facts of the parameters: the final
verifier accepts a proof for a statement with a valid run at every seed (`accepted`), one
machine that `attack` admits prints such a proof (`printer`), the codes of the table game
are faithful within the bounds of the final verifier (`faithful`), the table class holds an
honest family (`honest`), the committed class at `truncatedCodes` holds an honest family
(`committed`), some claim has no valid run at every seed (`nontrivial`), and the bound at the
numbers is at most a target error below 1. The completeness of the argument,
the opening assumption and the lift are proved here. The family that the lift needs in the
committed class is the one of `committed`. -/
theorem truncated_milestone {n stages : ℕ} {slack fserr ε₀ target : ℝ} {ε : ℕ → ℝ}
    {attack attackC : MachineProfile}
    (accepted : ∀ seed, ∃ (proof : List (ZMod q)) (stmt : Claim (R seed).types Unit),
      directCloseFinalVerify A sized (fun seed => (U seed).commit₁)
        (fun seed => (U seed).commit₂) (fun seed => (U seed).argue) key tag cod seed stmt
        proof = true ∧ ¬ (R seed).NoValidRun stmt)
    (printer : ∃ (bits : ℕ → ℕ) (Adv : Run bits), attack.Admits bits Adv ∧
      evidenceChance 32 Adv (FinalHonest A sized (fun seed => (U seed).commit₁)
        (fun seed => (U seed).commit₂) (fun seed => (U seed).argue) key tag cod) = 1)
    (faithful : ∀ seed, (codesT seed).Faithful (FinalWithin A sized seed))
    (honest : TableGameHonest (fun seed => (A seed).game) codesT attackC σ)
    (committed : DirectCloseCommittedHonest A sized (fun seed => (U seed).commit₁)
      (fun seed => (U seed).commit₂) (fun seed => (U seed).argue) key
      (truncatedCodes U key codesT) attackC n)
    (table : TableGameSound (fun seed => (A seed).game) codesT attackC σ ε)
    (fs : fiat_shamir_fixed (truncatedProtocol U) key tag cod (answer σ) (FinalBad A)
      (truncatedCodes U key codesT) attack attackC n slack fserr)
    (nontrivial : ∀ seed, ∃ c : Claim (R seed).types Unit, (R seed).NoValidRun c)
    (below : finalBound slack fserr 0 0 0 (ε n) 0 (List.replicate stages ε₀) n ≤ target)
    (small : target < 1) :
    DirectCloseFinalMilestone A sized (fun seed => (U seed).commit₁)
      (fun seed => (U seed).commit₂) (fun seed => (U seed).argue) key tag cod
      (truncatedCodes U key codesT) codesT (fun _ => CommitProtocol.Relaxation.exact _)
      (fun (_ : Key) (_ : Empty) => False)
      (PathExtractor.reader (truncatedProtocol U) key α Empty (truncatedTables U Key))
      (fun _ _ => 0) attack attackC attackC n n 0 stages slack fserr 0 0 0 ε₀ ε target := by
  obtain ⟨tape, prover, prints, atMost, share⟩ := committed
  exact ⟨truncated_argueComplete U key, accepted, printer, faithful, honest,
    ⟨tape, prover, prints, atMost, share⟩, table,
    truncated_opening U key (fun (_ : Key) (_ : Empty) => False) 0 _, fs,
    truncated_aligned_lift U key codesT attackC n ⟨tape, prover, prints, atMost⟩, nontrivial,
    below, small⟩

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued
