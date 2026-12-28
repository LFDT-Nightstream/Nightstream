import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArgued
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedAligned
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalMilestone

/-!
# Variant R: the milestone for the final verifier of the game around any argument with public
rounds

Decision records: `paper/decisions/DR-050-final-composition.md` and
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 17.

`TwoSlotRFinalMilestone` states the milestone for the final verifier whose argument is the
first register's. Here is the same proposition for the game around any argument with public
rounds and one test (`DirectCloseCoin.Argued`), with the same premises: completeness of the
opening argument, an accepted proof of a statement with a valid run at every seed, a machine
within `attack` that prints one, faithful codes of the table game, an honest family in each
class, the four statements with the lift at the map of the two trees, a claim with no valid
run, and a bound at most a target error below 1.

* `Argued.PosOn`: a position's first message has `QF` and its main message, if it has one,
  `QM`.
* `Argued.FinalGood`, `Argued.FinalHonest`, `Argued.finalHonest_iff`,
  `Argued.direct_close_honest_printer_exists`.
* `Argued.FinalWithin`, `Argued.DirectCloseCommittedHonest`.
* `Argued.direct_close_aligned_lift`, `Argued.explained_path_lift_of_direct_close_aligned`:
  **the lift at the map of the two trees gives the lift of the composition.**
* `Argued.DirectCloseFinalMilestone`: **the milestone, as a proposition.**
* `Argued.DirectCloseFinalMilestone.sound`: every machine within `attack` breaks the final
  verifier with probability at most the target error.

The theorems of `TwoSlotRFinalMilestone` that degenerate parameters do not meet the milestone
are not restated here.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type} [Field E] [Algebra E K]
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]
  {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  {S : R.DirectCloseCoin Ds Shown O E Paths} (A : S.Argued)

/-- **The first message on a position's path has `QF`, and the main message, if the path has
one, has `QM`**, for the positions of the game around the argument. A position with no first
message has no condition. -/
def PosOn (QF : S.First → Prop) (QM : S.First → S.Main → Prop) : Pos A.game → Prop
  | none => True
  | some ⟨none, _⟩ => True
  | some ⟨some f, none⟩ => QF f
  | some ⟨some f, some ⟨_, none⟩⟩ => QF f
  | some ⟨some f, some ⟨_, some ⟨_, none⟩⟩⟩ => QF f
  | some ⟨some f, some ⟨_, some ⟨_, some ⟨none, _⟩⟩⟩⟩ => QF f
  | some ⟨some f, some ⟨_, some ⟨_, some ⟨some m, _⟩⟩⟩⟩ => QF f ∧ QM f m

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued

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
  (A : ∀ seed, (S seed).Argued) (sized : Shown → Prop)
  {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (commit₁ : ∀ seed, Key → Option (S seed).First → Com₁)
  (commit₂ : ∀ seed, Key → Option (S seed).Main → Com₂)
  (argue : ∀ seed, Key → Com₁ → Com₂ → (A seed).FineView → Game Bool)
  (key : List UInt8 → Key) (tag : List UInt8 → Fin cp → ZMod q)
  (cod : ∀ seed, Codec (ZMod q)
    ((finalProtocol A sized commit₁ commit₂ argue seed).real (key seed)))
  {α α' Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    ((finalProtocol A sized commit₁ commit₂ argue seed).real (key seed)) α)
  (codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (A seed).game α')
  (rel : ∀ seed, (finalProtocol A sized commit₁ commit₂ argue seed).protocol.Relaxation)
  (Solves : Key → Sol → Prop)
  (strategy : PathExtractor (finalProtocol A sized commit₁ commit₂ argue) key α Sol)
  (δ : MachineProfile → ℕ → ℝ) (attack attackC attackT : MachineProfile)

/-- **The statement of a view has a valid run of the application.** -/
def FinalGood (seed : List UInt8) (v : (A seed).FineView) : Prop :=
  ∃ c, DirectCloseCoin.Argued.FineView.statement (A seed) v = some c ∧ ¬ (R seed).NoValidRun c

/-- **A machine's output is a proof string that the final verifier accepts for a statement
with a valid run of the application.** The output is read as `FinalBreak` reads it. -/
def FinalHonest (seed : List UInt8) (output : List Bool) : Prop :=
  ∃ (proof : List (Fin q)) (stmt : Claim (R seed).types Unit),
    output = seedBits (Exec.Duplex.bytesOfElems proof) ∧
    directCloseFinalVerify A sized commit₁ commit₂ argue key tag cod seed stmt
      (proof.map fun x => ((x : ℕ) : ZMod q)) = true ∧
    ¬ (R seed).NoValidRun stmt

theorem finalHonest_iff (seed : List UInt8) (output : List Bool) :
    FinalHonest A sized commit₁ commit₂ argue key tag cod seed output ↔
      FinalForged (finalProtocol A sized commit₁ commit₂ argue) key tag cod (answer σ)
        (FinalGood A) seed output := by
  constructor
  · rintro ⟨proof, stmt, printed, verified, good⟩
    obtain ⟨v, result, statement⟩ := (finalVerify_eq_true_iff _ _ _ _ _ _ _ _ _).mp verified
    exact ⟨proof, printed, v, result, stmt, statement, good⟩
  · rintro ⟨proof, printed, v, result, stmt, statement, good⟩
    exact ⟨proof, stmt, printed,
      (finalVerify_eq_true_iff _ _ _ _ _ _ _ _ _).mpr ⟨v, result, statement⟩, good⟩

/-- **Some profile admits a machine that prints an accepted honest proof at every seed**,
where the final verifier accepts a proof for a statement with a valid run at every seed.
The machine is a table of one proof string for each 32-byte seed
(`FiniteStageAdvance.profile`), so the profile's control is that of a table of `2^256`
strings. No smaller profile is shown to print an honest proof: the honest prover of the
scheme is not built as a machine. -/
theorem direct_close_honest_printer_exists
    (accepted : ∀ seed, ∃ (proof : List (ZMod q)) (stmt : Claim (R seed).types Unit),
      directCloseFinalVerify A sized commit₁ commit₂ argue key tag cod seed stmt proof = true ∧
        ¬ (R seed).NoValidRun stmt) :
    ∃ (attack : MachineProfile) (Adv : Run fun _ => 0), attack.Admits (fun _ => 0) Adv ∧
      evidenceChance 32 Adv (FinalHonest A sized commit₁ commit₂ argue key tag cod) = 1 := by
  have event : FinalHonest A sized commit₁ commit₂ argue key tag cod =
      FinalForged (finalProtocol A sized commit₁ commit₂ argue) key tag cod (answer σ)
        (FinalGood A) :=
    funext fun seed => funext fun output =>
      propext (finalHonest_iff A sized commit₁ commit₂ argue key tag cod seed output)
  rw [event]
  refine exists_forger fun z => ?_
  obtain ⟨proof, stmt, verified, valid⟩ := accepted (List.ofFn z)
  obtain ⟨v, result, statement⟩ := (finalVerify_eq_true_iff _ _ _ _ _ _ _ _ _).mp verified
  exact ⟨proof, v, result, stmt, statement, valid⟩

/-- **The positions of the table game within the bounds of the final verifier**: the first
table on the path has a step count below `q` (`VariantR.Seen.Sized`), and the main table,
if the path has one, has a shown value within `sized`. The final verifier accepts no other
clear part, and the map of the committed game into the table game reaches no other
position. -/
def FinalWithin (seed : List UInt8) : Pos (A seed).game → Prop :=
  (A seed).PosOn (fun f => ((S seed).opening f).seen.Sized)
    fun f m => sized ((S seed).shown f m)

/-- **The class of the committed game holds an honest family.** One machine within
`attackC` prints, at the codes `codes`, a family of provers of the committed games with at
most `n` restorations that the committed verifier accepts with probability 1 with a view
whose statement has a valid run (`FinalGood`), at the fixed permutation. -/
def DirectCloseCommittedHonest (n : ℕ) : Prop :=
  ∃ (tape : ℕ) (prover : CommittedProvers (PermQuery (Block (ZMod q) rt cp))
      (Block (ZMod q) rt cp) (finalProtocol A sized commit₁ commit₂ argue) key α tape),
    Restorer.Prints
      (g := fun seed => (finalProtocol A sized commit₁ commit₂ argue seed).real (key seed))
      attackC tape codes prover ∧
    (∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool), (prover (List.ofFn z) b).AtMost n) ∧
    acceptedShare (finalProtocol A sized commit₁ commit₂ argue) key (fun _ : Unit => answer σ)
      prover (FinalGood A) = 1

/-- **The lift of the direct close, at the map of its two trees.** It is `aligned_path_lift`
with the maps fixed to `DirectCloseCoin.fineEmb`, the map of the committed game of the fine
protocol into the table game along tables. `aligned_path_lift` takes the maps as a
parameter and holds for free at maps that keep nothing (`aligned_path_lift_cut`); here they
are no parameter. -/
def direct_close_aligned_lift (n m : ℕ) (lifterr : ℝ) : Prop :=
  aligned_path_lift (finalProtocol A sized commit₁ commit₂ argue) key
    (fun _ : Unit => answer σ) strategy (fun seed => (A seed).game)
    (fun seed w => (A seed).fineEmb sized (commit₂ seed) (argue seed) (key seed)
      (commit₁ seed) w)
    (fun seed T => (R seed).NoValidRun T.close.claim.statement) codes codesT attackC attackT
    n m lifterr

/-- **The lift of the composition from the lift at the map of the trees**, for every
relaxation: the map keeps every accepted and explained path
(`DirectCloseCoin.fine_explained_aligned`). -/
theorem explained_path_lift_of_direct_close_aligned {n m : ℕ} {lifterr : ℝ}
    (lift : direct_close_aligned_lift A sized commit₁ commit₂ argue key codes codesT strategy
      attackC attackT n m lifterr) :
    explained_path_lift (finalProtocol A sized commit₁ commit₂ argue) key
      (fun _ : Unit => answer σ) rel strategy (fun seed => (A seed).game)
      (fun seed T => (R seed).NoValidRun T.close.claim.statement) codes codesT attackC attackT
      n m lifterr :=
  explained_path_lift_of_aligned
    (fun seed r w y accepted explained =>
      (A seed).fine_explained_aligned sized (commit₂ seed) (argue seed) (key seed)
        (commit₁ seed) (rel seed) r w y accepted explained)
    lift

/-- **The milestone for the final verifier of the game around an argument with public
rounds.** One opening argument
`argue`, with the commitments, the bound `sized`, the key, the codec and the codes of both
games fixed, for which all of the following hold.

* The argument is complete along the honest commitments, at every seed
  (`CommitProtocol.ArgueComplete`).
* At every seed the final verifier accepts some proof string for a statement that has a
  valid run of the application.
* One machine that `attack` admits prints, at every 32-byte seed and on every tape, a proof
  string that the final verifier accepts for a statement with a valid run (`FinalHonest`).
  So the class `attack` holds one machine that prints an accepted honest proof. The classes
  of the two games are other classes, and their honest families are the two premises
  below.
* The codes of the table game read every prover within the bounds of the final verifier,
  at every seed (`Restorer.Codes.Faithful` at `FinalWithin`).
* One machine within `attackT` prints, at the codes of the table game, a family that the
  table game accepts with probability 1 on a claim with a valid run (`TableGameHonest`).
* One machine within `attackC` prints, at the codes of the committed game, a family with at
  most `n` restorations that the committed verifier accepts with probability 1 with a view
  whose statement has a valid run (`DirectCloseCommittedHonest`).
* The four statements of `Argued.direct_close_final_composition` hold: the bound on the table game,
  the opening assumption with a second commitment, the Fiat-Shamir step and the lift. The
  lift is asked at the map of the two trees (`direct_close_aligned_lift`), which gives the
  lift of the composition (`explained_path_lift_of_direct_close_aligned`).
* At every seed some claim has no valid run of the application, so the language of the
  final verifier is not every claim.
* The bound of the composition at their numbers, over `stages` stage errors `ε₀`, is at
  most the target error `target`, and `target < 1`.

It is `LaneTwoSlotIVC.DirectCloseFinalMilestone` with the argument a parameter. The theorems
there that a degenerate verifier, profile or code does not meet the milestone are proved for
the first register's argument and are not restated for this proposition. The security level
is `target`, which the user of the proposition states.

The proposition is about the parameters it names. It does not say that the opening argument
is succinct or that the commitments hide or bind. Of the codes `codes` of the committed game
it asks only that their class within `attackC` hold an honest family: the Fiat-Shamir step
and the lift are statements at those codes, and a class that is small at them makes the
first stronger and the second weaker. -/
def DirectCloseFinalMilestone (n m tree stages : ℕ)
    (slack fserr εopen δsetup lifterr ε₀ : ℝ) (ε : ℕ → ℝ) (target : ℝ) : Prop :=
  (∀ seed, (finalProtocol A sized commit₁ commit₂ argue seed).protocol.ArgueComplete (key seed)
    () ()) ∧
  (∀ seed, ∃ (proof : List (ZMod q)) (stmt : Claim (R seed).types Unit),
    directCloseFinalVerify A sized commit₁ commit₂ argue key tag cod seed stmt proof = true ∧
      ¬ (R seed).NoValidRun stmt) ∧
  (∃ (bits : ℕ → ℕ) (Adv : Run bits), attack.Admits bits Adv ∧
    evidenceChance 32 Adv (FinalHonest A sized commit₁ commit₂ argue key tag cod) = 1) ∧
  (∀ seed, (codesT seed).Faithful (FinalWithin A sized seed)) ∧
  TableGameHonest (fun seed => (A seed).game) codesT attackT σ ∧
  DirectCloseCommittedHonest A sized commit₁ commit₂ argue key codes attackC n ∧
  TableGameSound (fun seed => (A seed).game) codesT attackT σ ε ∧
  two_checkpoint_opening_assumption (finalProtocol A sized commit₁ commit₂ argue) key
    (fun _ : Unit => answer σ) rel Solves tree εopen δsetup codes δ strategy ∧
  fiat_shamir_fixed (finalProtocol A sized commit₁ commit₂ argue) key tag cod (answer σ)
    (FinalBad A) codes attack attackC n slack fserr ∧
  direct_close_aligned_lift A sized commit₁ commit₂ argue key codes codesT strategy attackC
    attackT n m lifterr ∧
  (∀ seed, ∃ c : Claim (R seed).types Unit, (R seed).NoValidRun c) ∧
  finalBound slack fserr εopen δsetup (δ attackC n) (ε m) lifterr
    (List.replicate stages ε₀) n ≤ target ∧
  target < 1

variable {A sized commit₁ commit₂ argue key tag cod codes codesT rel Solves strategy δ attack
  attackC attackT}

/-- **What the milestone gives.** With the facts of a setup (`fits`, `hval`, `hlt`,
theorems at the v1 sizes), every machine that `attack` admits prints a proof string
that the final verifier accepts for a statement with no valid run with probability at most
the target error `target`, which is below 1. -/
theorem DirectCloseFinalMilestone.sound {n m tree draws : ℕ}
    {slack fserr εopen δsetup lifterr ε₀ target : ℝ} {ε : ℕ → ℝ}
    (milestone : DirectCloseFinalMilestone A sized commit₁ commit₂ argue key tag cod codes
      codesT rel Solves strategy δ attack attackC attackT n m tree (draws + 3) slack
      fserr εopen δsetup lifterr ε₀ ε target)
    (fits : ∀ seed, (A seed).Fits ε₀ draws)
    (hval : ∀ seed kind, Function.Injective ((R seed).steps kind).val)
    (hlt : ∀ seed kind x, ((R seed).steps kind).val x < Fintype.card (ZMod q))
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : attack.Admits bits Adv) :
    ((evidenceChance 32 Adv (FinalBreak A sized commit₁ commit₂ argue key tag cod) : ℚ) : ℝ) ≤
        target ∧ target < 1 := by
  obtain ⟨-, -, -, -, -, -, table, opening, fs, lift, -, below, small⟩ := milestone
  exact ⟨(direct_close_final_composition A sized commit₁ commit₂ argue key tag cod codes codesT
    rel Solves strategy δ attack attackC attackT table opening fs
    (explained_path_lift_of_direct_close_aligned A sized commit₁ commit₂ argue key codes codesT
      rel strategy attackC attackT lift) fits hval hlt Adv admitted).trans below, small⟩

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued
