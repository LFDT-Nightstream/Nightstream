import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalRejecting
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinSized
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalAligned
import ProtogaLattice.Proofs.Compression.Game.FaithfulCodes
import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.ClassLimits

/-!
# Variant R: the milestone for the final verifier of the direct close

Decision record: `paper/decisions/DR-050-final-composition.md`.

A bound below 1 for `direct_close_final_composition` is reached by a verifier that accepts
nothing (`direct_close_rejectAll_statements_closed`). The milestone is therefore a statement
about one opening argument, with the commitments, the bound `sized` and the codes of both
games fixed: the argument is complete, the final verifier accepts a proof for a statement
with a valid run at every seed, one machine that `attack` admits prints such a proof, the
codes of the table game read every prover within the bounds of the final verifier, the
class of each game's provers holds an honest family, the four statements hold, with the
lift at the map of the two trees, some claim has no valid run, and their bound is at most a
target error that the statement names, below 1.

What each premise beside the four statements excludes.

* Acceptance excludes a degenerate `sized` and a degenerate opening argument: at
  `sized := fun _ => False` and for the argument that rejects everything the final verifier
  accepts nothing.
* The printed honest proof excludes a class `attack` too small to run the scheme. At a
  profile with no control the Fiat-Shamir step holds outright
  (`fiat_shamir_fixed_of_no_control`), and an earlier form of the milestone followed there
  with no Fiat-Shamir content.
* `Restorer.Codes.Faithful` asks that the decoder of the table game's codes reads every
  move within the bounds. It constrains the decoder alone. Codes that read no final move at a path to an accepted transcript with no valid run make the
  bound on the table game hold at 0 with no property of the game
  (`direct_close_table_zero_of_cleanCodes`), and they pass every premise about acceptance.
  They are not faithful where such a path exists within the bounds
  (`not_faithful_cleanCodes`), and where none exists they are the codes they were cut from
  (`cleanCodes_eq`). Codes that read a breaking move from a string with a key alone are
  faithful, and the bound on the table game at them is a bound on printing the key
  (`keyedCodes_faithful`, `keyed_table_zero`, in `TwoSlotRFinalKeyed`). So this proposition
  is a statement about the game only at codes that are named, and at the v1 sizes
  `V1FinalMilestone` fixes them to the canonical codes.
* The honest family excludes the one code that reads a single move
  (`not_milestone_of_onlyName`). It excludes no other code.

At the v1 sizes the codes of the table game are the canonical `v1Codes`, which are faithful.

* `FinalGood`, `FinalHonest`, `finalHonest_iff`, `direct_close_honest_printer_exists`: a
  machine's output is an accepted proof of a statement with a valid run, and some profile
  admits a machine that prints one at every seed.
* `FinalWithin`: the positions of the table game within the bounds of the final verifier.
* `DirectCloseCommittedHonest`: the class of the committed game holds an accepted honest
  family.
* `direct_close_aligned_lift`, `explained_path_lift_of_direct_close_aligned`: **the lift at
  the map of the two trees**, which gives the lift of the composition. The milestone asks it
  there, because at maps that keep nothing its open part is free (`aligned_path_lift_cut`).
* `DirectCloseFinalMilestone`: **the milestone, as a proposition.**
* `DirectCloseFinalMilestone.sound`: what it gives: every machine within `attack` breaks the
  final verifier with probability at most the target error.
* `not_milestone_of_rejecting`, `not_milestone_rejectAll`, `not_milestone_of_sized`,
  `not_milestone_of_onlyName`, `not_milestone_of_no_control`, `not_milestone_of_cleanCodes`:
  **the degenerate parameters do not meet it.**
-/

namespace ProtogaLattice.Compression

open Finset ProtogaLattice.RoK ProtogaLattice.Protocols.IVC
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame ProtogaLattice.Compression.Game

variable {Key α : Type} {V A : List UInt8 → Type} {q r c : ℕ}
  {S : ∀ seed, Committed Key (V seed) (A seed)} {key : List UInt8 → Key}
  {tag : List UInt8 → Fin c → ZMod q} {cod : ∀ seed, Codec (ZMod q) ((S seed).real (key seed))}
  {O : PermQuery (Block (ZMod q) r c) → Block (ZMod q) r c} {Bad : ∀ seed, V seed → Prop}
  {codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c)
    ((S seed).real (key seed)) α}

/-- **The Fiat-Shamir step holds outright where `attack` has no control**, at the factor 1
and the error 0, for every committed game, codes, class profile and number of restorations:
the profile admits no machine. A statement that takes the step as a premise is therefore
empty at such a profile unless it also asks for a machine that `attack` admits. -/
theorem fiat_shamir_fixed_of_no_control (tape time : Polynomial ℕ) (attackC : MachineProfile)
    (n : ℕ) :
    fiat_shamir_fixed S key tag cod O Bad codes ⟨0, tape, time⟩ attackC n 1 0 :=
  ⟨le_rfl, le_rfl, fun bits Adv admitted =>
    absurd admitted (MachineProfile.not_admits_of_no_control tape time bits Adv)⟩

end ProtogaLattice.Compression

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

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
  (S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E) (sized : Shown → Prop)
  {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (commit₁ : ∀ seed, Key → Option (S seed).First → Com₁)
  (commit₂ : ∀ seed, Key → Option (S seed).Main → Com₂)
  (argue : ∀ seed, Key → Com₁ → Com₂ → (S seed).FineView → Game Bool)
  (key : List UInt8 → Key) (tag : List UInt8 → Fin cp → ZMod q)
  (cod : ∀ seed, Codec (ZMod q) ((finalProtocol S sized commit₁ commit₂ argue seed).real (key seed)))
  {α α' Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    ((finalProtocol S sized commit₁ commit₂ argue seed).real (key seed)) α)
  (codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (S seed).game α')
  (rel : ∀ seed, (finalProtocol S sized commit₁ commit₂ argue seed).protocol.Relaxation)
  (Solves : Key → Sol → Prop)
  (strategy : PathExtractor (finalProtocol S sized commit₁ commit₂ argue) key α Sol)
  (δ : MachineProfile → ℕ → ℝ) (attack attackC attackT : MachineProfile)

/-- **The statement of a view has a valid run of the application.** -/
def FinalGood (seed : List UInt8) (v : (S seed).FineView) : Prop :=
  ∃ c, DirectCloseCoin.FineView.statement (S seed) v = some c ∧ ¬ (R seed).NoValidRun c

/-- **A machine's output is a proof string that the final verifier accepts for a statement
with a valid run of the application.** The output is read as `FinalBreak` reads it. -/
def FinalHonest (seed : List UInt8) (output : List Bool) : Prop :=
  ∃ (proof : List (Fin q)) (stmt : Claim (R seed).types Unit),
    output = seedBits (Exec.Duplex.bytesOfElems proof) ∧
    directCloseFinalVerify S sized commit₁ commit₂ argue key tag cod seed stmt
      (proof.map fun x => ((x : ℕ) : ZMod q)) = true ∧
    ¬ (R seed).NoValidRun stmt

theorem finalHonest_iff (seed : List UInt8) (output : List Bool) :
    FinalHonest S sized commit₁ commit₂ argue key tag cod seed output ↔
      FinalForged (finalProtocol S sized commit₁ commit₂ argue) key tag cod (answer σ)
        (FinalGood S) seed output := by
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
      directCloseFinalVerify S sized commit₁ commit₂ argue key tag cod seed stmt proof = true ∧
        ¬ (R seed).NoValidRun stmt) :
    ∃ (attack : MachineProfile) (Adv : Run fun _ => 0), attack.Admits (fun _ => 0) Adv ∧
      evidenceChance 32 Adv (FinalHonest S sized commit₁ commit₂ argue key tag cod) = 1 := by
  have event : FinalHonest S sized commit₁ commit₂ argue key tag cod =
      FinalForged (finalProtocol S sized commit₁ commit₂ argue) key tag cod (answer σ)
        (FinalGood S) :=
    funext fun seed => funext fun output =>
      propext (finalHonest_iff S sized commit₁ commit₂ argue key tag cod seed output)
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
def FinalWithin (seed : List UInt8) : Pos (S seed).game → Prop :=
  (S seed).PosOn (fun f => ((S seed).opening f).seen.Sized)
    fun f m => sized ((S seed).shown f m)

/-- **The class of the committed game holds an honest family.** One machine within
`attackC` prints, at the codes `codes`, a family of provers of the committed games with at
most `n` restorations that the committed verifier accepts with probability 1 with a view
whose statement has a valid run (`FinalGood`), at the fixed permutation. -/
def DirectCloseCommittedHonest (n : ℕ) : Prop :=
  ∃ (tape : ℕ) (prover : CommittedProvers (PermQuery (Block (ZMod q) rt cp))
      (Block (ZMod q) rt cp) (finalProtocol S sized commit₁ commit₂ argue) key α tape),
    Restorer.Prints
      (g := fun seed => (finalProtocol S sized commit₁ commit₂ argue seed).real (key seed))
      attackC tape codes prover ∧
    (∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool), (prover (List.ofFn z) b).AtMost n) ∧
    acceptedShare (finalProtocol S sized commit₁ commit₂ argue) key (fun _ : Unit => answer σ)
      prover (FinalGood S) = 1

/-- **The lift of the direct close, at the map of its two trees.** It is `aligned_path_lift`
with the maps fixed to `DirectCloseCoin.fineEmb`, the map of the committed game of the fine
protocol into the table game along tables. `aligned_path_lift` takes the maps as a
parameter and holds for free at maps that keep nothing (`aligned_path_lift_cut`); here they
are no parameter. -/
def direct_close_aligned_lift (n m : ℕ) (lifterr : ℝ) : Prop :=
  aligned_path_lift (finalProtocol S sized commit₁ commit₂ argue) key
    (fun _ : Unit => answer σ) strategy (fun seed => (S seed).game)
    (fun seed w => (S seed).fineEmb sized (commit₂ seed) (argue seed) (key seed)
      (commit₁ seed) w)
    (fun seed T => (R seed).NoValidRun T.close.claim.statement) codes codesT attackC attackT
    n m lifterr

/-- **The lift of the composition from the lift at the map of the trees**, for every
relaxation: the map keeps every accepted and explained path
(`DirectCloseCoin.fine_explained_aligned`). -/
theorem explained_path_lift_of_direct_close_aligned {n m : ℕ} {lifterr : ℝ}
    (lift : direct_close_aligned_lift S sized commit₁ commit₂ argue key codes codesT strategy
      attackC attackT n m lifterr) :
    explained_path_lift (finalProtocol S sized commit₁ commit₂ argue) key
      (fun _ : Unit => answer σ) rel strategy (fun seed => (S seed).game)
      (fun seed T => (R seed).NoValidRun T.close.claim.statement) codes codesT attackC attackT
      n m lifterr :=
  explained_path_lift_of_aligned
    (fun seed r w y accepted explained =>
      (S seed).fine_explained_aligned sized (commit₂ seed) (argue seed) (key seed)
        (commit₁ seed) (rel seed) r w y accepted explained)
    lift

/-- **The milestone for the final verifier of the direct close.** One opening argument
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
  table game accepts with probability 1 on a claim with a valid run
  (`DirectCloseCompressedHonest`).
* One machine within `attackC` prints, at the codes of the committed game, a family with at
  most `n` restorations that the committed verifier accepts with probability 1 with a view
  whose statement has a valid run (`DirectCloseCommittedHonest`).
* The four statements of `direct_close_final_composition` hold: the bound on the table game,
  the opening assumption with a second commitment, the Fiat-Shamir step and the lift. The
  lift is asked at the map of the two trees (`direct_close_aligned_lift`), which gives the
  lift of the composition (`explained_path_lift_of_direct_close_aligned`).
* At every seed some claim has no valid run of the application, so the language of the
  final verifier is not every claim.
* The bound of the composition at their numbers, over `stages` stage errors `ε₀`, is at
  most the target error `target`, and `target < 1`.

A verifier that accepts nothing has the last two and not the second
(`not_milestone_of_rejecting`). A profile `attack` with no control has the Fiat-Shamir step
for free and not the third (`not_milestone_of_no_control`). Codes of the table game cut down
to make its bound hold at 0 have every premise about acceptance and not the fourth
(`not_milestone_of_cleanCodes`).

A setup in which every claim has a valid run has the four statements at errors 0 and not
the conjunct on claims (`not_milestone_of_valid`).

The security level is `target`, which the user of the proposition states. The proposition
at a target holds at every larger target below 1 (`milestone_target_mono`), so it says
nothing below the target it is stated at, and a milestone at `target = 1 - 2^(-100)` is a
milestone with no security level worth the name.

The proposition is about the parameters it names. It does not say that the opening argument
is succinct or that the commitments hide or bind. Of the codes `codes` of the committed game
it asks only that their class within `attackC` hold an honest family: the Fiat-Shamir step
and the lift are statements at those codes, and a class that is small at them makes the
first stronger and the second weaker. -/
def DirectCloseFinalMilestone (n m tree stages : ℕ)
    (slack fserr εopen δsetup lifterr ε₀ : ℝ) (ε : ℕ → ℝ) (target : ℝ) : Prop :=
  (∀ seed, (finalProtocol S sized commit₁ commit₂ argue seed).protocol.ArgueComplete (key seed)
    () ()) ∧
  (∀ seed, ∃ (proof : List (ZMod q)) (stmt : Claim (R seed).types Unit),
    directCloseFinalVerify S sized commit₁ commit₂ argue key tag cod seed stmt proof = true ∧
      ¬ (R seed).NoValidRun stmt) ∧
  (∃ (bits : ℕ → ℕ) (Adv : Run bits), attack.Admits bits Adv ∧
    evidenceChance 32 Adv (FinalHonest S sized commit₁ commit₂ argue key tag cod) = 1) ∧
  (∀ seed, (codesT seed).Faithful (FinalWithin S sized seed)) ∧
  DirectCloseCompressedHonest S codesT attackT ∧
  DirectCloseCommittedHonest S sized commit₁ commit₂ argue key codes attackC n ∧
  DirectCloseCompressedSound S codesT attackT ε ∧
  two_checkpoint_opening_assumption (finalProtocol S sized commit₁ commit₂ argue) key
    (fun _ : Unit => answer σ) rel Solves tree εopen δsetup codes δ strategy ∧
  fiat_shamir_fixed (finalProtocol S sized commit₁ commit₂ argue) key tag cod (answer σ)
    (FinalBad S) codes attack attackC n slack fserr ∧
  direct_close_aligned_lift S sized commit₁ commit₂ argue key codes codesT strategy attackC
    attackT n m lifterr ∧
  (∀ seed, ∃ c : Claim (R seed).types Unit, (R seed).NoValidRun c) ∧
  finalBound slack fserr εopen δsetup (δ attackC n) (ε m) lifterr
    (List.replicate stages ε₀) n ≤ target ∧
  target < 1

variable {S sized commit₁ commit₂ argue key tag cod codes codesT rel Solves strategy δ attack
  attackC attackT}

/-- **What the milestone gives.** With the facts of a setup (`fits`, `hval`, `hlt`, `bound`,
`vars`, theorems at the v1 sizes), every machine that `attack` admits prints a proof string
that the final verifier accepts for a statement with no valid run with probability at most
the target error `target`, which is below 1. -/
theorem DirectCloseFinalMilestone.sound {n m tree rounds wVars : ℕ}
    {slack fserr εopen δsetup lifterr ε₀ target : ℝ} {ε : ℕ → ℝ}
    (milestone : DirectCloseFinalMilestone S sized commit₁ commit₂ argue key tag cod codes
      codesT rel Solves strategy δ attack attackC attackT n m tree (rounds + wVars + 10) slack
      fserr εopen δsetup lifterr ε₀ ε target)
    (fits : ∀ seed, (S seed).Fits ε₀)
    (hval : ∀ seed kind, Function.Injective ((R seed).steps kind).val)
    (hlt : ∀ seed kind x, ((R seed).steps kind).val x < Fintype.card (ZMod q))
    (bound : ∀ seed V, ((S seed).batch V).n ≤ rounds) (vars : ∀ seed, (S seed).wVars = wVars)
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : attack.Admits bits Adv) :
    ((evidenceChance 32 Adv (FinalBreak S sized commit₁ commit₂ argue key tag cod) : ℚ) : ℝ) ≤
        target ∧ target < 1 := by
  obtain ⟨-, -, -, -, -, -, table, opening, fs, lift, -, below, small⟩ := milestone
  exact ⟨(direct_close_final_composition S sized commit₁ commit₂ argue key tag cod codes codesT
    rel Solves strategy δ attack attackC attackT table opening fs
    (explained_path_lift_of_direct_close_aligned S sized commit₁ commit₂ argue key codes codesT
      rel strategy attackC attackT lift) fits hval hlt bound vars
    Adv admitted).trans below, small⟩

/-- **A profile `attack` with no control does not meet the milestone**, at any numbers: it
admits no machine, so none prints an honest proof. The Fiat-Shamir step holds for it at the
factor 1 and the error 0 (`fiat_shamir_fixed_of_no_control`). -/
theorem not_milestone_of_no_control (tape time : Polynomial ℕ)
    {n m tree stages : ℕ} {slack fserr εopen δsetup lifterr ε₀ target : ℝ} {ε : ℕ → ℝ} :
    ¬ DirectCloseFinalMilestone S sized commit₁ commit₂ argue key tag cod codes codesT rel
      Solves strategy δ ⟨0, tape, time⟩ attackC attackT n m tree stages slack fserr εopen δsetup
      lifterr ε₀ ε target := fun milestone => by
  obtain ⟨bits, Adv, admitted, -⟩ := milestone.2.2.1
  exact MachineProfile.not_admits_of_no_control tape time bits Adv admitted

/-- **A committed game that accepts at no end does not meet the milestone**, at any numbers:
its final verifier accepts no proof string. -/
theorem not_milestone_of_rejecting
    (rejects : Rejecting (finalProtocol S sized commit₁ commit₂ argue) key)
    {n m tree stages : ℕ} {slack fserr εopen δsetup lifterr ε₀ target : ℝ} {ε : ℕ → ℝ} :
    ¬ DirectCloseFinalMilestone S sized commit₁ commit₂ argue key tag cod codes codesT rel
      Solves strategy δ attack attackC attackT n m tree stages slack fserr εopen δsetup lifterr
      ε₀ ε target := fun milestone => by
  obtain ⟨proof, stmt, verified, -⟩ := milestone.2.1 []
  obtain ⟨v, result, -⟩ := (finalVerify_eq_true_iff _ _ _ _ _ _ _ _ _).mp verified
  exact rejects.finalResult tag cod (answer σ) [] proof v result

section Degenerate

variable (S sized commit₁ commit₂ key tag codesT rel Solves δ attack attackC attackT)

/-- **The opening argument that rejects everything does not meet the milestone**, although
all four statements hold for it at errors 0 (`direct_close_rejectAll_statements_closed`). -/
theorem not_milestone_rejectAll
    (cod : ∀ seed, Codec (ZMod q)
      ((finalProtocol S sized commit₁ commit₂ (rejectAll S) seed).real (key seed)))
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      ((finalProtocol S sized commit₁ commit₂ (rejectAll S) seed).real (key seed)) α)
    (rel : ∀ seed, (finalProtocol S sized commit₁ commit₂ (rejectAll S) seed).protocol.Relaxation)
    (strategy : PathExtractor (finalProtocol S sized commit₁ commit₂ (rejectAll S)) key α Sol)
    {n m tree stages : ℕ} {slack fserr εopen δsetup lifterr ε₀ target : ℝ} {ε : ℕ → ℝ} :
    ¬ DirectCloseFinalMilestone S sized commit₁ commit₂ (rejectAll S) key tag cod codes codesT
      rel Solves strategy δ attack attackC attackT n m tree stages slack fserr εopen δsetup
      lifterr ε₀ ε target :=
  not_milestone_of_rejecting (direct_close_rejectAll_rejecting S sized commit₁ commit₂ key)

/-- **No opening argument meets the milestone at the bound that nothing meets.** -/
theorem not_milestone_of_sized
    (argue : ∀ seed, Key → Com₁ → Com₂ → (S seed).FineView → Game Bool)
    (cod : ∀ seed, Codec (ZMod q)
      ((finalProtocol S (fun _ => False) commit₁ commit₂ argue seed).real (key seed)))
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      ((finalProtocol S (fun _ => False) commit₁ commit₂ argue seed).real (key seed)) α)
    (rel : ∀ seed,
      (finalProtocol S (fun _ => False) commit₁ commit₂ argue seed).protocol.Relaxation)
    (strategy : PathExtractor (finalProtocol S (fun _ => False) commit₁ commit₂ argue) key α Sol)
    {n m tree stages : ℕ} {slack fserr εopen δsetup lifterr ε₀ target : ℝ} {ε : ℕ → ℝ} :
    ¬ DirectCloseFinalMilestone S (fun _ => False) commit₁ commit₂ argue key tag cod codes
      codesT rel Solves strategy δ attack attackC attackT n m tree stages slack fserr εopen
      δsetup lifterr ε₀ ε target :=
  not_milestone_of_rejecting (direct_close_rejecting_of_sized S commit₁ commit₂ key argue)

/-- **At codes of the table game that read one move the class holds no honest family**: its
one prover names the path on which the first message is never sent, which the table game
does not accept. -/
theorem not_honest_of_onlyName :
    ¬ DirectCloseCompressedHonest S
      (fun seed => Restorer.Codes.onlyName (α := Unit) (unsent S seed) ()) attackT := by
  rintro ⟨tape, prover, n, prints, -, accepted⟩
  have one := accepted (fun _ => 0) (fun _ => false)
  rw [Restorer.eq_name_of_prints (unsent S) () prints] at one
  refine zero_ne_one (Eq.trans (Eq.symm (prob_zero_of_all _ _ ?_)) one)
  rintro ⟨T, result, -⟩
  cases result

/-- **Codes of the table game that read one move do not meet the milestone**, although the
bound on the table game holds at 0 for them (`direct_close_table_zero_of_onlyName`). -/
theorem not_milestone_of_onlyName
    (argue : ∀ seed, Key → Com₁ → Com₂ → (S seed).FineView → Game Bool)
    (cod : ∀ seed, Codec (ZMod q)
      ((finalProtocol S sized commit₁ commit₂ argue seed).real (key seed)))
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      ((finalProtocol S sized commit₁ commit₂ argue seed).real (key seed)) α)
    (rel : ∀ seed, (finalProtocol S sized commit₁ commit₂ argue seed).protocol.Relaxation)
    (strategy : PathExtractor (finalProtocol S sized commit₁ commit₂ argue) key α Sol)
    {n m tree stages : ℕ} {slack fserr εopen δsetup lifterr ε₀ target : ℝ} {ε : ℕ → ℝ} :
    ¬ DirectCloseFinalMilestone S sized commit₁ commit₂ argue key tag cod codes
      (fun seed => Restorer.Codes.onlyName (α := Unit) (unsent S seed) ()) rel Solves strategy
      δ attack attackC attackT n m tree stages slack fserr εopen δsetup lifterr ε₀ ε target :=
  fun milestone => not_honest_of_onlyName S attackT milestone.2.2.2.2.1

end Degenerate

section Cut

variable (S sized commit₁ commit₂ argue key tag cod codes rel Solves strategy δ attack attackC
  attackT) (codesT)

/-- An accepted transcript whose claim has no valid run. -/
def BadResult (seed : List UInt8) (b : Option ((R seed).CoinTranscript (Ds seed) E)) : Prop :=
  ∃ T, b = some T ∧ (R seed).NoValidRun T.close.claim.statement

/-- **The codes of the table game that read no final move at a path to an accepted
transcript with no valid run**, cut down from any codes. -/
noncomputable def cleanCodes (seed : List UInt8) :
    Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game α' :=
  (codesT seed).clean (BadResult (R := R) (Ds := Ds) (E := E) seed)

/-- **The bound on the table game holds at 0 at the cut codes**, at every profile and every
setup. No property of the game is used: the class at these codes holds no prover that names
a path to an accepted transcript with no valid run. -/
theorem direct_close_table_zero_of_cleanCodes :
    DirectCloseCompressedSound S (cleanCodes S codesT) attackT (fun _ => 0) := by
  intro tape prover n prints atMost
  obtain ⟨-, play, -, reads⟩ := prints
  refine (seedMean_eq fun z t => ?_).le
  refine prob_zero_of_all _ _ ((Restorer.all_erase_of_clean _ _ (fun es m plays =>
    Restorer.Codes.clean_move (reads z t es m plays)) []).mono ?_)
  rintro y none ⟨T, result, bad⟩
  exact none ⟨some T, result, T, rfl, bad⟩

/-- **A family printed at the first codes whose moves are all clean is printed at the cut
codes**, by the same machine within the same profile. So an honest family of the first
codes is one of the cut codes, and the premise `DirectCloseCompressedHonest` does not tell
the two apart. -/
theorem prints_cleanCodes {profile : MachineProfile} {tape : ℕ}
    {prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game α'}
    (prints : Restorer.Prints profile tape codesT prover)
    (clean : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool) es m,
      Restorer.Plays (prover (List.ofFn z) b) es m →
        m.Clean (BadResult (R := R) (Ds := Ds) (E := E) (List.ofFn z))) :
    Restorer.Prints profile tape (cleanCodes S codesT) prover := by
  classical
  obtain ⟨fits, play, admitted, reads⟩ := prints
  refine ⟨fits, play, admitted, fun z b es m plays => ?_⟩
  exact Option.bind_eq_some_iff.mpr
    ⟨m, reads z b es m plays, ite_eq_left (clean z b es m plays)⟩

/-- **Where no path of the table game is walked to an accepted transcript with no valid
run, the cut codes are the codes.** The bound at 0 is then a fact of the game. -/
theorem cleanCodes_eq
    (none : ∀ seed (p : Pos (S seed).game) log T, walk log (S seed).game p = some (some T) →
      ¬ (R seed).NoValidRun T.close.claim.statement) :
    cleanCodes S codesT = codesT :=
  funext fun seed => Restorer.Codes.clean_eq (codesT seed) fun p log _ walked ⟨T, result, bad⟩ =>
    none seed p log T (walked.trans (congrArg some result)) bad

/-- **Where a path within the bounds of the final verifier is walked to an accepted
transcript with no valid run, the cut codes are not faithful.** -/
theorem not_faithful_cleanCodes [Nonempty α'] {seed : List UInt8} {p : Pos (S seed).game}
    (here : FinalWithin S sized seed p) {log : Log (Option ((R seed).CoinTranscript (Ds seed) E))}
    {T : (R seed).CoinTranscript (Ds seed) E} (walked : walk log (S seed).game p = some (some T))
    (bad : (R seed).NoValidRun T.close.claim.statement) :
    ¬ (cleanCodes S codesT seed).Faithful (FinalWithin S sized seed) :=
  Restorer.Codes.not_faithful_clean (codesT seed) (Classical.arbitrary α') here walked
    ⟨T, rfl, bad⟩

/-- **The cut codes do not meet the milestone** where a path within the bounds of the final
verifier is walked to an accepted transcript with no valid run, although the bound on the
table game holds at 0 for them (`direct_close_table_zero_of_cleanCodes`). Where there is no
such path within or beyond the bounds they are the codes they were cut from
(`cleanCodes_eq`). -/
theorem not_milestone_of_cleanCodes [Nonempty α'] {seed : List UInt8} {p : Pos (S seed).game}
    (here : FinalWithin S sized seed p) {log : Log (Option ((R seed).CoinTranscript (Ds seed) E))}
    {T : (R seed).CoinTranscript (Ds seed) E} (walked : walk log (S seed).game p = some (some T))
    (bad : (R seed).NoValidRun T.close.claim.statement)
    {n m tree stages : ℕ} {slack fserr εopen δsetup lifterr ε₀ target : ℝ} {ε : ℕ → ℝ} :
    ¬ DirectCloseFinalMilestone S sized commit₁ commit₂ argue key tag cod codes
      (cleanCodes S codesT) rel Solves strategy δ attack attackC attackT n m tree stages slack
      fserr εopen δsetup lifterr ε₀ ε target :=
  fun milestone => not_faithful_cleanCodes S sized codesT here walked bad (milestone.2.2.2.1 seed)

end Cut

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
