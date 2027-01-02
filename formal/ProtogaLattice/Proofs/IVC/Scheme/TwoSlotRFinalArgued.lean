import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseArgued
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalComposition

/-!
# Variant R: the final verifier and the conditional bound, around any argument with public
rounds

Decision records: `paper/decisions/DR-050-final-composition.md`,
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 17.

`Proofs.IVC.Scheme.TwoSlotRFinalComposition` defines the final verifier of the direct close
and bounds its breaks, for the setup's own argument of degree 8. This file has the same
definitions and the same theorems for the game around any argument with public rounds
(`DirectCloseCoin.Argued`). The four statements that the bound takes are the same four, the
bound has the same shape, and nothing about the argument enters beyond the sizes of its
draws (`Argued.Fits`).

The bound on the table game is stated for any family of games with the result of the game
with drawn positions (`TableGameSound`), so that one proposition names it for the first game
and for a register's game.

* `TableGameSound`, `TableGameHonest`, `directCloseCompressedSound_iff`,
  `directCloseCompressedHonest_iff`, `tableGameSound_one`: **the bound on a table game and
  the honest family of its class**, which at the game of a setup are
  `DirectCloseCompressedSound` and `DirectCloseCompressedHonest`.
* `Argued.finalProtocol`, `Argued.FinalBad`, `Argued.directCloseFinalVerify`,
  `Argued.FinalBreak`, `Argued.finalBreak_iff`: the committed protocol of each seed's
  argument, **its final verifier** and the event of the bound.
* `Argued.direct_close_final_composition`: **the conditional end-to-end bound.**
* `Argued.direct_close_final_composition_trivial`: the four statements hold together at
  errors 1 where each class holds a family, and the bound is then at least 1.
* `Argued.direct_close_final_complete`: **completeness.**
-/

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

section TableGame

variable (g : ∀ seed, Game (Option ((R seed).CoinTranscript (Ds seed) E))) {α : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (g seed) α)
  (attackCost : MachineProfile)

/-- **The bound of a table game, over a sampled seed and a bounded machine.** It is
`DirectCloseCompressedSound` for any family `g` of games with the result of the game with
drawn positions: for every family of state-restoration provers of the seed's game that one
machine within `attackCost` prints at the codes `codes`, with at most `n` restorations, the
mean over the seed and the tape of the probability, over the game's coins on `σ`, that the
game accepts a transcript whose claim has no valid run of the application is at most `ε n`. -/
def TableGameSound (σ : Perm (Block (ZMod q) rt cp)) (ε : ℕ → ℝ) : Prop :=
  ∀ (tape : ℕ)
    (prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (g seed) α)
    (n : ℕ), Restorer.Prints attackCost tape codes prover →
    (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) →
      seedMean tape (fun z r =>
        prob (answer σ) ((prover (List.ofFn z) r).erase [])
          (fun _ y => ∃ T, y.2 = some (some T) ∧
            (R (List.ofFn z)).NoValidRun T.close.claim.statement)) ≤ ε n

/-- **The class of a table game holds an honest family**, as `DirectCloseCompressedHonest`:
one machine within `attackCost` prints, at the codes `codes`, a family of provers with at
most `n` restorations that, at every seed and tape, the seed's game accepts with probability
1 on a transcript whose claim has a valid run of the application. -/
def TableGameHonest (σ : Perm (Block (ZMod q) rt cp)) : Prop :=
  ∃ (tape : ℕ)
    (prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (g seed) α)
    (n : ℕ), Restorer.Prints attackCost tape codes prover ∧
    (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) ∧
    ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      prob (answer σ) ((prover (List.ofFn z) r).erase [])
        (fun _ y => ∃ T, y.2 = some (some T) ∧
          ¬ (R (List.ofFn z)).NoValidRun T.close.claim.statement) = 1

omit [DecidableEq K] [Field E] [Fintype E] [DecidableEq E] [Algebra E K] in
/-- **The bound holds at `ε = 1`**: the event's probability is at most one. -/
theorem tableGameSound_one : TableGameSound g codes attackCost σ fun _ => 1 :=
  fun tape _ _ _ _ =>
    (seedMean_mono fun _ _ => Interaction.prob_le_one _ _ _).trans (seedMean_const tape 1).le

end TableGame

/-- **The bound on the first game is the bound on its table game.** -/
theorem directCloseCompressedSound_iff
    (S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E) {α : Type}
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (S seed).game α)
    (attackCost : MachineProfile) (ε : ℕ → ℝ) :
    DirectCloseCompressedSound S codes attackCost ε ↔
      TableGameSound (fun seed => (S seed).game) codes attackCost σ ε :=
  Iff.rfl

/-- **The honest family of the first game's class is that of its table game.** -/
theorem directCloseCompressedHonest_iff
    (S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E) {α : Type}
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (S seed).game α)
    (attackCost : MachineProfile) :
    DirectCloseCompressedHonest S codes attackCost ↔
      TableGameHonest (fun seed => (S seed).game) codes attackCost σ :=
  Iff.rfl

namespace Argued

variable {Paths : ∀ seed, (∀ kind, Fin (Ds seed kind).queries → Fin ν → Bool) →
    (R seed).CloseTranscript (Ds seed) E → Prop}
  {S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E (Paths seed)}
  (A : ∀ seed, (S seed).Argued) (sized : Shown → Prop)
  {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (commit₁ : ∀ seed, Key → Option (S seed).First → Com₁)
  (commit₂ : ∀ seed, Key → Option (S seed).Main → Com₂)
  (argue : ∀ seed, Key → Com₁ → Com₂ → (A seed).FineView → Game Bool)

/-- **The committed protocol of each seed's argument**: `Argued.fine` with the bound
`sized` on the shown value and the seed's commitments and opening argument. -/
noncomputable abbrev finalProtocol (seed : List UInt8) :
    Committed Key (A seed).FineView ((R seed).CoinTranscript (Ds seed) E) :=
  (A seed).fine sized (commit₁ seed) (commit₂ seed) (argue seed)

/-- **The statement of a view has no valid run of the application** of its step count less
the schedule's rest steps, from its `z_0` to its `z_n` (`VariantR.NoValidRun`). -/
def FinalBad (seed : List UInt8) (v : (A seed).FineView) : Prop :=
  ∃ c, DirectCloseCoin.Argued.FineView.statement (A seed) v = some c ∧ (R seed).NoValidRun c

variable (key : List UInt8 → Key) (tag : List UInt8 → Fin cp → ZMod q)
  (cod : ∀ seed, Codec (ZMod q) ((finalProtocol A sized commit₁ commit₂ argue seed).real (key seed)))

/-- **The final verifier of the game around the argument.** From the seed, a statement and a proof
string to a verdict: it accepts when the compiled verifier of the seed's committed game, on
the permutation `σ`, reads the string as a transcript whose opening argument accepts and
whose view holds the statement. The opening argument is the parameter `argue`. -/
noncomputable def directCloseFinalVerify (seed : List UInt8) (stmt : Claim (R seed).types Unit)
    (proof : List (ZMod q)) : Bool :=
  finalVerify (finalProtocol A sized commit₁ commit₂ argue) key tag cod (answer σ)
    (fun seed v => DirectCloseCoin.Argued.FineView.statement (A seed) v) seed (some stmt) proof

/-- **A machine's output is a proof string that the final verifier accepts for a statement
with no valid run of the application.** The output is read as the bits of the 8-byte words
of a list of field elements. -/
def FinalBreak (seed : List UInt8) (output : List Bool) : Prop :=
  ∃ (proof : List (Fin q)) (stmt : Claim (R seed).types Unit),
    output = seedBits (Exec.Duplex.bytesOfElems proof) ∧
    directCloseFinalVerify A sized commit₁ commit₂ argue key tag cod seed stmt
      (proof.map fun x => ((x : ℕ) : ZMod q)) = true ∧
    (R seed).NoValidRun stmt

theorem finalBreak_iff (seed : List UInt8) (output : List Bool) :
    FinalBreak A sized commit₁ commit₂ argue key tag cod seed output ↔
      FinalForged (finalProtocol A sized commit₁ commit₂ argue) key tag cod (answer σ) (FinalBad A)
        seed output := by
  constructor
  · rintro ⟨proof, stmt, printed, verified, bad⟩
    obtain ⟨v, result, statement⟩ := (finalVerify_eq_true_iff _ _ _ _ _ _ _ _ _).mp verified
    exact ⟨proof, printed, v, result, stmt, statement, bad⟩
  · rintro ⟨proof, printed, v, result, stmt, statement, bad⟩
    exact ⟨proof, stmt, printed,
      (finalVerify_eq_true_iff _ _ _ _ _ _ _ _ _).mpr ⟨v, result, statement⟩, bad⟩

variable {α α' Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    ((finalProtocol A sized commit₁ commit₂ argue seed).real (key seed)) α)
  (codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (A seed).game α')
  (rel : ∀ seed, (finalProtocol A sized commit₁ commit₂ argue seed).protocol.Relaxation)
  (Solves : Key → Sol → Prop)
  (strategy : PathExtractor (finalProtocol A sized commit₁ commit₂ argue) key α Sol)
  (δ : MachineProfile → ℕ → ℝ) (attack attackC attackT : MachineProfile)

/-- **The conditional end-to-end bound for the final verifier of the game around any
argument with public rounds.** It is `direct_close_final_composition` with the argument a
parameter: at `DirectCloseCoin.own` it is that theorem, and at `Solved.argued` it is the
bound for the game of a register of degree 4.

Fixed before the adversary: the instances, the schemes, the deciders, the setups and the
arguments that a seed keys, on the one permutation `σ` (at v1, Poseidon2), which is never sampled; the keys,
the commitments, the opening argument, the tags and the codecs; the codes of both games; the
relaxed openings, the predicate of a solution for a key and the rewinding strategy; three
profiles and every number.

The four statements it takes, none of them proved:

* `table`: the bound `ε` on the game around the argument for bounded machines
  (`TableGameSound`).
* `opening`: the opening assumption with a second commitment after the first coins
  (`two_checkpoint_opening_assumption`) at the named strategy. It extends a published
  theorem and is not that theorem.
* `fs`: the Fiat-Shamir step of the committed game at the fixed permutation
  (`fiat_shamir_fixed`). A heuristic.
* `lift`: the lift from the committed games to the table games (`explained_path_lift`). An
  unfinished proof, and not an assumption about a primitive.

The premises `fits`, `hval` and `hlt` are facts of a setup and its argument; at the v1 sizes
they are theorems.

What the four statements are worth together. Each is false at a degenerate value of its own
parameters (`fiat_shamir_fixed_false_of_slack`, `explained_path_lift_false_of_neg`,
`explained_path_lift_false_of_unread`,
`two_checkpoint_opening_assumption_false_of_unexplained`). They hold together at errors 1
(`Argued.direct_close_final_composition_trivial`). For a verifier that accepts an honest
proof no instance in which they hold together with a bound below 1 is proved.

The conclusion: for every machine `Adv` that `attack` admits, the probability, over a
uniform 32-byte seed and the machine's tape, that `Adv` prints a proof string that the final
verifier accepts for a statement with no valid run of the application, of the statement's
step count less the schedule's rest steps, from its `z_0` to its `z_n` (`FinalBreak`) is at
most

`slack · ((n + 1) · (εopen + stages · ε₀) + δsetup + δ attackC n + ε m + lifterr) + fserr`,

with `stages = draws + 3` (`finalBound`), where `draws` bounds the draws of a path of the
argument's rounds: the three are the positions, the consistency point and the batching
challenge. Here `n` bounds the restorations of the
committed game's provers and `m` those of the table game's; neither is the statement's step
count, and neither bounds the queries of a prover to the permutation. `ε₀` is the size of a
draw.

No collision assumption on the fixed sponges is a premise: on this route `table` is a bound
for bounded machines on the fixed permutation and already answers for them. -/
theorem direct_close_final_composition {n m tree draws : ℕ}
    {slack fserr εopen δsetup lifterr ε₀ : ℝ} {ε : ℕ → ℝ}
    (table : TableGameSound (fun seed => (A seed).game) codesT attackT σ ε)
    (opening : two_checkpoint_opening_assumption (finalProtocol A sized commit₁ commit₂ argue) key
      (fun _ : Unit => answer σ) rel Solves tree εopen δsetup codes δ strategy)
    (fs : fiat_shamir_fixed (finalProtocol A sized commit₁ commit₂ argue) key tag cod (answer σ)
      (FinalBad A) codes attack attackC n slack fserr)
    (lift : explained_path_lift (finalProtocol A sized commit₁ commit₂ argue) key
      (fun _ : Unit => answer σ) rel strategy (fun seed => (A seed).game)
      (fun seed T => (R seed).NoValidRun T.close.claim.statement) codes codesT attackC attackT
      n m lifterr)
    (fits : ∀ seed, (A seed).Fits ε₀ draws)
    (hval : ∀ seed kind, Function.Injective ((R seed).steps kind).val)
    (hlt : ∀ seed kind x, ((R seed).steps kind).val x < Fintype.card (ZMod q))
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : attack.Admits bits Adv) :
    ((evidenceChance 32 Adv (FinalBreak A sized commit₁ commit₂ argue key tag cod) : ℚ) : ℝ) ≤
      finalBound slack fserr εopen δsetup (δ attackC n) (ε m) lifterr
        (List.replicate (draws + 3) ε₀) n := by
  have event : FinalBreak A sized commit₁ commit₂ argue key tag cod =
      FinalForged (finalProtocol A sized commit₁ commit₂ argue) key tag cod (answer σ) (FinalBad A) :=
    funext fun seed => funext fun output =>
      propext (finalBreak_iff A sized commit₁ commit₂ argue key tag cod seed output)
  rw [event]
  refine final_composition fs opening
    (fun e inside => (List.eq_of_mem_replicate inside).symm ▸ (fits []).shell.nonneg)
    (fun seed => (A seed).fine_inShapeAt _ _ _ _)
    (fun seed x first => (A seed).fine_stageCostLe _ _ _ _ (fits seed) (hval seed) (hlt seed)
      x first)
    lift (fun tape prover prints atMost => table tape prover m prints atMost) ?_ Adv admitted
  rintro seed z y explained ⟨c, statement, bad⟩
  rw [(A seed).fine_explained_statement _ _ _ _ (rel seed) (key seed) z y explained] at statement
  obtain rfl := Option.some.inj statement
  exact bad

/-- **The four statements hold together at errors 1, and the bound is then at least 1.**
Where one machine within `attackC` prints a family of provers of the committed games with at
most `n` restorations, and one within `attackT` prints a family of provers of the table
games with at most `m`: the bound on the table game holds at 1, the opening assumption holds
at a setup's loss 1 of the strategy that returns nothing, the Fiat-Shamir step holds at the
error 1, and the lift holds at the error 1. So the premises of
`Argued.direct_close_final_composition` are not contradictory. Its bound at those numbers is at
least 1 and says nothing. -/
theorem direct_close_final_composition_trivial {n m tree : ℕ} {tape tape' : ℕ}
    (prover : CommittedProvers (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (finalProtocol A sized commit₁ commit₂ argue) key α tape)
    (prints : Restorer.Prints
      (g := fun seed => (finalProtocol A sized commit₁ commit₂ argue seed).real (key seed)) attackC
      tape codes prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool), (prover (List.ofFn z) b).AtMost n)
    (lifted : ∀ seed, (Fin tape' → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (A seed).game α')
    (printsT : Restorer.Prints (g := fun seed => (A seed).game) attackT tape' codesT lifted)
    (atMostT : ∀ (z : Fin 32 → UInt8) (b : Fin tape' → Bool),
      (lifted (List.ofFn z) b).AtMost m) :
    TableGameSound (fun seed => (A seed).game) codesT attackT σ (fun _ => 1) ∧
      two_checkpoint_opening_assumption (finalProtocol A sized commit₁ commit₂ argue) key
        (fun _ : Unit => answer σ) rel Solves tree 0 1 codes (fun _ _ => 0)
        (PathExtractor.silent (finalProtocol A sized commit₁ commit₂ argue) key α Sol) ∧
      fiat_shamir_fixed (finalProtocol A sized commit₁ commit₂ argue) key tag cod (answer σ)
        (FinalBad A) codes attack attackC n 1 1 ∧
      explained_path_lift (finalProtocol A sized commit₁ commit₂ argue) key
        (fun _ : Unit => answer σ) rel
        (PathExtractor.silent (finalProtocol A sized commit₁ commit₂ argue) key α Sol)
        (fun seed => (A seed).game)
        (fun seed T => (R seed).NoValidRun T.close.claim.statement) codes codesT attackC attackT
        n m 1 ∧
      ∀ (es : List ℝ), (∀ e ∈ es, 0 ≤ e) → 1 ≤ finalBound 1 1 0 1 0 1 1 es n :=
  ⟨tableGameSound_one (σ := σ) (fun seed => (A seed).game) codesT attackT,
    two_checkpoint_opening_assumption_one _ key _ rel Solves tree codes le_rfl le_rfl
      fun _ _ => le_rfl,
    fiat_shamir_fixed_one prover prints atMost le_rfl,
    explained_path_lift_one prover prints atMost lifted printsT atMostT,
    fun es nonneg => by
      have sum := List.sum_nonneg nonneg
      have steps : (0 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := Nat.cast_nonneg _
      unfold finalBound
      nlinarith [mul_nonneg steps sum]⟩

/-- **Completeness of the final verifier.** At a seed, if the game around the argument
can be won with an accepted transcript in `Good`, every transcript in `Good` has its step
count below `q` and its shown value within `sized` (`within`), and the opening argument is
complete (`CommitProtocol.ArgueComplete`), then the final verifier accepts some proof string for the
statement of a transcript in `Good`. The proof string is the honest prover's of the compiled
committed game. -/
theorem direct_close_final_complete (seed : List UInt8)
    (Good : (R seed).CoinTranscript (Ds seed) E → Prop)
    (within : ∀ f x point m batch,
      Good ⟨(S seed).transcript f point m batch, x, (S seed).word f⟩ →
        ((S seed).opening f).seen.Sized ∧ sized ((S seed).shown f m))
    (ensure : CanEnsure (A seed).game fun res => ∃ T, res = some T ∧ Good T)
    (complete : (finalProtocol A sized commit₁ commit₂ argue seed).protocol.ArgueComplete (key seed)
      () ()) :
    ∃ proof T, directCloseFinalVerify A sized commit₁ commit₂ argue key tag cod seed
      T.close.claim.statement proof = true ∧ Good T := by
  obtain ⟨proof, v, result, T, statement, good⟩ := (A seed).fine_final_complete sized
    (commit₁ seed) (commit₂ seed) (argue seed) (key seed) (tag seed) (cod seed) (answer σ) Good
    within ensure complete
  exact ⟨proof, T, (finalVerify_eq_true_iff _ _ _ _ _ _ _ _ _).mpr ⟨v, result, statement⟩, good⟩

end Argued

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
