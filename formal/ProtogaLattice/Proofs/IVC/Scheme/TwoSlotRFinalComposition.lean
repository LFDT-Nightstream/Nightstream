import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinFineSound
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseIdealLaneTransfer
import ProtogaLattice.Proofs.Compression.Commit.Composition

/-!
# Variant R: the final verifier of the direct close and the conditional end-to-end bound

Decision record: `paper/decisions/DR-050-final-composition.md`.

The final output of the two-slot scheme is meant to be one proof string: the messages of the
committed direct close, with every challenge read from a sponge. This file defines its
verifier and bounds the probability that a bounded machine makes it accept a statement with
no valid run of the application. The bound is conditional on four named statements, none of
which is proved in general, and one of which is an unfinished proof.

What is a parameter. The key, the commitments of the two tables and the opening argument
`argue` are parameters: no commitment of the two tables and no verifier of an opening
argument is defined in Lean. The codec of the committed game is a parameter with them, since
it encodes the commitments and the moves of `argue`. A codec exists only where every message
of the committed game is of a finite type, so the two clear parts are bounded in their
types: the step count of the first is below `q` (`VariantR.Seen.Sized`, the bound the
scheme's verifier checks), and the shown value of the second is within the parameter
`sized` (at v1, each depth at most the cap).

* `finalProtocol`: the committed protocol of each seed's setup (`DirectCloseCoin.fine`).
* `FinalBad`: the statement of a view has no valid run of the application.
* `directCloseFinalVerify`: **the final verifier**: from the seed, a statement and a proof
  string to a verdict.
* `FinalBreak`, `finalBreak_iff`: **the event of the bound**: a machine's output is a proof
  string that the final verifier accepts for a statement with no valid run.
* `direct_close_final_composition`: **the conditional end-to-end bound.**
* `direct_close_final_composition_trivial`: the four statements hold together at errors 1
  where each class holds a family, and the bound is then at least 1.
* `direct_close_final_complete`: **completeness**: where the table game can be won and the
  opening argument is complete, the final verifier accepts some proof string.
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
  (S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E) (sized : Shown → Prop)
  {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (commit₁ : ∀ seed, Key → Option (S seed).First → Com₁)
  (commit₂ : ∀ seed, Key → Option (S seed).Main → Com₂)
  (argue : ∀ seed, Key → Com₁ → Com₂ → (S seed).FineView → Game Bool)

/-- **The committed protocol of each seed's setup**: `DirectCloseCoin.fine` with the bound
`sized` on the shown value and the seed's commitments and opening argument. -/
noncomputable abbrev finalProtocol (seed : List UInt8) :
    Committed Key (S seed).FineView ((R seed).CoinTranscript (Ds seed) E) :=
  (S seed).fine sized (commit₁ seed) (commit₂ seed) (argue seed)

/-- **The statement of a view has no valid run of the application** of its step count less
the schedule's rest steps, from its `z_0` to its `z_n` (`VariantR.NoValidRun`). -/
def FinalBad (seed : List UInt8) (v : (S seed).FineView) : Prop :=
  ∃ c, DirectCloseCoin.FineView.statement (S seed) v = some c ∧ (R seed).NoValidRun c

variable (key : List UInt8 → Key) (tag : List UInt8 → Fin cp → ZMod q)
  (cod : ∀ seed, Codec (ZMod q) ((finalProtocol S sized commit₁ commit₂ argue seed).real (key seed)))

/-- **The final verifier of the direct close.** From the seed, a statement and a proof
string to a verdict: it accepts when the compiled verifier of the seed's committed game, on
the permutation `σ`, reads the string as a transcript whose opening argument accepts and
whose view holds the statement. The opening argument is the parameter `argue`. -/
noncomputable def directCloseFinalVerify (seed : List UInt8) (stmt : Claim (R seed).types Unit)
    (proof : List (ZMod q)) : Bool :=
  finalVerify (finalProtocol S sized commit₁ commit₂ argue) key tag cod (answer σ)
    (fun seed v => DirectCloseCoin.FineView.statement (S seed) v) seed (some stmt) proof

/-- **A machine's output is a proof string that the final verifier accepts for a statement
with no valid run of the application.** The output is read as the bits of the 8-byte words
of a list of field elements. -/
def FinalBreak (seed : List UInt8) (output : List Bool) : Prop :=
  ∃ (proof : List (Fin q)) (stmt : Claim (R seed).types Unit),
    output = seedBits (Exec.Duplex.bytesOfElems proof) ∧
    directCloseFinalVerify S sized commit₁ commit₂ argue key tag cod seed stmt
      (proof.map fun x => ((x : ℕ) : ZMod q)) = true ∧
    (R seed).NoValidRun stmt

theorem finalBreak_iff (seed : List UInt8) (output : List Bool) :
    FinalBreak S sized commit₁ commit₂ argue key tag cod seed output ↔
      FinalForged (finalProtocol S sized commit₁ commit₂ argue) key tag cod (answer σ) (FinalBad S)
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
    ((finalProtocol S sized commit₁ commit₂ argue seed).real (key seed)) α)
  (codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (S seed).game α')
  (rel : ∀ seed, (finalProtocol S sized commit₁ commit₂ argue seed).protocol.Relaxation)
  (Solves : Key → Sol → Prop)
  (strategy : PathExtractor (finalProtocol S sized commit₁ commit₂ argue) key α Sol)
  (δ : MachineProfile → ℕ → ℝ) (attack attackC attackT : MachineProfile)

/-- **The conditional end-to-end bound for the final verifier of the direct close.**

Fixed before the adversary: the instances, the schemes, the deciders and the setups that a
seed keys, on the one permutation `σ` (at v1, Poseidon2), which is never sampled; the keys,
the commitments, the opening argument, the tags and the codecs; the codes of both games; the
relaxed openings, the predicate of a solution for a key and the rewinding strategy; three
profiles and every number.

The four statements it takes, none of them proved:

* `table`: the bound `ε` on the table game for bounded machines
  (`DirectCloseCompressedSound`).
* `opening`: the opening assumption with a second commitment after the first coins
  (`two_checkpoint_opening_assumption`) at the named strategy. It extends a published
  theorem and is not that theorem.
* `fs`: the Fiat-Shamir step of the committed game at the fixed permutation
  (`fiat_shamir_fixed`). A heuristic.
* `lift`: the lift from the committed games to the table games (`explained_path_lift`). An
  unfinished proof, and not an assumption about a primitive.

The premises `fits`, `hval`, `hlt`, `bound` and `vars` are facts of a setup; at the v1 sizes
they are theorems.

What the four statements are worth together. Each is false at a degenerate value of its own
parameters (`fiat_shamir_fixed_false_of_slack`, `explained_path_lift_false_of_neg`,
`explained_path_lift_false_of_unread`, `compressed_transfer_false_of_family`,
`two_checkpoint_opening_assumption_false_of_unexplained`). They hold together at errors 1
(`direct_close_final_composition_trivial`). For a verifier that accepts an honest proof no
instance in which they hold together with a bound below 1 is proved; for truncated tables as
commitments two of them are theorems (`truncated_final_composition`).

The conclusion: for every machine `Adv` that `attack` admits, the probability, over a
uniform 32-byte seed and the machine's tape, that `Adv` prints a proof string that the final
verifier accepts for a statement with no valid run of the application, of the statement's
step count less the schedule's rest steps, from its `z_0` to its `z_n` (`FinalBreak`) is at
most

`slack · ((n + 1) · (εopen + stages · ε₀) + δsetup + δ attackC n + ε m + lifterr) + fserr`,

with `stages = rounds + wVars + 10` (`finalBound`). Here `n` bounds the restorations of the
committed game's provers and `m` those of the table game's; neither is the statement's step
count, and neither bounds the queries of a prover to the permutation. `ε₀` is the size of a
draw.

No collision assumption on the fixed sponges is a premise: on this route `table` is a bound
for bounded machines on the fixed permutation and already answers for them. -/
theorem direct_close_final_composition {n m tree rounds wVars : ℕ}
    {slack fserr εopen δsetup lifterr ε₀ : ℝ} {ε : ℕ → ℝ}
    (table : DirectCloseCompressedSound S codesT attackT ε)
    (opening : two_checkpoint_opening_assumption (finalProtocol S sized commit₁ commit₂ argue) key
      (fun _ : Unit => answer σ) rel Solves tree εopen δsetup codes δ strategy)
    (fs : fiat_shamir_fixed (finalProtocol S sized commit₁ commit₂ argue) key tag cod (answer σ)
      (FinalBad S) codes attack attackC n slack fserr)
    (lift : explained_path_lift (finalProtocol S sized commit₁ commit₂ argue) key
      (fun _ : Unit => answer σ) rel strategy (fun seed => (S seed).game)
      (fun seed T => (R seed).NoValidRun T.close.claim.statement) codes codesT attackC attackT
      n m lifterr)
    (fits : ∀ seed, (S seed).Fits ε₀)
    (hval : ∀ seed kind, Function.Injective ((R seed).steps kind).val)
    (hlt : ∀ seed kind x, ((R seed).steps kind).val x < Fintype.card (ZMod q))
    (bound : ∀ seed V, ((S seed).batch V).n ≤ rounds) (vars : ∀ seed, (S seed).wVars = wVars)
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : attack.Admits bits Adv) :
    ((evidenceChance 32 Adv (FinalBreak S sized commit₁ commit₂ argue key tag cod) : ℚ) : ℝ) ≤
      finalBound slack fserr εopen δsetup (δ attackC n) (ε m) lifterr
        (List.replicate (rounds + wVars + 10) ε₀) n := by
  have event : FinalBreak S sized commit₁ commit₂ argue key tag cod =
      FinalForged (finalProtocol S sized commit₁ commit₂ argue) key tag cod (answer σ) (FinalBad S) :=
    funext fun seed => funext fun output =>
      propext (finalBreak_iff S sized commit₁ commit₂ argue key tag cod seed output)
  rw [event]
  refine final_composition fs opening
    (fun e inside => (List.eq_of_mem_replicate inside).symm ▸ (fits []).nonneg)
    (fun seed => (S seed).fine_inShapeAt _ _ _ _)
    (fun seed x first => vars seed ▸ (S seed).fine_stageCostLe _ _ _ _ (fits seed) (hval seed)
      (hlt seed) (bound seed) x first)
    lift (fun tape prover prints atMost => table tape prover m prints atMost) ?_ Adv admitted
  rintro seed z y explained ⟨c, statement, bad⟩
  rw [(S seed).fine_explained_statement _ _ _ _ (rel seed) (key seed) z y explained] at statement
  obtain rfl := Option.some.inj statement
  exact bad

/-- **The four statements hold together at errors 1, and the bound is then at least 1.**
Where one machine within `attackC` prints a family of provers of the committed games with at
most `n` restorations, and one within `attackT` prints a family of provers of the table
games with at most `m`: the bound on the table game holds at 1, the opening assumption holds
at a setup's loss 1 of the strategy that returns nothing, the Fiat-Shamir step holds at the
error 1, and the lift holds at the error 1. So the premises of
`direct_close_final_composition` are not contradictory. Its bound at those numbers is at
least 1 and says nothing. -/
theorem direct_close_final_composition_trivial {n m tree : ℕ} {tape tape' : ℕ}
    (prover : CommittedProvers (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (finalProtocol S sized commit₁ commit₂ argue) key α tape)
    (prints : Restorer.Prints
      (g := fun seed => (finalProtocol S sized commit₁ commit₂ argue seed).real (key seed)) attackC
      tape codes prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool), (prover (List.ofFn z) b).AtMost n)
    (lifted : ∀ seed, (Fin tape' → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game α')
    (printsT : Restorer.Prints (g := fun seed => (S seed).game) attackT tape' codesT lifted)
    (atMostT : ∀ (z : Fin 32 → UInt8) (b : Fin tape' → Bool),
      (lifted (List.ofFn z) b).AtMost m) :
    DirectCloseCompressedSound S codesT attackT (fun _ => 1) ∧
      two_checkpoint_opening_assumption (finalProtocol S sized commit₁ commit₂ argue) key
        (fun _ : Unit => answer σ) rel Solves tree 0 1 codes (fun _ _ => 0)
        (PathExtractor.silent (finalProtocol S sized commit₁ commit₂ argue) key α Sol) ∧
      fiat_shamir_fixed (finalProtocol S sized commit₁ commit₂ argue) key tag cod (answer σ)
        (FinalBad S) codes attack attackC n 1 1 ∧
      explained_path_lift (finalProtocol S sized commit₁ commit₂ argue) key
        (fun _ : Unit => answer σ) rel
        (PathExtractor.silent (finalProtocol S sized commit₁ commit₂ argue) key α Sol)
        (fun seed => (S seed).game)
        (fun seed T => (R seed).NoValidRun T.close.claim.statement) codes codesT attackC attackT
        n m 1 ∧
      ∀ (es : List ℝ), (∀ e ∈ es, 0 ≤ e) → 1 ≤ finalBound 1 1 0 1 0 1 1 es n :=
  ⟨directCloseCompressedSound_one S codesT attackT,
    two_checkpoint_opening_assumption_one _ key _ rel Solves tree codes le_rfl le_rfl
      fun _ _ => le_rfl,
    fiat_shamir_fixed_one prover prints atMost le_rfl,
    explained_path_lift_one prover prints atMost lifted printsT atMostT,
    fun es nonneg => by
      have sum := List.sum_nonneg nonneg
      have steps : (0 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := Nat.cast_nonneg _
      unfold finalBound
      nlinarith [mul_nonneg steps sum]⟩

/-- **Completeness of the final verifier of the direct close.** At a seed, if the table game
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
    (ensure : CanEnsure (S seed).game fun res => ∃ T, res = some T ∧ Good T)
    (complete : (finalProtocol S sized commit₁ commit₂ argue seed).protocol.ArgueComplete (key seed)
      () ()) :
    ∃ proof T, directCloseFinalVerify S sized commit₁ commit₂ argue key tag cod seed
      T.close.claim.statement proof = true ∧ Good T := by
  obtain ⟨proof, v, result, T, statement, good⟩ := (S seed).fine_final_complete sized
    (commit₁ seed) (commit₂ seed) (argue seed) (key seed) (tag seed) (cod seed) (answer σ) Good
    within ensure complete
  exact ⟨proof, T, (finalVerify_eq_true_iff _ _ _ _ _ _ _ _ _).mpr ⟨v, result, statement⟩, good⟩

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
