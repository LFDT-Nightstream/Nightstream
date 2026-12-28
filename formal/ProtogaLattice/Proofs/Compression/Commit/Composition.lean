import ProtogaLattice.Proofs.Compression.Commit.FinalVerifier

/-!
# From the table game to the final verifier: the lift and the composition

Decision record: `paper/decisions/DR-050-final-composition.md`.

A bound on the table game is about provers that send the tables. The final verifier reads
commitments and an opening argument. Three steps join them, and this file states the one
that nobody has proved and composes the three.

* `explained_path_lift`: **the lift, an unfinished proof and not an assumption a
  cryptographer would grant as one.** From a family of provers of the committed games within
  one class it asks for a family of provers of the table games within another, which the
  table game accepts with a bad result about as often as the named rewinding strategy's
  tables explain an accepted path of the committed game with a bad result.
* `explained_path_lift_one`, `explained_path_lift_false_of_neg`,
  `explained_path_lift_false_of_unread`, `explained_path_lift_false_of_family`,
  `explained_path_lift_false_of_no_control`: it holds at the error 1 where each class holds
  a family; a negative error, codes that read no move, one family of the committed games or
  a table profile with no control refute it.
* `explained_path_lift_silent`: for the strategy that returns nothing it holds at the error
  0, and the opening assumption of that strategy is then the committed game's soundness
  outright.
* `final_composition`: **the composition.** From the Fiat-Shamir step at the fixed function
  (`fiat_shamir_fixed`), the opening assumption with a second commitment
  (`two_checkpoint_opening_assumption`), the lift and a bound on the table game, the
  probability that a bounded machine prints a proof string that the final verifier accepts
  with a bad view is at most an explicit sum.
-/

namespace ProtogaLattice.Compression

open scoped BigOperators
open Finset ProtogaLattice.RoK ProtogaLattice.Protocols.IVC
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction

variable {Key T F α α' Sol : Type} {V A : List UInt8 → Type}

section Lift

variable {Ω : Type} [Fintype Ω]

/-- **The probability that the strategy's tables explain an accepted path with a result in
`BadA`**, over the seed, the tape, the oracle and the coins of the extraction experiment. -/
noncomputable def explainedShare (S : ∀ seed, Committed Key (V seed) (A seed))
    (key : List UInt8 → Key) (ans : Ω → T → F) (rel : ∀ seed, (S seed).protocol.Relaxation)
    (E : PathExtractor S key α Sol) (BadA : ∀ seed, A seed → Prop) {tape : ℕ}
    (prover : CommittedProvers T F S key α tape) : ℝ :=
  pathShare S key ans prover E fun seed z =>
    ∃ y, Committed.PathExplained (rel seed) (key seed) z y ∧ BadA seed y.2

/-- **The probability that the table games accept a family of provers with a result in
`BadA`**, over the seed, the tape, the oracle and the coins. -/
noncomputable def tableShare (G : ∀ seed, Game (Option (A seed))) (ans : Ω → T → F)
    (BadA : ∀ seed, A seed → Prop) {tape : ℕ}
    (prover : ∀ seed, (Fin tape → Bool) → Restorer T F (G seed) α') : ℝ :=
  seedMean tape fun z t => share ans ((prover (List.ofFn z) t).erase [])
    fun _ _ y => ∃ a, y.2 = some (some a) ∧ BadA (List.ofFn z) a

/-- **The lift from the committed games to the table games.** It is an unfinished proof: no
proof of it is in the tree and none is published, and it is not an assumption about a
primitive. It is what a bound on the table game needs before it says anything about
commitments.

Named by the statement: a family of protocols and keys, the oracle, the relaxed openings,
the rewinding strategy `E`, the table games `G`, an event `BadA` of the accepted result, the
codes of both games, a profile for each, the numbers `n` and `m` of restorations, and an
error.

The statement: for every family of provers of the committed games that one machine within
`attackC` prints at `codes`, each with at most `n` restorations, there is a family of
provers of the table games that one machine within `attackT` prints at `codesT`, each with
at most `m` restorations, and the probability that the strategy's tables explain an
accepted path with a result in `BadA` (`explainedShare`) is at most the probability that the
table games accept the second family with a result in `BadA` (`tableShare`), plus `lifterr`.

Why it is not proved. The tables of an accepted path come from rewinding, after the coins.
A prover of the table game must send its first table before the first coins. So a proof
must either read the first table from the first commitment without rewinding, which is
straight-line extraction and the published theorem does not give it, or guess the path and
pay for the guess in `lifterr` and in `m`. ePrint 2025/902, Theorem 7.1, is of the second
kind for one commitment and has a tail term. Which of the two holds for the argument of a
deployment, and at what numbers, is open. A proof may also need a statement of another
form, with more tape or with an expected number of restorations.

The error is not negative and the committed class holds a family: both are conjuncts. With
an empty committed class the rest would hold at every error, a negative one included, for
example at codes that read no move.

Scope. It holds at `lifterr = 1` where each class holds a family
(`explained_path_lift_one`). It is false at a negative error and at codes that read no move
(`explained_path_lift_false_of_neg`, `explained_path_lift_false_of_unread`). A family of the
committed games that no family of the table class matches refutes it
(`explained_path_lift_false_of_family`), and so does a table profile with no control
(`explained_path_lift_false_of_no_control`). For the strategy that returns nothing it holds
at the error 0 where each class holds a family (`explained_path_lift_silent`); the opening
assumption of that strategy is then the soundness of the committed game outright
(`checkpoint_extraction_pair.silent_accepted`), so the two together bound nothing for
free. -/
def explained_path_lift (S : ∀ seed, Committed Key (V seed) (A seed)) (key : List UInt8 → Key)
    (ans : Ω → T → F) (rel : ∀ seed, (S seed).protocol.Relaxation)
    (E : PathExtractor S key α Sol) (G : ∀ seed, Game (Option (A seed)))
    (BadA : ∀ seed, A seed → Prop)
    (codes : ∀ seed, Restorer.Codes T F ((S seed).real (key seed)) α)
    (codesT : ∀ seed, Restorer.Codes T F (G seed) α') (attackC attackT : MachineProfile)
    (n m : ℕ) (lifterr : ℝ) : Prop :=
  0 ≤ lifterr ∧
  (∃ (tape : ℕ) (prover : CommittedProvers T F S key α tape),
    Restorer.Prints (g := fun seed => (S seed).real (key seed)) attackC tape codes prover ∧
    ∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost n) ∧
  ∀ (tape : ℕ) (prover : CommittedProvers T F S key α tape),
    Restorer.Prints (g := fun seed => (S seed).real (key seed)) attackC tape codes prover →
    (∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost n) →
    ∃ (tape' : ℕ) (lifted : ∀ seed, (Fin tape' → Bool) → Restorer T F (G seed) α'),
      Restorer.Prints (g := G) attackT tape' codesT lifted ∧
      (∀ (z : Fin 32 → UInt8) (t : Fin tape' → Bool), (lifted (List.ofFn z) t).AtMost m) ∧
      explainedShare S key ans rel E BadA prover ≤ tableShare G ans BadA lifted + lifterr

variable {S : ∀ seed, Committed Key (V seed) (A seed)} {key : List UInt8 → Key}
  {ans : Ω → T → F} {rel : ∀ seed, (S seed).protocol.Relaxation}
  {E : PathExtractor S key α Sol} {G : ∀ seed, Game (Option (A seed))}
  {BadA : ∀ seed, A seed → Prop}
  {codes : ∀ seed, Restorer.Codes T F ((S seed).real (key seed)) α}
  {codesT : ∀ seed, Restorer.Codes T F (G seed) α'} {attackC attackT : MachineProfile}
  {n m : ℕ}

theorem explainedShare_le_one {tape : ℕ} (prover : CommittedProvers T F S key α tape) :
    explainedShare S key ans rel E BadA prover ≤ 1 :=
  (seedMean_mono fun _ _ => share_le_one _ _ _).trans (seedMean_const tape 1).le

theorem tableShare_nonneg {tape : ℕ}
    (prover : ∀ seed, (Fin tape → Bool) → Restorer T F (G seed) α') :
    0 ≤ tableShare G ans BadA prover :=
  (seedMean_const tape 0).ge.trans (seedMean_mono fun _ _ => share_nonneg _ _ _)

/-- **The lift holds at the error 1** where one machine within `attackC` prints a family of
provers of the committed games with at most `n` restorations and one within `attackT`
prints a family of provers of the table games with at most `m`. -/
theorem explained_path_lift_one {tape tape' : ℕ}
    (prover : CommittedProvers T F S key α tape)
    (printsC : Restorer.Prints (g := fun seed => (S seed).real (key seed)) attackC tape codes
      prover)
    (atMostC : ∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost n)
    (lifted : ∀ seed, (Fin tape' → Bool) → Restorer T F (G seed) α')
    (prints : Restorer.Prints (g := G) attackT tape' codesT lifted)
    (atMost : ∀ (z : Fin 32 → UInt8) (t : Fin tape' → Bool), (lifted (List.ofFn z) t).AtMost m) :
    explained_path_lift S key ans rel E G BadA codes codesT attackC attackT n m 1 :=
  ⟨zero_le_one, ⟨tape, prover, printsC, atMostC⟩, fun _ prover _ _ => ⟨tape', lifted, prints,
    atMost,
    (explainedShare_le_one prover).trans (le_add_of_nonneg_left (tableShare_nonneg lifted))⟩⟩

/-- **The lift is false at a negative error.** -/
theorem explained_path_lift_false_of_neg {lifterr : ℝ} (negative : lifterr < 0) :
    ¬ explained_path_lift S key ans rel E G BadA codes codesT attackC attackT n m lifterr :=
  fun holds => absurd holds.1 (not_le.mpr negative)

/-- **The lift is false at codes of the committed games that read no move**, at every
error: the committed class is empty. -/
theorem explained_path_lift_false_of_unread {lifterr : ℝ}
    (view : ∀ seed, List (Restorer.Event F ((S seed).real (key seed))) → List Bool) :
    ¬ explained_path_lift S key ans rel E G BadA (α := α)
      (fun seed => ⟨view seed, fun _ => none⟩) codesT attackC attackT n m lifterr :=
  fun holds => by
    obtain ⟨_, prover, prints, -⟩ := holds.2.1
    exact Restorer.not_prints_of_no_move attackC _ view prover prints

/-- **For the strategy that returns nothing the lift holds at the error 0**, where each
class holds a family: that strategy's tables explain no path. The opening assumption of
that strategy is then a bound on the committed game's acceptance outright
(`checkpoint_extraction_pair.silent_accepted`). -/
theorem explained_path_lift_silent {tape tape' : ℕ}
    (prover : CommittedProvers T F S key α tape)
    (printsC : Restorer.Prints (g := fun seed => (S seed).real (key seed)) attackC tape codes
      prover)
    (atMostC : ∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost n)
    (lifted : ∀ seed, (Fin tape' → Bool) → Restorer T F (G seed) α')
    (prints : Restorer.Prints (g := G) attackT tape' codesT lifted)
    (atMost : ∀ (z : Fin 32 → UInt8) (t : Fin tape' → Bool), (lifted (List.ofFn z) t).AtMost m) :
    explained_path_lift S key ans rel (PathExtractor.silent S key α Sol) G BadA codes codesT
      attackC attackT n m 0 :=
  ⟨le_rfl, ⟨tape, prover, printsC, atMostC⟩, fun _ prover _ _ => ⟨tape', lifted, prints,
    atMost, by
      have zero : explainedShare S key ans rel (PathExtractor.silent S key α Sol) BadA prover =
          0 :=
        seedMean_eq fun _ _ => share_eq_zero ans _ fun ω =>
          prob_zero_of_all (ans ω) _ ((all_experiment_out _ _).mono
            fun _ h ⟨_, ⟨_, _, out, _⟩, _⟩ => by
              rw [h] at out
              cases out)
      rw [zero, add_zero]
      exact tableShare_nonneg lifted⟩⟩

/-- **What refutes the lift**: one family of the committed class whose tables explain a bad
accepted path more often than any family of the table class is accepted with a bad result,
plus `lifterr`. -/
theorem explained_path_lift_false_of_family {lifterr : ℝ} {tape : ℕ}
    (prover : CommittedProvers T F S key α tape)
    (prints : Restorer.Prints (g := fun seed => (S seed).real (key seed)) attackC tape codes
      prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost n)
    (beats : ∀ (tape' : ℕ) (lifted : ∀ seed, (Fin tape' → Bool) → Restorer T F (G seed) α'),
      Restorer.Prints (g := G) attackT tape' codesT lifted →
      (∀ (z : Fin 32 → UInt8) (t : Fin tape' → Bool), (lifted (List.ofFn z) t).AtMost m) →
      ¬ explainedShare S key ans rel E BadA prover ≤ tableShare G ans BadA lifted + lifterr) :
    ¬ explained_path_lift S key ans rel E G BadA codes codesT attackC attackT n m lifterr :=
  fun holds => by
    obtain ⟨tape', lifted, printsT, atMostT, le⟩ := holds.2.2 tape prover prints atMost
    exact beats tape' lifted printsT atMostT le

/-- **The lift is false at a table profile with no control.** -/
theorem explained_path_lift_false_of_no_control {lifterr : ℝ} (tapeBound time : Polynomial ℕ) :
    ¬ explained_path_lift S key ans rel E G BadA codes codesT attackC ⟨0, tapeBound, time⟩ n m
      lifterr :=
  fun holds => by
    obtain ⟨tape, prover, prints, atMost⟩ := holds.2.1
    obtain ⟨_, lifted, printsT, -⟩ := holds.2.2 tape prover prints atMost
    exact Restorer.not_prints_of_no_control tapeBound time _ codesT lifted printsT

end Lift

/-! ## The composition -/

section Composition

variable {q r c : ℕ} {S : ∀ seed, Committed Key (V seed) (A seed)} {key : List UInt8 → Key}
  {tag : List UInt8 → Fin c → ZMod q} {cod : ∀ seed, Codec (ZMod q) ((S seed).real (key seed))}
  {O : PermQuery (Block (ZMod q) r c) → Block (ZMod q) r c}
  {BadV : ∀ seed, V seed → Prop} {BadA : ∀ seed, A seed → Prop}
  {codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c)
    ((S seed).real (key seed)) α}
  {G : ∀ seed, Game (Option (A seed))}
  {codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c)
    (G seed) α'}
  {rel : ∀ seed, (S seed).protocol.Relaxation} {Solves : Key → Sol → Prop}
  {E : PathExtractor S key α Sol} {δ : MachineProfile → ℕ → ℝ}
  {attack attackC attackT : MachineProfile}

/-- **The explicit bound of the composition.** In order: the Fiat-Shamir factor times the
sum of the opening argument's extraction error at `n` restorations over stage errors `es`,
its kernel term, the table game's bound at `m` restorations and the lift's error; plus the
Fiat-Shamir error. -/
def finalBound (slack fserr εopen δsetup kernel table lifterr : ℝ) (es : List ℝ) (n : ℕ) : ℝ :=
  slack * (((n + 1 : ℕ) * (εopen + es.sum) + δsetup) + kernel + table + lifterr) + fserr

/-- **The composition: from the table game to the final verifier.** Conditional on four
named statements, for one fixed function `O` in place of the permutation.

* `fs`, the Fiat-Shamir step at the fixed function (`fiat_shamir_fixed`): a heuristic.
* `opening`, the opening assumption with a second commitment after the first coins
  (`two_checkpoint_opening_assumption`) at the named strategy `E`: an extension of a
  published theorem. Its three premises are proved facts of the protocol: the shape
  `shape`, the stage errors `cost` and `hes`.
* `lift`, the lift from the committed games to the table games (`explained_path_lift`): an
  unfinished proof.
* `sound`, a bound `table` on the table games: against every family of provers of the table
  games that one machine within `attackT` prints, each with at most `m` restorations, the
  mean probability that the table game accepts with a result in `BadA` is at most `table`.

`agree` is a proved fact of the protocol: on an explained path a view in `BadV` comes with a
result in `BadA`.

The conclusion: for every machine `Adv` that `attack` admits, the probability, over a
uniform 32-byte seed and the machine's tape, that the machine prints a proof string that the
final verifier of the seed's protocol accepts with a view in `BadV` (`FinalForged`) is at
most `finalBound`. -/
theorem final_composition {n m tree : ℕ} {slack fserr εopen δsetup table lifterr : ℝ}
    {es : List ℝ}
    (fs : fiat_shamir_fixed S key tag cod O BadV codes attack attackC n slack fserr)
    (opening : two_checkpoint_opening_assumption S key (fun _ : Unit => O) rel Solves tree
      εopen δsetup codes δ E)
    (hes : ∀ e ∈ es, 0 ≤ e) (shape : ∀ seed, (S seed).InShapeAt 1)
    (cost : ∀ seed x m, ((S seed).idealAt x m).StageCostLe es)
    (lift : explained_path_lift S key (fun _ : Unit => O) rel E G BadA codes codesT attackC
      attackT n m lifterr)
    (sound : ∀ (tape : ℕ) (prover : ∀ seed, (Fin tape → Bool) →
        Restorer (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c) (G seed) α'),
      Restorer.Prints (g := G) attackT tape codesT prover →
      (∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost m) →
      seedMean tape (fun z t => prob O ((prover (List.ofFn z) t).erase [])
        fun _ y => ∃ a, y.2 = some (some a) ∧ BadA (List.ofFn z) a) ≤ table)
    (agree : ∀ seed (z : (S seed).Run (key seed) α × (S seed).PathOut Sol × ℕ) y,
      Committed.PathExplained (rel seed) (key seed) z y → BadV seed y.1 → BadA seed y.2)
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : attack.Admits bits Adv) :
    ((evidenceChance 32 Adv (FinalForged S key tag cod O BadV) : ℚ) : ℝ) ≤
      finalBound slack fserr εopen δsetup (δ attackC n) table lifterr es n := by
  have hslack : 0 ≤ slack := zero_le_one.trans fs.1
  obtain ⟨tape, prover, prints, atMost, forged⟩ := fs.2.2 bits Adv admitted
  have accepted := (opening es hes shape cost).accepted BadV attackC prover prints atMost
  obtain ⟨tape', lifted, printsT, atMostT, lifts⟩ := lift.2.2 tape prover prints atMost
  have explained : pathShare S key (fun _ : Unit => O) prover E (fun seed z =>
      ∃ y, Committed.PathExplained (rel seed) (key seed) z y ∧ BadV seed y.1) ≤
      explainedShare S key (fun _ : Unit => O) rel E BadA prover :=
    seedMean_mono fun z t => share_mono _ _ fun _ _ y ⟨w, path, bad⟩ =>
      ⟨w, path, agree _ _ _ path bad⟩
  have tables : tableShare G (fun _ : Unit => O) BadA lifted ≤ table :=
    (seedMean_mono fun z t => (share_const _ _ fun _ => rfl).le).trans
      (sound tape' lifted printsT atMostT)
  have inner : acceptedShare S key (fun _ : Unit => O) prover BadV ≤
      ((n + 1 : ℕ) * (εopen + es.sum) + δsetup) + δ attackC n + table + lifterr := by
    have := accepted.trans (add_le_add le_rfl (explained.trans lifts))
    unfold acceptedShare
    push_cast at this ⊢
    linarith
  exact forged.trans (add_le_add (mul_le_mul_of_nonneg_left inner hslack) le_rfl)

end Composition

end ProtogaLattice.Compression
