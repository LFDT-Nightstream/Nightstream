import ProtogaLattice.Proofs.Compression.Commit.Composition
import ProtogaLattice.Proofs.Compression.Commit.TableReader
import ProtogaLattice.Proofs.Compression.Game.RestorerAlong

/-!
# The lift, split: the path across a map of the trees, and the order of extraction

Decision record: `paper/decisions/DR-050-final-composition.md`.

`explained_path_lift` holds two things. One is a fact of the trees: tables that explain an
accepted path of the committed game send it to an accepting path of the table game on those
tables and the same coins. It is stated here as a premise `structural` about a family of
maps `e seed w : Emb` of the committed game into the table game, one for each choice `w` of
tables, and a protocol proves it once. The other is open: the strategy names the tables
after the coins, and a prover of the table game sends its first table before them.
`aligned_path_lift` is `explained_path_lift` with the event of the first fact in place of
the explanation, so it holds the open part only (`explained_path_lift_of_aligned`).

For the strategy that returns tables read off the messages nothing is open: the tables are
fixed before the coins, the committed prover mapped along `e seed (w seed)` is a prover of
the table game, and `aligned_path_lift` holds at the error 0 with the same machine, the same
profile and the same number of restorations (`aligned_path_lift_reader`). The codes of the
committed game are then the table game's read through the map (`Restorer.Codes.pull`).

* `alignedShare`, `aligned_path_lift`: **the open part of the lift.**
* `explained_path_lift_of_aligned`: **the lift from its open part and the fact of the
  trees.**
* `aligned_path_lift_one`, `aligned_path_lift_false_of_neg`,
  `aligned_path_lift_false_of_unread`, `aligned_path_lift_false_of_family`: what the open
  part is worth alone.
* `aligned_path_lift_cut`: **at the maps that keep nothing the open part holds for free**,
  so a statement that takes it must name the maps.
* `aligned_path_lift_reader`, `explained_path_lift_reader`: **the lift at the error 0 for
  tables read off the messages.**
-/

namespace ProtogaLattice.Compression

open scoped BigOperators
open Finset ProtogaLattice.RoK ProtogaLattice.Protocols.IVC
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction

variable {Key T F α α' Sol : Type} {V A : List UInt8 → Type} {Ω : Type} [Fintype Ω]

/-- **The probability that the strategy returns tables whose map sends an accepted path to
an accepting path of the table game with a result in `BadA`**, over the seed, the tape, the
oracle and the coins of the extraction experiment. The map of the tables `w` keeps the path
(`Emb.Live`) and the table game's result at its image is an accepted one in `BadA`. -/
noncomputable def alignedShare (S : ∀ seed, Committed Key (V seed) (A seed))
    (key : List UInt8 → Key) (ans : Ω → T → F) (E : PathExtractor S key α Sol)
    (G : ∀ seed, Game (Option (A seed)))
    (e : ∀ seed, (S seed).protocol.Tables → Emb ((S seed).real (key seed)) (G seed))
    (BadA : ∀ seed, A seed → Prop) {tape : ℕ} (prover : CommittedProvers T F S key α tape) : ℝ :=
  pathShare S key ans prover E fun seed z =>
    ∃ w a, z.2.1 = some (.inl w) ∧ (S seed).Accepted (key seed) z.1 ∧
      (e seed w).Live z.1.2.1 ∧ (e seed w).result z.1.2.1 = some (some a) ∧ BadA seed a

/-- **The open part of the lift: the order of extraction.** It is `explained_path_lift` with
`alignedShare` in place of `explainedShare`: the tables that the strategy returns are
compared with the table game through the maps `e`, and no explanation and no relaxed opening
is named. What it leaves open is only that the strategy names its tables after the coins,
while a prover of the table game sends its first table before them. It is assumed where it
is used and is not proved, except for a strategy whose tables are read off the messages
(`aligned_path_lift_reader`).

The maps `e` are a parameter, and the statement says nothing unless they are the maps of
the protocol. At the maps that keep nothing it holds at the error 0 for every strategy
(`aligned_path_lift_cut`). What ties the maps to the protocol is the premise `structural`
of `explained_path_lift_of_aligned`, which the maps that keep nothing do not meet where a
path is accepted and explained. -/
def aligned_path_lift (S : ∀ seed, Committed Key (V seed) (A seed)) (key : List UInt8 → Key)
    (ans : Ω → T → F) (E : PathExtractor S key α Sol) (G : ∀ seed, Game (Option (A seed)))
    (e : ∀ seed, (S seed).protocol.Tables → Emb ((S seed).real (key seed)) (G seed))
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
      alignedShare S key ans E G e BadA prover ≤ tableShare G ans BadA lifted + lifterr

variable {S : ∀ seed, Committed Key (V seed) (A seed)} {key : List UInt8 → Key}
  {ans : Ω → T → F} {rel : ∀ seed, (S seed).protocol.Relaxation}
  {E : PathExtractor S key α Sol} {G : ∀ seed, Game (Option (A seed))}
  {e : ∀ seed, (S seed).protocol.Tables → Emb ((S seed).real (key seed)) (G seed)}
  {BadA : ∀ seed, A seed → Prop}
  {codes : ∀ seed, Restorer.Codes T F ((S seed).real (key seed)) α}
  {codesT : ∀ seed, Restorer.Codes T F (G seed) α'} {attackC attackT : MachineProfile}
  {n m : ℕ}

/-- **The lift from its open part and the fact of the trees.** `structural` is the fact:
tables that explain an accepted path are tables whose map keeps the path and sends it to an
accepting path of the table game with the explanation's result. -/
theorem explained_path_lift_of_aligned {lifterr : ℝ}
    (structural : ∀ seed (r : (S seed).Run (key seed) α) w y, (S seed).Accepted (key seed) r →
      (S seed).Explained (rel seed) (key seed) r w y →
      (e seed w).Live r.2.1 ∧ (e seed w).result r.2.1 = some (some y.2))
    (lift : aligned_path_lift S key ans E G e BadA codes codesT attackC attackT n m lifterr) :
    explained_path_lift S key ans rel E G BadA codes codesT attackC attackT n m lifterr :=
  ⟨lift.1, lift.2.1, fun tape prover prints atMost => by
    obtain ⟨tape', lifted, printsT, atMostT, le⟩ := lift.2.2 tape prover prints atMost
    refine ⟨tape', lifted, printsT, atMostT, (seedMean_mono fun z t => share_mono _ _ ?_).trans le⟩
    rintro _ _ x ⟨y, ⟨accepted, w, out, explained⟩, bad⟩
    exact ⟨w, y.2, out, accepted, (structural _ _ w y accepted explained).1,
      (structural _ _ w y accepted explained).2, bad⟩⟩

theorem alignedShare_le_one {tape : ℕ} (prover : CommittedProvers T F S key α tape) :
    alignedShare S key ans E G e BadA prover ≤ 1 :=
  (seedMean_mono fun _ _ => share_le_one _ _ _).trans (seedMean_const tape 1).le

/-- **The open part holds at the error 1** where each class holds a family. -/
theorem aligned_path_lift_one {tape tape' : ℕ} (prover : CommittedProvers T F S key α tape)
    (printsC : Restorer.Prints (g := fun seed => (S seed).real (key seed)) attackC tape codes
      prover)
    (atMostC : ∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost n)
    (lifted : ∀ seed, (Fin tape' → Bool) → Restorer T F (G seed) α')
    (prints : Restorer.Prints (g := G) attackT tape' codesT lifted)
    (atMost : ∀ (z : Fin 32 → UInt8) (t : Fin tape' → Bool), (lifted (List.ofFn z) t).AtMost m) :
    aligned_path_lift S key ans E G e BadA codes codesT attackC attackT n m 1 :=
  ⟨zero_le_one, ⟨tape, prover, printsC, atMostC⟩, fun _ prover _ _ => ⟨tape', lifted, prints,
    atMost,
    (alignedShare_le_one prover).trans (le_add_of_nonneg_left (tableShare_nonneg lifted))⟩⟩

/-- **At the maps that keep nothing the open part holds at the error 0**, for every
strategy, where each class holds a family: no path is kept, so the aligned share is 0. The
proposition has content only at maps that keep the accepted and explained paths. -/
theorem aligned_path_lift_cut {tape tape' : ℕ} (prover : CommittedProvers T F S key α tape)
    (printsC : Restorer.Prints (g := fun seed => (S seed).real (key seed)) attackC tape codes
      prover)
    (atMostC : ∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost n)
    (lifted : ∀ seed, (Fin tape' → Bool) → Restorer T F (G seed) α')
    (prints : Restorer.Prints (g := G) attackT tape' codesT lifted)
    (atMost : ∀ (z : Fin 32 → UInt8) (t : Fin tape' → Bool), (lifted (List.ofFn z) t).AtMost m) :
    aligned_path_lift S key ans E G (fun _ _ => Emb.cut _ _) BadA codes codesT attackC attackT
      n m 0 :=
  ⟨le_rfl, ⟨tape, prover, printsC, atMostC⟩, fun _ prover _ _ => ⟨tape', lifted, prints,
    atMost, by
      have zero : alignedShare S key ans E G (fun _ _ => Emb.cut _ _) BadA prover = 0 :=
        seedMean_eq fun _ _ => share_eq_zero ans _ fun ω =>
          prob_zero_of_all (ans ω) _ (All.of_forall (fun _ ⟨_, _, _, _, live, _⟩ => live) _)
      rw [zero, add_zero]
      exact tableShare_nonneg lifted⟩⟩

/-- **The open part is false at a negative error.** -/
theorem aligned_path_lift_false_of_neg {lifterr : ℝ} (negative : lifterr < 0) :
    ¬ aligned_path_lift S key ans E G e BadA codes codesT attackC attackT n m lifterr :=
  fun holds => absurd holds.1 (not_le.mpr negative)

/-- **The open part is false at codes of the committed games that read no move**: the
committed class is empty. -/
theorem aligned_path_lift_false_of_unread {lifterr : ℝ}
    (view : ∀ seed, List (Restorer.Event F ((S seed).real (key seed))) → List Bool) :
    ¬ aligned_path_lift S key ans E G e BadA (α := α)
      (fun seed => ⟨view seed, fun _ => none⟩) codesT attackC attackT n m lifterr :=
  fun holds => by
    obtain ⟨_, prover, prints, -⟩ := holds.2.1
    exact Restorer.not_prints_of_no_move attackC _ view prover prints

/-- **What refutes the open part**: one family of the committed class whose tables send a
bad accepted path across the map more often than any family of the table class is accepted
with a bad result, plus `lifterr`. -/
theorem aligned_path_lift_false_of_family {lifterr : ℝ} {tape : ℕ}
    (prover : CommittedProvers T F S key α tape)
    (prints : Restorer.Prints (g := fun seed => (S seed).real (key seed)) attackC tape codes
      prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost n)
    (beats : ∀ (tape' : ℕ) (lifted : ∀ seed, (Fin tape' → Bool) → Restorer T F (G seed) α'),
      Restorer.Prints (g := G) attackT tape' codesT lifted →
      (∀ (z : Fin 32 → UInt8) (t : Fin tape' → Bool), (lifted (List.ofFn z) t).AtMost m) →
      ¬ alignedShare S key ans E G e BadA prover ≤ tableShare G ans BadA lifted + lifterr) :
    ¬ aligned_path_lift S key ans E G e BadA codes codesT attackC attackT n m lifterr :=
  fun holds => by
    obtain ⟨tape', lifted, printsT, atMostT, le⟩ := holds.2.2 tape prover prints atMost
    exact beats tape' lifted printsT atMostT le

theorem share_le_share {γ γ' : Type} (ans : Ω → T → F) (I : Interaction T F γ)
    (I' : Interaction T F γ') {Ev : Ω → List (T × F) → γ → Prop}
    {Ev' : Ω → List (T × F) → γ' → Prop}
    (each : ∀ ω, prob (ans ω) I (Ev ω) ≤ prob (ans ω) I' (Ev' ω)) :
    share ans I Ev ≤ share ans I' Ev' :=
  div_le_div_of_nonneg_right (Finset.sum_le_sum fun ω _ => each ω) (Nat.cast_nonneg _)

/-- **The open part at the error 0 for tables read off the messages.** For the strategy
that returns the tables `w seed`, at the codes of the committed games that read a node
through the map `e seed (w seed)`, and where the committed class holds a family: every
family that one machine within `attackC` prints is sent by the maps to a family of the table
games that the same machine prints at `codesT`, with the same number of restorations, and
the table games accept it with a bad result at least as often as the maps send a bad
accepted path across. Nothing is assumed of the opening argument. -/
theorem aligned_path_lift_reader (w : ∀ seed, (S seed).protocol.Tables)
    (codesT : ∀ seed, Restorer.Codes T F (G seed) α)
    (inhabited : ∃ (tape : ℕ) (prover : CommittedProvers T F S key α tape),
      Restorer.Prints (g := fun seed => (S seed).real (key seed)) attackC tape
        (fun seed => (codesT seed).pull (e seed (w seed))) prover ∧
      ∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost n) :
    aligned_path_lift S key ans (PathExtractor.reader S key α Sol w) G e BadA
      (fun seed => (codesT seed).pull (e seed (w seed))) codesT attackC attackC n n 0 := by
  refine ⟨le_rfl, inhabited, fun tape prover prints atMost => ?_⟩
  obtain ⟨names, printsT⟩ := Restorer.Prints.along (fun seed => e seed (w seed)) codesT prints
  refine ⟨tape, _, printsT, fun z t => (Restorer.atMost_memo (atMost z t) []).along _, ?_⟩
  rw [add_zero]
  refine seedMean_mono fun z t => share_le_share ans _ _ fun ω => ?_
  refine (prob_le_of_all (ans ω) _ ((all_experiment_out _ _).mono fun y out aligned => ?_)).trans
    ((prob_seq_fst (ans ω) (fun r => (S (List.ofFn z)).Accepted (key (List.ofFn z)) r ∧
        ∃ a, (e (List.ofFn z) (w (List.ofFn z))).result r.2.1 = some (some a) ∧
          BadA (List.ofFn z) a) _ _).le.trans
      (Emb.prob_replay_le (e (List.ofFn z) (w (List.ofFn z))) (ans ω) (prover (List.ofFn z) t)
        (names z t) _ (fun y => ∃ a, y.2 = some (some a) ∧ BadA (List.ofFn z) a) ?_))
  · obtain ⟨w', a, out', accepted, -, result, bad⟩ := aligned
    rw [out] at out'
    obtain rfl := Sum.inl.inj (Option.some.inj out')
    exact ⟨accepted, a, result, bad⟩
  · rintro acc p a ⟨⟨v, accepted⟩, result⟩ -
    exact ⟨⟨_, accepted⟩, result⟩

/-- **The lift at the error 0 for tables read off the messages**, from the fact of the
trees. -/
theorem explained_path_lift_reader (w : ∀ seed, (S seed).protocol.Tables)
    (codesT : ∀ seed, Restorer.Codes T F (G seed) α)
    (structural : ∀ seed (r : (S seed).Run (key seed) α) w y, (S seed).Accepted (key seed) r →
      (S seed).Explained (rel seed) (key seed) r w y →
      (e seed w).Live r.2.1 ∧ (e seed w).result r.2.1 = some (some y.2))
    (inhabited : ∃ (tape : ℕ) (prover : CommittedProvers T F S key α tape),
      Restorer.Prints (g := fun seed => (S seed).real (key seed)) attackC tape
        (fun seed => (codesT seed).pull (e seed (w seed))) prover ∧
      ∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost n) :
    explained_path_lift S key ans rel (PathExtractor.reader S key α Sol w) G BadA
      (fun seed => (codesT seed).pull (e seed (w seed))) codesT attackC attackC n n 0 :=
  explained_path_lift_of_aligned structural (aligned_path_lift_reader w codesT inhabited)

end ProtogaLattice.Compression
