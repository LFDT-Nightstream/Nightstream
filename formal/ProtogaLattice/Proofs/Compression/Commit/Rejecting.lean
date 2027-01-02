import ProtogaLattice.Proofs.Compression.Commit.Composition

/-!
# A committed game that accepts nothing: the four statements hold at errors 0

Decision record: `paper/decisions/DR-050-final-composition.md`.

A verifier that rejects every proof is sound. So a bound below 1 for the composition of
`Proofs.Compression.Commit.Composition` is no evidence that its four statements describe a
useful object: for a committed game that accepts at no end the event of the composition never
happens, and three of the four statements hold with every error 0. This file proves that,
so that the record of a bound below 1 is read together with a proof that the verifier
accepts an honest proof.

* `Game.compiledRun_ends`, `Game.follow_ends`: what holds at every end of a game holds of the
  compiled verifier's result and of an answered path.
* `Rejecting`, `Rejecting.finalResult`, `Rejecting.not_accepted`, `Rejecting.not_forged`:
  **a committed game that accepts at no end**, and the event of the composition never
  happens for it.
* `evidenceChance_zero`: an event that never happens has probability 0.
* `Rejecting.fs_zero`, `Rejecting.opening_zero`: **the Fiat-Shamir step and the opening
  assumption hold at errors 0** for it.
* `Restorer.Codes.onlyName`, `Restorer.eq_name_of_prints`: **codes that read every string as
  one move**, and the one family that a machine prints at them. A bound over the class of
  such codes is a bound on one prover.
-/

namespace ProtogaLattice.Compression

open scoped BigOperators
open Finset Equiv ProtogaLattice.RoK ProtogaLattice.Protocols.IVC
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FiniteStageAdvance

section Compiled

variable {α : Type} {F : Type} [Add F] [Zero F] {r c : ℕ}

theorem Game.compiledRun_ends {P : α → Prop} :
    ∀ (g : Game α), g.Ends P → ∀ (cod : Codec F g) (st : DState F r c) (proof : List F)
      (O : Block F r c → Block F r c) (a : α),
      (compiledRun g cod st proof).run O = some a → P a := by
  intro g
  induction g with
  | pure b =>
      intro ends cod st proof O a result
      simp only [compiledRun, OracleComp.run_pure'] at result
      split at result
      · obtain rfl := Option.some.inj result
        exact ends
      · cases result
  | draw C bad next ih =>
      intro ends cod st proof O a result
      obtain ⟨len, dec, cods⟩ := cod
      simp only [compiledRun, OracleComp.run_bind] at result
      exact ih _ (ends _) _ _ _ O a result
  | recv M next ih =>
      intro ends cod st proof O a result
      obtain ⟨len, enc, cods⟩ := cod
      simp only [compiledRun] at result
      split at result
      · simp only [OracleComp.run_bind] at result
        exact ih _ (ends _) _ _ _ O a result
      · simp only [OracleComp.run_pure'] at result
        cases result

theorem Game.follow_ends {P : α → Prop} :
    ∀ (g : Game α), g.Ends P → ∀ (steps : List (Step g)) (p : Pos g) (a : α),
      follow g steps p = some a → P a := by
  intro g
  induction g with
  | pure b =>
      intro ends steps p a result
      simp only [follow, Option.some.injEq] at result
      exact result ▸ ends
  | draw C bad next ih =>
      intro ends steps p a result
      match p with
      | none => simp [follow] at result
      | some ⟨c, p⟩ =>
          simp only [follow] at result
          split_ifs at result
          exact ih c (ends c) _ p a result
  | recv M next ih =>
      intro ends steps p a result
      match p with
      | none => simp [follow] at result
      | some ⟨m, p⟩ =>
          simp only [follow] at result
          exact ih m (ends m) _ p a result

end Compiled

section Family

variable {Key α Sol : Type} {V A : List UInt8 → Type} {q r c : ℕ}
  {S : ∀ seed, Committed Key (V seed) (A seed)} {key : List UInt8 → Key}

/-- A committed game that accepts at no end. -/
def Rejecting (S : ∀ seed, Committed Key (V seed) (A seed)) (key : List UInt8 → Key) : Prop :=
  ∀ seed, ((S seed).real (key seed)).Ends fun y => y.2 = false

theorem Rejecting.finalResult (rejects : Rejecting S key) (tag : List UInt8 → Fin c → ZMod q)
    (cod : ∀ seed, Codec (ZMod q) ((S seed).real (key seed)))
    (O : PermQuery (Block (ZMod q) r c) → Block (ZMod q) r c) (seed : List UInt8)
    (proof : List (ZMod q)) (v : V seed) :
    (S seed).finalResult (key seed) (tag seed) (cod seed) O proof ≠ some (v, true) := by
  intro result
  unfold Committed.finalResult compiledVerify at result
  rw [OracleComp.run_mapQuery] at result
  have := Game.compiledRun_ends _ (rejects seed) _ _ _ _ _ result
  cases this

theorem Rejecting.not_accepted (rejects : Rejecting S key) (seed : List UInt8)
    (run : (S seed).Run (key seed) α) : ¬ (S seed).Accepted (key seed) run := by
  rintro ⟨v, result⟩
  have := Game.follow_ends _ (rejects seed) _ _ _ result
  cases this

/-- **The event of the composition never happens** for a committed game that accepts
nothing, whatever the bad set. -/
theorem Rejecting.not_forged (rejects : Rejecting S key) (tag : List UInt8 → Fin c → ZMod q)
    (cod : ∀ seed, Codec (ZMod q) ((S seed).real (key seed)))
    (O : PermQuery (Block (ZMod q) r c) → Block (ZMod q) r c) (Bad : ∀ seed, V seed → Prop)
    (seed : List UInt8) (output : List Bool) : ¬ FinalForged S key tag cod O Bad seed output := by
  rintro ⟨proof, -, v, result, -⟩
  exact rejects.finalResult tag cod O seed _ v result

theorem evidenceChance_zero {bits : ℕ → ℕ} (Adv : Run bits)
    (wins : List UInt8 → List Bool → Prop) (never : ∀ seed output, ¬ wins seed output) :
    evidenceChance 32 Adv wins = 0 := by
  classical
  unfold evidenceChance
  have empty : ∀ (z : Fin 32 → UInt8),
      (univ.filter fun t : Fin (bits (seedBits (List.ofFn z)).length) → Bool =>
        wins (List.ofFn z) (Adv (seedBits (List.ofFn z)) t)) = ∅ :=
    fun z => filter_false_of_mem fun t _ => never _ _
  simp only [empty, card_empty, Nat.cast_zero, zero_div, sum_const_zero]

/-- **The Fiat-Shamir proposition holds at the factor 1 and the error 0** for a committed
game that accepts nothing, where the class holds a family. -/
theorem Rejecting.fs_zero (rejects : Rejecting S key) (tag : List UInt8 → Fin c → ZMod q)
    (cod : ∀ seed, Codec (ZMod q) ((S seed).real (key seed)))
    (O : PermQuery (Block (ZMod q) r c) → Block (ZMod q) r c) (Bad : ∀ seed, V seed → Prop)
    {codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c)
      ((S seed).real (key seed)) α} (attack : MachineProfile) {attackC : MachineProfile}
    {n tape : ℕ}
    (prover : CommittedProvers (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c) S key α
      tape)
    (prints : Restorer.Prints (g := fun seed => (S seed).real (key seed)) attackC tape codes
      prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost n) :
    fiat_shamir_fixed S key tag cod O Bad codes attack attackC n 1 0 :=
  ⟨le_rfl, le_rfl, fun _ Adv _ => ⟨tape, prover, prints, atMost, by
    rw [evidenceChance_zero Adv _ (rejects.not_forged tag cod O Bad), Rat.cast_zero, one_mul,
      add_zero]
    exact (seedMean_const tape 0).ge.trans (seedMean_mono fun _ _ => share_nonneg _ _ _)⟩⟩

variable {Ω T F : Type} [Fintype Ω] [Nonempty Ω]

/-- **The opening assumption holds at every error 0** for a committed game that accepts
nothing, of the strategy that returns nothing, at every relaxed openings and codes. -/
theorem Rejecting.opening_zero (rejects : Rejecting S key) (ans : Ω → T → F)
    (rel : ∀ seed, (S seed).protocol.Relaxation) (Solves : Key → Sol → Prop) (tree : ℕ)
    (codes : ∀ seed, Restorer.Codes T F ((S seed).real (key seed)) α) :
    two_checkpoint_opening_assumption S key ans rel Solves tree 0 0 codes (fun _ _ => 0)
      (PathExtractor.silent S key α Sol) :=
  fun es nonneg _ _ tape n prover _ =>
    ⟨(seedMean_eq fun _ _ => shareMean_experiment_out ans _ _).le.trans (by positivity),
      (seedMean_eq fun _ _ => share_eq_zero ans _ fun ω =>
        prob_zero_of_all (ans ω) _ (All.of_forall (fun z fails =>
          rejects.not_accepted _ _ fails.1) _)).le.trans
        (by
          have := List.sum_nonneg nonneg
          positivity),
      fun _ _ => (seedMean_eq fun _ _ => share_eq_zero ans _ fun ω =>
        prob_zero_of_all (ans ω) _ ((all_experiment_out _ _).mono fun _ h ⟨s, out, _⟩ => by
          rw [h] at out
          cases out)).le⟩

end Family

/-! ## Codes that read one move -/

section OneMove

variable {T F β α : Type}

/-- **Codes that read every string as the move that names one path.** A family that a
machine prints at these codes is the prover that names that path. -/
def Restorer.Codes.onlyName {g : Game β} (p : Pos g) (a : α) : Restorer.Codes T F g α :=
  ⟨fun _ => [], fun _ => some (.name p a)⟩

/-- **The one family that a machine prints at the codes of one move.** -/
theorem Restorer.eq_name_of_prints {γ : List UInt8 → Type} {g : ∀ seed, Game (γ seed)}
    {profile : MachineProfile} {tape : ℕ} (p : ∀ seed, Pos (g seed)) (a : α)
    {prover : ∀ seed, (Fin tape → Bool) → Restorer T F (g seed) α}
    (prints : Restorer.Prints profile tape (fun seed => Restorer.Codes.onlyName (p seed) a)
      prover)
    (z : Fin 32 → UInt8) (t : Fin tape → Bool) :
    prover (List.ofFn z) t = .name (p (List.ofFn z)) a := by
  obtain ⟨-, play, -, reads⟩ := prints
  obtain ⟨m, plays⟩ := Restorer.plays_root (prover (List.ofFn z) t)
  have read := reads z t [] m plays
  simp only [Restorer.Codes.onlyName, Option.some.injEq] at read
  subst read
  generalize prover (List.ofFn z) t = X at plays
  cases plays
  rfl

end OneMove

end ProtogaLattice.Compression
