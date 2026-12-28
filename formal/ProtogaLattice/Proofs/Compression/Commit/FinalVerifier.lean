import ProtogaLattice.Proofs.Compression.Commit.TwoCheckpoint
import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Complete
import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.SimSound
import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.CodecExists

/-!
# The final verifier of a committed protocol, and its Fiat-Shamir step

Decision record: `paper/decisions/DR-050-final-composition.md`.

The final proof of a committed protocol is a string of field elements: the encodings of the
messages of the committed game `Committed.real`, with each challenge read from a duplex
sponge (`Spec.Transcript.Duplex.GameCompile`). The final verifier is the compiled verifier of
that game.

**What is a parameter.** The committed game ends in the opening argument `argue`, a game with
no verifier defined in Lean, and its messages hold commitments of types that the protocol
names. So the codec `cod` of the committed game is a parameter with them: it encodes the
moves of `argue` and the commitments, and no definition of either is in the tree. The tag,
and the function in place of the permutation, are parameters as well.

* `Committed.finalResult`, `finalVerify`, `finalVerify_eq_true_iff`: **the final verifier**: a function from the seed,
  the statement and the proof string to a verdict.
* `CommitProtocol.ArgueComplete`, `CommitProtocol.real_canEnsure`,
  `Committed.final_complete`: **completeness given a complete opening argument**: if the
  ideal game can be won and the opening argument can be won wherever the ideal check can,
  the final verifier accepts a proof string, on every function in place of the permutation.
* `Committed.final_uniform_le_sim`: **the Fiat-Shamir step over a uniform permutation is a
  theorem**: the compile theorem at the committed game. The simulator is a prover with coins
  and no machine.
* `FinalForged`, `fiat_shamir_fixed`: **the Fiat-Shamir step at one fixed function is a
  hypothesis**, stated for bounded machines over a sampled seed.
* `fiat_shamir_fixed_one`, `fiat_shamir_fixed_false_of_slack`,
  `fiat_shamir_fixed_false_of_neg`, `fiat_shamir_fixed_false_of_adversary`,
  `fiat_shamir_fixed_false_of_no_control`, `fiat_shamir_fixed_false_of_unread`: it holds at
  the error 1 where the class holds a family; a factor below 1, a negative error, one
  adversary, a profile with no control or codes that read no move refute it.
* `exists_forger`, `fiat_shamir_fixed_alone`: **the proposition bounds no machine by
  itself**: for a committed game that accepts everything it holds at the factor 1 and the
  error 0 while a machine prints an accepted proof string with probability 1.
-/

namespace ProtogaLattice.Compression

open scoped BigOperators
open Finset Equiv ProtogaLattice.RoK ProtogaLattice.Protocols.IVC
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FiniteStageAdvance

variable {Key : Type}

section Verifier

variable {V A : Type} {F : Type} [Add F] [Zero F] {r c : ℕ}

/-- **The compiled verifier's result on a proof string**: nothing if the string is no
transcript of the committed game, and otherwise the view and the bit of the opening
argument. `O` answers the forward and the inverse queries. -/
noncomputable def Committed.finalResult (S : Committed Key V A) (key : Key) (tag : Fin c → F)
    (cod : Codec F (S.real key)) (O : PermQuery (Block F r c) → Block F r c)
    (proof : List F) : Option (V × Bool) :=
  (compiledVerify (S.real key) tag cod proof).run O

open Classical in
/-- **The final verifier of a family of committed protocols**: from the seed, the statement
and the proof string to a verdict. It accepts when the compiled verifier of the seed's
committed game reads the string as a transcript whose opening argument accepts and whose
view has the statement.

The opening argument is the field `argue` of each protocol's close and is not defined in
Lean; the codec `cod` encodes its moves and the commitments, and is a parameter with it. -/
noncomputable def finalVerify {V A St : List UInt8 → Type}
    (S : ∀ seed, Committed Key (V seed) (A seed)) (key : List UInt8 → Key)
    (tag : List UInt8 → Fin c → F) (cod : ∀ seed, Codec F ((S seed).real (key seed)))
    (O : PermQuery (Block F r c) → Block F r c) (statement : ∀ seed, V seed → St seed)
    (seed : List UInt8) (stmt : St seed) (proof : List F) : Bool :=
  decide (∃ v, (S seed).finalResult (key seed) (tag seed) (cod seed) O proof = some (v, true) ∧
    statement seed v = stmt)

/-- The final verifier accepts exactly when the compiled verifier returns an accepting bit
with a view that has the statement. -/
theorem finalVerify_eq_true_iff {V A St : List UInt8 → Type}
    (S : ∀ seed, Committed Key (V seed) (A seed)) (key : List UInt8 → Key)
    (tag : List UInt8 → Fin c → F) (cod : ∀ seed, Codec F ((S seed).real (key seed)))
    (O : PermQuery (Block F r c) → Block F r c) (statement : ∀ seed, V seed → St seed)
    (seed : List UInt8) (stmt : St seed) (proof : List F) :
    finalVerify S key tag cod O statement seed stmt proof = true ↔
      ∃ v, (S seed).finalResult (key seed) (tag seed) (cod seed) O proof = some (v, true) ∧
        statement seed v = stmt := by
  classical
  exact decide_eq_true_iff

/-- A prover that can win a game followed by a function of its result can win the game. -/
theorem Game.CanEnsure.of_bind_pure {α β : Type} (f : α → β) (R : β → Prop) :
    ∀ {g : Game α}, (g.bind fun a => .pure (f a)).CanEnsure R → g.CanEnsure fun a => R (f a) := by
  intro g
  induction g with
  | pure a => exact id
  | draw C bad next ih => exact fun ensure c => ih c (ensure c)
  | recv M next ih => exact fun ⟨m, ensure⟩ => ⟨m, ih m ensure⟩

private theorem Game.CanEnsure.exists_result {α : Type} {P : α → Prop} :
    ∀ {g : Game α}, g.CanEnsure P → ∃ a, P a := by
  intro g
  induction g with
  | pure a => exact fun ensure => ⟨a, ensure⟩
  | draw C bad next ih =>
      rename_i _ nonempty
      exact fun ensure => ih (Classical.choice nonempty) (ensure _)
  | recv M next ih => exact fun ⟨m, ensure⟩ => ih m ensure

namespace CommitProtocol

/-- **The opening argument is complete along the honest commitments.** Along every path on
which each commitment is that of its table, wherever the ideal check can be won the opening
argument on the key and the commitments can be won. It is a property of the parameter
`argue` and is not proved of any argument here. -/
def ArgueComplete (key : Key) : {Ts Cs : Type} → CommitProtocol Key V A Ts Cs → Ts → Cs → Prop
  | _, _, close _ check argue, ts, cs =>
      (check ts).CanEnsure (fun a => a.isSome = true) → (argue key cs).CanEnsure (· = true)
  | _, _, draw _ _ next, ts, cs => ∀ c, ArgueComplete key (next c) ts cs
  | _, _, send _ _ _ clear commit next, ts, cs =>
      ∀ m, ArgueComplete key (next (clear ts m)) (ts, m) (cs, commit key m)

/-- **A prover that can win the ideal game can win the committed game**, with a view in `Q`,
when the opening argument is complete: it sends each table's clear part and commitment. -/
theorem real_canEnsure (key : Key) (Q : V → Prop) {Ts Cs : Type}
    (P : CommitProtocol Key V A Ts Cs) :
    ∀ (ts : Ts) (cs : Cs), P.ArgueComplete key ts cs →
      (P.ideal ts).CanEnsure (fun y => IdealAccepts y ∧ Q y.1) →
      (P.real key cs).CanEnsure fun y => RealAccepts y ∧ Q y.1 := by
  induction P with
  | close view check argue =>
      intro ts cs complete ensure
      have checked : (check ts).CanEnsure fun a => a.isSome = true ∧ Q view :=
        Game.CanEnsure.of_bind_pure _ _ ensure
      obtain ⟨_, -, holds⟩ := checked.exists_result
      exact (complete (checked.mono fun _ h => h.1)).bind _ fun ok accepted => ⟨accepted, holds⟩
  | draw C bad next ih =>
      intro ts cs complete ensure c
      exact ih c ts cs (complete c) (ensure c)
  | send M X Com clear commit next ih =>
      intro ts cs complete ensure
      obtain ⟨m, won⟩ := ensure
      exact ⟨(clear ts m, commit key m), ih _ (ts, m) (cs, commit key m) (complete m) won⟩

end CommitProtocol

/-- **Completeness of the final verifier, given a complete opening argument.** If the ideal
game of the protocol can be won with a view in `Q`, and the opening argument is complete
along the honest commitments, then on every function `O` in place of the permutation some
proof string makes the compiled verifier return an accepting bit with a view in `Q`. The
string is the honest prover's (`Game.honestProver`). -/
theorem Committed.final_complete (S : Committed Key V A) (key : Key) (tag : Fin c → F)
    (cod : Codec F (S.real key)) (O : PermQuery (Block F r c) → Block F r c) (Q : V → Prop)
    (complete : S.protocol.ArgueComplete key () ())
    (ensure : (S.protocol.ideal ()).CanEnsure fun y => CommitProtocol.IdealAccepts y ∧ Q y.1) :
    ∃ proof v, S.finalResult key tag cod O proof = some (v, true) ∧ Q v := by
  have won := S.protocol.real_canEnsure key Q () () complete ensure
  obtain ⟨y, result, accepted, holds⟩ := compiledVerify_honest (g := S.real key) won tag cod O
  refine ⟨(honestProver (fun y => CommitProtocol.RealAccepts y ∧ Q y.1) (S.real key) tag
    cod).run O, y.1, ?_, holds⟩
  rw [Committed.finalResult, result]
  exact congrArg some (Prod.ext rfl accepted)

end Verifier

/-! ## The Fiat-Shamir step over a uniform permutation -/

section Uniform

variable {V A : Type} {F : Type} [AddCommGroup F] [Fintype F] [DecidableEq F] {r c : ℕ}
  {tag : Fin c → F} {roots : Finset (Fin c → F)}

open Classical in
/-- **Over a uniform permutation the Fiat-Shamir step of the committed game is a theorem.**
It is `Game.compiled_le_sim` at the committed game. For an adversary of at most `Q` forward
and inverse queries, with `N = Q + calls`, the simulator of the adversary and the compiled
verifier asks at most `N` queries and restores at most `D · N` times, and the share of the
permutations on which the final verifier accepts the adversary's string with a view in `Bad`
is at most `permSlack` times the probability that the committed game accepts the simulator
with a view in `Bad`, plus the capacity collisions of `N` queries.

The simulator is a `CoinRestorer`: its coins are uniform field elements and uniform
preimages under the codec's decoding, it is defined with choice, and no machine that prints
it is given. So this theorem does not put the simulator in a class of bounded machines. -/
theorem Committed.final_uniform_le_sim (S : Committed Key V A) (key : Key)
    (cod : Codec F (S.real key)) {D : ℕ} (positive : Codec.Positive (S.real key) cod)
    (runs : RunsLe D (S.real key) 0) (hr : 0 < r) (htag : tag ∈ roots)
    {Adv : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F)} {Q : ℕ}
    (hA : Adv.QueryBound Q) (hN : Q + calls (S.real key) cod r + 0 ≤ Fintype.card F ^ r)
    (hC : 2 ≤ Fintype.card F ^ c) (Bad : V → Prop) :
    (sim (S.real key) cod tag D (fun b : (List F × Option (V × Bool)) × Unit => b.1.2)
        (compiledThen (S.real key) tag cod Adv fun _ => .pure ())).Asks
          (Q + calls (S.real key) cod r + 0) ∧
      (sim (S.real key) cod tag D (fun b : (List F × Option (V × Bool)) × Unit => b.1.2)
        (compiledThen (S.real key) tag cod Adv fun _ => .pure ())).AtMost
          (D * (Q + calls (S.real key) cod r + 0)) ∧
      (#{σ : Perm (Block F r c) | ∃ v, S.finalResult key tag cod (PermQuery.answer σ)
            (Adv.run (PermQuery.answer σ)) = some (v, true) ∧ Bad v} : ℝ) /
          (Fintype.card (Block F r c)).factorial ≤
        permSlack (Fintype.card (Block F r c)) (Q + calls (S.real key) cod r + 0) *
            Interaction.share (fun σ : Perm (Block F r c) => PermQuery.answer σ)
              ((sim (S.real key) cod tag D
                (fun b : (List F × Option (V × Bool)) × Unit => b.1.2)
                (compiledThen (S.real key) tag cod Adv fun _ => .pure ())).erase [])
              (fun _ _ y => ∃ v, y.2 = some (v, true) ∧ Bad v) +
          ((Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c)
            (Q + calls (S.real key) cod r + 0) : ℚ) : ℝ) := by
  obtain ⟨asks, atMost, bound⟩ := compiled_le_sim (S.real key) cod positive runs hr htag hA
    (post := fun _ => OracleComp.pure ()) (P := 0) (fun _ => .pure _ _) hN hC
    fun b _ => ∃ v, b.1.2 = some (v, true) ∧ Bad v
  refine ⟨asks, atMost, le_trans (div_le_div_of_nonneg_right (Nat.cast_le.mpr (card_le_card ?_))
    (Nat.cast_nonneg _)) (bound.trans (add_le_add (mul_le_mul_of_nonneg_left
      (Interaction.share_mono _ _ ?_) (permSlack_nonneg _ _)) le_rfl))⟩
  · intro σ hσ
    rw [mem_filter] at hσ ⊢
    obtain ⟨v, result, bad⟩ := hσ.2
    have run : ((compiledThen (S.real key) tag cod Adv fun _ => OracleComp.pure ()).run
        (PermQuery.answer σ)).1.2 = some (v, true) := by
      rw [run_compiledThen, run_compiledExperiment]
      exact result
    exact ⟨hσ.1, by rw [run]; rfl, v, run, bad⟩
  · rintro σ tr y ⟨⟨a, result, verdict⟩, ⟨v, accepted, bad⟩, -⟩
    exact ⟨v, by rw [result, ← verdict]; exact accepted, bad⟩

end Uniform

/-! ## The Fiat-Shamir step at one fixed function -/

section Fixed

variable {q : ℕ} {r c : ℕ} {V A : List UInt8 → Type} {α : Type}

/-- **A machine's output is a proof string that the final verifier accepts with a view in
`Bad`.** The output is read by one fixed code: the bits of the 8-byte words of a list of
field elements, as in `OpenSecurity.two_slot_ideal_sponge_collision`. -/
def FinalForged (S : ∀ seed, Committed Key (V seed) (A seed)) (key : List UInt8 → Key)
    (tag : List UInt8 → Fin c → ZMod q)
    (cod : ∀ seed, Codec (ZMod q) ((S seed).real (key seed)))
    (O : PermQuery (Block (ZMod q) r c) → Block (ZMod q) r c) (Bad : ∀ seed, V seed → Prop)
    (seed : List UInt8) (output : List Bool) : Prop :=
  ∃ proof : List (Fin q), output = seedBits (Exec.Duplex.bytesOfElems proof) ∧
    ∃ v, (S seed).finalResult (key seed) (tag seed) (cod seed) O
      (proof.map fun x => ((x : ℕ) : ZMod q)) = some (v, true) ∧ Bad seed v

/-- **The probability that the committed games accept a family of provers with a view in
`Bad`**, over the seed, the tape, the oracle and the coins. -/
noncomputable def acceptedShare {T F Ω : Type} [Fintype Ω]
    (S : ∀ seed, Committed Key (V seed) (A seed)) (key : List UInt8 → Key) (ans : Ω → T → F)
    {tape : ℕ} (prover : CommittedProvers T F S key α tape) (Bad : ∀ seed, V seed → Prop) : ℝ :=
  seedMean tape fun z t => share ans ((prover (List.ofFn z) t).replay [] [])
    fun _ _ y => ∃ v, follow ((S (List.ofFn z)).real (key (List.ofFn z))) y.1 y.2.1 =
      some (v, true) ∧ Bad (List.ofFn z) v

/-- **The Fiat-Shamir step of the committed game at one fixed function, for bounded
machines over a sampled seed.** An assumption, and a heuristic: over a uniform permutation
the step is `Committed.final_uniform_le_sim`, a theorem, and at one fixed function nothing
proves it. The fixed function of a deployment is Poseidon2. A protocol can be built whose
compiled form is broken at every fixed function while its interactive game is sound, so the
proposition is about the named protocol and no general fact.

Named by the statement: a family of protocols, the keys, the tags and the codecs of the
committed games, the function `O`, an event `Bad` of the view, the codes `codes` of the
committed game's provers, two profiles, a number `n` of restorations, a factor `slack` and
an error `fserr`.

The statement: for every machine `Adv` that `attack` admits, some family of
state-restoration provers of the committed games that one machine within `attackC` prints at
`codes`, each with at most `n` restorations, has the following. The probability, over a
uniform 32-byte seed and the machine's tape, that the machine prints a proof string that the
final verifier accepts with a view in `Bad` (`FinalForged`) is at most `slack` times the mean
probability that the committed game accepts the family with a view in `Bad`, plus `fserr`.

How the numbers read against the proved case. Over a uniform permutation, with `Q` queries
of the adversary and `N = Q + calls`: `n` is `D · N`, `slack` is `permSlack` at `N`, and
`fserr` is the capacity collisions of `N` queries. At a fixed function a machine asks no
query, so `n`, `slack` and `fserr` are the statement's own. The proved case gives a
simulator with coins that no machine prints; this proposition asserts a family within
`attackC`, which is more than the proved case shows even over a uniform permutation.

The factor is at least 1 and the error is not negative: both are conjuncts. At a factor
below 1 the statement would bound the machine by less than the committed game's own
probability, and at the factor 0 it would be the bound on the machine outright, with no
bound on the committed game needed. `permSlack` of the proved case is at least 1.

Scope. It holds at `fserr = 1` where the class holds a family
(`fiat_shamir_fixed_one`). It is false at a factor below 1 and at a negative error
(`fiat_shamir_fixed_false_of_slack`, `fiat_shamir_fixed_false_of_neg`). One admitted machine
that wins more often than `slack` times the accepting probability (`acceptedShare`) of every
family of the class plus `fserr` refutes it (`fiat_shamir_fixed_false_of_adversary`), and so
does a profile `attackC` with no control, given an admitted machine
(`fiat_shamir_fixed_false_of_no_control`). By itself it bounds no machine: for a committed
game that accepts everything it holds at the factor 1 and the error 0 while a machine forges
with probability 1 (`fiat_shamir_fixed_alone`). The bound is a mean over seeds. The codes
are a parameter; at codes that read no move the class is empty and the statement is false
where `attack` admits a machine (`fiat_shamir_fixed_false_of_unread`). -/
def fiat_shamir_fixed (S : ∀ seed, Committed Key (V seed) (A seed)) (key : List UInt8 → Key)
    (tag : List UInt8 → Fin c → ZMod q)
    (cod : ∀ seed, Codec (ZMod q) ((S seed).real (key seed)))
    (O : PermQuery (Block (ZMod q) r c) → Block (ZMod q) r c) (Bad : ∀ seed, V seed → Prop)
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c)
      ((S seed).real (key seed)) α)
    (attack attackC : MachineProfile) (n : ℕ) (slack fserr : ℝ) : Prop :=
  1 ≤ slack ∧ 0 ≤ fserr ∧ ∀ (bits : ℕ → ℕ) (Adv : Run bits), attack.Admits bits Adv →
    ∃ (tape : ℕ) (prover : CommittedProvers (PermQuery (Block (ZMod q) r c))
        (Block (ZMod q) r c) S key α tape),
      Restorer.Prints (g := fun seed => (S seed).real (key seed)) attackC tape codes prover ∧
      (∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost n) ∧
      ((evidenceChance 32 Adv (FinalForged S key tag cod O Bad) : ℚ) : ℝ) ≤
        slack * acceptedShare S key (fun _ : Unit => O) prover Bad + fserr

theorem evidenceChance_le_one {bits : ℕ → ℕ} (n : ℕ) (Adv : Run bits)
    (wins : List UInt8 → List Bool → Prop) : evidenceChance n Adv wins ≤ 1 := by
  classical
  unfold evidenceChance
  have card : (0 : ℚ) < Fintype.card (Fin n → UInt8) := by exact_mod_cast Fintype.card_pos
  rw [div_le_one card]
  refine (Finset.sum_le_sum fun z _ => ?_).trans_eq
    (by simp : ∑ _z : Fin n → UInt8, (1 : ℚ) = Fintype.card (Fin n → UInt8))
  dsimp only
  rw [div_le_one (by positivity)]
  have le := Finset.card_le_univ
    (univ.filter fun t => wins (List.ofFn z) (Adv (seedBits (List.ofFn z)) t))
  rw [Fintype.card_fun, Fintype.card_bool, Fintype.card_fin] at le
  exact_mod_cast le

variable {S : ∀ seed, Committed Key (V seed) (A seed)} {key : List UInt8 → Key}
  {tag : List UInt8 → Fin c → ZMod q} {cod : ∀ seed, Codec (ZMod q) ((S seed).real (key seed))}
  {O : PermQuery (Block (ZMod q) r c) → Block (ZMod q) r c} {Bad : ∀ seed, V seed → Prop}
  {codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c)
    ((S seed).real (key seed)) α}
  {attack attackC : MachineProfile} {n : ℕ}

/-- **The proposition holds at the error 1** where one machine within `attackC` prints a
family with at most `n` restorations, at every factor that is at least 1. -/
theorem fiat_shamir_fixed_one {tape : ℕ}
    (prover : CommittedProvers (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c) S key α
      tape)
    (prints : Restorer.Prints (g := fun seed => (S seed).real (key seed)) attackC tape codes
      prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost n)
    {slack : ℝ} (hslack : 1 ≤ slack) :
    fiat_shamir_fixed S key tag cod O Bad codes attack attackC n slack 1 :=
  ⟨hslack, zero_le_one, fun _ Adv _ => ⟨tape, prover, prints, atMost,
    (show ((evidenceChance 32 Adv (FinalForged S key tag cod O Bad) : ℚ) : ℝ) ≤ 1 by
      exact_mod_cast evidenceChance_le_one 32 Adv _).trans
      (le_add_of_nonneg_left (mul_nonneg (zero_le_one.trans hslack)
        ((seedMean_const tape 0).ge.trans (seedMean_mono fun _ _ => share_nonneg _ _ _))))⟩⟩

/-- **The proposition is false at a factor below 1.** -/
theorem fiat_shamir_fixed_false_of_slack {slack fserr : ℝ} (below : slack < 1) :
    ¬ fiat_shamir_fixed S key tag cod O Bad codes attack attackC n slack fserr :=
  fun holds => absurd holds.1 (not_le.mpr below)

/-- **The proposition is false at a negative error.** -/
theorem fiat_shamir_fixed_false_of_neg {slack fserr : ℝ} (negative : fserr < 0) :
    ¬ fiat_shamir_fixed S key tag cod O Bad codes attack attackC n slack fserr :=
  fun holds => absurd holds.2.1 (not_le.mpr negative)

/-- **What refutes the proposition**: one admitted machine whose probability is not at most
`slack` times the accepting probability of any family of the class, plus `fserr`. -/
theorem fiat_shamir_fixed_false_of_adversary {slack fserr : ℝ} {bits : ℕ → ℕ} {Adv : Run bits}
    (admitted : attack.Admits bits Adv)
    (beats : ∀ (tape : ℕ) (prover : CommittedProvers (PermQuery (Block (ZMod q) r c))
        (Block (ZMod q) r c) S key α tape),
      Restorer.Prints (g := fun seed => (S seed).real (key seed)) attackC tape codes prover →
      (∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost n) →
      ¬ ((evidenceChance 32 Adv (FinalForged S key tag cod O Bad) : ℚ) : ℝ) ≤
        slack * acceptedShare S key (fun _ : Unit => O) prover Bad + fserr) :
    ¬ fiat_shamir_fixed S key tag cod O Bad codes attack attackC n slack fserr := fun holds => by
  obtain ⟨tape, prover, prints, atMost, le⟩ := holds.2.2 bits Adv admitted
  exact beats tape prover prints atMost le

/-- **The proposition is false at a profile `attackC` with no control**, where `attack`
admits a machine: no family is printed within such a profile. -/
theorem fiat_shamir_fixed_false_of_no_control {slack fserr : ℝ} {bits : ℕ → ℕ} {Adv : Run bits}
    (admitted : attack.Admits bits Adv) (tape time : Polynomial ℕ) :
    ¬ fiat_shamir_fixed S key tag cod O Bad codes attack ⟨0, tape, time⟩ n slack fserr :=
  fun holds => by
    obtain ⟨_, prover, prints, -⟩ := holds.2.2 bits Adv admitted
    exact Restorer.not_prints_of_no_control tape time _ codes prover prints

/-- Every prover has a move at its root. -/
theorem Restorer.plays_root {T F β : Type} {g : Game β} (X : Restorer T F g α) :
    ∃ m, Restorer.Plays X [] m := by
  cases X with
  | query t k => exact ⟨_, .query t k⟩
  | restore p next => exact ⟨_, .restore p next⟩
  | name p a => exact ⟨_, .name p a⟩

/-- **No family is printed at codes that read no move**, within any profile. -/
theorem Restorer.not_prints_of_no_move {T F : Type} {β : List UInt8 → Type}
    {g : ∀ seed, Game (β seed)} (profile : MachineProfile) (tape : ℕ)
    (view : ∀ seed, List (Restorer.Event F (g seed)) → List Bool)
    (prover : ∀ seed, (Fin tape → Bool) → Restorer T F (g seed) α) :
    ¬ Restorer.Prints profile tape (fun seed => ⟨view seed, fun _ => none⟩) prover := by
  rintro ⟨-, play, -, reads⟩
  obtain ⟨m, plays⟩ := Restorer.plays_root (prover (List.ofFn fun _ => 0) fun _ => false)
  exact absurd (reads (fun _ => 0) (fun _ => false) [] m plays) (by simp)

/-- **The proposition is false at codes that read no move**, where `attack` admits a
machine: the class of the committed game's provers is empty. -/
theorem fiat_shamir_fixed_false_of_unread {slack fserr : ℝ} {bits : ℕ → ℕ} {Adv : Run bits}
    (admitted : attack.Admits bits Adv)
    (view : ∀ seed, List (Restorer.Event (Block (ZMod q) r c) ((S seed).real (key seed))) →
      List Bool) :
    ¬ fiat_shamir_fixed S key tag cod O Bad (α := α) (fun seed => ⟨view seed, fun _ => none⟩)
      attack attackC n slack fserr := fun holds => by
  obtain ⟨_, prover, prints, -⟩ := holds.2.2 bits Adv admitted
  exact Restorer.not_prints_of_no_move attackC _ view prover prints

/-- **Where the proposition holds and `attack` admits a machine, the class of the committed
game's provers holds a family.** -/
theorem fiat_shamir_fixed.class_nonempty {slack fserr : ℝ} {bits : ℕ → ℕ} {Adv : Run bits}
    (holds : fiat_shamir_fixed S key tag cod O Bad codes attack attackC n slack fserr)
    (admitted : attack.Admits bits Adv) :
    ∃ (tape : ℕ) (prover : CommittedProvers (PermQuery (Block (ZMod q) r c))
        (Block (ZMod q) r c) S key α tape),
      Restorer.Prints (g := fun seed => (S seed).real (key seed)) attackC tape codes prover ∧
      ∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost n := by
  obtain ⟨tape, prover, prints, atMost, -⟩ := holds.2.2 bits Adv admitted
  exact ⟨tape, prover, prints, atMost⟩

theorem evidenceChance_eq_one {bits : ℕ → ℕ} (n : ℕ) (Adv : Run bits)
    (wins : List UInt8 → List Bool → Prop)
    (all : ∀ (z : Fin n → UInt8) (t : Fin (bits (seedBits (List.ofFn z)).length) → Bool),
      wins (List.ofFn z) (Adv (seedBits (List.ofFn z)) t)) :
    evidenceChance n Adv wins = 1 := by
  classical
  unfold evidenceChance
  have each : ∀ z : Fin n → UInt8,
      ((univ.filter fun t => wins (List.ofFn z) (Adv (seedBits (List.ofFn z)) t)).card : ℚ) /
        2 ^ bits (seedBits (List.ofFn z)).length = 1 := fun z => by
    rw [filter_true_of_mem fun t _ => all z t, card_univ, Fintype.card_fun, Fintype.card_bool,
      Fintype.card_fin]
    push_cast
    exact div_self (by positivity)
  have card : (Fintype.card (Fin n → UInt8) : ℚ) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  simp only [each, sum_const, card_univ, nsmul_eq_mul, mul_one]
  exact div_self card

/-- **An accepted proof string with a view in `Bad` is a forgery**, printed as the bits of
the 8-byte words of its elements. -/
theorem FinalForged.of_accepted [NeZero q] {seed : List UInt8} {proof : List (ZMod q)}
    {v : V seed}
    (accepted : (S seed).finalResult (key seed) (tag seed) (cod seed) O proof = some (v, true))
    (bad : Bad seed v) :
    FinalForged S key tag cod O Bad seed
      (seedBits (Exec.Duplex.bytesOfElems (proof.map fun x => (⟨x.val, ZMod.val_lt x⟩ : Fin q)))) := by
  refine ⟨_, rfl, v, Eq.trans (congrArg _ ?_) accepted, bad⟩
  clear accepted
  induction proof with
  | nil => rfl
  | cons x xs ih =>
      simp only [List.map_cons] at ih ⊢
      exact congrArg₂ List.cons (ZMod.natCast_zmod_val x) ih

/-- **A machine that prints an accepted proof string at every seed.** If at every seed some
proof string makes the final verifier accept with a view in `Bad`, then one machine within
some profile prints such a string with probability 1. The machine is a table of one string
for each seed, and the profile's control pays for the table. -/
theorem exists_forger [NeZero q]
    (forgeable : ∀ z : Fin 32 → UInt8, ∃ (proof : List (ZMod q)) (v : V (List.ofFn z)),
      (S (List.ofFn z)).finalResult (key (List.ofFn z)) (tag (List.ofFn z)) (cod (List.ofFn z))
        O proof = some (v, true) ∧ Bad (List.ofFn z) v) :
    ∃ (profile : MachineProfile) (Adv : Run fun _ => 0), profile.Admits (fun _ => 0) Adv ∧
      evidenceChance 32 Adv (FinalForged S key tag cod O Bad) = 1 := by
  classical
  choose proof v accepted using forgeable
  let toFin : ZMod q → Fin q := fun x => ⟨x.val, ZMod.val_lt x⟩
  let output : (Fin 32 → UInt8) → List Bool := fun z =>
    seedBits (Exec.Duplex.bytesOfElems ((proof z).map toFin))
  obtain ⟨N, hN⟩ : ∃ N, ∀ z : Fin 32 → UInt8, (seedBits (List.ofFn z)).length ≤ N :=
    ⟨univ.sup fun z : Fin 32 → UInt8 => (seedBits (List.ofFn z)).length,
      fun z => le_sup (f := fun z : Fin 32 → UInt8 => (seedBits (List.ofFn z)).length)
        (mem_univ z)⟩
  let table : Prefix N → List Bool := fun x =>
    if h : ∃ z : Fin 32 → UInt8, seedBits (List.ofFn z) = x.val then output h.choose else []
  refine ⟨_, _, table_admitted table,
    evidenceChance_eq_one 32 _ (FinalForged S key tag cod O Bad) fun z _ => ?_⟩
  have whole : (take N (seedBits (List.ofFn z))).val = seedBits (List.ofFn z) :=
    List.take_of_length_le (hN z)
  have hit : ∃ z' : Fin 32 → UInt8,
      seedBits (List.ofFn z') = (take N (seedBits (List.ofFn z))).val := ⟨z, whole.symm⟩
  have same : hit.choose = z :=
    Restorer.seedBits_ofFn_injective (hit.choose_spec.trans whole)
  have printed : table (take N (seedBits (List.ofFn z))) = output z := by
    simp only [table]
    rw [dite_eq_left hit, same]
  exact printed ▸ FinalForged.of_accepted (accepted z).1 (accepted z).2

end Fixed

/-! ## The proposition bounds nothing by itself -/

section Alone

variable {q r c : ℕ} [NeZero q]

/-- **The Fiat-Shamir proposition bounds no machine by itself.** For the protocol whose
opening argument accepts everything (`Committed.accepting`), on every function `O`, there
are a codec, codes and two profiles at which the proposition holds at the factor 1 and the
error 0, while a machine that `attack` admits prints an accepted proof string with
probability 1. So the bound of a composition comes from the bound on the committed game,
which this proposition does not give. -/
theorem fiat_shamir_fixed_alone (k : Key) (tag : Fin c → ZMod q)
    (O : PermQuery (Block (ZMod q) r c) → Block (ZMod q) r c) :
    ∃ (cod : Codec (ZMod q) ((Committed.accepting Key).real k))
      (codes : Restorer.Codes (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c)
        ((Committed.accepting Key).real k) Unit)
      (attack attackC : MachineProfile) (Adv : Run fun _ => 0),
      attack.Admits (fun _ => 0) Adv ∧
      fiat_shamir_fixed (fun _ => Committed.accepting Key) (fun _ => k) (fun _ => tag)
        (fun _ => cod) O (fun _ _ => True) (fun _ => codes) attack attackC 0 1 0 ∧
      evidenceChance 32 Adv (FinalForged (fun _ => Committed.accepting Key) (fun _ => k)
        (fun _ => tag) (fun _ => cod) O fun _ _ => True) = 1 := by
  let cod : Codec (ZMod q) ((Committed.accepting Key).real k) :=
    ⟨0, ⟨fun _ _ => 0, fun _ _ _ => Subsingleton.elim (α := Unit × Unit) _ _⟩, fun _ => ()⟩
  let codes : Restorer.Codes (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c)
      ((Committed.accepting Key).real k) Unit :=
    ⟨fun _ => [], fun _ => some (.name (Committed.acceptingPath k) ())⟩
  have won : ((Committed.accepting Key).real k).CanEnsure fun y => y.2 = true :=
    ⟨((), ()), rfl⟩
  obtain ⟨y, result, accepted⟩ := compiledVerify_honest won tag cod O
  obtain ⟨attack, Adv, admitted, forged⟩ := exists_forger
    (S := fun _ => Committed.accepting Key) (key := fun _ => k) (tag := fun _ => tag)
    (cod := fun _ => cod) (O := O) (Bad := fun _ _ => True)
    fun _ => ⟨_, y.1, by
      rw [Committed.finalResult, result]
      exact congrArg some (Prod.ext rfl accepted), trivial⟩
  obtain ⟨attackC, prints⟩ := (Committed.accepting Key).machineClass_exists_name
    (T := PermQuery (Block (ZMod q) r c)) (F := Block (ZMod q) r c) (fun _ => k)
    (fun _ => codes) (fun _ => Committed.acceptingPath k) () fun _ => ⟨[], rfl⟩
  refine ⟨cod, codes, attack, attackC, Adv, admitted, ⟨le_rfl, le_rfl, fun _ Adv' _ =>
    ⟨0, Committed.acceptingProver _ _ (fun _ => k) (), prints, fun _ _ => .name _ _ _, ?_⟩⟩,
    forged⟩
  have one : acceptedShare (fun _ => Committed.accepting Key) (fun _ => k) (fun _ : Unit => O)
      (Committed.acceptingProver (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c)
        (fun _ => k) ()) (fun _ _ => True) = 1 :=
    seedMean_eq fun _ _ => share_done _ _ fun _ => ⟨(), rfl, trivial⟩
  rw [one, mul_one, add_zero]
  exact_mod_cast evidenceChance_le_one 32 Adv' _

end Alone

end ProtogaLattice.Compression
