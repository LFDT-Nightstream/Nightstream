import ProtogaLattice.Proofs.Compression.Opening.IdealPermutation
import ProtogaLattice.Proofs.Compression.Opening.ByteVerifier

/-!
# The final verifier on bytes in the ideal-permutation model

Decision record: `paper/decisions/DR-052-two-slot-ivc-sound.md`, section 11.

`Row.FiatShamir` assumes the Fiat-Shamir step of the verifier on bytes at the fixed
Poseidon2 permutation and the row's fixed channel. Here both transcripts are ideal: the
outer permutation is uniform, the opening verifier's channel is a function of a uniform
inner oracle, and the adversary is an oracle computation with a count of its queries of
each.

* `TwoOracle`, `TwoOracle.run`, `TwoOracle.fixInner`, `TwoOracle.Queries`,
  `TwoOracle.run_fixInner`, `TwoOracle.queryBound_fixInner`: a computation with two oracles
  and separate counts.
* `OpeningInstance.Row.AcceptsOn`: the verifier's relation on any function in place of the
  outer permutation.
* `OpeningInstance.IdealRow`, `IdealRow.at`, `IdealRow.verify`, `IdealRow.Break`,
  `IdealRow.break_iff`: **a row whose channel is a function of an inner oracle**, and its
  verifier at an outer permutation and an inner oracle.
* `OpeningInstance.IdealAdversary`, `IdealAdversary.Queries`, `IdealRow.chance`: **the
  adversary and the probability of the game.**
* `IdealRow.hybrid`, `IdealRow.hybridShare`, `IdealRow.chance_le_hybrid`: **the outer step
  at a row**: the game's probability is at most `permSlack` times the probability of the
  hybrid game, plus the capacity collisions. Proved, for an adversary with no advice.
* `IdealRow.InnerStep`: **the inner step, a hypothesis**: from the hybrid game to the
  committed game.
* `acceptedShare_le_of_table`: the bound on the committed game from the opening assumption,
  the lift and the table game, on any oracle space.
* `IdealRow.idealBound`, `IdealRow.ideal_composition`: **the conditional end-to-end bound
  in the ideal-permutation model.**
* `IdealRow.AdviceStep`: the same bound for an adversary with advice, a proposition that
  nothing here proves.
-/

namespace ProtogaLattice.Compression

open ProtogaLattice.RoK

/-- **A computation with two oracles.** It asks the outer oracle, or the inner one, or
returns. -/
inductive TwoOracle (T₁ F₁ T₂ F₂ α : Type) : Type where
  | pure (a : α) : TwoOracle T₁ F₁ T₂ F₂ α
  | outer (t : T₁) (k : F₁ → TwoOracle T₁ F₁ T₂ F₂ α) : TwoOracle T₁ F₁ T₂ F₂ α
  | inner (t : T₂) (k : F₂ → TwoOracle T₁ F₁ T₂ F₂ α) : TwoOracle T₁ F₁ T₂ F₂ α

namespace TwoOracle

variable {T₁ F₁ T₂ F₂ α : Type}

/-- The result on two oracle tables. -/
def run : TwoOracle T₁ F₁ T₂ F₂ α → (T₁ → F₁) → (T₂ → F₂) → α
  | .pure a, _, _ => a
  | .outer t k, O₁, O₂ => (k (O₁ t)).run O₁ O₂
  | .inner t k, O₁, O₂ => (k (O₂ t)).run O₁ O₂

/-- **The computation with its inner queries answered from a table**: a computation with
the outer oracle only. -/
def fixInner (O₂ : T₂ → F₂) : TwoOracle T₁ F₁ T₂ F₂ α → OracleComp T₁ F₁ α
  | .pure a => .pure a
  | .outer t k => .query t fun u => (k u).fixInner O₂
  | .inner t k => (k (O₂ t)).fixInner O₂

/-- **Every path asks at most `Q₁` outer queries and at most `Q₂` inner queries.** -/
inductive Queries : TwoOracle T₁ F₁ T₂ F₂ α → ℕ → ℕ → Prop
  | pure (a : α) (Q₁ Q₂ : ℕ) : Queries (.pure a) Q₁ Q₂
  | outer {t : T₁} {k : F₁ → TwoOracle T₁ F₁ T₂ F₂ α} {Q₁ Q₂ : ℕ}
      (h : ∀ u, Queries (k u) Q₁ Q₂) : Queries (.outer t k) (Q₁ + 1) Q₂
  | inner {t : T₂} {k : F₂ → TwoOracle T₁ F₁ T₂ F₂ α} {Q₁ Q₂ : ℕ}
      (h : ∀ u, Queries (k u) Q₁ Q₂) : Queries (.inner t k) Q₁ (Q₂ + 1)

theorem run_fixInner (O₁ : T₁ → F₁) (O₂ : T₂ → F₂) :
    ∀ A : TwoOracle T₁ F₁ T₂ F₂ α, (A.fixInner O₂).run O₁ = A.run O₁ O₂
  | .pure _ => rfl
  | .outer t k => run_fixInner O₁ O₂ (k (O₁ t))
  | .inner t k => run_fixInner O₁ O₂ (k (O₂ t))

/-- **With its inner queries answered from a table, the computation asks its outer
queries.** -/
theorem queryBound_fixInner (O₂ : T₂ → F₂) {A : TwoOracle T₁ F₁ T₂ F₂ α} {Q₁ Q₂ : ℕ}
    (h : A.Queries Q₁ Q₂) : (A.fixInner O₂).QueryBound Q₁ := by
  induction h with
  | pure a Q₁ Q₂ => exact .pure a Q₁
  | outer _ ih => exact .query ih
  | inner _ ih => exact ih (O₂ _)

end TwoOracle

section Table

open scoped BigOperators
open Finset ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction

variable {Key T F α α' Sol Ω : Type} [Fintype Ω] [Nonempty Ω] {V A : List UInt8 → Type}
  {S : ∀ seed, Committed Key (V seed) (A seed)} {key : List UInt8 → Key} {ans : Ω → T → F}
  {BadV : ∀ seed, V seed → Prop} {BadA : ∀ seed, A seed → Prop}
  {codes : ∀ seed, Restorer.Codes T F ((S seed).real (key seed)) α}
  {G : ∀ seed, Game (Option (A seed))} {codesT : ∀ seed, Restorer.Codes T F (G seed) α'}
  {rel : ∀ seed, (S seed).protocol.Relaxation} {Solves : Key → Sol → Prop}
  {E : PathExtractor S key α Sol} {δ : MachineProfile → ℕ → ℝ}
  {attackC attackT : MachineProfile}

/-- **The bound on the committed game from the opening assumption, the lift and the table
game, on any oracle space.** It is the part of `byte_composition` after the Fiat-Shamir
step, with the oracle `ans` over a space `Ω` in place of one fixed function. For a family
of provers of the committed games that one machine within `attackC` prints, with at most
`n` restorations, the probability that the committed games accept with a view in `BadV` is
at most the opening argument's error, the kernel term, the table game's bound and the
lift's error. -/
theorem acceptedShare_le_of_table {n m tree : ℕ} {εopen δsetup table lifterr : ℝ}
    {es : List ℝ}
    (opening : two_checkpoint_opening_assumption S key ans rel Solves tree εopen δsetup codes δ
      E)
    (hes : ∀ e ∈ es, 0 ≤ e) (shape : ∀ seed, (S seed).InShapeAt 1)
    (cost : ∀ seed x m, ((S seed).idealAt x m).StageCostLe es)
    (lift : explained_path_lift S key ans rel E G BadA codes codesT attackC attackT n m
      lifterr)
    (sound : ∀ (tape : ℕ) (prover : ∀ seed, (Fin tape → Bool) → Restorer T F (G seed) α'),
      Restorer.Prints (g := G) attackT tape codesT prover →
      (∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost m) →
      tableShare G ans BadA prover ≤ table)
    (agree : ∀ seed (z : (S seed).Run (key seed) α × (S seed).PathOut Sol × ℕ) y,
      Committed.PathExplained (rel seed) (key seed) z y → BadV seed y.1 → BadA seed y.2)
    {tape : ℕ} (prover : CommittedProvers T F S key α tape)
    (prints : Restorer.Prints (g := fun seed => (S seed).real (key seed)) attackC tape codes
      prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost n) :
    acceptedShare S key ans prover BadV ≤
      ((n + 1 : ℕ) * (εopen + es.sum) + δsetup) + δ attackC n + table + lifterr := by
  have accepted := (opening es hes shape cost).accepted BadV attackC prover prints atMost
  obtain ⟨tape', lifted, printsT, atMostT, lifts⟩ := lift.2.2 tape prover prints atMost
  have explained : pathShare S key ans prover E (fun seed z =>
      ∃ y, Committed.PathExplained (rel seed) (key seed) z y ∧ BadV seed y.1) ≤
      explainedShare S key ans rel E BadA prover :=
    seedMean_mono fun z t => share_mono _ _ fun _ _ y ⟨w, path, bad⟩ =>
      ⟨w, path, agree _ _ _ path bad⟩
  have tables := sound tape' lifted printsT atMostT
  have := accepted.trans (add_le_add le_rfl (explained.trans lifts))
  unfold acceptedShare
  push_cast at this ⊢
  linarith

/-- **The mean over the seed and the tape of an affine function.** -/
theorem seedMean_affine (tape : ℕ) (f : (Fin 32 → UInt8) → (Fin tape → Bool) → ℝ) (a b : ℝ) :
    seedMean tape (fun z t => a * f z t + b) = a * seedMean tape f + b := by
  unfold seedMean
  simp only [Finset.expect_add_distrib, ← Finset.mul_expect, Finset.expect_const,
    Finset.univ_nonempty]

end Table

end ProtogaLattice.Compression

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open scoped BigOperators
open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame ProtogaLattice.Exec.IVC.Lane

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  [NeZero N] {K : Type} [Field K] [DecidableEq K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {E Shown : Type} [Field E] [Fintype E] [DecidableEq E]
  [Algebra E K]
  {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
  {σ : Perm (Block (ZMod q) rt cp)}

namespace OpeningInstance

variable {Paths : ∀ seed, (∀ kind, Fin (Ds seed kind).queries → Fin ν → Bool) →
    (R seed).CloseTranscript (Ds seed) E → Prop}
  {S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E (Paths seed)}
  {A : ∀ seed, (S seed).Argued} {sized : Shown → Prop}

open OpeningVerifier OpeningFinalProof OpeningStream

/-- **The final verifier's relation on any function in place of the outer permutation.**
`Row.Accepts` is this relation at the permutation `σ` of the instance. -/
def Row.AcceptsOn (P : Row A sized)
    (O : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp) (limit : ℕ)
    (seed : List UInt8) : List UInt8 → (A seed).FineView → Prop :=
  withinLimit limit (twoTranscriptAccepts P.format (P.outer seed) (fixedKey P.key seed)
    (P.tag seed) (P.outerCodec seed) O (P.elements seed))

theorem Row.accepts_eq_acceptsOn (P : Row A sized) (limit : ℕ) (seed : List UInt8) :
    P.Accepts limit seed = P.AcceptsOn (answer σ) limit seed :=
  rfl

/-- **A row whose opening channel is a function of an inner oracle.** It is a row with one
field replaced: in place of the one channel `Row.channel`, a channel for each value of an
inner oracle, which is drawn uniformly from the finite type `Inner`. The adversary asks the
inner oracle through `reply`. At the pinned verifier the inner oracle is a permutation of
the Keccak state, a query is a forward or inverse call, and the channel is the duplex of
rate 136 on that permutation; nothing here says so, and each field is an interface. The
field `channel` of `row` is not read. -/
structure IdealRow (A : ∀ seed, (S seed).Argued) (sized : Shown → Prop) where
  row : Row A sized
  Inner : Type
  finite : Fintype Inner
  inhabited : Nonempty Inner
  Query : Type
  Reply : Type
  reply : Inner → Query → Reply
  channel : Inner → Channel row.State

namespace IdealRow

instance (P : IdealRow A sized) : Fintype P.Inner := P.finite

instance (P : IdealRow A sized) : Nonempty P.Inner := P.inhabited

variable (P : IdealRow A sized)

/-- The row at a value of the inner oracle. -/
def on (inner : P.Inner) : Row A sized :=
  { P.row with channel := P.channel inner }

open Classical in
/-- **The final verifier at an outer permutation and an inner oracle.** It is `Row.verify`
with the outer transcript on `outer` and the opening verifier on the channel of `inner`. -/
noncomputable def verify (outer : Perm (Block (ZMod q) rt cp)) (inner : P.Inner) (limit : ℕ)
    (seed : List UInt8) (stmt : Claim (R seed).types Unit) (bytes : List UInt8) : Bool :=
  decide (∃ v, (P.on inner).AcceptsOn (answer outer) limit seed bytes v ∧
    DirectCloseCoin.Argued.FineView.statement (A seed) v = some stmt)

/-- **A byte string that the final verifier accepts for a statement with no valid run of the
application**, at an outer permutation and an inner oracle. -/
def Break (outer : Perm (Block (ZMod q) rt cp)) (inner : P.Inner) (limit : ℕ)
    (seed : List UInt8) (bytes : List UInt8) : Prop :=
  ∃ stmt : Claim (R seed).types Unit, P.verify outer inner limit seed stmt bytes = true ∧
    (R seed).NoValidRun stmt

theorem break_iff (outer : Perm (Block (ZMod q) rt cp)) (inner : P.Inner) (limit : ℕ)
    (seed : List UInt8) (bytes : List UInt8) :
    P.Break outer inner limit seed bytes ↔
      ∃ v, (P.on inner).AcceptsOn (answer outer) limit seed bytes v ∧
        Argued.FinalBad A seed v := by
  classical
  constructor
  · rintro ⟨stmt, verified, bad⟩
    obtain ⟨v, accepted, statement⟩ := decide_eq_true_iff.mp verified
    exact ⟨v, accepted, stmt, statement, bad⟩
  · rintro ⟨v, accepted, stmt, statement, bad⟩
    exact ⟨stmt, decide_eq_true_iff.mpr ⟨v, accepted, statement⟩, bad⟩

end IdealRow

/-- **An adversary of the ideal-permutation model**, with `advice` bits of advice and `tape`
coins.

* `hint`: the advice, any function of the outer permutation and the inner oracle. It does
  not read the seed.
* `run`: from the advice, the seed and the coins, a computation that asks the outer
  permutation forward and inverse queries and the inner oracle its queries, and prints a
  byte string.

Nothing bounds what the adversary computes between queries. -/
structure IdealAdversary (P : IdealRow A sized) (advice tape : ℕ) where
  hint : Perm (Block (ZMod q) rt cp) → P.Inner → Fin advice → Bool
  run : (Fin advice → Bool) → List UInt8 → (Fin tape → Bool) →
    TwoOracle (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) P.Query P.Reply
      (List UInt8)

namespace IdealAdversary

variable {P : IdealRow A sized} {advice tape : ℕ}

/-- **The adversary asks at most `outer` queries of the outer permutation and at most
`inner` of the inner oracle**, on every advice, seed, coins and path. -/
def Queries (Adv : IdealAdversary P advice tape) (outer inner : ℕ) : Prop :=
  ∀ a seed coins, (Adv.run a seed coins).Queries outer inner

/-- The string that the adversary prints. -/
def output (Adv : IdealAdversary P advice tape) (outer : Perm (Block (ZMod q) rt cp))
    (inner : P.Inner) (seed : List UInt8) (coins : Fin tape → Bool) : List UInt8 :=
  (Adv.run (Adv.hint outer inner) seed coins).run (answer outer) (P.reply inner)

end IdealAdversary

namespace IdealRow

variable (P : IdealRow A sized)

open Classical in
/-- **The probability that the final verifier accepts the adversary's string with a view in
`Bad`**, in the game of the ideal-permutation model. A 32-byte seed, the adversary's coins,
the inner oracle and the outer permutation are uniform and independent. The adversary gets
its advice, the seed and its coins, asks its queries and prints a byte string. -/
noncomputable def viewChance (Bad : ∀ seed, (A seed).FineView → Prop) (limit : ℕ)
    {advice tape : ℕ} (Adv : IdealAdversary P advice tape) : ℝ :=
  seedMean tape fun z coins => 𝔼 inner : P.Inner,
    (#{outer : Perm (Block (ZMod q) rt cp) | ∃ v,
        (P.on inner).AcceptsOn (answer outer) limit (List.ofFn z)
          (Adv.output outer inner (List.ofFn z) coins) v ∧ Bad (List.ofFn z) v} : ℝ) /
      (Fintype.card (Block (ZMod q) rt cp)).factorial

open Classical in
/-- **The probability of the game of the ideal-permutation model.** A 32-byte seed, the
adversary's coins, the inner oracle and the outer permutation are uniform and independent.
The adversary gets its advice, the seed and its coins, asks its queries and prints a byte
string. It wins when the final verifier at the two oracles accepts the string for a
statement with no valid run (`IdealRow.Break`). The denominator is the number of
permutations of the outer state. -/
noncomputable def chance (limit : ℕ) {advice tape : ℕ} (Adv : IdealAdversary P advice tape) :
    ℝ :=
  seedMean tape fun z coins => 𝔼 inner : P.Inner,
    (#{outer : Perm (Block (ZMod q) rt cp) |
        P.Break outer inner limit (List.ofFn z) (Adv.output outer inner (List.ofFn z) coins)} :
      ℝ) / (Fintype.card (Block (ZMod q) rt cp)).factorial

open Classical in
/-- **The game's probability is that of an accepted view whose statement has no valid
run.** -/
theorem chance_eq_viewChance (limit : ℕ) {advice tape : ℕ}
    (Adv : IdealAdversary P advice tape) :
    P.chance limit Adv = P.viewChance (Argued.FinalBad A) limit Adv := by
  unfold chance viewChance
  refine congrArg (seedMean tape) (funext fun z => funext fun coins =>
    Finset.expect_congr rfl fun inner _ => ?_)
  refine congrArg (fun s : Finset (Perm (Block (ZMod q) rt cp)) => (#s : ℝ) / _)
    (Finset.filter_congr fun outer _ => P.break_iff outer inner limit _ _)

/-- **A class of adversaries with no advice.** The model bounds an adversary's queries and
not what it computes between them. A hypothesis about a bounded machine, such as the kernel
term or the bound of the table game, cannot hold for every adversary of a query count, so
each statement is for the adversaries of a class. -/
abbrev Class : Type :=
  ∀ tape : ℕ, IdealAdversary P 0 tape → Prop

/-- **Every adversary of the class, with no advice and at most `outer` and `inner` queries,
wins with probability at most `bound`.** -/
def Sound (admits : P.Class) (limit outer inner : ℕ) (bound : ℝ) : Prop :=
  ∀ (tape : ℕ) (Adv : IdealAdversary P 0 tape), admits tape Adv → Adv.Queries outer inner →
    P.chance limit Adv ≤ bound

/-- **The final verifier accepts some string at every 32-byte seed, on every outer
permutation and every inner oracle.** The verifier that rejects everything does not have
this. It asks nothing of the accepted statement. -/
def Accepting (limit : ℕ) : Prop :=
  ∀ (outer : Perm (Block (ZMod q) rt cp)) (inner : P.Inner) (z : Fin 32 → UInt8),
    ∃ (stmt : Claim (R (List.ofFn z)).types Unit) (bytes : List UInt8),
      P.verify outer inner limit (List.ofFn z) stmt bytes = true

/-- The common shape of the outer games of a seed. -/
noncomputable abbrev shape (seed : List UInt8) : Game Unit :=
  sessionShape A sized P.row.commitFirst P.row.commitMain P.row.key seed

/-- The game with its results forgotten has the runs of draws of the game. -/
theorem _root_.ProtogaLattice.Compression.Game.runsLe_erase {β : Type} {D : ℕ} (g : Game β) :
    ∀ k : ℕ, RunsLe D g.erase k ↔ RunsLe D g k := by
  induction g with
  | pure _ => exact fun _ => Iff.rfl
  | draw _ _ _ ih => exact fun k => and_congr Iff.rfl (forall_congr' fun c => ih c (k + 1))
  | recv _ _ ih => exact fun _ => forall_congr' fun m => ih m 0

/-- **The outer game of a seed has runs of at most `draws + 4` draws**, where some pair of
tables exists: the draws of a path of the game outside the opening argument, and the draw
of the session's 4 words. -/
theorem shape_runsLe {ε : ℝ} {draws : ℕ} (seed : List UInt8) (fits : (A seed).Fits ε draws)
    (tables : (S seed).First × (S seed).Main) : RunsLe (draws + 3 + 1) (P.shape seed) 0 :=
  (Game.runsLe_erase _ 0).mpr
    (Argued.final_runsLe P.row.commitFirst P.row.commitMain
      (fun seed k c₁ c₂ v => sessionGame ((fun _ _ _ _ _ _ => true :
        ∀ seed, P.row.Key → Com → Com → (A seed).FineView →
          (Fin 4 → CompressedPrefix.Field) → Bool) seed k c₁ c₂ v))
      (fixedKey P.row.key) seed fits tables
      fun _ _ _ => ⟨Nat.succ_pos _, fun _ => trivial⟩)

/-- **The simulator of an adversary with no advice and the outer verifier**, at an inner
oracle, a seed and coins: a state-restoration prover with coins of the outer game
(`hybridProver`). -/
noncomputable def hybrid (D : ℕ) {tape : ℕ} (Adv : IdealAdversary P 0 tape) (inner : P.Inner)
    (seed : List UInt8) (coins : Fin tape → Bool) :=
  hybridProver P.row.format (P.shape seed) (P.row.tag seed) (P.row.codec seed)
    (P.row.elements seed) D ((Adv.run finZeroElim seed coins).fixInner (P.reply inner))

/-- **The probability that the simulator wins the hybrid game with a view in `Bad`**, over
the seed, the coins, the inner oracle, the outer permutation and the simulator's coins. The
outer game is interactive up to the session's 4 words; the opening verifier runs on the
channel of the inner oracle on the opening bytes that the simulator outputs
(`HybridWins`). -/
noncomputable def hybridShare (Bad : ∀ seed, (A seed).FineView → Prop) (D limit : ℕ)
    {tape : ℕ} (Adv : IdealAdversary P 0 tape) : ℝ :=
  seedMean tape fun z coins => 𝔼 inner : P.Inner,
    Interaction.share (fun outer : Perm (Block (ZMod q) rt cp) => answer outer)
      ((P.hybrid D Adv inner (List.ofFn z) coins).erase [])
      (fun _ _ y => ∃ l, y.2 = some l ∧
        HybridWins P.row.format ((P.on inner).outer (List.ofFn z))
          (fixedKey P.row.key (List.ofFn z)) (P.shape (List.ofFn z))
          (fun o => sessionShape_eq A sized P.row.commitFirst P.row.commitMain
            ((P.on inner).verdict o) P.row.key (List.ofFn z))
          limit (Bad (List.ofFn z)) y.1.1.1.1.2 l)

open Classical in
/-- **The outer step at a row: the game's probability is at most `permSlack` times the
probability of the hybrid game, plus the capacity collisions**, for every event `Bad` of
the view. For an adversary with no
advice and at most `outer` queries of the outer permutation, with `N = outer + P.row.calls`
permutation calls. `D` bounds the runs of draws of the outer game and each draw of the
outer codec reads at least one element. The proof is `two_transcripts_uniform_le_sim` at
each seed, coins and inner oracle. Nothing is assumed of the inner oracle. -/
theorem viewChance_le_hybrid (Bad : ∀ seed, (A seed).FineView → Prop) (limit : ℕ)
    {D outer inner tape : ℕ} (Adv : IdealAdversary P 0 tape)
    (queries : Adv.Queries outer inner)
    (positive : ∀ z : Fin 32 → UInt8,
      Codec.Positive (P.shape (List.ofFn z)) (P.row.codec (List.ofFn z)))
    (runs : ∀ z : Fin 32 → UInt8, RunsLe D (P.shape (List.ofFn z)) 0) (hr : 0 < rt)
    (few : outer + P.row.calls ≤ Fintype.card (ZMod q) ^ rt)
    (hC : 2 ≤ Fintype.card (ZMod q) ^ cp) :
    P.viewChance Bad limit Adv ≤
      permSlack (Fintype.card (Block (ZMod q) rt cp)) (outer + P.row.calls) *
          P.hybridShare Bad D limit Adv +
        ((Duplex.spongeError 1 0 (Fintype.card (ZMod q) ^ rt) (Fintype.card (ZMod q) ^ cp)
          (outer + P.row.calls) : ℚ) : ℝ) := by
  unfold viewChance hybridShare
  rw [← seedMean_affine]
  refine seedMean_mono fun z coins => ?_
  rw [Finset.mul_expect]
  refine le_trans (Finset.expect_le_expect fun inner' _ => ?_)
    (le_of_eq ((Finset.expect_add_distrib _ _ _).trans
      (congrArg _ (Finset.expect_const Finset.univ_nonempty _))))
  have least : Game.calls (P.shape (List.ofFn z)) (P.row.codec (List.ofFn z)) rt ≤
      P.row.calls :=
    le_ciSup (f := fun z : Fin 32 → UInt8 => Game.calls (P.shape (List.ofFn z))
      (P.row.codec (List.ofFn z)) rt) (Set.finite_range _).bddAbove z
  have step := (two_transcripts_uniform_le_sim (roots := {P.row.tag (List.ofFn z)})
    P.row.format ((P.on inner').outer (List.ofFn z)) (fixedKey P.row.key (List.ofFn z))
    (P.shape (List.ofFn z))
    (fun o => sessionShape_eq A sized P.row.commitFirst P.row.commitMain
      ((P.on inner').verdict o) P.row.key (List.ofFn z))
    (P.row.codec (List.ofFn z)) (P.row.elements (List.ofFn z)) limit (D := D) (positive z)
    (runs z) hr (Finset.mem_singleton_self _)
    (Adv := (Adv.run finZeroElim (List.ofFn z) coins).fixInner (P.reply inner'))
    (Q := outer + (P.row.calls -
      Game.calls (P.shape (List.ofFn z)) (P.row.codec (List.ofFn z)) rt))
    ((TwoOracle.queryBound_fixInner _ (queries _ _ _)).mono (Nat.le_add_right _ _))
    (by omega) hC (Bad (List.ofFn z))).2.2
  rw [show outer + (P.row.calls -
      Game.calls (P.shape (List.ofFn z)) (P.row.codec (List.ofFn z)) rt) +
      Game.calls (P.shape (List.ofFn z)) (P.row.codec (List.ofFn z)) rt =
        outer + P.row.calls by omega, Finset.card_singleton] at step
  refine le_trans (div_le_div_of_nonneg_right (Nat.cast_le.mpr (card_le_card fun τ hτ => ?_))
    (Nat.cast_nonneg _)) step
  obtain ⟨v, accepted, bad⟩ := (mem_filter.mp hτ).2
  have printed : Adv.output τ inner' (List.ofFn z) coins =
      ((Adv.run finZeroElim (List.ofFn z) coins).fixInner (P.reply inner')).run
        (PermQuery.answer τ) := by
    rw [TwoOracle.run_fixInner, IdealAdversary.output,
      Subsingleton.elim (Adv.hint τ inner') finZeroElim]
  rw [printed] at accepted
  exact mem_filter.mpr ⟨mem_univ _, v, accepted, bad⟩

variable {α α' Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    ((P.row.protocol seed).real (fixedKey P.row.key seed)) α)

/-- **The inner step of the Fiat-Shamir transformation of the verifier with two
transcripts, in the ideal-permutation model.** A hypothesis. It is what is left of
`Row.FiatShamir` after the outer step (`viewChance_le_hybrid`), and it names no fixed
function: the outer permutation and the inner oracle are uniform.

For every adversary of the class `admits`, with no advice and at most `outer` queries of the
outer permutation and `inner` queries of the inner oracle, there is a family of state-restoration provers of the
committed games, whose opening argument is interactive, that one machine within `attackC`
prints at `codes`, each with at most `n` restorations, with the following. The probability
that the simulator of the adversary wins the hybrid game with a view in `Bad`
(`hybridShare`) is at most `slack` times the mean probability that the committed games
accept the family with a view in `Bad`, plus `fserr`.

What it holds. In the hybrid game the outer messages and challenges are interactive and the
session's 4 words are a uniform draw; the opening verifier reads the opening bytes on the
channel of the inner oracle, started from those words. The proposition says that the
opening verifier's own transcript is a sound Fiat-Shamir transformation of the opening
argument's game against `inner` queries, that the 4 words separate the sessions of the at
most `D · (outer + P.row.calls)` restorations of the simulator, and that the composed
prover is printed within `attackC`. Its error has to hold the grinding term at `inner`
queries, the collisions of the inner oracle's states and the collisions of two sessions.
The published theorem of this kind for one duplex sponge is ePrint 2025/536, Theorem 5.1;
it has no session from a second transcript and no proof of work, so it is not this
proposition.

The factor is at least 1 and the error is not negative: both are conjuncts. The class is
a parameter: for the class of every adversary the printed family cannot exist within a
bounded profile, and the proposition is then false wherever an adversary wins the hybrid
game more often than `fserr`. -/
def InnerStep (admits : P.Class) (Bad : ∀ seed, (A seed).FineView → Prop)
    (limit D outer inner n : ℕ) (attackC : MachineProfile) (slack fserr : ℝ) : Prop :=
  1 ≤ slack ∧ 0 ≤ fserr ∧ ∀ (tape : ℕ) (Adv : IdealAdversary P 0 tape), admits tape Adv →
    Adv.Queries outer inner →
    ∃ (tape' : ℕ) (prover : CommittedProvers (PermQuery (Block (ZMod q) rt cp))
        (Block (ZMod q) rt cp) P.row.protocol (fixedKey P.row.key) α tape'),
      Restorer.Prints (g := fun seed => (P.row.protocol seed).real (fixedKey P.row.key seed))
        attackC tape' codes prover ∧
      (∀ (z : Fin 32 → UInt8) (coins : Fin tape' → Bool),
        (prover (List.ofFn z) coins).AtMost n) ∧
      P.hybridShare Bad D limit Adv ≤
        slack * acceptedShare P.row.protocol (fixedKey P.row.key)
          (fun τ : Perm (Block (ZMod q) rt cp) => answer τ) prover Bad + fserr

variable (codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp))
    (Block (ZMod q) rt cp) (A seed).game α')
  (rel : ∀ seed, (P.row.protocol seed).protocol.Relaxation) (Solves : P.row.Key → Sol → Prop)
  (strategy : PathExtractor P.row.protocol (fixedKey P.row.key) α Sol)
  (δ : MachineProfile → ℕ → ℝ) (attackC attackT : MachineProfile)

/-- **The bound of a table game over a uniform permutation.** It is `TableGameSound` with
the provers' oracle a uniform permutation in place of the fixed one: for every family of
state-restoration provers of the seed's table game that one machine within `attackT` prints
at `codesT`, with at most `n` restorations, the mean over the seed, the tape and the
permutation of the probability that the game accepts a transcript whose claim has no valid
run of the application is at most `ε n`. The game itself is the instance's: its register
hashes by rows on the permutation of the instance. -/
def TableGameUniform (ε : ℕ → ℝ) : Prop :=
  ∀ (tape : ℕ)
    (prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (A seed).game α')
    (n : ℕ), Restorer.Prints (g := fun seed => (A seed).game) attackT tape codesT prover →
    (∀ (z : Fin 32 → UInt8) (coins : Fin tape → Bool), (prover (List.ofFn z) coins).AtMost n) →
      tableShare (fun seed => (A seed).game)
        (fun τ : Perm (Block (ZMod q) rt cp) => answer τ)
        (fun seed T => (R seed).NoValidRun T.close.claim.statement) prover ≤ ε n

/-- **The conditional end-to-end bound for the final verifier on bytes, in the
ideal-permutation model.** For an adversary of the class `admits`, with no advice, at most
`outer` queries of the outer permutation and at most `inner` queries of the inner oracle, with
`N = outer + P.row.calls` permutation calls. The probability that the adversary prints a
byte string that the final verifier accepts for a statement with no valid run is at most

    permSlack(N) · finalBound + spongeError(N)

where `finalBound` is that of `Row.byte_final_composition` at the inner step's factor and
error. Proved here: the outer step, with its count `D · N` of restorations and its error
`Duplex.spongeError` (`viewChance_le_hybrid`). Assumed: the inner step (`InnerStep`), the
opening assumption, the lift and the bound of the table game, each over a uniform outer
permutation. `positive` and `runs` are facts of the outer game and its codec. -/
theorem ideal_composition (admits : P.Class) (limit : ℕ) {D outer inner n m tree draws : ℕ}
    {slack fserr εopen δsetup lifterr ε₀ : ℝ} {ε : ℕ → ℝ}
    (positive : ∀ z : Fin 32 → UInt8,
      Codec.Positive (P.shape (List.ofFn z)) (P.row.codec (List.ofFn z)))
    (runs : ∀ z : Fin 32 → UInt8, RunsLe D (P.shape (List.ofFn z)) 0) (hr : 0 < rt)
    (few : outer + P.row.calls ≤ Fintype.card (ZMod q) ^ rt)
    (hC : 2 ≤ Fintype.card (ZMod q) ^ cp)
    (step : P.InnerStep codes admits (Argued.FinalBad A) limit D outer inner n attackC slack
      fserr)
    (opening : two_checkpoint_opening_assumption P.row.protocol (fixedKey P.row.key)
      (fun τ : Perm (Block (ZMod q) rt cp) => answer τ) rel Solves tree εopen δsetup codes δ
      strategy)
    (lift : explained_path_lift P.row.protocol (fixedKey P.row.key)
      (fun τ : Perm (Block (ZMod q) rt cp) => answer τ) rel strategy
      (fun seed => (A seed).game)
      (fun seed T => (R seed).NoValidRun T.close.claim.statement) codes codesT attackC attackT
      n m lifterr)
    (table : TableGameUniform codesT attackT ε)
    (fits : ∀ seed, (A seed).Fits ε₀ draws)
    (hval : ∀ seed kind, Function.Injective ((R seed).steps kind).val)
    (hlt : ∀ seed kind x, ((R seed).steps kind).val x < Fintype.card (ZMod q)) :
    P.Sound admits limit outer inner
      (permSlack (Fintype.card (Block (ZMod q) rt cp)) (outer + P.row.calls) *
          finalBound slack fserr εopen δsetup (δ attackC n) (ε m) lifterr
            (List.replicate (draws + 3) ε₀) n +
        ((Duplex.spongeError 1 0 (Fintype.card (ZMod q) ^ rt) (Fintype.card (ZMod q) ^ cp)
          (outer + P.row.calls) : ℚ) : ℝ)) := by
  intro tape Adv admitted queries
  obtain ⟨hslack, -, inside⟩ := step
  obtain ⟨tape', prover, prints, atMost, hybrid⟩ := inside tape Adv admitted queries
  have accepted := acceptedShare_le_of_table (BadV := Argued.FinalBad A) opening
    (fun e inside => (List.eq_of_mem_replicate inside).symm ▸ (fits []).shell.nonneg)
    (fun seed => (A seed).fine_inShapeAt _ _ _ _)
    (fun seed x first => (A seed).fine_stageCostLe _ _ _ _ (fits seed) (hval seed) (hlt seed)
      x first)
    lift (fun tape prover prints atMost => table tape prover m prints atMost)
    (by
      rintro seed z y explained ⟨c, statement, bad⟩
      rw [(A seed).fine_explained_statement _ _ _ _ (rel seed) (fixedKey P.row.key seed) z y
        explained] at statement
      obtain rfl := Option.some.inj statement
      exact bad)
    prover prints atMost
  rw [chance_eq_viewChance]
  refine (P.viewChance_le_hybrid _ limit Adv queries positive runs hr few hC).trans
    (add_le_add (mul_le_mul_of_nonneg_left ?_ (permSlack_nonneg _ _)) le_rfl)
  have scaled := mul_le_mul_of_nonneg_left accepted (zero_le_one.trans hslack)
  unfold finalBound
  linarith

end IdealRow

end OpeningInstance

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
