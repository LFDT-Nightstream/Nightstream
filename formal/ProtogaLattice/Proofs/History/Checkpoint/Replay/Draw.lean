import ProtogaLattice.Proofs.History.Checkpoint.Replay.AdaptiveResponse

/-! # Producing the checkpoint certificate by replaying a selected final key -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.FinalResponse
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry Finset Fintype RoK ChallengeWords
  Protocols.IVC
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "C" => Params.nega64ChallengeSet.C

def challenge (b : Word) : ↥C := b.2.2.2.2

def Checks {K : Type} {seed : List UInt8} (s : Statement seed)
    (pick : (K → Word) → Option K) (pre : (K → Word) → Prefix) (msg : (K → Word) → Transcript) :=
  ∀ (J : K → Word) (k : K), pick J = some k →
    Replay.checks seed s (leaf (pre J) (challenge (J k))) (msg J)

def Valid {K : Type} (pick : (K → Word) → Option K) (pre : (K → Word) → Prefix) :=
  ∀ (J : K → Word) (k : K), pick J = some k → leaf (pre J) (challenge (J k)) ∈ paths

def Shared {K : Type} (pick : (K → Word) → Option K)
    (pre : (K → Word) → Prefix) (msg : (K → Word) → Transcript) :=
  ∀ (J U : K → Word) (k : K), pick J = some k → pick U = some k →
    (∀ j, j ≠ k → U j = J j) → pre J = pre U ∧ {msg J with opening := (msg U).opening} = msg U

structure Source (K : Type) where
  pick : (K → Word) → Option K
  pre : (K → Word) → Prefix
  msg : (K → Word) → Transcript

variable {K α : Type} {seed : List UInt8} {s : Statement seed}
  (src : Source K) (m : ℕ) (book : Book K) (A : OracleComp K Word α)

def Ready (s : Statement seed) : Prop :=
  Checks s src.pick src.pre src.msg ∧ Valid src.pick src.pre ∧ Shared src.pick src.pre src.msg

variable (ready : Ready src s)
include ready

def Logged : Prop := ∀ (J : K → Word) (k : K), src.pick J = some k →
  CoveredAt (originalLog book A J) (Replay.answers (src.msg J)) (src.pre J)
    (src.msg J).foldCoefficients

theorem pair (J : K → Word) (t : Tape Word m) (k : K) (U : K → Word)
    (sel : src.pick J = some k) (ok : (replay src.pick m J t).1 = some U) :
    challenge (J k) ≠ challenge (U k) ∧
    {src.msg J with opening := (src.msg U).opening} = src.msg U ∧
    Replay.checks seed s (leaf (src.pre J) (challenge (U k))) (src.msg U) := by
  obtain ⟨j,h,h',ne,fixed⟩ := preserves src.pick m J t U ok
  cases Option.some.inj (h.symm.trans sel)
  obtain ⟨eq,shared⟩ := ready.2.2 J U k h h' fixed
  refine ⟨fun e => ne (congrArg Subtype.val e),shared,?_⟩
  rw [eq]
  exact ready.1 _ _ h'

noncomputable def draw (ready : Ready src s) (i : (K → Word) × Tape Word m) : Option (Certificate seed s) :=
  match sel : src.pick i.1, ok : (replay src.pick m i.1 i.2).1 with
  | some k, some U =>
    let facts := pair src m ready i.1 i.2 k U sel ok
    some (combine (src.pre i.1) (challenge (i.1 k)) (challenge (U k)) (src.msg i.1) (src.msg U)
      facts.1 facts.2.1 (ready.1 _ _ sel) facts.2.2)
  | _,_ => none

theorem allowed : Allowed (draw src m ready) := by
  intro i y hy
  unfold draw at hy
  split at hy
  next k U sel ok =>
    cases Option.some.inj hy
    exact ready.2.1 _ _ sel
  next => contradiction

theorem recorded (log : Logged src book A) (t : Tape Word m) :
    Recorded book A (fun J => draw src m ready (J,t)) := by
  intro J y hy
  dsimp only at hy
  unfold draw at hy
  split at hy
  next k U sel ok =>
    cases Option.some.inj hy
    exact log _ _ sel
  next => contradiction

abbrev Coins (K : Type) (m : ℕ) := (K → Word) × Tape Word m

noncomputable def missed (ready : Ready src s) (n : ℕ) (i : Coins K m) (t : Tape (Coins K m) n) : ℝ :=
  if (src.pick i.1).isSome && (Checkpoint.run (draw src m ready) n i t).1.isNone then 1 else 0

theorem partition (n : ℕ) (i : Coins K m) (t : Tape (Coins K m) n) :
    missed src m ready n i t =
      failure src.pick m i.1 i.2 + lost (draw src m ready) n i t := by
  unfold missed failure lost acceptsDraw
  by_cases ok : (draw src m ready i).isSome = true
  · obtain ⟨x,hx⟩ := Option.isSome_iff_exists.mp ok
    unfold draw at hx
    split at hx
    next k U sel found => simp only [sel,found,ok,Option.isSome_some,Option.isNone_some,
      Bool.and_false,Bool.true_and,Bool.false_eq_true,ite_false,zero_add]
    next => contradiction
  · have empty := Option.not_isSome_iff_eq_none.mp ok
    have no : ((src.pick i.1).isSome && (replay src.pick m i.1 i.2).1.isNone) =
        (src.pick i.1).isSome := by
      unfold draw at empty
      split at empty
      · contradiction
      next h =>
        cases sel : src.pick i.1 <;> cases found : (replay src.pick m i.1 i.2).1 <;>
          simp_all only [Option.isSome_none,Option.isSome_some,Option.isNone_some,Option.isNone_none,
            Bool.false_and,Bool.true_and,reduceCtorEq]
        exact h _ _ rfl rfl
    rw [no]
    simp [Checkpoint.run,empty]

theorem evidence (n : ℕ) (i : Coins K m) (t : Tape (Coins K m) n)
    (e : Opening (2^19)) (ok : (Checkpoint.run (draw src m ready) n i t).1 = some e) :
    recovered seed s (openingEncoding.encode e) := by
  have cap : s.2.folds < 64 := by
    cases h : src.pick i.1 with
    | none =>
      have empty : draw src m ready i = none := by
        unfold draw
        split
        next k U sel found => rw [h] at sel; contradiction
        next => rfl
      simp [Checkpoint.run,empty] at ok
    | some k => exact (ready.1 _ _ h).1
  exact Checkpoint.sound _ cap n i t e ok

variable [Fintype K] {β : Type} (P : OracleComp K Word β) (V : β → OracleComp K Word α)

theorem joint (Q L n : ℕ) (final : K → Prop)
    (queries : P.QueryBound Q) (schedule : Scheduled book P V)
    (log : Logged src book (P.bind V))
    (selected : Selected src.pick (P.bind V) final) (limit : Limit (P.bind V) final L) :
    (𝔼 i, 𝔼 t : Tape (Coins K m) n, missed src m ready n i t) ≤
      L * penalty m + (plainLoss Q + 1/(n+1)) := by
  simp only [partition,expect_add_distrib,Fintype.expect_const]
  refine add_le_add ?_ (with_retries book P V (draw src m ready) Q n queries schedule
    (recorded src m book _ ready log) (allowed src m ready))
  unfold Coins
  rw [← univ_product_univ,expect_product]
  exact failure_le src.pick m _ final L selected limit

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.FinalResponse
