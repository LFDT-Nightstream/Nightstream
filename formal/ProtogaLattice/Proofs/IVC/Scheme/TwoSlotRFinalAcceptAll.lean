import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalComposition
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinFineCodec

/-!
# Variant R: the final verifier of the direct close with an opening argument that accepts

Decision record: `paper/decisions/DR-050-final-composition.md`.

The opening argument of the final verifier is a parameter. The one that accepts every view
is complete (`CommitProtocol.ArgueComplete`), and with it the final verifier accepts a proof
string for every statement within the bound, a statement with no valid run included. So
completeness of the opening argument gives no soundness, and the four statements of
`direct_close_final_composition` cannot hold together below 1 for it.

* `TGame.protocol_real_accepting`: the committed game of a game with public messages can be
  won where the opening argument accepts.
* `DirectCloseCoin.acceptAll`, `DirectCloseCoin.fine_acceptAll_argueComplete`: **the
  argument that accepts everything is complete.**
* `DirectCloseCoin.fine_acceptAll_canEnsure`: with it the committed game can be won at every
  clear part within the bound.
* `DirectCloseCoin.fine_explained_argued`: **an explained path has a public result of the
  argument**: no tables explain a path whose middle check failed.
* `FailedAccepted`, `direct_close_opening_false_of_failed`: **what refutes the opening
  assumption for the direct close**: a family of the class that is accepted on paths whose
  middle check failed more often than the error.
* `direct_close_acceptAll_accepts`: **the final verifier accepts every statement within the
  bound.**
* `direct_close_acceptAll_break`: **the event of the bound happens at every seed.**
* `direct_close_acceptAll_forged`: **a machine prints an accepted proof string for a
  statement with no valid run with probability 1.**
* `direct_close_acceptAll_bound`: **the four statements give no bound below 1 for it.**
* `noValidRun_of_zero`: a claim of no step between two different states has no valid run.
-/

namespace ProtogaLattice.Compression.TGame

open Game

variable {Key V A Ts₀ Cs₀ P : Type}

/-- **The committed game of a game with public messages can be won where the opening
argument accepts everything**, with the view of some public result. -/
theorem protocol_real_accepting (view : P → V) (check : Ts₀ → P → Option A) (key : Key) :
    ∀ (g : TGame Ts₀ P) {Ts Cs : Type} (pt : Ts → Option Ts₀) (pc : Cs → Cs₀) (cs : Cs),
      ((g.protocol view check (fun _ _ _ => Game.pure true) pt pc).real key cs).CanEnsure
        fun y => y.2 = true ∧ ∃ p, y.1 = view p := by
  intro g
  induction g with
  | pure p => exact fun _ _ _ => ⟨rfl, p, rfl⟩
  | draw C bad next ih => exact fun pt pc cs c => ih c pt pc cs
  | recv M next ih =>
      exact fun pt pc cs =>
        ⟨(Classical.arbitrary M, PUnit.unit), ih _ _ _ (cs, PUnit.unit)⟩

end ProtogaLattice.Compression.TGame

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Compression.Game.Interaction

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type} [Field E] [Algebra E K]
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]

omit [DecidableEq K] [Fintype E] [DecidableEq E] in
/-- **A claim of no step between two different states has no valid run of the
application.** -/
theorem noValidRun_of_zero {P : Type} (c : Claim R.types P) (zero : c.steps = 0)
    (differ : c.z0 ≠ c.zn) : R.NoValidRun c := by
  rintro ωs ⟨length, -, ends⟩
  rw [zero, Nat.zero_sub] at length
  obtain rfl := List.length_eq_zero_iff.mp length
  exact differ ends

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  (S : R.DirectCloseCoin Ds Shown O E) {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (sized : Shown → Prop) (commit₁ : Key → Option S.First → Com₁)
  (commit₂ : Key → Option S.Main → Com₂)

/-- **The opening argument that accepts everything.** It reads neither the key nor the
commitments nor the view. -/
def acceptAll : Key → Com₁ → Com₂ → S.FineView → Game Bool :=
  fun _ _ _ _ => .pure true

/-- **The argument that accepts everything is complete.** So completeness of the opening
argument says nothing of its soundness. -/
theorem fine_acceptAll_argueComplete (key : Key) :
    (S.fine sized commit₁ commit₂ (S.acceptAll (Key := Key))).protocol.ArgueComplete key () () :=
  S.fine_argueComplete sized commit₁ commit₂ _ key fun _ _ _ _ _ _ _ => rfl

/-- **With the argument that accepts everything the committed game can be won** at every
clear part of the first table and every shown value within their bounds, with a view that
holds the statement of the clear part. No table is asked for. -/
theorem fine_acceptAll_canEnsure (key : Key) (x₁ : {x : R.Seen // x.Sized})
    (x₂ : {x : Shown // sized x}) :
    ((S.fine sized commit₁ commit₂ (S.acceptAll (Key := Key))).real key).CanEnsure fun y =>
      y.2 = true ∧ FineView.statement S y.1 = some x₁.1.statement := by
  refine ⟨(some x₁, Classical.arbitrary Com₁), fun x point =>
    ⟨(some x₂, Classical.arbitrary Com₂), fun batch => ?_⟩⟩
  exact (TGame.protocol_real_accepting _ _ key _ _ _ _).mono fun y ⟨accepted, p, view⟩ =>
    ⟨accepted, by rw [view]; rfl⟩

variable (argue : Key → Com₁ → Com₂ → S.FineView → Game Bool)

/-- At every end of the protocol's ideal game with an accepted transcript, the view holds a
public result of the argument: the middle check passed. -/
theorem fine_ideal_argued :
    ((S.fine sized commit₁ commit₂ argue).protocol.ideal ()).Ends fun y =>
      ∀ T, y.2 = some T → ∃ x₁ x point x₂ p batch,
        y.1 = some (x₁, x, point, some ((x₂, some p), batch)) := by
  rintro (_ | f)
  · exact fun T accepted => absurd accepted (by simp)
  show ((S.fineRest sized commit₂ argue (sizedPart Seen.Sized (S.opening f).seen)).ideal
    ((), some f)).Ends _
  rcases sizedPart Seen.Sized (S.opening f).seen with _ | x₁
  · exact fun T accepted => absurd accepted (by simp)
  intro x point
  rintro (_ | m)
  · exact fun T accepted => absurd accepted (by simp)
  show (CommitProtocol.ideal (match sizedPart sized (S.shown f m) with
    | none => _
    | some x₂ => _) (((), some f), some m)).Ends _
  rcases sizedPart sized (S.shown f m) with _ | x₂
  · exact fun T accepted => absurd accepted (by simp)
  intro batch
  refine (congrArg (fun g => Game.Ends g _) (S.fine_ideal_argument argue x₁.1 x
    point x₂.1 batch (some f) f m rfl)).mpr ?_
  refine (ends_bind _ _ _).mpr (Ends.of_forall (fun p T accepted => ?_) _)
  dsimp only at accepted
  rcases p with _ | p
  · exact absurd accepted (by simp [argumentTest, sharedTest])
  · exact ⟨x₁.1, x, point, x₂.1, p, batch, rfl⟩

/-- **An explained path has a public result of the argument.** If some tables explain a path
of the committed game with the view `y.1`, the middle check of the argument passed on that
path. So no tables explain a path whose middle check failed, whatever the opening argument
says of it. -/
theorem fine_explained_argued (rel : (S.fine sized commit₁ commit₂ argue).protocol.Relaxation)
    (w : (S.fine sized commit₁ commit₂ argue).protocol.Tables) (key : Key)
    (p : Pos ((S.fine sized commit₁ commit₂ argue).protocol.real key ()))
    (y : S.FineView × R.CoinTranscript Ds E)
    (explained : (S.fine sized commit₁ commit₂ argue).protocol.ExplainsWith rel w key () () p y) :
    ∃ x₁ x point x₂ result batch, y.1 = some (x₁, x, point, some ((x₂, some result), batch)) :=
  CommitProtocol.explainsWith_ends _ _ rel w key () () p y
    (S.fine_ideal_argued sized commit₁ commit₂ argue) explained y.2 rfl

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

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
  (key : List UInt8 → Key) (tag : List UInt8 → Fin cp → ZMod q)
  (cod : ∀ seed, Codec (ZMod q)
    ((finalProtocol S sized commit₁ commit₂ (fun seed => (S seed).acceptAll) seed).real
      (key seed)))

/-- **With the opening argument that accepts everything, the final verifier accepts every
statement within the bound**: at every seed, for every statement with a step count below
`q` and no final proof, where some shown value is within `sized`, some proof string makes the final verifier
accept. A statement with no valid run of the application is among them. -/
theorem direct_close_acceptAll_accepts (seed : List UInt8) (stmt : Claim (R seed).types Unit)
    (small : stmt.steps < q) (plain : stmt.proof = none) (shown : {x : Shown // sized x}) :
    ∃ proof, directCloseFinalVerify S sized commit₁ commit₂ (fun seed => (S seed).acceptAll)
      key tag cod seed stmt proof = true := by
  have won := (S seed).fine_acceptAll_canEnsure sized (commit₁ seed) (commit₂ seed) (key seed)
    ⟨⟨stmt.steps, stmt.z0, stmt.zn, fun _ => none⟩, small⟩ shown
  obtain ⟨y, result, accepted, statement⟩ :=
    compiledVerify_honest won (tag seed) (cod seed) (answer σ)
  generalize (honestProver _ _ (tag seed) (cod seed)).run (answer σ) = proof at result
  refine ⟨proof, (finalVerify_eq_true_iff _ _ _ _ _ _ _ _ _).mpr ⟨y.1, ?_, ?_⟩⟩
  · rw [Committed.finalResult, result]
    exact congrArg some (Prod.ext rfl accepted)
  · rw [statement]
    obtain ⟨steps, z0, zn, final⟩ := stmt
    obtain rfl : final = none := plain
    rfl

/-- With the opening argument that accepts everything, at a seed where the application has
two different states, some proof string is accepted with a view whose statement has no
valid run. -/
theorem direct_close_acceptAll_forgeable (shown : {x : Shown // sized x}) (seed : List UInt8)
    (states : ∃ a b : (R seed).types.State, a ≠ b) :
    ∃ (proof : List (ZMod q)) (v : (S seed).FineView),
      (finalProtocol S sized commit₁ commit₂ (fun seed => (S seed).acceptAll) seed).finalResult
        (key seed) (tag seed) (cod seed) (answer σ) proof = some (v, true) ∧
      FinalBad S seed v := by
  obtain ⟨a, b, differ⟩ := states
  have won := (S seed).fine_acceptAll_canEnsure sized (commit₁ seed) (commit₂ seed) (key seed)
    ⟨⟨0, a, b, fun _ => none⟩, Nat.pos_of_ne_zero (NeZero.ne q)⟩ shown
  obtain ⟨y, result, accepted, statement⟩ :=
    compiledVerify_honest won (tag seed) (cod seed) (answer σ)
  generalize (honestProver _ _ (tag seed) (cod seed)).run (answer σ) = proof at result
  refine ⟨proof, y.1, ?_, _, statement, noValidRun_of_zero _ rfl differ⟩
  rw [Committed.finalResult, result]
  exact congrArg some (Prod.ext rfl accepted)

/-- **With the opening argument that accepts everything, the event of the bound happens**:
at every seed where the application has two different states, some output is a proof string
that the final verifier accepts for a statement with no valid run. -/
theorem direct_close_acceptAll_break (shown : {x : Shown // sized x}) (seed : List UInt8)
    (states : ∃ a b : (R seed).types.State, a ≠ b) :
    ∃ output, FinalBreak S sized commit₁ commit₂ (fun seed => (S seed).acceptAll) key tag cod
      seed output := by
  obtain ⟨proof, v, accepted, bad⟩ :=
    direct_close_acceptAll_forgeable S sized commit₁ commit₂ key tag cod shown seed states
  exact ⟨_, (finalBreak_iff S sized commit₁ commit₂ _ key tag cod seed _).mpr
    (FinalForged.of_accepted accepted bad)⟩

/-- **With the opening argument that accepts everything, a machine prints an accepted proof
string for a statement with no valid run with probability 1.** Where the application has
two different states at every seed and some shown value is within `sized`, one machine
within some profile prints, at every seed, a proof string that the final verifier accepts
for a statement with no valid run (`FinalBreak`). The machine is a table of one string for
each seed. -/
theorem direct_close_acceptAll_forged (shown : {x : Shown // sized x})
    (states : ∀ seed, ∃ a b : (R seed).types.State, a ≠ b) :
    ∃ (profile : MachineProfile) (Adv : Run fun _ => 0), profile.Admits (fun _ => 0) Adv ∧
      evidenceChance 32 Adv (FinalBreak S sized commit₁ commit₂
        (fun seed => (S seed).acceptAll) key tag cod) = 1 := by
  have event : FinalBreak S sized commit₁ commit₂ (fun seed => (S seed).acceptAll) key tag cod =
      FinalForged (finalProtocol S sized commit₁ commit₂ fun seed => (S seed).acceptAll) key
        tag cod (answer σ) (FinalBad S) :=
    funext fun seed => funext fun output =>
      propext (finalBreak_iff S sized commit₁ commit₂ _ key tag cod seed output)
  rw [event]
  exact exists_forger fun z => direct_close_acceptAll_forgeable S sized commit₁ commit₂ key tag
    cod shown (List.ofFn z) (states (List.ofFn z))

variable {α α' Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    ((finalProtocol S sized commit₁ commit₂ (fun seed => (S seed).acceptAll) seed).real
      (key seed)) α)
  (codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (S seed).game α')
  (rel : ∀ seed, (finalProtocol S sized commit₁ commit₂ (fun seed => (S seed).acceptAll)
    seed).protocol.Relaxation)
  (Solves : Key → Sol → Prop)
  (strategy : PathExtractor (finalProtocol S sized commit₁ commit₂
    fun seed => (S seed).acceptAll) key α Sol)
  (δ : MachineProfile → ℕ → ℝ) (attackC attackT : MachineProfile)

/-- **The four statements give no bound below 1 for the opening argument that accepts
everything.** There is a profile `attack` such that, whenever the four statements of
`direct_close_final_composition` hold at `attack` for this argument, at any codes, relaxed
openings, strategy, profiles and numbers, the bound is at least 1. The argument is complete
(`DirectCloseCoin.fine_acceptAll_argueComplete`), so one of the four statements fails at
every choice of numbers that would make the bound less than 1: completeness of the opening
argument is no part of its soundness. -/
theorem direct_close_acceptAll_bound (shown : {x : Shown // sized x})
    (states : ∀ seed, ∃ a b : (R seed).types.State, a ≠ b) :
    ∃ attack : MachineProfile, ∀ {n m tree rounds wVars : ℕ}
      {slack fserr εopen δsetup lifterr ε₀ : ℝ} {ε : ℕ → ℝ},
      DirectCloseCompressedSound S codesT attackT ε →
      two_checkpoint_opening_assumption
        (finalProtocol S sized commit₁ commit₂ fun seed => (S seed).acceptAll) key
        (fun _ : Unit => answer σ) rel Solves tree εopen δsetup codes δ strategy →
      fiat_shamir_fixed (finalProtocol S sized commit₁ commit₂ fun seed => (S seed).acceptAll)
        key tag cod (answer σ) (FinalBad S) codes attack attackC n slack fserr →
      explained_path_lift (finalProtocol S sized commit₁ commit₂ fun seed => (S seed).acceptAll)
        key (fun _ : Unit => answer σ) rel strategy (fun seed => (S seed).game)
        (fun seed T => (R seed).NoValidRun T.close.claim.statement) codes codesT attackC
        attackT n m lifterr →
      (∀ seed, (S seed).Fits ε₀) →
      (∀ seed kind, Function.Injective ((R seed).steps kind).val) →
      (∀ seed kind x, ((R seed).steps kind).val x < Fintype.card (ZMod q)) →
      (∀ seed V, ((S seed).batch V).n ≤ rounds) → (∀ seed, (S seed).wVars = wVars) →
      1 ≤ finalBound slack fserr εopen δsetup (δ attackC n) (ε m) lifterr
        (List.replicate (rounds + wVars + 10) ε₀) n := by
  obtain ⟨attack, Adv, admitted, forged⟩ :=
    direct_close_acceptAll_forged S sized commit₁ commit₂ key tag cod shown states
  refine ⟨attack, fun table opening fs lift fits hval hlt bound vars => ?_⟩
  have le := direct_close_final_composition S sized commit₁ commit₂
    (fun seed => (S seed).acceptAll) key tag cod codes codesT rel Solves strategy δ attack
    attackC attackT table opening fs lift fits hval hlt bound vars Adv admitted
  rw [forged] at le
  exact_mod_cast le

section Failed

variable (argue : ∀ seed, Key → Com₁ → Com₂ → (S seed).FineView → Game Bool)
  {α Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    ((finalProtocol S sized commit₁ commit₂ argue seed).real (key seed)) α)
  (rel : ∀ seed, (finalProtocol S sized commit₁ commit₂ argue seed).protocol.Relaxation)
  (Solves : Key → Sol → Prop)
  (strategy : PathExtractor (finalProtocol S sized commit₁ commit₂ argue) key α Sol)
  (δ : MachineProfile → ℕ → ℝ) (attackC : MachineProfile)

/-- **The committed verifier accepts a path whose middle check failed**: the view holds both
clear parts and no public result of the argument. -/
def FailedAccepted (seed : List UInt8)
    (y : (finalProtocol S sized commit₁ commit₂ argue seed).Run (key seed) α) : Prop :=
  ∃ x₁ x point x₂ batch,
    follow ((finalProtocol S sized commit₁ commit₂ argue seed).real (key seed)) y.1 y.2.1 =
      some (some (x₁, x, point, some ((x₂, none), batch)), true)

/-- **What refutes the opening assumption for the direct close, at every strategy**: one
family of the class with at most `n` restorations that the committed verifier accepts on a
path whose middle check failed more often than the error and the kernel term at `n`. No
tables explain such a path (`DirectCloseCoin.fine_explained_argued`). An opening argument
that accepts everything accepts every such path, so for it the assumption fails wherever a
family of the class can fail the middle check. -/
theorem direct_close_opening_false_of_failed {n tree rounds wVars tape : ℕ}
    {εopen δsetup ε₀ c : ℝ}
    (fits : ∀ seed, (S seed).Fits ε₀)
    (hval : ∀ seed kind, Function.Injective ((R seed).steps kind).val)
    (hlt : ∀ seed kind x, ((R seed).steps kind).val x < Fintype.card (ZMod q))
    (bound : ∀ seed V, ((S seed).batch V).n ≤ rounds) (vars : ∀ seed, (S seed).wVars = wVars)
    (prover : CommittedProvers (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (finalProtocol S sized commit₁ commit₂ argue) key α tape)
    (prints : Restorer.Prints
      (g := fun seed => (finalProtocol S sized commit₁ commit₂ argue seed).real (key seed))
      attackC tape codes prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool), (prover (List.ofFn z) b).AtMost n)
    (above : ((n : ℝ) + 1) * (εopen + (List.replicate (rounds + wVars + 10) ε₀).sum) + δsetup +
      δ attackC n < c)
    (failed : c ≤ seedMean tape fun z b =>
      share (fun _ : Unit => answer σ) ((prover (List.ofFn z) b).replay [] []) fun _ _ y =>
        FailedAccepted S sized commit₁ commit₂ key argue (List.ofFn z) y) :
    ¬ two_checkpoint_opening_assumption (finalProtocol S sized commit₁ commit₂ argue) key
      (fun _ : Unit => answer σ) rel Solves tree εopen δsetup codes δ strategy := by
  refine two_checkpoint_opening_assumption_false_of_unexplained _ key _ rel Solves strategy
    (fun e inside => (List.eq_of_mem_replicate inside).symm ▸ (fits []).nonneg)
    (fun seed => (S seed).fine_inShapeAt _ _ _ _)
    (fun seed x first => vars seed ▸ (S seed).fine_stageCostLe _ _ _ _ (fits seed) (hval seed)
      (hlt seed) (bound seed) x first)
    attackC prover prints atMost above (failed.trans (seedMean_mono fun z b =>
      share_mono _ _ fun _ _ y ⟨x₁, x, point, x₂, batch, accepted⟩ =>
        ⟨⟨_, accepted⟩, fun ⟨w, v, explained⟩ => ?_⟩))
  obtain ⟨x₁', x', point', x₂', result, batch', view⟩ :=
    (S (List.ofFn z)).fine_explained_argued sized _ _ _ (rel (List.ofFn z)) w
      (key (List.ofFn z)) _ v explained
  have same := (explained.view accepted).symm.trans view
  cases same

end Failed

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
