import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArgued
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalAcceptAll

/-!
# Variant R: the final verifier around any argument with public rounds, with an opening
argument that accepts

Decision records: `paper/decisions/DR-050-final-composition.md` and
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 20.

`TwoSlotRFinalAcceptAll` shows, for the first register's argument, that the opening argument
that accepts every view is complete and makes the final verifier accept a proof string for a
statement with no valid run. Here are the same theorems for the game around any argument
with public rounds and one test (`DirectCloseCoin.Argued`). So completeness of the opening
argument gives no soundness, and the four statements of
`Argued.direct_close_final_composition` cannot hold together below 1 for it.

The theorems of `TwoSlotRFinalAcceptAll` about a path whose middle check failed
(`fine_explained_argued`, `direct_close_opening_false_of_failed`) have no counterpart here:
the public result of an argument with public rounds need not have an absent value.

* `Argued.acceptAll`, `Argued.fine_acceptAll_argueComplete`: **the argument that accepts
  everything is complete.**
* `Argued.fine_acceptAll_canEnsure`: with it the committed game can be won at every clear
  part within the bound.
* `Argued.direct_close_acceptAll_accepts`: **the final verifier accepts every statement
  within the bound.**
* `Argued.direct_close_acceptAll_break`: **the event of the bound happens at every seed.**
* `Argued.direct_close_acceptAll_forged`: **a machine prints an accepted proof string for a
  statement with no valid run with probability 1.**
* `Argued.direct_close_acceptAll_bound`: **the four statements give no bound below 1 for
  it.**
-/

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

namespace DirectCloseCoin.Argued

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  {S : R.DirectCloseCoin Ds Shown O E Paths} (A : S.Argued) {Key Com₁ Com₂ : Type}
  [Nonempty Com₁] [Nonempty Com₂]
  (sized : Shown → Prop) (commit₁ : Key → Option S.First → Com₁)
  (commit₂ : Key → Option S.Main → Com₂)

/-- **The opening argument that accepts everything.** It reads neither the key nor the
commitments nor the view. -/
def acceptAll : Key → Com₁ → Com₂ → A.FineView → Game Bool :=
  fun _ _ _ _ => .pure true

/-- **The argument that accepts everything is complete.** So completeness of the opening
argument says nothing of its soundness. -/
theorem fine_acceptAll_argueComplete (key : Key) :
    (A.fine sized commit₁ commit₂ (A.acceptAll (Key := Key))).protocol.ArgueComplete key () () :=
  A.fine_argueComplete sized commit₁ commit₂ _ key fun _ _ _ _ _ _ _ => rfl

/-- **With the argument that accepts everything the committed game can be won** at every
clear part of the first table and every shown value within their bounds, with a view that
holds the statement of the clear part. No table is asked for. -/
theorem fine_acceptAll_canEnsure (key : Key) (x₁ : {x : A.Clear // A.ClearSized x})
    (x₂ : {x : Shown // sized x}) :
    ((A.fine sized commit₁ commit₂ (A.acceptAll (Key := Key))).real key).CanEnsure fun y =>
      y.2 = true ∧ FineView.statement A y.1 = some (A.fill x₁.1).statement := by
  refine ⟨(some x₁, Classical.arbitrary Com₁), fun x point =>
    ⟨(some x₂, Classical.arbitrary Com₂), fun batch => ?_⟩⟩
  exact (TGame.protocol_real_accepting _ _ key _ _ _ _).mono fun y ⟨accepted, p, view⟩ =>
    ⟨accepted, by rw [view]; rfl⟩

end DirectCloseCoin.Argued

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued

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
  {Paths : ∀ seed, (∀ kind, Fin (Ds seed kind).queries → Fin ν → Bool) →
    (R seed).CloseTranscript (Ds seed) E → Prop}
  {S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E (Paths seed)}
  (A : ∀ seed, (S seed).Argued) (sized : Shown → Prop)
  {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (commit₁ : ∀ seed, Key → Option (S seed).First → Com₁)
  (commit₂ : ∀ seed, Key → Option (S seed).Main → Com₂)
  (key : List UInt8 → Key) (tag : List UInt8 → Fin cp → ZMod q)
  (cod : ∀ seed, Codec (ZMod q)
    ((finalProtocol A sized commit₁ commit₂ (fun seed => (A seed).acceptAll) seed).real
      (key seed)))

/-- **With the opening argument that accepts everything, the final verifier accepts every
statement within the bound**: at every seed, for every statement with a step count below
`q` and no final proof, where some shown value is within `sized`, some proof string makes the final verifier
accept. A statement with no valid run of the application is among them. -/
theorem direct_close_acceptAll_accepts (seed : List UInt8) (stmt : Claim (R seed).types Unit)
    (small : stmt.steps < q) (plain : stmt.proof = none) (shown : {x : Shown // sized x}) :
    ∃ proof, directCloseFinalVerify A sized commit₁ commit₂ (fun seed => (A seed).acceptAll)
      key tag cod seed stmt proof = true := by
  have won := (A seed).fine_acceptAll_canEnsure sized (commit₁ seed) (commit₂ seed) (key seed)
    ⟨(A seed).clear ⟨stmt.steps, stmt.z0, stmt.zn, fun _ => none⟩,
      ((A seed).clearSized_iff _).mpr small⟩ shown
  obtain ⟨y, result, accepted, statement⟩ :=
    compiledVerify_honest won (tag seed) (cod seed) (answer σ)
  generalize (honestProver _ _ (tag seed) (cod seed)).run (answer σ) = proof at result
  refine ⟨proof, (finalVerify_eq_true_iff _ _ _ _ _ _ _ _ _).mpr ⟨y.1, ?_, ?_⟩⟩
  · rw [Committed.finalResult, result]
    exact congrArg some (Prod.ext rfl accepted)
  · rw [statement]
    refine (congrArg some ((A seed).fill_statement _)).trans ?_
    obtain ⟨steps, z0, zn, final⟩ := stmt
    obtain rfl : final = none := plain
    rfl

/-- With the opening argument that accepts everything, at a seed where the application has
two different states, some proof string is accepted with a view whose statement has no
valid run. -/
theorem direct_close_acceptAll_forgeable (shown : {x : Shown // sized x}) (seed : List UInt8)
    (states : ∃ a b : (R seed).types.State, a ≠ b) :
    ∃ (proof : List (ZMod q)) (v : (A seed).FineView),
      (finalProtocol A sized commit₁ commit₂ (fun seed => (A seed).acceptAll) seed).finalResult
        (key seed) (tag seed) (cod seed) (answer σ) proof = some (v, true) ∧
      FinalBad A seed v := by
  obtain ⟨a, b, differ⟩ := states
  have won := (A seed).fine_acceptAll_canEnsure sized (commit₁ seed) (commit₂ seed) (key seed)
    ⟨(A seed).clear ⟨0, a, b, fun _ => none⟩,
      ((A seed).clearSized_iff _).mpr (Nat.pos_of_ne_zero (NeZero.ne q))⟩ shown
  obtain ⟨y, result, accepted, statement⟩ :=
    compiledVerify_honest won (tag seed) (cod seed) (answer σ)
  generalize (honestProver _ _ (tag seed) (cod seed)).run (answer σ) = proof at result
  refine ⟨proof, y.1, ?_, _, statement.trans (congrArg some ((A seed).fill_statement _)),
    noValidRun_of_zero _ rfl differ⟩
  rw [Committed.finalResult, result]
  exact congrArg some (Prod.ext rfl accepted)

/-- **With the opening argument that accepts everything, the event of the bound happens**:
at every seed where the application has two different states, some output is a proof string
that the final verifier accepts for a statement with no valid run. -/
theorem direct_close_acceptAll_break (shown : {x : Shown // sized x}) (seed : List UInt8)
    (states : ∃ a b : (R seed).types.State, a ≠ b) :
    ∃ output, FinalBreak A sized commit₁ commit₂ (fun seed => (A seed).acceptAll) key tag cod
      seed output := by
  obtain ⟨proof, v, accepted, bad⟩ :=
    direct_close_acceptAll_forgeable A sized commit₁ commit₂ key tag cod shown seed states
  exact ⟨_, (finalBreak_iff A sized commit₁ commit₂ _ key tag cod seed _).mpr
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
      evidenceChance 32 Adv (FinalBreak A sized commit₁ commit₂
        (fun seed => (A seed).acceptAll) key tag cod) = 1 := by
  have event : FinalBreak A sized commit₁ commit₂ (fun seed => (A seed).acceptAll) key tag cod =
      FinalForged (finalProtocol A sized commit₁ commit₂ fun seed => (A seed).acceptAll) key
        tag cod (answer σ) (FinalBad A) :=
    funext fun seed => funext fun output =>
      propext (finalBreak_iff A sized commit₁ commit₂ _ key tag cod seed output)
  rw [event]
  exact exists_forger fun z => direct_close_acceptAll_forgeable A sized commit₁ commit₂ key tag
    cod shown (List.ofFn z) (states (List.ofFn z))

variable {α α' Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    ((finalProtocol A sized commit₁ commit₂ (fun seed => (A seed).acceptAll) seed).real
      (key seed)) α)
  (codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (A seed).game α')
  (rel : ∀ seed, (finalProtocol A sized commit₁ commit₂ (fun seed => (A seed).acceptAll)
    seed).protocol.Relaxation)
  (Solves : Key → Sol → Prop)
  (strategy : PathExtractor (finalProtocol A sized commit₁ commit₂
    fun seed => (A seed).acceptAll) key α Sol)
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
    ∃ attack : MachineProfile, ∀ {n m tree draws : ℕ}
      {slack fserr εopen δsetup lifterr ε₀ : ℝ} {ε : ℕ → ℝ},
      TableGameSound (fun seed => (A seed).game) codesT attackT σ ε →
      two_checkpoint_opening_assumption
        (finalProtocol A sized commit₁ commit₂ fun seed => (A seed).acceptAll) key
        (fun _ : Unit => answer σ) rel Solves tree εopen δsetup codes δ strategy →
      fiat_shamir_fixed (finalProtocol A sized commit₁ commit₂ fun seed => (A seed).acceptAll)
        key tag cod (answer σ) (FinalBad A) codes attack attackC n slack fserr →
      explained_path_lift (finalProtocol A sized commit₁ commit₂ fun seed => (A seed).acceptAll)
        key (fun _ : Unit => answer σ) rel strategy (fun seed => (A seed).game)
        (fun seed T => (R seed).NoValidRun T.close.claim.statement) codes codesT attackC
        attackT n m lifterr →
      (∀ seed, (A seed).Fits ε₀ draws) →
      (∀ seed kind, Function.Injective ((R seed).steps kind).val) →
      (∀ seed kind x, ((R seed).steps kind).val x < Fintype.card (ZMod q)) →
      1 ≤ finalBound slack fserr εopen δsetup (δ attackC n) (ε m) lifterr
        (List.replicate (draws + 3) ε₀) n := by
  obtain ⟨attack, Adv, admitted, forged⟩ :=
    direct_close_acceptAll_forged A sized commit₁ commit₂ key tag cod shown states
  refine ⟨attack, fun table opening fs lift fits hval hlt => ?_⟩
  have le := direct_close_final_composition A sized commit₁ commit₂
    (fun seed => (A seed).acceptAll) key tag cod codes codesT rel Solves strategy δ attack
    attackC attackT table opening fs lift fits hval hlt Adv admitted
  rw [forged] at le
  exact_mod_cast le

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued
