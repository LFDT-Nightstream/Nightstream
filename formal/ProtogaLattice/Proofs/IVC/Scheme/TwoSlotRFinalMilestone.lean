import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalRejecting

/-!
# Variant R: the milestone for the final verifier of the direct close

Decision record: `paper/decisions/DR-050-final-composition.md`.

A bound below 1 for `direct_close_final_composition` is reached by a verifier that accepts
nothing (`direct_close_rejectAll_statements_closed`). The milestone is therefore a statement
about one opening argument, with the commitments, the bound `sized` and the codes of both
games fixed: the argument is complete, the final verifier accepts a proof for a statement
with a valid run at every seed, the class of the table game's provers holds an honest
family, the four statements hold, and their bound is below 1.

The two premises about acceptance are the tie between the parameters and an honest prover.
The first makes a degenerate `sized` or opening argument visible: at `sized := fun _ => False`
and for the argument that rejects everything the final verifier accepts nothing. The second
makes degenerate codes of the table game visible: at codes that read one move the class
holds one prover, which the table game never accepts. Neither pins the codes. At the v1
sizes the codes of the table game are the canonical `v1Codes`.

* `DirectCloseFinalMilestone`: **the milestone, as a proposition.**
* `DirectCloseFinalMilestone.sound`: what it gives: the bound of the composition, below 1.
* `not_milestone_of_rejecting`, `not_milestone_rejectAll`, `not_milestone_of_sized`,
  `not_milestone_of_onlyName`: **the degenerate parameters do not meet it.**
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
  (key : List UInt8 → Key) (tag : List UInt8 → Fin cp → ZMod q)
  (cod : ∀ seed, Codec (ZMod q) ((finalProtocol S sized commit₁ commit₂ argue seed).real (key seed)))
  {α α' Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    ((finalProtocol S sized commit₁ commit₂ argue seed).real (key seed)) α)
  (codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (S seed).game α')
  (rel : ∀ seed, (finalProtocol S sized commit₁ commit₂ argue seed).protocol.Relaxation)
  (Solves : Key → Sol → Prop)
  (strategy : PathExtractor (finalProtocol S sized commit₁ commit₂ argue) key α Sol)
  (δ : MachineProfile → ℕ → ℝ) (attack attackC attackT : MachineProfile)

/-- **The milestone for the final verifier of the direct close.** One opening argument
`argue`, with the commitments, the bound `sized`, the key, the codec and the codes of both
games fixed, for which all of the following hold.

* The argument is complete along the honest commitments, at every seed
  (`CommitProtocol.ArgueComplete`).
* At every seed the final verifier accepts some proof string for a statement that has a
  valid run of the application.
* One machine within `attackT` prints, at the codes of the table game, a family that the
  table game accepts with probability 1 on a claim with a valid run
  (`DirectCloseCompressedHonest`).
* The four statements of `direct_close_final_composition` hold: the bound on the table game,
  the opening assumption with a second commitment, the Fiat-Shamir step and the lift.
* The bound of the composition at their numbers, over `stages` stage errors `ε₀`, is below 1.

A verifier that accepts nothing has the last two and not the second
(`not_milestone_of_rejecting`). The proposition is about the parameters it names. It does
not say that the opening argument is succinct or that the commitments hide or bind. -/
def DirectCloseFinalMilestone (n m tree stages : ℕ)
    (slack fserr εopen δsetup lifterr ε₀ : ℝ) (ε : ℕ → ℝ) : Prop :=
  (∀ seed, (finalProtocol S sized commit₁ commit₂ argue seed).protocol.ArgueComplete (key seed)
    () ()) ∧
  (∀ seed, ∃ (proof : List (ZMod q)) (stmt : Claim (R seed).types Unit),
    directCloseFinalVerify S sized commit₁ commit₂ argue key tag cod seed stmt proof = true ∧
      ¬ (R seed).NoValidRun stmt) ∧
  DirectCloseCompressedHonest S codesT attackT ∧
  DirectCloseCompressedSound S codesT attackT ε ∧
  two_checkpoint_opening_assumption (finalProtocol S sized commit₁ commit₂ argue) key
    (fun _ : Unit => answer σ) rel Solves tree εopen δsetup codes δ strategy ∧
  fiat_shamir_fixed (finalProtocol S sized commit₁ commit₂ argue) key tag cod (answer σ)
    (FinalBad S) codes attack attackC n slack fserr ∧
  explained_path_lift (finalProtocol S sized commit₁ commit₂ argue) key
    (fun _ : Unit => answer σ) rel strategy (fun seed => (S seed).game)
    (fun seed T => (R seed).NoValidRun T.close.claim.statement) codes codesT attackC attackT
    n m lifterr ∧
  finalBound slack fserr εopen δsetup (δ attackC n) (ε m) lifterr
    (List.replicate stages ε₀) n < 1

variable {S sized commit₁ commit₂ argue key tag cod codes codesT rel Solves strategy δ attack
  attackC attackT}

/-- **What the milestone gives.** With the facts of a setup (`fits`, `hval`, `hlt`, `bound`,
`vars`, theorems at the v1 sizes), every machine that `attack` admits prints a proof string
that the final verifier accepts for a statement with no valid run with probability at most
the bound of the composition, and that bound is below 1. -/
theorem DirectCloseFinalMilestone.sound {n m tree rounds wVars : ℕ}
    {slack fserr εopen δsetup lifterr ε₀ : ℝ} {ε : ℕ → ℝ}
    (milestone : DirectCloseFinalMilestone S sized commit₁ commit₂ argue key tag cod codes
      codesT rel Solves strategy δ attack attackC attackT n m tree (rounds + wVars + 10) slack
      fserr εopen δsetup lifterr ε₀ ε)
    (fits : ∀ seed, (S seed).Fits ε₀)
    (hval : ∀ seed kind, Function.Injective ((R seed).steps kind).val)
    (hlt : ∀ seed kind x, ((R seed).steps kind).val x < Fintype.card (ZMod q))
    (bound : ∀ seed V, ((S seed).batch V).n ≤ rounds) (vars : ∀ seed, (S seed).wVars = wVars)
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : attack.Admits bits Adv) :
    ((evidenceChance 32 Adv (FinalBreak S sized commit₁ commit₂ argue key tag cod) : ℚ) : ℝ) ≤
        finalBound slack fserr εopen δsetup (δ attackC n) (ε m) lifterr
          (List.replicate (rounds + wVars + 10) ε₀) n ∧
      finalBound slack fserr εopen δsetup (δ attackC n) (ε m) lifterr
        (List.replicate (rounds + wVars + 10) ε₀) n < 1 :=
  ⟨direct_close_final_composition S sized commit₁ commit₂ argue key tag cod codes codesT rel
    Solves strategy δ attack attackC attackT milestone.2.2.2.1 milestone.2.2.2.2.1
    milestone.2.2.2.2.2.1 milestone.2.2.2.2.2.2.1 fits hval hlt bound vars Adv admitted,
    milestone.2.2.2.2.2.2.2⟩

/-- **A committed game that accepts at no end does not meet the milestone**, at any numbers:
its final verifier accepts no proof string. -/
theorem not_milestone_of_rejecting
    (rejects : Rejecting (finalProtocol S sized commit₁ commit₂ argue) key)
    {n m tree stages : ℕ} {slack fserr εopen δsetup lifterr ε₀ : ℝ} {ε : ℕ → ℝ} :
    ¬ DirectCloseFinalMilestone S sized commit₁ commit₂ argue key tag cod codes codesT rel
      Solves strategy δ attack attackC attackT n m tree stages slack fserr εopen δsetup lifterr
      ε₀ ε := fun milestone => by
  obtain ⟨proof, stmt, verified, -⟩ := milestone.2.1 []
  obtain ⟨v, result, -⟩ := (finalVerify_eq_true_iff _ _ _ _ _ _ _ _ _).mp verified
  exact rejects.finalResult tag cod (answer σ) [] proof v result

section Degenerate

variable (S sized commit₁ commit₂ key tag codesT rel Solves δ attack attackC attackT)

/-- **The opening argument that rejects everything does not meet the milestone**, although
all four statements hold for it at errors 0 (`direct_close_rejectAll_statements_closed`). -/
theorem not_milestone_rejectAll
    (cod : ∀ seed, Codec (ZMod q)
      ((finalProtocol S sized commit₁ commit₂ (rejectAll S) seed).real (key seed)))
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      ((finalProtocol S sized commit₁ commit₂ (rejectAll S) seed).real (key seed)) α)
    (rel : ∀ seed, (finalProtocol S sized commit₁ commit₂ (rejectAll S) seed).protocol.Relaxation)
    (strategy : PathExtractor (finalProtocol S sized commit₁ commit₂ (rejectAll S)) key α Sol)
    {n m tree stages : ℕ} {slack fserr εopen δsetup lifterr ε₀ : ℝ} {ε : ℕ → ℝ} :
    ¬ DirectCloseFinalMilestone S sized commit₁ commit₂ (rejectAll S) key tag cod codes codesT
      rel Solves strategy δ attack attackC attackT n m tree stages slack fserr εopen δsetup
      lifterr ε₀ ε :=
  not_milestone_of_rejecting (direct_close_rejectAll_rejecting S sized commit₁ commit₂ key)

/-- **No opening argument meets the milestone at the bound that nothing meets.** -/
theorem not_milestone_of_sized
    (argue : ∀ seed, Key → Com₁ → Com₂ → (S seed).FineView → Game Bool)
    (cod : ∀ seed, Codec (ZMod q)
      ((finalProtocol S (fun _ => False) commit₁ commit₂ argue seed).real (key seed)))
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      ((finalProtocol S (fun _ => False) commit₁ commit₂ argue seed).real (key seed)) α)
    (rel : ∀ seed,
      (finalProtocol S (fun _ => False) commit₁ commit₂ argue seed).protocol.Relaxation)
    (strategy : PathExtractor (finalProtocol S (fun _ => False) commit₁ commit₂ argue) key α Sol)
    {n m tree stages : ℕ} {slack fserr εopen δsetup lifterr ε₀ : ℝ} {ε : ℕ → ℝ} :
    ¬ DirectCloseFinalMilestone S (fun _ => False) commit₁ commit₂ argue key tag cod codes
      codesT rel Solves strategy δ attack attackC attackT n m tree stages slack fserr εopen
      δsetup lifterr ε₀ ε :=
  not_milestone_of_rejecting (direct_close_rejecting_of_sized S commit₁ commit₂ key argue)

/-- **At codes of the table game that read one move the class holds no honest family**: its
one prover names the path on which the first message is never sent, which the table game
does not accept. -/
theorem not_honest_of_onlyName :
    ¬ DirectCloseCompressedHonest S
      (fun seed => Restorer.Codes.onlyName (α := Unit) (unsent S seed) ()) attackT := by
  rintro ⟨tape, prover, n, prints, -, accepted⟩
  have one := accepted (fun _ => 0) (fun _ => false)
  rw [Restorer.eq_name_of_prints (unsent S) () prints] at one
  refine zero_ne_one (Eq.trans (Eq.symm (prob_zero_of_all _ _ ?_)) one)
  rintro ⟨T, result, -⟩
  cases result

/-- **Codes of the table game that read one move do not meet the milestone**, although the
bound on the table game holds at 0 for them (`direct_close_table_zero_of_onlyName`). -/
theorem not_milestone_of_onlyName
    (argue : ∀ seed, Key → Com₁ → Com₂ → (S seed).FineView → Game Bool)
    (cod : ∀ seed, Codec (ZMod q)
      ((finalProtocol S sized commit₁ commit₂ argue seed).real (key seed)))
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      ((finalProtocol S sized commit₁ commit₂ argue seed).real (key seed)) α)
    (rel : ∀ seed, (finalProtocol S sized commit₁ commit₂ argue seed).protocol.Relaxation)
    (strategy : PathExtractor (finalProtocol S sized commit₁ commit₂ argue) key α Sol)
    {n m tree stages : ℕ} {slack fserr εopen δsetup lifterr ε₀ : ℝ} {ε : ℕ → ℝ} :
    ¬ DirectCloseFinalMilestone S sized commit₁ commit₂ argue key tag cod codes
      (fun seed => Restorer.Codes.onlyName (α := Unit) (unsent S seed) ()) rel Solves strategy
      δ attack attackC attackT n m tree stages slack fserr εopen δsetup lifterr ε₀ ε :=
  fun milestone => not_honest_of_onlyName S attackT milestone.2.2.1

end Degenerate

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
