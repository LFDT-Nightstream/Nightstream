import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedMilestone
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedRejecting

/-!
# Variant R: degenerate parameters do not meet the milestone around any argument with public
rounds

Decision records: `paper/decisions/DR-050-final-composition.md` and
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 20.

`TwoSlotRFinalMilestone` shows, for the first register's argument, that a degenerate
verifier, profile or code does not meet the milestone. Here are the same theorems for
`Argued.DirectCloseFinalMilestone`, the milestone of the game around any argument with public
rounds and one test (`DirectCloseCoin.Argued`).

What each premise beside the four statements excludes.

* Acceptance excludes a degenerate `sized` and a degenerate opening argument: at
  `sized := fun _ => False` and for the argument that rejects everything the final verifier
  accepts nothing.
* The printed honest proof excludes a class `attack` too small to run the scheme.
* `Restorer.Codes.Faithful` excludes codes of the table game that read no final move at a
  path to an accepted transcript with no valid run, where such a path exists within the
  bounds. Such codes make the bound on the table game hold at 0 with no property of the game.
* The honest family excludes the one code that reads a single move.

* `Argued.not_milestone_of_no_control`, `Argued.not_milestone_of_rejecting`,
  `Argued.not_milestone_rejectAll`, `Argued.not_milestone_of_sized`,
  `Argued.not_milestone_of_onlyName`, `Argued.not_milestone_of_cleanCodes`: **the degenerate
  parameters do not meet it.**
* `Argued.cleanCodes`, `Argued.direct_close_table_zero_of_cleanCodes`,
  `Argued.prints_cleanCodes`, `Argued.cleanCodes_eq`, `Argued.not_faithful_cleanCodes`: the
  codes cut down to make the bound on the table game hold at 0.
-/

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
  (argue : ∀ seed, Key → Com₁ → Com₂ → (A seed).FineView → Game Bool)
  (key : List UInt8 → Key) (tag : List UInt8 → Fin cp → ZMod q)
  (cod : ∀ seed, Codec (ZMod q) ((finalProtocol A sized commit₁ commit₂ argue seed).real (key seed)))
  {α α' Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    ((finalProtocol A sized commit₁ commit₂ argue seed).real (key seed)) α)
  (codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (A seed).game α')
  (rel : ∀ seed, (finalProtocol A sized commit₁ commit₂ argue seed).protocol.Relaxation)
  (Solves : Key → Sol → Prop)
  (strategy : PathExtractor (finalProtocol A sized commit₁ commit₂ argue) key α Sol)
  (δ : MachineProfile → ℕ → ℝ) (attack attackC attackT : MachineProfile)

variable {A sized commit₁ commit₂ argue key tag cod codes codesT rel Solves strategy δ attack
  attackC attackT}

/-- **A profile `attack` with no control does not meet the milestone**, at any numbers: it
admits no machine, so none prints an honest proof. The Fiat-Shamir step holds for it at the
factor 1 and the error 0 (`fiat_shamir_fixed_of_no_control`). -/
theorem not_milestone_of_no_control (tape time : Polynomial ℕ)
    {n m tree stages : ℕ} {slack fserr εopen δsetup lifterr ε₀ target : ℝ} {ε : ℕ → ℝ} :
    ¬ DirectCloseFinalMilestone A sized commit₁ commit₂ argue key tag cod codes codesT rel
      Solves strategy δ ⟨0, tape, time⟩ attackC attackT n m tree stages slack fserr εopen δsetup
      lifterr ε₀ ε target := fun milestone => by
  obtain ⟨bits, Adv, admitted, -⟩ := milestone.2.2.1
  exact MachineProfile.not_admits_of_no_control tape time bits Adv admitted

/-- **A committed game that accepts at no end does not meet the milestone**, at any numbers:
its final verifier accepts no proof string. -/
theorem not_milestone_of_rejecting
    (rejects : Rejecting (finalProtocol A sized commit₁ commit₂ argue) key)
    {n m tree stages : ℕ} {slack fserr εopen δsetup lifterr ε₀ target : ℝ} {ε : ℕ → ℝ} :
    ¬ DirectCloseFinalMilestone A sized commit₁ commit₂ argue key tag cod codes codesT rel
      Solves strategy δ attack attackC attackT n m tree stages slack fserr εopen δsetup lifterr
      ε₀ ε target := fun milestone => by
  obtain ⟨proof, stmt, verified, -⟩ := milestone.2.1 []
  obtain ⟨v, result, -⟩ := (finalVerify_eq_true_iff _ _ _ _ _ _ _ _ _).mp verified
  exact rejects.finalResult tag cod (answer σ) [] proof v result

section Degenerate

variable (A sized commit₁ commit₂ key tag codesT rel Solves δ attack attackC attackT)

/-- **The opening argument that rejects everything does not meet the milestone**, although
all four statements hold for it at errors 0 (`direct_close_rejectAll_statements_closed`). -/
theorem not_milestone_rejectAll
    (cod : ∀ seed, Codec (ZMod q)
      ((finalProtocol A sized commit₁ commit₂ (rejectAll A) seed).real (key seed)))
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      ((finalProtocol A sized commit₁ commit₂ (rejectAll A) seed).real (key seed)) α)
    (rel : ∀ seed, (finalProtocol A sized commit₁ commit₂ (rejectAll A) seed).protocol.Relaxation)
    (strategy : PathExtractor (finalProtocol A sized commit₁ commit₂ (rejectAll A)) key α Sol)
    {n m tree stages : ℕ} {slack fserr εopen δsetup lifterr ε₀ target : ℝ} {ε : ℕ → ℝ} :
    ¬ DirectCloseFinalMilestone A sized commit₁ commit₂ (rejectAll A) key tag cod codes codesT
      rel Solves strategy δ attack attackC attackT n m tree stages slack fserr εopen δsetup
      lifterr ε₀ ε target :=
  not_milestone_of_rejecting (direct_close_rejectAll_rejecting A sized commit₁ commit₂ key)

/-- **No opening argument meets the milestone at the bound that nothing meets.** -/
theorem not_milestone_of_sized
    (argue : ∀ seed, Key → Com₁ → Com₂ → (A seed).FineView → Game Bool)
    (cod : ∀ seed, Codec (ZMod q)
      ((finalProtocol A (fun _ => False) commit₁ commit₂ argue seed).real (key seed)))
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      ((finalProtocol A (fun _ => False) commit₁ commit₂ argue seed).real (key seed)) α)
    (rel : ∀ seed,
      (finalProtocol A (fun _ => False) commit₁ commit₂ argue seed).protocol.Relaxation)
    (strategy : PathExtractor (finalProtocol A (fun _ => False) commit₁ commit₂ argue) key α Sol)
    {n m tree stages : ℕ} {slack fserr εopen δsetup lifterr ε₀ target : ℝ} {ε : ℕ → ℝ} :
    ¬ DirectCloseFinalMilestone A (fun _ => False) commit₁ commit₂ argue key tag cod codes
      codesT rel Solves strategy δ attack attackC attackT n m tree stages slack fserr εopen
      δsetup lifterr ε₀ ε target :=
  not_milestone_of_rejecting (direct_close_rejecting_of_sized A commit₁ commit₂ key argue)

/-- **At codes of the table game that read one move the class holds no honest family**: its
one prover names the path on which the first message is never sent, which the table game
does not accept. -/
theorem not_honest_of_onlyName :
    ¬ TableGameHonest (fun seed => (A seed).game)
      (fun seed => Restorer.Codes.onlyName (α := Unit) (unsent A seed) ()) attackT σ := by
  rintro ⟨tape, prover, n, prints, -, accepted⟩
  have one := accepted (fun _ => 0) (fun _ => false)
  rw [Restorer.eq_name_of_prints (unsent A) () prints] at one
  refine zero_ne_one (Eq.trans (Eq.symm (prob_zero_of_all _ _ ?_)) one)
  rintro ⟨T, result, -⟩
  cases result

/-- **Codes of the table game that read one move do not meet the milestone**, although the
bound on the table game holds at 0 for them (`direct_close_table_zero_of_onlyName`). -/
theorem not_milestone_of_onlyName
    (argue : ∀ seed, Key → Com₁ → Com₂ → (A seed).FineView → Game Bool)
    (cod : ∀ seed, Codec (ZMod q)
      ((finalProtocol A sized commit₁ commit₂ argue seed).real (key seed)))
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      ((finalProtocol A sized commit₁ commit₂ argue seed).real (key seed)) α)
    (rel : ∀ seed, (finalProtocol A sized commit₁ commit₂ argue seed).protocol.Relaxation)
    (strategy : PathExtractor (finalProtocol A sized commit₁ commit₂ argue) key α Sol)
    {n m tree stages : ℕ} {slack fserr εopen δsetup lifterr ε₀ target : ℝ} {ε : ℕ → ℝ} :
    ¬ DirectCloseFinalMilestone A sized commit₁ commit₂ argue key tag cod codes
      (fun seed => Restorer.Codes.onlyName (α := Unit) (unsent A seed) ()) rel Solves strategy
      δ attack attackC attackT n m tree stages slack fserr εopen δsetup lifterr ε₀ ε target :=
  fun milestone => not_honest_of_onlyName A attackT milestone.2.2.2.2.1

end Degenerate

section Cut

variable (A sized commit₁ commit₂ argue key tag cod codes rel Solves strategy δ attack attackC
  attackT) (codesT)

/-- **The codes of the table game that read no final move at a path to an accepted
transcript with no valid run**, cut down from any codes. -/
noncomputable def cleanCodes (seed : List UInt8) :
    Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (A seed).game α' :=
  (codesT seed).clean (BadResult (R := R) (Ds := Ds) (E := E) seed)

/-- **The bound on the table game holds at 0 at the cut codes**, at every profile and every
setup. No property of the game is used: the class at these codes holds no prover that names
a path to an accepted transcript with no valid run. -/
theorem direct_close_table_zero_of_cleanCodes :
    TableGameSound (fun seed => (A seed).game) (cleanCodes A codesT) attackT σ (fun _ => 0) := by
  intro tape prover n prints atMost
  obtain ⟨-, play, -, reads⟩ := prints
  refine (seedMean_eq fun z t => ?_).le
  refine prob_zero_of_all _ _ ((Restorer.all_erase_of_clean _ _ (fun es m plays =>
    Restorer.Codes.clean_move (reads z t es m plays)) []).mono ?_)
  rintro y none ⟨T, result, bad⟩
  exact none ⟨some T, result, T, rfl, bad⟩

/-- **A family printed at the first codes whose moves are all clean is printed at the cut
codes**, by the same machine within the same profile. So an honest family of the first
codes is one of the cut codes, and the premise `TableGameHonest` does not tell
the two apart. -/
theorem prints_cleanCodes {profile : MachineProfile} {tape : ℕ}
    {prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (A seed).game α'}
    (prints : Restorer.Prints profile tape codesT prover)
    (clean : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool) es m,
      Restorer.Plays (prover (List.ofFn z) b) es m →
        m.Clean (BadResult (R := R) (Ds := Ds) (E := E) (List.ofFn z))) :
    Restorer.Prints profile tape (cleanCodes A codesT) prover := by
  classical
  obtain ⟨fits, play, admitted, reads⟩ := prints
  refine ⟨fits, play, admitted, fun z b es m plays => ?_⟩
  exact Option.bind_eq_some_iff.mpr
    ⟨m, reads z b es m plays, ite_eq_left (clean z b es m plays)⟩

/-- **Where no path of the table game is walked to an accepted transcript with no valid
run, the cut codes are the codes.** The bound at 0 is then a fact of the game. -/
theorem cleanCodes_eq
    (none : ∀ seed (p : Pos (A seed).game) log T, walk log (A seed).game p = some (some T) →
      ¬ (R seed).NoValidRun T.close.claim.statement) :
    cleanCodes A codesT = codesT :=
  funext fun seed => Restorer.Codes.clean_eq (codesT seed) fun p log _ walked ⟨T, result, bad⟩ =>
    none seed p log T (walked.trans (congrArg some result)) bad

/-- **Where a path within the bounds of the final verifier is walked to an accepted
transcript with no valid run, the cut codes are not faithful.** -/
theorem not_faithful_cleanCodes [Nonempty α'] {seed : List UInt8} {p : Pos (A seed).game}
    (here : FinalWithin A sized seed p) {log : Log (Option ((R seed).CoinTranscript (Ds seed) E))}
    {T : (R seed).CoinTranscript (Ds seed) E} (walked : walk log (A seed).game p = some (some T))
    (bad : (R seed).NoValidRun T.close.claim.statement) :
    ¬ (cleanCodes A codesT seed).Faithful (FinalWithin A sized seed) :=
  Restorer.Codes.not_faithful_clean (codesT seed) (Classical.arbitrary α') here walked
    ⟨T, rfl, bad⟩

/-- **The cut codes do not meet the milestone** where a path within the bounds of the final
verifier is walked to an accepted transcript with no valid run, although the bound on the
table game holds at 0 for them (`direct_close_table_zero_of_cleanCodes`). Where there is no
such path within or beyond the bounds they are the codes they were cut from
(`cleanCodes_eq`). -/
theorem not_milestone_of_cleanCodes [Nonempty α'] {seed : List UInt8} {p : Pos (A seed).game}
    (here : FinalWithin A sized seed p) {log : Log (Option ((R seed).CoinTranscript (Ds seed) E))}
    {T : (R seed).CoinTranscript (Ds seed) E} (walked : walk log (A seed).game p = some (some T))
    (bad : (R seed).NoValidRun T.close.claim.statement)
    {n m tree stages : ℕ} {slack fserr εopen δsetup lifterr ε₀ target : ℝ} {ε : ℕ → ℝ} :
    ¬ DirectCloseFinalMilestone A sized commit₁ commit₂ argue key tag cod codes
      (cleanCodes A codesT) rel Solves strategy δ attack attackC attackT n m tree stages slack
      fserr εopen δsetup lifterr ε₀ ε target :=
  fun milestone => not_faithful_cleanCodes A sized codesT here walked bad (milestone.2.2.2.1 seed)

end Cut

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued
