import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalAcceptAll
import ProtogaLattice.Proofs.Compression.Commit.Rejecting

/-!
# Variant R: the direct close with a verifier that accepts nothing

Decision record: `paper/decisions/DR-050-final-composition.md`.

`direct_close_final_composition` takes the bound `sized`, the opening argument and the codes
of both games as parameters. Two choices make its verifier accept nothing: the opening
argument that rejects everything, and the bound `sized := fun _ => False`. For the first,
all four statements of the theorem hold with every error 0, at codes of the table game that
read one move. So "the four statements hold with a bound below 1" is true of a verifier that
no honest prover satisfies, and is not a milestone. The milestone is
`Proofs.IVC.Scheme.TwoSlotRFinalMilestone`.

* `rejectAll`, `direct_close_rejectAll_rejecting`: **the opening argument that rejects
  everything**, and the committed game with it accepts at no end.
* `direct_close_rejecting_of_sized`, `direct_close_final_verify_false_of_sized`: **at the
  bound that nothing meets the final verifier accepts nothing**, whatever the opening
  argument.
* `unsent`, `direct_close_table_zero_of_onlyName`: at codes that read one move the bound on
  the table game holds at 0.
* `direct_close_rejectAll_statements`, `direct_close_rejectAll_statements_closed`: **all
  four statements at errors 0** for the argument that rejects everything.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open ProtogaLattice.RoK.PermQuery

theorem protocol_real_rejecting {Key V A Ts₀ Cs₀ P : Type} (view : P → V)
    (check : Ts₀ → P → Option A) (key : Key) :
    ∀ (g : TGame Ts₀ P) {Ts Cs : Type} (pt : Ts → Option Ts₀) (pc : Cs → Cs₀) (cs : Cs),
      ((g.protocol view check (fun _ _ _ => Game.pure false) pt pc).real key cs).Ends
        fun y => y.2 = false := by
  intro g
  induction g with
  | pure p => exact fun _ _ _ => rfl
  | draw C bad next ih => exact fun pt pc cs c => ih c pt pc cs
  | recv M next ih => exact fun pt pc cs m => ih _ _ _ (cs, m.2)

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
  (key : List UInt8 → Key)

/-- The opening argument that rejects everything. -/
def rejectAll (seed : List UInt8) : Key → Com₁ → Com₂ → (S seed).FineView → Game Bool :=
  fun _ _ _ _ => .pure false

/-- **With the argument that rejects everything, at every `sized`, commitments and key, the
committed game of the direct close accepts at no end.** -/
theorem direct_close_rejectAll_rejecting :
    Rejecting (finalProtocol S sized commit₁ commit₂ (rejectAll S)) key := by
  rintro seed ⟨x₁, c₁⟩
  show ((S seed).fineRest sized (commit₂ seed) (rejectAll S seed) x₁).real (key seed) ((), c₁)
    |>.Ends _
  rcases x₁ with _ | x₁
  · rfl
  · rintro x point ⟨x₂, c₂⟩
    rcases x₂ with _ | x₂
    · rfl
    · exact fun batch => protocol_real_rejecting _ _ (key seed) _ _ _ _

/-- **With any argument, at `sized := fun _ => False` the committed game accepts at no
end**: no clear part of the main table is within the bound. -/
theorem direct_close_rejecting_of_sized
    (argue : ∀ seed, Key → Com₁ → Com₂ → (S seed).FineView → Game Bool) :
    Rejecting (finalProtocol S (fun _ => False) commit₁ commit₂ argue) key := by
  rintro seed ⟨x₁, c₁⟩
  show ((S seed).fineRest (fun _ => False) (commit₂ seed) (argue seed) x₁).real (key seed)
    ((), c₁) |>.Ends _
  rcases x₁ with _ | x₁
  · rfl
  · rintro x point ⟨x₂, c₂⟩
    rcases x₂ with _ | x₂
    · rfl
    · exact x₂.2.elim

variable (tag : List UInt8 → Fin cp → ZMod q)

/-- **The final verifier accepts nothing at `sized := fun _ => False`**, for every opening
argument, the one that accepts everything included. -/
theorem direct_close_final_verify_false_of_sized
    (argue : ∀ seed, Key → Com₁ → Com₂ → (S seed).FineView → Game Bool)
    (cod : ∀ seed, Codec (ZMod q)
      ((finalProtocol S (fun _ => False) commit₁ commit₂ argue seed).real (key seed)))
    (seed : List UInt8) (stmt : Claim (R seed).types Unit) (proof : List (ZMod q)) :
    directCloseFinalVerify S (fun _ => False) commit₁ commit₂ argue key tag cod seed stmt proof =
      false := by
  rw [Bool.eq_false_iff]
  intro verified
  obtain ⟨v, result, -⟩ := (finalVerify_eq_true_iff _ _ _ _ _ _ _ _ _).mp verified
  exact (direct_close_rejecting_of_sized S commit₁ commit₂ key argue).finalResult tag cod (answer σ) seed
    proof v result

variable (cod : ∀ seed, Codec (ZMod q)
    ((finalProtocol S sized commit₁ commit₂ (rejectAll S) seed).real (key seed)))
  {α Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    ((finalProtocol S sized commit₁ commit₂ (rejectAll S) seed).real (key seed)) α)
  (rel : ∀ seed, (finalProtocol S sized commit₁ commit₂ (rejectAll S) seed).protocol.Relaxation)
  (Solves : Key → Sol → Prop)

/-- The path of the table game on which the first message is never sent. -/
def unsent (seed : List UInt8) : Pos (S seed).game :=
  (none : Option (Σ _ : Option (S seed).First, Pos _))

/-- **The bound of the table game holds at 0, at every profile**, at the codes that read
every string as the move that names the unsent path. The codes are a parameter of
`direct_close_final_composition`. -/
theorem direct_close_table_zero_of_onlyName (attackT : MachineProfile) :
    DirectCloseCompressedSound S (fun seed => Restorer.Codes.onlyName (α := Unit) (unsent S seed) ()) attackT
      (fun _ => 0) := by
  intro tape prover n prints atMost
  refine (seedMean_eq fun z t => ?_).le
  rw [Restorer.eq_name_of_prints (unsent S) () prints z t]
  refine prob_zero_of_all _ _ ?_
  rintro ⟨T, result, -⟩
  cases result

/-- **All four statements of `direct_close_final_composition` hold with every error 0** for
the opening argument that rejects everything, at every `sized`, commitments, key, tags,
codec, relaxed openings and predicate of a solution, where one machine within `attackC`
prints a family of the committed games and one within `attackT` prints the family that names
the unsent path of the table game. The bound is then `(n + 1) · stages · ε₀`. -/
theorem direct_close_rejectAll_statements (attack attackC attackT : MachineProfile) {n tree tape : ℕ}
    (prover : CommittedProvers (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (finalProtocol S sized commit₁ commit₂ (rejectAll S)) key α tape)
    (prints : Restorer.Prints
      (g := fun seed => (finalProtocol S sized commit₁ commit₂ (rejectAll S) seed).real (key seed))
      attackC tape codes prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool), (prover (List.ofFn z) b).AtMost n)
    (printsT : Restorer.Prints (T := PermQuery (Block (ZMod q) rt cp))
      (F := Block (ZMod q) rt cp) (g := fun seed => (S seed).game) attackT 0
      (fun seed => Restorer.Codes.onlyName (unsent S seed) ())
      fun seed _ => .name (unsent S seed) ()) :
    DirectCloseCompressedSound S (fun seed => Restorer.Codes.onlyName (α := Unit) (unsent S seed) ()) attackT
        (fun _ => 0) ∧
      two_checkpoint_opening_assumption (finalProtocol S sized commit₁ commit₂ (rejectAll S)) key
        (fun _ : Unit => answer σ) rel Solves tree 0 0 codes (fun _ _ => 0)
        (PathExtractor.silent (finalProtocol S sized commit₁ commit₂ (rejectAll S)) key α Sol) ∧
      fiat_shamir_fixed (finalProtocol S sized commit₁ commit₂ (rejectAll S)) key tag cod
        (answer σ) (FinalBad S) codes attack attackC n 1 0 ∧
      explained_path_lift (finalProtocol S sized commit₁ commit₂ (rejectAll S)) key
        (fun _ : Unit => answer σ) rel
        (PathExtractor.silent (finalProtocol S sized commit₁ commit₂ (rejectAll S)) key α Sol)
        (fun seed => (S seed).game)
        (fun seed T => (R seed).NoValidRun T.close.claim.statement) codes
        (fun seed => Restorer.Codes.onlyName (unsent S seed) ()) attackC attackT n 0 0 ∧
      ∀ es : List ℝ, finalBound 1 0 0 0 0 0 0 es n = ((n + 1 : ℕ) : ℝ) * es.sum :=
  ⟨direct_close_table_zero_of_onlyName S attackT,
    (direct_close_rejectAll_rejecting S sized commit₁ commit₂ key).opening_zero _ rel Solves tree codes,
    (direct_close_rejectAll_rejecting S sized commit₁ commit₂ key).fs_zero tag cod (answer σ) (FinalBad S) attack
      prover prints atMost,
    explained_path_lift_silent prover prints atMost _ printsT fun _ _ => .name _ _ _,
    fun es => by unfold finalBound; ring⟩

/-- **The same with no premise about a class**: for every setup, `sized`, commitments, key,
tags and codec there are codes of both games and two profiles at which all four statements
hold with every error 0, at every profile `attack`. -/
theorem direct_close_rejectAll_statements_closed (attack : MachineProfile) (tree : ℕ) :
    ∃ (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        ((finalProtocol S sized commit₁ commit₂ (rejectAll S) seed).real (key seed)) Unit)
      (attackC attackT : MachineProfile),
    DirectCloseCompressedSound S (fun seed => Restorer.Codes.onlyName (α := Unit) (unsent S seed) ()) attackT
        (fun _ => 0) ∧
      two_checkpoint_opening_assumption (finalProtocol S sized commit₁ commit₂ (rejectAll S)) key
        (fun _ : Unit => answer σ) rel Solves tree 0 0 codes (fun _ _ => 0)
        (PathExtractor.silent (finalProtocol S sized commit₁ commit₂ (rejectAll S)) key Unit Sol) ∧
      fiat_shamir_fixed (finalProtocol S sized commit₁ commit₂ (rejectAll S)) key tag cod
        (answer σ) (FinalBad S) codes attack attackC 0 1 0 ∧
      explained_path_lift (finalProtocol S sized commit₁ commit₂ (rejectAll S)) key
        (fun _ : Unit => answer σ) rel
        (PathExtractor.silent (finalProtocol S sized commit₁ commit₂ (rejectAll S)) key Unit Sol)
        (fun seed => (S seed).game)
        (fun seed T => (R seed).NoValidRun T.close.claim.statement) codes
        (fun seed => Restorer.Codes.onlyName (unsent S seed) ()) attackC attackT 0 0 0 ∧
      ∀ es : List ℝ, finalBound 1 0 0 0 0 0 0 es 0 = es.sum := by
  obtain ⟨attackC, prints⟩ := Restorer.exists_prints
    (T := PermQuery (Block (ZMod q) rt cp)) (F := Block (ZMod q) rt cp)
    (g := fun seed => (finalProtocol S sized commit₁ commit₂ (rejectAll S) seed).real (key seed))
    0 (fun seed => Restorer.Codes.onlyName (Pos.leaf _) ()) (fun seed _ => .name (Pos.leaf _) ())
    (fun _ _ _ _ _ _ plays plays' _ => by cases plays; cases plays'; rfl)
    (fun _ _ _ _ plays => by cases plays; exact ⟨[], rfl⟩)
  obtain ⟨attackT, printsT⟩ := Restorer.exists_prints
    (T := PermQuery (Block (ZMod q) rt cp)) (F := Block (ZMod q) rt cp)
    (g := fun seed => (S seed).game)
    0 (fun seed => Restorer.Codes.onlyName (unsent S seed) ()) (fun seed _ => .name (unsent S seed) ())
    (fun _ _ _ _ _ _ plays plays' _ => by cases plays; cases plays'; rfl)
    (fun _ _ _ _ plays => by cases plays; exact ⟨[], rfl⟩)
  obtain ⟨table, opening, fs, lift, bound⟩ := direct_close_rejectAll_statements S sized commit₁ commit₂ key tag cod _
    rel Solves attack attackC attackT (n := 0) (tree := tree) _ prints
    (fun _ _ => .name _ _ _) printsT
  exact ⟨_, attackC, attackT, table, opening, fs, lift, fun es => by
    rw [bound es]; norm_num⟩

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
