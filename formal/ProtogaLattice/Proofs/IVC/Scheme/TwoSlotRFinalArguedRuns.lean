import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedWitness
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedRejecting
import ProtogaLattice.Proofs.Compression.Game.DrawRuns

/-!
# Variant R: the runs of draws of the committed game around an argument with public rounds

Decision record: `paper/decisions/DR-052-two-slot-ivc-sound.md`, section 4.

The proved Fiat-Shamir step over a uniform permutation charges `D` restorations for each
permutation call, where no more than `D` draws of the committed game follow one another
with no message between them (`Game.RunsLe`). The committed game ends in the opening
argument, a parameter, so its runs are a fact of the parts. Here the bound is proved for an
opening argument with a bounded number of draws of its own, and for the truncated tables,
whose argument has none.

* `Game.RunsLe.of_drawsLe`: a game with at most `d` draws on a path has runs of at most `d`
  draws.
* `TGame.protocol_real_drawsLe`: the committed game of a game with public messages has the
  draws of that game and of the opening argument.
* `Argued.final_real_drawsLe`, `Argued.final_runsLe`: **the committed game of a seed has
  at most `draws + 3 + a` draws on a path**, and so runs of at most that many, where the
  opening argument has at most `a` and some pair of tables exists.
* `Argued.truncated_tables_of_accepted`: **where the final verifier of the truncated tables
  accepts a proof string, a pair of tables exists.**
* `Argued.truncated_runsLe`: **the committed game of the truncated tables has runs of at
  most `draws + 3` draws** at every seed with an accepted proof string.

What is not shown. Nothing bounds the runs of a committed game whose opening argument is a
parameter. The count `draws + 3 + a` is the draws of a whole path, which a run does not
exceed; it is not the least bound.
-/

namespace ProtogaLattice.Compression

namespace Game

variable {α : Type}

/-- **A game with at most `d` draws on a path has runs of at most `d` draws**, after any
`k` draws with `k + d ≤ D`. -/
theorem RunsLe.of_drawsLe : ∀ {g : Game α} {d D k : ℕ}, g.DrawsLe d → k + d ≤ D → RunsLe D g k
  | pure _, _, _, _, _, _ => trivial
  | draw _ _ _, _, _, _, within, room =>
      ⟨by have := within.1; omega, fun c =>
        RunsLe.of_drawsLe (within.2 c) (by have := within.1; omega)⟩
  | recv _ _, _, _, _, within, room => fun m => RunsLe.of_drawsLe (within m) (by omega)

end Game

namespace TGame

variable {Key V A Ts₀ Cs₀ P : Type} (view : P → V) (check : Ts₀ → P → Option A)
  (argue : Key → Cs₀ → P → Game Bool) (key : Key)

/-- **The committed game of a game with public messages has the draws of the game on any
tables, and those of the opening argument.** -/
theorem protocol_real_drawsLe {a : ℕ} (quiet : ∀ cs p, (argue key cs p).DrawsLe a)
    (t : Ts₀) :
    ∀ (g : TGame Ts₀ P) {d : ℕ}, (g.run t).DrawsLe d →
      ∀ {Ts Cs : Type} (pt : Ts → Option Ts₀) (pc : Cs → Cs₀) (cs : Cs),
        ((g.protocol view check argue pt pc).real key cs).DrawsLe (d + a) := by
  intro g
  induction g with
  | pure p =>
      intro d _ Ts Cs pt pc cs
      show ((argue key (pc cs) p).bind fun ok => Game.pure (view p, ok)).DrawsLe _
      exact (Game.DrawsLe.bind (k := fun ok => Game.pure (view p, ok)) (b := 0)
        (quiet (pc cs) p) fun _ => trivial).mono (by omega)
  | draw C bad next ih =>
      intro d within Ts Cs pt pc cs
      exact ⟨by have := within.1; omega, fun c =>
        (ih c (within.2 c) pt pc cs).mono (by have := within.1; omega)⟩
  | recv M next ih =>
      intro d within Ts Cs pt pc cs m
      exact ih m.1 (within m.1) _ _ (cs, m.2)

end TGame

end ProtogaLattice.Compression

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
  {A : ∀ seed, (S seed).Argued} {sized : Shown → Prop}

section Parts

variable {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (commit₁ : ∀ seed, Key → Option (S seed).First → Com₁)
  (commit₂ : ∀ seed, Key → Option (S seed).Main → Com₂)
  (argue : ∀ seed, Key → Com₁ → Com₂ → (A seed).FineView → Game Bool)
  (key : List UInt8 → Key)

/-- **A path of the committed game of a seed has at most `draws + 3 + a` draws**: the
positions, the consistency point, the batching challenge, the draws of the rounds, and at
most `a` draws of the opening argument. A pair of tables is asked because the bound on the
rounds (`Fits.short`) is stated on tables. -/
theorem final_real_drawsLe {ε : ℝ} {draws a : ℕ} (seed : List UInt8)
    (fits : (A seed).Fits ε draws) (tables : (S seed).First × (S seed).Main)
    (quiet : ∀ c₁ c₂ v, (argue seed (key seed) c₁ c₂ v).DrawsLe a) :
    ((finalProtocol A sized commit₁ commit₂ argue seed).real (key seed)).DrawsLe
      (draws + 3 + a) := by
  rintro ⟨x₁, c₁⟩
  show (((A seed).fineRest sized (commit₂ seed) (argue seed) x₁).real (key seed)
    ((), c₁)).DrawsLe _
  rcases x₁ with _ | x₁
  · trivial
  · refine ⟨by omega, fun x => ⟨by omega, fun point => ?_⟩⟩
    rintro ⟨x₂, c₂⟩
    rcases x₂ with _ | x₂
    · trivial
    · refine ⟨by omega, fun batch => ?_⟩
      exact (TGame.protocol_real_drawsLe _ _ _ (key seed) (fun _ _ => quiet _ _ _) tables _
        (fits.short _ tables) _ _ _).mono (by omega)

/-- **The committed game of a seed has runs of at most `draws + 3 + a` draws**, where the
opening argument has at most `a` draws on a path and some pair of tables exists. -/
theorem final_runsLe {ε : ℝ} {draws a : ℕ} (seed : List UInt8)
    (fits : (A seed).Fits ε draws) (tables : (S seed).First × (S seed).Main)
    (quiet : ∀ c₁ c₂ v, (argue seed (key seed) c₁ c₂ v).DrawsLe a) :
    RunsLe (draws + 3 + a)
      ((finalProtocol A sized commit₁ commit₂ argue seed).real (key seed)) 0 :=
  RunsLe.of_drawsLe (final_real_drawsLe commit₁ commit₂ argue key seed fits tables quiet)
    (by omega)

end Parts

section Truncated

variable {T₁ T₂ : Type} (U : ∀ seed, (A seed).Truncation sized T₁ T₂) {Key : Type}
  (key : List UInt8 → Key) (tag : List UInt8 → Fin cp → ZMod q)
  (cod : ∀ seed, Codec (ZMod q) ((truncatedProtocol U seed).real (key seed)))

/-- **Where the final verifier of the truncated tables accepts a proof string at a seed, a
pair of tables exists.** With no pair of tables the clear check accepts nothing, so the
committed game accepts at no end. -/
theorem truncated_tables_of_accepted (seed : List UInt8) (proof : List (ZMod q))
    (v : (A seed).FineView)
    (result : (truncatedProtocol U seed).finalResult (key seed) (tag seed) (cod seed)
      (answer σ) proof = some (v, true)) :
    Nonempty ((S seed).First × (S seed).Main) := by
  classical
  by_contra empty
  have rejects : ∀ c₁ c₂ w, (U seed).argue (key seed) c₁ c₂ w = Game.pure false :=
    fun c₁ c₂ w => congrArg Game.pure (decide_eq_false
      fun ⟨f, m, _⟩ => empty ⟨(f, m)⟩)
  have ends : ((truncatedProtocol U seed).real (key seed)).Ends fun y => y.2 = false := by
    rintro ⟨x₁, c₁⟩
    show (((A seed).fineRest sized (U seed).commit₂ (U seed).argue x₁).real (key seed)
      ((), c₁)).Ends _
    rcases x₁ with _ | x₁
    · rfl
    · rintro x point ⟨x₂, c₂⟩
      rcases x₂ with _ | x₂
      · rfl
      · exact fun batch => TGame.protocol_real_ends _ _ _ (key seed) _ _ _ _ _ _ _
          fun _ => by rw [rejects]; rfl
  unfold Committed.finalResult compiledVerify at result
  rw [OracleComp.run_mapQuery] at result
  have verdict := Game.compiledRun_ends _ ends _ _ _ _ _ result
  cases verdict

/-- **The committed game of the truncated tables has runs of at most `draws + 3` draws** at
every seed at which the final verifier accepts some proof string. Its opening argument has
no draw. -/
theorem truncated_runsLe {ε : ℝ} {draws : ℕ} (seed : List UInt8)
    (fits : (A seed).Fits ε draws) (proof : List (ZMod q)) (v : (A seed).FineView)
    (result : (truncatedProtocol U seed).finalResult (key seed) (tag seed) (cod seed)
      (answer σ) proof = some (v, true)) :
    RunsLe (draws + 3) ((truncatedProtocol U seed).real (key seed)) 0 := by
  obtain ⟨tables⟩ := truncated_tables_of_accepted U key tag cod seed proof v result
  exact final_runsLe (a := 0) (fun seed => (U seed).commit₁) (fun seed => (U seed).commit₂)
    (fun seed => (U seed).argue) key seed fits tables fun _ _ _ => trivial

end Truncated

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued
