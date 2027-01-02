import ProtogaLattice.Proofs.Compression.Opening.Pinned.Steps

/-!
# The runs of draws of the committed game at a row whose opening starts with an item

Decision records: `paper/decisions/DR-052-two-slot-ivc-sound.md`, section 8, and
`paper/decisions/DR-053-opening-argument-objects.md`, section 10.

`OpeningInstance.Row.runsLe` bounds a run of draws by the draws of a whole path, the opening
argument's challenges included. An opening verifier that reads an item first ends the run of
the draws before it, so the committed game's runs are those of the outer game and those
inside the opening argument.

* `TGame.protocol_real_runsLe`: the committed game of a game with public messages.
* `Argued.final_runsLe_items`: the committed game of a seed.
* `OpeningInstance.Row.runsLe_items`: **the committed game of a row has runs of at most
  `draws + 3` draws** where the row's steps start with an item and have runs of at most
  `draws + 3` challenges. With `draws = 69` it is the hypothesis `runs` of
  `two_slot_ivc_sound_within`.
-/

namespace ProtogaLattice.Compression.TGame

open ProtogaLattice.Compression.Game

variable {Key V A Ts₀ Cs₀ P : Type} (view : P → V) (check : Ts₀ → P → Option A)
  (argue : Key → Cs₀ → P → Game Bool) (key : Key)

/-- **The committed game of a game with public messages has runs of at most `D` draws**
where the game has at most `d` draws on any tables, the count `k` of draws so far leaves room
for them, and the opening argument has runs of at most `D` after any number of draws. -/
theorem protocol_real_runsLe {D : ℕ} (quiet : ∀ cs p k, RunsLe D (argue key cs p) k) (t : Ts₀) :
    ∀ (g : TGame Ts₀ P) {d k : ℕ}, (g.run t).DrawsLe d → k + d ≤ D →
      ∀ {Ts Cs : Type} (pt : Ts → Option Ts₀) (pc : Cs → Cs₀) (cs : Cs),
        RunsLe D ((g.protocol view check argue pt pc).real key cs) k := by
  intro g
  induction g with
  | pure p =>
      intro d k _ _ Ts Cs pt pc cs
      show RunsLe D ((argue key (pc cs) p).bind fun ok => Game.pure (view p, ok)) k
      exact RunsLe.bind (quiet (pc cs) p k) fun _ _ => trivial
  | draw C bad next ih =>
      intro d k within room Ts Cs pt pc cs
      exact ⟨by have := within.1; omega, fun c =>
        ih c (within.2 c) (by have := within.1; omega) pt pc cs⟩
  | recv M next ih =>
      intro d k within room Ts Cs pt pc cs m
      exact ih m.1 (within m.1) (by omega) _ _ (cs, m.2)

end ProtogaLattice.Compression.TGame

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame ProtogaLattice.Exec.IVC.Lane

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

namespace Argued

variable {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (commit₁ : ∀ seed, Key → Option (S seed).First → Com₁)
  (commit₂ : ∀ seed, Key → Option (S seed).Main → Com₂)
  (argue : ∀ seed, Key → Com₁ → Com₂ → (A seed).FineView → Game Bool)
  (key : List UInt8 → Key)

/-- **The committed game of a seed has runs of at most `draws + 3` draws**, where the opening
argument has runs of at most that many after any number of draws and some pair of tables
exists: the positions and the consistency point are 2 draws in a row, and the batching
challenge and the draws of the rounds are at most `draws + 1`. -/
theorem final_runsLe_items {ε : ℝ} {draws : ℕ} (seed : List UInt8)
    (fits : (A seed).Fits ε draws) (tables : (S seed).First × (S seed).Main)
    (quiet : ∀ c₁ c₂ v k, RunsLe (draws + 3) (argue seed (key seed) c₁ c₂ v) k) :
    RunsLe (draws + 3)
      ((finalProtocol A sized commit₁ commit₂ argue seed).real (key seed)) 0 := by
  rintro ⟨x₁, c₁⟩
  show RunsLe _ (((A seed).fineRest sized (commit₂ seed) (argue seed) x₁).real (key seed)
    ((), c₁)) 0
  rcases x₁ with _ | x₁
  · trivial
  · refine ⟨by omega, fun x => ⟨by omega, fun point => ?_⟩⟩
    rintro ⟨x₂, c₂⟩
    rcases x₂ with _ | x₂
    · trivial
    · refine ⟨by omega, fun batch => ?_⟩
      exact TGame.protocol_real_runsLe _ _ _ (key seed) (fun _ _ => quiet _ _ _) tables _
        (fits.short _ tables) (by omega) _ _ _

end Argued

namespace OpeningInstance.Row

open OpeningVerifier OpeningPinned

variable (P : Row A sized)

/-- **The committed game of a row has runs of at most `draws + 3` draws**, where the row's
steps start with an item and have runs of at most `draws + 3` challenges
(`OpeningPinned.runsWithin`), and some pair of tables exists. -/
theorem runsLe_items {ε : ℝ} {draws : ℕ} (seed : List UInt8) (fits : (A seed).Fits ε draws)
    (tables : (S seed).First × (S seed).Main) (starts : startsWithItem P.steps = true)
    (within : runsWithin (draws + 3) P.steps 0 = true) :
    RunsLe (draws + 3) ((P.protocol seed).real (fixedKey P.key seed)) 0 :=
  Argued.final_runsLe_items P.commitFirst P.commitMain P.argue (fixedKey P.key) seed fits tables
    fun _ _ _ k => game_runsLe_message _ P.steps starts within k _ _

end OpeningInstance.Row

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
