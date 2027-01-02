import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedWitness
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalConverse

/-!
# Variant R: a break of the table game that can be ensured is a break of the final verifier,
around any argument with public rounds

Decision records: `paper/decisions/DR-050-final-composition.md` and
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 20.

The theorems of `TwoSlotRFinalConverse` for the game around any argument with public rounds
and one test (`DirectCloseCoin.Argued`). If a prover of the table game can ensure, against
every coin, an accepted transcript with no valid run and with clear parts within the bounds,
and the opening argument is complete, then the final verifier accepts a proof string for a
statement with no valid run.

* `Argued.direct_close_final_break_of_ensure`: **the converse at one seed.**
* `Argued.direct_close_final_breaker_of_ensure`: **the converse as a machine**, a table of
  one proof string for each 32-byte seed.
* `Argued.truncated_final_break_of_ensure`, `Argued.truncated_final_breaker_of_ensure`: the
  two for the truncated tables, where the completeness of the argument is a theorem.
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

/-- **A break of the table game that can be ensured is a break of the final verifier**, at
one seed. `Bad` is a set of transcripts with no valid run (`bad`) whose clear parts are
within the bounds of the final verifier (`within`). -/
theorem direct_close_final_break_of_ensure (seed : List UInt8)
    (Bad : (R seed).CoinTranscript (Ds seed) E → Prop)
    (bad : ∀ T, Bad T → (R seed).NoValidRun T.close.claim.statement)
    (within : ∀ f x point m batch,
      Bad ⟨(S seed).transcript f point m batch, x, (S seed).word f⟩ →
        ((S seed).opening f).seen.Sized ∧ sized ((S seed).shown f m))
    (ensure : CanEnsure (A seed).game fun res => ∃ T, res = some T ∧ Bad T)
    (complete : (finalProtocol A sized commit₁ commit₂ argue seed).protocol.ArgueComplete
      (key seed) () ()) :
    ∃ (proof : List (ZMod q)) (stmt : Claim (R seed).types Unit),
      directCloseFinalVerify A sized commit₁ commit₂ argue key tag cod seed stmt proof = true ∧
        (R seed).NoValidRun stmt := by
  obtain ⟨proof, T, verified, holds⟩ := direct_close_final_complete A sized commit₁ commit₂
    argue key tag cod seed Bad within ensure complete
  exact ⟨proof, _, verified, bad T holds⟩

/-- **A break of the table game that can be ensured at every 32-byte seed is a machine that
breaks the final verifier with probability 1.** The machine is a table of one proof string
for each seed, so its profile has the control of a table of `2^256` strings. -/
theorem direct_close_final_breaker_of_ensure
    (Bad : ∀ seed, (R seed).CoinTranscript (Ds seed) E → Prop)
    (bad : ∀ seed T, Bad seed T → (R seed).NoValidRun T.close.claim.statement)
    (within : ∀ seed f x point m batch,
      Bad seed ⟨(S seed).transcript f point m batch, x, (S seed).word f⟩ →
        ((S seed).opening f).seen.Sized ∧ sized ((S seed).shown f m))
    (ensure : ∀ z : Fin 32 → UInt8,
      CanEnsure (A (List.ofFn z)).game fun res => ∃ T, res = some T ∧ Bad (List.ofFn z) T)
    (complete : ∀ seed,
      (finalProtocol A sized commit₁ commit₂ argue seed).protocol.ArgueComplete (key seed) () ()) :
    ∃ (attack : MachineProfile) (Adv : Run fun _ => 0), attack.Admits (fun _ => 0) Adv ∧
      evidenceChance 32 Adv (FinalBreak A sized commit₁ commit₂ argue key tag cod) = 1 := by
  have event : FinalBreak A sized commit₁ commit₂ argue key tag cod =
      FinalForged (finalProtocol A sized commit₁ commit₂ argue) key tag cod (answer σ)
        (FinalBad A) :=
    funext fun seed => funext fun output =>
      propext (finalBreak_iff A sized commit₁ commit₂ argue key tag cod seed output)
  rw [event]
  refine exists_forger fun z => ?_
  obtain ⟨proof, stmt, verified, invalid⟩ := direct_close_final_break_of_ensure A sized commit₁
    commit₂ argue key tag cod (List.ofFn z) (Bad _) (bad _) (within _) (ensure z) (complete _)
  obtain ⟨v, result, statement⟩ := (finalVerify_eq_true_iff _ _ _ _ _ _ _ _ _).mp verified
  exact ⟨proof, v, result, stmt, statement, invalid⟩

variable {A sized}
variable {T₁ T₂ : Type} (U : ∀ seed, (A seed).Truncation sized T₁ T₂)
  (cod : ∀ seed, Codec (ZMod q) ((truncatedProtocol U seed).real (key seed)))

/-- **The converse at one seed for the truncated tables**, with no premise on the opening
argument. -/
theorem truncated_final_break_of_ensure (seed : List UInt8)
    (Bad : (R seed).CoinTranscript (Ds seed) E → Prop)
    (bad : ∀ T, Bad T → (R seed).NoValidRun T.close.claim.statement)
    (within : ∀ f x point m batch,
      Bad ⟨(S seed).transcript f point m batch, x, (S seed).word f⟩ →
        ((S seed).opening f).seen.Sized ∧ sized ((S seed).shown f m))
    (ensure : CanEnsure (A seed).game fun res => ∃ T, res = some T ∧ Bad T) :
    ∃ (proof : List (ZMod q)) (stmt : Claim (R seed).types Unit),
      directCloseFinalVerify A sized (fun seed => (U seed).commit₁)
        (fun seed => (U seed).commit₂) (fun seed => (U seed).argue) key tag cod seed stmt
        proof = true ∧ (R seed).NoValidRun stmt :=
  direct_close_final_break_of_ensure A sized _ _ _ key tag cod seed Bad bad within ensure
    (truncated_argueComplete U key seed)

/-- **The converse as a machine for the truncated tables**, with no premise on the opening
argument. -/
theorem truncated_final_breaker_of_ensure
    (Bad : ∀ seed, (R seed).CoinTranscript (Ds seed) E → Prop)
    (bad : ∀ seed T, Bad seed T → (R seed).NoValidRun T.close.claim.statement)
    (within : ∀ seed f x point m batch,
      Bad seed ⟨(S seed).transcript f point m batch, x, (S seed).word f⟩ →
        ((S seed).opening f).seen.Sized ∧ sized ((S seed).shown f m))
    (ensure : ∀ z : Fin 32 → UInt8,
      CanEnsure (A (List.ofFn z)).game fun res => ∃ T, res = some T ∧ Bad (List.ofFn z) T) :
    ∃ (attack : MachineProfile) (Adv : Run fun _ => 0), attack.Admits (fun _ => 0) Adv ∧
      evidenceChance 32 Adv (FinalBreak A sized (fun seed => (U seed).commit₁)
        (fun seed => (U seed).commit₂) (fun seed => (U seed).argue) key tag cod) = 1 :=
  direct_close_final_breaker_of_ensure A sized _ _ _ key tag cod Bad bad within ensure
    (truncated_argueComplete U key)

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued
