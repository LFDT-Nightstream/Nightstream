import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalWitness

/-!
# Variant R: a break of the table game that can be ensured is a break of the final verifier

Decision record: `paper/decisions/DR-050-final-composition.md`.

The composition bounds a break of the final verifier by a break of the table game. This
file has the converse in the one form that holds at a fixed permutation: if a prover of the
table game can ensure, against every coin, an accepted transcript with no valid run and
with clear parts within the bounds, and the opening argument is complete, then the final
verifier accepts a proof string for a statement with no valid run.

The converse for a prover that wins with a probability below 1 is not here. At a fixed
permutation the challenges of a proof string are functions of the string, so a table prover
that wins on a share `p` of the coins gives a proof string only if some string hashes to
coins in that share, and nothing here says that one does.

* `direct_close_final_break_of_ensure`: **the converse at one seed.**
* `direct_close_final_breaker_of_ensure`: **the converse as a machine**, a table of one
  proof string for each 32-byte seed.
* `truncated_final_break_of_ensure`, `truncated_final_breaker_of_ensure`: the two for the
  truncated tables, where the completeness of the argument is a theorem.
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

/-- **A break of the table game that can be ensured is a break of the final verifier**, at
one seed. `Bad` is a set of transcripts with no valid run (`bad`) whose clear parts are
within the bounds of the final verifier (`within`). -/
theorem direct_close_final_break_of_ensure (seed : List UInt8)
    (Bad : (R seed).CoinTranscript (Ds seed) E → Prop)
    (bad : ∀ T, Bad T → (R seed).NoValidRun T.close.claim.statement)
    (within : ∀ f x point m batch,
      Bad ⟨(S seed).transcript f point m batch, x, (S seed).word f⟩ →
        ((S seed).opening f).seen.Sized ∧ sized ((S seed).shown f m))
    (ensure : CanEnsure (S seed).game fun res => ∃ T, res = some T ∧ Bad T)
    (complete : (finalProtocol S sized commit₁ commit₂ argue seed).protocol.ArgueComplete
      (key seed) () ()) :
    ∃ (proof : List (ZMod q)) (stmt : Claim (R seed).types Unit),
      directCloseFinalVerify S sized commit₁ commit₂ argue key tag cod seed stmt proof = true ∧
        (R seed).NoValidRun stmt := by
  obtain ⟨proof, T, verified, holds⟩ := direct_close_final_complete S sized commit₁ commit₂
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
      CanEnsure (S (List.ofFn z)).game fun res => ∃ T, res = some T ∧ Bad (List.ofFn z) T)
    (complete : ∀ seed,
      (finalProtocol S sized commit₁ commit₂ argue seed).protocol.ArgueComplete (key seed) () ()) :
    ∃ (attack : MachineProfile) (Adv : Run fun _ => 0), attack.Admits (fun _ => 0) Adv ∧
      evidenceChance 32 Adv (FinalBreak S sized commit₁ commit₂ argue key tag cod) = 1 := by
  have event : FinalBreak S sized commit₁ commit₂ argue key tag cod =
      FinalForged (finalProtocol S sized commit₁ commit₂ argue) key tag cod (answer σ)
        (FinalBad S) :=
    funext fun seed => funext fun output =>
      propext (finalBreak_iff S sized commit₁ commit₂ argue key tag cod seed output)
  rw [event]
  refine exists_forger fun z => ?_
  obtain ⟨proof, stmt, verified, invalid⟩ := direct_close_final_break_of_ensure S sized commit₁
    commit₂ argue key tag cod (List.ofFn z) (Bad _) (bad _) (within _) (ensure z) (complete _)
  obtain ⟨v, result, statement⟩ := (finalVerify_eq_true_iff _ _ _ _ _ _ _ _ _).mp verified
  exact ⟨proof, v, result, stmt, statement, invalid⟩

variable {S sized}
variable {T₁ T₂ : Type} (U : ∀ seed, (S seed).Truncation sized T₁ T₂)
  (cod : ∀ seed, Codec (ZMod q) ((truncatedProtocol U seed).real (key seed)))

/-- **The converse at one seed for the truncated tables**, with no premise on the opening
argument. -/
theorem truncated_final_break_of_ensure (seed : List UInt8)
    (Bad : (R seed).CoinTranscript (Ds seed) E → Prop)
    (bad : ∀ T, Bad T → (R seed).NoValidRun T.close.claim.statement)
    (within : ∀ f x point m batch,
      Bad ⟨(S seed).transcript f point m batch, x, (S seed).word f⟩ →
        ((S seed).opening f).seen.Sized ∧ sized ((S seed).shown f m))
    (ensure : CanEnsure (S seed).game fun res => ∃ T, res = some T ∧ Bad T) :
    ∃ (proof : List (ZMod q)) (stmt : Claim (R seed).types Unit),
      directCloseFinalVerify S sized (fun seed => (U seed).commit₁)
        (fun seed => (U seed).commit₂) (fun seed => (U seed).argue) key tag cod seed stmt
        proof = true ∧ (R seed).NoValidRun stmt :=
  direct_close_final_break_of_ensure S sized _ _ _ key tag cod seed Bad bad within ensure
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
      CanEnsure (S (List.ofFn z)).game fun res => ∃ T, res = some T ∧ Bad (List.ofFn z) T) :
    ∃ (attack : MachineProfile) (Adv : Run fun _ => 0), attack.Admits (fun _ => 0) Adv ∧
      evidenceChance 32 Adv (FinalBreak S sized (fun seed => (U seed).commit₁)
        (fun seed => (U seed).commit₂) (fun seed => (U seed).argue) key tag cod) = 1 :=
  direct_close_final_breaker_of_ensure S sized _ _ _ key tag cod Bad bad within ensure
    (truncated_argueComplete U key)

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
