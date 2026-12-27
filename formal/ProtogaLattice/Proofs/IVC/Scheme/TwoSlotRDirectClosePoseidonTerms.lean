import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinEvery

/-!
# The two terms on the fixed permutation at one instance: a form that one tree refutes

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12.

`DirectCloseCoin.every_prover_no_run_atMost` bounds the probability that the game with drawn
positions accepts a prover with valid certificates for a claim with no valid run of the
application by the game's error and two probabilities of the prover's lift on the setup's own
permutation: that of `AnchoredExtractionFails` and that of `CoinCollisionExtracted`. No theorem
bounds either on a fixed permutation.

`two_slot_direct_close_poseidon_terms` bounds their sum for every strategy tree at one fixed
instance. It is not an open proposition of the tree and nothing assumes it: one tree that the
game accepts with valid certificates for a claim with no valid run refutes it at every `ε`
below that tree's probability (`terms_false_of_one_tree`), and a tree may hold a collision of
the instance's fixed sponge or tree hash, with the permutation's answers written in and no
query asked. The form that `Claims.OpenSecurity` exports is
`two_slot_direct_close_poseidon_terms_seeded`
(`Proofs.IVC.Scheme.TwoSlotRDirectClosePoseidonTermsSeeded`), over a sampled seed and a prover
that a machine within a profile computes.

* `two_slot_direct_close_poseidon_terms`: the form at one instance, kept as the reason it was
  dropped.
* `DirectCloseCoin.every_prover_no_run_of_terms`: under it, every prover is accepted with
  valid certificates for a claim with no valid run of the application with probability at
  most `n · ε₀ + ε n m`.
* `terms_false_of_one_tree`: **one tree above that bound refutes it.**
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K] {E Shown : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra E K]

/-- **The two terms at one fixed instance, for every strategy tree.** Not an open proposition
of the tree: nothing assumes it, and `terms_false_of_one_tree` refutes it from one tree.

Fixed: variant R, the spot-check deciders, a setup `S` of the game with drawn positions on the
permutation `σ`, the layouts, the base code, the corrector, a bound on the exported
certificates a kind, and `ε`, a function of a number of restorations and a number of queries.
Nothing is sampled but the game's coins. The statement: for every output type, every map from
outputs to ideal claims and every state-restoration prover of `S.game` with at most `n`
restorations on every path and at most `m` queries, the lift of the prover padded to `n`
restorations has `AnchoredExtractionFails` and `CoinCollisionExtracted` with probabilities
whose sum is at most `ε n m`.

Why it was dropped. A prover here is a tree and not a machine, and no seed is sampled. A tree
may hold in its messages a collision of a fixed sponge or tree hash of this one instance,
together with the answers of `σ`, and ask no query. Where the game accepts such a tree for a
claim with no valid run, no `ε` below the tree's probability less `n · ε₀` makes the statement
true. Such a collision exists by counting, and no machine of a stated size is known to find
one: the statement asks the bound of the tree all the same.
`two_slot_direct_close_poseidon_terms_seeded` asks it of a machine within a profile, on the
mean over a sampled seed. -/
def two_slot_direct_close_poseidon_terms {σ : Perm (Block (ZMod q) rt cp)}
    (S : R.DirectCloseCoin Ds Shown σ E) (lay : ∀ kind, R.Layout kind)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (bound : CircuitKind → ℕ) (ε : ℕ → ℕ → ℝ) : Prop :=
  ∀ (α : Type) (claimOf : α → R.DirectCloseIdealClaim Ds)
    (prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α)
    (m n : ℕ), prover.Asks m → prover.AtMost n →
      prob (answer σ) ((S.lift (prover.padTo n)).erase [])
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
        prob (answer σ) ((S.lift (prover.padTo n)).erase [])
          (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) ≤
        ε n m

variable {σ : Perm (Block (ZMod q) rt cp)} {S : R.DirectCloseCoin Ds Shown σ E}
  {lay : ∀ kind, R.Layout kind} {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)} {bound : CircuitKind → ℕ}

namespace VariantR.DirectCloseCoin

/-- **Every prover, at a statement with no valid run of the application, under the form at one
instance.** Let `S` be a setup on the permutation `σ` whose draws fit `ε₀`, and assume
`two_slot_direct_close_poseidon_terms` at `ε`. For every state-restoration prover of `S.game`
with at most `n` restorations and at most `m` queries, the probability that the game accepts
it with valid certificates for a claim with no valid run of the application (`CoinCertified`
and `NoValidRun`) is at most `n · ε₀ + ε n m`. The event is the prover's own and reads no
query. -/
theorem every_prover_no_run_of_terms {α : Type} {ε₀ : ℝ} {ε : ℕ → ℕ → ℝ}
    (fits : S.Fits ε₀)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (terms : two_slot_direct_close_poseidon_terms S lay C₀ ec bound ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    {m n : ℕ} (asks : prover.Asks m) (atMost : prover.AtMost n) :
    prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧
          R.NoValidRun (claimOf y.1).1.statement) ≤
      n * ε₀ + ε n m := by
  have bounded := every_prover_no_run_atMost (lay := lay) (C₀ := C₀) (ec := ec) bound S fits
    hval hlt har hary claimOf atMost
  have named := terms α claimOf prover m n asks atMost
  linarith

/-- **One tree refutes the form at one instance.** A state-restoration prover with at most `n`
restorations and at most `m` queries that the game accepts with valid certificates for a claim
with no valid run of the application with probability above `n · ε₀ + ε n m` refutes
`two_slot_direct_close_poseidon_terms` at `ε`. Nothing is asked of how the tree was found. -/
theorem terms_false_of_one_tree {α : Type} {ε₀ : ℝ} {ε : ℕ → ℕ → ℝ} (fits : S.Fits ε₀)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    {m n : ℕ} (asks : prover.Asks m) (atMost : prover.AtMost n)
    (cheats : n * ε₀ + ε n m <
      prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧
          R.NoValidRun (claimOf y.1).1.statement)) :
    ¬ two_slot_direct_close_poseidon_terms S lay C₀ ec bound ε := fun terms =>
  absurd (every_prover_no_run_of_terms fits hval hlt har hary terms claimOf asks atMost)
    (not_le.mpr cheats)

end VariantR.DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
