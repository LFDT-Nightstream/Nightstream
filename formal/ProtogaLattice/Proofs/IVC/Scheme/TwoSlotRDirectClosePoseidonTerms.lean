import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinEvery

/-!
# The two terms on the fixed permutation past the first refresh, as one open proposition

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12.

`DirectCloseCoin.every_prover_no_run_atMost` bounds the probability that the game with drawn
positions accepts a prover with valid certificates for a claim with no valid run of the
application by the game's error and two probabilities of the prover's lift on the setup's own
permutation: that of `AnchoredExtractionFails` and that of `CoinCollisionExtracted`. No theorem
bounds either on a fixed permutation. The closing lane arithmetises the permutation, so a
setup binds on the one permutation its rows are written for, and the bound over a uniform
permutation (`DirectCloseCoin.composed_extraction_every`) says nothing of that one.

`two_slot_direct_close_poseidon_terms` names the missing bound: the sum of the two
probabilities is at most `ε n m` for every prover with at most `n` restorations and at most
`m` queries. `Claims.OpenSecurity` exports it. It is an assumption on the fixed permutation of
the same kind as `two_slot_direct_close_transfer`, and no step of a proof.

* `two_slot_direct_close_poseidon_terms`: **the open proposition.**
* `two_slot_direct_close_poseidon_terms.mono`, `poseidon_terms_two`: it passes to a larger
  `ε`, and it holds at `ε = 2`, so its content is in the `ε` that the reader sees.
* `DirectCloseCoin.every_prover_no_run_of_terms`: **under the proposition, every prover is
  accepted with valid certificates for a claim with no valid run of the application with
  probability at most `n · ε₀ + ε n m`.**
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

/-- **The terms of the direct close on the setup's permutation, past the first refresh.** An
assumption, not a provable step.

Fixed: variant R, the spot-check deciders, a setup `S` of the game with drawn positions on the
permutation `σ` (at v1, Poseidon2 as `Poseidon2.Pinned.fieldPermutation`), the layouts, the
base code, the corrector, a bound on the exported certificates a kind, and `ε`, a function of
a number of restorations and a number of queries. Nothing is sampled but the game's coins.

The proposition: for every output type, every map from outputs to ideal claims and every
state-restoration prover of `S.game` with its positions as data that has at most `n`
restorations on every path (`Restorer.AtMost`) and asks at most `m` queries
(`Restorer.Asks`), on `σ` queried forwards and backwards, the lift of the prover padded to
`n` restorations has `AnchoredExtractionFails` and `CoinCollisionExtracted` with
probabilities whose sum is at most `ε n m`. The first event: the game accepts a transcript
that is anchored and relaxed at the drawn positions, with valid certificates, and the
extractor returns neither a run nor a collision. The second: the game accepts and the
extractor returns a collision of a fixed sponge. The extractor reads the lift's queries, the
prover's with at most `2 · (n + 1)` root queries inserted.

Why it is assumed. On a uniform permutation the first event has probability at most the
composed error (`DirectCloseCoin.composed_extraction_every`), but there the setup must bind
on every permutation, and the closing lane's rows compute `σ`, so no setup with an
accumulator does. The proof of the uniform bound programs the answers at the nodes of the
opened paths. On the fixed `σ` those nodes are fixed by the rows and never queried by the
verifier, so there is nothing to program: a proof would need the path nodes to be answers to
verifier queries, which they are not in this scheme. The second event is finding a collision
of a fixed Poseidon2 sponge. This is the heuristic step from a random permutation to
Poseidon2, of the same kind as `two_slot_direct_close_transfer`.

Scope, one check a sentence. `ε` is free, and the proposition holds at `ε = 2`
(`poseidon_terms_two`), so the content is in the `ε` that a statement names. The class of
provers is not empty: an honest prover with 72 restorations and no query is in it at v1
(`V1RDirectCloseAccEveryHonest`). A prover here is a tree and not a machine, with no seed
sampled: a tree may hold a collision of a fixed sponge of `σ` in its messages, and where such
a tree is accepted for a claim with no valid run the second probability is large, so no `ε`
below that tree's probability makes the proposition true. For provers that a machine within a
profile computes from a sampled seed the reading is that of `two_slot_direct_close_transfer`,
and no theorem here relates the two. The proposition is unproved for every `ε` below 2 at
`n` and `m` for which a prover exists. -/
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

/-- The proposition passes to every larger `ε`. -/
theorem two_slot_direct_close_poseidon_terms.mono {ε ε' : ℕ → ℕ → ℝ}
    (terms : two_slot_direct_close_poseidon_terms S lay C₀ ec bound ε)
    (le : ∀ n m, ε n m ≤ ε' n m) :
    two_slot_direct_close_poseidon_terms S lay C₀ ec bound ε' :=
  fun α claimOf prover m n asks atMost => (terms α claimOf prover m n asks atMost).trans (le n m)

/-- **The proposition holds at `ε = 2`**: each of the two terms is a probability. Its content
is in a smaller `ε`. -/
theorem poseidon_terms_two (S : R.DirectCloseCoin Ds Shown σ E) (lay : ∀ kind, R.Layout kind)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (bound : CircuitKind → ℕ) :
    two_slot_direct_close_poseidon_terms S lay C₀ ec bound fun _ _ => 2 :=
  fun α claimOf prover _ n _ _ => by
    have first := Interaction.prob_le_one (answer σ) ((S.lift (prover.padTo n)).erase [])
      (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ)
    have second := Interaction.prob_le_one (answer σ) ((S.lift (prover.padTo n)).erase [])
      (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ)
    linarith

namespace VariantR.DirectCloseCoin

/-- **Every prover, at a statement with no valid run of the application, under the open
proposition.** Let `S` be a setup on the permutation `σ` whose draws fit `ε₀`, and assume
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

end VariantR.DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
