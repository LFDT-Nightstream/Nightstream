import W24DriverReplays
import W24AuxiliarySource

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 600000

namespace ProtogaLattice.Akita.Fresh24.Auxiliary

open Factored.Small.Ideal
open Short (encoding)
open Starstream.Work.Bytes (compile play support covers)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open Pieces.V2.Linked
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Id Seed Z : Type} {b : ℕ} [Fintype Seed]

namespace Small

variable (cfg : Protocol Id) (a : Short.ByteProducer Id Seed) (s : W24.SetupVector)

abbrev Randomness :=
  Bundle (support encoding a) Short.Input Short.DigestValue (Short.Point Id) Padded.Block
    (Cell (Id := Id))

def couple : Seed × Randomness a ≃ Coins a where
  toFun z := (((z.1, z.2.1.1), z.2.1.2.1, z.2.1.2.2, fun k => (z.2.2 k).1), fun k => (z.2.2 k).2)
  invFun c := (c.1.1.1, (c.1.1.2, c.1.2.1, c.1.2.2.1), fun k => (c.1.2.2.2 k, c.2 k))
  left_inv _ := rfl
  right_inv _ := rfl

theorem supported [Nonempty Id] (seed : Seed) (driver : Driver Id Z) :
    Supported (available encoding (support encoding a))
      (execute (invocation cfg a s seed) driver) := by
  apply Supported.execute
  intro t
  apply Supported.report
  apply replay_supported
  rw [play, Digest.ByteOracle.reachable_follow]
  exact covers encoding a s seed

variable [Finite Id] [Nonempty Id]

theorem sampling (coins : Starstream.Coins Id b)
    (score : (Starstream.Transcript Id ×
      Option ((Starstream.experiment cfg.registry s).Inner ⊕ W24.Break s)) → ℝ) :
    (𝔼 seed : Seed, fresh score (sparse (invocation cfg a s seed)
      (checkpoint (Starstream.experiment cfg.registry s) coins))) =
    𝔼 c : Coins a,
      let x := Starstream.experiment cfg.registry s
      let p := Short.reduction cfg (compile encoding a) s c
      score (x.create.row.checkpoint.protocol.final p coins.1, x.output p coins) := by
  let x := Starstream.experiment cfg.registry s
  let run := fun seed => sparse (invocation cfg a s seed) (checkpoint x coins)
  let f := fun z : Seed × Randomness a => score ((run z.1).run (shared a (couple a z)))
  refine Eq.trans (b := 𝔼 z, f z) ?_ (Fintype.expect_equiv (couple a) f _ ?_)
  · rw [expect_pair]
    refine Finset.expect_congr rfl fun seed _ => ?_
    exact fresh_memo (source encoding (support encoding a)) score (source_refresh encoding _)
      _ (supported cfg a s seed _)
  · intro z
    exact congrArg score (extraction cfg a s (couple a z) coins).output

end Small

namespace Medium

variable (cfg : Verifier.Protocol Id) (a : Verifier.ByteProducer Id Seed) (s : W24.SetupVector)

abbrev Randomness :=
  Bundle (support encoding a) Short.Input Short.DigestValue (Short.Point Id) Paired.Block
    (Cell (Id := Id))

def couple : Seed × Randomness a ≃ Coins a where
  toFun z := (((z.1, z.2.1.1), z.2.1.2.1, z.2.1.2.2), z.2.2)
  invFun c := (c.1.1.1, (c.1.1.2, c.1.2.1, c.1.2.2), c.2)
  left_inv _ := rfl
  right_inv _ := rfl

theorem supported [Nonempty Id] (seed : Seed) (driver : Driver Id Z) :
    Supported (available encoding (support encoding a))
      (execute (invocation cfg a s seed) driver) := by
  apply Supported.execute
  intro t
  apply Supported.report
  apply replay_supported
  rw [play, Digest.ByteOracle.reachable_follow]
  exact covers encoding a s seed

variable [Finite Id] [Nonempty Id]

theorem sampling (coins : Starstream.Coins Id b)
    (score : (Starstream.Transcript Id ×
      Option ((Starstream.experiment cfg.registry s).Inner ⊕ W24.Break s)) → ℝ) :
    (𝔼 seed : Seed, fresh score (sparse (invocation cfg a s seed)
      (checkpoint (Starstream.experiment cfg.registry s) coins))) =
    𝔼 c : Coins a,
      let x := Starstream.experiment cfg.registry s
      let p := Verifier.reduction cfg (compile encoding a) s c
      score (x.create.row.checkpoint.protocol.final p coins.1, x.output p coins) := by
  let x := Starstream.experiment cfg.registry s
  let run := fun seed => sparse (invocation cfg a s seed) (checkpoint x coins)
  let f := fun z : Seed × Randomness a => score ((run z.1).run (shared a (couple a z)))
  refine Eq.trans (b := 𝔼 z, f z) ?_ (Fintype.expect_equiv (couple a) f _ ?_)
  · rw [expect_pair]
    refine Finset.expect_congr rfl fun seed _ => ?_
    exact fresh_memo (source encoding (support encoding a)) score (source_refresh encoding _)
      _ (supported cfg a s seed _)
  · intro z
    exact congrArg score (extraction cfg a s (couple a z) coins).output

end Medium

end
end ProtogaLattice.Akita.Fresh24.Auxiliary

#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.Small.sampling
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.Medium.sampling
