import K30ChangeLive

/-! # Three registered Starstream spends with one joint terminal proof -/

namespace ProtogaLattice.Claims.Nightstream

open Exec Akita.K30.Change
open Exec.IVC.Lane.Change (Ends)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 Akita.K30.fieldAlgebra Akita.K30.quadratic

set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1200000

/-- DR-039 and DR-043. The registered change ledger accepts one typed proof.
Under the stated primitive and local fold assumptions, one choice of programs
recovers all twelve invocations with joint failure below 1/1024. -/
theorem joint_change_ten {Msg Tape Coin : Type} [Finite Msg]
    [Fintype Tape] [Nonempty Tape] [Fintype Coin] [Nonempty Coin]
    (b : Live.Setup) (parse : Reader Msg) (p : Producer b.programs Ends Msg Tape)
    (pool : Fold.Extractors b.programs Msg Tape Coin)
    (budget : Bounded b.programs p)
    (akita : Fold.matrixRisk b.programs parse p ≤ 1 / 2^12)
    (localFold : Fold.Knowledge b.programs parse b.registration.guard p pool (1 / 2^19))
    (msis : ∀ x : Fold.Plan pool,
      (𝔼 d, mean b.programs (Fold.binding b.programs parse p pool x d)) ≤ 1 / 2^13)
    (state : ∀ x : Fold.Plan pool,
      (𝔼 d, mean b.programs (Fold.collision b.programs parse p pool x d)) ≤ 1 / 2^13)
    (roots : ∀ x : Fold.Plan pool,
      (𝔼 d, mean b.programs (Fold.endpoint b.programs b.registration parse p pool x d)) ≤ 1 / 2^13) :
    ∃ x : Fold.Plan pool,
      mean b.programs (Fold.forgery b.programs b.registration parse p) ≤
        (𝔼 d, mean b.programs (Fold.failure b.programs b.registration parse p pool x d)) ∧
      (𝔼 d, mean b.programs (Fold.failure b.programs b.registration parse p pool x d)) ≤
        Fold.allowance ∧
      Fold.allowance < 1 / 2^10 ∧
      (∀ a, Work (b.programs.deploy a) parse (p a)) ∧
      ∀ d a s z t, Fold.calls b.programs parse p pool x d a s z t ≤ 8 :=
  Live.ten b parse p pool budget akita localFold msis state roots

end ProtogaLattice.Claims.Nightstream
