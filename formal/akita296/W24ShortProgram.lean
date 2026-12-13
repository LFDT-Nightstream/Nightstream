import W24QueryLedger
import W24ShortVerifier

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1300000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open W24 (SetupVector)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section

abbrev Producer (Id Seed : Type) :=
  Starstream.Work.Producer Seed (Point Id) Padded.Block Input DigestValue (Raw.Packet Id) submittedQueries

abbrev Coins (Id Seed : Type) := Seed × Hash × Oracle Id × Padded.Tape Id

variable {Id Seed : Type} (cfg : Protocol Id) (a : Producer Id Seed) (s : SetupVector)

def run (seed : Seed) := check cfg (a.run s seed)

def channel (coins : Coins Id Seed) (fs : Source Id) : Oracle Id :=
  oracle resolve select (Padded.fill coins.2.2.2 fs) coins.2.2.1 coins.2.1 (run cfg a s coins.1) []

def Bad {cfg : Protocol Id} (o : Option (Result cfg)) : Prop := ∃ v, o = some v ∧ v.Wrong

def CleanBad (coins : Coins Id Seed) (fs : Source Id) : Prop :=
  let p := run cfg a s coins.1
  let answers := channel cfg a s coins fs
  Clean p answers coins.2.1 ∧ Bad (p.eval answers coins.2.1)

section Meter

variable [Nonempty Id]

def output {cfg : Protocol Id} : Option (Result cfg) → Submission Id
  | some v => v.submission
  | none => Raw.Packet.fallback ⟨Classical.arbitrary Id, ByteArray.empty⟩

def meter : Metered Id (Coins Id Seed) 568 submittedQueries where
  run setup c :=
    (Padded.compile (comp resolve select c.2.2.1 c.2.1 (run cfg a setup c.1) (fun _ => none) [])
      c.2.2.2).bind (fun result => .done (output result.1))
  ledger setup c := a.ledger setup c.1
  worst setup c := a.worst setup c.1
  bound setup c := by
    have lim := (a.bound setup c.1).separate.follow (verify_bound cfg)
    have cost := Padded.compile_bound c.2.2.2
      (comp_bound resolve select c.2.2.1 c.2.1 lim (fun _ => none) [])
    exact Adaptive.Run.Bound.bind (m := 0) cost (fun _ => .done _ _)

theorem observed (coins : Coins Id Seed) (fs : Source Id) :
    ((meter cfg a).run s coins).run fs =
      output ((run cfg a s coins.1).eval (channel cfg a s coins fs) coins.2.1) := by
  simp only [meter, Adaptive.Run.run_bind, Adaptive.Run.run, Padded.compile_run, comp_run,
    simulate_oracle, channel]

end Meter

variable [Finite Id]

theorem transfer_seed (seed : Seed) :
    (𝔼 hash : Hash, 𝔼 fs : Oracle Id,
      if Bad ((run cfg a s seed).eval fs hash) then (1 : ℝ) else 0) ≤
    1 / 2 ^ 200 + 𝔼 hash : Hash, 𝔼 aux : Oracle Id, 𝔼 pad : Padded.Tape Id, 𝔼 fs : Source Id,
      if CleanBad cfg a s (seed, hash, aux, pad) fs then (1 : ℝ) else 0 := by
  refine (simulation (run cfg a s seed) (check_bound cfg (a.limit s seed)) (fun _ => Bad)).trans ?_
  refine le_of_eq (congrArg (1 / (2 : ℝ) ^ 200 + ·) (Finset.expect_congr rfl fun hash _ => ?_))
  rw [Finset.expect_comm]
  refine Finset.expect_congr rfl fun aux _ => ?_
  refine Eq.trans (Padded.law (Id := Id) fun table =>
    let p := run cfg a s seed
    let answers := oracle resolve select table aux hash p []
    if Clean p answers hash ∧ Bad (p.eval answers hash) then (1 : ℝ) else 0).symm ?_
  refine Finset.expect_congr rfl fun pad _ => Finset.expect_congr rfl fun fs _ => ?_
  exact if_congr Iff.rfl rfl rfl

variable [Fintype Seed]

def falseAcceptance : ℝ :=
  𝔼 seed : Seed, 𝔼 hash : Hash, 𝔼 fs : Oracle Id,
    if Bad ((run cfg a s seed).eval fs hash) then (1 : ℝ) else 0

theorem transfer :
    falseAcceptance cfg a s ≤
      1 / 2 ^ 200 + 𝔼 coins : Coins Id Seed, 𝔼 fs : Source Id,
        if CleanBad cfg a s coins fs then (1 : ℝ) else 0 := by
  unfold falseAcceptance
  refine (Finset.expect_le_expect fun seed _ => transfer_seed cfg a s seed).trans ?_
  rw [Finset.expect_add_distrib]
  refine add_le_add ?_ (le_of_eq ?_)
  · cases isEmpty_or_nonempty Seed with
    | inl h => simp
    | inr h => exact (Finset.expect_const Finset.univ_nonempty _).le
  · simp only [Coins, expect_pair]

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.observed
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.transfer_seed
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.transfer
