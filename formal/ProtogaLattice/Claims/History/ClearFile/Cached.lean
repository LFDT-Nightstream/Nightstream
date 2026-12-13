import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.TapePrice

/-! # Cached reports from the original seeded submission and their work bounds -/

namespace ProtogaLattice.Claims.ClearFile
open Exec.IVC Protocols.IVC AdaptiveFoldGame Kind14History CheckpointChosenApplication
  CheckpointChosenTape CheckpointReplayCache CheckpointReachedPair Kind14Work
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
open scoped Classical BigOperators

variable (Q L : ℕ) (z : Seed) (raw : Raw)

theorem cached_program_calls (bits : Cached.Coins) (br : Branch) (h : raw.QueryBound Q) :
    (Cached.program L z raw bits br).QueryBound (Cached.calls Q L br) :=
  Cached.program_calls Q L z raw bits br h

theorem cached_equal_caps (w : ℕ) :
    Cached.calls w w .state = 449*w + 330 ∧ Cached.calls w w .accumulator = 449*w ∧
      Cached.calls w w .kernel = 449*w := Cached.same_cap w

theorem cached_false_outcome (h : raw.QueryBound Q) (bad : FalseFile z raw) :
    ∃ (v : Kind14Arguments.Arguments) (s : Submission),
      Kind14Arguments.encoding.decode (raw.run CheckpointDeployedWorld.world) = some v ∧
      v.check = some s ∧
      let k := s.key z
      let P := CheckpointClearFileProducer.producer k (replay raw v)
      clearAccepts k.app (List.ofFn k.seed)
        (CheckpointClearHistory.original k P CheckpointDeployedWorld.world) ∧
      ∀ bits : Cached.Coins,
        (CheckpointCheckedStage.fileOf k (stateAt k
          (drive k single L 64 (CheckpointClearHistory.start k P) bits)
          CheckpointDeployedWorld.world).2).isSome ∨
        stateTest z (Cached.output L z raw bits .state) ∨
        Cached.boundTarget z raw (Cached.output L z raw bits .accumulator) ∨
        kernelTest z (Cached.output L z raw bits .kernel) :=
  Cached.false_outcome Q L z raw h bad

variable {a : ℕ → ℕ} {A : Run a} (src : ReplaySource A)

theorem cached_seeded_bound :
    (evidenceChance 32 A falseFile : ℝ) ≤ overrun (seven Q single) src + 5/3 *
      (Cached.meanExcess Q L src + Cached.frequency Q L src .state +
        Cached.frequency Q L src .accumulator + Cached.frequency Q L src .kernel) :=
  Cached.seeded_bound Q L src

theorem cached_tape_cap (br : Branch) (B : ℕ) (cost : Tape a → Cached.Coins → ℕ)
    (impl : Tape a → Cached.Coins → Report) (fits : Cached.emptyPrice ≤ B)
    (writes : ∀ t h, Writes (cost t h) (impl t h)) :
    Cached.Realized Q L src br B
      (Cached.disagreement Q L src br impl + Cached.expensive B cost) :=
  Cached.realized_at_cap Q L src br B cost impl fits writes

theorem cached_average_price (br : Branch) (B : ℕ) (cost : Tape a → Cached.Coins → ℕ)
    (impl : Tape a → Cached.Coins → Report) (fits : Cached.emptyPrice ≤ B)
    (writes : ∀ t h, Writes (cost t h) (impl t h)) (err : ℝ)
    (small : Cached.disagreement Q L src br impl + Cached.meanPrice cost / (B+1) ≤ err) :
    Cached.Realized Q L src br B err :=
  Cached.realized_of_average Q L src br B cost impl fits writes err small

theorem cached_work (w : ℕ) (p : ReporterPrices) (target : ℚ) (δ : ℝ) (err hardness : Branch → ℝ)
    (sources : Cached.Sources Q L w p δ err)
    (hard : ∀ br, Hard (Cached.test br) (Cached.reporterPrice Q L p br) (hardness br))
    (small : δ + 5/3 * Cached.total err hardness < target) :
    ((w+1 : ℕ) : ℕ∞) ≤ tableWorkFactor target :=
  Cached.work Q L w p target δ err hardness sources hard small

theorem cached_half_success_target (p : ReporterPrices) (δ : ℝ) (err hardness : Branch → ℝ)
    (sources : Cached.Sources Q L (2^100-1) p δ err)
    (hard : ∀ br, Hard (Cached.test br) (Cached.reporterPrice Q L p br) (hardness br))
    (small : 3*δ + 5*Cached.total err hardness < 3/2) :
    (2^100 : ℕ∞) ≤ tableWorkFactor (1/2) :=
  Cached.hundred Q L p δ err hardness sources hard small

end ProtogaLattice.Claims.ClearFile
