import K30FixedDelivery

/-! # Terminal Akita and conditional recursive extraction for a fixed Nightstream fold seed -/

namespace ProtogaLattice.Claims.Nightstream

open Akita.K30
open Akita.K30.Public (Body family)
open Akita.K30.Terminal (chance)
open Akita.Fresh24.Transaction.Wire.Deployed
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1300000

variable (d : Deployment) {bytes : ℕ} (parse : Terminal.Parsing (Body bytes))
  {Tape : Type} [Fintype Tape] [Nonempty Tape] (p : Public.Family d bytes Tape)

/-- Terminal knowledge concerns the three packets produced on the original shared oracle table. -/
theorem terminal_akita (bounded : ∀ s z, (p s z).QueryBound (2^21)) :
    chance d (fun s z t =>
      Public.verify d parse s ((p s z).run (Bundle.table t)) (Terminal.publicOracle d t) ∧
        ¬ Terminal.Success d parse s (Public.compile d (p s z)) t) ≤
      3 / 2^20 + (∑ i, Terminal.advantage d parse (family d p) i) ∧
    ∀ s z, Terminal.Resources d parse s (Public.compile d (p s z)) :=
  FixedDelivery.terminal_akita d parse p bounded

/-- For any fold extraction plan, charge every unrecovered accepted proof to the listed events. -/
theorem ivc_reduction (plan : Stage.Plan d (Body bytes) Tape)
    (cap : ∀ s z, (p s z).QueryBound (2^21)) :
    let v := family d p
    chance d (Public.forgery d parse p) ≤ chance d (Public.failure d parse p plan) ∧
    chance d (Public.failure d parse p plan) ≤
      3 / 2^20 + (∑ i, Terminal.advantage d parse v i) +
        (chance d (Recursive.collision d parse v plan) + (chance d (Recursive.memory d parse v plan) +
        (chance d (Recursive.kernel d parse v plan) + (chance d (Recursive.root d parse v plan) +
        chance d (Recursive.gaps d parse v plan))))) ∧
    Recursive.Resources d parse v plan :=
  FixedDelivery.ivc_reduction d parse p plan cap

/-- The affine-response and fixed-seed root bounds are additional hypotheses on internal folds. -/
theorem ivc_ten (allow : Stage.Allowed d (Body bytes) Tape)
    (empty : ∀ c, allow c (fun _ _ _ _ => none))
    (cap : ∀ s z, (p s z).QueryBound (2^21))
    (matrix : (∑ i, Terminal.advantage d parse (family d p) i) ≤ 1 / 2^12)
    (raw : ∀ x, Stage.Admitted allow x → ∀ c k, ∃ u, allow c u ∧
      chance d (Stage.queryGap d parse (family d p) x c k u) ≤ 1 / 2^20)
    (binding : ∀ x, Stage.Admitted allow x →
      chance d (Recursive.kernel d parse (family d p) x) ≤ 1 / 2^13)
    (hash : ∀ x, Stage.Admitted allow x →
      chance d (Recursive.collision d parse (family d p) x) ≤ 1 / 2^13)
    (memory : ∀ x, Stage.Admitted allow x →
      chance d (Recursive.memory d parse (family d p) x) ≤ 1 / 2^13)
    (roots : ∀ x, Stage.Admitted allow x →
      chance d (Recursive.root d parse (family d p) x) ≤ 1 / 2^13) :
    ∃ x, Stage.Admitted allow x ∧
      chance d (Public.forgery d parse p) ≤ chance d (Public.failure d parse p x) ∧
      chance d (Public.failure d parse p x) ≤ (771 + (Recursive.count d : ℝ)) / 2^20 ∧
      (771 + (Recursive.count d : ℝ)) / 2^20 ≤ 960 / 2^20 ∧
      (960 : ℝ) / 2^20 < 1 / 2^10 ∧ Recursive.Resources d parse (family d p) x :=
  FixedDelivery.ivc_ten d parse p allow empty cap matrix raw binding hash memory roots

/-- One step in each lane needs no recursive extraction hypotheses. -/
theorem ivc_small_ten (circuits : SmallCircuits) :
    let d := Profiles.one circuits
    let plan := Recursive.noTools d (Body bytes) Tape (Recursive.small_prior circuits)
    ∀ (p : Public.Family d bytes Tape),
      (∀ s z, (p s z).QueryBound (2^21)) →
      (∑ i, Terminal.advantage d parse (family d p) i) ≤ 1 / 2^12 →
      chance d (Recursive.collision d parse (family d p) plan) ≤ 1 / 2^13 →
      chance d (Recursive.memory d parse (family d p) plan) ≤ 1 / 2^13 →
      chance d (Public.forgery d parse p) ≤ chance d (Public.failure d parse p plan) ∧
      chance d (Public.failure d parse p plan) ≤ 515 / 2^20 ∧
      (515 : ℝ) / 2^20 < 1 / 2^10 ∧ Recursive.Resources d parse (family d p) plan :=
  FixedDelivery.ivc_small_ten parse circuits

/-- Two preceding folds contribute two affine-response terms on the medium profile. -/
theorem ivc_medium_ten (circuits : MediumCircuits) :
    let d := Profiles.two circuits
    ∀ (p : Public.Family d bytes Tape) (allow : Stage.Allowed d (Body bytes) Tape),
      (∀ c, allow c (fun _ _ _ _ => none)) →
      (∀ s z, (p s z).QueryBound (2^21)) →
      (∑ i, Terminal.advantage d parse (family d p) i) ≤ 1 / 2^12 →
      (∀ x, Stage.Admitted allow x → ∀ c k, ∃ u, allow c u ∧
        chance d (Stage.queryGap d parse (family d p) x c k u) ≤ 1 / 2^20) →
      (∀ x, Stage.Admitted allow x →
        chance d (Recursive.kernel d parse (family d p) x) ≤ 1 / 2^13) →
      (∀ x, Stage.Admitted allow x →
        chance d (Recursive.collision d parse (family d p) x) ≤ 1 / 2^13) →
      (∀ x, Stage.Admitted allow x →
        chance d (Recursive.memory d parse (family d p) x) ≤ 1 / 2^13) →
      (∀ x, Stage.Admitted allow x →
        chance d (Recursive.root d parse (family d p) x) ≤ 1 / 2^13) →
      ∃ x, Stage.Admitted allow x ∧
        chance d (Public.forgery d parse p) ≤ chance d (Public.failure d parse p x) ∧
        chance d (Public.failure d parse p x) ≤ 773 / 2^20 ∧
        (773 : ℝ) / 2^20 < 1 / 2^10 ∧ Recursive.Resources d parse (family d p) x :=
  FixedDelivery.ivc_medium_ten parse circuits

end ProtogaLattice.Claims.Nightstream
