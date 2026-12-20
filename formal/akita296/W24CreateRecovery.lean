import W24CreateLaw
import W24CreateOpening

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 220000

namespace ProtogaLattice.Akita.Fresh24.Transaction

open Factored.Small.Ideal.Short (encoding)
open Starstream.Work.Bytes (compile)
open W24 (SetupVector)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local irreducible] check smallEndpoints SmallRuns ExecutesCreate

noncomputable section

private theorem event_le {X : Type} [Fintype X] {p q : X → Prop} (h : ∀ x, p x → q x) :
    (𝔼 x, if p x then (1 : ℝ) else 0) ≤ 𝔼 x, if q x then (1 : ℝ) else 0 := by
  refine Finset.expect_le_expect fun x _ => ?_
  by_cases hp : p x
  · simp only [hp, h x hp, ↓reduceIte, le_refl]
  · simp [hp, apply_ite]

variable {Id Seed : Type} {n : ℕ} [Finite Id] [Fintype Seed] (tx : Id → Create)

namespace Small

open Factored.Small.Ideal (Protocol feed)
open Factored.Small.Ideal.Short

variable [Nonempty Id] (cfg : Protocol Id) (a : Producer Id Seed) (s : SetupVector)

def MissCreate (x : Sample Id Seed) : Prop :=
  ∃ v, trial cfg a s x.1.1 (feed x.1.2 x.2.1) = some v ∧ v.Accepted ∧
    check (tx v.reading.packet.entry) (smallEndpoints (cfg.registry v.reading.packet.entry).registered) = true ∧
    ¬ OpenedCreate tx cfg a s x v

def missedOpening : ℝ :=
  𝔼 x : Sample Id Seed, if MissCreate tx cfg a s x then (1 : ℝ) else 0

theorem extraction (b : ByteProducer Id Seed) :
    let typed := compile encoding b
    falseAcceptance tx cfg b s ≤ missedOpening tx cfg typed s ∧
      missedOpening tx cfg typed s ≤ missedRecovery cfg typed s := by
  intro typed
  rw [sampled]
  constructor
  · apply event_le
    rintro x ⟨v, found, yes, pass, wrong⟩
    exact ⟨v, found, yes, pass, wrong ∘ executed_of_opened tx cfg typed s x v⟩
  · apply event_le
    rintro x ⟨v, found, yes, pass, lost⟩
    exact ⟨v, found, yes, fun recovered =>
      lost ((recovered_iff tx cfg typed s x v).mpr ⟨recovered, pass⟩)⟩

end Small

namespace Linked

open Pieces.V2.Linked.Verifier
open Factored.Small.Ideal.Paired (feed)

variable [Nonempty Id] (cfg : Protocol Id) (a : Producer Id Seed) (s : SetupVector)

def MissCreate (x : Sample Id Seed) : Prop :=
  ∃ v, trial cfg a s x.1.1 (feed x.1.2 x.2.1) = some v ∧ v.Accepted ∧
    check (tx v.reading.packet.entry) (linkedEndpoints (cfg.registry v.reading.packet.entry)) = true ∧
    ¬ OpenedCreate tx cfg a s x v

def missedOpening : ℝ :=
  𝔼 x : Sample Id Seed, if MissCreate tx cfg a s x then (1 : ℝ) else 0

theorem extraction (b : ByteProducer Id Seed) :
    let typed := compile encoding b
    falseAcceptance tx cfg b s ≤ missedOpening tx cfg typed s ∧
      missedOpening tx cfg typed s ≤ missedRecovery cfg typed s := by
  intro typed
  rw [sampled]
  constructor
  · apply event_le
    rintro x ⟨v, found, yes, pass, wrong⟩
    exact ⟨v, found, yes, pass, wrong ∘ executed_of_opened tx cfg typed s x v⟩
  · apply event_le
    rintro x ⟨v, found, yes, pass, lost⟩
    exact ⟨v, found, yes, fun recovered =>
      lost ((recovered_iff tx cfg typed s x v).mpr ⟨recovered, pass⟩)⟩

end Linked

namespace Multi

open History

variable (cfg : Policy Id n) (a : Producer Id Seed n) (s : SetupVector)

def MissCreate (x : Sample Id Seed n) : Prop :=
  let v := result cfg a s x
  v.Accepted ∧ check (tx v.bundle.entry) (historyEndpoints (cfg.registry v.bundle.entry)) = true ∧
    ¬ OpenedCreate tx cfg a s x v

def missedOpening : ℝ :=
  𝔼 x : Sample Id Seed n, if MissCreate tx cfg a s x then (1 : ℝ) else 0

theorem extraction (b : ByteProducer Id Seed n) :
    let typed := compile encoding b
    falseAcceptance tx cfg b s ≤ missedOpening tx cfg typed s ∧
      missedOpening tx cfg typed s ≤ missedRecovery cfg typed s := by
  intro typed
  rw [sampled]
  constructor
  · apply event_le
    rintro x ⟨yes, pass, wrong⟩
    exact ⟨yes, pass, wrong ∘ executed_of_opened tx cfg typed s x _⟩
  · apply event_le
    rintro x ⟨yes, pass, lost⟩
    exact ⟨yes, fun recovered =>
      lost ((recovered_iff tx cfg typed s x _).mpr ⟨recovered, pass⟩)⟩

end Multi

end
end ProtogaLattice.Akita.Fresh24.Transaction

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Small.extraction
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Linked.extraction
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Multi.extraction
