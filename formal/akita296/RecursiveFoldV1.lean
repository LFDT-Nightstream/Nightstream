import RecursiveFoldLane
import ProtogaLattice.Spec.Security.StateHash.Domains

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

namespace ProtogaLattice.Exec.IVC.Lane.RecursiveFold

open Protocols.IVC AdaptiveFoldGame Circuit

attribute [local instance] fact_nonSquare_v1

variable {e n : ℕ} {Y : V1Lane e} (p : RunProof (ℓ₀ := 6) Y)
  (slots : Fin n → RunProof (ℓ₀ := 6) Y)

def packing (slot : RunProof (ℓ₀ := 6) Y) : Prop :=
  slot.steps = 1 ∧ slot.z0 = 0 ∧ slot.zn = 0

def adjacent : Prop :=
  ∀ i, Y.scheme.out (slots i).fresh = incoming Y (instances p slots i.succ)

theorem checked_iff : Checked p slots ↔
    p.steps = n + 1 ∧ p.Pre ∧ (∀ i, (slots i).Pre packing) ∧ adjacent p slots := by
  constructor
  · rintro ⟨length, terminal, prior⟩
    refine ⟨length, terminal, fun i => ?_, fun i => (prior i).2.2.1.2.2.2⟩
    obtain ⟨pos, cap, ⟨one, start, last, _⟩, init⟩ := prior i
    exact ⟨pos, cap, ⟨one, start, last⟩, init⟩
  · rintro ⟨length, terminal, prior, connects⟩
    refine ⟨length, terminal, fun i => ?_⟩
    obtain ⟨pos, cap, ⟨one, start, last⟩, init⟩ := prior i
    exact ⟨pos, cap, ⟨one, start, last, connects i⟩, init⟩

theorem opened_snoc (earlier : Fin n → Y.types.FreshWitness) (last : Y.types.FreshWitness)
    (prev : ∀ i, FreshOK (ℓ₀ := 6) Y (slots i).fresh (earlier i))
    (terminal : FreshOK (ℓ₀ := 6) Y p.fresh last) :
    Opened p slots (Fin.snoc earlier last) := by
  intro i
  cases i using Fin.lastCases with
  | last => rw [instances, Fin.snoc_last, Fin.snoc_last]; exact terminal
  | cast j => rw [instances, Fin.snoc_castSucc, Fin.snoc_castSucc]; exact prev j

theorem prior_claims (ok : Checked p slots) :
    claimList (fun i => (slots i).steps) = (List.finRange n).map (·, false) := by
  have eq : (fun i => (slots i).steps) = fun _ => 1 := funext fun i => ((bounds p slots ok).2 i).1
  rw [eq]
  simp [claimList]

section

variable (a : AdaptiveFoldGame.Application) (seed : List UInt8)

abbrev layout : (a.lane seed).Layout := v1LaneLayout a.room seed a.block a.spans

variable (terminal : RunProof (ℓ₀ := 6) (a.lane seed)) (prior : Fin n → RunProof (ℓ₀ := 6) (a.lane seed))
  (w : Fin (n + 1) → (a.lane seed).types.FreshWitness)

theorem v1_history {P : Type} (d : P) (ok : Checked terminal prior) (opened : Opened terminal prior w) :
    n ≤ 63 ∧
    ((Extraction.history (read w (layout a seed)).witnesses).Valid
        (a.lane seed).scheme (a.relation seed) (terminal.claim d) ∨
      ∃ pair, report terminal w (layout a seed) = some pair ∧ pair.AtDomainWidth ∧ pair.Wins) := by
  have hcap : n + 1 ≤ (a.lane seed).L := (bounds terminal prior ok).1
  have cap : (a.lane seed).L = 64 := by rfl
  refine ⟨by omega, ?_⟩
  have sound : (a.lane seed).FPrimeSound (layout a seed) :=
    laneFprime_v1_sound a.room seed a.block a.spans a.fits
  cases h : report terminal w (layout a seed) with
  | none => exact .inl (valid terminal prior w (layout a seed) d sound ok opened h)
  | some pair =>
    refine .inr ⟨pair, rfl, ?_,
      collision terminal prior w (layout a seed) rfl rfl rfl rfl rfl sound ok opened pair h⟩
    obtain ⟨i, _, rfl⟩ := Option.map_eq_some_iff.mp h
    exact spongePair_width seed a _ _

end
end ProtogaLattice.Exec.IVC.Lane.RecursiveFold

#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.checked_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.opened_snoc
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.prior_claims
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.v1_history
