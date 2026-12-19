import W24CouplingReplay
import NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.W24Link.Coupling

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open Work.Law (Stage)
open scoped BigOperators

noncomputable section

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] [Fintype E]

private def zip : (Stage → Answer E) × Y ≃ ((i : Stage) → Answer E × BytesFor i) where
  toFun x i := (x.1 i, x.2 i)
  invFun y := (fun i => (y i).1, fun i => (y i).2)
  left_inv _ := rfl
  right_inv _ := rfl

theorem independent (f : Y → ℝ) :
    (𝔼 replies : Stage → Answer E, 𝔼 u : Y, f (fun i => emit E i (replies i, u i))) =
      𝔼 y : Y, f y := by
  rw [← expect_pair (fun x : (Stage → Answer E) × Y => f (fun i => emit E i (x.1 i, x.2 i)))]
  exact (Fintype.expect_equiv (zip E) _ _ (fun _ => rfl)).trans (uniformAll E f)

theorem simulate_law_hash {Fs Addr Msg Dig Output : Type}
    [Fintype Fs] [DecidableEq Fs] [Fintype Addr] [DecidableEq Addr]
    [Fintype Msg] [DecidableEq Msg] [Fintype Dig]
    (resolve : List (Msg × Dig) → Fs → Option Addr) (which : Fs → Stage)
    {back : (Msg → Dig) → Addr → Fs}
    (resolves : ∀ hash record, (∀ entry ∈ record, entry.2 = hash entry.1) →
      ∀ point address, resolve record point = some address → back hash address = point)
    (run : Digest.Run Fs Y Msg Dig Output) (f : (Msg → Dig) → Output → ℝ) :
    (𝔼 table : Addr → Answer E, 𝔼 aux : Fs → Y, 𝔼 hash : Msg → Dig,
      f hash (Simulate.simulate resolve (fun p => update E (which p)) table aux hash run
        (fun _ => none) []).1) =
    𝔼 fs : Fs → Y, 𝔼 hash : Msg → Dig, f hash (run.eval fs hash) :=
  Simulate.simulate_law_hash resolve (fun p => update E (which p)) resolves
    (fun p => update_fibres E (which p)) run f

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Coupling.independent
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Coupling.simulate_law_hash

end
end ProtogaLattice.Akita.Fresh24.W24Link.Coupling
