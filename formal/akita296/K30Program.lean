import K30Admission
import ProtogaLattice.Proofs.Compression.Fresh.Direct.Wire

set_option autoImplicit false
set_option maxRecDepth 12288
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open Fresh24 Fresh24.Transaction Params
open Fin.CommRing
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

structure Program where
  seed : List UInt8
  cols : Fin 3 → ℕ
  run : ∀ c, HeterogeneousCreate.Run (cols c)
  prior : Fin 3 → ℕ
  depth : ∀ c, prior c + 1 ≤ 64
  checked : ∀ c, (run c).Checked (prior c + 1)

namespace Program

variable (a : Program)

def direct (w : DirectFresh.ThreeRunCreate.WholeRunClaims) : Program where
  seed := w.seed
  cols := w.cols
  run := w.run
  prior _ := 0
  depth _ := by decide
  checked := w.frame.checked

def split (C : HeterogeneousCreate.Create) (m : C.Checked) : Program where
  seed := C.seed
  cols := ![22, 22, 21]
  run := Fin.cases C.coord (Fin.cases C.utxo (Fin.cases C.interleaving (fun i => i.elim0)))
  prior := ![1, 1, 0]
  depth := by decide
  checked := Fin.cases m.coord (Fin.cases m.utxo (Fin.cases m.interleaving (fun i => i.elim0)))

def lane (c : Fin 3) : Registration (a.cols c) 1 where
  seed := a.seed
  run _ := a.run c
  prior _ := a.prior c
  checked _ := a.checked c

theorem admitted (c : Fin 3) : Admitted (a.lane c) where
  depth _ := a.depth c
  capacity := by
    have h : (CompressedSchedule.longRuns (List.ofFn (lengths (a.lane c)))).length ≤ 1 := by
      exact (List.length_filter_le _ _).trans (by simp)
    refine ⟨by decide, ?_⟩
    split
    · decide
    · rw [CompressedSchedule.claim_count]; omega

theorem packets (c : Fin 3) : Fintype.card (a.lane c).Index ≤ 3 := by
  have bound := a.depth c
  rw [Fintype.card_option, Fintype.card_fin, Registration.packets]
  have sum : (a.lane c).total = a.prior c := by simp [Registration.total, lane]
  rw [sum]
  omega

def Standard : Prop :=
  (∃ w : WasmSize, (a.run 0).plan.toGeometry = w.geometry) ∧
  (∃ w : WasmSize, (a.run 1).plan.toGeometry = w.geometry) ∧
  (a.run 2).plan.toGeometry = interleaving

theorem gates (standard : a.Standard) (c : Fin 3) : (a.lane c).Gates 145 := by
  obtain ⟨⟨x, first⟩, ⟨y, second⟩, third⟩ := standard
  intro _
  change (a.run c).plan.FitsWord Memory.fieldModulus ∧
    (a.run c).plan.maxTuples ^ 3 * 2 ^ 145 ≤ Memory.fieldModulus ^ 3
  fin_cases c
  · erw [first]
    cases x <;> decide +kernel
  · erw [second]
    cases y <;> decide +kernel
  · erw [third]
    decide +kernel

def endpoints : Endpoints where
  initial c := List.ofFn (a.checked c).claim.initial
  final c := List.ofFn (a.checked c).claim.final

abbrev Headers := ∀ c, (a.lane c).Submission
abbrev Witnesses := ∀ c, (a.lane c).Witnesses

def Opens (header : a.Headers) (w : a.Witnesses) (c : Fin 3) : Prop :=
  (a.lane c).Public (header c) ∧ (a.lane c).Fresh (header c) (w c) ∧ (a.lane c).Executed (w c)

def Recovered (header : a.Headers) (w : a.Witnesses) (tx : Create) : Prop :=
  ExecutesCreate tx a.endpoints fun boundary =>
    ∀ c, a.Opens header w c ∧
      RunEndpoints ((a.lane c).data 0) ((a.lane c).history (w c) 0) boundary c

def TrueClaim (tx : Create) : Prop :=
  ExecutesCreate tx a.endpoints fun boundary =>
    ∀ c, ∃ ws : List ((a.lane c).lane 0).types.Witness,
      ws.length = a.prior c + 1 ∧ Pieces.Execution ((a.lane c).data 0) ws ∧
        RunEndpoints ((a.lane c).data 0) ws boundary c

theorem create {header : a.Headers} {w : a.Witnesses} {tx : Create}
    (opened : ∀ c, a.Opens header w c) (boundary : check tx a.endpoints = true) :
    a.Recovered header w tx := by
  refine ⟨fun c => ⟨opened c, ?_⟩, (check_iff ..).mp boundary⟩
  exact ⟨rfl, rfl, ((opened c).2.2 0).2.2.2.2.2.executes⟩

theorem true_of_recovered {header : a.Headers} {w : a.Witnesses} {tx : Create}
    (ok : a.Recovered header w tx) : a.TrueClaim tx := by
  obtain ⟨run, boundary⟩ := ok
  exact ⟨fun c => ⟨_, ((run c).1.2.2 0).1, ((run c).1.2.2 0).2, (run c).2⟩, boundary⟩

end Program
end
end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.Program.admitted
#audit_axioms ProtogaLattice.Akita.K30.Program.packets
#audit_axioms ProtogaLattice.Akita.K30.Program.gates
#audit_axioms ProtogaLattice.Akita.K30.Program.create
#audit_axioms ProtogaLattice.Akita.K30.Program.true_of_recovered
