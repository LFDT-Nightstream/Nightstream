import ProtogaLattice.Proofs.History.Extraction.Adaptive.OutputSupport
import ProtogaLattice.Proofs.History.Recovery.Evidence.Tapes

/-!
# Bounded canonical terminal reports across setups and attack outputs
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.TerminalReduction

open Protocols.IVC OutputSupport
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev ClaimAt (a : Application) (seed : List UInt8) := Claim (a.lane seed).types (a.lane seed).types.RunningWitness

def Supported (depth : ℕ) (wire : Wire) (attack : MachineProfile) : Prop :=
  ∀ (z : Seed) (a : Application) (c : ClaimAt a (List.ofFn z)),
    ⟨a,c⟩ ∈ decoded attack (wire.statement (List.ofFn z)) → c.steps ≤ depth → clearAccepts a (List.ofFn z) c →
    ∃ result, Reached a (List.ofFn z) c (.done result) ∧ result.Valid (a.scheme (List.ofFn z)) (a.relation (List.ofFn z)) c

def Reports (depth : ℕ) (wire : Wire) (seed : List UInt8) (raw out : List Bool) : Prop :=
  ∃ (a : Application) (c : ClaimAt a seed) (result : Extraction (a.lane seed).types),
    (wire.statement seed).decode raw = some ⟨a,c⟩ ∧ c.steps ≤ depth ∧ clearAccepts a seed c ∧
    Reached a seed c (.done result) ∧ result.Valid (a.scheme seed) (a.relation seed) c ∧ out=terminalBytes wire seed a result

open Classical in
noncomputable def chosen (depth : ℕ) (wire : Wire) (z : Seed) (raw : List Bool) : List Bool :=
  if h : ∃ bs, Reports depth wire (List.ofFn z) raw bs then h.choose else []

theorem covers (depth : ℕ) (wire : Wire) (attack : MachineProfile) (capDepth : depth ≤ 64)
    (supported : Supported depth wire attack) (z : Seed) (raw : List Bool) (size : raw.length ≤ cap attack) :
    ¬ residualMiss wire depth reportEvidence reportEvidence (List.ofFn z) raw (chosen depth wire z raw) := by
  classical
  intro bad
  obtain ⟨a,c,read,within,accept,_⟩ := bad.1
  have mem := (mem_decoded attack (wire.statement (List.ofFn z)) ⟨a,c⟩).mpr
    ((((wire.statement (List.ofFn z)).canonical raw ⟨a,c⟩).mp read) ▸ size)
  obtain ⟨res,reach,good⟩ := supported z a c mem within accept
  have existsReport : ∃ bs, Reports depth wire (List.ofFn z) raw bs :=
    ⟨_,a,c,res,read,within,accept,reach,good,rfl⟩
  have report : Reports depth wire (List.ofFn z) raw (chosen depth wire z raw) := by
    rw [chosen,dite_eq_left existsReport]
    exact existsReport.choose_spec
  obtain ⟨app,claim,result,decoded,limit,_,reached,valid,output⟩ := report
  have counter : claim.steps < Params.v1Modulus := (limit.trans capDepth).trans_lt (by decide)
  rw [output] at bad
  exact terminal_covers wire depth (List.ofFn z) app claim raw decoded counter result reached valid bad

/-- The largest selected report over the supported raw strings and all 32-byte seeds.
The selected report depends on the decoder and the raw claim alone. -/
noncomputable def bound (depth : ℕ) (wire : Wire) (attack : MachineProfile) : ℕ :=
  Finset.univ.sup fun z : Seed => (strings (cap attack)).sup fun raw => (chosen depth wire z raw).length

attribute [local irreducible] chosen strings

set_option maxRecDepth 4000 in
theorem chosen_le (depth : ℕ) (wire : Wire) (attack : MachineProfile) (z : Seed) (raw : List Bool)
    (size : raw.length ≤ cap attack) : (chosen depth wire z raw).length ≤ bound depth wire attack :=
  (Finset.le_sup (f:=fun x => (chosen depth wire z x).length) ((mem_strings raw _).mpr size)).trans
    (Finset.le_sup (f:=fun z : Seed => (strings (cap attack)).sup fun x => (chosen depth wire z x).length) (Finset.mem_univ z))

theorem residual_zero {a e : ℕ → ℕ} (depth : ℕ) (wire : Wire) (A : Run a) (E : Run e)
    (covered : ∀ (z : Seed) (r : Coins (a (seedBits (List.ofFn z)).length)) v,
      ¬ residualMiss wire depth reportEvidence reportEvidence (List.ofFn z) (A (seedBits (List.ofFn z)) r)
        (E (extractorInput (seedBits (List.ofFn z)) (List.ofFn r)) v)) :
    advantage 32 (residualMiss wire depth reportEvidence reportEvidence) A E = 0 := by
  classical
  have row (z : Seed) (r : Coins (a (seedBits (List.ofFn z)).length)) :
      loss (residualMiss wire depth reportEvidence reportEvidence) A E (List.ofFn z) r = 0 := by
    let x := extractorInput (seedBits (List.ofFn z)) (List.ofFn r)
    let event (v : Coins (e x.length)) := residualMiss wire depth reportEvidence reportEvidence (List.ofFn z)
      (A (seedBits (List.ofFn z)) r) (E x v)
    have empty : Finset.univ.filter event = ∅ := Finset.filter_false_of_mem fun v _ => covered z r v
    change ((Finset.univ.filter event).card : ℚ) / 2^(e x.length) = 0
    rw [empty]; simp
  simp only [advantage,row,Finset.sum_const_zero,zero_div]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.TerminalReduction
