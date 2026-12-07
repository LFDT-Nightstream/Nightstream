import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Witness
import ProtogaLattice.Implementation.Machines.Bits.Filter

/-! # Finite-machine projection of tagged Module-SIS evidence to coefficient words -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorOutput

open Turing Protocols.IVC FoldProjectionMachine AdaptiveFoldGame

inductive Phase | first | second | header | skip | copy | reject deriving DecidableEq

instance : Fintype Phase := ⟨{.first,.second,.header,.skip,.copy,.reject},by intro p; cases p <;> decide⟩

def step : Phase → Bool → Phase × Option Bool
  | .first,b => (if b then .second else .reject,none)
  | .second,b => (if b then .reject else .header,none)
  | .header,b => (if b then .skip else .copy,none)
  | .skip,_ => (.header,none)
  | .copy,b => (.copy,some b)
  | .reject,_ => (.reject,none)

def vector := PhysicalBitFilter.output step .first

theorem returned (header bits : List Bool) : vector (true :: false :: frame header bits) = bits := by
  change PhysicalBitFilter.output step .header (frame header bits) = bits
  induction header with
  | nil =>
    change PhysicalBitFilter.output step .copy bits = bits
    induction bits with
    | nil => rfl
    | cons _ _ ih => exact congrArg (_ :: ·) ih
  | cons _ _ ih => exact ih

theorem rejected (flag : Bool) (bits : List Bool) : vector (false :: flag :: bits) = [] := by
  change PhysicalBitFilter.output step .reject bits = []
  induction bits with
  | nil => rfl
  | cons _ _ ih => exact ih

private def readVector (n : ℕ) (bits : List Bool) : Option (WitnessVector n) :=
  (readOctets bits).bind (RqC.decodeVec n)

def decode (bits : List Bool) : Option ModuleSISOracle.Witness :=
  (readVector (2^19) bits).map KeyOracleWitness.coefficients

private theorem vector_read {n : ℕ} (app : Encoding Application) (out bits : List Bool)
    (e : (_ : Application) × WitnessVector n) (tag : KeyOracleOutput.payload out = some bits)
    (parsed : FramedMSIS.decodeAt n app bits = some e) : readVector n (vector out) = some e.2 := by
  have framed := (FramedMSIS.canonicalAt _ app bits e).mp parsed
  have full : out = true :: false :: bits := by
    match out with
    | true :: false :: _ => exact congrArg (true :: false :: ·) (Option.some.inj tag)
    | [] | [_] | false :: _ :: _ | true :: true :: _ => simp [KeyOracleOutput.payload] at tag
  rw [full,←framed,FramedMSIS.encodeAt,returned,readVector,readOctets_seedBits,Option.bind_some]
  exact RqC.decodeVec_encodeVec (by decide) _

theorem preservation (app : Encoding Application) (out : List Bool) (z : ModuleSISOracle.Witness)
    (read : KeyOracleWitness.read app out = some z) : decode (vector out) = some z := by
  simp only [KeyOracleWitness.read,Option.bind_eq_bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at read
  obtain ⟨bits,tag,e,parsed,rfl⟩ := read
  rw [decode,vector_read app out bits e tag parsed]
  rfl

private theorem control : controlSize (PhysicalBitFilter.machine .first step).tm = 44 := by
  let M := (PhysicalBitFilter.machine .first step).tm
  have alph (k : PhysicalBitFilter.Stack) : Nat.card (PhysicalBitFilter.Γ k) = if k = .input then 3 else 2 := by
    cases k <;> simp [PhysicalBitFilter.Γ,Nat.card_eq_fintype_card]
  have sizes : (∑ l : Bool, statementSize M (M.m l)) = 14 := by rw [Fintype.sum_bool]; rfl
  change Nat.card (Phase × Option Bool) + Nat.card Bool + Nat.card PhysicalBitFilter.Stack +
    (∑ k, Nat.card (PhysicalBitFilter.Γ k)) + (∑ l : Bool, statementSize M (M.m l)) = _
  simp only [sizes,alph,Nat.card_eq_fintype_card]
  decide

theorem projection (app : Encoding Application) :
    ∃ M : TM2ComputableAux (Option Bool) Bool, controlSize M.tm = 44 ∧ (∀ k, Finite (M.tm.Γ k)) ∧
      ∀ out, Nonempty (TM2OutputsInTime M.tm ((machineInput out []).map M.inputAlphabet.symm)
        (some ((vector out).map M.outputAlphabet.symm)) (out.length+(vector out).length+2)) ∧
        ∀ z, KeyOracleWitness.read app out = some z → decode (vector out) = some z := by
  refine ⟨PhysicalBitFilter.machine .first step,control,?_,fun out => ⟨?_,preservation app out⟩⟩
  · intro k; cases k <;> dsimp [PhysicalBitFilter.Γ] <;> infer_instance
  · simpa only [Equiv.refl_symm,Equiv.coe_refl,List.map_id,vector] using PhysicalBitFilter.computes_exact_bound .first step out

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorOutput
