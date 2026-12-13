import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PublicMachines

/-! # A single bounded output with physical readers for evidence and witness bits -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame PhysicalBitProgram AdaptiveChildStage
open FoldProjectionMachine (frame)

def pairBits (r : Entry) : List Bool :=
  match witnesses r.2.2 with
  | some w => (openingEncoding (n := 2^19)).encode (.inl w)
  | none => []

theorem pair_decodes (r : Entry) (w : Pair) :
    (openingEncoding (n := 2^19)).decode (pairBits r) = some (.inl w) ↔ witnesses r.2.2 = some w := by
  unfold pairBits
  cases witnesses r.2.2 with
  | none =>
    change (none = some (Sum.inl w : Opening (2^19))) ↔ none = some w
    simp
  | some v =>
    have roundtrip := (openingEncoding (n := 2^19)).canonical
      ((openingEncoding (n := 2^19)).encode (.inl v)) (.inl v)
    simp only [roundtrip.mpr rfl, Option.some.injEq, Sum.inl.injEq]

theorem pair_bound (r : Entry) : (pairBits r).length ≤ maxOpeningBits := by
  unfold pairBits
  split
  · exact opening_bits_le _
  · exact Nat.zero_le _

noncomputable def jointOutput (r : Entry) := frame (packed r) (pairBits r)

def jointWidth := max (2 * packedWidth + 1) (2 * 513 + 1 + maxOpeningBits)

theorem pair_excludes_report (r : Entry) (w : Pair) (got : witnesses r.2.2 = some w) :
    reportBytes r.2.2 = none := by
  unfold witnesses at got
  split at got <;> simp_all only [reportBytes,reduceCtorEq]

theorem joint_bound (r : Entry) : (jointOutput r).length ≤ jointWidth := by
  rw [jointOutput,FramedMSIS.frame_length]
  cases got : witnesses r.2.2 with
  | none =>
    have empty : pairBits r = [] := by simp only [pairBits,got]
    rw [empty,List.length_nil,Nat.add_zero]
    exact le_max_of_le_left (Nat.add_le_add_right (Nat.mul_le_mul_left 2 (packed_bound r)) 1)
  | some w =>
    have len : (packed r).length = 513 := by
      rw [packed,packedReport,pair_excludes_report r w got,FramedMSIS.frame_length,
        ComputedRecursiveUpdate.key_width]
      rfl
    rw [len]
    exact le_max_of_le_right (Nat.add_le_add_left (pair_bound r) _)

noncomputable def jointProfile (p : Charge) (reader : Expr) :=
  follow p reader.cost.control reader.cost.slope reader.cost.fixed jointWidth

variable {τ : Type} [Fintype τ] {input : τ → List Bool} {p : Charge} {r : τ → Entry}

theorem project_report (records : ObservedMachine p input (jointOutput ∘ r)) :
    Nonempty (ObservedMachine (jointProfile p Expr.input.fst) input (packed ∘ r)) := by
  have eq : packed ∘ r = Expr.input.fst.eval ∘ (jointOutput ∘ r) :=
    funext fun _ => (Split.fst_frame ..).symm
  rw [eq]
  obtain ⟨reader⟩ := Expr.input.fst.compileAtCost
  exact observe_then records reader (fun t => joint_bound (r t))

theorem project_pair (records : ObservedMachine p input (jointOutput ∘ r)) :
    Nonempty (ObservedMachine (jointProfile p Expr.input.snd) input (pairBits ∘ r)) := by
  have eq : pairBits ∘ r = Expr.input.snd.eval ∘ (jointOutput ∘ r) :=
    funext fun _ => (Split.snd_frame ..).symm
  rw [eq]
  obtain ⟨reader⟩ := Expr.input.snd.compileAtCost
  exact observe_then records reader (fun t => joint_bound (r t))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
