import ProtogaLattice.Proofs.Compression.Akita.Registered.Named
import ProtogaLattice.Implementation.Compression.Akita.Registered.Slots

/-! # Exact matrix contribution of each registered claim -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredLayout

open Circuit CompressedArgument CompressedVerifiedFile RegisteredReplay Compress Compression.Verifier
open Finset Compression.Algebra Compression.Lib Protocols
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey ScheduledFile.pinnedSeed
set_option maxRecDepth 4096

theorem pass_by_claim (P : Compression.Verifier.Params Base E) (rel : ℕ → Factored Base)
    (s : Statement P) (ch : Challenges P) (ρ : List E) :
    matrixPass P rel Fin.val s ch ρ = ∑ i, claimPass P rel Fin.val ch ρ i
      ((uses P ch ρ i).coefficient, (s i).point) := by
  unfold matrixPass
  simp only [groupValue_eq]
  change groupSum (claimPass P rel Fin.val ch ρ) (groups _ _) = _
  exact groupSum_groups (fun _ _ h => congrArg _ (Fin.ext (Prod.mk.inj h).1)) _

theorem weighted_span_rows {e : ℕ} (spans : List Span) (cs : FieldCCS Base 25 e 4)
    (ω : E) (r β : List E) (form : ℕ → E) :
    let L := (spanLayoutC e (2^19) 64 41 v1LaneFirstColumn spans).span
    let R := Compress.Lane.runRows (ℓ₀:=6) (ℓ₁:=19) L cs
    (∑ y ∈ range R.rows, eqAt r y * weightedRow R y 4 (fun m => ω ^ (18+m))
      (fun s => slotValue 64 (2^19) β R.ratio form (R.start s) (R.width s))) =
      ∑ m : Fin 4, ω ^ (18+m.val) * ∑ y ∈ range (2^25), eqAt r y *
        ∑ b : Fin e → Bool, algebraMap Base E
          (cs.M m ((binEquiv 25).symm ⟨y % 2^25, Nat.mod_lt _ (by decide)⟩) b) *
          columnSlot spans β form (binEquiv e b) := by
  intro L R
  conv_lhs => simp only [weightedRow, mul_sum]
  rw [sum_comm, ← Fin.sum_univ_eq_sum_range]
  refine sum_congr rfl fun m _ => ?_
  rw [mul_sum]
  refine sum_congr rfl fun y hy => ?_
  rw [mul_left_comm]
  refine congrArg (ω ^ (18+m.val) * ·) (congrArg (eqAt r y * ·) ?_)
  have lt : y < 2^25 := mem_range.mp hy
  rw [show (⟨y % 2^25, Nat.mod_lt _ (by decide)⟩ : Fin (2^25)) = ⟨y,lt⟩ from Fin.ext (Nat.mod_eq_of_lt lt)]
  exact runRows_columnSlot spans cs m ⟨y,lt⟩ β form

variable {e k : ℕ} (h8 : 4+4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span) (st : Fin k → CompressedPrefix.Statement) (f : File st)

local notation "seed" => ScheduledFile.pinnedSeed
local notation "cfg" => (setup h8 B spans)
local notation "ns" => (CompressedPrefix.Statement.steps ∘ st)
local notation "runsOf" => File.runs st h8 seed B spans
local notation "pathOf" => File.path st h8 seed B spans cfg rfl rfl
local notation "values" => Replay.statement h8 seed B spans cfg (runsOf f) f.arg (pathOf f)

theorem decompose_matrix :
    let ch := (pathOf f).aggregate.challenges
    let ρ := List.ofFn (pathOf f).aggregate.rho
    ((cfg).vf ns).matrixPart values ch ρ =
      ∑ i : Fin (claimCount ns), (f.draws.mu ^ i.val * ((layout ns).witness i).selector ρ) *
        (∑ m : Fin 4, f.draws.omega ^ (18+m.val) * ∑ y ∈ range (2^25), eqAt (values i).point y *
          ∑ b : Fin e → Bool,
            let C := (inputs h8 B spans (claimAt ns i).1).cs
            algebraMap Base E ((C.toSpec.priv C.pubSet).M m
              ((binEquiv 25).symm ⟨y % 2^25,Nat.mod_lt _ (by decide)⟩) b) *
              columnSlot (spans (claimAt ns i).1) ((ρ.take 25).drop 6)
                (conjugate 64 (lanes 64 f.draws.delta (eqAt (ρ.take 6)))) (binEquiv e b)) := by
  intro ch ρ
  let X := v1Runs h8 seed B spans
  let rel := Compress.Lane.laneRows (fun i => layOf X (claimAt ns i).1)
    (fun i => privOf X (claimAt ns i).1)
  refine (pass_by_claim ((cfg).argParams ns) rel values ch ρ).trans ?_
  refine sum_congr rfl fun i _ => ?_
  unfold claimPass Compression.Verifier.rowValue slots
  have rel_i : rel i.val = Compress.Lane.runRows (layOf X (claimAt ns i).1)
      (privOf X (claimAt ns i).1) := Compress.Lane.laneRows_val
        (fun j => layOf X (claimAt ns j).1) (fun j => privOf X (claimAt ns j).1) i
  rw [rel_i]
  refine congrArg ((f.draws.mu ^ i.val * ((layout ns).witness i).selector ρ) * ·) ?_
  let C := (inputs h8 B spans (claimAt ns i).1).cs
  exact weighted_span_rows (spans (claimAt ns i).1) (C.toSpec.priv C.pubSet)
    f.draws.omega (values i).point ((ρ.take 25).drop 6)
    (conjugate 64 (lanes 64 f.draws.delta (eqAt (ρ.take 6))))

end ProtogaLattice.Exec.IVC.Lane.RegisteredLayout
