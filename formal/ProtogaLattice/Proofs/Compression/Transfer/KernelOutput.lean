import ProtogaLattice.Proofs.Compression.Transfer.ReportMachine
import ProtogaLattice.Proofs.Compression.Transfer.FamilyWork
import ProtogaLattice.Proofs.Compression.Transfer.BatchHistory
import ProtogaLattice.Proofs.Security.Evidence.Lane

/-! # Reduction outputs for the registered setup and the v1 folding key -/

namespace ProtogaLattice.Exec.IVC.Lane

open Compression.Game Protocols.IVC AdaptiveFoldGame ReplayWork AkitaCheckpoint
  BatchHistory ProtogaLattice.Math Circuit
open scoped Classical BigOperators
attribute [local instance] fact_nonSquare_v1
set_option maxRecDepth 4096

namespace AkitaFamily

def wins (I : Target) (out : List Bool) : Prop :=
  ∃ k : Kernel I.val, (readOctets out).bind (RqC.decodeVec I.val.cols) = some k.z

variable {Ω : Type} (report : Ω → Option Report)

def Emits (I : Target) (em : Paired Ω) : Prop :=
  ∀ t w, witness (report t.1) = some w → w.I = I.val →
    em.output t = seedBits (RqC.encodeVec w.solution.z)

theorem wins_of_emits (I : Target) (em : Paired Ω) (emit : Emits report I em)
    (t : Ω × em.solver.Coins) (hit : target (report t.1) = some I) : wins I (em.output t) := by
  obtain ⟨w,hw,rfl⟩ := Option.map_eq_some_iff.mp hit
  exact ⟨w.solution,by rw [emit _ _ hw rfl]; exact vectorRoundtrip (by decide) _⟩

variable [Fintype Ω] [Nonempty Ω]

theorem family_cost {base K Q perRun bits : ℕ} (pos : 0 < K)
    (published : List Bool) (limit : ℕ) (rate : Target → ℝ)
    (nonneg : ∀ I, 0 ≤ rate I) (aggregate : ∑ I, rate I ≤ 1/2^bits)
    (hard : ∀ I, Solver.Hard published limit (wins I) (rate I))
    (em : Target → Emission Ω 1)
    (prices : ∀ I, (em I).Priced published limit base (calls K Q) perRun)
    (emit : ∀ I, Emits report I (em I).toPaired) :
    chance (fun ω => (target (report ω)).isSome) ≤ linearRate (bindingWork K Q perRun) bits := by
  refine family_bound report pos (T := fun I => Ω × (em I).solver.Coins)
    (fun I => (em I).account) rate (fun I => (prices I).2) nonneg aggregate ?_
  exact fun I => (em I).bound (hard I) (prices I).1 (nonneg I) _ (wins_of_emits report I _ (emit I))

end AkitaFamily

namespace BatchHistory

variable {e : ℕ} (h8 : 4+4 < 2^e) (B : Block Params.v1Modulus 4) (spans : List Span)
local notation "seed" => ScheduledFile.pinnedSeed
local notation "V" => v1LaneIVC h8 seed B spans
local notation "R" => v1LaneRelations h8 seed B spans
def breakBits (v : (V).types.Break) : List Bool :=
  seedBits (RqC.encodeVec (n:=2^19) (q:=Params.v1Modulus) (N:=64) v)

theorem breakWins (v : (V).types.Break) (ok : (R).breaks v) :
    keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (breakBits h8 B spans v) :=
  ⟨v,vectorRoundtrip (by decide) _,ok⟩

variable {T : Types} {P : Type} (rel : Relations T) (encode : T.Break → List Bool) (st : Stage T P)

def EmitsKernel (em : Paired st.Tape) : Prop :=
  ∀ (t : st.Tape × em.solver.Coins) (v : T.Break),
    st.pending t.1 = Pending.done (Extraction.broken v) → rel.breaks v →
      em.output t = encode v

theorem kernel_cost {base q tf hf limit : ℕ} {published : List Bool} {win : List Bool → Prop}
    (validOutput : ∀ v, rel.breaks v → win (encode v))
    (hard : Solver.Hard published limit win (1/2^hf))
    (em : Emission st.Tape 63) (price : em.Priced published limit base (3*q+4) tf)
    (emit : EmitsKernel rel encode st em.toPaired) :
    chance (broken rel st) ≤ linearRate (tf + foldWork q tf) hf := by
  refine fold_kernel _ price.2 ?_
  rw [div_eq_mul_one_div]
  apply em.bound hard price.1 (by positivity)
  rintro t ⟨v,pending,valid⟩
  rw [emit _ v pending valid]
  exact validOutput v valid

end BatchHistory

end ProtogaLattice.Exec.IVC.Lane
