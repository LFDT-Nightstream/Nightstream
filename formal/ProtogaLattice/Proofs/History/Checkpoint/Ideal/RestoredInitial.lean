import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Resample
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Block

/-! # Three decoded challenges and the unused rate words at a retained initial visit -/

namespace ProtogaLattice.Exec.IVC.CheckpointRestoredInitial
open CheckpointInitialWalk CheckpointInitialResample CheckpointInitialUniform CheckpointFinalBlock
  CheckpointPermutation CheckpointGamma AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision
  CheckpointBlockLeaf CheckpointRoundCausal Finset Fintype
open CheckpointInitialBlock (rawInput)
open scoped Classical BigOperators

variable {h : History} {x : Block} {cs : Profile} (ok : FreshProfile h x cs)

def splitCompletion : Completion h x cs ≃ Reference h x cs × Packed :=
  (separate ok).trans (Equiv.prodCongr (Equiv.refl _) pack)

def restore (ref : Reference h x cs) (z : Packed) : Completion h x cs :=
  (splitCompletion ok).symm (ref,z)

theorem mean (stat : Completion h x cs → ℝ) :
    (𝔼 p : Completion h x cs, stat p) =
      𝔼 ref : Reference h x cs, 𝔼 α, 𝔼 β, 𝔼 γ, 𝔼 junk, stat (restore ok ref (α,β,γ,junk)) := by
  rw [independent ok]
  apply congrArg (fun f : Reference h x cs → ℝ => 𝔼 ref, f ref)
  funext ref
  rw [Fintype.expect_equiv pack _ (fun z => stat (restore ok ref z)) (fun r => by
    change stat ((separate ok).symm (ref,r)) = stat ((separate ok).symm (ref,pack.symm (pack r)))
    rw [Equiv.symm_apply_apply])]
  simp only [Packed,←univ_product_univ,expect_product]

variable (a : Application) (seed : List UInt8)

theorem file_challenges (f : File a seed) (p : Completion h x cs) (same : rawInput a seed f p.val = x) :
    let z := (splitCompletion ok p).2
    let c := ch a seed (leafOracle a seed p.val) f
    c.α = z.1 ∧ c.βlo = z.2.1 ∧ c.γ = z.2.2.1 := by
  have read := CheckpointInitialBlock.file_challenges a seed f p.val
  rw [same] at read
  exact read

theorem restore_challenges (f : File a seed) (ref : Reference h x cs) (z : Packed)
    (same : rawInput a seed f (restore ok ref z).val = x) :
    let c := ch a seed (leafOracle a seed (restore ok ref z).val) f
    c.α = z.1 ∧ c.βlo = z.2.1 ∧ c.γ = z.2.2.1 := by
  have read := file_challenges ok a seed f _ same
  rw [restore,Equiv.apply_symm_apply] at read
  exact read

def withGamma (p : Completion h x cs) (γ : E) : Completion h x cs :=
  let z := (splitCompletion ok p).2
  restore ok (splitCompletion ok p).1 (z.1,z.2.1,γ,z.2.2.2)

theorem gamma_read (p : Completion h x cs) (γ : E) :
    let z := (splitCompletion ok p).2
    let q := withGamma ok p γ
    RoK.Agrees q.val h ∧ profile q.val x = cs ∧
      splitCompletion ok q = ((splitCompletion ok p).1,z.1,z.2.1,γ,z.2.2.2) := by
  intro z q
  refine ⟨q.property.1,q.property.2,?_⟩
  unfold q withGamma restore
  rw [Equiv.apply_symm_apply]

set_option maxHeartbeats 1200000 in
theorem packed_prefix (z : Packed) (γ : E) (i : Fin 5) :
    pack.symm (z.1,z.2.1,γ,z.2.2.2) i.castSucc = pack.symm z i.castSucc := by
  funext j
  fin_cases i <;> fin_cases j <;> rfl

theorem gamma_prefix (p : Completion h x cs) (γ : E) (i : Fin 5) :
    path (withGamma ok p γ).val x i.castSucc = path p.val x i.castSucc := by
  let z := (splitCompletion ok p).2
  let b := pack.symm (z.1,z.2.1,γ,z.2.2.2)
  have read : rates (withGamma ok p γ).val x = b := (realized ok p b).2.2
  have old : rates p.val x = pack.symm z := (pack.symm_apply_apply _).symm
  apply Prod.ext
  · change rates (withGamma ok p γ).val x i.castSucc = rates p.val x i.castSucc
    rw [read,old]
    exact packed_prefix z γ i
  · exact congrFun ((withGamma ok p γ).property.2.trans p.property.2.symm) i.castSucc

theorem gamma_challenges (p : Completion h x cs) (γ : E) (f g : File a seed)
    (before : rawInput a seed f p.val = x) (after : rawInput a seed g (withGamma ok p γ).val = x) :
    let q := withGamma ok p γ
    let c := ch a seed (leafOracle a seed p.val) f
    let d := ch a seed (leafOracle a seed q.val) g
    RoK.Agrees q.val h ∧ d.α = c.α ∧ d.βlo = c.βlo ∧ d.γ = γ := by
  obtain ⟨ha,hb,_⟩ := file_challenges ok a seed f p before
  have read := file_challenges ok a seed g _ after
  rw [(gamma_read ok p γ).2.2] at read
  exact ⟨(withGamma ok p γ).property.1,read.1.trans ha.symm,read.2.1.trans hb.symm,read.2.2⟩

end ProtogaLattice.Exec.IVC.CheckpointRestoredInitial
