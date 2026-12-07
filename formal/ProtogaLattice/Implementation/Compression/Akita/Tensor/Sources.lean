import ProtogaLattice.Implementation.Compression.Akita.Terminal.Relation.Sources
import ProtogaLattice.Proofs.Compression.Akita.Registered.Radius

/-!
# Agreement of terminal source blocks across tensor-reduction leaves
Akita Lemma 10.28, descendant certification and source binding.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTensorSources

open AkitaTerminalCheck AkitaTerminalFork AkitaTerminalSources AkitaTerminalEnergy

def kernelAt (A : Matrix) (z : Z) : Prop :=
  z ≠ 0 ∧ (∀ i, matVec A z i = 0) ∧ vectorEnergy z ≤ AkitaRegisteredRadius.collisionLimit

def opensAt (leaf : Family) (A : Matrix) (blocks : Fin 5 → Z) : Prop :=
  let u := anchor leaf
  (∀ k i, matVec A (blocks k) i = fullT u.pre A u.reply u.z i k) ∧
    (∀ k, eTarget u.prepared (blocks k) = fullE u.prepared u.reply u.z k) ∧
    sourceTrace u.prepared blocks = u.prepared.target

theorem consistent {ι : Type*} (base : ι) (leaves : ι → Family) (budget : Nat)
    (checked : ∀ l k, (leaves l k).Checked budget k) (shared : ∀ l, Shared (leaves l))
    (fixedT : ∀ l, (anchor (leaves l)).pre.tPrefix = (anchor (leaves base)).pre.tPrefix)
    (tagT : ∀ l, (anchor (leaves l)).pre.tDigest = (anchor (leaves base)).pre.tDigest) :
    ∃ A, loadMatrix budget = some A ∧ (
      (∃ l, familyCollision (leaves l) A) ∨
      (∃ l k, collision ((leaves l k).left.t A) ((leaves base k).left.t A)) ∨
      (∃ l k, kernelAt A ((leaves l k).cleared (leaves base k) k)) ∨
      ∀ l, opensAt (leaves l) A (fun k => (leaves base k).block k)) := by
  obtain ⟨A,key,_⟩ := common_openings (leaves base) budget (checked base) (shared base)
  refine ⟨A,key,?_⟩
  by_cases within : ∃ l, familyCollision (leaves l) A
  · exact Or.inl within
  right
  by_cases across : ∃ l k, collision ((leaves l k).left.t A) ((leaves base k).left.t A)
  · exact Or.inl across
  right
  by_cases kernel : ∃ l k, kernelAt A ((leaves l k).cleared (leaves base k) k)
  · exact Or.inl kernel
  right
  intro l
  obtain ⟨B,key',result⟩ := common_openings (leaves l) budget (checked l) (shared l)
  cases Option.some.inj (key'.symm.trans key)
  have opens := result.resolve_left (fun bad => within ⟨l,bad⟩)
  have same (k : Fin 5) : (leaves l k).block k = (leaves base k).block k := by
    obtain ⟨B,load,compare⟩ := AkitaRegisteredRadius.verified (leaves l k) (leaves base k) budget k
      (checked l k) (checked base k) (((shared l).tPrefix k).trans ((fixedT l).trans ((shared base).tPrefix k).symm))
      (((shared l).tDigest k).trans ((tagT l).trans ((shared base).tDigest k).symm))
    cases Option.some.inj (load.symm.trans key)
    rcases compare with bad | bad | bad | same | ⟨nz,rows,short,limit⟩
    · exact False.elim (within ⟨l,k,Or.inl bad⟩)
    · exact False.elim (within ⟨base,k,Or.inl bad⟩)
    · exact False.elim (across ⟨l,k,bad⟩)
    · exact same
    · exact False.elim (kernel ⟨l,k,nz,rows,short.trans limit⟩)
  change opensAt (leaves l) A (fun k => (leaves l k).block k) at opens
  rwa [show (fun k => (leaves l k).block k) = (fun k => (leaves base k).block k) from funext same] at opens

end ProtogaLattice.Exec.IVC.Lane.AkitaTensorSources
