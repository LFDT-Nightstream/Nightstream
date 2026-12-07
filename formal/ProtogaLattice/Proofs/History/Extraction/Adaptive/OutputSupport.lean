import ProtogaLattice.Proofs.History.Recovery.Evidence.Length

/-!
# Finite output supports for all adversaries at a fixed profile
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.OutputSupport

open Protocols.IVC Finset

def cap (p : MachineProfile) := meanOutputBudget p 256 * 2^(p.tape.eval 256)

/-- One tape may consume the entire sum of the adversary's running times. The bound
charges all admitted tapes, including when the mean bound is attained on a single tape. -/
theorem individual {p : MachineProfile} {bits : ℕ → ℕ} {A : Run bits} (adm : p.Admits bits A)
    (x : List Bool) (r : Fin (bits x.length) → Bool) :
    (A x r).length ≤ meanOutputBudget p x.length * 2^(p.tape.eval x.length) := by
  have one := single_le_sum (f:=fun t => (A x t).length) (fun _ _ => Nat.zero_le _) (mem_univ r)
  exact (one.trans (output_sum_le adm x)).trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) (adm.1 x.length)))

theorem output_le {p : MachineProfile} {bits : ℕ → ℕ} {A : Run bits} (adm : p.Admits bits A)
    (seed : List UInt8) (size : seed.length=32) (r : Fin (bits (seedBits seed).length) → Bool) :
    (A (seedBits seed) r).length ≤ cap p := by
  have len : (seedBits seed).length=256 := by rw [seedBits_length,size]
  simpa only [len,cap] using individual adm (seedBits seed) r

abbrev Seed := Fin 32 → UInt8

def strings (n : ℕ) : Finset (List Bool) :=
  univ.biUnion fun len : Fin (n+1) => univ.image (fun r : Fin len.val → Bool => List.ofFn r)

theorem mem_strings (xs : List Bool) (n : ℕ) : xs ∈ strings n ↔ xs.length ≤ n := by
  simp only [strings,mem_biUnion,mem_image,mem_univ,true_and]
  constructor
  · rintro ⟨k,r,rfl⟩
    rw [List.length_ofFn]
    exact Nat.le_of_lt_succ k.isLt
  · intro size
    exact ⟨⟨xs.length,Nat.lt_succ_of_le size⟩,xs.get,List.ofFn_get xs⟩

open Classical in
noncomputable def decoded {α : Type} (p : MachineProfile) (enc : Encoding α) : Finset α :=
  (strings (cap p)).biUnion fun s => (enc.decode s).toFinset

theorem mem_decoded {α : Type} (p : MachineProfile) (enc : Encoding α) (v : α) :
    v ∈ decoded p enc ↔ (enc.encode v).length ≤ cap p := by
  classical
  simp only [decoded,mem_biUnion,mem_strings,Option.mem_toFinset,Option.mem_def]
  constructor
  · rintro ⟨s,hs,ok⟩
    exact ((enc.canonical _ _).mp ok) ▸ hs
  · intro hs
    exact ⟨enc.encode v,hs,(enc.canonical _ _).mpr rfl⟩

theorem decoded_output {p : MachineProfile} {bits : ℕ → ℕ} {A : Run bits} (adm : p.Admits bits A)
    (z : Seed) (r : Fin (bits (seedBits (List.ofFn z)).length) → Bool) {α : Type} (enc : Encoding α)
    {v : α} (ok : enc.decode (A (seedBits (List.ofFn z)) r) = some v) : v ∈ decoded p enc := by
  apply (mem_decoded p enc v).mpr
  rw [(enc.canonical _ _).mp ok]
  exact output_le adm _ List.length_ofFn r

open Classical in
noncomputable def range {α : Seed → Type} {β : Type} (p : MachineProfile) (enc : (z : Seed) → Encoding (α z))
    (select : (z : Seed) → α z → β) : Finset β :=
  univ.biUnion fun z : Seed => (decoded p (enc z)).image (select z)

set_option maxRecDepth 4000 in
theorem encoded_in_range {α : Seed → Type} {β : Type} (p : MachineProfile)
    (enc : (z : Seed) → Encoding (α z)) (select : (z : Seed) → α z → β) (z : Seed) (v : α z)
    (fits : ((enc z).encode v).length ≤ cap p) : select z v ∈ range p enc select := by
  classical
  exact Finset.mem_biUnion.mpr ⟨z,Finset.mem_univ _,Finset.mem_image_of_mem _ ((mem_decoded ..).mpr fits)⟩

set_option maxRecDepth 4000 in
theorem in_range {α : Seed → Type} {β : Type} {p : MachineProfile} {bits : ℕ → ℕ} {A : Run bits}
    (adm : p.Admits bits A) (enc : (z : Seed) → Encoding (α z)) (select : (z : Seed) → α z → β)
    (z : Seed) (r : Fin (bits (seedBits (List.ofFn z)).length) → Bool) {v : α z}
    (ok : (enc z).decode (A (seedBits (List.ofFn z)) r) = some v) : select z v ∈ range p enc select := by
  classical
  unfold range
  apply mem_biUnion.mpr
  refine ⟨z,mem_univ _,?_⟩
  exact mem_image_of_mem (select z) (decoded_output adm z r (enc z) ok)

open Classical in
noncomputable def applications (wire : Wire) (p : MachineProfile) : Finset Application :=
  range p (fun z => wire.claim (List.ofFn z)) (fun _ => Sigma.fst) ∪
  range p (fun z => wire.statement (List.ofFn z)) (fun _ => Sigma.fst) ∪
  range p (fun z => wire.collision (List.ofFn z)) (fun _ => Sigma.fst) ∪
  range p (fun z => wire.solution (List.ofFn z)) (fun _ => Sigma.fst)

attribute [local irreducible] range decoded

theorem applications_cover (wire : Wire) (p : MachineProfile) {bits : ℕ → ℕ} {A : Run bits}
    (adm : p.Admits bits A) (z : Seed) (r : Fin (bits (seedBits (List.ofFn z)).length) → Bool) :
    let seed := List.ofFn z
    let out := A (seedBits seed) r
    (∀ v, (wire.claim seed).decode out=some v → v.1 ∈ applications wire p) ∧
    (∀ v, (wire.statement seed).decode out=some v → v.1 ∈ applications wire p) ∧
    (∀ v, (wire.collision seed).decode out=some v → v.1 ∈ applications wire p) ∧
    (∀ v, (wire.solution seed).decode out=some v → v.1 ∈ applications wire p) := by
  classical
  simp only [applications,mem_union]
  refine ⟨?_,?_,?_,?_⟩ <;> intro v ok
  · exact Or.inl (Or.inl (Or.inl (in_range adm (fun z => wire.claim (List.ofFn z)) (fun _ => Sigma.fst) z r ok)))
  · exact Or.inl (Or.inl (Or.inr (in_range adm (fun z => wire.statement (List.ofFn z)) (fun _ => Sigma.fst) z r ok)))
  · exact Or.inl (Or.inr (in_range adm (fun z => wire.collision (List.ofFn z)) (fun _ => Sigma.fst) z r ok))
  · exact Or.inr (in_range adm (fun z => wire.solution (List.ofFn z)) (fun _ => Sigma.fst) z r ok)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.OutputSupport
