import ProtogaLattice.Implementation.Compression.Akita.Root.Verifier

/-!
# Public terminal images in the standard Akita root relation

Akita d50f700 `proof/relation.rs::assemble_compressed_relation_rhs` zeroes the ordinary
rows, shared D rows and first-map outputs. Its last four 32-word slices are the inverse,
key, witness and shared opening images, in `OpeningClaimsLayout::root_group_order`.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRelationImages

open CompressedPrefix CompressedProfile AkitaRootVerifier

def ordinary (p : Profile) : ℕ :=
  p.inner.dimension * p.inner.rank + p.outer.dimension * (p.outer.rank * p.geometry.slices) + 256

def zeroCount (w v : Profile) : ℕ := ordinary v + ordinary key30 + ordinary w + 256 + 4*64

structure Images where
  inverse : Fin 32 → Field
  key : Fin 32 → Field
  witness : Fin 32 → Field
  opening : Fin 32 → Field

def images (r : Root) : Images :=
  ⟨r.statement.inverse.rows, r.statement.key.rows, r.statement.witness.rows, r.payload⟩

def Images.rhs (xs : Images) (zeros : ℕ) : List Field :=
  List.replicate zeros 0 ++ (List.ofFn xs.inverse ++
    (List.ofFn xs.key ++ (List.ofFn xs.witness ++ List.ofFn xs.opening)))

theorem Images.length (xs : Images) (zeros : ℕ) : (xs.rhs zeros).length = zeros + 128 := by
  simp [Images.rhs]

theorem Images.rhs_injective (zeros : ℕ) : Function.Injective (fun xs : Images => xs.rhs zeros) := by
  rintro ⟨v,k,w,d⟩ ⟨v',k',w',d'⟩ same
  have tail := (List.append_inj same rfl).2
  obtain ⟨vs,tail⟩ := List.append_inj tail (by simp)
  obtain ⟨ks,tail⟩ := List.append_inj tail (by simp)
  obtain ⟨ws,ds⟩ := List.append_inj tail (by simp)
  cases List.ofFn_injective vs
  cases List.ofFn_injective ks
  cases List.ofFn_injective ws
  cases List.ofFn_injective ds
  rfl

theorem registered_width (row : ℕ × ℕ) (w v : Profile) (registered : catalog.lookup row = some (w,v)) :
    zeroCount w v = (if row = (26,27) then 9216 else 9984) := by
  have all : catalog.all (fun e => zeroCount e.2.1 e.2.2 == if e.1 = (26,27) then 9216 else 9984) = true := by decide
  obtain ⟨pre,post,eq,_⟩ := List.lookup_eq_some_iff.mp registered
  have mem : (row,w,v) ∈ catalog := by rw [eq]; exact List.mem_append_right _ (List.mem_cons_self ..)
  exact beq_iff_eq.mp (List.all_eq_true.mp all (row,w,v) mem)

end ProtogaLattice.Exec.IVC.Lane.AkitaRelationImages
