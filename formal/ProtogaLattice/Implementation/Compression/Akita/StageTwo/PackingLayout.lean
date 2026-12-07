import ProtogaLattice.Implementation.Compression.Akita.StageTwo.Packing

/-!
# Registered key30 Stage 2 packing layouts

The physical bases come from Akita d50f700 `WitnessLayout::new` on
`key30_v{27,28,29,30}.aks`. Each root group has one unit starting at block zero.
The opening and quotient depths are 22 in radix eight, with two 128-coefficient
planes per physical digit ring. The Z digit bases come from the group profile.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoPacking

open CompressedArgument CompressedProfile

structure Addresses where
  eStart : ℕ
  zStart : ℕ
  quotientStart : ℕ
  consistencyRow : ℕ
  foldDepth : ℕ

def addresses : List ((ℕ × ℕ) × (Fin 3 → Addresses)) :=
  [((26,27), ![⟨103809024,28311552,152219648,8,9⟩,
               ⟨139198464,129761280,152292864,14,9⟩,⟨11010048,0,152174592,0,7⟩]),
   ((27,28), ![⟨116654080,41156608,174518784,8,9⟩,
               ⟨161480704,142606336,174592000,14,9⟩,⟨20971520,0,174456832,0,8⟩]),
   ((28,29), ![⟨163971072,88473600,234811904,4,9⟩,
               ⟨208797696,189923328,234885120,10,9⟩,⟨75497472,0,234749952,0,9⟩]),
   ((29,29), ![⟨163971072,88473600,253686272,4,9⟩,
               ⟨227672064,189923328,253759488,10,9⟩,⟨75497472,0,253624320,0,9⟩]),
   ((29,30), ![⟨157810688,82313216,247525888,8,9⟩,
               ⟨221511680,183762944,247599104,14,9⟩,⟨41943040,0,247463936,0,8⟩]),
   ((30,30), ![⟨157810688,82313216,285274624,8,9⟩,
               ⟨259260416,183762944,285347840,14,9⟩,⟨41943040,0,285212672,0,8⟩])]

def Addresses.layout (a : Addresses) (p : Profile) : GroupLayout :=
  ⟨a.eStart,a.zStart,a.quotientStart,a.consistencyRow,AkitaPackingShapes.shape p,
    ⟨p.innerDigits,p.innerBasisLog⟩,a.foldDepth⟩

def registeredLayout (row : ℕ × ℕ) : Option (Fin 3 → GroupLayout) := do
  let (w,v) ← CompressedProfile.catalog.lookup row
  let a ← addresses.lookup row
  return fun group => (a group).layout (![key30,w,v] group)

theorem registered_rows : addresses.map Prod.fst = CompressedSchedule.rows := rfl

def GroupLayout.Aligned (g : GroupLayout) : Prop :=
  g.eStart % g.subring = 0 ∧ g.quotientStart % g.subring = 0 ∧
    g.zStart % (g.stride * g.subring) = 0

instance (g : GroupLayout) : Decidable g.Aligned := by unfold GroupLayout.Aligned; infer_instance

theorem registered_alignment (row : ℕ × ℕ) (layouts : Fin 3 → GroupLayout)
    (selected : registeredLayout row = some layouts) : ∀ group, (layouts group).Aligned := by
  cases p : CompressedProfile.catalog.lookup row with
  | none => simp [registeredLayout,p] at selected
  | some ps =>
    cases a : addresses.lookup row with
    | none => simp [registeredLayout,p,a] at selected
    | some data =>
      simp [registeredLayout,p,a] at selected
      subst layouts
      obtain ⟨pre,post,mem,_⟩ := List.lookup_eq_some_iff.mp p
      have inside : (row,ps) ∈ CompressedProfile.catalog := by
        rw [mem]
        exact List.mem_append_right _ (List.mem_cons_self ..)
      have checked : CompressedProfile.catalog.all (fun entry =>
          ((addresses.lookup entry.1).map (fun geom => decide (∀ group : Fin 3,
            ((geom group).layout (![key30,entry.2.1,entry.2.2] group)).Aligned))).getD false) = true := by
        decide
      have ok := (List.all_eq_true.mp checked) (row,ps) inside
      simpa [a] using ok

end ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoPacking
