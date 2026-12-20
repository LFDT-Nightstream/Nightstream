import ProtogaLattice.Proofs.Compression.Akita.Registered.Radius

/-!
# Registered Module-SIS instances across the six Akita key30 schedules

The dominance order `Instance.Below` and `Covered` follow SuperNeo PR #296
(`5fd5f2ae`, `Spec/Compression/Akita/Instance.lean`), specialized to the 75 distinct
commitment parameter tuples in `crates/protogalattice/artifacts/key30_v{27,28,29,30}.aks`.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaKey30Instances

structure Instance where
  degree : Nat
  rows : Nat
  cols : Nat
  euclidean : Bool
  bound : Nat
  deriving DecidableEq, Repr

/-- `I` is dominated by `J` when both share the ring degree, module rank, and norm route,
with `I` no wider and no looser than `J`. This order compares parameters only. -/
def Instance.Below (I J : Instance) : Prop :=
  I.degree = J.degree ∧ I.rows = J.rows ∧ I.euclidean = J.euclidean ∧
    I.cols ≤ J.cols ∧ I.bound ≤ J.bound

instance (I J : Instance) : Decidable (I.Below J) :=
  inferInstanceAs (Decidable (I.degree = J.degree ∧ I.rows = J.rows ∧
    I.euclidean = J.euclidean ∧ I.cols ≤ J.cols ∧ I.bound ≤ J.bound))

theorem Instance.Below.refl (I : Instance) : I.Below I :=
  ⟨rfl, rfl, rfl, Nat.le_refl _, Nat.le_refl _⟩

theorem Instance.Below.trans {I J K : Instance} (h1 : I.Below J) (h2 : J.Below K) : I.Below K :=
  ⟨h1.1.trans h2.1, h1.2.1.trans h2.2.1, h1.2.2.1.trans h2.2.2.1,
    Nat.le_trans h1.2.2.2.1 h2.2.2.2.1, Nat.le_trans h1.2.2.2.2 h2.2.2.2.2⟩

/-- Every instance in `views` is dominated by some instance in `frontier`. -/
def Covered (frontier views : List Instance) : Prop :=
  ∀ v ∈ views, ∃ I ∈ frontier, v.Below I

instance (frontier views : List Instance) : Decidable (Covered frontier views) :=
  inferInstanceAs (Decidable (∀ v ∈ views, ∃ I ∈ frontier, v.Below I))

def allInstances : List Instance := [
  ⟨64, 2, 77, false, 63⟩,
  ⟨64, 2, 182, false, 31⟩,
  ⟨64, 2, 1456, false, 31⟩,
  ⟨64, 3, 616, false, 63⟩,
  ⟨64, 8, 256, true, 70368744177664⟩,
  ⟨64, 8, 512, true, 35184372088832⟩,
  ⟨64, 8, 512, true, 70368744177664⟩,
  ⟨128, 1, 104, false, 31⟩,
  ⟨128, 1, 195, false, 31⟩,
  ⟨128, 1, 260, false, 31⟩,
  ⟨128, 1, 368, false, 15⟩,
  ⟨128, 1, 384, false, 15⟩,
  ⟨128, 1, 416, false, 15⟩,
  ⟨128, 1, 416, false, 31⟩,
  ⟨128, 1, 688, false, 15⟩,
  ⟨128, 1, 704, false, 15⟩,
  ⟨128, 1, 780, false, 31⟩,
  ⟨128, 1, 928, false, 15⟩,
  ⟨128, 1, 976, false, 15⟩,
  ⟨128, 1, 1040, false, 31⟩,
  ⟨128, 1, 1628, false, 7⟩,
  ⟨128, 1, 1650, false, 7⟩,
  ⟨128, 1, 1664, false, 15⟩,
  ⟨128, 1, 1840, false, 15⟩,
  ⟨128, 1, 1920, false, 15⟩,
  ⟨128, 1, 4128, false, 15⟩,
  ⟨128, 1, 4224, false, 15⟩,
  ⟨128, 1, 4880, false, 15⟩,
  ⟨128, 1, 5568, false, 15⟩,
  ⟨128, 1, 9768, false, 7⟩,
  ⟨128, 1, 9900, false, 7⟩,
  ⟨128, 1, 11264, false, 7⟩,
  ⟨128, 1, 22528, false, 7⟩,
  ⟨128, 4, 256, false, 126852⟩,
  ⟨128, 4, 512, false, 126852⟩,
  ⟨128, 4, 512, true, 17592186044416⟩,
  ⟨128, 4, 1024, true, 8796093022208⟩,
  ⟨128, 5, 512, false, 507780⟩,
  ⟨128, 5, 512, false, 835380⟩,
  ⟨128, 5, 2048, false, 507780⟩,
  ⟨128, 6, 2048, false, 835380⟩,
  ⟨256, 1, 4416, false, 15⟩,
  ⟨256, 1, 4720, false, 15⟩,
  ⟨256, 1, 5016, false, 7⟩,
  ⟨256, 1, 5368, false, 7⟩,
  ⟨256, 1, 5376, false, 15⟩,
  ⟨256, 1, 5632, false, 7⟩,
  ⟨256, 1, 5840, false, 15⟩,
  ⟨256, 1, 6416, false, 15⟩,
  ⟨256, 1, 6720, false, 15⟩,
  ⟨256, 1, 7008, false, 15⟩,
  ⟨256, 1, 7616, false, 15⟩,
  ⟨256, 1, 7788, false, 7⟩,
  ⟨256, 1, 8184, false, 7⟩,
  ⟨256, 1, 8192, false, 15⟩,
  ⟨256, 1, 16896, false, 7⟩,
  ⟨256, 1, 22528, false, 7⟩,
  ⟨256, 1, 28160, false, 7⟩,
  ⟨256, 1, 33792, false, 7⟩,
  ⟨256, 1, 45056, false, 7⟩,
  ⟨256, 3, 2048, false, 507780⟩,
  ⟨256, 4, 2048, false, 8126340⟩,
  ⟨256, 5, 6144, false, 260046724⟩,
  ⟨512, 2, 1024, false, 8126340⟩,
  ⟨512, 2, 2048, false, 507780⟩,
  ⟨512, 2, 2048, false, 8126340⟩,
  ⟨512, 3, 5120, false, 2080374660⟩,
  ⟨512, 3, 10240, false, 2080374660⟩,
  ⟨1024, 1, 768, false, 24117156⟩,
  ⟨1024, 1, 2048, false, 376740⟩,
  ⟨2048, 1, 512, false, 16642998148⟩,
  ⟨2048, 1, 1024, false, 16642998148⟩,
  ⟨2048, 1, 1024, false, 27380416308⟩,
  ⟨2048, 1, 2048, false, 16642998148⟩,
  ⟨2048, 1, 4096, false, 16642998148⟩
]

def paretoInstances : List Instance := [
  ⟨64, 2, 77, false, 63⟩,
  ⟨64, 2, 1456, false, 31⟩,
  ⟨64, 3, 616, false, 63⟩,
  ⟨64, 8, 512, true, 70368744177664⟩,
  ⟨128, 1, 1040, false, 31⟩,
  ⟨128, 1, 5568, false, 15⟩,
  ⟨128, 1, 22528, false, 7⟩,
  ⟨128, 4, 512, false, 126852⟩,
  ⟨128, 4, 512, true, 17592186044416⟩,
  ⟨128, 4, 1024, true, 8796093022208⟩,
  ⟨128, 5, 512, false, 835380⟩,
  ⟨128, 5, 2048, false, 507780⟩,
  ⟨128, 6, 2048, false, 835380⟩,
  ⟨256, 1, 8192, false, 15⟩,
  ⟨256, 1, 45056, false, 7⟩,
  ⟨256, 3, 2048, false, 507780⟩,
  ⟨256, 4, 2048, false, 8126340⟩,
  ⟨256, 5, 6144, false, 260046724⟩,
  ⟨512, 2, 2048, false, 8126340⟩,
  ⟨512, 3, 10240, false, 2080374660⟩,
  ⟨1024, 1, 768, false, 24117156⟩,
  ⟨1024, 1, 2048, false, 376740⟩,
  ⟨2048, 1, 1024, false, 27380416308⟩,
  ⟨2048, 1, 4096, false, 16642998148⟩
]

def terminalInstance : Instance := ⟨64, 8, 256, true, AkitaRegisteredRadius.collisionLimit⟩
def terminalPareto : Instance := ⟨64, 8, 512, true, 70368744177664⟩

theorem all_nodup : allInstances.Nodup := by decide

theorem pareto_subset : ∀ I ∈ paretoInstances, I ∈ allInstances := by decide

theorem pareto_pairwise : List.Pairwise (fun I J => ¬ I.Below J ∧ ¬ J.Below I) paretoInstances := by decide

theorem pareto_covers_all : Covered paretoInstances allInstances := by decide

theorem terminal_covered :
    terminalInstance ∈ allInstances ∧
    (⟨64, 8, 256, true, 61877599001600⟩ : Instance).Below terminalInstance ∧
    (⟨64, 8, 256, true, 9668374844⟩ : Instance).Below terminalInstance ∧
    terminalInstance.Below terminalPareto ∧
    terminalPareto ∈ paretoInstances := by decide

/-- Catalog of the 75 distinct Akita key30 commitment parameter tuples and their
24 Pareto-dominating Module-SIS instances across all six registered rows. -/
theorem key30_instances :
    allInstances.length = 75 ∧ paretoInstances.length = 24 ∧ allInstances.Nodup ∧
    (∀ I ∈ paretoInstances, I ∈ allInstances) ∧
    List.Pairwise (fun I J => ¬ I.Below J ∧ ¬ J.Below I) paretoInstances ∧
    Covered paretoInstances allInstances ∧
    (⟨64, 8, 256, true, 61877599001600⟩ : Instance).Below terminalPareto ∧
    terminalPareto ∈ paretoInstances :=
  ⟨rfl, rfl, all_nodup, pareto_subset, pareto_pairwise, pareto_covers_all,
    terminal_covered.2.1.trans terminal_covered.2.2.2.1, terminal_covered.2.2.2.2⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaKey30Instances
