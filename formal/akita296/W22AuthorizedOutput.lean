import W22AuthorizedBlock

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Automatic.Authorized

open Exec Memory Memory.Joint Protocols.Memory
open Fresh24.Transaction (Endpoints Root)

variable (c : Fin 3)

structure Output (c : Fin 3) where
  final : Fin (shape c).width → F
  ram : Fin (shape c).geometry.ramSize → Fin (2^32)

abbrev Outputs := ∀ c, Output c

def endpoints (o : Outputs) : Endpoints :=
  ⟨start, fun i => List.ofFn (o i).final⟩

def digestAt (ram : List ℕ) (app : List F) : Root :=
  let xs := root (shape c).geometry.bOps (shape c).inputs ((image c).map UInt32.toNat) ram app
  fun i => xs.getD i.val 0

def startRoot : Root :=
  digestAt c (List.replicate (shape c).geometry.ramSize 0) (start c)

def finishRoot (o : Output c) : Root :=
  digestAt c (List.ofFn fun i => (o.ram i).val) (List.ofFn o.final)

theorem memory_words :
    List.ofFn (Unified.image (shape c).geometry (memory c)) =
      (image c).map UInt32.toNat ++ List.replicate (shape c).geometry.ramSize 0 := by
  refine (List.ofFn_add (n := (shape c).geometry.romSize) (m := (shape c).geometry.ramSize)
    (f := Unified.image (shape c).geometry (memory c))).trans ?_
  apply congrArg₂ List.append (input_image c)
  rw [← List.ofFn_const]
  apply congrArg List.ofFn
  funext i
  change ((memory c).memory ((shape c).geometry.romSize + i.val)).value = 0
  rw [initial_ram c _ (Nat.le_add_right ..)]

theorem terminal_words (o : Output c) :
    List.ofFn (fun i => (Fin.append (rom c) o.ram i).val) =
      (image c).map UInt32.toNat ++ List.ofFn fun i => (o.ram i).val := by
  rw [List.ofFn_add (n := (shape c).geometry.romSize) (m := (shape c).geometry.ramSize)]
  apply congrArg₂ List.append
  · have first : (fun j : Fin (shape c).geometry.romSize =>
        (Fin.append (rom c) o.ram (Fin.castLE (Nat.le_add_right ..) j)).val) =
        (fun j => (rom c j).val) := by
      funext j
      exact congrArg Fin.val (Fin.append_left (rom c) o.ram j)
    rw [first]
    exact input_image c
  · exact congrArg List.ofFn (funext fun i => congrArg Fin.val (Fin.append_right _ _ i))

theorem start_root :
    boundary (shape c).geometry (shape c).inputs
      (initial c, Unified.image (shape c).geometry (memory c)) = startRoot c := by
  have length : ((image c).map UInt32.toNat).length = (shape c).geometry.romSize := by
    rw [List.length_map, image_width]
  simp only [boundary, memory_words, initial_words, List.take_left' length,
    List.drop_left' length, startRoot, digestAt]

theorem finish_root (o : Output c) :
    boundary (shape c).geometry (shape c).inputs
      (o.final, fun i => (Fin.append (rom c) o.ram i).val) = finishRoot c o := by
  have length : ((image c).map UInt32.toNat).length = (shape c).geometry.romSize := by
    rw [List.length_map, image_width]
  have h : List.ofFn (fun i : Fin (shape c).geometry.cells => (Fin.append (rom c) o.ram i).val) =
      (image c).map UInt32.toNat ++ List.ofFn fun i => (o.ram i).val := terminal_words c o
  simp only [boundary, h, List.take_left' length, List.drop_left' length, finishRoot, digestAt]

def asRun (d : Certificate c) (o : Output c) : d.run.Output := ⟨o.final, o.ram⟩

theorem boundaries (d : Certificate c) (o : Output c) :
    let st := d.run.statement 1 (asRun c d o)
    st.start = startRoot c ∧ st.finish = finishRoot c o :=
  ⟨start_root c, finish_root c o⟩

end ProtogaLattice.Akita.Automatic.Authorized

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.memory_words
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.terminal_words
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.start_root
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.finish_root
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.boundaries
