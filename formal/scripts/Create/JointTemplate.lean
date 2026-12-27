import scripts.Create.JointRouting
import scripts.Create.JointProgram
import ProtogaLattice.Implementation.Nebula.Circuit.JointDigest

namespace CreateHistory.JointCircuit
open ProtogaLattice.Exec Circuit Memory

abbrev Transition := JointProgram.Mode

structure Layout where
  mode : Transition
  rom : ℕ
  ram : ℕ
  slots : ℕ
  width : ℕ
  inputs : ℕ
  bits : ℕ

namespace Layout

def stampWidth (l : Layout) : ℕ := l.slots.log2 + 1

def addressWidth (l : Layout) : ℕ := max l.rom.log2 l.ram.log2

def slotWidth (l : Layout) : ℕ := 3 + l.addressWidth + 64 + 2 * l.stampWidth

def bitInputs (l : Layout) : ℕ := l.ram * (64 + l.stampWidth) + l.slots * l.slotWidth

def stateCol (l : Layout) : ℕ := 9 + l.bitInputs

def auxCol (l : Layout) : ℕ := l.stateCol + l.width

def switchCol (l : Layout) : ℕ := l.auxCol + l.inputs

def stride (l : Layout) : F := natWord (2^(32 + l.stampWidth))

end Layout

structure Fragment where
  gates : Array Gate
  output : Array Linear

structure Image (α : Type) where
  header : Array α
  sources : Array α

def concrete (l : Layout) (rom : Vector ℕ l.rom) : Image Linear :=
  let root := Joint.digest JointProgram.Domain.rom.tag (rom.toArray.toList.map natWord)
  let header := #[l.rom, l.ram, l.slots, l.width, l.inputs].map fun n =>
    Lin.ofConst (natWord n)
  let sources := Array.ofFn fun i : Fin l.rom =>
    Lin.ofConst (natWord rom[i]) + Lin.ofConst (natWord i.val * l.stride)
  ⟨header ++ root.toArray.map Lin.ofConst, sources⟩

inductive Term (n : ℕ) where
  | word (i : Fin n)
  | limb (i : Fin 4)
  | literal (x : F)
  | add (x y : Term n)

def prepare (l : Layout) : Image (Term l.rom) :=
  let widths := #[l.rom, l.ram, l.slots, l.width, l.inputs].map fun n =>
    Term.literal (n := l.rom) (natWord n)
  ⟨widths ++ Array.ofFn Term.limb, Array.ofFn fun i =>
    .add (.word i) (.literal (natWord i.val * l.stride))⟩

namespace Term

variable {n : ℕ}

def fill (rom : Vector ℕ n) (root : List F) : Term n → Linear
  | .word i => Lin.ofConst (natWord rom[i])
  | .limb i => Lin.ofConst (root.getD i.val 0)
  | .literal x => Lin.ofConst x
  | .add x y => fill rom root x + fill rom root y

def eval (rom : Vector ℕ n) (root : List F) : Term n → F
  | .word i => natWord rom[i]
  | .limb i => root.getD i.val 0
  | .literal x => x
  | .add x y => eval rom root x + eval rom root y

theorem fill_eval (rom : Vector ℕ n) (root : List F) (t : Term n) (env : Env fieldModulus) :
    (t.fill rom root).eval env = t.eval rom root := by
  induction t <;> simp_all [fill, eval, Lin.eval_ofConst, Lin.eval_add]

end Term

def specialize {n : ℕ} (t : Image (Term n)) (rom : Vector ℕ n) : Image Linear :=
  let root := Joint.digest JointProgram.Domain.rom.tag (rom.toArray.toList.map natWord)
  let subst := Term.fill rom root
  ⟨t.header.map subst, t.sources.map subst⟩

private theorem limbs (n : ℕ) (rom : Vector ℕ n) (root : List F) (h : root.length = 4) :
    (Array.ofFn (Term.limb (n := n))).map (Term.fill rom root) = root.toArray.map Lin.ofConst := by
  apply Array.ext
  · simp [h]
  intro i hi _
  have hi' : i < root.length := by simpa [h] using hi
  simp [Term.fill, List.getElem?_eq_getElem hi']

theorem specialize_eq (l : Layout) (rom : Vector ℕ l.rom) :
    specialize (prepare l) rom = concrete l rom := by
  simp only [specialize, prepare, concrete, Array.map_append, limbs _ _ _ (Joint.digest_length _ _),
    Array.map_map, Function.comp_def, Array.map_ofFn, Term.fill]

end CreateHistory.JointCircuit
