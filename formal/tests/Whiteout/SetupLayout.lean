import tests.Whiteout.BindingPrefix
import ProtogaLattice.Implementation.Compression.Akita.Recursive.Packing
import ProtogaLattice.Implementation.Compression.Akita.Setup.Page

/-! # The three registered single-group Whiteout folds -/

namespace Whiteout.SetupLayout
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingMasked `Whiteout.BindingMasked
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open AkitaRecursiveGroups

private structure Shape where
  ringBits : ℕ
  tailBits : ℕ
  positionBits : ℕ
  blocks : ℕ
  rank : ℕ
  slices : ℕ
  depth : ℕ
  witness : AkitaStageTwoPacking.Gadget

-- adapter/src/support/dense-2-256.json, root and first two recursive groups.
private def shape : Fin 3 → Shape :=
  ![⟨10,7,6,64,1,4,6,⟨8,8⟩⟩,⟨10,7,8,20,1,2,4,⟨1,3⟩⟩,⟨7,6,9,26,7,1,5,⟨1,3⟩⟩]

private def dim (g : Shape) := 2^g.ringBits
private def subring (g : Shape) := 2^g.tailBits
private def positions (g : Shape) := 2^g.positionBits
private def width (g : Shape) := positions g * g.witness.depth
private def group (g : Shape) : Group :=
  ⟨if g.tailBits = 7 then .plain128 else .packing64,g.blocks,dim g⟩

-- akita-params/src/witness.rs, WitnessUnitLayout and WitnessRandomnessLayout.
private def eStart (g : Shape) := width g * g.depth * dim g
private def eCols (g : Shape) := g.blocks * 22 * (2 * subring g / 128)
private def tStart (g : Shape) := eStart g + eCols g * 128
private def tCols (g : Shape) := g.blocks * g.rank * 22 * (dim g / 128)
private def qStart (g : Shape) := tStart g + tCols g * 128
private def innerQ (g : Shape) := qStart g + 22 * (2 * subring g)
private def outerQ (g : Shape) := innerQ g + g.rank * 22 * dim g
private def mapStart (g : Shape) := outerQ g + (g.slices + 1)*22*128
private def mapEnd (g : Shape) := mapStart g + (g.slices + 1)*64*128
private def topStart (g : Shape) := mapEnd g + 2*22*64
private def topEnd (g : Shape) := topStart g + 2*64*64
private def blindB (g : Shape) := topEnd g + 2*22*32
private def blindD (g : Shape) := blindB g + g.slices*23*128
private def live (g : Shape) := blindD g + 23*128
private def bWidth (g : Shape) := tCols g / g.slices

private def bRow (g : Shape) := 1 + g.rank
private def dRow (g : Shape) := bRow g + g.slices
private def firstMap (g : Shape) := dRow g + 1
private def scalar (g : Shape) := firstMap g + 4
private def mask (g : Shape) : AkitaBinaryWeight.Support := ⟨mapStart g,mapEnd g,topStart g,topEnd g⟩

private def compressors (g : Shape) : List AkitaCompressionLinear.Row :=
  let j := firstMap g
  [⟨j,mapStart g,mapEnd g,6,⟨bRow g,g.slices,128⟩⟩,
   ⟨j+1,mapStart g+g.slices*64*128,mapEnd g+22*64,6,⟨dRow g,1,128⟩⟩,
   ⟨j+2,topStart g,topEnd g,5,⟨j,1,64⟩⟩,
   ⟨j+3,topStart g+4096,topEnd g+22*32,5,⟨j+1,1,64⟩⟩]

private theorem compression_width (g : Shape) (r : AkitaCompressionLinear.Row)
    (hr : r ∈ compressors g) : r.ringBits ≤ 6 := by
  simp only [compressors,List.mem_cons,List.not_mem_nil,or_false] at hr
  rcases hr with rfl|rfl|rfl|rfl <;> simp

private def arity : Fin 3 → ℕ := ![23,21,20]
private def priorArity : Fin 3 → ℕ := ![22,23,21]

private theorem geometry (i : Fin 3) :
    let g := shape i
    (live g,scalar g,(group g).messageBytes g.blocks) =
      ![(5058304,11,1032),(1694208,9,328),(976256,14,416)] i ∧
    live g ≤ 2^arity i ∧ dim g % 128 = 0 ∧
    bWidth g * g.slices = tCols g ∧
    g.rank * width g * dim g ≤ 1639680 ∧
    (bWidth g + 23)*128 ≤ 1639680 ∧ (eCols g+23)*128 ≤ 1639680 ∧
    g.ringBits ≤ arity i ∧ g.tailBits ≤ g.ringBits ∧
    mapStart g ≤ mapEnd g ∧ topStart g ≤ topEnd g := by
  fin_cases i <;> decide

private def supports (g : Shape) (bytes : Bytes) : Option AkitaRecursiveFold.Drawn := do
  let d := group g
  guard (bytes.length = d.messageBytes d.count)
  let s ← AkitaSetupPage.collect (Vector.ofFn fun i : Fin d.count =>
    candidate d.shell (codeAt d.shell.width bytes.toArray i.val))
  return ⟨d,s⟩

private def Decoded (g : Shape) (bytes : Bytes) (d : AkitaRecursiveFold.Drawn) :=
  let f := group g
  bytes.length = f.messageBytes f.count ∧
    ∃ s : Vector Support f.count, (∀ i : Fin f.count,
      candidate f.shell (codeAt f.shell.width bytes.toArray i.val) = some s[i]) ∧
      d = ⟨f,s⟩

private theorem supports_iff {g : Shape} {bytes : Bytes} {d : AkitaRecursiveFold.Drawn} :
    supports g bytes = some d ↔ Decoded g bytes d := by
  unfold supports Decoded
  by_cases h : bytes.length = (group g).messageBytes (group g).count
  · simp only [guard,h,ite_true,Option.bind_eq_bind,pure,Option.bind_some,
      Option.bind_eq_some_iff,AkitaSetupPage.collect_iff,Fin.getElem_fin,Vector.getElem_ofFn,
      Option.some.injEq,true_and,eq_comm (a := d)]
  · simp [guard,h]

private theorem shells (i : Fin 3) :
    let f := group (shape i)
    f.shell.pool f.count = some f.count ∧ f.shell.policy = none ∧
    f.shell.width * f.count + ![0,44,0] i = 8 * f.messageBytes f.count ∧
    f.ambientDimension / f.shell.dimension = ![8,8,2] i := by
  fin_cases i <;> decide

end Whiteout.SetupLayout
