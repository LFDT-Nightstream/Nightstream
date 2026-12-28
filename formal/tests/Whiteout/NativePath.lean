import tests.Whiteout.NativePacking
import tests.Whiteout.NativeRelation
import tests.Whiteout.NativeRange

/-! # The cut-two chain back to the registered 22-variable query -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

open AkitaStageTwoRelation ProtogaLattice.Exec.IVC.DirectFresh

structure Layer where
  rangeHints : List RangeHint
  fold : Fold
  table : Tables E
  packing : Packing

def rootForm (c : Packet.Claim) : ClaimForm := masked (c.body.wire 358) 358

def widthAt (i : Fin 3) : ℕ := ![23,21,20] i

def Fold.Scheduled (f : Fold) (i : Fin 3) :=
  f.hints.length = widthAt i ∧
  ∀ j (h : j < f.hints.length) k, (f.hints[j].slots k).val =
    (rangeSlot i).val + 1 + 3*j + k.val

variable {n : ℕ} (pre : Prefix) (s : Vec n)

def Layer.RangeScheduled (l : Layer) (i : Fin 3) :=
  l.rangeHints.length = widthAt i ∧ l.rangeHints.map RangeHint.r = l.fold.firstPoint ∧
  ∀ j (h : j < l.rangeHints.length) k, (l.rangeHints[j].slots k).val =
    (rangeSlot i).val - 4 * widthAt i + 4*j + k.val

structure Link (l : Layer) (i : Fin 3) (src : ClaimForm) (point : List E)
    (source : ℕ → E) : Prop where
  firstSchedule : l.RangeScheduled i
  firstLowering : (pre.level i).rangeClaim = rangeOutput l.rangeHints
  schedule : l.fold.Scheduled i
  lowering : l.fold.Lowered (pre.level i) i src
  weights : l.fold.Weights (pre.level i) l.table
  packing : l.packing.Valid l.fold l.table point source
  outside : l.fold.Avoids (pre.level i) i src s l.table

theorem Link.back {l : Layer} {i : Fin 3} {src : ClaimForm} {point : List E} {source : ℕ → E}
    (link : Link pre s l i src point source) (ok : (pre.level i).Holds i s)
    (child : value s ((pre.level i).w i) = mle l.fold.point l.table.witness) :
    src.decode s = mle point source :=
  l.fold.reverse _ _ _ link.lowering ok link.weights link.outside
    (l.packing.total _ _ _ _ link.packing) child

def Layer.source (l : Layer) (j : ℕ) : ZMod Q :=
  if j < 2^22 then
    Fq2.coordEquiv (l.packing.read l.fold.firstPoint.length l.table.witness j) 0
  else 0

theorem Layer.source_zero (l : Layer) (i : ℕ) (h : 2^22 ≤ i) : l.source i = 0 := by
  rw [source,ite_eq_right (Nat.not_lt.mpr h)]

structure Path (c : Packet.Claim) where
  root : Layer
  one : Layer
  two : Layer
  auxiliary : ∀ i, (pre.level i).squareMasked = c.body.payload.maskedAuxiliary i
  first : Link pre s root 0 (rootForm c) (List.ofFn c.trace.rho) (RegisteredLanes.embedTable root.source)
  second : Link pre s one 1 ((pre.level 0).wForm 0) root.fold.point root.table.witness
  third : Link pre s two 2 ((pre.level 1).wForm 1) one.fold.point one.table.witness
  point : two.fold.point = pre.point
  cut : two.table.witness = cutTable s

theorem Path.opening {c : Packet.Claim} (path : Path pre s c)
    (decoded : Decoded c.rows pre s) :
    c.body.wire 358 - pads appPads s 358 =
      mle (List.ofFn c.trace.rho) (RegisteredLanes.embedTable path.root.source) := by
  have last := path.third.back pre s (decoded.stages 2)
    (by rw [path.point,path.cut]; exact decoded.cut)
  rw [Stage.decode_w] at last
  have middle := path.second.back pre s (decoded.stages 1) last
  rw [Stage.decode_w] at middle
  have first := path.first.back pre s (decoded.stages 0) middle
  rw [rootForm,masked_decode] at first
  exact first

end
end Whiteout.Native
