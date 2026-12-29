import Wide
namespace Sweep
open ProtogaLattice.Compression.Akita.AjtaiSetupV1
set_option autoImplicit false
set_option maxHeartbeats 3300000
set_option maxRecDepth 4096
structure WState where
  a00 : Wide
  a10 : Wide
  a20 : Wide
  a30 : Wide
  a40 : Wide
  a01 : Wide
  a11 : Wide
  a21 : Wide
  a31 : Wide
  a41 : Wide
  a02 : Wide
  a12 : Wide
  a22 : Wide
  a32 : Wide
  a42 : Wide
  a03 : Wide
  a13 : Wide
  a23 : Wide
  a33 : Wide
  a43 : Wide
  a04 : Wide
  a14 : Wide
  a24 : Wide
  a34 : Wide
  a44 : Wide
def wround (s : WState) (roundConstant : Wide) : WState :=
  let c0 := s.a00 ^^^ s.a01 ^^^ s.a02 ^^^ s.a03 ^^^ s.a04
  let c1 := s.a10 ^^^ s.a11 ^^^ s.a12 ^^^ s.a13 ^^^ s.a14
  let c2 := s.a20 ^^^ s.a21 ^^^ s.a22 ^^^ s.a23 ^^^ s.a24
  let c3 := s.a30 ^^^ s.a31 ^^^ s.a32 ^^^ s.a33 ^^^ s.a34
  let c4 := s.a40 ^^^ s.a41 ^^^ s.a42 ^^^ s.a43 ^^^ s.a44
  let d0 := c4 ^^^ packedRot c1 1
  let d1 := c0 ^^^ packedRot c2 1
  let d2 := c1 ^^^ packedRot c3 1
  let d3 := c2 ^^^ packedRot c4 1
  let d4 := c3 ^^^ packedRot c0 1
  let b00 := packedRot (s.a00 ^^^ d0) 0
  let b10 := packedRot (s.a11 ^^^ d1) 44
  let b20 := packedRot (s.a22 ^^^ d2) 43
  let b30 := packedRot (s.a33 ^^^ d3) 21
  let b40 := packedRot (s.a44 ^^^ d4) 14
  let b01 := packedRot (s.a30 ^^^ d3) 28
  let b11 := packedRot (s.a41 ^^^ d4) 20
  let b21 := packedRot (s.a02 ^^^ d0) 3
  let b31 := packedRot (s.a13 ^^^ d1) 45
  let b41 := packedRot (s.a24 ^^^ d2) 61
  let b02 := packedRot (s.a10 ^^^ d1) 1
  let b12 := packedRot (s.a21 ^^^ d2) 6
  let b22 := packedRot (s.a32 ^^^ d3) 25
  let b32 := packedRot (s.a43 ^^^ d4) 8
  let b42 := packedRot (s.a04 ^^^ d0) 18
  let b03 := packedRot (s.a40 ^^^ d4) 27
  let b13 := packedRot (s.a01 ^^^ d0) 36
  let b23 := packedRot (s.a12 ^^^ d1) 10
  let b33 := packedRot (s.a23 ^^^ d2) 15
  let b43 := packedRot (s.a34 ^^^ d3) 56
  let b04 := packedRot (s.a20 ^^^ d2) 62
  let b14 := packedRot (s.a31 ^^^ d3) 55
  let b24 := packedRot (s.a42 ^^^ d4) 39
  let b34 := packedRot (s.a03 ^^^ d0) 41
  let b44 := packedRot (s.a14 ^^^ d1) 2
  { a00 := b00 ^^^ (~~~b10 &&& b20) ^^^ roundConstant,
    a10 := b10 ^^^ (~~~b20 &&& b30),
    a20 := b20 ^^^ (~~~b30 &&& b40),
    a30 := b30 ^^^ (~~~b40 &&& b00),
    a40 := b40 ^^^ (~~~b00 &&& b10),
    a01 := b01 ^^^ (~~~b11 &&& b21),
    a11 := b11 ^^^ (~~~b21 &&& b31),
    a21 := b21 ^^^ (~~~b31 &&& b41),
    a31 := b31 ^^^ (~~~b41 &&& b01),
    a41 := b41 ^^^ (~~~b01 &&& b11),
    a02 := b02 ^^^ (~~~b12 &&& b22),
    a12 := b12 ^^^ (~~~b22 &&& b32),
    a22 := b22 ^^^ (~~~b32 &&& b42),
    a32 := b32 ^^^ (~~~b42 &&& b02),
    a42 := b42 ^^^ (~~~b02 &&& b12),
    a03 := b03 ^^^ (~~~b13 &&& b23),
    a13 := b13 ^^^ (~~~b23 &&& b33),
    a23 := b23 ^^^ (~~~b33 &&& b43),
    a33 := b33 ^^^ (~~~b43 &&& b03),
    a43 := b43 ^^^ (~~~b03 &&& b13),
    a04 := b04 ^^^ (~~~b14 &&& b24),
    a14 := b14 ^^^ (~~~b24 &&& b34),
    a24 := b24 ^^^ (~~~b34 &&& b44),
    a34 := b34 ^^^ (~~~b44 &&& b04),
    a44 := b44 ^^^ (~~~b04 &&& b14) }
structure Good (p : Fin 256) (s : WState) (t : Shake128.State) : Prop where
  a00 : Rep p s.a00 t.a00
  a10 : Rep p s.a10 t.a10
  a20 : Rep p s.a20 t.a20
  a30 : Rep p s.a30 t.a30
  a40 : Rep p s.a40 t.a40
  a01 : Rep p s.a01 t.a01
  a11 : Rep p s.a11 t.a11
  a21 : Rep p s.a21 t.a21
  a31 : Rep p s.a31 t.a31
  a41 : Rep p s.a41 t.a41
  a02 : Rep p s.a02 t.a02
  a12 : Rep p s.a12 t.a12
  a22 : Rep p s.a22 t.a22
  a32 : Rep p s.a32 t.a32
  a42 : Rep p s.a42 t.a42
  a03 : Rep p s.a03 t.a03
  a13 : Rep p s.a13 t.a13
  a23 : Rep p s.a23 t.a23
  a33 : Rep p s.a33 t.a33
  a43 : Rep p s.a43 t.a43
  a04 : Rep p s.a04 t.a04
  a14 : Rep p s.a14 t.a14
  a24 : Rep p s.a24 t.a24
  a34 : Rep p s.a34 t.a34
  a44 : Rep p s.a44 t.a44
attribute [local irreducible] Rep
theorem round_ok {p : Fin 256} {s : WState} {t : Shake128.State} (h : Good p s t) {a : Wide} {b : UInt64} (hr : Rep p a b) : Good p (wround s a) (Shake128.round t b) := by
  have c0 := (rxor (rxor (rxor (rxor h.a00 h.a01) h.a02) h.a03) h.a04)
  have c1 := (rxor (rxor (rxor (rxor h.a10 h.a11) h.a12) h.a13) h.a14)
  have c2 := (rxor (rxor (rxor (rxor h.a20 h.a21) h.a22) h.a23) h.a24)
  have c3 := (rxor (rxor (rxor (rxor h.a30 h.a31) h.a32) h.a33) h.a34)
  have c4 := (rxor (rxor (rxor (rxor h.a40 h.a41) h.a42) h.a43) h.a44)
  have d0 := rxor c4 (rrot 1 (by decide) c1)
  have d1 := rxor c0 (rrot 1 (by decide) c2)
  have d2 := rxor c1 (rrot 1 (by decide) c3)
  have d3 := rxor c2 (rrot 1 (by decide) c4)
  have d4 := rxor c3 (rrot 1 (by decide) c0)
  have b00 := rrot 0 (by decide) (rxor h.a00 d0)
  have b10 := rrot 44 (by decide) (rxor h.a11 d1)
  have b20 := rrot 43 (by decide) (rxor h.a22 d2)
  have b30 := rrot 21 (by decide) (rxor h.a33 d3)
  have b40 := rrot 14 (by decide) (rxor h.a44 d4)
  have b01 := rrot 28 (by decide) (rxor h.a30 d3)
  have b11 := rrot 20 (by decide) (rxor h.a41 d4)
  have b21 := rrot 3 (by decide) (rxor h.a02 d0)
  have b31 := rrot 45 (by decide) (rxor h.a13 d1)
  have b41 := rrot 61 (by decide) (rxor h.a24 d2)
  have b02 := rrot 1 (by decide) (rxor h.a10 d1)
  have b12 := rrot 6 (by decide) (rxor h.a21 d2)
  have b22 := rrot 25 (by decide) (rxor h.a32 d3)
  have b32 := rrot 8 (by decide) (rxor h.a43 d4)
  have b42 := rrot 18 (by decide) (rxor h.a04 d0)
  have b03 := rrot 27 (by decide) (rxor h.a40 d4)
  have b13 := rrot 36 (by decide) (rxor h.a01 d0)
  have b23 := rrot 10 (by decide) (rxor h.a12 d1)
  have b33 := rrot 15 (by decide) (rxor h.a23 d2)
  have b43 := rrot 56 (by decide) (rxor h.a34 d3)
  have b04 := rrot 62 (by decide) (rxor h.a20 d2)
  have b14 := rrot 55 (by decide) (rxor h.a31 d3)
  have b24 := rrot 39 (by decide) (rxor h.a42 d4)
  have b34 := rrot 41 (by decide) (rxor h.a03 d0)
  have b44 := rrot 2 (by decide) (rxor h.a14 d1)
  constructor
  · exact rxor (rxor b00 (rand (rnot b10) b20)) hr
  · exact rxor b10 (rand (rnot b20) b30)
  · exact rxor b20 (rand (rnot b30) b40)
  · exact rxor b30 (rand (rnot b40) b00)
  · exact rxor b40 (rand (rnot b00) b10)
  · exact rxor b01 (rand (rnot b11) b21)
  · exact rxor b11 (rand (rnot b21) b31)
  · exact rxor b21 (rand (rnot b31) b41)
  · exact rxor b31 (rand (rnot b41) b01)
  · exact rxor b41 (rand (rnot b01) b11)
  · exact rxor b02 (rand (rnot b12) b22)
  · exact rxor b12 (rand (rnot b22) b32)
  · exact rxor b22 (rand (rnot b32) b42)
  · exact rxor b32 (rand (rnot b42) b02)
  · exact rxor b42 (rand (rnot b02) b12)
  · exact rxor b03 (rand (rnot b13) b23)
  · exact rxor b13 (rand (rnot b23) b33)
  · exact rxor b23 (rand (rnot b33) b43)
  · exact rxor b33 (rand (rnot b43) b03)
  · exact rxor b43 (rand (rnot b03) b13)
  · exact rxor b04 (rand (rnot b14) b24)
  · exact rxor b14 (rand (rnot b24) b34)
  · exact rxor b24 (rand (rnot b34) b44)
  · exact rxor b34 (rand (rnot b44) b04)
  · exact rxor b44 (rand (rnot b04) b14)
def wperm (s : WState) : WState := Shake128.roundConstants.foldl (fun q x => wround q (broadcast x)) s
theorem perm_ok {p : Fin 256} {s : WState} {t : Shake128.State} (h : Good p s t) :
    Good p (wperm s) (Shake128.permute t) := by
  unfold wperm Shake128.permute
  induction Shake128.roundConstants generalizing s t with
  | nil => exact h
  | cons c cs ih => exact ih (round_ok h (rbroadcast p c))
#print axioms round_ok
#print axioms perm_ok
end Sweep
