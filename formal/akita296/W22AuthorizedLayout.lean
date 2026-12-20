import W22Authorized

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Automatic.Authorized

open Exec Circuit IVC.Lane.Live Protocols.Memory

/-- Dimensions read by JointMemoryShape::new and JointBlock::new, in ledger order. -/
structure Shape where
  source : Geometry
  width : ℕ
  inputs : ℕ
  bitAux : ℕ
  own : ℕ
  rows : ℕ

def wasm : Shape := ⟨⟨12, 7, 11, 1632, 4224, 1, 1⟩, 47, 675400, 597288, 914801, 1132258⟩
def interleaver : Shape := ⟨⟨8, 12, 15, 496, 4352, 1, 64⟩, 32, 67523, 46722, 584903, 606748⟩

def shape (c : Fin 3) := if c = 2 then interleaver else wasm

def Shape.geometry (s : Shape) : Geometry :=
  { s.source with wTs := s.source.bOps.log2 + 1 }

def Shape.bits (s : Shape) : ℕ :=
  let g := s.geometry
  g.ramSize * (64 + g.wTs) + g.bOps * (3 + g.addrWidth + 64 + 2 * g.wTs)

def Shape.spans (s : Shape) : List Span :=
  List.replicate s.bits .lane ++ List.replicate s.width .field ++
  List.replicate s.bitAux .lane ++ List.replicate (s.own - (s.bits + s.width + s.bitAux)) .field

theorem room : 4 + 4 < 2 ^ 20 := by decide

variable (c : Fin 3)

theorem local_stamps :
    wasm.geometry.wTs = 11 ∧ interleaver.source.wTs = 15 ∧ interleaver.geometry.wTs = 9 := by decide

theorem geometry :
    Unified.GeometryBounds (shape c).geometry ∧ (shape c).geometry.FitsWord Params.v1Modulus := by
  apply Unified.automaticWasmBounds <;> unfold shape <;> split <;> decide

theorem batch : completeBatches (shape c).geometry.n (shape c).geometry.sMax 1 := by
  unfold shape
  split <;> decide

theorem widths : wasm.bits = 174432 ∧ interleaver.bits = 347120 := by decide

theorem layout (B : Block Params.v1Modulus 4) (cols : B.k = (shape c).own)
    (height : B.rows.length = (shape c).rows) :
    V1LaneFits room B (shape c).spans := by
  rw [v1LaneFits_room, height, cols]
  simp only [Shape.spans, List.length_append, List.length_replicate, List.count_append,
    List.count_replicate]
  unfold shape
  split <;> decide

theorem start_width : (start c).length = (shape c).width := by
  unfold start shape
  split <;> rfl

theorem image_width : (image c).length = (shape c).geometry.romSize := by
  unfold image shape
  split
  · exact method_width
  · rw [Array.length_toList, program_width]; rfl

def initial : Fin (shape c).width → Memory.F :=
  fun j => (start c)[j.val]'(by rw [start_width]; exact j.isLt)

theorem initial_words : List.ofFn (initial c) = start c := by
  apply List.ext_getElem (by rw [List.length_ofFn, start_width])
  intro j _ _
  rw [List.getElem_ofFn]
  rfl

theorem input_image :
    List.ofFn (fun i : Fin (shape c).geometry.romSize => ((memory c).memory i.val).value) =
      (image c).map UInt32.toNat := by
  apply List.ext_getElem (by rw [List.length_ofFn, List.length_map, image_width])
  intro j _ hj
  rw [List.length_map] at hj
  rw [List.getElem_ofFn, List.getElem_map]
  exact congrArg UInt32.toNat (List.getD_eq_getElem (image c) 0 hj)

theorem initial_ram (i : ℕ) (h : (shape c).geometry.romSize ≤ i) :
    (memory c).memory i = ⟨0, 0⟩ := by
  rw [← image_width c] at h
  unfold memory
  dsimp only
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none h]
  rfl

end ProtogaLattice.Akita.Automatic.Authorized

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.room
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.local_stamps
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.geometry
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.batch
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.widths
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.layout
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.start_width
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.image_width
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.initial_words
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.input_image
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.initial_ram
