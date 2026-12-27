import tests.Whiteout.Completeness
import tests.Whiteout.Executable

/-! # Agreement of outer and inner copies in the opening -/

namespace Whiteout.Envelope
open ProtogaLattice.Exec.IVC.Lane CompressedArgument ProtogaLattice.Exec.Circuit
attribute [local instance] fact_nonSquare_v1

abbrev Outer := DirectFile.File 3 DirectFile.live (fun _ => true)

def framing := DirectFile.codec 3 DirectFile.live (fun _ => true)

def readOuter (bs : Bytes) : Option Outer := do
  guard (bs.take DirectFile.header.length == DirectFile.header)
  let f ← framing.exact (bs.drop DirectFile.header.length)
  guard (f.main.1.val = 22 ∧ f.witnessCommitment.val.1.val = 471)
  return f

theorem outer_iff (bs : Bytes) (f : Outer) :
    readOuter bs = some f ↔ bs = DirectFile.header ++ framing.encode f ∧
      f.main.1.val = 22 ∧ f.witnessCommitment.val.1.val = 471 := by
  constructor
  · intro h
    obtain ⟨_, ha, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨x, hc, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, hd, h⟩ := Option.bind_eq_some_iff.mp h
    cases Option.some.inj h
    simp only [guard, Option.ite_none_right_eq_some, pure, failure, beq_iff_eq] at ha hd
    refine ⟨?_, hd.1⟩
    rw [← List.take_append_drop DirectFile.header.length bs, ha.1, (framing.exact_iff ..).mp hc]
  · rintro ⟨rfl, hm, hc⟩
    simp [readOuter, hm, hc, (framing.exact_iff _ f).mpr rfl]

def innerCopy (f : Outer) := (fixed element).exact ((f.opening.2.val.drop 496).take 16)
def products (f : Outer) := (fixed (element.vector 12)).exact (f.opening.2.val.take 192)

def masked (f : Outer) (len : f.main.1.val = 22) : Values E where
  wasm i := f.fresh ⟨i.val, Nat.lt_trans i.isLt (by decide)⟩
  interleaving i := f.fresh ⟨21 + i.val, by change 21 + i.val < 41; omega⟩
  named := f.named
  quadratic i := f.main.2 (Fin.cast len.symm i)
  evaluation := f.witnessValue

def auxAt (z : Chunk 12) : Fin 3 → Aux E :=
  fun i j => z ⟨4 * i.val + j.val, by omega⟩

def project (f : Outer) : Option (Slots E) := do
  if len : f.main.1.val = 22 then
    let z ← products f
    let y ← innerCopy f
    guard (y = f.witnessValue)
    return pack (masked f len) (auxAt z)
  else none

theorem project_iff (f : Outer) (s : Slots E) :
    project f = some s ↔ ∃ (len : f.main.1.val = 22) (z : Chunk 12),
      products f = some z ∧ innerCopy f = some f.witnessValue ∧
      decode s = masked f len ∧ decodeAux s = auxAt z := by
  constructor
  · intro h
    unfold project at h
    split at h
    · rename_i len
      obtain ⟨z, hz, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨y, hy, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨_, heq, h⟩ := Option.bind_eq_some_iff.mp h
      simp only [guard, Option.ite_none_right_eq_some, pure, failure] at heq
      cases Option.some.inj h
      rw [heq.1] at hy
      exact ⟨len, z, hz, hy, decode_pack .., decodeAux_pack ..⟩
    · contradiction
  · rintro ⟨len, z, hz, hy, hv, ha⟩
    simp only [project, dite_eq_left len, hz, hy, Option.bind_eq_bind, Option.bind_some]
    rw [← hv, ← ha, pack_decode]
    simp

def read (bs : Bytes) := readOuter bs >>= project

theorem shared_copy {bs : Bytes} {s : Slots E} (h : read bs = some s) :
    ∃ f, bs = DirectFile.header ++ framing.encode f ∧ f.witnessValue = s 358 ∧
      innerCopy f = some (s 358) := by
  obtain ⟨f, outer, fields⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_, _, _, hy, hv, _⟩ := (project_iff _ _).mp fields
  have eq : s 358 = f.witnessValue := congrArg Values.evaluation hv
  exact ⟨f, ((outer_iff ..).mp outer).1, eq.symm, by rw [eq]; exact hy⟩

theorem opening_copies {bs : Bytes} {s pads : Slots E} {p : Inputs E} {W : ℕ → E}
    (parsed : read bs = some s) (sat : Satisfied p W pads s) :
    ∃ f, readOuter bs = some f ∧ innerCopy f = some f.witnessValue ∧
      f.witnessValue - pads 358 = ProtogaLattice.Compression.Lib.mle (List.ofFn p.rho) W ∧
      Source p W (decode (s - pads)) := by
  obtain ⟨f, outer, fields⟩ := Option.bind_eq_some_iff.mp parsed
  obtain ⟨_, _, _, hy, hv, _⟩ := (project_iff _ _).mp fields
  have eq : s 358 = f.witnessValue := congrArg Values.evaluation hv
  exact ⟨f, outer, hy, by rw [← eq]; exact sat.2, (sound _ _ _ _ sat).1⟩

end Whiteout.Envelope
