import ProtogaLattice.Proofs.History.Extraction.Stage.CanonicalStageWire
import ProtogaLattice.Proofs.History.Extraction.Stage.Finite.Advance
import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.Tape

/-!
# Reading fresh openings into bounded canonical stage fields
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalFreshRead

open Protocols.IVC Circuit PhysicalTapeUpdate

attribute [local instance] fact_nonSquare_v1

/-- The opening fields used by `Pending.advance`. The prior proof carries the extracted
running witness, while `next` is the output hash preimage to compare with the pending record. -/
structure Result (T : Types) where
  next : HashInput T
  iteration : ℕ
  zi : T.State
  witness : T.Witness
  prior : FinalProof T T.RunningWitness

def read (a : Application) (seed : List UInt8) :
    Opening (2^19) → Result (a.lane seed).types ⊕ (a.lane seed).types.Break
  | .inr b => .inr b
  | .inl (W, w) =>
    let (inp, out) := (a.relation seed).read w
    .inl ⟨inp.next out, inp.iteration, inp.zi, inp.witness, ⟨inp.running, inp.fresh, inp.proof, W⟩⟩

def encoding (a : Application) (seed : List UInt8) :
    Encoding (Result (a.lane seed).types ⊕ (a.lane seed).types.Break) :=
  let prior := CanonicalStageWire.octets (a.lane seed).clearProofBytes
    (ClearProofCodec.read (a.lane seed) (by decide))
    (ClearProofCodec.canonical (a.lane seed) (by decide))
  let fields := StageProduct.product (CanonicalStageWire.hashInput a seed) <|
    StageProduct.product CanonicalStageWire.nat <|
    StageProduct.product (CanonicalStageWire.state a seed) <|
    StageProduct.product (CanonicalStageWire.witness a seed) prior
  CanonicalStageWire.sum
    (CanonicalStageWire.transport fields
      (fun r => (r.next, r.iteration, r.zi, r.witness, r.prior))
      (fun (next, iteration, zi, witness, prior) => ⟨next, iteration, zi, witness, prior⟩)
      (fun r => by cases r; rfl)) (CanonicalStageWire.solution a seed)

def inputBits : ℕ := 8 * (1 + 2 * (2^19 * 512))

theorem opening_bounded {n : ℕ} (o : Opening n) :
    (openingEncoding.encode o).length ≤ 8 * (1 + 2 * (n * 512)) := by
  change (seedBits (openingBytes o)).length ≤ _
  rw [seedBits_length]
  rcases o with ⟨W,w⟩ | b
  · simp only [openingBytes, List.length_cons, List.length_append, RqC.length_encodeVec]
    omega
  · simp only [openingBytes, List.length_cons, RqC.length_encodeVec]
    omega

theorem input_bounded (o : Opening (2^19)) :
    (openingEncoding.encode o).length ≤ inputBits :=
  opening_bounded o

noncomputable def outputBits (a : Application) (seed : List UInt8) : ℕ :=
  Finset.univ.sup fun p : FiniteStageAdvance.Prefix inputBits =>
    (FiniteStageAdvance.tableFor openingEncoding (encoding a seed) (read a seed) p).length

theorem output_bounded (a : Application) (seed : List UInt8) (o : Opening (2^19)) :
    ((encoding a seed).encode (read a seed o)).length ≤ outputBits a seed := by
  let key : FiniteStageAdvance.Prefix inputBits := ⟨openingEncoding.encode o, input_bounded o⟩
  have h := Finset.le_sup (f := fun p : FiniteStageAdvance.Prefix inputBits =>
    (FiniteStageAdvance.tableFor openingEncoding (encoding a seed) (read a seed) p).length)
    (Finset.mem_univ key)
  simpa only [outputBits, FiniteStageAdvance.tableFor, key, (openingEncoding.canonical _ o).mpr rfl,
    Option.map_some, Function.comp_apply, Option.getD_some] using h

noncomputable def profile (a : Application) (seed : List UInt8) : MachineProfile :=
  FiniteStageAdvance.boundedProfile inputBits (outputBits a seed)

/-- One deterministic finite machine reads the canonical opening on every encoded input.
The table control is charged by `profile`, and the transition bound is input length plus one. -/
theorem machine (a : Application) (seed : List UInt8) :
    Nonempty (AffineMachine (profile a seed).control 1 1 openingEncoding (encoding a seed)
      (read a seed)) := by
  apply AffineMachine.of_realizes
    (FiniteStageAdvance.realizes_with_bounds _ _ _ inputBits (outputBits a seed)
      input_bounded (output_bounded a seed))
  intro n
  simp [FiniteStageAdvance.boundedProfile]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalFreshRead
