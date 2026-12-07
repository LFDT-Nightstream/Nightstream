import ProtogaLattice.Proofs.Folding.Lane.Extraction.ShortTape.Extraction
import ProtogaLattice.Proofs.History.Recovery.Evidence.Length

/-!
# Bit lengths of the canonical short extractor outputs
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.OutputWidth

open AdaptiveFoldGame

theorem opening_length {n : ℕ} (o : Opening n) :
    (openingEncoding.encode o).length =
      match o with
      | .inl _ => (n * 512 + 1 + n * 512) * 8
      | .inr _ => (n * 512 + 1) * 8 := by
  cases o <;> simp only [openingEncoding, openingBytes, seedBits_length, List.length_cons,
    List.length_append, RqC.length_encodeVec]

theorem pair (W w : WitnessVector (2^19)) :
    (openingEncoding.encode (.inl (W,w))).length = 4294967304 :=
  opening_length (.inl (W,w))

theorem collision (v : WitnessVector (2^19)) :
    (openingEncoding.encode (.inr v)).length = 2147483656 :=
  opening_length (.inr v)

theorem opening_bound (o : Opening (2^19)) : (openingEncoding.encode o).length ≤ 4294967304 := by
  cases o with
  | inl witnesses => exact (pair witnesses.1 witnesses.2).le
  | inr v => exact (collision v).le.trans (by decide)

theorem output (seed : List UInt8) (s : Statement seed) (pr : Strategy) (t : RewindTape) (b : ShortExtraction.Coins) :
    (ShortExtraction.output seed s pr t b).length ≤ 4294967304 := by
  classical
  unfold ShortExtraction.output
  split
  · exact opening_bound _
  · split
    · exact opening_bound _
    · exact Nat.zero_le _

theorem onPath (seed : List UInt8) (s : Statement seed) (pr : Strategy) (y : Path) (b : ShortExtraction.Coins) :
    (ShortExtraction.onPath seed s pr y b).length ≤ 4294967304 := by
  unfold ShortExtraction.onPath
  cases ShortExtraction.selectRewind seed s pr y with
  | none => exact Nat.zero_le _
  | some t => exact output seed s pr t b

theorem framed {α : Type} (enc : Encoding α) (emit : List UInt8 → List Bool → α → List Bool)
    (m : ℕ) (size : ∀ z t y, (emit z t y).length ≤ m) (x : List Bool) :
    (ShortExtraction.framed enc emit x).length ≤ m := by
  unfold ShortExtraction.framed
  cases readFrame x with
  | none => exact Nat.zero_le _
  | some parts =>
    obtain ⟨inner,path⟩ := parts
    simp only [Option.bind_eq_bind,Option.bind_some]
    cases readFrame inner with
    | none => exact Nat.zero_le _
    | some parts =>
      obtain ⟨setup,tape⟩ := parts
      simp only [Option.bind_some]
      cases readOctets setup with
      | none => exact Nat.zero_le _
      | some seed =>
        simp only [Option.bind_some]
        cases enc.decode path with
        | none => exact Nat.zero_le _
        | some y => exact size seed tape y

theorem extract {bits : ℕ → ℕ} (wire : Wire) (A : Prover bits) (x : List Bool) (b : ShortExtraction.Coins) :
    (ShortExtraction.extract wire A x b).length ≤ 4294967304 :=
  framed wire.path _ _ (fun z _ y => onPath z _ _ y b) x

end ProtogaLattice.Exec.IVC.InteractiveGame.OutputWidth
