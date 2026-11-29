import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinAccept
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinDrawn

/-! The slots of the fold challenges of the code for theorem A of the join of `key20.aks` (Akita
revision `d50f700`, `crates/akita-challenges/src/sampler/stream.rs`, `VerifierFoldDraw`; ePrint
2026/1983, revision of 2026-11-23, Appendix E.1).

- `exists_open_drawn`, `exists_kept64_drawn`, `exists_kept128_drawn`: each challenge of the sampler
  is the challenge of a slot for the decoder of its family: without a filter the decoded
  candidate of the message (`sample_unfiltered`, `open_iff`), with a filter a member of the family
  that passes the filter (`sample_mem`, `kept64_surjective`, `kept128_surjective`).
- `carrier_drawn`, `trace_drawn`, `terminal_drawn`: the fold challenges of the specification from
  the drawn challenges are the challenges of the sampler. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

open Replayer

section Sampler

variable {E : Type} [Nonempty E]

/-- Without a filter each challenge of the sampler is the challenge of a slot of `CodeSlot.open`
of the family: the decoded candidate of the message. -/
theorem exists_open_drawn {n r d p₁ p₂ : ℕ} [NeZero d] {bytes : ByteArray} {cs : List Sparse}
    (sampled : sample ⟨n, r, d, p₁, p₂, false⟩ bytes = some cs)
    (positive : 0 < (⟨n, r, d, p₁, p₂, false⟩ : FoldGroup).rankSpace)
    (fits : (⟨0, d, d, p₁, p₂, false⟩ : FoldGroup).candidateBits ≤ 131) {j : ℕ}
    (inside : j < cs.length) :
    ∃ s : CodeSlot E, CodeSlot.open ⟨0, d, d, p₁, p₂, false⟩ fits s = some (Sparse.ring d cs[j]) := by
  have found := sample_unfiltered rfl positive sampled j
  rw [List.getElem?_eq_getElem inside] at found
  split_ifs at found with small
  refine (open_iff fits).mpr ⟨⟨readBits bytes (j * (⟨n, r, d, p₁, p₂, false⟩ : FoldGroup).candidateBits)
    (⟨n, r, d, p₁, p₂, false⟩ : FoldGroup).candidateBits, readBits_lt _ _ _⟩, ?_⟩
  show ((candidate ⟨n, r, d, p₁, p₂, false⟩ Nat.choose _).filter _).map (Sparse.ring d) = _
  rw [← found]
  simp

/-- With the filter `(64, 31, 11)` each challenge of the sampler is a challenge of
`CodeSlot.kept64`. -/
theorem exists_kept64_drawn {n : ℕ} {bytes : ByteArray} {cs : List Sparse}
    (sampled : sample ⟨n, 64, 64, 31, 11, true⟩ bytes = some cs) {c : Sparse} (member : c ∈ cs) :
    ∃ s : CodeSlot E, CodeSlot.kept64 s = some (Sparse.ring 64 c) :=
  kept64_surjective ((sample_mem sampled).2 c member).1 (((sample_mem sampled).2 c member).2 rfl)

/-- With the filter `(128, 31, 0)` each challenge of the sampler is a challenge of
`CodeSlot.kept128`. -/
theorem exists_kept128_drawn {n : ℕ} {bytes : ByteArray} {cs : List Sparse}
    (sampled : sample ⟨n, 128, 128, 31, 0, true⟩ bytes = some cs) {c : Sparse} (member : c ∈ cs) :
    ∃ s : CodeSlot E, CodeSlot.kept128 s = some (Sparse.ring 128 c) :=
  kept128_surjective ((sample_mem sampled).2 c member).1 (((sample_mem sampled).2 c member).2 rfl)

end Sampler

section Forms

/-- A drawn challenge of a group with stride `k` in the subring of the carrier, with its positions
divided by `k`, is the challenge of the sampler (`drawnCarrier`). -/
theorem carrier_drawn {G : FoldGroup} {dCar k : ℕ} [NeZero dCar] (stride : G.ring / G.degree = k)
    (positive : 0 < k) (cs : List Sparse) {i : ℕ} (inside : i < cs.length) :
    Poly.toRq dCar (((cs.map (ambient G)).map fun c =>
      Poly.ofSparse dCar (c.map fun x => (x.1 / k, x.2))).getD i (Poly.zero dCar)) =
      Sparse.ring dCar cs[i] := by
  rw [List.getD_eq_getElem _ _ (by simpa using inside), List.getElem_map, List.getElem_map]
  have back : (ambient G cs[i]).map (fun x => (x.1 / k, x.2)) = cs[i] := by
    unfold ambient
    rw [List.map_map]
    conv_rhs => rw [← List.map_id cs[i]]
    refine List.map_congr_left fun x _ => ?_
    simp [stride, Nat.mul_div_cancel _ positive]
  rw [back, Poly.toRq_ofSparse_ring]

/-- A drawn challenge of a group of stride 1 is the challenge of the sampler (`challengeTrace20`). -/
theorem trace_drawn {G : FoldGroup} {d : ℕ} [NeZero d] (same : G.ring = G.degree)
    (positive : 0 < G.degree) (cs : List Sparse) {i : ℕ} (inside : i < cs.length) :
    Poly.toRq d (((cs.map (ambient G)).map (Poly.ofSparse d)).getD i (Poly.zero d)) =
      Sparse.ring d cs[i] := by
  rw [List.getD_eq_getElem _ _ (by simpa using inside), List.getElem_map, List.getElem_map,
    ambient_one positive same, Poly.toRq_ofSparse_ring]

/-- A drawn challenge of the terminal group is the challenge of the sampler. -/
theorem terminal_drawn {G : FoldGroup} {d : ℕ} [NeZero d] (same : G.ring = G.degree)
    (positive : 0 < G.degree) (cs : List Sparse) {i : ℕ} (inside : i < cs.length) :
    Poly.toRq d (Poly.ofSparse d ((cs.map (ambient G)).getD i [])) = Sparse.ring d cs[i] := by
  rw [List.getD_eq_getElem _ _ (by simpa using inside), List.getElem_map, ambient_one positive same,
    Poly.toRq_ofSparse_ring]

end Forms

section Challenges

variable (pub : Public) (proof : ByteArray) (messages : Array Message) {G : FoldGroup}
  {cs : List Sparse}

/-- The fold challenge of the trace level `ℓ` at `i` from the challenges `cs` of its group. -/
theorem challengeTrace20_eq (ℓ : ℕ) (L : Key20.Level) (i : Fin L.shape.blocks)
    (drawn : drawnIn (fused20 pub proof messages ℓ) ℓ 0 = cs.map (ambient G))
    (same : G.ring = G.degree) (positive : 0 < G.degree) (inside : (i : ℕ) < cs.length) :
    challengeTrace20 pub proof messages ℓ L i = Sparse.ring L.shape.innerDegree cs[i] := by
  unfold challengeTrace20
  rw [drawn]
  exact trace_drawn same positive cs inside

end Challenges

end NightstreamFPrime.Spec.Compression.Akita.Replay
