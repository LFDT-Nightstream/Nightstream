import NightstreamFPrime.Spec.Compression.Akita.Replay.Join30Terminal
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinSlots

/-! The slots of the fold challenges of the code for theorem A of the join of a row of
`key30.aks` (Akita revision `d50f700`, `crates/akita-challenges/src/sampler/stream.rs`,
`VerifierFoldDraw`; ePrint 2026/1983, revision of 2026-11-23, Appendix E.1;
`Replay/JoinSlots.lean` is the form of `key20.aks`).

- `groups30`: the fold groups of each fold of `layout30 r`. `strides30`: the stride of each group
  of the root and of level 1 is positive. `space128`, `space64`: the rank spaces of the families
  without a filter are not empty.
- `drawn30`: the drawn fold challenges of a group of a fold of an accepted proof of `layout30 r`
  are the challenges `cs` of the sampler of the code on a message, moved by `ambient`.
- `challenge30₀_eq`, `challenge30₁_eq`, `challengePack30_eq`, `challenge30L_eq`: the fold
  challenges of the specification from the drawn challenges are the challenges of the sampler.
- `slots30₀` to `slots30₆` and `slots30L`: for an accepted proof, each fold coordinate of each
  level and of the terminal has a slot that decodes to the fold challenge of the code. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

open Replayer

/-- The fold groups of each fold of `layout30 r`: the three groups of the root and the two groups
of level 1 with the family `(128, 31, 0)`, the group of the levels 2 and 3 with `(64, 31, 10)`,
of level 4 with `(128, 31, 0)`, and of the levels 5 and 6 with `(64, 31, 11)` and the filter. -/
theorem groups30 : ∀ r ∈ Key30.rows,
    (∀ g : Fin 3, (fold30 r 0).groups[g.val]? = some ⟨((Key30.root r).shape g).blocks,
      ((Key30.root r).shape g).innerDegree, 128, 31, 0, false⟩) ∧
    (∀ g : Fin 2, (fold30 r 1).groups[g.val]? = some ⟨((Key30.level₁ r).shape g).blocks,
      ((Key30.level₁ r).shape g).innerDegree, 128, 31, 0, false⟩) ∧
    (fold30 r 2).groups[0]? = some ⟨(Key30.level₂ r).shape.blocks, 128, 64, 31, 10, false⟩ ∧
    (fold30 r 3).groups[0]? = some ⟨(Key30.level₃ r).shape.blocks, 128, 64, 31, 10, false⟩ ∧
    (fold30 r 4).groups[0]? = some ⟨Key30.level₄.shape.blocks, 128, 128, 31, 0, false⟩ ∧
    (fold30 r 5).groups[0]? = some ⟨Key30.level₅.shape.blocks, 64, 64, 31, 11, true⟩ ∧
    (fold30 r 6).groups[0]? = some ⟨Key30.level₆.shape.blocks, 64, 64, 31, 11, true⟩ := by
  decide +kernel

/-- The stride `d_A / d_car` of each group of the root and of level 1 is positive. -/
theorem strides30 : ∀ r ∈ Key30.rows,
    (∀ g : Fin 3, 0 < ((Key30.root r).shape g).innerDegree / (Key30.root r).carrierDegree g) ∧
    ∀ g : Fin 2,
      0 < ((Key30.level₁ r).shape g).innerDegree / (Key30.level₁ r).carrierDegree g := by
  decide +kernel

/-- The rank space of the family `(128, 31, 0)` is not empty. -/
theorem space128 (n ring : ℕ) : 0 < (⟨n, ring, 128, 31, 0, false⟩ : FoldGroup).rankSpace := by
  show 0 < FoldGroup.binomial 128 31 * FoldGroup.binomial (128 - 31) 0
  decide +kernel

/-- The rank space of the family `(64, 31, 10)` is not empty. -/
theorem space64 (n ring : ℕ) : 0 < (⟨n, ring, 64, 31, 10, false⟩ : FoldGroup).rankSpace := by
  show 0 < FoldGroup.binomial 64 31 * FoldGroup.binomial (64 - 31) 10
  decide +kernel

section Challenges

variable (r : Key30.Row) (pub : Public) (proof : ByteArray) (messages : Array Message)
  {G : FoldGroup} {cs : List Sparse}

/-- The fold challenge of the root fold at `⟨g, i⟩` from the challenges `cs` of the group `g`. -/
theorem challenge30₀_eq (g : Fin 3) (i : Fin ((Key30.root r).shape g).blocks)
    (drawn : drawnIn (fused30 pub proof messages 0) 0 g = cs.map (ambient G))
    (stride : G.ring / G.degree =
      ((Key30.root r).shape g).innerDegree / (Key30.root r).carrierDegree g)
    (positive : 0 < ((Key30.root r).shape g).innerDegree / (Key30.root r).carrierDegree g)
    (inside : (i : ℕ) < cs.length) :
    challenge30₀ r pub proof messages ⟨g, i⟩ =
      Sparse.ring ((Key30.root r).carrierDegree g) cs[i] := by
  simp only [challenge30₀, drawnCarrier, Equiv.apply_symm_apply]
  rw [drawn]
  exact carrier_drawn stride positive cs inside

/-- The fold challenge of level 1 at `⟨g, i⟩` from the challenges `cs` of the group `g`. -/
theorem challenge30₁_eq (g : Fin 2) (i : Fin ((Key30.level₁ r).shape g).blocks)
    (drawn : drawnIn (fused30 pub proof messages 1) 1 g = cs.map (ambient G))
    (stride : G.ring / G.degree =
      ((Key30.level₁ r).shape g).innerDegree / (Key30.level₁ r).carrierDegree g)
    (positive : 0 < ((Key30.level₁ r).shape g).innerDegree / (Key30.level₁ r).carrierDegree g)
    (inside : (i : ℕ) < cs.length) :
    challenge30₁ r pub proof messages ⟨g, i⟩ =
      Sparse.ring ((Key30.level₁ r).carrierDegree g) cs[i] := by
  simp only [challenge30₁, drawnCarrier, Equiv.apply_symm_apply]
  rw [drawn]
  exact carrier_drawn stride positive cs inside

/-- The fold challenge of the packing level `ℓ` at `i` from the challenges `cs` of its group. -/
theorem challengePack30_eq (ℓ : ℕ) (L : Key20.Level) (i : Fin L.shape.blocks)
    (drawn : drawnIn (fused30 pub proof messages ℓ) ℓ 0 = cs.map (ambient G))
    (stride : G.ring / G.degree = L.shape.innerDegree / L.opening.carrierDegree)
    (positive : 0 < L.shape.innerDegree / L.opening.carrierDegree)
    (inside : (i : ℕ) < cs.length) :
    challengePack30 pub proof messages ℓ L i = Sparse.ring L.opening.carrierDegree cs[i] := by
  unfold challengePack30
  rw [drawn]
  exact carrier_drawn stride positive cs inside

/-- The fold challenge of the terminal at `i` from the challenges `cs` of its group. -/
theorem challenge30L_eq (i : Fin Key30.terminal.blocks)
    (drawn : drawnIn (terminalState30 pub proof messages) 7 0 = cs.map (ambient G))
    (same : G.ring = G.degree) (positive : 0 < G.degree) (inside : (i : ℕ) < cs.length) :
    challenge30L pub proof messages i = Sparse.ring Key30.terminal.innerDegree cs[i] := by
  show Poly.toRq _ (Poly.ofSparse _
    ((drawnIn (terminalState30 pub proof messages) 7 0).getD i [])) = _
  rw [drawn]
  exact terminal_drawn same positive cs inside

end Challenges

variable {pub : Public} {proof : ByteArray} {messages : Array Message} {E : Type} [Nonempty E]
  {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ}
  (layout : pub.layout = layout30 r zMax rice)
  (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
  (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
  (decoded : decode pub.ops proof = .ok (messages, rest))
include member layout accepted terminalSetup decoded

omit [Nonempty E] in
/-- The drawn fold challenges of the group `g` of the fold of the level `ℓ` of an accepted proof
of `layout30 r` are the challenges `cs` of the sampler on a message, moved by `ambient`. -/
theorem drawn30 (ℓ : Fin 7) {g : ℕ} {G : FoldGroup}
    (listed : (fold30 r ℓ).groups[g]? = some G) :
    ∃ bytes cs, sample G bytes = some cs ∧
      drawnIn (fused30 pub proof messages ℓ) ℓ g = cs.map (ambient G) := by
  obtain ⟨scripted, ends, -, levels⟩ := verifyProof_script30 member layout accepted
  have ran := (replay_step_ok pub proof messages
    (replay_of_decoded pub proof scripted ends terminalSetup accepted decoded).2 (levels ℓ).at_).1
  obtain ⟨bytes, drawn⟩ := drawnIn_sampled pub proof messages ℓ g G _ _ (by simp [channelStart])
    (squeezeOf_of_shape (levels ℓ).drawn listed) ran
  unfold foldChallenges at drawn
  obtain ⟨cs, sampled, mapped⟩ := Option.map_eq_some_iff.mp drawn
  exact ⟨bytes, cs, sampled, mapped.symm⟩

/-- Each fold coordinate of the root fold has a slot that decodes to the fold challenge of the
code. -/
theorem slots30₀ : ∃ s : (Key30.root r).Block → CodeSlot E,
    ∀ b, Key30.rootDecode E r b.1 (s b) = some (challenge30₀ r pub proof messages b) := by
  have each : ∀ b : (Key30.root r).Block, ∃ slot : CodeSlot E,
      Key30.rootDecode E r b.1 slot = some (challenge30₀ r pub proof messages b) := by
    rintro ⟨g, i⟩
    obtain ⟨bytes, cs, sampled, drawn⟩ := drawn30 member layout accepted terminalSetup decoded 0
      ((groups30 r member).1 g)
    have inside : (i : ℕ) < cs.length := by rw [(sample_mem sampled).1]; exact i.isLt
    rw [challenge30₀_eq r pub proof messages g i drawn rfl ((strides30 r member).1 g) inside]
    exact exists_open_drawn sampled (space128 _ _) Key20.open128_fits inside
  choose s decodes using each
  exact ⟨s, decodes⟩

/-- Each fold coordinate of level 1 has a slot that decodes to the fold challenge of the code. -/
theorem slots30₁ : ∃ s : (Key30.level₁ r).Block → CodeSlot E,
    ∀ b, Key30.decode₁ E r b.1 (s b) = some (challenge30₁ r pub proof messages b) := by
  have each : ∀ b : (Key30.level₁ r).Block, ∃ slot : CodeSlot E,
      Key30.decode₁ E r b.1 slot = some (challenge30₁ r pub proof messages b) := by
    rintro ⟨g, i⟩
    obtain ⟨bytes, cs, sampled, drawn⟩ := drawn30 member layout accepted terminalSetup decoded 1
      ((groups30 r member).2.1 g)
    have inside : (i : ℕ) < cs.length := by rw [(sample_mem sampled).1]; exact i.isLt
    rw [challenge30₁_eq r pub proof messages g i drawn rfl ((strides30 r member).2 g) inside]
    exact exists_open_drawn sampled (space128 _ _) Key20.open128_fits inside
  choose s decodes using each
  exact ⟨s, decodes⟩

/-- Each fold coordinate of level 2 has a slot that decodes to the fold challenge of the code. -/
theorem slots30₂ : ∃ s : Fin (Key30.level₂ r).shape.blocks → CodeSlot E,
    ∀ i, CodeSlot.open Key20.open64 Key20.open64_fits (s i) =
      some (challengePack30 pub proof messages 2 (Key30.level₂ r) i) := by
  obtain ⟨bytes, cs, sampled, drawn⟩ := drawn30 member layout accepted terminalSetup decoded 2
    (groups30 r member).2.2.1
  have each : ∀ i : Fin (Key30.level₂ r).shape.blocks, ∃ slot : CodeSlot E,
      CodeSlot.open Key20.open64 Key20.open64_fits slot =
        some (challengePack30 pub proof messages 2 (Key30.level₂ r) i) := by
    intro i
    have inside : (i : ℕ) < cs.length := by rw [(sample_mem sampled).1]; exact i.isLt
    rw [challengePack30_eq pub proof messages 2 (Key30.level₂ r) i drawn rfl
      (show 0 < 128 / 64 by decide) inside]
    exact exists_open_drawn sampled (space64 _ _) Key20.open64_fits inside
  choose s decodes using each
  exact ⟨s, decodes⟩

/-- Each fold coordinate of level 3 has a slot that decodes to the fold challenge of the code. -/
theorem slots30₃ : ∃ s : Fin (Key30.level₃ r).shape.blocks → CodeSlot E,
    ∀ i, CodeSlot.open Key20.open64 Key20.open64_fits (s i) =
      some (challengePack30 pub proof messages 3 (Key30.level₃ r) i) := by
  obtain ⟨bytes, cs, sampled, drawn⟩ := drawn30 member layout accepted terminalSetup decoded 3
    (groups30 r member).2.2.2.1
  have each : ∀ i : Fin (Key30.level₃ r).shape.blocks, ∃ slot : CodeSlot E,
      CodeSlot.open Key20.open64 Key20.open64_fits slot =
        some (challengePack30 pub proof messages 3 (Key30.level₃ r) i) := by
    intro i
    have inside : (i : ℕ) < cs.length := by rw [(sample_mem sampled).1]; exact i.isLt
    rw [challengePack30_eq pub proof messages 3 (Key30.level₃ r) i drawn rfl
      (show 0 < 128 / 64 by decide) inside]
    exact exists_open_drawn sampled (space64 _ _) Key20.open64_fits inside
  choose s decodes using each
  exact ⟨s, decodes⟩

/-- Each fold coordinate of level 4 has a slot that decodes to the fold challenge of the code. -/
theorem slots30₄ : ∃ s : Fin Key30.level₄.shape.blocks → CodeSlot E,
    ∀ i, CodeSlot.open Key20.open128 Key20.open128_fits (s i) =
      some (challengeTrace20 pub proof messages 4 Key30.level₄ i) := by
  obtain ⟨bytes, cs, sampled, drawn⟩ := drawn30 member layout accepted terminalSetup decoded 4
    (groups30 r member).2.2.2.2.1
  have each : ∀ i : Fin Key30.level₄.shape.blocks, ∃ slot : CodeSlot E,
      CodeSlot.open Key20.open128 Key20.open128_fits slot =
        some (challengeTrace20 pub proof messages 4 Key30.level₄ i) := by
    intro i
    have inside : (i : ℕ) < cs.length := by rw [(sample_mem sampled).1]; exact i.isLt
    rw [challengeTrace20_eq pub proof messages 4 Key30.level₄ i drawn rfl (by decide) inside]
    exact exists_open_drawn sampled (space128 _ _) Key20.open128_fits inside
  choose s decodes using each
  exact ⟨s, decodes⟩

/-- Each fold coordinate of level 5 has a slot that decodes to the fold challenge of the code. -/
theorem slots30₅ : ∃ s : Fin Key30.level₅.shape.blocks → CodeSlot E,
    ∀ i, CodeSlot.kept64 (s i) = some (challengeTrace20 pub proof messages 5 Key30.level₅ i) := by
  obtain ⟨bytes, cs, sampled, drawn⟩ := drawn30 member layout accepted terminalSetup decoded 5
    (groups30 r member).2.2.2.2.2.1
  have each : ∀ i : Fin Key30.level₅.shape.blocks, ∃ slot : CodeSlot E,
      CodeSlot.kept64 slot = some (challengeTrace20 pub proof messages 5 Key30.level₅ i) := by
    intro i
    have inside : (i : ℕ) < cs.length := by rw [(sample_mem sampled).1]; exact i.isLt
    rw [challengeTrace20_eq pub proof messages 5 Key30.level₅ i drawn rfl (by decide) inside]
    exact exists_kept64_drawn sampled (List.getElem_mem inside)
  choose s decodes using each
  exact ⟨s, decodes⟩

/-- Each fold coordinate of level 6 has a slot that decodes to the fold challenge of the code. -/
theorem slots30₆ : ∃ s : Fin Key30.level₆.shape.blocks → CodeSlot E,
    ∀ i, CodeSlot.kept64 (s i) = some (challengeTrace20 pub proof messages 6 Key30.level₆ i) := by
  obtain ⟨bytes, cs, sampled, drawn⟩ := drawn30 member layout accepted terminalSetup decoded 6
    (groups30 r member).2.2.2.2.2.2
  have each : ∀ i : Fin Key30.level₆.shape.blocks, ∃ slot : CodeSlot E,
      CodeSlot.kept64 slot = some (challengeTrace20 pub proof messages 6 Key30.level₆ i) := by
    intro i
    have inside : (i : ℕ) < cs.length := by rw [(sample_mem sampled).1]; exact i.isLt
    rw [challengeTrace20_eq pub proof messages 6 Key30.level₆ i drawn rfl (by decide) inside]
    exact exists_kept64_drawn sampled (List.getElem_mem inside)
  choose s decodes using each
  exact ⟨s, decodes⟩

/-- Each fold coordinate of the terminal has a slot that decodes to the fold challenge of the
code. -/
theorem slots30L : ∃ s : Fin Key30.terminal.blocks → CodeSlot E,
    ∀ i, CodeSlot.kept64 (s i) = some (challenge30L pub proof messages i) := by
  obtain ⟨bytes, drawn⟩ := verifyProof_drawn30 member layout accepted terminalSetup decoded
  have group : (layout30 r zMax rice).terminal.group = ⟨5, 64, 64, 31, 11, true⟩ := rfl
  rw [group] at drawn
  unfold foldChallenges at drawn
  obtain ⟨cs, sampled, mapped⟩ := Option.map_eq_some_iff.mp drawn
  have each : ∀ i : Fin Key30.terminal.blocks, ∃ slot : CodeSlot E,
      CodeSlot.kept64 slot = some (challenge30L pub proof messages i) := by
    intro i
    have inside : (i : ℕ) < cs.length := by rw [(sample_mem sampled).1]; exact i.isLt
    rw [challenge30L_eq pub proof messages i mapped.symm rfl (by decide) inside]
    exact exists_kept64_drawn sampled (List.getElem_mem inside)
  choose s decodes using each
  exact ⟨s, decodes⟩

end NightstreamFPrime.Spec.Compression.Akita.Replay
