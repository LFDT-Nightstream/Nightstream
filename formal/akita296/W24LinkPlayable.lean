import W24LinkPass

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

noncomputable section

open NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)

variable {Block Wire Slot Stmt Brk Wit Wk X : Type} {Ring : Block → Type}
  [Fintype Slot]

structure Playable
    (T : Tier Block Ring Stmt Brk Wit Wk Wire Coord Slot (Option X) Table) : Prop where
  pos : 0 < T.costs.length
  capped : T.Capped
  strict : ∀ w c, Strict Slot (T.check w c (fun _ => 0)) T.costs
  uniform : ∀ w c t u, bare (T.check w c t) = bare (T.check w c u)

section
variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    {S : Shape} {O : OpeningShape S} {fold : Descriptor} {R : Type}
    {T : Tier (Fin S.blocks) (fun _ => R) Stmt Brk (Witness O fold) (Weak O) Wire Coord
      (Replay.CodeSlot E) (Option (List E × E)) Table}

theorem canTensor (ν : ℕ) (capped : T.Capped)
    (uniform : ∀ w c t u, bare (T.check w c t) = bare (T.check w c u))
    (staged : ∀ w c rest tail, (∀ costs, tail none costs) →
      (∀ result, tail (some result) rest) →
      StagedTo (Coord → Replay.CodeSlot E) (T.check w c (fun _ => 0)) (T.costs ++ rest) tail) :
    Playable (T.tensored ν) := by
  refine ⟨?_, ⟨capped.1, ?_⟩, fun w c => tensor_stage _ _ (staged w c),
    Tier.tensored_uniform uniform⟩
  · simp [Tier.tensored, tensorCosts]
  · intro g member
    exact (List.mem_append.mp member).elim (capped.2 g) (map_workBits_le _ g)

end

section
variable {E Wire : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  (s : Supply) (read : Reader Wire) (d : Wire → Data E)
  (payload : Wire → (g : Fin 1) → (root.shape g).Payload)

local macro "foldCap" : tactic =>
  `(tactic| (dsimp only [tier₁, Tier.Capped, offBatch, Tier.pinned, liftBatch, liftFold,
      committedTrace, committedTraceSq]
             exact ⟨foldWorkBits_le _ _, map_workBits_le _⟩))

theorem playable₀ : Playable (tier₀ s read d payload) := by
  unfold tier₀
  exact ⟨by change 0 < 73; decide, (by foldCap),
    fun _ _ => offload_exact _ _ _ _ _ _ _ _
      (by change 24 ≤ Fintype.card Coord; rw [Fintype.card_fin]; decide)
      (by change 4 ≤ Fintype.card Coord; rw [Fintype.card_fin]; decide), offBatch_uniform⟩

theorem playable₁ : Playable (tier₁ s read d) := by
  refine ⟨by change 0 < 72; decide, (by foldCap), ?_,
    fun _ _ _ _ => foldCheck_bare _ _ _ _ _ _⟩
  intro w c
  unfold Strict
  rw [← List.append_nil (tier₁ s read d).costs]
  exact foldCheck_stagedTo _ _ _ _ _
    (by change 22 ≤ Fintype.card Coord; rw [Fintype.card_fin]; decide)
    (by change 5 ≤ Fintype.card Coord; rw [Fintype.card_fin]; decide)
    _ _ (fun _ => Or.inl rfl) (fun _ => Or.inr rfl)

theorem playable₂ : Playable (tier₂ s read d) := by
  unfold tier₂
  refine canTensor _ (by foldCap) (fun _ _ _ _ => foldCheck_bare _ _ _ _ _ _) ?_
  intro w c
  exact foldCheck_stagedTo _ _ _ _ _
    (by change 20 ≤ Fintype.card Coord; rw [Fintype.card_fin]; decide)
    (by change 4 ≤ Fintype.card Coord; rw [Fintype.card_fin]; decide)

theorem playable₃ : Playable (tier₃ s read d) := by
  unfold tier₃
  refine canTensor _ (by foldCap) committedTraceSq_uniform ?_
  intro w c
  exact foldCheckSq_stagedTo _ _ _ _ _ _ _
    (by change 19 ≤ Fintype.card Coord; rw [Fintype.card_fin]; decide)
    (by change 4 ≤ Fintype.card Coord; rw [Fintype.card_fin]; decide)

theorem playable₄ : Playable (tier₄ s read d) := by
  unfold tier₄
  refine canTensor _ (by foldCap) committedTrace_uniform ?_
  intro w c
  exact foldCheck_stagedTo _ _ _ _ _
    (by change 18 ≤ Fintype.card Coord; rw [Fintype.card_fin]; decide)
    (by change 3 ≤ Fintype.card Coord; rw [Fintype.card_fin]; decide)

theorem playable₅ : Playable (tier₅ s read d) := by
  unfold tier₅
  refine canTensor _ (by foldCap) committedTraceSq_uniform ?_
  intro w c
  exact foldCheckSq_stagedTo _ _ _ _ _ _ _
    (by change 17 ≤ Fintype.card Coord; rw [Fintype.card_fin]; decide)
    (by change 4 ≤ Fintype.card Coord; rw [Fintype.card_fin]; decide)

end
end
end ProtogaLattice.Akita.Fresh24.W24Link
