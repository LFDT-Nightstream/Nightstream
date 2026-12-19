import W24Projection

/-! DR-029, unit S3. Require different padded Poseidon2 chunk sequences even
when the input records differ. The chain report contains only the computed inputs. -/

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.Starstream
open ProtogaLattice.Exec.Memory
open ProtogaLattice.Protocols
open Fin.CommRing

abbrev Blocks := List (List F)

def chains {T : IVC.Types} {σ W : Type} : Application.Report T Digest σ W → List Blocks
  | .lane _ _ => []
  | .memory _ _ xs _ => xs.map blocks

def ChainBreak (xs : List Blocks) : Prop :=
  ∃ a ∈ xs, ∃ b ∈ xs, TranscriptCollision a b

local instance (a b : Blocks) : Decidable (TranscriptCollision a b) :=
  inferInstanceAs (Decidable (blockChunks a ≠ blockChunks b ∧ squeezeDigest (absorbed a) = squeezeDigest (absorbed b)))

def chainPair (xs : List Blocks) : Option (Blocks × Blocks) :=
  (xs.product xs).find? fun p =>
    decide (TranscriptCollision p.1 p.2)

theorem chainPair_iff (xs : List Blocks) : (chainPair xs).isSome ↔ ChainBreak xs := by
  unfold chainPair ChainBreak
  rw [List.find?_isSome]
  constructor
  · rintro ⟨⟨a, b⟩, both, ok⟩
    obtain ⟨ha,hb⟩ := List.mem_product.mp both
    exact ⟨a, ha, b, hb, of_decide_eq_true ok⟩
  · rintro ⟨a, ha, b, hb, hit⟩
    exact ⟨(a, b), List.mem_product.mpr ⟨ha, hb⟩, decide_eq_true hit⟩

theorem chainPair_sound (xs : List Blocks) {p : Blocks × Blocks} (h : chainPair xs = some p) :
    TranscriptCollision p.1 p.2 :=
  of_decide_eq_true (List.find?_some (p := fun z : Blocks × Blocks =>
    decide (TranscriptCollision z.1 z.2)) h)

noncomputable section

theorem chain_of_hit (st : Statement) (c : Fin 3)
    (r : Application.Report _ _ _ _) (hit : Application.ChainHit (memory st c) r) :
    ChainBreak (chains r) := by
  cases r with
  | lane a b => exact False.elim hit
  | memory first last xs targets =>
    obtain ⟨canonical, pair⟩ := hit
    have fits := (st.registered.frame.run c).fieldValid.toFitsField
    obtain ⟨a, ha, b, hb, collision⟩ :=
      collision_transcript (ctx := (memory st c).ctx) rfl (memory st c).planValid fits canonical canonical pair
    exact ⟨blocks a, List.mem_map.mpr ⟨a, ha, rfl⟩, blocks b, List.mem_map.mpr ⟨b, hb, rfl⟩, collision⟩

variable {Id : Type} (registry : Id → Statement)

def ChainWin (packet : Packet registry) : Prop :=
  ∃ c : Fin 3, (chainPair (chains (packet.2 c))).isSome

theorem chain_win (packet : Packet registry) (c : Fin 3)
    (hit : Application.ChainHit (memory (registry packet.1) c) (packet.2 c)) :
    ChainWin registry packet :=
  ⟨c, (chainPair_iff _).mpr (chain_of_hit _ _ _ hit)⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.chainPair_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.chainPair_sound
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.chain_of_hit
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.chain_win

end
end ProtogaLattice.Akita.Fresh24.Starstream
