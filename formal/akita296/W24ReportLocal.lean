import Extraction

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24.Meter
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract

def Local {Addr Point Coord Slot Proof Cert Break Cand Key Witness : Type}
    (c : Structure Addr Point Coord Slot Proof Cert Break Cand Key Witness) : Prop :=
  ∀ (level : ℕ) (coords : List Coord), c.kind level = .indexed coords →
    ∀ reference f g, (∀ i ∈ coords, f i = g i) →
      c.combine level reference f = c.combine level reference g

variable {Wire Coord Slot : Type} {total : ℕ} [Fintype Slot] [Nonempty Slot]
  {accept : Prefix Wire (Option Coord → Slot) total → Prop}

theorem terminal_local {S : Shape} {E : Type} [CommRing E] [Module Zq E] {route : Route}
    {L : Terminal S E Wire Coord Slot total route} : Local (L.body accept) := by
  intro level coords kind ref f g same
  simp only [Terminal.body] at kind ⊢
  split at kind
  · cases kind
    have eq (i : Fin S.blocks) : f (L.slot i) = g (L.slot i) :=
      same _ (List.mem_map.mpr ⟨i, List.mem_finRange _, rfl⟩)
    simp only [Terminal.fork, eq]
  · contradiction

variable [Fintype Coord] [DecidableEq Coord] {Inner BreakT CandT KeyT WitT : Type}
  {tail : Structure (Address Wire total) (Prefix Wire (Option Coord → Slot) total)
    (Option Coord) Slot (ℕ → Wire) Inner BreakT CandT KeyT WitT}

theorem segment_local {Result Cand : Type} {G : Segment Wire Coord Slot Result Cand total}
    {source : Inner → Cand} {clash : Inner → Inner → BreakT}
    {relation : Prefix Wire (Option Coord → Slot) total → WitT → Prop}
    (h : Local tail) : Local (G.over accept tail source clash relation) := by
  intro level coords kind
  simp only [Segment.over, Segment.kind] at kind
  split at kind
  · split at kind <;> contradiction
  · exact h level coords kind

theorem tier_local {Block : Type} [Fintype Block] {Ring : Block → Type}
    [∀ b, Zero (Ring b)] {Stmt Brk Wit Weak Result Source : Type}
    {T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source}
    {source : Inner → Source} {clash : Inner → Inner → BreakT}
    (h : Local tail) : Local (T.over accept tail source clash) := by
  have mid : Local (T.segment.over accept tail source clash (fun _ _ => True)) := segment_local h
  intro level coords kind ref f g same
  simp only [Tier.over, Tier.fork] at kind ⊢
  split at kind
  · rename_i early
    cases kind
    have eq (b : Block) : f (T.block b) = g (T.block b) :=
      same _ (List.mem_map.mpr ⟨b, by simp, rfl⟩)
    simp only [ite_eq_left early, Tier.combine, eq]
  · rename_i late
    rw [ite_eq_right late, ite_eq_right late]
    exact congrArg _ (mid level coords kind _ _ _ fun i hi => congrArg _ (same i hi))

end ProtogaLattice.Akita.Fresh24.W24.Meter
