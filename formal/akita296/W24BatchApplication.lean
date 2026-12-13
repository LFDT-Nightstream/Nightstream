import W24BatchPair

/-! Akita Theorem 10.45 for two linked WASM pairs and a single interleaving lane. -/

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Pieces.Batches

open NightstreamFPrime.Spec.Compression.Akita NightstreamFPrime.Spec.Compression.Akita.Extract
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.HeterogeneousFresh
open ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
open Early (Align Fits game)

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E
local notation "ε" => 32 / (Fintype.card E : ℝ)
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)

noncomputable section

variable (B : Fin 2 → DirectBatch E 5 5) (owner : Fin 5 → Fin 2)
  (A : Fin 5 → Fin 5 → ℕ → ℕ → E) (W : ℕ → E) (w : ℕ)

def part (g : Fin 2) : Game (Option (BatchedFreshOut E (B g).n)) :=
  let b := B g
  let T := b.columns w W A
  if g = 0 then
    paired b.n b.d b.members (fun j => b.residual (b.lane j) T)
      (fun j => b.residual (b.ccs j) T) (b.rounds T)
  else freshPart B A W w g

open Classical in
def joint : Game Bool :=
  (collect 2 (part B A W w)).bind fun
    | none => .pure false
    | some o => .recv _ fun v =>
        if ∀ g, (o g).2.2.2.2 = IVC.DirectFresh.terminal (B g) (o g) v then
          (scalarMainGame w 5 5 W (scalarWeights B owner A o) v).bind fun main => .pure main.isSome
        else .pure false

open Classical in
def publicGame (place : List E) (value : E) : Game Bool :=
  (collect 2 (part B A 0 w)).bind fun
    | none => .pure false
    | some o => .recv _ fun v =>
        if ∀ g, (o g).2.2.2.2 = IVC.DirectFresh.terminal (B g) (o g) v then
          (Early.scalarClaim w (scalarWeights B owner A o) v place value).bind fun main => .pure main.isSome
        else .pure false

theorem joint_avoids (degrees : ∀ g, (B g).Degree) (routing : ∀ g j, owner ((B g).run j) = g) :
    (joint B owner A W w).Avoids fun ok => ok = true → Cleared B A W w := by
  have orig := jointGame_avoids (w := w) B owner A W degrees routing
  unfold jointGame at orig
  unfold joint
  rw [avoids_bind] at orig ⊢
  simp only [collect] at orig ⊢
  simp only [part, ↓reduceIte, Fin.succ_ne_zero]
  apply paired_avoids
  apply orig.mono
  rintro (_ | results) h <;> exact h

theorem aligns (place : List E) (value : E) (opened : mle place W = value) :
    Align (fun a b : Bool => a = true → b = true)
      (game (publicGame B owner A w place value)) (game (joint B owner A W w)) := by
  have batches (g : Fin 2) :
      Align Eq (game (part B A 0 w g)) (game (part B A W w g)) := by
    unfold part
    dsimp only
    split
    · refine .draw fun x => .draw fun p => ?_
      apply Align.bind (Early.sumcheck_align ..)
      rintro r _ rfl
      exact .done rfl
    · exact Early.batch_align ..
  unfold publicGame joint
  apply Align.bind (Early.collect_align _ _ batches)
  rintro (_ | results) _ rfl
  · exact .done id
  apply Align.read
  intro named
  dsimp only
  split
  · apply Align.bind (Early.scalar_align _ _ _ _ _ _ opened)
    rintro (_ | result) tail incl
    · exact .done fun h => nomatch h
    · exact .done fun _ => by rw [incl result rfl]; rfl
  · exact .done id

structure Schedule : Prop where
  first : (B 0).n = 23
  second : (B 1).n = 21
  degree : (B 0).d ≤ 32
  count : (B 0).members + 1 ≤ 32
  positive : 1 ≤ (B 1).d
  tail : (B 1).n + (B 1).d + (B 1).members ≤ 32

theorem density (s : Schedule B) (degrees : ∀ g, (B g).Degree) :
    (joint B owner A W w).DensityLe ε := by
  classical
  have up {r : ℕ} (h : r ≤ 32) : (r : ℝ) / Fintype.card E ≤ ε :=
    div_le_div_of_nonneg_right (by exact_mod_cast h) (by positivity)
  have each (g : Fin 2) : (part B A W w g).DensityLe ε := by
    fin_cases g
    · have le := s.first.le.trans (by decide : 23 ≤ 32)
      exact_mod_cast paired_density ((B 0).roundTruth ((B 0).columns w W A) (degrees 0)) le s.degree s.count
    · exact (batchedFreshGame_densityLe ((B 1).roundTruth _ (degrees 1)) s.positive).mono (up s.tail)
  unfold joint
  refine densityLe_bind (collect_densityLe 2 _ each)
    (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) ?_
  rintro (_ | o) _
  · trivial
  intro v
  dsimp only
  split
  · exact densityLe_bind (scalarMainGame_densityLe.mono (up (by decide)))
      (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) (fun _ _ => trivial)
  · trivial

theorem fits {Coord : Type} [Fintype Coord] [Nonempty Coord] [DecidableEq Coord]
    (s : Schedule B) (width : w = 24) (enough : 24 ≤ Fintype.card Coord) :
    Fits (Coord → Slot) (joint B owner A W w) 75 := by
  have scalar := exists_fair_field (Coord := Coord) («Slot» := Slot) («E» := E)
  have vector (n) (le : n ≤ 24) := exists_fair_fields (Coord := Coord) («Slot» := Slot) («E» := E) (le.trans enough)
  unfold joint
  apply Early.fits_bind (n := 25 + 24) (k := 26)
  · apply Early.pair_fits
    · change Fits _ _ (23 + 2)
      rw [← s.first]
      exact paired_fits scalar (vector _ (s.first.le.trans (by decide))) (vector 2 (by decide))
    · change Fits _ _ (21 + 3)
      rw [← s.second]
      exact Early.batch_fits scalar (vector _ (s.second.le.trans (by decide))) _ _ _
  · rintro (_ | o)
    · trivial
    intro v
    dsimp only
    split
    · change Fits _ _ (24 + 2 + 0)
      rw [← width]
      exact Early.fits_bind (k := 0) (Early.main_fits scalar ..) fun _ => trivial
    · trivial

def application (s : Schedule B) (width : w = 24)
    (degrees : ∀ g, (B g).Degree) (routing : ∀ g j, owner ((B g).run j) = g) :
    Early.ProtocolRows where
  publicGame := publicGame B owner A w
  prefixGame t := joint B owner A (fun i => algebraMap (ZMod Memory.fieldModulus) E (t i)) w
  checked t := Cleared B A (fun i => algebraMap (ZMod Memory.fieldModulus) E (t i)) w
  aligns _ := aligns _ _ _ _ _
  avoids _ := Early.avoids (joint_avoids _ _ _ _ _ degrees routing)
  staged enough _ := Early.staged (fits _ _ _ _ _ s width enough) (density _ _ _ _ _ s degrees)

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.Batches.joint_avoids
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.Batches.aligns
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.Batches.density
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.Batches.fits

end
end ProtogaLattice.Akita.Fresh24.Pieces.Batches
