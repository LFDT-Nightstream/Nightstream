import PglEvaluation
import W24Rows
import ProtogaLattice.Proofs.Compression.Fresh.Direct.RunFrame
import NightstreamFPrime.Spec.Compression.Akita.Extract.Compose

/-! The PGL direct-fresh verifier as a public transcript check. The table occurs only in the
bad sets and in the W evaluation authenticated at the opening point. See SuperNeo #296's
`Extract.Uniform.ended_of_bare` for the equal-result case. -/

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Early

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate
open ProtogaLattice.Exec.IVC.HeterogeneousFresh (collect)
open ProtogaLattice.Compression.Lib Polynomial
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "PG" => ProtogaLattice.Compression.Game
local notation "NG" => NightstreamFPrime.Spec.Compression.Game

def game {α : Type} : PG α → NG α
  | .pure v => .pure v
  | @ProtogaLattice.Compression.Game.recv _ M hm next => @NightstreamFPrime.Spec.Compression.Game.recv _ M hm fun m => game (next m)
  | @ProtogaLattice.Compression.Game.draw _ C fc hc bad next => @NightstreamFPrime.Spec.Compression.Game.draw _ C fc hc bad fun c => game (next c)


noncomputable abbrev prefixGame (r : ApplicationRows) (W : Table) :=
  jointGame r.batches small512.group (weights r.frame r.profile small512)
    (fun i => algebraMap (ZMod Memory.fieldModulus) E (W i)) r.profile.wVars

inductive Align {α β : Type} (R : α → β → Prop) : NG α → NG β → Prop
  | done {a b} : R a b → Align R (.pure a) (.pure b)
  | read {M : Type} [Nonempty M] {f : M → NG α} {g : M → NG β} :
      (∀ m, Align R (f m) (g m)) → Align R (.recv M f) (.recv M g)
  | draw {C : Type} [Fintype C] [Nonempty C] {b b' : Finset C} {f : C → NG α} {g : C → NG β} :
      (∀ c, Align R (f c) (g c)) → Align R (.draw C b f) (.draw C b' g)

theorem game_bind {α β : Type} (p : PG α) (f : α → PG β) :
    game (p.bind f) = (game p).bind (fun a => game (f a)) := by
  induction p with
  | pure => rfl
  | recv M _ ih => exact congrArg (NightstreamFPrime.Spec.Compression.Game.recv M) (funext ih)
  | draw C b _ ih => exact congrArg (NightstreamFPrime.Spec.Compression.Game.draw C b) (funext ih)

theorem Align.bind {α β γ δ : Type} {R : α → β → Prop} {S : γ → δ → Prop}
    {p : PG α} {q : PG β} {f : α → PG γ} {g : β → PG δ}
    (h : Align R (game p) (game q)) (ends : ∀ a b, R a b → Align S (game (f a)) (game (g b))) :
    Align S (game (p.bind f)) (game (q.bind g)) := by
  rw [game_bind, game_bind]
  generalize game p = left at h ⊢
  generalize game q = right at h ⊢
  induction h with
  | done relates => exact ends _ _ relates
  | read _ ih => exact .read ih
  | draw _ ih => exact .draw ih

private theorem Align.settle {α β Wire : Type} {R : α → β → Prop} {p : NG α} {q : NG β}
    (h : Align R p q) (read : Reader Wire) (wire : Wire) (index : ℕ) :
    Align R (settle read wire p index) (settle read wire q index) := by
  induction h generalizing index with
  | done ok => exact .done ok
  | read _ ih => exact ih _ _
  | draw stage _ => exact .draw stage

private theorem Align.advance {α β Reply : Type} [Fintype Reply] {R : α → β → Prop}
    {p : NG α} {q : NG β} (h : Align R p q) (reply : Reply) :
    Align R (advance reply p) (advance reply q) := by
  cases h with
  | done ok => exact .done ok
  | read stage => exact .read stage
  | draw stage => exact stage _

private theorem Align.position {α β Wire Reply : Type} [Fintype Reply] {R : α → β → Prop}
    {p : NG α} {q : NG β} (h : Align R p q) (read : Reader Wire) (wire : Wire) (moves : List (Reply × Wire)) :
    Align R (position read p wire moves) (position read q wire moves) := by
  have fold (xs : List (Reply × Wire)) (p : NG α) (q : NG β) (h : Align R p q) :
      Align R (xs.foldl (fun u s => NightstreamFPrime.Spec.Compression.Akita.Extract.settle read s.2 (NightstreamFPrime.Spec.Compression.Akita.Extract.advance s.1 u) 0) p)
        (xs.foldl (fun u s => NightstreamFPrime.Spec.Compression.Akita.Extract.settle read s.2 (NightstreamFPrime.Spec.Compression.Akita.Extract.advance s.1 u) 0) q) := by
    induction xs generalizing p q with
    | nil => exact h
    | cons m _ ih => exact ih _ _ ((h.advance m.1).settle read m.2 0)
  exact fold moves _ _ (h.settle read wire 0)

theorem sumcheck_align {K : Type} [Field K] [Fintype K] [DecidableEq K] (d : ℕ)
    (f g : List K → K[X]) (n : ℕ) (pt : List K) (v : K) :
    Align Eq (game (ProtogaLattice.Compression.Game.sumcheck d f n pt v)) (game (ProtogaLattice.Compression.Game.sumcheck d g n pt v)) := by
  induction n generalizing pt v with
  | zero => exact .done rfl
  | succ n ih =>
    apply Align.read
    intro msg
    dsimp only
    split
    · exact .draw fun c => ih _ _
    · exact .done rfl

theorem batch_align {K : Type} [Field K] [Fintype K] [DecidableEq K] (n d m : ℕ)
    (H F H' F' : Fin m → ℕ → K) (round other : (Fin n → K) → K → K → List K → K[X]) :
    Align Eq (game (batchedFreshGame n d m H F round)) (game (batchedFreshGame n d m H' F' other)) := by
  refine .draw fun α => .draw fun γ => .draw fun β => ?_
  apply Align.bind (sumcheck_align ..)
  rintro r _ rfl
  exact .done rfl

theorem collect_align {k : ℕ} {α : Fin k → Type} (f g : (c : Fin k) → PG (Option (α c)))
    (each : ∀ c, Align Eq (game (f c)) (game (g c))) :
    Align Eq (game (collect k f)) (game (collect k g)) := by
  induction k with
  | zero => exact .done rfl
  | succ k ih =>
    apply Align.bind (each 0)
    rintro (_ | a) _ rfl
    · exact .done rfl
    · apply Align.bind (ih (fun c => f c.succ) (fun c => g c.succ) (fun c => each c.succ))
      rintro _ _ rfl
      exact .done rfl

noncomputable def scalarClaim {k e : ℕ} (w : ℕ) (G : Fin k → Fin e → ℕ → E)
    (v : Fin k → Fin e → E) (place : List E) (value : E) :
    PG (Option (E × E × List E × E)) :=
  .draw E ∅ fun ω => .draw E ∅ fun μ =>
    (ProtogaLattice.Compression.Game.sumcheck 2 (fun _ => 0) w [] (combinedClaim v ω μ)).bind fun
      | none => .pure none
      | some (ρ, finalValue) =>
        .pure (if ρ = place ∧ finalValue = value * mle ρ (combinedG G ω μ)
          then some (ω, μ, ρ, finalValue) else none)

def Includes {T : Type} (left right : Option T) := ∀ a, left = some a → right = some a

theorem scalar_align {k e : ℕ} (w : ℕ) (W : ℕ → E) (G : Fin k → Fin e → ℕ → E)
    (v : Fin k → Fin e → E) (place : List E) (value : E) (opened : mle place W = value) :
    Align Includes (game (scalarClaim w G v place value)) (game (scalarMainGame w k e W G v)) := by
  refine .draw fun ω => .draw fun μ => ?_
  apply Align.bind (sumcheck_align ..)
  rintro (_ | ⟨ρ, finalValue⟩) _ rfl
  · exact .done fun _ => id
  apply Align.done
  split_ifs with checked actual actual
  · exact fun _ => id
  · obtain ⟨rfl, h⟩ := checked
    exact (actual (by rwa [opened])).elim
  · exact fun _ impossible => nomatch impossible
  · exact fun _ => id

open Classical in
noncomputable def publicGame (r : ApplicationRows) (place : List E) (value : E) : PG Bool :=
  let B := r.batches
  let A := weights r.frame r.profile small512
  (collect 2 (freshPart B A 0 r.profile.wVars)).bind fun
    | none => .pure false
    | some results => .recv _ fun named =>
      if ∀ g, (results g).2.2.2.2 = IVC.DirectFresh.terminal (B g) (results g) named then
        (scalarClaim r.profile.wVars (scalarWeights B small512.group A results) named place value).bind fun final =>
          .pure final.isSome
      else .pure false

theorem public_align (r : ApplicationRows) (W : Table) (place : List E) (value : E)
    (opened : mle place (fun i => algebraMap (ZMod Memory.fieldModulus) E (W i)) = value) :
    Align (fun a b : Bool => a = true → b = true)
      (game (publicGame r place value)) (game (prefixGame r W)) := by
  unfold publicGame prefixGame jointGame
  apply Align.bind (collect_align _ _ (fun g => batch_align ..))
  rintro (_ | results) _ rfl
  · exact .done id
  apply Align.read
  intro named
  dsimp only
  split
  · apply Align.bind (scalar_align _ _ _ _ _ _ opened)
    rintro (_ | result) tail incl
    · exact .done fun h => nomatch h
    · exact .done fun _ => by rw [incl result rfl]; rfl
  · exact .done id

local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)

open NightstreamFPrime.Spec.Checkpoint

/-- The application proof obligations of Akita Theorem 10.45 for a W24 root opening. -/
structure ProtocolRows where
  publicGame : List E → E → PG Bool
  prefixGame : Table → PG Bool
  checked : Table → Prop
  aligns : ∀ (W : Table) (place : List E) (value : E),
    mle place (fun i => algebraMap (ZMod Memory.fieldModulus) E (W i)) = value →
      Align (fun a b : Bool => a = true → b = true) (game (publicGame place value)) (game (prefixGame W))
  avoids : ∀ W, (game (prefixGame W)).Avoids fun ok => ok = true → checked W
  staged : ∀ {Coord : Type} [Fintype Coord] [Nonempty Coord] [DecidableEq Coord],
    24 ≤ Fintype.card Coord → ∀ W, Staged (Coord → Replay.CodeSlot E) (game (prefixGame W))
      (List.replicate 75 (32 / (Fintype.card E : ℝ)))

variable {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
local notation "Slot" => Replay.CodeSlot E

def prefixMoves (p : Prefix Wire (Option Coord → Slot) total) :=
  (p.rest.take 75).map fun move => (view move.1, move.2)

/-- Replay the two batched fresh sum-checks and the scalar main sum-check using only the
registered circuit and the claimed W24 opening point and value. -/
def PublicRun (read : Reader Wire) (registered : Wire → ProtocolRows)
    (value : Wire → Fin 1 → E) (place : Wire → Fin 1 → List E)
    (p : Prefix Wire (Option Coord → Slot) total) : Prop :=
  position read (game ((registered (p.wire 0)).publicGame (place (p.wire 75) 0) (value (p.wire 75) 0)))
    (p.wire 0) (prefixMoves p) = .pure true

private theorem Align.of_true {g : NG Bool} (h : Align (fun a b : Bool => a = true → b = true) (.pure true) g) :
    g = .pure true := by
  cases h with
  | done ok => rw [ok rfl]

theorem position_of_public {read : Reader Wire} {registered : Wire → ProtocolRows}
    {key : (g : Fin 1) → Key (root.shape g)} {commit : Wire → (g : Fin 1) → (root.shape g).Payload}
    {value : Wire → Fin 1 → E} {place : Wire → Fin 1 → List E}
    {p : Prefix Wire (Option Coord → Slot) total} {o : Option root.Weak}
    (ran : PublicRun read registered value place p)
    (opened : OpensAt 75 commit value place key (fun _ => 31) p o) :
    position read (game ((registered (p.wire 0)).prefixGame (Batch.tablesOf o 0))) (p.wire 0) (prefixMoves p) =
      .pure true := by
  have eval := congrFun opened.2 0
  simp only [Prefix.wire_take le_rfl] at eval
  have h : mle (place (p.wire 75) 0) (fun i => algebraMap (ZMod Memory.fieldModulus) E (Batch.tablesOf o 0 i)) =
      value (p.wire 75) 0 := by
    unfold mle
    rw [fold_agrees]
    exact eval
  have aligned := ((registered (p.wire 0)).aligns _ _ _ h).position read (p.wire 0) (prefixMoves p)
  unfold PublicRun at ran
  rw [ran] at aligned
  exact aligned.of_true

#audit_axioms ProtogaLattice.Akita.Fresh24.Early.public_align
#audit_axioms ProtogaLattice.Akita.Fresh24.Early.scalar_align
#audit_axioms ProtogaLattice.Akita.Fresh24.Early.collect_align
#audit_axioms ProtogaLattice.Akita.Fresh24.Early.batch_align
#audit_axioms ProtogaLattice.Akita.Fresh24.Early.sumcheck_align
#audit_axioms ProtogaLattice.Akita.Fresh24.Early.Align.bind
#audit_axioms ProtogaLattice.Akita.Fresh24.Early.position_of_public
end ProtogaLattice.Akita.Fresh24.Early

namespace ProtogaLattice.Akita.Fresh24.Early.SixLane

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.IVC.DirectFresh.WholeRun
open ProtogaLattice.Exec.IVC.HeterogeneousFresh (collect)
open ProtogaLattice.Compression.Lib Polynomial
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "PG" => ProtogaLattice.Compression.Game
local notation "NG" => NightstreamFPrime.Spec.Compression.Game

noncomputable abbrev prefixGame (r : Registered) (W : Table) :=
  jointGame r.batches r.small.split.group r.weights
    (fun i => algebraMap (ZMod Memory.fieldModulus) E (W i)) r.profile.wVars

open Classical in
noncomputable def publicGame (r : Registered) (place : List E) (value : E) : PG Bool :=
  let B := r.batches
  let A := r.weights
  (collect r.groups (freshPart B A 0 r.profile.wVars)).bind fun
    | none => .pure false
    | some results => .recv _ fun named =>
      if ∀ g, (results g).2.2.2.2 = IVC.DirectFresh.terminal (B g) (results g) named then
        (scalarClaim r.profile.wVars (scalarWeights B r.small.split.group A results) named place value).bind fun final =>
          .pure final.isSome
      else .pure false

private theorem public_align (r : Registered) (W : Table) (place : List E) (value : E)
    (opened : mle place (fun i => algebraMap (ZMod Memory.fieldModulus) E (W i)) = value) :
    Align (fun a b : Bool => a = true → b = true)
      (game (publicGame r place value)) (game (prefixGame r W)) := by
  unfold publicGame prefixGame jointGame
  apply Align.bind (collect_align _ _ (fun g => batch_align ..))
  rintro (_ | results) _ rfl
  · exact .done id
  apply Align.read
  intro named
  dsimp only
  split
  · apply Align.bind (scalar_align _ _ _ _ _ _ opened)
    rintro (_ | result) tail incl
    · exact .done fun h => nomatch h
    · exact .done fun _ => by rw [incl result rfl]; rfl
  · exact .done id

local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)

open NightstreamFPrime.Spec.Checkpoint

variable {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
local notation "Slot" => Replay.CodeSlot E

def prefixMoves (draws : ℕ) (p : Prefix Wire (Option Coord → Slot) total) :=
  (p.rest.take draws).map fun move => (view move.1, move.2)

/-- Replay the two batched fresh sum-checks and the scalar main sum-check using only the
registered circuit and the claimed W24 opening point and value. -/
def PublicRun (draws : ℕ) (read : Reader Wire) (registered : Wire → Registered)
    (value : Wire → Fin 1 → E) (place : Wire → Fin 1 → List E)
    (p : Prefix Wire (Option Coord → Slot) total) : Prop :=
  position read
      (game (publicGame (registered (p.wire 0)) (place (p.wire draws) 0) (value (p.wire draws) 0)))
    (p.wire 0) (prefixMoves draws p) = .pure true

theorem position_of_public {draws : ℕ} {read : Reader Wire} {registered : Wire → Registered}
    {key : (g : Fin 1) → Key (root.shape g)} {commit : Wire → (g : Fin 1) → (root.shape g).Payload}
    {value : Wire → Fin 1 → E} {place : Wire → Fin 1 → List E}
    {p : Prefix Wire (Option Coord → Slot) total} {o : Option root.Weak}
    (ran : PublicRun draws read registered value place p)
    (opened : OpensAt draws commit value place key (fun _ => 31) p o) :
    position read (game (prefixGame (registered (p.wire 0)) (Batch.tablesOf o 0))) (p.wire 0)
        (prefixMoves draws p) = .pure true := by
  have eval := congrFun opened.2 0
  simp only [Prefix.wire_take le_rfl] at eval
  have h : mle (place (p.wire draws) 0)
      (fun i => algebraMap (ZMod Memory.fieldModulus) E (Batch.tablesOf o 0 i)) =
      value (p.wire draws) 0 := by
    unfold mle
    rw [fold_agrees]
    exact eval
  have aligned := (public_align (registered (p.wire 0)) _ _ _ h).position read (p.wire 0)
    (prefixMoves draws p)
  unfold PublicRun at ran
  rw [ran] at aligned
  exact aligned.of_true

#audit_axioms ProtogaLattice.Akita.Fresh24.Early.SixLane.position_of_public

end ProtogaLattice.Akita.Fresh24.Early.SixLane
