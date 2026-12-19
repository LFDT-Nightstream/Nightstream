import W24Application
import W24LinkExample
import NightstreamFPrime.Spec.Compression.Akita.Extract.Present

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.Starstream

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate
open ProtogaLattice.Exec.IVC.HeterogeneousFresh (collect)
open ProtogaLattice.Compression.Lib Polynomial
open W24Link (Coord Reply Send drive Moves)

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E
local notation "PG" => ProtogaLattice.Compression.Game
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := challengeDegreeTwo

noncomputable section

/-- A path through the application game with a fixed number of challenges
and the starting and ending cell indices within the current wire page. -/
inductive Walk {α : Type} : PG α → ℕ → ℕ → ℕ → α → Prop
  | done (a : α) (i : ℕ) : Walk (.pure a) 0 i i a
  | recv {M : Type} [Nonempty M] {next : M → PG α} {i j n : ℕ} {a : α}
      (message : M) (space : i < 4) (fits : Send E M message)
      (rest : Walk (next message) n (i + 1) j a) :
      Walk (.recv M next) n i j a
  | draw {C : Type} [Fintype C] [Nonempty C] {bad : Finset C} {next : C → PG α}
      {i j n : ℕ} {a : α} (c : C) (fair : ∃ f : (Coord → Slot) → C, Fair f)
      (rest : Walk (next c) n 0 j a) : Walk (.draw C bad next) (n + 1) i j a

variable {α β Wire D : Type} {g : PG α} {i j k n m : ℕ} {a : α} {b : β}

theorem Walk.bind {next : α → PG β} (p : Walk g n i j a) (q : Walk (next a) m j k b) :
    Walk (g.bind next) (n + m) i k b := by
  induction p with
  | done => rw [Nat.zero_add]; exact q
  | recv msg space fits _ ih => exact .recv msg space fits (ih q)
  | draw c fair _ ih =>
    rw [Nat.succ_add]
    exact .draw c fair (ih q)

theorem Walk.bundle {read : Reader Wire} {d : Wire → D}
    (p : Walk g n i j a) (car : Carries (Send E) 4 read d) (data : D) :
    ∃ (sent : List Sent) (moves : Moves Wire Slot),
      sent.length ≤ 4 - i ∧ (∀ letter ∈ sent, Send E letter.M letter.message) ∧
      moves.length = n ∧
      (∀ move ∈ moves, d move.2 = data ∧ read.nonce move.2 < responseTries) ∧
      ∀ wire, (∀ (place : ℕ) (inside : place < sent.length),
        @Reader.message _ read sent[place].M sent[place].inhabited wire (i + place) =
          sent[place].message) →
        drive read moves (settle read wire (Early.game g) i) = some a := by
  induction p with
  | done => exact ⟨[], [], Nat.zero_le _, by simp, rfl, by simp, fun _ _ => rfl⟩
  | @recv M _ next i j n a message space fits rest ih =>
    obtain ⟨sent, moves, short, each, length, dataEq, run⟩ := ih
    refine ⟨⟨M, message⟩ :: sent, moves, by rw [List.length_cons]; omega, ?_,
      length, dataEq, fun wire reads => ?_⟩
    · intro letter mem
      rcases List.mem_cons.mp mem with rfl | mem
      · exact fits
      · exact each _ mem
    · have head : read.message M wire i = message := reads 0 (Nat.succ_pos _)
      change drive read moves
        (settle read wire (Early.game (next (read.message M wire i))) (i + 1)) = _
      rw [head]
      exact run wire fun place inside => by
        have atPlace := reads (place + 1) (Nat.succ_lt_succ inside)
        rwa [show i + (place + 1) = i + 1 + place by omega] at atPlace
  | @draw C _ _ bad next i j n a c fair rest ih =>
    obtain ⟨sent, moves, short, each, length, dataEq, run⟩ := ih
    obtain ⟨wire, held, low, reads⟩ := car data sent short each
    obtain ⟨look, sampled⟩ := sample_surjective fair c
    let reply : Reply Slot := fun o => look (o.getD 0)
    refine ⟨[], (reply, wire) :: moves, Nat.zero_le _, by simp, by simp [length],
      ?_, fun _ _ => ?_⟩
    · intro move mem
      rcases List.mem_cons.mp mem with rfl | mem
      · exact ⟨held, low⟩
      · exact dataEq _ mem
    · change drive read moves
        (settle read wire (Early.game (next (sample (Coord → Slot) C look))) 0) = _
      rw [sampled]
      exact run _ fun pos inside => by rw [Nat.zero_add]; exact reads _ inside

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Walk.bundle
end
end ProtogaLattice.Akita.Fresh24.Starstream
