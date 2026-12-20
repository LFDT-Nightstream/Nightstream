import W24Factored
import W24LinkRun
import NightstreamFPrime.Spec.Compression.Akita.Extract.Page

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.Factored
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open W24Link (Coord Reply drive)
open ProtogaLattice.Exec

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2


noncomputable section

abbrev Message (D : Type) := Page D E 4 33 3029804899
abbrev CanPack := Cell.Sendable E 33 3029804899

def count : List Move → ℕ
  | [] => 0
  | .draw _ :: rest => count rest + 1
  | .recv _ :: rest => count rest

variable {D Wire α : Type}

def inputs {Slot : Type} (moves : List (Reply Slot × Wire)) :=
  moves.map fun m => (view m.1, m.2)

theorem drive_path {Slot : Type} [Fintype Slot] (read : Reader Wire) (g : Game α) (moves : List (Reply Slot × Wire))
    (w : Wire) (i : ℕ) (result : α) :
    drive read moves (settle read w g i) = some result ↔
      g.Runs (pathOf read g w i (inputs moves)) result ∧
        count (pathOf read g w i (inputs moves)) = moves.length := by
  induction g generalizing w i moves with
  | pure a =>
    cases moves <;> simp [settle, drive, pathOf, count, Game.Runs]
  | recv M next ih =>
    simp only [settle, pathOf, Game.Runs, cast_eq, exists_const, count]
    exact ih (read.message M w i) moves w (i + 1)
  | draw C bad next ih =>
    cases moves with
    | nil => simp [settle, drive, inputs, pathOf, Game.Runs]
    | cons m rest =>
      obtain ⟨reply, page⟩ := m
      simp only [settle, drive, inputs, List.map_cons, pathOf, Game.Runs, cast_eq,
        exists_const, count, List.length_cons, Nat.add_right_cancel_iff]
      exact ih _ _ _ _

inductive Layout (Slot : Type) [Fintype Slot] : List Move → ℕ → ℕ → ℕ → Prop
  | done (i : ℕ) : Layout Slot [] 0 i i
  | recv {M : Type} {path : List Move} {n i j : ℕ} (message : M)
      (space : i < 4) (fits : CanPack M message)
      (rest : Layout Slot path n (i+1) j) : Layout Slot (.recv message :: path) n i j
  | draw {C : Type} [Fintype C] [Nonempty C] {path : List Move} {n i j : ℕ} (c : C)
      (fair : ∃ f : (Coord → Slot) → C, Fair f)
      (rest : Layout Slot path n 0 j) : Layout Slot (.draw c :: path) (n+1) i j

namespace Layout

variable {Slot : Type} [Fintype Slot] [Nonempty Slot] {path tail : List Move} {n m i j k : ℕ}

omit [Nonempty Slot] in
theorem append (h : Layout Slot path n i j) (rest : Layout Slot tail m j k) :
    Layout Slot (path ++ tail) (n + m) i k := by
  induction h with
  | done => rw [Nat.zero_add]; exact rest
  | recv msg space fits _ ih => exact .recv msg space fits (ih rest)
  | draw c fair _ ih => rw [Nat.succ_add]; exact .draw c fair (ih rest)

omit [Nonempty Slot] in
theorem length (h : Layout Slot path n i j) : count path = n := by
  induction h with
  | done => rfl
  | recv _ _ _ _ ih => exact ih
  | draw _ _ _ ih => exact congrArg Nat.succ ih

theorem bundle (h : Layout Slot path n i j) (data : D) {g : Game α} {result : α}
    (runs : g.Runs path result) :
    ∃ (sent : List Sent) (moves : List (Reply Slot × Message D)),
      sent.length ≤ 4 - i ∧ (∀ letter ∈ sent, CanPack letter.M letter.message) ∧
      moves.length = n ∧
      (∀ move ∈ moves, move.2.data = data ∧ Page.read.nonce move.2 < responseTries) ∧
      ∀ w : Message D, (∀ (place : ℕ) (inside : place < sent.length),
        @Reader.message _ Page.read sent[place].M sent[place].inhabited w (i + place) =
          sent[place].message) →
        pathOf Page.read g w i (inputs moves) = path := by
  induction h generalizing g with
  | done =>
    cases g with
    | pure => exact ⟨[], [], Nat.zero_le _, by simp, rfl, by simp, fun _ _ => rfl⟩
    | recv | draw => exact runs.elim
  | @recv M path n i j msg space fits rest ih =>
    cases g with
    | pure | draw => exact runs.elim
    | recv M' next =>
      obtain ⟨rfl, runs⟩ := runs
      obtain ⟨sent, moves, short, each, length, held, present⟩ := ih runs
      refine ⟨⟨M, msg⟩ :: sent, moves, by rw [List.length_cons]; omega, ?_, length, held, ?_⟩
      · intro letter mem
        rcases List.mem_cons.mp mem with rfl | mem
        · exact fits
        · exact each _ mem
      · intro w reads
        have head : Page.read.message M w i = msg := reads 0 (Nat.succ_pos _)
        rw [pathOf, head]
        exact congrArg (List.cons (.recv msg)) (present w fun place inside => by
          have atPlace := reads (place + 1) (Nat.succ_lt_succ inside)
          rwa [show i + (place + 1) = i + 1 + place by omega] at atPlace)
  | @draw C finite inhabited path n i j c fair rest ih =>
    cases g with
    | pure | recv => exact runs.elim
    | @draw C' finite' _ bad next =>
      obtain ⟨rfl, runs⟩ := runs
      obtain rfl : finite = finite' := Subsingleton.elim _ _
      obtain ⟨sent, moves, short, each, length, held, present⟩ := ih runs
      have car : Carries CanPack 4 Page.read (fun w : Message D => w.data) :=
        Page.carries id Function.surjective_id
      obtain ⟨w, hw, low, reads⟩ := car data sent short each
      obtain ⟨look, sampled⟩ := sample_surjective fair c
      let reply : Reply Slot := fun o => look (o.getD 0)
      refine ⟨[], (reply, w) :: moves, Nat.zero_le _, by simp, by simp [length], ?_, ?_⟩
      · intro move mem
        rcases List.mem_cons.mp mem with rfl | mem
        · exact ⟨hw, low⟩
        · exact held _ mem
      · intro first _
        rw [inputs, List.map_cons, pathOf]
        change Move.draw (sample (Coord → Slot) C look) ::
          pathOf Page.read (next (sample (Coord → Slot) C look)) w 0 (inputs moves) = _
        rw [sampled]
        exact congrArg (List.cons (.draw c)) (present w fun pos inside => by
          rw [Nat.zero_add]; exact reads _ inside)

end Layout

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.drive_path
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Layout.bundle
end
end ProtogaLattice.Akita.Fresh24.Factored
