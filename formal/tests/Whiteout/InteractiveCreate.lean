import tests.Whiteout.InteractiveBatches

/-! # Interactive create attempts and the masked wire -/

namespace Whiteout.Interactive

open ProtogaLattice.Compression ProtogaLattice.Compression.Lib
open ProtogaLattice.Compression.Game ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.Circuit ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1

local notation "Q" => ProtogaLattice.Params.v1Modulus
local notation "E" => Fq2 Q 2

noncomputable section

variable {n : ℕ}

def batch (b : DirectBatch E 3 5) (len : n = b.n) (A : Matrices E) (W : ℕ → E) :
    Game (FreshTrace n) :=
  let T := b.columns 22 W A
  Game.bind (freshGame (fun j => b.residual (b.lane j) T)
    (fun j => b.residual (b.ccs j) T) (b.rounds T)) fun t =>
      .pure (len.symm ▸ t)

theorem batch_budget (b : DirectBatch E 3 5) (len : n = b.n) (A : Matrices E) (W : ℕ → E)
    (degree : b.Degree) (eight : b.d = 8) (size : n + (1 + (b.members - 1)) ≤ 23) :
    Budget (batch b len A W) (n + (1 + (b.members - 1)) + n * 8) := by
  subst n
  have ht := b.roundTruth (b.columns 22 W A) degree
  rw [eight] at ht
  exact Budget.bind (n := 0) (fresh_budget ht size) fun _ => Budget.pure _

theorem batch_safe (b : DirectBatch E 3 5) (len : n = b.n) (A : Matrices E) (W : ℕ → E) :
    Safe (batch b len A W) (fun t => CreateProfile.freshSafe b A W len t.draw t.tails) := by
  subst n
  refine Safe.bind ⟨fresh_avoids _ _ _⟩ fun _ h => Safe.pure h

structure Attempt where
  W : ℕ → ZMod Q
  pads : Slots E
  draws : CreateDraws
  values : Values E
  auxiliary : Fin 3 → Aux E

def Attempt.wire (a : Attempt) : Slots E := pack a.values a.auxiliary + a.pads

theorem Attempt.decode_wire (a : Attempt) : decode (a.wire - a.pads) = a.values := by
  rw [wire, add_sub_cancel_right, decode_pack]

def weights (owner : Fin 3 → Fin 2) (A : Matrices E) (a : FreshTrace 21) (b : FreshTrace 20) :
    Weights :=
  fun c e x => mle (![List.ofFn a.draw.point, List.ofFn b.draw.point] (owner c)) (fun i => A c e i x)

def finish (W : ℕ → ZMod Q) (pads : Slots E) (a : FreshTrace 21) (b : FreshTrace 20)
    (v : Fin 3 → Named E) (t : MainTrace 22) (aux : Fin 3 → Aux E) (eval : E) : Attempt :=
  ⟨W, pads, ⟨a.draw, b.draw, t.omega, t.mu, t.transcript.point⟩,
    ⟨a.tails, b.tails, v, t.transcript.messages, eval⟩, aux⟩

def run {k g w : ℕ} {B : Fin g → DirectBatch E k 5} (shape : CreateProfile B w)
    (owner : Fin k → Fin g) (A : Fin k → Fin 5 → ℕ → ℕ → E) : Game Attempt := by
  cases shape with
  | @create B first second _ _ =>
    exact .recv (ℕ → ZMod Q) fun W => .recv (Slots E) fun pads =>
      Game.bind (batch (B 0) first A (RegisteredLanes.embedTable W)) fun a =>
      Game.bind (batch (B 1) second A (RegisteredLanes.embedTable W)) fun b =>
      .recv (Fin 3 → Named E) fun named =>
      Game.bind (mainGame 22 (RegisteredLanes.embedTable W) (weights owner A a b) named) fun t =>
      .recv (Fin 3 → Aux E) fun aux => .recv E fun y =>
        .pure (finish W pads a b named t aux y)

theorem run_budget {k g w : ℕ} {B : Fin g → DirectBatch E k 5} (shape : CreateProfile B w)
    (owner : Fin k → Fin g) (A : Fin k → Fin 5 → ℕ → ℕ → E)
    (degree : ∀ i, (B i).Degree) (eight : ∀ i, (B i).d = 8) :
    Budget (run shape owner A) 422 := by
  cases shape with
  | @create B first second wasm inter =>
    have m₀ : (B 0).members = 2 := by simpa using congrArg List.length wasm
    have m₁ : (B 1).members = 1 := by simpa using congrArg List.length inter
    refine Budget.recv fun W => Budget.recv fun _ => ?_
    have firstCost := batch_budget (B 0) first A (RegisteredLanes.embedTable W)
      (degree 0) (eight 0) (by rw [m₀])
    have secondCost := batch_budget (B 1) second A (RegisteredLanes.embedTable W)
      (degree 1) (eight 1) (by rw [m₁]; decide)
    rw [m₀] at firstCost
    rw [m₁] at secondCost
    exact Budget.bind (n := 231) firstCost fun _ => Budget.bind (n := 50) secondCost fun _ =>
      Budget.recv fun _ => Budget.bind (n := 0) (main_budget _ _ _) fun _ =>
        Budget.recv fun _ => Budget.recv fun _ => Budget.pure _

private theorem finished_main (owner : Fin 3 → Fin 2) (A : Matrices E) (table : PublicTable 3)
    (W : ℕ → ZMod Q) (pads : Slots E) (a : FreshTrace 21) (b : FreshTrace 20)
    (v : Fin 3 → Named E) (t : MainTrace 22) (aux : Fin 3 → Aux E) (eval : E)
    (h : GoodMain 22 (omegaBad 22 3 5 (RegisteredLanes.embedTable W) (weights owner A a b) v)
      (muBad 22 3 5 (RegisteredLanes.embedTable W) (weights owner A a b) v)
      (mainTruth 22 (RegisteredLanes.embedTable W) (weights owner A a b)) (combinedClaim v) t) :
    let f := finish W pads a b v t aux eval
    MainGood (f.draws.inputs owner A table) (RegisteredLanes.embedTable W) f.values := by
  exact ⟨h.omega, h.mu, h.rounds⟩

theorem run_safe {k g w : ℕ} {B : Fin g → DirectBatch E k 5} (shape : CreateProfile B w)
    (owner : Fin k → Fin g) (A : Fin k → Fin 5 → ℕ → ℕ → E) (table : PublicTable k) :
    Safe (run shape owner A) (fun a =>
      shape.Good a.draws owner A table (RegisteredLanes.embedTable a.W) a.values) := by
  cases shape with
  | @create B first second _ _ =>
    refine Safe.recv fun W => Safe.recv fun pads =>
      Safe.bind (batch_safe (B 0) first A _) fun a ha =>
      Safe.bind (batch_safe (B 1) second A _) fun b hb =>
      Safe.recv fun v =>
      Safe.bind (main_avoids 22 _ _ _ _) fun t ht =>
      Safe.recv fun aux => Safe.recv fun y => Safe.pure ?_
    exact ⟨ha, hb, finished_main owner A table W pads a b v t aux y ht⟩

end
end Whiteout.Interactive
