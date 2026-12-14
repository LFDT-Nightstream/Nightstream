import K30ChangeOpeningTower

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1


open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
attribute [local instance] fieldAlgebra K30.quadratic

noncomputable section

abbrev Replies := ℕ → Packet.Word E

variable {α W : Type}

def run (x : Front × Tail) (answers : Replies) (stop : ℕ) : Game α → ℕ → ℕ → Option α
  | .pure a, k, _ => if k = stop then some a else none
  | @Game.recv _ M _ next, k, j =>
    run x answers stop (next (reader.message M (page x k) j)) k (j+1)
  | @Game.draw _ C _ _ _ next, k, _ =>
    if k < stop then
      run x answers stop (next (sample (Coord → Replay.CodeSlot E) C (Extract.view (answers k)))) (k+1) 0
    else none

structure PresentedAt (read : Reader W) (data : W → Msg) (p : Path E W maxStages)
    (x : Front × Tail) (m : Msg) (answers : Replies) : Prop where
  recorded : ∀ k, k < 735 → p.reply k = some (answers k)
  released : ∀ k, k ≤ 735 → data (p.wire k) = visible m k
  counts : ∀ k, 166 ≤ k → k ≤ 734 → read.nonce (p.wire k) = reader.nonce (page x k)
  messages : ∀ k, 167 ≤ k → k ≤ 734 → ∀ (M : Type) [Nonempty M] (j : ℕ),
    read.message M (p.wire k) j = reader.message M (page x k) j

variable {read : Reader W} {data : W → Msg} {p : Path E W maxStages}
  {x : Front × Tail} {m : Msg} {answers : Replies}

theorem PresentedAt.length (a : PresentedAt read data p x m answers) : 735 ≤ p.rest.length := by
  have h := a.recorded 734 (by decide)
  obtain ⟨_,h,_⟩ := Option.map_eq_some_iff.mp h
  exact (List.getElem?_eq_some_iff.mp h).choose

theorem run_eq (a : PresentedAt read data p x m answers) {stop : ℕ}
    (hi : stop ≤ 734) {g : Game α} {k j : ℕ} (lo : 167 ≤ k) (le : k ≤ stop)
    {r : α} (ok : run x answers stop g k j = some r) :
    (((p.rest.take stop).drop k).map fun v => (Extract.view v.1,v.2)).foldl
      (fun game move => settle read move.2 (advance move.1 game) 0)
      (settle read (p.wire k) g j) = .pure r := by
  induction g generalizing k j with
  | pure z =>
    rw [run] at ok
    split at ok
    · cases Option.some.inj ok
      subst k
      simp [settle]
    · contradiction
  | recv M next ih =>
    rw [run] at ok
    rw [settle,a.messages k lo (le.trans hi)]
    exact ih _ lo le ok
  | draw C bad next ih =>
    rw [run] at ok
    split at ok
    next lt =>
      have recorded := a.recorded k (by omega)
      obtain ⟨⟨reply,w⟩,hw,hr⟩ := Option.map_eq_some_iff.mp recorded
      change reply = _ at hr
      subst reply
      have step : p.wire (k+1) = w := by simp only [Prefix.wire,hw]; rfl
      have head : (p.rest.take stop)[k]? = some (answers k,w) := by
        rw [List.getElem?_take_of_lt lt,hw]
      rw [List.drop_eq_getElem_cons (List.getElem?_eq_some_iff.mp head).choose,
        (List.getElem?_eq_some_iff.mp head).choose_spec,List.map_cons,List.foldl_cons,
        settle,advance,← step]
      exact ih _ (by omega) lt ok
    next => contradiction

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.run
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.PresentedAt
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.PresentedAt.length
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.run_eq
