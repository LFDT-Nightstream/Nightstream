import ProtogaLattice.Spec.IVC.Scheme.Construction2

/-! # Consecutive Construction 2 transitions with shared running and fresh instances -/

namespace ProtogaLattice.RoK.Batch

open Protocols.IVC

structure Boundary (T : Types) where
  state : T.State
  running : T.Running
  fresh : T.Fresh

structure Trace (T : Types) where
  last : Fin 64
  boundary : Fin 65 → Boundary T
  proof : Fin 64 → T.Proof

namespace Trace

variable {T : Types} (H : Trace T)

def count := H.last.val + 1
def start := (H.boundary 0).state
def finish := (H.boundary H.last.succ).state
def before (i : Fin 64) := H.boundary i.castSucc
def after (i : Fin 64) := H.boundary i.succ

variable (S : Scheme T)

def input (i : Fin 64) (w : T.Witness) : Input T :=
  ⟨S.key, i.val, H.start, (H.before i).state, (H.before i).running,
    (H.before i).fresh, w, H.proof i⟩

def output (i : Fin 64) : Output T :=
  ⟨(H.after i).state, (H.after i).running, S.out (H.after i).fresh⟩

def Checked : Prop :=
  ∀ i ≤ H.last,
    if i.val = 0 then (H.after i).running = S.default
    else S.verify S.key (i.val - 1) (H.before i).running (H.before i).fresh (H.proof i) =
      some (H.after i).running

def StepOpening (R : Relations T) (i : Fin 64) (v : T.FreshWitness) : Prop :=
  R.fresh (H.after i).fresh v ∧
  (R.read v).1 = H.input S i (R.read v).1.witness ∧
  S.step (H.before i).state (R.read v).1.witness = (H.after i).state

def OpensTrace (R : Relations T) (V : Fin 64 → T.FreshWitness) : Prop :=
  ∀ i ≤ H.last, R.fresh (H.after i).fresh (V i) ∧
    R.read (V i) = (H.input S i (R.read (V i)).1.witness, H.output S i) ∧
    S.Transition (H.input S i (R.read (V i)).1.witness) (H.output S i)

theorem joined (R : Relations T) (sound : S.CircuitSound R) (checked : H.Checked S)
    (V : Fin 64 → T.FreshWitness) (links : ∀ i ≤ H.last, H.StepOpening S R i (V i)) :
    H.OpensTrace S R V := by
  intro i hi
  obtain ⟨fresh,inp,step⟩ := links i hi
  obtain ⟨tr,digest⟩ := sound _ _ fresh
  rw [inp] at tr
  have running : (R.read (V i)).2.runningNext = (H.after i).running := by
    have hv := checked i hi
    rcases tr.2.2.2 with ⟨zero,_,base⟩ | ⟨pos,_,verified⟩
    · rw [ite_eq_left (show i.val = 0 from zero)] at hv
      exact base.trans hv.symm
    · rw [ite_eq_right (Nat.ne_of_gt (show 0 < i.val from pos))] at hv
      exact Option.some.inj (verified.symm.trans hv)
  have next : (R.read (V i)).2 = H.output S i := by
    have hz := tr.2.1.trans step
    unfold output
    rw [← hz,← running,digest]
  exact ⟨fresh,Prod.ext inp next,next ▸ tr⟩

def advice (W : Fin 64 → T.Witness) (n : ℕ) : List T.Witness :=
  (List.range n).map fun j => W (Fin.ofNat 64 j)

theorem valid_append {z : T.State} {ws : List T.Witness} {w : T.Witness}
    (valid : S.ValidRun z ws) (step : S.valid (ws.foldl S.step z) w) :
    S.ValidRun z (ws ++ [w]) := by
  induction ws generalizing z with
  | nil => exact ⟨step,trivial⟩
  | cons v vs ih => exact ⟨valid.1,ih valid.2 step⟩

theorem prefix_valid (W : Fin 64 → T.Witness)
    (tr : ∀ i ≤ H.last, S.Transition (H.input S i (W i)) (H.output S i))
    (n : ℕ) (le : n ≤ H.count) :
    S.ValidRun H.start (advice W n) ∧
    (advice W n).foldl S.step H.start =
      (H.boundary ⟨n, by unfold count at le; omega⟩).state := by
  induction n with
  | zero => exact ⟨trivial,rfl⟩
  | succ n ih =>
    have small : n < 64 := by unfold count at le; omega
    let i : Fin 64 := ⟨n,small⟩
    obtain ⟨valid,endpoint⟩ := ih (by omega)
    have h := tr i (show n ≤ H.last.val from Nat.le_of_succ_le_succ le)
    have eq : Fin.ofNat 64 n = i := Fin.ext (Nat.mod_eq_of_lt small)
    rw [advice,List.range_succ,List.map_append,List.map_singleton,eq]
    constructor
    · apply valid_append S valid
      rw [endpoint]
      exact h.1
    · rw [List.foldl_append,List.foldl_cons,List.foldl_nil]
      change S.step ((advice W n).foldl S.step H.start) (W i) = _
      rw [endpoint]
      exact h.2.1.symm

def witnesses (R : Relations T) (V : Fin 64 → T.FreshWitness) : List T.Witness :=
  advice (fun i => (R.read (V i)).1.witness) H.count

theorem history (R : Relations T) (V : Fin 64 → T.FreshWitness) (ok : H.OpensTrace S R V) :
    let ws := H.witnesses R V
    ws.length = H.count ∧ S.ValidRun H.start ws ∧ ws.foldl S.step H.start = H.finish :=
  ⟨by simp [witnesses,advice], H.prefix_valid S _ (fun i hi => (ok i hi).2.2) H.count le_rfl⟩

end Trace
end ProtogaLattice.RoK.Batch
