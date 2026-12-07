import ProtogaLattice.Proofs.Compression.Akita.Terminal.Pool.Uniform
import ProtogaLattice.Proofs.Transcript.Duplex.RateSwap

/-!
# Replacing terminal rate bytes while preserving every earlier permutation pair
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPoolPatch

open AkitaTerminalPool AkitaTerminalPoolOrbit AkitaTerminalPoolFields RoK Finset Equiv

private def tapeRates (v : Vector UInt8 (38*136)) (i : Fin 38) (j : Fin 136) : UInt8 :=
  v[i.val*136+j.val]'(by have := i.isLt; have := j.isLt; omega)

def patch (cs : Fin 38 → Capacity) (w : Vector UInt8 8) (u : Vector UInt8 48) (a b : Raw) : Perm State :=
  RateSwap.relabel cs (tapeRates (packed w a u)) (tapeRates (packed w b u))

theorem carries (h : History) (x : State) (cs : Fin 38 → Capacity) (clean : Clean h x cs)
    (w : Vector UInt8 8) (u : Vector UInt8 48) (a b : Raw) (q : Perm State)
    (original : Realizes h x cs w u a q) :
    Realizes h x cs w u b ((patch cs w u a b).permCongr q) := by
  let e := patch cs w u a b
  have kept (pair) (old : pair ∈ h) : e pair.1 = pair.1 ∧ e pair.2 = pair.2 :=
    ⟨RateSwap.fixed cs _ _ _ (fun i => (clean.previous i pair old).1),
     RateSwap.fixed cs _ _ _ (fun i => (clean.previous i pair old).2)⟩
  have start : e x=x := RateSwap.fixed _ _ _ _ clean.initial
  refine ⟨RateSwap.agrees_congr e q h original.1 kept,?_⟩
  have moved := RateSwap.walk_congr e q x 38
  rw [start,original.2] at moved
  apply moved.trans
  unfold trace
  rw [List.map_ofFn]
  apply congrArg List.ofFn
  funext i
  exact RateSwap.selected cs clean.distinct (rates w a u) (rates w b u) i

abbrev Completion (h : History) (x : State) (cs : Fin 38 → Capacity) (w : Vector UInt8 8)
    (u : Vector UInt8 48) (raw : Raw) := {q : Perm State // Realizes h x cs w u raw q}

def between (h : History) (x : State) (cs : Fin 38 → Capacity) (clean : Clean h x cs)
    (w : Vector UInt8 8) (u : Vector UInt8 48) (a b : Raw) :
    Completion h x cs w u a ≃ Completion h x cs w u b where
  toFun q := ⟨(patch cs w u a b).permCongr q.val,carries h x cs clean w u a b q.val q.property⟩
  invFun q := ⟨(patch cs w u b a).permCongr q.val,carries h x cs clean w u b a q.val q.property⟩
  left_inv q := Subtype.ext (by
    change (patch cs w u b a).permCongr ((patch cs w u a b).permCongr q.val) = q.val
    rw [show patch cs w u b a=(patch cs w u a b).symm from RateSwap.reversed ..]
    exact (patch cs w u a b).permCongr.symm_apply_apply q.val)
  right_inv q := Subtype.ext (by
    change (patch cs w u a b).permCongr ((patch cs w u b a).permCongr q.val) = q.val
    rw [show patch cs w u a b=(patch cs w u b a).symm from RateSwap.reversed ..]
    exact (patch cs w u b a).permCongr.symm_apply_apply q.val)

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPoolPatch
