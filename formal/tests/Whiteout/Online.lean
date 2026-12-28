import tests.Whiteout.Canonical
import tests.Whiteout.AdaptivePrivacy
import tests.Whiteout.Transcript

/-! # Dependence of canonical messages on earlier rounds -/

namespace Whiteout.Canonical
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1
noncomputable section

structure PublicData where
  owner : Fin 3 → Fin 2
  matrices : Matrices E
  known : Fin 3 → Option (Fin 5) → ℕ → E

def points (t : Trace) (g : Fin 2) : List E :=
  if g = 0 then List.ofFn t.wasm.point else List.ofFn t.interleaving.point

def inputs (data : PublicData) (t : Trace) : Inputs E where
  wasm := t.wasm
  interleaving := t.interleaving
  omega := t.omega
  mu := t.mu
  rho := t.rho
  offsets i j := mle (points t (data.owner i)) (data.known i (some j.succ))
  lane i := mle (points t (data.owner i)) (data.known i none)
  weights i j x := mle (points t (data.owner i)) (fun m => data.matrices i j m x)

variable {B : Fin 2 → DirectBatch E 3 5}

def messages (shape : Shape B) (data : PublicData) (W : ℕ → E) (t : Trace) : Slots E :=
  let p := inputs data t
  let v := prover shape data.matrices W p
  pack v (expected p v)

theorem online (shape : Shape B) (data : PublicData) (W : ℕ → E)
    {a b : Slots E} {x y : Trace} (causal : Transcript.Causal a b x y) (i : Fin 359)
    (prior : ∀ j, j < i → a j = b j) :
    messages shape data W x i = messages shape data W y i := by
  let v := fun t => prover shape data.matrices W (inputs data t)
  have agree (n : ℕ) (le : n ≤ i.val) : Transcript.Agree a b n :=
    fun j hj => prior j (show j.val < i.val from lt_of_lt_of_le hj le)
  have wasm (j : Fin 21) (le : 7 * j.val ≤ i.val) : (v x).wasm j = (v y).wasm j := by
    obtain ⟨h₁, h₂, h₃⟩ := causal.wasmStart
    exact fresh_online _ _ shape.wasm _ _ j h₁ h₂ h₃
      (fun k hk => causal.wasmPoint k (agree _ (by omega)))
  have interleaving (j : Fin 20) (le : 147 + 7 * j.val ≤ i.val) :
      (v x).interleaving j = (v y).interleaving j := by
    obtain ⟨h₁, h₂, h₃⟩ := causal.interleavingStart (agree _ (by omega))
    exact fresh_online _ _ shape.interleaving _ _ j h₁ h₂ h₃
      (fun k hk => causal.interleavingPoint k (agree _ (by omega)))
  have point (le : 287 ≤ i.val) : points x = points y := by
    have wx : x.wasm.point = y.wasm.point :=
      funext fun j => causal.wasmPoint j (agree _ (by omega))
    have ix : x.interleaving.point = y.interleaving.point :=
      funext fun j => causal.interleavingPoint j (agree _ (by omega))
    funext g
    rw [points, points, wx, ix]
  have weights (le : 287 ≤ i.val) : (inputs data x).weights = (inputs data y).weights := by
    simp only [inputs, point le]
  have named (le : 287 ≤ i.val) : (v x).named = (v y).named :=
    named_online W (weights le)
  have main (j : Fin 22) (le : 302 + 2 * j.val ≤ i.val) :
      (v x).quadratic j = (v y).quadratic j := by
    obtain ⟨ω, μ⟩ := causal.named (agree _ (by omega))
    exact main_online W j (weights (by omega)) ω μ
      (fun k hk => causal.main k (agree _ (by omega)))
  have products (le : 287 ≤ i.val) :
      expected (inputs data x) (v x) = expected (inputs data y) (v y) := by
    have offsets : (inputs data x).offsets = (inputs data y).offsets := by
      simp only [inputs, point le]
    funext j
    rw [expected, expected, named le, offsets]
  have evaluation (le : 346 ≤ i.val) : (v x).evaluation = (v y).evaluation := by
    have rho : x.rho = y.rho := funext fun j => causal.main j (agree _ (by omega))
    change mle (List.ofFn x.rho) W = mle (List.ofFn y.rho) W
    rw [rho]
  change pack (v x) (expected (inputs data x) (v x)) i =
    pack (v y) (expected (inputs data y) (v y)) i
  unfold pack
  split_ifs
  · rw [wasm _ (by dsimp; omega)]
  · rw [interleaving _ (by dsimp; omega)]
  · rw [named (by omega)]
  · rw [main _ (by dsimp; omega)]
  · rw [products (by omega)]
  · exact evaluation (by omega)

end
end Whiteout.Canonical
