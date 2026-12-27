import tests.Whiteout.SparseRows

/-! # Construction of the residual relation -/

namespace Whiteout.Residual

variable {K : Type} [Field K] {n : ℕ}

def powers (init : Affine K) (start ratio : K) (step : Affine K → Fin n → K → Affine K) :
    Affine K :=
  ((List.ofFn id).foldl (fun state i => (step state.1 i state.2, state.2 * ratio))
    (init, start)).1

theorem powers_zero (init : Affine K) (start ratio : K) (step : Affine K → Fin 0 → K → Affine K) :
    powers init start ratio step = init := rfl

theorem powers_succ (init : Affine K) (start ratio : K)
    (step : Affine K → Fin (n + 1) → K → Affine K) :
    powers init start ratio step =
      powers (n := n) (step init 0 start) (start * ratio) ratio (fun c i => step c i.succ) := by
  have order : List.ofFn (id : Fin (n + 1) → Fin (n + 1)) =
      0 :: (List.ofFn (id : Fin n → Fin n)).map Fin.succ := by
    rw [List.map_ofFn, List.ofFn_succ]
    rfl
  simp only [powers, order, List.foldl_cons, List.foldl_map]

def freshStep (wire : Slots K) (claim : Affine K) (a r : K) (t : Tail (Fin 359)) : Affine K :=
  let next := powers claim r r fun c j power => c.addScaled (slot wire (t j)) (power - a)
  next.scale ((1 - a) + (a + a - 1) * r)

def freshClaim (wire : Slots K) (d : Draw K n) (t : Fin n → Tail (Fin 359)) : Affine K :=
  accumulate (constant 0) fun c i => freshStep wire c (d.alpha i) (d.point i) (t i)

def jointClaim (wire : Slots K) (mu omega : K) : Affine K :=
  powers (constant 0) 1 mu fun c i weight =>
    powers c weight omega fun a j v => a.addScaled (slot wire ((decode id).named i j)) v

def mainStep (wire : Slots K) (claim : Affine K) (r : K) (t : Pair (Fin 359)) : Affine K :=
  let next := (claim.scale r).addScaled (slot wire (t 0)) (1 - r - r)
  next.addScaled (slot wire (t 1)) (r * r - r)

def mainClaim (wire : Slots K) (p : Inputs K) (g : K) : Affine K :=
  let init := jointClaim wire p.mu p.omega
  let claim := accumulate init fun c j => mainStep wire c (p.rho j) ((decode id).quadratic j)
  claim.addScaled (slot wire 358) (-g)

def column (wire : Slots K) (x : Named (Fin 359)) (o : Offset K) (j : Fin 4) : Affine K :=
  (slot wire (x j.succ)).addScaled (constant (o j)) 1

def auxiliary (wire : Slots K) (x : Named (Fin 359)) (o : Offset K) (z : Aux (Fin 359)) :
    List (ProductRow K) :=
  [⟨pair wire (x 0) 0 (slot wire (x 0)), [], slot wire (z 0)⟩,
   ⟨pair wire (x 4) (o 3) (column wire x o 3), [], slot wire (z 1)⟩,
   ⟨pair wire (z 1) 0 (slot wire (z 1)), [], slot wire (z 2)⟩,
   ⟨pair wire (z 2) 0 (slot wire (z 1)), [], slot wire (z 3)⟩]

def laneTerms (wire : Slots K) (x : Named (Fin 359)) (o : Offset K) (z : Aux (Fin 359))
    (lane scale gamma : K) : ProductRow K :=
  let g := scale * gamma
  let factor := ((slot wire (z 0)).addScaled (constant 1) (-1)).scale (scale * lane)
  ⟨pair wire (x 0) 0 factor,
    [pair wire (x 1) (o 0) ((column wire x o 1).scale g),
     pair wire (x 4) (o 3) ((slot wire (z 3)).scale g)],
    (column wire x o 2).scale g⟩

def combine (a b : ProductRow K) : ProductRow K :=
  ⟨a.first, a.rest ++ b.first :: b.rest, a.z.addScaled b.z 1⟩

def batch (claim : Affine K) (terms : ProductRow K) : ProductRow K :=
  { terms with z := claim.addScaled terms.z 1 }

def build (p : Inputs K) (eq : Fin 2 → K) (g : K) (wire : Slots K) : Relation K :=
  let x := (decode id).named
  let z := decodeAux id
  let auxRows := fun i => auxiliary wire (x i) (p.offsets i) (z i)
  let lane := fun i => laneTerms wire (x i) (p.offsets i) (z i) (p.lane i)
  let a := lane 0 (eq 0) p.wasm.gamma
  let b := lane 1 (eq 0 * p.wasm.beta) p.wasm.gamma
  let c := lane 2 (eq 1) p.interleaving.gamma
  let first := batch (freshClaim wire p.wasm (decode id).wasm) (combine a b)
  let second := batch (freshClaim wire p.interleaving (decode id).interleaving) c
  ⟨mainClaim wire p g, auxRows 0 ++ auxRows 1 ++ [first] ++ auxRows 2 ++ [second]⟩

def check [DecidableEq K] (p : Inputs K) (eq : Fin 2 → K) (g : K) (pads wire : Slots K) : Bool :=
  (build p eq g wire).check pads

end Whiteout.Residual
