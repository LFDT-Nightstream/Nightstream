import WasmProjection
import EventCompression

open ProtogaLattice.Exec Memory Circuit CreateHistory JointCircuit Lowering.Starstream

namespace JointBridge.Wasm

open private Source column original from scripts.Create.StarstreamSource
open private filter_sum from scripts.Create.SourceEquations
open private rowBase groupBase stepCount from WasmProjection
open private compressionRows from EventCompression

private abbrev Requests := List (Nat × Gate)

private def sorted (f : Linear) : Linear :=
  ⟨f.const, (f.compact.terms.mergeSort (fun u v => u.1 ≤ v.1)).filter (·.2 != 0)⟩

private theorem sorted_eval (z : Memory.Env) (f : Linear) : (sorted f).eval z = f.eval z := by
  have perm := (List.mergeSort_perm f.compact.terms (fun u v => u.1 ≤ v.1)).map
    (fun t => t.2 * z t.1)
  simp only [sorted, Lin.eval, filter_sum]
  rw [perm.sum_eq]
  exact Lin.eval_compact z f

private def normalized (r : Gate) : Gate := ⟨sorted r.a, sorted r.b, sorted r.c, sorted r.s⟩

local instance : DecidableEq Linear := by
  rintro ⟨_, _⟩ ⟨_, _⟩
  exact decidable_of_iff _ (iff_of_eq (Lin.mk.injEq ..)).symm

local instance : DecidableEq Gate := by
  rintro ⟨_, _, _, _⟩ ⟨_, _, _, _⟩
  exact decidable_of_iff _ (iff_of_eq (Row.mk.injEq ..)).symm

private def matchesAt (rows : Rows) (req : Nat × Gate) : Bool :=
  decide ((rows[req.1]?).map original = some (normalized req.2))

private def found (rows : Rows) (qs : Requests) := qs.all (matchesAt rows)

private theorem found_sound {rows : Rows} {qs : Requests} {z : Memory.Env}
    (ok : found rows qs = true) (sat : RowsHold z (rows.toList.map original)) :
    RowsHold z (qs.map Prod.snd) := by
  intro r hr
  obtain ⟨⟨j, gate⟩, mem, rfl⟩ := List.mem_map.mp hr
  have eq : (rows[j]?).map original = some (normalized gate) :=
    of_decide_eq_true (List.all_eq_true.mp ok _ mem)
  have hit : normalized gate ∈ rows.toList.map original := by
    apply List.mem_of_getElem? (i := j)
    rwa [List.getElem?_map, Array.getElem?_toList]
  exact (Row.holds_congr (sorted_eval z gate.a) (sorted_eval z gate.b)
    (sorted_eval z gate.c) (sorted_eval z gate.s)).mp (sat _ hit)

private def start (i : Nat) := 3904 * i + 716 * ((i + 7) / 8)
private def tailStart (i : Nat) := 3904 * i + 716 * (i / 8 + 1)
private def finalBits (i : Nat) := if i+1 = stepCount then 396 else 0
private def bit (x : Linear) : Gate := Row.product x (x - .ofConst 1) 0

private def flags (i : Nat) : Requests :=
  let v := fun k => Lin.var (q := fieldModulus) (rowBase i + k)
  let a := start i
  let b := tailStart i + finalBits i
  let active := tailStart i + (if i+1 = stepCount then 3042 else 2712)
  [(active, bit (v 393)), (active + 1, bit (v 394)), (b + 2817, bit (v 465)),
   (b + 2833, bit (v 485)), (b + 2834, bit (v 486)), (b + 2835, bit (v 487)),
   (b + 2842, bit (v 499)), (b + 2843, bit (v 500)), (b + 2844, bit (v 501)),
   (b + 2845, bit (v 502)),
   (a + 268, Row.equal (v 394 + v 502) (v 393 + v 485)),
   (a + 269, Row.product (v 485) (v 393) 0),
   (a + 270, Row.product (v 486 + v 487) (v 393 - .ofConst 1) 0),
   (a + 271, Row.equal (v 499 + v 500 + v 501 + v 502) (v 487)),
   (a + 300, Row.product (v 465) (v 485) 0)]

private def limb (i : Nat) (j : Fin 4) : Requests :=
  let v := fun k => Lin.var (q := fieldModulus) (rowBase i + k)
  let a := start i
  let b := tailStart i
  let k := j.val
  let en := v 485
  let absorb := v 465
  let saved := v (395+k)
  let chain := v (415+k)
  let prev := v (466+k)
  let next := v (419+k)
  [(a + 283 + 4*k, Row.product en (v (399+k) - chain) 0),
   (a + 284 + 4*k, Row.product (.ofConst 1 - en) (v (399+k) - saved) 0),
   (a + 301 + k, Row.product (v 502) (saved - chain) (prev - chain)),
   (b + 321 + 3*k, Row.product en next 0),
   (b + 322 + 3*k, Row.product absorb (next - .var (groupBase i + 724 + k)) 0),
   (b + 323 + 3*k, Row.product (.ofConst 1 - absorb - en) (next - prev) 0),
   (b + finalBits i + 3892 + k, Row.product absorb (.var (groupBase i + k) - prev) 0)]

private def payloadCol (i : Nat) (k : Fin 8) :=
  rowBase i + (if k.val = 7 then 490 else 423 + k.val)

private def payload (i : Nat) (k : Fin 8) : Requests :=
  [(tailStart i + finalBits i + 3896 + k.val, Row.product (.var (rowBase i + 465))
    (.var (groupBase i + 4 + k.val) - .var (payloadCol i k)) 0)]

private def inputs (i : Nat) : List Linear :=
  List.ofFn (fun j : Fin 4 => Lin.var (groupBase i + j.val)) ++
  List.ofFn (fun j : Fin 8 => Lin.var (groupBase i + 4 + j.val))

private def hashRows (i : Nat) :=
  compressionRows (inputs i) (groupBase i + 12) (fun j => groupBase i + 724 + j.val)

private def hashRequests (i : Nat) : Requests :=
  (hashRows i).zipIdx.map fun (r,j) => (start (i / 8 * 8) + 305 + j, r)

private def stateCols (inside chain saved : Nat) : List (Nat × Nat) :=
  [(30, inside)] ++ List.ofFn (fun j : Fin 4 => (22 + j.val, chain + j.val)) ++
    List.ofFn (fun j : Fin 4 => (39 + j.val, saved + j.val))

private def links (i : Nat) : Requests :=
  let a := rowBase i
  let b := rowBase (i+1)
  let link := fun pos x y => (2045068 + 47*i + pos, Row.equal (.var (a+x)) (.var (b+y)))
  [link 30 394 393] ++ List.ofFn (fun j : Fin 4 => link (22+j.val) (419+j.val) (415+j.val)) ++
    List.ofFn (fun j : Fin 4 => link (39+j.val) (399+j.val) (395+j.val))

private def pins (last : Bool) : Requests :=
  let base := rowBase (if last then stepCount - 1 else 0)
  let app := if last then 466991 else 466944
  let cols := if last then stateCols 394 419 399 else stateCols 393 415 395
  cols.map fun (pos,k) => (2069086 + 2*pos + last.toNat,
    Row.product (.var (app+pos)) (.ofConst 1) (.var (base+k)))

private def checkPins (l : Layout) (s : Source) : Bool :=
  l.width == 47 && (List.range l.width).all fun pos =>
    column s (466944 + pos) == pos && column s (466991 + pos) == l.width + pos

private def checkTemplate (rows : Rows) : Bool :=
  found rows (pins false) && found rows (pins true) &&
  (List.range (stepCount - 1)).all (fun i => found rows (links i)) &&
  (List.range (stepCount / 8)).all (fun group => found rows (hashRequests (group * 8))) &&
  (List.range stepCount).all fun i => found rows (flags i) &&
    (List.finRange 4).all (fun j => found rows (limb i j)) &&
    (List.finRange 8).all (fun k => found rows (payload i k))

end JointBridge.Wasm
