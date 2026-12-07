import ProtogaLattice.Proofs.Compression.Akita.Query.Coverage

/-!
# Reading the three opening points and values from an Akita root query

Akita d50f700 `fold/root.rs::verify_root` absorbs these public inputs immediately
before the 32-word payload and the eight-byte nonce.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRootKeyView

open CompressedArgument CompressedProfile AkitaRootVerifier AkitaOpeningStatement
open AkitaQueryCoverage AkitaRootSponge LaneAccCodec

abbrev View (p : Profile × Profile) :=
  (Fin key30.numVars → E) × (Fin p.1.numVars → E) × (Fin p.2.numVars → E) × (Fin 3 → E)

def codec (p : Profile × Profile) : Fixed (View p) :=
  (element.vector key30.numVars).pair ((element.vector p.1.numVars).pair
    ((element.vector p.2.numVars).pair (element.vector 3)))

def view (r : Root) : View r.profiles :=
  (r.statement.key.point.get,r.statement.witness.point.get,r.statement.inverse.point.get,
    fun i => (r.statement.requests i).value)

def read (p : Profile × Profile) (key : Bytes) : Option (View p) :=
  let f := codec p
  f.decode ((key.drop (key.length - (f.width + 256 + 8))).take f.width)

theorem point_encoding {n : ℕ} (v : List.Vector E n) :
    (element.vector n).encode v.get = v.val.flatMap element.encode := by
  have list : List.ofFn v.get = v.val := by
    rw [← List.Vector.toList_ofFn,List.Vector.ofFn_get]
    rfl
  change (List.ofFn (fun i => element.encode (v.get i))).flatten = _
  rw [← list,List.flatMap_def,List.map_ofFn]
  rfl

theorem encoded (r : Root) :
    (codec r.profiles).encode (view r) =
      (List.ofFn r.statement.requests).flatMap (fun g => g.point.flatMap element.encode) ++
      (List.ofFn r.statement.requests).flatMap (fun g => element.encode g.value) := by
  change (element.vector _).encode r.statement.key.point.get ++ ((element.vector _).encode r.statement.witness.point.get ++
    ((element.vector _).encode r.statement.inverse.point.get ++ (element.vector 3).encode (fun i => (r.statement.requests i).value))) = _
  rw [point_encoding,point_encoding,point_encoding]
  simp only [Fixed.vector,encodeFn,List.ofFn_succ,List.ofFn_zero,List.flatMap_cons,List.flatMap_nil,
    List.flatten_cons,List.flatten_nil,List.append_nil,List.append_assoc]
  rfl

theorem read_key (session desc : Bytes) (r : Root) (d : Draw) :
    read r.profiles (keyBytes session desc r d) = some (view r) := by
  let front := preamble session desc ++ (List.ofFn r.statement.requests).flatMap
    (fun g => AkitaCommitmentDigest.digest g.commitment)
  let suffix := coefficients.encode r.payload ++ wordBytes 8 d.nonce.val
  have frame : keyBytes session desc r d = front ++ (codec r.profiles).encode (view r) ++ suffix := by
    simp only [front,suffix,encoded,keyBytes,Root.absorbed,List.append_assoc]
  have tail : suffix.length = 256+8 := by
    simp only [suffix,List.length_append,coefficients.size,length_wordBytes]
    rfl
  let f := codec r.profiles
  have size : (front ++ f.encode (view r) ++ suffix).length - (f.width + 256 + 8) = front.length := by
    simp only [List.length_append,f.size,tail]
    omega
  simp only [read,frame]
  change f.decode (((front ++ f.encode (view r) ++ suffix).drop _).take _) = _
  rw [size,List.append_assoc,List.drop_left,List.take_left' (f.size (view r))]
  exact (f.canonical _ _).mpr rfl

def points {p : Profile × Profile} (v : View p) : Fin 3 → List E :=
  ![List.ofFn v.1,List.ofFn v.2.1,List.ofFn v.2.2.1]

theorem view_points (r : Root) (i : Fin 3) : points (view r) i = (r.statement.requests i).point := by
  fin_cases i <;> change List.ofFn (List.Vector.get _) = _
  all_goals rw [← List.Vector.toList_ofFn,List.Vector.ofFn_get]; rfl

def predict (p : Profile × Profile) (tables : Bytes → Fin 3 → ℕ → E) (key : Bytes) : AkitaPoolCount.Weights :=
  match read p key with
  | none => 0
  | some v => fun i => v.2.2.2 i - Compression.Lib.mle (points v i) (tables key i)

theorem predict_key (session desc : Bytes) (r : Root) (d : Draw) (tables : Bytes → Fin 3 → ℕ → E) :
    predict r.profiles tables (keyBytes session desc r d) = discrepancy r (tables (keyBytes session desc r d)) := by
  unfold predict
  rw [read_key]
  funext i
  change _ - Compression.Lib.mle (points (view r) i) _ = _
  rw [view_points]
  rfl

end ProtogaLattice.Exec.IVC.Lane.AkitaRootKeyView
