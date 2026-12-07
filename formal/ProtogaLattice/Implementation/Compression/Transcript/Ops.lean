import ProtogaLattice.Spec.Compression.Argument.Syntax
import ProtogaLattice.Implementation.Circuits.Rows.TranscriptParts

/-!
# The standard kind-15 compression transcript on the v1 Poseidon2 duplex

`compress/transcript.rs::{byte_words,tag}` and `pgl-hash/src/{pattern,role,sample}.rs`
specify the byte packing, tag and sample order. Each squeeze yields one chunk of field words.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedTranscript

open CompressedPrefix

inductive Operation where
  | absorb (label : String) (words : List Field)
  | squeezeF (label : String) (count : ℕ)
  | squeezeE (label : String) (count : ℕ)

private def pack : ℕ → List UInt8 → List Field
  | 0, _ => []
  | n+1, bs => Fin.ofNat Params.v1Modulus (wordValue (bs.take 7)) :: pack n (bs.drop 7)

def byteWords (bs : List UInt8) : List Field :=
  Fin.ofNat Params.v1Modulus bs.length :: pack ((bs.length + 6) / 7) bs

theorem byteWords_length (bs : List UInt8) : (byteWords bs).length = 1 + (bs.length + 6) / 7 := by
  have size (n : ℕ) (xs : List UInt8) : (pack n xs).length = n := by
    induction n generalizing xs with
    | zero => rfl
    | succ n ih => simp only [pack, List.length_cons, ih]
  simp only [byteWords, List.length_cons, size, Nat.add_comm]

theorem byteWords_chunk (bs : List UInt8) (i : ℕ) (inside : i < (bs.length + 6) / 7) :
    (byteWords bs)[i+1]? = some (Fin.ofNat Params.v1Modulus (wordValue ((bs.drop (7*i)).take 7))) := by
  have atWord (n : ℕ) (xs : List UInt8) (j : ℕ) (h : j < n) :
      (pack n xs)[j]? = some (Fin.ofNat Params.v1Modulus (wordValue ((xs.drop (7*j)).take 7))) := by
    induction n generalizing xs j with
    | zero => omega
    | succ n ih =>
      cases j with
      | zero => rfl
      | succ j =>
        simp only [pack,List.getElem?_cons_succ,ih (xs.drop 7) j (by omega),List.drop_drop,Nat.mul_succ]
        rw [Nat.add_comm 7]
  exact atWord _ _ _ inside

def extensionValues : List Field → Option (List CompressedArgument.E)
  | [] => some []
  | [_] => none
  | x :: y :: rest => (extensionValues rest).map (⟨x,y⟩ :: ·)

theorem extensionValues_iff (words : List Field) (values : List CompressedArgument.E) :
    extensionValues words = some values ↔ words = values.flatMap Circuit.eElems := by
  induction words using extensionValues.induct generalizing values with
  | case1 => cases values <;> simp [extensionValues,Circuit.eElems]
  | case2 x => cases values <;> simp [extensionValues,Circuit.eElems]
  | case3 x y xs ih =>
    cases values with
    | nil => simp [extensionValues]
    | cons v vs =>
      obtain ⟨re,im⟩ := v
      simp [extensionValues,Option.map_eq_some_iff,ih,Circuit.eElems]
      tauto

def Operation.frame : Operation → Op
  | .absorb label words => ⟨.absorb, labelBytes label, Duplex.bytesOfElems words⟩
  | .squeezeF label count => Duplex.squeezePattern label kindF count
  | .squeezeE label count => Duplex.squeezePattern label kindE count

def Operation.pattern : Operation → Op
  | .absorb label words => Duplex.absorbPattern label words.length
  | .squeezeF label count => Duplex.squeezePattern label kindF count
  | .squeezeE label count => Duplex.squeezePattern label kindE count

theorem pattern_frame (op : Operation) : op.pattern = Duplex.patternOp op.frame := by
  cases op with
  | absorb label words =>
    simp only [Operation.pattern,Duplex.absorbPattern,Duplex.patternOp,Operation.frame,Circuit.length_bytesOfElems]
    congr 2
    omega
  | squeezeF | squeezeE => rfl

def tag (counts : List ℕ) (ops : List Operation) : Field × Field :=
  Duplex.tag "ProtogaLattice/v1/compress/poseidon2" counts (ops.map Operation.pattern)

def Operation.Fits : Operation → Prop
  | .absorb _ _ => True
  | .squeezeF _ count | .squeezeE _ count => count < 2^32

def Operation.sponge : Operation → RoK.SpongeOp Field
  | .absorb _ words => .absorb words
  | .squeezeF _ count => .squeeze count
  | .squeezeE _ count => .squeeze (2 * count)

theorem sponge_frame (op : Operation) (fits : op.Fits) : op.sponge = Duplex.opOf op.frame := by
  cases op with
  | absorb label words =>
    simp only [Operation.sponge,Operation.frame,Duplex.opOf,
      Circuit.elemsOfBytes_bytesOfElems (by decide : Params.v1Modulus ≤ 2^64)]
  | squeezeF label count =>
    simp only [Operation.sponge,Operation.frame,Duplex.opOf,Duplex.squeezePattern,
      Circuit.requested_eq _ fits,show sampleElems kindF = 1 by decide,one_mul]
  | squeezeE label count =>
    simp only [Operation.sponge,Operation.frame,Duplex.opOf,Duplex.squeezePattern,
      Circuit.requested_eq _ fits,show sampleElems kindE = 2 by decide]

/-- Return one chunk per squeeze, in request order, and the final duplex state. -/
def runFrom (state : Duplex.State Params.v1Modulus) (ops : List Operation) :=
  Circuit.opsV state (ops.map Operation.sponge)

def run (counts : List ℕ) (ops : List Operation) : List (List Field) :=
  (runFrom (Duplex.init (tag counts ops)) ops).1

theorem runFrom_frames (state : Duplex.State Params.v1Modulus) (ops : List Operation)
    (fits : ∀ op ∈ ops, op.Fits) :
    runFrom state ops = Circuit.opsV state ((ops.map Operation.frame).map Duplex.opOf) := by
  rw [runFrom, List.map_map]
  exact congrArg _ (List.map_congr_left fun op h => sponge_frame op (fits op h))

def Operation.squeezeWords : Operation → Option ℕ
  | .absorb _ _ => none
  | .squeezeF _ n => some n
  | .squeezeE _ n => some (2*n)

theorem run_lengths (counts : List ℕ) (ops : List Operation) :
    (run counts ops).map List.length = ops.filterMap Operation.squeezeWords := by
  have sizes (rest : List Operation) (state : Duplex.State Params.v1Modulus) :
      (runFrom state rest).1.map List.length = rest.filterMap Operation.squeezeWords := by
    induction rest generalizing state with
    | nil => rfl
    | cons op more ih =>
      cases op <;> simp only [runFrom,List.map_cons,Operation.sponge,Circuit.opsV,List.filterMap_cons,
        Operation.squeezeWords,Circuit.length_squeezeVs]
      all_goals apply_rules [ih,congrArg (List.cons _)]
  exact sizes ops _

theorem state_frames (ops : List Operation) (fits : ∀ op ∈ ops, op.Fits) (counts : List ℕ) :
    (runFrom (Duplex.init (tag counts ops)) ops).2 =
      (Duplex.run Duplex.v1 (tag counts ops) (ops.map Operation.frame)).1 := by
  have state (rest : List Operation) (legal : ∀ op ∈ rest, op.Fits) (st : Duplex.State Params.v1Modulus)
      (last : List Field) : (runFrom st rest).2 = ((rest.map Operation.frame).foldl (Duplex.step Duplex.v1) (st,last)).1 := by
    induction rest generalizing st last with
    | nil => rfl
    | cons op rest ih =>
      have tail := fun j h => legal j (List.mem_cons_of_mem _ h)
      have fit := legal op List.mem_cons_self
      cases op with
      | absorb label words =>
        simpa only [runFrom,List.map_cons,Operation.sponge,Circuit.opsV,Operation.frame,List.foldl_cons,
          Circuit.step_absorb,Circuit.elemsOfBytes_bytesOfElems (by decide : Params.v1Modulus ≤ 2^64)] using
          ih tail (Circuit.absorbS st words) []
      | squeezeF label n =>
        simpa only [runFrom,List.map_cons,Operation.sponge,Circuit.opsV,Operation.frame,Duplex.squeezePattern,
          List.foldl_cons,Circuit.step_squeeze,Circuit.requested_eq _ fit,show sampleElems kindF = 1 by decide,one_mul] using
          ih tail (Circuit.squeezeVs st n).2 (Circuit.squeezeVs st n).1
      | squeezeE label n =>
        simpa only [runFrom,List.map_cons,Operation.sponge,Circuit.opsV,Operation.frame,Duplex.squeezePattern,
          List.foldl_cons,Circuit.step_squeeze,Circuit.requested_eq _ fit,show sampleElems kindE = 2 by decide] using
          ih tail (Circuit.squeezeVs st (2*n)).2 (Circuit.squeezeVs st (2*n)).1
  exact state ops fits _ []

end ProtogaLattice.Exec.IVC.Lane.CompressedTranscript
