import ProtogaLattice.Spec.Compression.Argument.Syntax
import ProtogaLattice.Proofs.Compression.Akita.Setup.ScheduleCapacity

/-!
# Akita commitment profiles for the six registered kind-15 key30 rows

The frozen profiles are the root group entries in `artifacts/key30_v{27,28,29,30}.aks`.
`compress/akita/verifier.rs::Verifier::verify` checks the profile of each decoded
commitment. Its canonical wire order is Akita d50f700 `akita-types::proof::commitment::write_group`.
The fp64 compression chain terminates at `COMPRESSION_TARGET_BYTES = 256`.

A profile holds the number of polynomials of its group, the second word of the header
(`akita-types/src/proof/commitment.rs`, `write_group`). It is 1 on the six registered rows and
2 on the first commitment of the direct close's map with two tables of `2^25`
(`OpeningPinned.TwoTables.first`).
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedProfile

open CompressedArgument CompressedPrefix

structure Geometry where
  ringElements : ℕ
  positions : ℕ
  blocks : ℕ
  slices : ℕ

structure Matrix where
  dimension : ℕ
  rank : ℕ
  width : ℕ
  bound : ℕ

structure Profile where
  numVars : ℕ
  polynomials : ℕ
  geometry : Geometry
  innerBasisLog : ℕ
  innerDigits : ℕ
  inner : Matrix
  outer : Matrix

private def witness (n : ℕ) (g : Geometry) (width bound outerDimension outerWidth : ℕ) : Profile :=
  ⟨n,1,g,16,4,⟨2048,1,width,bound⟩,⟨outerDimension,1,outerWidth,7⟩⟩

private def w26 := witness 26 ⟨32768,128,256,8⟩ 512 16642998148 128 11264
private def w27 := witness 27 ⟨65536,256,256,8⟩ 1024 16642998148 128 11264
private def w28 := witness 28 ⟨131072,256,512,8⟩ 1024 27380416308 128 22528
private def w29 := witness 29 ⟨262144,512,512,8⟩ 2048 16642998148 128 22528
def key30 := witness 30 ⟨524288,1024,512,4⟩ 4096 16642998148 256 22528

private def v27 : Profile := ⟨27,1,⟨524288,1024,512,2⟩,11,6,⟨256,5,6144,260046724⟩,⟨256,1,28160,7⟩⟩
private def v28 : Profile := ⟨28,1,⟨524288,1024,512,4⟩,13,5,⟨512,3,5120,2080374660⟩,⟨256,1,16896,7⟩⟩
private def v29 : Profile := ⟨29,1,⟨262144,1024,256,2⟩,16,4,⟨2048,1,4096,16642998148⟩,⟨256,1,22528,7⟩⟩
private def v30 : Profile := ⟨30,1,⟨2097152,2048,1024,4⟩,13,5,⟨512,3,10240,2080374660⟩,⟨256,1,33792,7⟩⟩

def catalog : List ((ℕ × ℕ) × (Profile × Profile)) :=
  [((26,27), w26,v27), ((27,28), w27,v28), ((28,29), w28,v29),
   ((29,29), w29,v29), ((29,30), w29,v30), ((30,30), key30,v30)]

theorem catalog_rows : catalog.map Prod.fst = CompressedSchedule.rows := rfl

private def tableDigest : Bytes :=
  [229,166,191,135,11,146,9,169,197,16,162,81,12,203,117,110,
   229,71,157,129,30,58,169,235,53,90,205,66,233,7,71,121]

private def matrixBytes (role : UInt8) (m : Matrix) : Bytes :=
  [2,2,role] ++ tableDigest ++ wordBytes 4 m.dimension ++ wordBytes 8 m.rank ++
    wordBytes 8 m.width ++ wordBytes 16 m.bound

def header (p : Profile) : Bytes :=
  [4] ++ wordBytes 8 p.numVars ++ wordBytes 8 p.polynomials ++ wordBytes 8 p.geometry.ringElements ++
  wordBytes 8 p.geometry.positions ++ wordBytes 8 p.geometry.blocks ++ wordBytes 8 p.geometry.slices ++
  wordBytes 4 p.innerBasisLog ++ wordBytes 8 p.innerDigits ++ matrixBytes 1 p.inner ++
  wordBytes 4 3 ++ wordBytes 8 22 ++ matrixBytes 2 p.outer

theorem header_size (p : Profile) : (header p).length = 215 := by
  simp only [header,matrixBytes,List.length_append,length_wordBytes]
  rfl

def coefficients := word.vector 32

def encode (p : Profile) (xs : Fin 32 → Field) : Bytes := header p ++ coefficients.encode xs

def read (p : Profile) (bs : Bytes) : Option (Fin 32 → Field) :=
  if bs.take 215 = header p then coefficients.decode (bs.drop 215) else none

theorem read_iff (p : Profile) (bs : Bytes) (xs : Fin 32 → Field) :
    read p bs = some xs ↔ bs = encode p xs := by
  constructor
  · intro h
    unfold read at h
    split at h
    · rename_i head
      have tail := (coefficients.canonical _ _).mp h
      rw [encode,← head,tail,List.take_append_drop]
    · contradiction
  · rintro rfl
    rw [read,encode,List.take_left' (header_size p),List.drop_left' (header_size p),ite_eq_left rfl]
    exact (coefficients.canonical ..).mpr rfl

theorem encoded_size (p : Profile) (xs : Fin 32 → Field) : (encode p xs).length = 471 := by
  rw [encode,List.length_append,header_size,coefficients.size]
  rfl

def check {k : ℕ} {steps : Fin k → ℕ} {valid : Bytes → Bool}
    (row : ℕ × ℕ) (arg : Argument steps valid) : Bool :=
  (catalog.lookup row).any fun (w,v) =>
    (read w arg.witnessCommitment.val.2.val).isSome && (read v arg.inverseCommitment.val.2.val).isSome

theorem check_iff {k : ℕ} {steps : Fin k → ℕ} {valid : Bytes → Bool}
    (row : ℕ × ℕ) (arg : Argument steps valid) :
    check row arg = true ↔ ∃ (w v : Profile) (xs ys : Fin 32 → Field), catalog.lookup row = some (w,v) ∧
      arg.witnessCommitment.val.2.val = encode w xs ∧ arg.inverseCommitment.val.2.val = encode v ys := by
  cases h : catalog.lookup row with
  | none => simp [check,h]
  | some ps =>
    obtain ⟨w,v⟩ := ps
    simp [check,h,Option.isSome_iff_exists,read_iff]

end ProtogaLattice.Exec.IVC.Lane.CompressedProfile
