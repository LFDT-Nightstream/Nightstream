import ProtogaLattice.Proofs.Compression.Batch.ResponseBits
import ProtogaLattice.Proofs.Compression.Batch.Secant
import ProtogaLattice.Proofs.Compression.Batch.Patch
import ProtogaLattice.Proofs.Compression.Batch.Execution

/-! # Arbitrary header strings, public commitment tags and short responses -/

namespace ProtogaLattice.RoK.Batch

open Gates Matrix
open scoped Classical

abbrev Payload (X I : Type) := X × (Fin 9 → I → Code Base)
abbrev Bits := Fin (2^49) → Bool
abbrev Address (X I J : Type) := Header Base Ring64 X I J 17 9
abbrev Serialized (J : Type) := Bits × (Fin 9 → J → TagBits) × (J → TagBits)
abbrev Attempt (J : Type) := Serialized J × ResponseBits J
abbrev SampleSpace (J : Type) := World (Serialized J)
abbrev Producer (J : Type) := SampleSpace J → Attempt J

noncomputable scoped instance (priority := high) serializedEq {J : Type} : DecidableEq (Serialized J) :=
  Classical.typeDecidableEq _

structure Encoding (X I : Type) where
  write : Payload X I → Bits
  parse : Bits → Payload X I
  read_write : Function.LeftInverse parse write

variable {X I J : Type} (enc : Encoding X I)

noncomputable def maskTag (v : Serialized J) (i : Fin 9) (j : J) :=
  readTag (v.2.1 i j)

noncomputable def witnessTag (v : Serialized J) (j : J) := readTag (v.2.2 j)

noncomputable def serialize (H : Address X I J) : Serialized J :=
  (enc.write (H.statement,H.checks), (fun i j => writeTag ((H.commitments j).mask i)),
    (fun j => writeTag (H.commitments j).witness))

noncomputable def decode (v : Serialized J) : Address X I J :=
  ⟨(enc.parse v.1).1,(enc.parse v.1).2,fun j => ⟨fun i => maskTag v i j,witnessTag v j⟩⟩

theorem decode_serialize (H : Address X I J) : decode enc (serialize enc H) = H := by
  simp only [decode,serialize,enc.read_write _,maskTag,witnessTag,read_write_tag]

def Canonical (v : Serialized J) := serialize enc (decode enc v) = v

theorem canonical_iff (v : Serialized J) :
    Canonical enc v ↔ ∃ H, serialize enc H = v := by
  constructor
  · exact fun h => ⟨decode enc v,h⟩
  · rintro ⟨H,rfl⟩
    exact congrArg (serialize enc) (decode_serialize enc H)

theorem address_width [Fintype J] (small : Fintype.card J ≤ 2048) :
    Width (Serialized J) (2^52) := by
  have img := Width.array (ι := J) tag_width
  refine (Width.pair (Width.array (ι := Fin (2^49)) Width.bit)
    (.pair (.array (ι := Fin 9) img) img)).pad ?_
  rw [Fintype.card_fin,Fintype.card_fin]
  omega

def Admitted (A : Producer J) (n : ℕ) : Prop := Build id ∅ A n

theorem Admitted.realize {A : Producer J} {n : ℕ} (h : Admitted A n) (M : Key) :
    ∃ C : OracleComp (Serialized J) Coins (Attempt J),
      C.QueryBound (n / fee) ∧ ∀ O, C.run O = A (M,O) :=
  Build.realize h Function.injective_id M

variable (allowed : X → Prop) (P : X → (J → Column) → I → Base)
  (A : Producer J) (ω : SampleSpace J)

def verify (M : Key) (v : Serialized J) (x : Coins) (y : ResponseBits J) : Prop :=
  (Canonical enc v ∧ writeResponses (readResponses y) = y) ∧
    Check norm64 M allowed P (2^14) (decode enc v) x (readResponses y)

def accepted : Prop :=
  verify enc allowed P ω.1 (A ω).1 (ω.2 (A ω).1) (A ω).2

noncomputable def rerun (b : Coins) := A (patch (fun u => (A u).1) b ω)

def kept (b : Coins) : Prop :=
  (rerun A ω b).1 = (A ω).1 ∧ verify enc allowed P ω.1 (A ω).1 b (rerun A ω b).2

variable {m : ℕ} (T : Fin m → Coins)

def shortfall : Prop := accepted enc allowed P A ω ∧ ¬Enough (kept enc allowed P A ω) T

noncomputable def responses (i : Fin m) := readResponses (rerun A ω (T i)).2

noncomputable def openings (j : J) (i : Fin 9) :=
  Secant.take ω.1 (maskTag (A ω).1 i j) (witnessTag (A ω).1 j) (series T (responses A ω T) i j)

noncomputable def picked (j : J) :=
  Secant.choose ω.1 (witnessTag (A ω).1 j) (openings A ω T j)

noncomputable def readTables (j : J) := (picked A ω T j).value

noncomputable def within (ij : Fin 9 × J) :=
  kernel norm64 ω.1 (maskTag (A ω).1 ij.1 ij.2) (witnessTag (A ω).1 ij.2)
    (series T (responses A ω T) ij.1 ij.2) Base (2^14)

noncomputable def between (ij : Fin 9 × J) :=
  Secant.cross (picked A ω T ij.2) (openings A ω T ij.2 ij.1)

noncomputable def candidates (ij : Fin 9 × J) :=
  if Wins ω.1 (within A ω T ij) then within A ω T ij else between A ω T ij

noncomputable def solution [Fintype J] :=
  scan (Wins ω.1) 0 (Finset.univ.toList.map (candidates A ω T))

theorem no_discrepancy [Fintype J] (no : ¬Wins ω.1 (solution A ω T)) (i : Fin 9) (j : J) :
    ¬Wins ω.1 (within A ω T (i,j)) ∧ ¬Wins ω.1 (between A ω T (i,j)) := by
  have h : ¬Wins ω.1 (candidates A ω T (i,j)) :=
    fun bad => no (scan_spec _ ⟨_,List.mem_map.mpr ⟨(i,j),by simp,rfl⟩,bad⟩)
  unfold candidates at h
  split_ifs at h with ok
  · contradiction
  · exact ⟨ok,h⟩

theorem useful (i : Fin 9) (many : 7 < (values (kept enc allowed P A ω) T i).card) (j : J) :
    Secant.Valid ω.1 (witnessTag (A ω).1 j) (openings A ω T j i) := by
  apply Secant.take_valid
  intro a
  obtain ⟨v,hv,ne⟩ := Finset.exists_mem_ne
    (show 1 < (values (kept enc allowed P A ω) T i).card by omega) a
  obtain ⟨l,hl,rfl⟩ := Finset.mem_image.mp hv
  exact ⟨l,(((Finset.mem_filter.mp hl).2.2.2).2 i).1 j,ne⟩

theorem opening_value (j : J) (i : Fin 9) :
    (openings A ω T j i).value =
      recover norm64 ω.1 (2^14) (decode enc (A ω).1) T (responses A ω T) i j := by
  unfold Secant.value Secant.dx Secant.dy openings Secant.take recover read slope decode
  rfl

theorem original_opening [Fintype J] (deg : ∀ x, Along (P x))
    (ok : accepted enc allowed P A ω) (enough : ¬shortfall enc allowed P A ω T)
    (no : ¬Wins ω.1 (solution A ω T)) :
    (∀ j, P (decode enc (A ω).1).statement (readTables A ω T) j = 0) ∧
    (∀ j, ω.1 *ᵥ readTables A ω T j = witnessTag (A ω).1 j) := by
  obtain ⟨i,hi⟩ := (show Enough (kept enc allowed P A ω) T from
    Classical.byContradiction fun h => enough ⟨ok,h⟩)
  refine ⟨?_,fun j => (Secant.choose_valid ω.1 _ (openings A ω T j) i
    (useful enc allowed P A ω T i hi j)).opens⟩
  have eq : readTables A ω T =
      recover norm64 ω.1 (2^14) (decode enc (A ω).1) T (responses A ω T) i := by
    funext j
    have h := useful enc allowed P A ω T i hi j
    rw [← opening_value enc A ω T j i]
    have agree := Secant.agree (Secant.choose_valid ω.1 _ (openings A ω T j) i h) h
      (no_discrepancy A ω T no i j).2
    exact agree
  rw [eq]
  exact extract norm64 ω.1 allowed P (2^14) (decode enc (A ω).1) T (responses A ω T)
    (point_injective (by decide)) (point_ne_zero (by decide)) (deg _)
    (kept enc allowed P A ω) (fun _ hr => hr.2.2) _ hi (fun j => (no_discrepancy A ω T no i j).1)

end ProtogaLattice.RoK.Batch
