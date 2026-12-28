import ProtogaLattice.Implementation.Compression.Transcript.Replay

/-!
# Canonical kind-17 v1 files for one-step joint lanes

DR-034 and DR-038. The caller registers the lanes and their batch layout. Every
lane in this profile has four public input words and five named evaluations.
Each fresh message carries seven coefficients and each main message carries two
(`lifecycle/compressed/codec.rs::CompressedFinalProof::from_bytes`).
-/

namespace ProtogaLattice.Exec.IVC.Lane.DirectFile

open CompressedArgument CompressedTranscript

structure Profile where
  rounds : List ℕ
  witnessVars : ℕ
  commitmentBytes : ℕ

/-- The native Small create groups the two WASM runs together and the interleaving separately.
The row is the direct W23 selection of `compress/akita/schedule.rs::fresh_profile`. -/
def live : Profile := ⟨[22,21],23,471⟩

def w23 : CompressedProfile.Profile :=
  ⟨23,⟨4096,64,64,8⟩,16,4,⟨2048,1,256,16642998148⟩,⟨128,1,2816,7⟩⟩

def valid23 (bs : Bytes) : Bool := (CompressedProfile.read w23 bs).isSome

theorem valid23_iff (bs : Bytes) :
    valid23 bs = true ↔ ∃ xs, bs = CompressedProfile.encode w23 xs := by
  simp only [valid23,Option.isSome_iff_exists,CompressedProfile.read_iff]

def header : Bytes := [80, 71, 76, 17, 1]

structure File (k : ℕ) (p : Profile) (valid : Bytes → Bool) where
  input : Fin k → CompressedPrefix.State
  fresh : Fin p.rounds.sum → Chunk 7
  named : Fin k → Chunk 5
  witnessCommitment : CommitmentBlob valid
  main : Rounds 2
  witnessValue : E
  opening : Blob

def codec (k : ℕ) (p : Profile) (valid : Bytes → Bool) : Codec (File k p valid) :=
  let inputs := fixed ((word.vector 4).vector k)
  let fresh := fixed ((element.vector 7).vector p.rounds.sum)
  let named := fixed ((element.vector 5).vector k)
  let fields := inputs.pair <| fresh.pair <| named.pair <| (commitment valid).pair <|
    (roundList 2).pair <| (fixed element).pair blob
  fields.transport {
    toFun := fun ⟨i,f,n,w,r,y,o⟩ => ⟨i,f,n,w,r,y,o⟩
    invFun := fun a => ⟨a.input,a.fresh,a.named,a.witnessCommitment,a.main,a.witnessValue,a.opening⟩
    left_inv := fun _ => rfl
    right_inv := fun _ => rfl }

variable {k : ℕ} (p : Profile) (valid : Bytes → Bool)
  (st : Fin k → CompressedPrefix.Statement)

def read (bs : Bytes) : Option (File k p valid) := do
  guard (bs.take header.length == header)
  guard (0 < k ∧ ∀ i, (st i).steps = 1)
  let f ← (codec k p valid).exact (bs.drop header.length)
  guard (f.main.1.val = p.witnessVars ∧ f.witnessCommitment.val.1.val = p.commitmentBytes)
  return f

theorem canonical (bs : Bytes) (f : File k p valid) :
    read p valid st bs = some f ↔
      bs = header ++ (codec k p valid).encode f ∧ (0 < k ∧ ∀ i, (st i).steps = 1) ∧
      f.main.1.val = p.witnessVars ∧ f.witnessCommitment.val.1.val = p.commitmentBytes := by
  constructor
  · intro ok
    obtain ⟨_,ha,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,hb,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨file,hc,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,hd,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases Option.some.inj ok
    simp only [guard,Option.ite_none_right_eq_some,pure,failure,beq_iff_eq] at ha hb hd
    refine ⟨?_,hb.1,hd.1⟩
    rw [← List.take_append_drop header.length bs,ha.1,((codec k p valid).exact_iff ..).mp hc]
  · rintro ⟨rfl,hk,hs⟩
    simp [read,hk,hs,((codec k p valid).exact_iff ..).mpr rfl]

theorem trailing (f : File k p valid) (tail : Bytes) (nonempty : tail ≠ []) :
    read p valid st (header ++ (codec k p valid).encode f ++ tail) = none := by
  simp [read,List.append_assoc, (codec k p valid).trailing f tail nonempty]

def runWords (pp : CompressedPrefix.State) (s : CompressedPrefix.Statement)
    (input : CompressedPrefix.State) : List Word :=
  CompressedTranscriptStatement.prefixWords pp s.steps ++ List.ofFn input ++
    List.ofFn (LaneCost.UpdateInput.Fresh.hash pp s.steps s.z0 s.zn laneInitAcc)

end ProtogaLattice.Exec.IVC.Lane.DirectFile
