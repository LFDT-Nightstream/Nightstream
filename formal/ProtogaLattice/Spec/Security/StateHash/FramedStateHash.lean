import ProtogaLattice.Implementation.IVC.Verifier.Clear.ProofBytes
import ProtogaLattice.Proofs.History.Recovery.Evidence.Length

/-!
# Canonical fields and output capacity for the framed DR-018 state-hash game
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedStateHash

open Protocols.IVC LaneAccCodec

local notation "Q" => Params.v1Modulus
abbrev Words := Fin 4 → Fin Q
abbrev Running := LaneAccC (RqC Q 64) (Fq2 Q 2) 17 6 19 4 3 1 64
abbrev Data := Words × Fin Q × Words × Words × Running
abbrev Evidence (seed : List UInt8) := (a : Application) × HashInput (a.lane seed).types × HashInput (a.lane seed).types
abbrev Header := Application × ℕ × ℕ

def fields : Fixed Data :=
  let word := ClearProofCodec.coefficient (q:=Q) (by decide)
  let state := word.vector 4
  state.pair <| word.pair <| state.pair <| state.pair (ClearProofCodec.accumulator (q:=Q) (r:=2) (N:=64) (κ:=17) (ℓ₀:=6) (ℓ₁:=19) (s:=4) (ℓ₂:=3) (t:=1) (by decide))

def payload := fields.pair fields

theorem payload_size (d : Data × Data) : (payload.encode d).length = 31856 := by
  rw [payload.size]
  decide

def parts {seed : List UInt8} {a : Application} (x : HashInput (a.lane seed).types) : ℕ × Data :=
  (x.iteration / Q,x.key,Fin.ofNat Q x.iteration,x.z0,x.current,x.running)

def input (seed : List UInt8) (a : Application) (hi : ℕ) (d : Data) : HashInput (a.lane seed).types :=
  ⟨d.1,hi*Q+d.2.1.val,d.2.2.1,d.2.2.2.1,d.2.2.2.2⟩

theorem recover {seed : List UInt8} {a : Application} (x : HashInput (a.lane seed).types) :
    input seed a (parts x).1 (parts x).2 = x := by
  cases x with
  | mk key i z0 zi acc =>
    simp only [input,parts,Fin.val_ofNat]
    rw [Nat.mul_comm (i/Q),Nat.div_add_mod]

theorem separate (seed : List UInt8) (a : Application) (hi : ℕ) (d : Data) :
    parts (input seed a hi d) = (hi,d) := by
  rcases d with ⟨key,i,z0,zi,acc⟩
  have pos : 0<Q := by decide
  have div : (hi*Q+i.val)/Q = hi := by rw [Nat.mul_comm hi,Nat.mul_add_div pos,Nat.div_eq_of_lt i.isLt,Nat.add_zero]
  have low : Fin.ofNat Q (hi*Q+i.val) = i := by apply Fin.ext; simp [Nat.mod_eq_of_lt i.isLt]
  simp only [parts,input,div,low]

def pack {seed : List UInt8} (e : Evidence seed) : Header × (Data × Data) :=
  let left := parts e.2.1
  let right := parts e.2.2
  ((e.1,left.1,right.1),left.2,right.2)

def unpack (seed : List UInt8) (h : Header) (d : Data × Data) : Evidence seed :=
  ⟨h.1,input seed h.1 h.2.1 d.1,input seed h.1 h.2.2 d.2⟩

theorem unpack_pack {seed : List UInt8} (e : Evidence seed) : unpack seed (pack e).1 (pack e).2 = e := by
  rcases e with ⟨a,x,y⟩; simp only [pack,unpack,recover]

theorem pack_unpack (seed : List UInt8) (h : Header) (d : Data × Data) : pack (unpack seed h d) = (h,d) := by
  rcases h with ⟨a,i,j⟩; rcases d with ⟨x,y⟩; simp only [pack,unpack,separate]

def encode {seed : List UInt8} (header : Encoding Header) (e : Evidence seed) :=
  FoldProjectionMachine.frame (header.encode (pack e).1) (seedBits (payload.encode (pack e).2))

def decode (seed : List UInt8) (header : Encoding Header) (bs : List Bool) : Option (Evidence seed) := do
  let (h, tail) ← StageProjection.unframe bs
  let metadata ← header.decode h
  let raw ← readOctets tail
  let d ← payload.decode raw
  return unpack seed metadata d

theorem canonical (seed : List UInt8) (header : Encoding Header) (bs : List Bool) (e : Evidence seed) :
    decode seed header bs = some e ↔ encode header e = bs := by
  constructor
  · intro ok
    simp only [decode,Option.bind_eq_bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at ok
    obtain ⟨⟨h,t⟩,frame,m,hm,raw,ht,d,hd,rfl⟩ := ok
    rw [encode,pack_unpack,(header.canonical _ _).mp hm,(payload.canonical _ _).mp hd,seedBits_readOctets ht]
    exact StageProjection.frame_of_unframe bs h t frame
  · rintro rfl
    simp only [decode,encode,StageProjection.unframe_frame,Option.bind_eq_bind,Option.bind_some,
      (header.canonical _ _).mpr rfl,readOctets_seedBits,(payload.canonical _ _).mpr rfl,unpack_pack]
    rfl

def wire (base : Wire) (header : Encoding Header) : Wire :=
  { base with collision := fun seed => ⟨encode header,decode seed header,canonical seed header⟩ }

theorem evidence_length (base : Wire) (header : Encoding Header) (seed : List UInt8) (bs : List Bool)
    (success : collisionWins (wire base header) seed bs) : 254849 ≤ bs.length := by
  obtain ⟨a,x,y,decoded,_⟩ := success
  rw [← (canonical seed header bs ⟨a,x,y⟩).mp decoded,encode,FramedMSIS.frame_length,seedBits_length,payload_size]
  omega

theorem output_budget (base : Wire) (header : Encoding Header) (p : MachineProfile) :
    BoundedSuccess (collisionWins (wire base header)) p ((meanOutputBudget p 256 : ℚ) / 254849) :=
  evidence_of_output_length _ 254849 (by decide) (evidence_length base header) p

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedStateHash
