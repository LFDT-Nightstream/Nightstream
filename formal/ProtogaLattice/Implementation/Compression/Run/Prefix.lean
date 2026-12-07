import ProtogaLattice.Implementation.IVC.Verifier.Clear.ProofBytes

/-!
# Kind-15 run parts before the aggregate argument

DR-017 and DR-033 §6. The byte order and one-step omission follow
`crates/protogalattice/src/lifecycle/compressed/codec.rs`, `RunPart::read` and
`CompressedFinalProof::from_bytes`.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedPrefix

open LaneAccCodec

abbrev Field := Fin Params.v1Modulus
abbrev State := Fin 4 → Field
abbrev Commitment := Fin 17 → RqC Params.v1Modulus 64
abbrev Running := LaneAccCodec.Acc (q:=Params.v1Modulus) (r:=2) (N:=64) (κ:=17) (ℓ₀:=6) (ℓ₁:=19) (s:=4) (ℓ₂:=3) (t:=1)

structure Part where
  running : Running
  commitment : Commitment
  input : State

def fields : Fixed (Commitment × State) :=
  ((ringWord (N:=64) (by decide : Params.v1Modulus ≤ 2^64)).vector 17).pair
    ((ClearProofCodec.coefficient (by decide)).vector 4)

def accumulated : Fixed (Running × Commitment × State) :=
  (ClearProofCodec.accumulator (by decide)).pair fields

def readFixed {α : Type} (f : Fixed α) (bs : List UInt8) : Option (α × List UInt8) :=
  (f.decode (bs.take f.width)).map (fun x => (x,bs.drop f.width))

theorem readFixed_iff {α : Type} (f : Fixed α) (bs tail : List UInt8) (x : α) :
    readFixed f bs = some (x,tail) ↔ bs = f.encode x ++ tail := by
  constructor
  · intro h
    obtain ⟨v,hv,pair⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj pair
    exact (List.take_append_drop f.width bs).symm.trans (congrArg (· ++ bs.drop f.width) ((f.canonical _ _).mp hv).symm)
  · rintro rfl
    have left := List.take_left' (l₁:=f.encode x) (l₂:=tail) (f.size x)
    have right := List.drop_left' (l₁:=f.encode x) (l₂:=tail) (f.size x)
    simp only [readFixed,left,right,(f.canonical _ _).mpr rfl,Option.map_some]

def readPart (steps : ℕ) (bs : List UInt8) : Option (Part × List UInt8) :=
  if steps=0 ∨ 64<steps then none else
  if steps=1 then (readFixed fields bs).map fun (p,t) => (⟨laneInitAcc,p.1,p.2⟩,t)
  else (readFixed accumulated bs).map fun (p,t) => (⟨p.1,p.2.1,p.2.2⟩,t)

def partBytes (steps : ℕ) (p : Part) :=
  if steps=1 then fields.encode (p.commitment,p.input) else accumulated.encode (p.running,p.commitment,p.input)

theorem readPart_iff (steps : ℕ) (p : Part) (bs tail : List UInt8) :
    readPart steps bs = some (p,tail) ↔ 0<steps ∧ steps≤64 ∧
      (steps=1 → p.running=laneInitAcc) ∧ bs=partBytes steps p ++ tail := by
  rcases p with ⟨acc,cm,st⟩
  by_cases bad : steps=0 ∨ 64<steps
  · constructor
    · simp [readPart,bad]
    · rintro ⟨_,_,_⟩; omega
  · have lo : 0<steps := by omega
    have hi : steps≤64 := by omega
    by_cases one : steps=1
    · rw [readPart,ite_eq_right bad,ite_eq_left one,partBytes,ite_eq_left one]
      constructor
      · intro ok
        obtain ⟨⟨⟨x,y⟩,rest⟩,parsed,eqn⟩ := Option.map_eq_some_iff.mp ok
        cases eqn
        exact ⟨lo,hi,fun _ => rfl,(readFixed_iff ..).mp parsed⟩
      · rintro ⟨_,_,initial,h⟩
        obtain rfl := initial one
        exact Option.map_eq_some_iff.mpr ⟨((cm,st),tail),(readFixed_iff ..).mpr h,rfl⟩
    · simp only [readPart,bad,ite_false,one,partBytes,lo,hi,true_and,false_implies]
      constructor
      · intro ok
        obtain ⟨⟨⟨a,x,y⟩,rest⟩,parsed,eqn⟩ := Option.map_eq_some_iff.mp ok
        cases eqn
        exact (readFixed_iff ..).mp parsed
      · intro h
        exact Option.map_eq_some_iff.mpr ⟨((acc,cm,st),tail),(readFixed_iff ..).mpr h,rfl⟩

def readParts : (k : ℕ) → (Fin k → ℕ) → List UInt8 → Option ((Fin k → Part) × List UInt8)
  | 0, _, bs => some (Fin.elim0,bs)
  | k+1, steps, bs => do
    let (p,ts) ← readPart (steps 0) bs
    let (ps,tail) ← readParts k (fun i => steps i.succ) ts
    return (Fin.cons p ps,tail)

def bytes : (k : ℕ) → (Fin k → ℕ) → (Fin k → Part) → List UInt8
  | 0, _, _ => []
  | k+1, steps, p => partBytes (steps 0) (p 0) ++ bytes k (fun i => steps i.succ) (fun i => p i.succ)

theorem parts_read {k : ℕ} (steps : Fin k → ℕ) (bs tail : List UInt8) (ps : Fin k → Part)
    (ok : readParts k steps bs = some (ps,tail)) :
    (∀ i, 0<steps i ∧ steps i≤64 ∧ (steps i=1 → (ps i).running=laneInitAcc)) ∧ bs=bytes k steps ps ++ tail := by
  induction k generalizing bs with
  | zero => exact ⟨fun i => i.elim0,congrArg Prod.snd (Option.some.inj ok)⟩
  | succ k ih =>
    obtain ⟨⟨p,ts⟩,hp,next⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨xs,ys⟩,hs,joined⟩ := Option.bind_eq_some_iff.mp next
    cases Option.some.inj joined
    obtain ⟨lo,hi,acc,front⟩ := (readPart_iff ..).mp hp
    obtain ⟨rest,wire⟩ := ih _ _ _ hs
    refine ⟨Fin.cases ⟨lo,hi,acc⟩ rest,?_⟩
    simp only [bytes,Fin.cons_zero,Fin.cons_succ,List.append_assoc,front,wire]

def header : List UInt8 := [80,71,76,15,1]

/-- Reads the v1 kind-15 run prefix under the supplied step counts. The returned suffix starts
at the first fresh sum-check and still requires aggregate and Akita verification. -/
def read {k : ℕ} (steps : Fin k → ℕ) (bs : List UInt8) : Option ((Fin k → Part) × List UInt8) :=
  if bs.take 5=header then readParts k steps (bs.drop 5) else none

theorem parsed {k : ℕ} (steps : Fin k → ℕ) (bs tail : List UInt8) (ps : Fin k → Part)
    (ok : read steps bs = some (ps,tail)) :
    (∀ i, 0<steps i ∧ steps i≤64 ∧ (steps i=1 → (ps i).running=laneInitAcc)) ∧
      bs=header ++ bytes k steps ps ++ tail := by
  unfold read at ok
  split at ok
  · rename_i tag
    obtain ⟨good,parts⟩ := parts_read steps _ _ _ ok
    exact ⟨good,by rw [List.append_assoc,←parts,←tag,List.take_append_drop]⟩
  · contradiction

theorem read_encoded {k : ℕ} (steps : Fin k → ℕ) (ps : Fin k → Part) (tail : List UInt8)
    (legal : ∀ c, 0<steps c ∧ steps c≤64 ∧ (steps c=1 → (ps c).running=laneInitAcc)) :
    read steps (header ++ bytes k steps ps ++ tail) = some (ps,tail) := by
  have all (j : ℕ) (ns : Fin j → ℕ) (parts : Fin j → Part)
      (good : ∀ c, 0<ns c ∧ ns c≤64 ∧ (ns c=1 → (parts c).running=laneInitAcc)) :
      readParts j ns (bytes j ns parts ++ tail) = some (parts,tail) := by
    induction j with
    | zero =>
      have eq : Fin.elim0 = parts := funext fun i => i.elim0
      simp only [readParts,bytes,List.nil_append,eq]
    | succ j ih =>
      let rest := bytes j (fun i => ns i.succ) (fun i => parts i.succ) ++ tail
      have first : readPart (ns 0) (partBytes (ns 0) (parts 0) ++ rest) = some (parts 0,rest) :=
        (readPart_iff ..).mpr ⟨(good 0).1,(good 0).2.1,(good 0).2.2,rfl⟩
      have after := ih (fun i => ns i.succ) (fun i => parts i.succ) (fun i => good i.succ)
      simp only [readParts,bytes,List.append_assoc,first,Option.bind_eq_bind,Option.bind_some,rest,after,
        Option.pure_def]
      exact congrArg (fun f => some (f,tail)) (Fin.cons_self_tail parts)
  rw [read,List.append_assoc,List.take_left' (show header.length=5 from rfl),ite_eq_left rfl,
    List.drop_left' (show header.length=5 from rfl)]
  exact all k steps ps legal

end ProtogaLattice.Exec.IVC.Lane.CompressedPrefix
