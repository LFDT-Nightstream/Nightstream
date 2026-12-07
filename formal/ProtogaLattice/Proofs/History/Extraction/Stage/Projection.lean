import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Game
import ProtogaLattice.Implementation.IVC.Scheme.FoldProjectionMachine

/-!
# The fold adversary of a recursive stage (DR-018 A4)

The stage encoding places the original claim and the nonfold fields of the pending extraction
in a delimited prefix. Its suffix is the encoded optional fold claim.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageProjection

open Protocols.IVC FoldProjectionMachine

def unframe : List Bool → Option (List Bool × List Bool)
  | false :: tail => some ([], tail)
  | true :: b :: tail => (unframe tail).map fun h => (b :: h.1, h.2)
  | _ => none

theorem unframe_frame (h t : List Bool) : unframe (frame h t) = some (h, t) := by
  induction h with
  | nil => rfl
  | cons b h ih => simp [frame, unframe, ih]

theorem frame_of_unframe (bs h t : List Bool) (ok : unframe bs = some (h, t)) :
    frame h t = bs := by
  match bs with
  | [] | [true] => contradiction
  | false :: tail =>
    rcases Option.some.inj ok with ⟨⟩
    rfl
  | true :: b :: tail =>
    simp only [unframe, Option.map_eq_some_iff] at ok
    obtain ⟨⟨h', t'⟩, decoded, eq⟩ := ok
    cases eq
    rw [frame, frame_of_unframe tail h' t' decoded]

variable {T : Types}

abbrev Result (T : Types) := Claim T T.RunningWitness × Pending T
abbrev Header (T : Types) := Claim T T.RunningWitness × ((ℕ × T.State × T.State × List T.Witness) ⊕ Extraction T)

def split : Result T → Header T × Option (FoldClaim T)
  | (original, .fold i z0 zi ws c) => ((original, .inl (i, z0, zi, ws)), some c)
  | (original, .done e) => ((original, .inr e), none)

def join : Header T → Option (FoldClaim T) → Option (Result T)
  | (original, .inl (i, z0, zi, ws)), some c => some (original, .fold i z0 zi ws c)
  | (original, .inr e), none => some (original, .done e)
  | _, _ => none

theorem join_iff (h : Header T) (c : Option (FoldClaim T)) (v : Result T) :
    join h c = some v ↔ split v = (h, c) := by
  obtain ⟨original, fields⟩ := h
  obtain ⟨claim, p⟩ := v
  rcases fields with ⟨i, z0, zi, ws⟩ | e <;> cases c <;> cases p <;> simp [join, split, eq_comm, and_assoc]

def encode (metadata : Encoding (Header T)) (fold : Encoding (Option (FoldClaim T)))
    (v : Result T) : List Bool :=
  frame (metadata.encode (split v).1) (fold.encode (split v).2)

def decode (metadata : Encoding (Header T)) (fold : Encoding (Option (FoldClaim T)))
    (bs : List Bool) : Option (Result T) := do
  let (prefixBits, suffixBits) ← unframe bs
  join (← metadata.decode prefixBits) (← fold.decode suffixBits)

theorem canonical (metadata : Encoding (Header T)) (fold : Encoding (Option (FoldClaim T)))
    (bs : List Bool) (v : Result T) : decode metadata fold bs = some v ↔ encode metadata fold v = bs := by
  constructor
  · intro ok
    simp only [decode, Option.bind_eq_bind, Option.bind_eq_some_iff] at ok
    obtain ⟨⟨x,y⟩, framed, h, readH, c, readC, both⟩ := ok
    simp only [encode, (join_iff ..).mp both, (metadata.canonical x h).mp readH,
      (fold.canonical y c).mp readC, frame_of_unframe bs x y framed]
  · rintro rfl
    simp only [encode, decode, unframe_frame, Option.bind_eq_bind, Option.bind_some,
      (metadata.canonical _ _).mpr rfl, (fold.canonical _ _).mpr rfl, join_iff, Prod.mk.eta]

def wire (base : StageWire T) (metadata : Encoding (Header T)) : StageWire T :=
  { base with stage := ⟨encode metadata base.fold, decode metadata base.fold, canonical metadata base.fold⟩ }

/-- The first field of recursive closure holds for every stage using the framed encoding, with
the original tape, a linear increase in finite control, and polynomial expected time. -/
theorem nifs_admitted (base : StageWire T) (metadata : Encoding (Header T)) (p : MachineProfile)
    (st : Stage T T.RunningWitness) (admitted : stageAdmitted p (wire base metadata) st) :
    foldAdmitted (profile p) (wire base metadata) st.nifs := by
  obtain ⟨run, cost, correct⟩ := admitted
  refine ⟨fun x r => project (run x r), admits cost, ?_⟩
  intro t
  have out := correct t
  change run ((base.tape st.Tape).encode t) Fin.elim0 = encode metadata base.fold (st.claim t, st.pending t) at out
  change project (run ((base.tape st.Tape).encode t) Fin.elim0) = base.fold.encode (st.nifs.claim t)
  rw [out, encode, project_frame]
  cases h : st.pending t <;> simp [Stage.nifs, h, split]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageProjection
