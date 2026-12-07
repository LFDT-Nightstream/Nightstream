import ProtogaLattice.Proofs.History.Extraction.Stage.Projection
import ProtogaLattice.Proofs.Security.Evidence.Lane

/-!
# Removing the application from canonical DR-018 A3 evidence
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedMSIS

open Protocols.IVC FoldProjectionMachine StageProjection


abbrev Evidence (seed : List UInt8) := (a : Application) × (a.lane seed).types.Break

def encodeAt {n : ℕ} (app : Encoding Application) (v : (_ : Application) × WitnessVector n) : List Bool :=
  frame (app.encode v.1) (seedBits (RqC.encodeVec v.2))

def decodeAt (n : ℕ) (app : Encoding Application) (out : List Bool) : Option ((_ : Application) × WitnessVector n) := do
  let (header, tail) ← StageProjection.unframe out
  let a ← app.decode header
  let raw ← readOctets tail
  let v ← RqC.decodeVec n raw
  return ⟨a, v⟩

theorem canonicalAt (n : ℕ) (app : Encoding Application) (out : List Bool) (v : (_ : Application) × WitnessVector n) :
    decodeAt n app out = some v ↔ encodeAt app v = out := by
  constructor
  · intro ok
    simp only [decodeAt, Option.bind_eq_bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at ok
    obtain ⟨⟨header, tail⟩, framed, a, ha, raw, octets, vec, hv, rfl⟩ := ok
    have bytes := (RqC.decodeVec_eq_some_iff (q := Params.v1Modulus) (by decide) raw vec).mp hv
    rw [encodeAt, (app.canonical _ _).mp ha, bytes, seedBits_readOctets octets]
    exact frame_of_unframe out header tail framed
  · rintro rfl
    simp only [decodeAt, encodeAt, StageProjection.unframe_frame, Option.bind_eq_bind, Option.bind_some,
      (app.canonical _ _).mpr rfl, readOctets_seedBits, RqC.decodeVec_encodeVec (q := Params.v1Modulus) (by decide)]
    rfl

def encode {seed : List UInt8} (app : Encoding Application) (v : Evidence seed) : List Bool :=
  encodeAt app v

def decode (seed : List UInt8) (app : Encoding Application) (out : List Bool) : Option (Evidence seed) :=
  decodeAt (2 ^ 19) app out

theorem canonical (seed : List UInt8) (app : Encoding Application) (out : List Bool) (v : Evidence seed) :
    decode seed app out = some v ↔ encode app v = out :=
  canonicalAt (2 ^ 19) app out v

def wire (base : Wire) (app : Encoding Application) : Wire :=
  { base with solution := fun seed => ⟨encode app, decode seed app, canonical seed app⟩ }

theorem projected_wins (base : Wire) (app : Encoding Application) (seed : List UInt8) (out : List Bool)
    (success : solutionWins (wire base app) seed out) :
    keySolutionWins 17 (2 ^ 19) Params.v1.chainMSIS seed (project out) := by
  obtain ⟨a, v, read, valid⟩ := success
  rw [← (canonical seed app out ⟨a, v⟩).mp read, encode, encodeAt, project_frame]
  exact ⟨v, by rw [readOctets_seedBits, Option.bind_some]; exact RqC.decodeVec_encodeVec (by decide) v, valid⟩

/-- DR-018 A3 for a delimited application followed by its canonical vector. The primitive
solver uses the same coins as the application adversary. The machine bound includes scanning
the header on every output, including malformed evidence. -/
theorem bounded (base : Wire) (app : Encoding Application) (attack : MachineProfile) (δ : ℚ)
    (hard : BoundedSuccess (keySolutionWins 17 (2 ^ 19) Params.v1.chainMSIS)
      (profileWithTape attack attack.tape) δ) :
    BoundedSuccess (solutionWins (wire base app)) attack δ := by
  intro bits A admissible
  have chance := projectedChance 32 A (fun _ => project) _ _ (projected_wins base app)
  exact chance.trans (hard bits _ (admits_with_tape admissible admissible.1))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedMSIS
