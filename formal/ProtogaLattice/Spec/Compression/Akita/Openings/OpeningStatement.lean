import ProtogaLattice.Implementation.Compression.Argument.Final
import ProtogaLattice.Spec.Compression.Profile

/-!
# The three ordered Akita claim groups for a registered kind-15 file

PGL's `compress/akita/verifier.rs::Verifier::verify` checks the ordered group profiles.
Akita d50f700's `OpeningClaims::committed_layout` checks each point's dimension and
each group's evaluation count before `fold/root.rs::verify_root` binds them.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaOpeningStatement

open CompressedArgument CompressedProfile

structure Group (profile : Profile) where
  rows : Fin 32 → CompressedPrefix.Field
  point : List.Vector E profile.numVars
  value : E

def Group.request {p : Profile} (g : Group p) : OpeningRequest :=
  ⟨encode p g.rows, g.point.val, g.value⟩

def readGroup (p : Profile) (r : OpeningRequest) : Option (Group p) :=
  if h : r.point.length = p.numVars then
    (CompressedProfile.read p r.commitment).map fun xs => ⟨xs, ⟨r.point,h⟩,r.value⟩
  else none

theorem readGroup_iff (p : Profile) (r : OpeningRequest) (g : Group p) :
    readGroup p r = some g ↔ r = g.request := by
  rcases r with ⟨cm,r,v⟩
  rcases g with ⟨xs,⟨pt,size⟩,value⟩
  simp only [readGroup, Group.request, OpeningRequest.mk.injEq]
  split
  · constructor
    · intro h
      obtain ⟨ys,ok,eq⟩ := Option.map_eq_some_iff.mp h
      cases eq
      exact ⟨(read_iff ..).mp ok,rfl,rfl⟩
    · rintro ⟨rfl,rfl,rfl⟩
      simp [(read_iff ..).mpr rfl]
  · constructor
    · intro h; contradiction
    · rintro ⟨_,rfl,_⟩
      contradiction

structure Statement (w v : Profile) where
  key : Group key30
  witness : Group w
  inverse : Group v

def Statement.requests {w v : Profile} (s : Statement w v) : Fin 3 → OpeningRequest :=
  ![s.key.request,s.witness.request,s.inverse.request]

def readStatement (w v : Profile) (requests : Fin 3 → OpeningRequest) : Option (Statement w v) := do
  return ⟨← readGroup key30 (requests 0), ← readGroup w (requests 1), ← readGroup v (requests 2)⟩

theorem readStatement_iff (w v : Profile) (requests : Fin 3 → OpeningRequest) (s : Statement w v) :
    readStatement w v requests = some s ↔ requests = s.requests := by
  constructor
  · intro ok
    obtain ⟨a,ha,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨b,hb,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨c,hc,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases ok
    funext i
    fin_cases i
    · exact (readGroup_iff ..).mp ha
    · exact (readGroup_iff ..).mp hb
    · exact (readGroup_iff ..).mp hc
  · rintro rfl
    change (readGroup key30 s.key.request >>= _) = _
    rw [(readGroup_iff ..).mpr rfl]
    change (readGroup w s.witness.request >>= _) = _
    rw [(readGroup_iff ..).mpr rfl]
    change (readGroup v s.inverse.request >>= _) = _
    rw [(readGroup_iff ..).mpr rfl]
    rfl

end ProtogaLattice.Exec.IVC.Lane.AkitaOpeningStatement
