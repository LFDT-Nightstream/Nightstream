import ProtogaLattice.Spec.Compression.Akita.RingSwitch.Geometry

/-!
# Root ring-switch point replay

Akita d50f700 `stages/ring_switch.rs::ring_switch_verifier_with_challenges` draws
Tau0Point and then Tau1Point after alpha. Each work nonce restarts absorption at
lane zero, and each extension vector shares one Jolt 25d87ba `decode_pool`.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRingSwitch

open CompressedArgument CompressedPrefix AkitaFoldResponse

def canonicalWords (candidates : ℕ) (raw : Bytes) : List Field :=
  (List.range candidates).filterMap fun i =>
    let w := wordValue ((raw.drop (8*i)).take 8)
    if h : w < Params.v1Modulus then some ⟨w,h⟩ else none

def decodePoint (count candidates : ℕ) (raw : Bytes) : Option (List E) := do
  guard (raw.length = 8*candidates)
  let words := canonicalWords candidates raw
  guard (2*count ≤ words.length)
  return (List.range count).map fun i => ⟨words[2*i]!,words[2*i+1]!⟩

theorem decodePoint_iff (count candidates : ℕ) (raw : Bytes) (point : List E) :
    decodePoint count candidates raw = some point ↔
      raw.length = 8*candidates ∧ 2*count ≤ (canonicalWords candidates raw).length ∧
      point = (List.range count).map (fun i => ⟨(canonicalWords candidates raw)[2*i]!,
        (canonicalWords candidates raw)[2*i+1]!⟩) := by
  by_cases len : raw.length = 8*candidates <;>
    by_cases enough : 2*count ≤ (canonicalWords candidates raw).length <;>
    simp [decodePoint,len,enough,eq_comm]

structure Site (bound : ℕ) where
  nonce : Fin bound
  point : List E
  remaining : Bytes
  continuation : Stream

def workState (start : Array UInt64) (n : ℕ) : Array UInt64 :=
  Keccak.keccakF (start.set! 0 n.toUInt64)

def workPasses (bits : ℕ) (s : Array UInt64) : Bool := s[0]!.toNat % 2^bits == 0

def challengePool (s : Array UInt64) (words : ℕ) := (Stream.mk s 8).take (8*words)

def draw (bound bits count : ℕ) (start : Array UInt64) (raw : Bytes) : Option (Site bound) := do
  guard (start.size = 25)
  let (nonce,tail) ← AkitaFoldResponseNonce.read bound raw
  let work := workState start nonce.val
  guard (workPasses bits work)
  let words ← poolWords count
  let (pool,stream) := challengePool work words
  let point ← decodePoint count words pool
  return ⟨nonce,point,tail,stream⟩

attribute [local irreducible] workState challengePool AkitaFoldResponseNonce.read poolWords decodePoint

theorem draw_iff (bound bits count : ℕ) (fits : bound ≤ 128^3) (start : Array UInt64) (raw : Bytes)
    (out : Site bound) : draw bound bits count start raw = some out ↔
      start.size = 25 ∧ raw = AkitaFoldResponseNonce.leb 3 out.nonce.val ++ out.remaining ∧
      workPasses bits (workState start out.nonce.val) ∧ ∃ words, poolWords count = some words ∧
        decodePoint count words (challengePool (workState start out.nonce.val) words).1 = some out.point ∧
        (challengePool (workState start out.nonce.val) words).2 = out.continuation := by
  rcases out with ⟨nonce,point,tail,stream⟩
  dsimp only
  constructor
  · intro ok
    obtain ⟨_,ready,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨_,_⟩,parsed,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,passed,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨words,chosen,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,decoded,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases ok
    have size : start.size = 25 := by by_contra h; simp [guard,h] at ready
    have pass : workPasses bits (workState start nonce.val) := by by_contra h; simp [guard,h] at passed
    exact ⟨size,(AkitaFoldResponseNonce.read_iff bound fits ..).mp parsed,pass,words,chosen,decoded,rfl⟩
  · rintro ⟨size,rawEq,passed,words,chosen,decoded,rfl⟩
    have parsed := (AkitaFoldResponseNonce.read_iff bound fits raw tail nonce).mpr rawEq
    simp only [draw,guard,ite_eq_left size,pure,Option.bind_eq_bind,Option.bind_some,parsed,
      ite_eq_left passed,chosen,decoded]

structure Checkpoint where
  first : Site 4096
  second : Site 1024

def Checkpoint.tau0 (c : Checkpoint) := c.first.point
def Checkpoint.tau1 (c : Checkpoint) := c.second.point
def Checkpoint.remaining (c : Checkpoint) := c.second.remaining
def Checkpoint.continuation (c : Checkpoint) := c.second.continuation

def read (row : ℕ × ℕ) (s : AkitaSuccessor.Checkpoint) : Option Checkpoint := do
  let g ← shape row
  let first ← draw 4096 5 g.tau0Vars s.state s.remaining
  let second ← draw 1024 3 g.tau1Vars first.continuation.state first.remaining
  return ⟨first,second⟩

theorem read_iff (row : ℕ × ℕ) (s : AkitaSuccessor.Checkpoint) (c : Checkpoint) :
    read row s = some c ↔ ∃ g, shape row = some g ∧
      draw 4096 5 g.tau0Vars s.state s.remaining = some c.first ∧
      draw 1024 3 g.tau1Vars c.first.continuation.state c.first.remaining = some c.second := by
  rcases c with ⟨first,second⟩
  dsimp only
  constructor
  · intro ok
    obtain ⟨g,reg,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,drawn,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,finished,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases ok
    exact ⟨g,reg,drawn,finished⟩
  · rintro ⟨g,reg,first,second⟩
    simp [read,reg,first,second]

theorem read_geometry (row : ℕ × ℕ) (s : AkitaSuccessor.Checkpoint) (c : Checkpoint)
    (h : read row s = some c) : ∃ g, shape row = some g ∧
    c.tau0.length = g.tau0Vars ∧ c.tau1.length = g.tau1Vars ∧
    s.remaining = AkitaFoldResponseNonce.leb 3 c.first.nonce.val ++
      (AkitaFoldResponseNonce.leb 3 c.second.nonce.val ++ c.remaining) := by
  obtain ⟨g,reg,first,second⟩ := (read_iff ..).mp h
  obtain ⟨_,tail0,_,_,_,pt0,_⟩ := (draw_iff _ _ _ (by decide) ..).mp first
  obtain ⟨_,tail1,_,_,_,pt1,_⟩ := (draw_iff _ _ _ (by decide) ..).mp second
  have len0 := (decodePoint_iff ..).mp pt0 |>.2.2
  have len1 := (decodePoint_iff ..).mp pt1 |>.2.2
  exact ⟨g,reg,by simp [Checkpoint.tau0,len0],by simp [Checkpoint.tau1,len1],by rw [tail0,tail1]; rfl⟩

theorem read_offsets (row : ℕ × ℕ) (s : AkitaSuccessor.Checkpoint) (c : Checkpoint)
    (h : read row s = some c) : ∃ g, shape row = some g ∧
      c.first.continuation.offset.val = (if row = (30,30) then 88 else 72) ∧
      c.continuation.offset.val = (if g.relationRows = 34 then 120 else 104) := by
  obtain ⟨g,reg,first,second⟩ := (read_iff ..).mp h
  obtain ⟨_,_,_,a,wa,_,stream0⟩ := (draw_iff _ _ _ (by decide) ..).mp first
  obtain ⟨_,_,_,b,wb,_,stream1⟩ := (draw_iff _ _ _ (by decide) ..).mp second
  have dims := registered_dimensions row g reg
  have widths := congrArg (fun d : ℕ × ℕ × Option ℕ × Option ℕ => d.2.2) dims
  simp only [dimensions,wa,wb,Prod.mk.injEq,Option.some.injEq] at widths
  refine ⟨g,reg,?_,?_⟩
  · rw [← stream0,challengePool,Stream.take_offset,widths.1]
    change endOffset 8 (8 * (if row = (30,30) then 61 else 59)) = _
    split <;> decide
  · rw [Checkpoint.continuation,← stream1,challengePool,Stream.take_offset,widths.2]
    change endOffset 8 (8 * (if g.relationRows = 34 then 14 else 12)) = _
    split <;> decide

end ProtogaLattice.Exec.IVC.Lane.AkitaRingSwitch
