import ProtogaLattice.Proofs.Compression.Akita.Recursive.File

/-!
# Replaying the second recursive fold through its ring switch

Akita d50f700, `fold/mod.rs::verify_fold` and
`stages/ring_switch.rs::ring_switch_verifier_with_challenges`. After the
signed challenge groups, the verifier receives the successor payload,
checks the scalar draw and derives the relation and row points.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveSecondSwitch

open CompressedArgument CompressedPrefix AkitaRecursiveSwitch

abbrev Switch := (g : Shape) × Checkpoint g

def read (row : ℕ × ℕ) (response : AkitaRecursiveFold.Checkpoint) : Option Switch :=
  readAt row 2 response

def OrdinaryNext := CompressedTranscript.Key → (ℕ × ℕ) → AkitaRecursiveHandoff.Batch →
  AkitaRecursiveFold.Checkpoint → Switch → Bool

def ExtensionNext := CompressedTranscript.Key → AkitaRecursiveExtension.Batch →
  AkitaRecursiveFold.Checkpoint → Switch → Bool

def ordinary (next : OrdinaryNext) : AkitaRecursiveHandoff.Next :=
  fun key row batch signed => ((read row signed).map (next key row batch signed)).getD false

def extension (next : ExtensionNext) : AkitaRecursiveExtension.Next :=
  fun key batch signed => ((read (30,30) signed).map (next key batch signed)).getD false

def verify (regular : OrdinaryNext) (trace : ExtensionNext) : CompressedVerifiedFile.VerifyOpening :=
  AkitaRecursiveExtension.verify (ordinary regular) (extension trace)

theorem ordinary_iff (next : OrdinaryNext) (key : CompressedTranscript.Key) (row : ℕ × ℕ)
    (batch : AkitaRecursiveHandoff.Batch) (signed : AkitaRecursiveFold.Checkpoint) :
    ordinary next key row batch signed = true ↔
      ∃ sw, read row signed = some sw ∧ next key row batch signed sw = true := by
  unfold ordinary
  cases read row signed <;> simp

theorem extension_iff (next : ExtensionNext) (key : CompressedTranscript.Key)
    (batch : AkitaRecursiveExtension.Batch) (signed : AkitaRecursiveFold.Checkpoint) :
    extension next key batch signed = true ↔
      ∃ sw, read (30,30) signed = some sw ∧ next key batch signed sw = true := by
  unfold extension
  cases read (30,30) signed <;> simp

theorem transcript (row : ℕ × ℕ) (signed : AkitaRecursiveFold.Checkpoint)
    (sw : Switch) (accepted : read row signed = some sw) :
    Shape.forLevel row 2 = some sw.1 ∧
    signed.remaining = (payloadCodec sw.1.successor).encode sw.2.payload ++
      (AkitaFoldResponseNonce.leb 3 sw.2.alphaNonce.val ++
        (AkitaFoldResponseNonce.leb 3 sw.2.tau0.nonce.val ++
          (AkitaFoldResponseNonce.leb 3 sw.2.tau1.nonce.val ++ sw.2.tau1.remaining))) ∧
    sw.2.tau0.point.length = sw.1.tau0Vars ∧ sw.2.tau1.point.length = sw.1.tau1Vars := by
  obtain ⟨g, c⟩ := sw
  obtain ⟨shape, checked⟩ := (readAt_iff ..).mp accepted
  exact ⟨shape, AkitaRecursiveSwitch.transcript row 1 g signed c shape checked⟩

theorem checks (row : ℕ × ℕ) (signed : AkitaRecursiveFold.Checkpoint)
    (sw : Switch) (accepted : read row signed = some sw) :
    let g := sw.1
    let c := sw.2
    Shape.forLevel row 2 = some g ∧ signed.continuation.state.size = 25 ∧
      ∃ tail, signed.remaining = (payloadCodec g.successor).encode c.payload ++
        (AkitaFoldResponseNonce.leb 3 c.alphaNonce.val ++ tail) ∧
        let state := alphaState signed.continuation.state g c.payload c.alphaNonce
        AkitaRingSwitch.workPasses g.alphaBits state = true ∧
        AkitaSuccessor.alphaAt state = some c.alpha ∧
        AkitaRingSwitch.draw 4096 5 g.tau0Vars state tail = some c.tau0 ∧
        AkitaRingSwitch.draw 1024 3 g.tau1Vars c.tau0.continuation.state c.tau0.remaining = some c.tau1 := by
  obtain ⟨g, c⟩ := sw
  obtain ⟨shape, checked⟩ := (readAt_iff ..).mp accepted
  exact ⟨shape, (read_iff g signed c (selected_width row 1 g shape)).mp checked⟩

open Circuit CompressedTranscript CompressedVerifiedFile

attribute [local instance] fact_nonSquare_v1

theorem reached_switch (regular : OrdinaryNext) (trace : ExtensionNext) (key : Key)
    (row : ℕ × ℕ) (session : Bytes) (requests : Fin 3 → OpeningRequest) (proof : Bytes)
    (signed : AkitaRecursiveFold.Checkpoint)
    (reached : AkitaRecursiveFile.Reached (ordinary regular) (extension trace) key row session requests proof signed) :
    ∃ sw, read row signed = some sw ∧ Shape.forLevel row 2 = some sw.1 := by
  obtain ⟨hkey,root,draw,decoded,s,t,stage,input,two,three,first,response,sw,one,base,mix,c,b,l,
    hr,hd,hc,hs,ht,hst,hi,h2,h3,hf,hres,hsw,hone,hbase,hmix,hrc,hb,fixed,eq,handoff⟩ := reached
  have existsSwitch : ∃ sw, read row signed = some sw := by
    rcases handoff with ⟨_,batch,_,_,pass⟩ | ⟨selected,batch,_,_,pass⟩
    · obtain ⟨next, readOk, _⟩ := (ordinary_iff ..).mp pass
      exact ⟨next,readOk⟩
    · obtain ⟨next, readOk, _⟩ := (extension_iff ..).mp pass
      exact ⟨next,selected ▸ readOk⟩
  obtain ⟨next,readOk⟩ := existsSwitch
  exact ⟨next,readOk,(transcript row signed next readOk).1⟩

theorem file {e k : ℕ} (st : Fin k → CompressedPrefix.Statement) (h8 : 4+4<2^e) (seed : List UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span) (S : CompressSetup (v1Runs h8 seed B spans))
    (four : S.lookups = 4) (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st))) (key : Key)
    (regular : OrdinaryNext) (trace : ExtensionNext) (bs : Bytes) (f : File st)
    (ok : CompressedVerifiedFile.checked st h8 seed B spans S four span key (verify regular trace) bs = some f) :
    ∃ signed sw, AkitaRecursiveFile.Reached (ordinary regular) (extension trace) key f.row f.draws.sessionBytes
        (f.requests st h8 seed B spans S four span key) f.arg.opening.2.val signed ∧
      read f.row signed = some sw ∧ Shape.forLevel f.row 2 = some sw.1 := by
  obtain ⟨signed, reached⟩ := AkitaRecursiveFile.file st h8 seed B spans S four span key
    (ordinary regular) (extension trace) bs f ok
  obtain ⟨sw, readOk, shape⟩ := reached_switch regular trace key f.row f.draws.sessionBytes _ _ signed reached
  exact ⟨signed, sw, reached, readOk, shape⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveSecondSwitch
