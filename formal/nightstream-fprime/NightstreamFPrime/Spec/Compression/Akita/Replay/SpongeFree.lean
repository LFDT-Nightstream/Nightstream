import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundModel
import NightstreamFPrime.Spec.Compression.Akita.Replay.SimulateDeps
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinStagePage
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageDigest
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinConverseTerminal
import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundFree

/-! The address of a sponge key of `key20.aks` reads the answers of an ideal sponge only at the
squeezes inside the key (Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23,
Lemma 10.14, Appendix E.1 and Lemma 10.47; `docs/akita-work/w21/design.md`, section 6). -/

set_option autoImplicit false

