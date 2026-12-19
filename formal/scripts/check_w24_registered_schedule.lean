import W24RegisteredSchedule

open ProtogaLattice.Akita.Fresh24

def main : IO Unit := do
  let dir := "akita296/native/forks/input/"
  let lines := registeredSchedule.plan.toList.map fun r =>
    s!"{r.site}\t{r.loss}\t{r.bits}\t{r.nonceBits}\t{r.count}\t{r.setBits}\n"
  unless (String.join lines).toUTF8 == (← IO.FS.readBinFile (dir ++ "plan.tsv")) do
    throw (IO.userError "registered W24 runs differ from plan.tsv")
  unless registeredSchedule.descriptor == (← IO.FS.readBinFile (dir ++ "descriptor.bin")) do
    throw (IO.userError "registered W24 descriptor differs from descriptor.bin")
