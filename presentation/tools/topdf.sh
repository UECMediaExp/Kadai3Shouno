#!/bin/bash
# usage: topdf.sh in.pptx out.pdf  (absolute paths)
osascript <<OSA
tell application "Microsoft PowerPoint"
  open POSIX file "$1"
  set p to active presentation
  save p in POSIX file "$2" as save as PDF
  close p saving no
end tell
OSA
