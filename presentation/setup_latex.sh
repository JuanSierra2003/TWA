#!/bin/bash
# One-time LaTeX setup for this deck on macOS (no admin password needed).
#   1. TinyTeX into ~/Library/TinyTeX (a small TeX Live; --no-path skips the sudo step)
#   2. the LaTeX packages the deck uses (one by one if the batch fails, so one bad name can't stop it)
#   3. TinyTeX on PATH for new terminals and for VS Code (~/.zprofile)
#   4. the LaTeX Workshop extension for VS Code
#   5. a test build of presentation/main.tex
# Everything is also written to presentation/setup.log.
# Run it from anywhere:  bash ~/Documents/repos/TWA/presentation/setup_latex.sh

HERE="$(cd "$(dirname "$0")" && pwd)"
exec > >(tee "$HERE/setup.log") 2>&1
echo "==> $(date)"

# 1. TinyTeX (reinstall if a previous attempt left no tlmgr behind)
TT_BIN=$(ls -d "$HOME"/Library/TinyTeX/bin/*/ 2>/dev/null | head -n 1)
TT_BIN=${TT_BIN%/}
if [ -z "$TT_BIN" ] || [ ! -x "$TT_BIN/tlmgr" ]; then
  echo "==> Installing TinyTeX into ~/Library/TinyTeX"
  curl -sL "https://tinytex.yihui.org/install-bin-unix.sh" | sh -s - --no-path
  TT_BIN=$(ls -d "$HOME"/Library/TinyTeX/bin/*/ 2>/dev/null | head -n 1)
  TT_BIN=${TT_BIN%/}
fi
if [ -z "$TT_BIN" ] || [ ! -x "$TT_BIN/tlmgr" ]; then
  echo "==> ERROR: TinyTeX did not install (no tlmgr under ~/Library/TinyTeX/bin)"; exit 1
fi
export PATH="$TT_BIN:$PATH"
echo "==> TinyTeX binaries: $TT_BIN"
tlmgr --version | head -n 2

# 2. packages: everything main.tex loads (from its build log), plus latexmk and chktex for
#    VS Code and physics for your notes; packages TinyTeX already has are skipped
PKGS="beamer pgf translator etoolbox booktabs mathtools amsmath amsfonts amscls tools xcolor
  geometry hyperref url iftex graphics graphics-cfg graphics-def epstopdf-pkg l3backend
  atbegshi atveryend auxhook bigintcalc bitset gettitlestring hycolor infwarerr intcalc
  kvdefinekeys kvoptions kvsetkeys ltxcmds pdfescape pdftexcmds refcount rerunfilecheck uniquecounter
  cm ec latexmk chktex physics"
echo "==> Updating tlmgr"
tlmgr update --self || echo "==> (tlmgr self-update failed; continuing)"
echo "==> Installing LaTeX packages"
FAILED=""
if ! tlmgr install $PKGS; then
  echo "==> Batch install failed; installing one by one"
  for p in $PKGS; do tlmgr install "$p" || FAILED="$FAILED $p"; done
fi
[ -n "$FAILED" ] && echo "==> Packages that failed:$FAILED"

# 3. PATH for future shells and for VS Code
LINE="export PATH=\"$TT_BIN:\$PATH\""
if ! grep -qxF "$LINE" "$HOME/.zprofile" 2>/dev/null; then
  echo "==> Adding TinyTeX to PATH in ~/.zprofile"
  printf '\n# TinyTeX\n%s\n' "$LINE" >> "$HOME/.zprofile"
fi

# 4. VS Code extension
CODE="/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code"
if [ -x "$CODE" ]; then
  echo "==> Installing the LaTeX Workshop extension for VS Code"
  "$CODE" --install-extension James-Yu.latex-workshop || echo "==> (extension install failed)"
fi

# 5. test build
echo "==> Test build"
cd "$HERE"
if latexmk -pdf -interaction=nonstopmode main.tex > build.log 2>&1; then
  echo "==> OK: presentation/main.pdf"
  echo "==> Done. Quit VS Code completely (Cmd+Q) and reopen it so it picks up the new PATH."
else
  echo "==> Build failed. LaTeX errors:"
  grep -A3 "^!" main.log | head -n 30
  exit 1
fi
