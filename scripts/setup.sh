#!/usr/bin/env bash
# Install system and Python dependencies on a Runpod PyTorch pod.
set -euo pipefail
cd "$(dirname "$0")/.."

# ffmpeg decodes recorded questions for Whisper; espeak-ng gives Kokoro
# its phonemes for Spanish, French, Hindi, Italian and Portuguese
apt-get update -qq
apt-get install -y -qq ffmpeg espeak-ng > /dev/null

# Python packages (torch already ships with the template)
pip install -q -r requirements.txt

# The Mandarin voice is optional: skip it if its phonemizer won't install
pip install -q "misaki[zh]" || echo "Mandarin voice unavailable; continuing"
echo "Setup done."
