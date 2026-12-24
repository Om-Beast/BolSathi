#!/usr/bin/env bash
# Run once on a fresh Ubuntu 24.04 EC2 instance (t3.small or t4g.small), as the ubuntu user:
#   curl -fsSL https://raw.githubusercontent.com/Om-Beast/BolSathi/main/deploy/aws/setup.sh | bash
# Security group: allow inbound 22 (your IP only), 80 and 443.
set -euo pipefail

REPO="${REPO:-https://github.com/Om-Beast/BolSathi.git}"

sudo apt-get update -y
sudo apt-get install -y ca-certificates curl git
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
fi

[ -d BolSathi ] || git clone "$REPO" BolSathi
cd BolSathi

if [ ! -f .env ]; then
  read -rp "Domain pointing to this server (e.g. bolsathi.duckdns.org): " DOMAIN </dev/tty
  read -rsp "Gemini API key: " GEMINI </dev/tty; echo
  read -rsp "Sarvam API key: " SARVAM </dev/tty; echo
  umask 077
  cat > .env <<ENV
DOMAIN=${DOMAIN}
BOLSATHI_PROVIDER_MODE=real
BOLSATHI_GEMINI_API_KEY=${GEMINI}
BOLSATHI_SARVAM_API_KEY=${SARVAM}
ENV
fi

sudo docker compose --env-file .env -f docker-compose.yml -f deploy/aws/compose.prod.yml up -d --build
echo "Done. Open https://$(grep ^DOMAIN= .env | cut -d= -f2)  (first certificate can take ~30 s)"
