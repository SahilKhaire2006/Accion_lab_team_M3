#!/bin/bash
# EC2 Instance Setup Script — Clinical Scribe
# Run this ONCE after launching a new EC2 instance.
# Instance type: t3.medium (backend only) or g4dn.xlarge (with GPU for NeMo)
#
# Usage:
#   chmod +x ec2_setup.sh
#   ./ec2_setup.sh

set -e
echo "========================================"
echo " Clinical Scribe — EC2 Setup"
echo "========================================"

# ── 1. System update ─────────────────────────────────────────────────────
echo "[1/7] Updating system..."
sudo apt-get update -y
sudo apt-get upgrade -y

# ── 2. Install Docker ─────────────────────────────────────────────────────
echo "[2/7] Installing Docker..."
sudo apt-get install -y ca-certificates curl gnupg
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | \
    sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
    https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
    sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update -y
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
sudo usermod -aG docker ubuntu
echo "Docker installed"

# ── 3. Install Docker Compose ─────────────────────────────────────────────
echo "[3/7] Installing Docker Compose..."
sudo curl -L "https://github.com/docker/compose/releases/latest/download/docker-compose-$(uname -s)-$(uname -m)" \
    -o /usr/local/bin/docker-compose
sudo chmod +x /usr/local/bin/docker-compose
docker-compose --version
echo "Docker Compose installed"

# ── 4. Install Jenkins ────────────────────────────────────────────────────
echo "[4/7] Installing Jenkins..."
sudo apt-get install -y openjdk-17-jdk
curl -fsSL https://pkg.jenkins.io/debian-stable/jenkins.io-2023.key | \
    sudo tee /usr/share/keyrings/jenkins-keyring.asc > /dev/null
echo "deb [signed-by=/usr/share/keyrings/jenkins-keyring.asc] \
    https://pkg.jenkins.io/debian-stable binary/" | \
    sudo tee /etc/apt/sources.list.d/jenkins.list > /dev/null
sudo apt-get update -y
sudo apt-get install -y jenkins
sudo systemctl start jenkins
sudo systemctl enable jenkins
echo "Jenkins installed — access at http://YOUR_EC2_IP:8080"
echo "Initial admin password:"
sudo cat /var/lib/jenkins/secrets/initialAdminPassword

# ── 5. Add Jenkins to Docker group ───────────────────────────────────────
echo "[5/7] Configuring Jenkins Docker access..."
sudo usermod -aG docker jenkins
sudo systemctl restart jenkins

# ── 6. Clone the application ─────────────────────────────────────────────
echo "[6/7] Cloning application..."
mkdir -p /home/ubuntu/clinical-scribe
cd /home/ubuntu/clinical-scribe
# Replace YOUR_GITHUB_REPO with actual URL
git clone https://github.com/SahilKhaire2006/Accion_lab_team_M3.git . || \
    git pull origin main
echo "Application cloned"

# ── 7. Create .env file ───────────────────────────────────────────────────
echo "[7/7] Creating .env..."
cat > /home/ubuntu/clinical-scribe/.env << 'EOF'
NEMO_SPEECH_HOST=127.0.0.1
NEMO_SPEECH_WS_PORT=8090
NVIDIA_ASR_MODEL=nemotron-3.5
NVIDIA_DIARIZATION_MODEL=nemotron-3-diarization
MAX_SPEAKERS=2
SAMPLE_RATE=16000
FIRST_SPEAKER_ROLE=Doctor
SECOND_SPEAKER_ROLE=Patient
HOST=0.0.0.0
PORT=8000
EOF

echo ""
echo "========================================"
echo " Setup Complete!"
echo "========================================"
echo ""
echo " Jenkins:  http://$(curl -s ifconfig.me):8080"
echo " App:      http://$(curl -s ifconfig.me):80  (after docker-compose up)"
echo ""
echo " Next steps:"
echo "  1. Install NeMo-Speech.cpp binary on this instance"
echo "  2. Run: docker-compose up -d"
echo "  3. Configure Jenkins pipeline with Jenkinsfile from repo"
echo "  4. Add GitHub webhook for auto-deploy on push"
echo ""
echo " REBOOT recommended: sudo reboot"
