#!/bin/bash

# Setup script to run ON the EC2 instance after SSH
# This deploys the application using Docker Compose

set -e

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Setting up AI Prompt Optimizer${NC}"
echo -e "${GREEN}========================================${NC}"

# Check if Docker is running
if ! docker ps > /dev/null 2>&1; then
    echo "Docker is not running. Starting Docker..."
    sudo systemctl start docker
fi

# Check if NVIDIA runtime is available
if ! docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi > /dev/null 2>&1; then
    echo "Warning: NVIDIA GPU runtime not available"
    echo "Please ensure NVIDIA drivers and nvidia-container-toolkit are installed"
fi

# Navigate to app directory
cd /opt/prompt-optimizer

# Pull latest code (if using git)
if [ -d ".git" ]; then
    echo -e "${YELLOW}Pulling latest code...${NC}"
    git pull
fi

# Create .env file if it doesn't exist
if [ ! -f "frontend/.env" ]; then
    echo -e "${YELLOW}Creating frontend .env file...${NC}"
    cat > frontend/.env << EOF
REACT_APP_API_URL=http://$(curl -s http://169.254.169.254/latest/meta-data/public-ipv4):8000
EOF
fi

# Build and start containers
echo -e "${GREEN}Building and starting containers...${NC}"
docker-compose down
docker-compose build
docker-compose up -d

# Wait for services to be healthy
echo -e "${YELLOW}Waiting for services to be healthy...${NC}"
sleep 10

# Check health
echo -e "${GREEN}Checking service health...${NC}"

backend_health=$(curl -s http://localhost:8000/health | grep -o '"status":"[^"]*"' || echo "unhealthy")
echo "Backend: $backend_health"

frontend_health=$(curl -s http://localhost/ > /dev/null 2>&1 && echo "healthy" || echo "unhealthy")
echo "Frontend: $frontend_health"

# Display logs
echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Deployment Complete!${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "View logs with:"
echo "  docker-compose logs -f"
echo ""
echo "Access the application:"
echo "  Frontend: http://$(curl -s http://169.254.169.254/latest/meta-data/public-ipv4)"
echo "  Backend API: http://$(curl -s http://169.254.169.254/latest/meta-data/public-ipv4):8000"
echo "  API Docs: http://$(curl -s http://169.254.169.254/latest/meta-data/public-ipv4):8000/docs"
echo ""
