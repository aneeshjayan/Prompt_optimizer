#!/bin/bash

# AWS Deployment Script for AI Prompt Optimizer
# This script automates the deployment to AWS EC2 with GPU support

set -e

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}AI Prompt Optimizer - AWS Deployment${NC}"
echo -e "${GREEN}========================================${NC}"

# Check if AWS CLI is installed
if ! command -v aws &> /dev/null; then
    echo -e "${RED}Error: AWS CLI is not installed${NC}"
    echo "Please install it: https://aws.amazon.com/cli/"
    exit 1
fi

# Check if required environment variables are set
required_vars=("AWS_REGION" "KEY_PAIR_NAME" "SECURITY_GROUP_ID")
for var in "${required_vars[@]}"; do
    if [ -z "${!var}" ]; then
        echo -e "${RED}Error: $var is not set${NC}"
        echo "Please set all required environment variables"
        exit 1
    fi
done

echo -e "${YELLOW}Configuration:${NC}"
echo "  AWS Region: $AWS_REGION"
echo "  Key Pair: $KEY_PAIR_NAME"
echo "  Security Group: $SECURITY_GROUP_ID"
echo ""

# Instance configuration
INSTANCE_TYPE="${INSTANCE_TYPE:-g4dn.xlarge}"  # GPU instance
AMI_ID="${AMI_ID:-ami-0c55b159cbfafe1f0}"      # Deep Learning AMI (Ubuntu)
VOLUME_SIZE="${VOLUME_SIZE:-100}"               # GB

echo -e "${YELLOW}Instance Configuration:${NC}"
echo "  Instance Type: $INSTANCE_TYPE"
echo "  AMI ID: $AMI_ID"
echo "  Volume Size: ${VOLUME_SIZE}GB"
echo ""

# Create user data script for instance initialization
cat > /tmp/user-data.sh << 'EOF'
#!/bin/bash

# Update system
apt-get update
apt-get upgrade -y

# Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sh get-docker.sh
systemctl enable docker
systemctl start docker

# Install NVIDIA Container Toolkit
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | tee /etc/apt/sources.list.d/nvidia-docker.list
apt-get update
apt-get install -y nvidia-container-toolkit
systemctl restart docker

# Install Docker Compose
curl -L "https://github.com/docker/compose/releases/latest/download/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
chmod +x /usr/local/bin/docker-compose

# Create app directory
mkdir -p /opt/prompt-optimizer
cd /opt/prompt-optimizer

echo "Instance initialized successfully"
EOF

# Launch EC2 instance
echo -e "${GREEN}Launching EC2 instance...${NC}"

INSTANCE_ID=$(aws ec2 run-instances \
    --region "$AWS_REGION" \
    --image-id "$AMI_ID" \
    --instance-type "$INSTANCE_TYPE" \
    --key-name "$KEY_PAIR_NAME" \
    --security-group-ids "$SECURITY_GROUP_ID" \
    --block-device-mappings "[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":$VOLUME_SIZE,\"VolumeType\":\"gp3\"}}]" \
    --user-data file:///tmp/user-data.sh \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=PromptOptimizer},{Key=Project,Value=AIPromptOptimizer}]" \
    --query 'Instances[0].InstanceId' \
    --output text)

echo -e "${GREEN}Instance launched: $INSTANCE_ID${NC}"

# Wait for instance to be running
echo -e "${YELLOW}Waiting for instance to be running...${NC}"
aws ec2 wait instance-running --region "$AWS_REGION" --instance-ids "$INSTANCE_ID"

# Get public IP
PUBLIC_IP=$(aws ec2 describe-instances \
    --region "$AWS_REGION" \
    --instance-ids "$INSTANCE_ID" \
    --query 'Reservations[0].Instances[0].PublicIpAddress' \
    --output text)

echo -e "${GREEN}Instance is running!${NC}"
echo -e "${GREEN}Public IP: $PUBLIC_IP${NC}"

# Save instance information
cat > instance-info.txt << EOF
Instance ID: $INSTANCE_ID
Public IP: $PUBLIC_IP
Region: $AWS_REGION
Instance Type: $INSTANCE_TYPE
Launch Time: $(date)

SSH Command:
ssh -i ~/.ssh/$KEY_PAIR_NAME.pem ubuntu@$PUBLIC_IP

Application URLs (after deployment):
Frontend: http://$PUBLIC_IP
Backend API: http://$PUBLIC_IP:8000
API Docs: http://$PUBLIC_IP:8000/docs
EOF

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Deployment Information Saved${NC}"
echo -e "${GREEN}========================================${NC}"
cat instance-info.txt

echo ""
echo -e "${YELLOW}Next Steps:${NC}"
echo "1. Wait 5-10 minutes for instance initialization"
echo "2. SSH into the instance:"
echo -e "   ${GREEN}ssh -i ~/.ssh/$KEY_PAIR_NAME.pem ubuntu@$PUBLIC_IP${NC}"
echo "3. Copy your code to the instance"
echo "4. Run: cd /opt/prompt-optimizer && docker-compose up -d"
echo ""
echo -e "${GREEN}Deployment script completed!${NC}"
