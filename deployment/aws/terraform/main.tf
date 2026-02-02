# Terraform configuration for AWS deployment
# Alternative to shell scripts for infrastructure as code

terraform {
  required_version = ">= 1.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

# Variables
variable "aws_region" {
  description = "AWS region for deployment"
  type        = string
  default     = "us-east-1"
}

variable "instance_type" {
  description = "EC2 instance type (GPU)"
  type        = string
  default     = "g4dn.xlarge"
}

variable "key_pair_name" {
  description = "Name of SSH key pair"
  type        = string
}

variable "allowed_ssh_cidrs" {
  description = "CIDR blocks allowed to SSH"
  type        = list(string)
  default     = ["0.0.0.0/0"]  # Change this in production!
}

# Data sources
data "aws_ami" "ubuntu_gpu" {
  most_recent = true
  owners      = ["898082745236"]  # AWS Deep Learning AMI

  filter {
    name   = "name"
    values = ["Deep Learning AMI GPU PyTorch * (Ubuntu 22.04)*"]
  }

  filter {
    name   = "architecture"
    values = ["x86_64"]
  }

  filter {
    name   = "virtualization-type"
    values = ["hvm"]
  }
}

# Security Group
resource "aws_security_group" "prompt_optimizer" {
  name        = "prompt-optimizer-sg"
  description = "Security group for AI Prompt Optimizer"

  # SSH access
  ingress {
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = var.allowed_ssh_cidrs
    description = "SSH access"
  }

  # HTTP access (frontend)
  ingress {
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
    description = "HTTP access for frontend"
  }

  # HTTPS access
  ingress {
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
    description = "HTTPS access"
  }

  # Backend API
  ingress {
    from_port   = 8000
    to_port     = 8000
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
    description = "Backend API access"
  }

  # Outbound traffic
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
    description = "Allow all outbound"
  }

  tags = {
    Name    = "PromptOptimizerSG"
    Project = "AIPromptOptimizer"
  }
}

# EC2 Instance
resource "aws_instance" "prompt_optimizer" {
  ami           = data.aws_ami.ubuntu_gpu.id
  instance_type = var.instance_type
  key_name      = var.key_pair_name

  vpc_security_group_ids = [aws_security_group.prompt_optimizer.id]

  root_block_device {
    volume_size = 100
    volume_type = "gp3"
  }

  user_data = file("${path.module}/user-data.sh")

  tags = {
    Name    = "PromptOptimizer"
    Project = "AIPromptOptimizer"
  }
}

# Elastic IP (optional but recommended)
resource "aws_eip" "prompt_optimizer" {
  instance = aws_instance.prompt_optimizer.id
  domain   = "vpc"

  tags = {
    Name    = "PromptOptimizerEIP"
    Project = "AIPromptOptimizer"
  }
}

# Outputs
output "instance_id" {
  description = "EC2 instance ID"
  value       = aws_instance.prompt_optimizer.id
}

output "public_ip" {
  description = "Public IP address"
  value       = aws_eip.prompt_optimizer.public_ip
}

output "ssh_command" {
  description = "SSH command to connect"
  value       = "ssh -i ~/.ssh/${var.key_pair_name}.pem ubuntu@${aws_eip.prompt_optimizer.public_ip}"
}

output "frontend_url" {
  description = "Frontend URL"
  value       = "http://${aws_eip.prompt_optimizer.public_ip}"
}

output "backend_url" {
  description = "Backend API URL"
  value       = "http://${aws_eip.prompt_optimizer.public_ip}:8000"
}

output "api_docs_url" {
  description = "API documentation URL"
  value       = "http://${aws_eip.prompt_optimizer.public_ip}:8000/docs"
}
