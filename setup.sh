#!/bin/bash
set -e

echo "🚀 Setting up virtual environment and installing dependencies..."

# Create venv if it doesn't exist
if [ ! -d "venv" ]; then
    python3 -m venv .venv
fi

# Activate venv
source .venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install dependencies
pip install -r requirements.txt

echo "✅ Setup complete. Run 'source venv/bin/activate' to activate the environment."
