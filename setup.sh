#!/bin/bash
set -e

# --- Dependency Check and Installation ---
# Define the required package name
PACKAGE="python3.12-venv"

# Check if the package is installed using dpkg.
# The '&> /dev/null' part suppresses output.
if ! dpkg -s $PACKAGE &> /dev/null; then
    echo "❗️ The required system package '$PACKAGE' is not found."
    echo "🔑 Sudo privileges are needed to install it."
    
    # Update package list and install the missing package automatically
    sudo apt update
    sudo apt install -y $PACKAGE
fi
# --- End of Dependency Check ---


echo "🚀 Setting up virtual environment..."

# Clean up any failed virtual environment from a previous run
if [ -d ".venv" ]; then
    echo "🧹 Removing previous '.venv' directory."
    rm -rf .venv
fi

# Create the virtual environment
python3 -m venv .venv

# Activate the virtual environment
source .venv/bin/activate

echo "📦 Installing Python packages from requirements.txt..."

# Upgrade pip and install dependencies
pip install --upgrade pip
pip install -r requirements.txt

echo "✅ Setup complete! Run 'source .venv/bin/activate' to use the environment."
