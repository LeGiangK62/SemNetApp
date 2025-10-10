#!/bin/bash
set -e

# --- System Dependency Check and Installation ---
# List all required system packages in this string, separated by spaces.
REQUIRED_PACKAGES="python3.12-venv python3-tk xterm"

# This will hold the list of packages that are actually missing.
PACKAGES_TO_INSTALL=""

echo "🔎 Checking for required system packages..."
for pkg in $REQUIRED_PACKAGES; do
    # Check if the package is installed. '&> /dev/null' hides output.
    if ! dpkg -s "$pkg" &> /dev/null; then
        echo "❗️ Package '$pkg' is missing."
        # Add the missing package to our installation list.
        PACKAGES_TO_INSTALL+="$pkg "
    else
        echo "✅ Package '$pkg' is already installed."
    fi
done

# If the installation list is not empty, then install the missing packages.
if [ -n "$PACKAGES_TO_INSTALL" ]; then
    echo "🔑 Sudo privileges are needed to install missing packages."
    sudo apt update
    sudo apt install -y $PACKAGES_TO_INSTALL
fi
# --- End of Dependency Check ---


echo "🚀 Setting up virtual environment..."

# Clean up any failed virtual environment from a previous run.
if [ -d ".venv" ]; then
    echo "🧹 Removing previous '.venv' directory."
    rm -rf .venv
fi

# Create the virtual environment.
python3 -m venv .venv

# Activate the virtual environment.
source .venv/bin/activate

echo "📦 Installing Python packages from requirements.txt..."

# Upgrade pip and install dependencies from the requirements file.
pip install --upgrade pip
pip install -r requirements.txt

echo "✅ Setup complete! Run 'source .venv/bin/activate' to use the environment."