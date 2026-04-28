#!/bin/bash
set -euo pipefail

echo "=== Setting up introspection-adapters ==="

# 1. Initialize safety-tooling submodule
echo "Initializing submodules..."
git submodule update --init

# 2. Patch safety-tooling dependency pins to be compatible with this project
echo "Patching safety-tooling dependency pins..."
ST_PYPROJECT="safety-tooling/pyproject.toml"
sed -i 's/"openai==1.70.0"/"openai>=2.12.0"/' "$ST_PYPROJECT"
sed -i 's/"anthropic==0.49.0"/"anthropic>=0.49.0"/' "$ST_PYPROJECT"
sed -i 's/"together==1.5.4"/"together>=1.5.4"/' "$ST_PYPROJECT"
sed -i 's/"transformers==4.50.3"/"transformers>=4.50.3"/' "$ST_PYPROJECT"
sed -i 's/"python-io==0.3"/"python-io>=0.3"/' "$ST_PYPROJECT"

# 3. Install dependencies
echo "Installing dependencies with uv..."
uv sync

# 4. Check for .env
if [ ! -f .env ]; then
    echo ""
    echo "WARNING: No .env file found. Create one with:"
    echo "  HF_TOKEN=<your-huggingface-token>"
    echo "  ANTHROPIC_API_KEY=<your-anthropic-api-key>"
fi

echo ""
echo "=== Setup complete ==="
