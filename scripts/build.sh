#!/bin/bash

# Script de Build - Setup do Ambiente
# Autor: Sistema HPC - TechMed

set -e  # Parar em caso de erro

echo "=== INICIANDO SETUP DO AMBIENTE ==="

# Verificar Python
python_version=$(python3 --version 2>&1)
echo "Python detectado: $python_version"

if ! command -v python3 &> /dev/null; then
    echo "ERRO: Python 3 não encontrado!"
    echo "Por favor, instale Python 3.10+ antes de continuar."
    exit 1
fi

# Criar virtual environment
echo "Criando virtual environment..."
if [ -d ".venv" ]; then
    echo "Virtual environment já existe. Removendo..."
    rm -rf .venv
fi

python3 -m venv .venv

# Ativar virtual environment
echo "Ativando virtual environment..."
source .venv/bin/activate

# Atualizar pip
echo "Atualizando pip..."
pip install --upgrade pip

# Instalar dependências
echo "Instalando dependências..."
pip install -r env/requirements.txt

# Verificar instalação
echo "=== VERIFICANDO INSTALAÇÃO ==="
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA disponível: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name()}')

import transformers
print(f'Transformers: {transformers.__version__}')

import peft
print(f'PEFT: {peft.__version__}')
"

echo "=== SETUP CONCLUÍDO COM SUCESSO ==="
echo ""
echo "Para ativar o ambiente:"
echo "  source .venv/bin/activate"
echo ""
echo "Para executar o pipeline:"
echo "  bash scripts/run_local.sh"
