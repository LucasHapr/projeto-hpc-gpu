#!/bin/bash

# Script de Execução Local - Pipeline Completo
# Autor: Sistema HPC - TechMed

set -e  # Parar em caso de erro

echo "=== PIPELINE COMPLETO - EXECUÇÃO LOCAL ==="

# Ativar virtual environment
if [ ! -d ".venv" ]; then
    echo "ERRO: Virtual environment não encontrado!"
    echo "Execute primeiro: bash scripts/build.sh"
    exit 1
fi

echo "Ativando virtual environment..."
source .venv/bin/activate

# Verificar estrutura
echo "Verificando estrutura do projeto..."
mkdir -p results

# Configurações
BASE_MODEL="distilgpt2"
SAVE_DIR="results/lora-distilgpt2"
TRAIN_PATH="data_sample/train.txt"
VAL_PATH="data_sample/val.txt"
PROMPTS_PATH="data_sample/prompts.txt"

echo "=== ETAPA 1: FINE-TUNING LORA ==="
echo "Modelo base: $BASE_MODEL"
echo "Diretório de saída: $SAVE_DIR"

# Executar treinamento LoRA
python src/train_lora.py \
    --base_model $BASE_MODEL \
    --train_path $TRAIN_PATH \
    --val_path $VAL_PATH \
    --save_dir $SAVE_DIR \
    --epochs 1 \
    --max_steps 50 \
    --lr 2e-4 \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_dropout 0.1

echo ""
echo "=== ETAPA 2: INFERÊNCIA EM LOTE ==="
echo "Adapter LoRA: $SAVE_DIR"
echo "Batch size: 8"

# Executar inferência em lote
python src/infer_batch.py \
    --base_model $BASE_MODEL \
    --adapter_dir $SAVE_DIR \
    --prompts $PROMPTS_PATH \
    --batch_size 8 \
    --max_new_tokens 32 \
    --iters 10

echo ""
echo "=== PIPELINE CONCLUÍDO ==="
echo "Resultados salvos em: $SAVE_DIR"
echo "Métricas disponíveis em: results/inference_metrics.json"
