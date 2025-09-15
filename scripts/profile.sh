#!/bin/bash

# Script de Profiling - Coleta de Métricas de Inferência
# Autor: Sistema HPC - TechMed

set -e  # Parar em caso de erro

# Verificar argumento
if [ $# -eq 0 ]; then
    echo "Uso: $0 <modo>"
    echo "Modos disponíveis: infer, train"
    exit 1
fi

MODE=$1

echo "=== PROFILING INICIADO - MODO: $MODE ==="
echo "Data/Hora: $(date)"

# Configurações
BASE_MODEL="distilgpt2"
PROMPTS_PATH="data_sample/prompts.txt"

case $MODE in
    "infer")
        echo "=== PROFILING DE INFERÊNCIA ==="
        
        # Verificar se existe adapter LoRA
        if [ -d "results/lora-distilgpt2" ]; then
            ADAPTER_DIR="results/lora-distilgpt2"
            echo "Usando adapter LoRA: $ADAPTER_DIR"
        elif [ -d "results/lora-distilgpt2-gpu" ]; then
            ADAPTER_DIR="results/lora-distilgpt2-gpu"
            echo "Usando adapter LoRA: $ADAPTER_DIR"
        elif [ -d "results/lora-distilgpt2-cpu" ]; then
            ADAPTER_DIR="results/lora-distilgpt2-cpu"
            echo "Usando adapter LoRA: $ADAPTER_DIR"
        else
            ADAPTER_DIR=""
            echo "Nenhum adapter LoRA encontrado - usando modelo base"
        fi
        
        # Executar inferência com configurações de profiling
        if [ -n "$ADAPTER_DIR" ]; then
            python src/infer_batch.py \
                --base_model $BASE_MODEL \
                --adapter_dir $ADAPTER_DIR \
                --prompts $PROMPTS_PATH \
                --batch_size 16 \
                --max_new_tokens 64 \
                --iters 20
        else
            python src/infer_batch.py \
                --base_model $BASE_MODEL \
                --prompts $PROMPTS_PATH \
                --batch_size 16 \
                --max_new_tokens 64 \
                --iters 20
        fi
        ;;
        
    "train")
        echo "=== PROFILING DE TREINAMENTO ==="
        
        # Configurações para profiling de treino
        SAVE_DIR="results/lora-profile"
        TRAIN_PATH="data_sample/train.txt"
        VAL_PATH="data_sample/val.txt"
        
        python src/train_lora.py \
            --base_model $BASE_MODEL \
            --train_path $TRAIN_PATH \
            --val_path $VAL_PATH \
            --save_dir $SAVE_DIR \
            --epochs 1 \
            --max_steps 100 \
            --lr 2e-4 \
            --lora_r 16 \
            --lora_alpha 32
        ;;
        
    *)
        echo "ERRO: Modo '$MODE' não reconhecido"
        echo "Modos disponíveis: infer, train"
        exit 1
        ;;
esac

echo ""
echo "=== INFORMAÇÕES DO SISTEMA ==="

# Verificar GPU
if command -v nvidia-smi &> /dev/null; then
    echo "=== STATUS GPU ==="
    nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu \
               --format=csv,noheader,nounits
    echo ""
    echo "=== PROCESSOS GPU ==="
    nvidia-smi pmon -c 1 2>/dev/null || echo "Nenhum processo GPU ativo"
else
    echo "GPU: nvidia-smi não disponível"
fi

echo ""
echo "=== RECURSOS SISTEMA ==="
echo "CPU: $(nproc) cores"
echo "RAM total: $(free -h | awk 'NR==2{print $2}')"
echo "RAM usada: $(free -h | awk 'NR==2{print $3}')"
echo "Load average: $(uptime | awk -F'load average:' '{print $2}')"

echo ""
echo "=== PROFILING CONCLUÍDO ==="
echo "Data/Hora fim: $(date)"
