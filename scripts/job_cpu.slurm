#!/bin/bash

#SBATCH --job-name=lora-cpu-techmed
#SBATCH --partition=cpu_shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=results/job_cpu_%j.out
#SBATCH --error=results/job_cpu_%j.err

# Job SLURM para execução em CPU (fallback)
# Autor: Sistema HPC - TechMed
# Cluster: Santos Dumont (configuração de exemplo)

echo "=== JOB CPU INICIADO ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Data/Hora: $(date)"

# Modules necessários (ajuste conforme cluster)
# Descomente e ajuste as linhas abaixo para seu cluster
# module load python/3.10
# module load pytorch/2.0-cpu

# Configuração de ambiente
echo "CPUs disponíveis: $SLURM_CPUS_PER_TASK"

# Verificar Python
echo "Versão Python: $(python --version)"

# Configurar cache HF para /scratch (recomendado Santos Dumont)
export HF_HOME="/scratch/${USER}/hf_cache"
export TRANSFORMERS_CACHE="/scratch/${USER}/transformers_cache"
mkdir -p $HF_HOME $TRANSFORMERS_CACHE

# Navegar para diretório do projeto
cd $SLURM_SUBMIT_DIR

# Criar diretórios necessários
mkdir -p results

# Configurações
BASE_MODEL="distilgpt2"
SAVE_DIR="results/lora-distilgpt2-cpu"
TRAIN_PATH="data_sample/train.txt"
VAL_PATH="data_sample/val.txt"
PROMPTS_PATH="data_sample/prompts.txt"

echo "=== ETAPA 1: TREINAMENTO LORA (CPU) ==="

# Executar treinamento LoRA forçando CPU
python src/train_lora.py \
    --base_model $BASE_MODEL \
    --train_path $TRAIN_PATH \
    --val_path $VAL_PATH \
    --save_dir $SAVE_DIR \
    --epochs 1 \
    --max_steps 50 \
    --lr 2e-4 \
    --lora_r 8 \
    --lora_alpha 16 \
    --lora_dropout 0.1 \
    --no_cuda

echo ""
echo "=== ETAPA 2: INFERÊNCIA (CPU) ==="

# Executar inferência em lote forçando CPU
python src/infer_batch.py \
    --base_model $BASE_MODEL \
    --adapter_dir $SAVE_DIR \
    --prompts $PROMPTS_PATH \
    --batch_size 4 \
    --max_new_tokens 32 \
    --iters 5 \
    --no_cuda

echo ""
echo "=== ESTATÍSTICAS SISTEMA ==="
echo "Memória utilizada:"
free -h

echo ""
echo "Carga CPU:"
uptime

echo ""
echo "=== JOB CPU CONCLUÍDO ==="
echo "Data/Hora fim: $(date)"
