#!/bin/bash

#SBATCH --job-name=lora-gpu-techmed
#SBATCH --partition=sequana_gpu_shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --gpus=1
#SBATCH --output=results/job_gpu_%j.out
#SBATCH --error=results/job_gpu_%j.err

# Job SLURM para execução em GPU
# Autor: Sistema HPC - TechMed
# Cluster: Santos Dumont (configuração de exemplo)

echo "=== JOB GPU INICIADO ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Data/Hora: $(date)"

# Modules necessários (ajuste conforme cluster)
# Descomente e ajuste as linhas abaixo para seu cluster
# module load cuda/11.8
# module load python/3.10
# module load pytorch/2.0

# Configuração de ambiente
export CUDA_VISIBLE_DEVICES=0
echo "GPU disponível: $CUDA_VISIBLE_DEVICES"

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
SAVE_DIR="results/lora-distilgpt2-gpu"
TRAIN_PATH="data_sample/train.txt"
VAL_PATH="data_sample/val.txt"

echo "=== ETAPA 1: TREINAMENTO LORA ==="

# Executar treinamento LoRA (configuração otimizada para cluster)
python src/train_lora.py \
    --base_model $BASE_MODEL \
    --train_path $TRAIN_PATH \
    --val_path $VAL_PATH \
    --save_dir $SAVE_DIR \
    --epochs 1 \
    --max_steps 100 \
    --lr 2e-4 \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_dropout 0.1

echo ""
echo "=== ETAPA 2: PROFILING INFERÊNCIA ==="

# Executar profiling de inferência
bash scripts/profile.sh infer

echo ""
echo "=== ESTATÍSTICAS GPU ==="
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi
else
    echo "nvidia-smi não disponível"
fi

echo ""
echo "=== JOB GPU CONCLUÍDO ==="
echo "Data/Hora fim: $(date)"
