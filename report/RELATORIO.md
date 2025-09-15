# Relatório - Fine-tuning LoRA + Inference Batching para TechMed

**Autor:** Lucas Henrique Aparecido Rodrigues 
**Data:** 11/09/2025
**Instituição:** Uni-Facef 
**Disciplina:** Computação de Alto Desempenho  

## 1. Problema e Relevância

### 1.1 Contexto TechMed
A aplicação de modelos de linguagem em tecnologia médica (TechMed) enfrenta desafios únicos relacionados à adaptação de domínio, privacidade de dados e requisitos de performance. O fine-tuning tradicional de modelos grandes demanda recursos computacionais significativos, enquanto aplicações médicas críticas requerem baixa latência e alta confiabilidade.

### 1.2 LoRA (Low-Rank Adaptation)
LoRA oferece uma solução eficiente ao permitir adaptação de modelos com uma fração dos parâmetros treináveis (~0.1% do modelo original), mantendo qualidade comparável ao fine-tuning completo. Esta abordagem é especialmente relevante em TechMed onde:
- Dados médicos são sensíveis e limitados
- Recursos computacionais podem ser restritos
- Necessidade de especialização rápida para domínios específicos

### 1.3 Inference Batching
O processamento em lote otimiza o throughput de GPU, crucial para aplicações médicas que processam múltiplas consultas simultaneamente (telemedicina, análise de prontuários em massa, sistemas de apoio à decisão).

## 2. Arquitetura e Paralelismo

### 2.1 Arquitetura LoRA
```
Modelo Base (Frozen) → LoRA Adapter (Trainable) → Output
- Matrices A e B de baixo rank
- Adaptação eficiente de camadas de atenção
- Preservação do conhecimento base
```

### 2.2 Estratégia de Paralelismo GPU
- **Data Parallelism:** Processamento de lotes múltiplos
- **Tensor Parallelism:** [Futuro] Distribuição de tensores grandes
- **Pipeline Parallelism:** [Futuro] Segmentação de camadas

### 2.3 Possibilidades Multi-GPU
- **DistributedDataParallel (DDP):** Para treinamento distribuído
- **Model Parallelism:** Para modelos que excedem memória de GPU única
- **Gradient Accumulation:** Para simular batch sizes maiores

## 3. Dados e I/O

### 3.1 Dataset Sintético TechMed
O projeto utiliza dados sintéticos focados em:
- Confidencialidade médica
- Boas práticas em IA médica  
- Conceitos de fine-tuning para domínio médico
- Regulamentações e validação clínica

**Características:**
- Train: 10 exemplos representativos
- Validation: 4 exemplos para avaliação
- Prompts: 8 consultas típicas de aplicações médicas

### 3.2 Cache Hugging Face
**Configuração para Ambientes Offline:**
```bash
export HF_HOME="/scratch/${USER}/hf_cache"
export TRANSFORMERS_CACHE="/scratch/${USER}/transformers_cache"
export TRANSFORMERS_OFFLINE=1
```

### 3.3 Uso de /scratch no Santos Dumont
- **Localização:** `/scratch/${USER}/`
- **Benefícios:** I/O otimizado, espaço temporário
- **Gestão:** Limpeza automática, backup necessário

## 4. Metodologia Experimental

### 4.1 Matriz de Execuções
Configure e execute os seguintes experimentos:

| Experimento | batch_size | iters | max_new_tokens | epochs | max_steps |
|-------------|------------|-------|----------------|--------|-----------|
| Exp-1       | 4          | 20    | 32             | 1      | 50        |
| Exp-2       | 8          | 20    | 32             | 1      | 50        |
| Exp-3       | 16         | 20    | 32             | 1      | 50        |
| Exp-4       | 32         | 20    | 32             | 1      | 50        |
| Exp-5       | 8          | 20    | 64             | 1      | 100       |
| Exp-6       | 16         | 20    | 64             | 1      | 100       |
| Exp-7       | 8          | 20    | 32             | 2      | 200       |
| Exp-8       | 16         | 20    | 32             | 2      | 200       |

### 4.2 Métricas Coletadas
- **Throughput:** tokens/s
- **Latência:** p50, p95 (ms)
- **Recursos:** Uso de GPU/CPU, memória
- **Qualidade:** Loss de treinamento

### 4.3 Comandos de Execução
```bash
# Experimento local
bash scripts/run_local.sh

# Experimento GPU cluster
sbatch scripts/job_gpu.slurm

# Profiling específico
bash scripts/profile.sh infer
```

## 5. Resultados

### 5.1 Performance de Treinamento
[PREENCHER COM SEUS RESULTADOS]

| Configuração | Tempo/Época (s) | Loss Final | GPU Memory (GB) |
|--------------|-----------------|------------|-----------------|
| LoRA r=16    |                |            |                 |
| LoRA r=32    |                |            |                 |
| CPU Fallback |                |            |                 |

### 5.2 Performance de Inferência
[PREENCHER COM SEUS RESULTADOS]

| batch_size | tokens/s | p50 (ms) | p95 (ms) | GPU Util (%) |
|------------|----------|----------|----------|--------------|
| 4          |          |          |          |              |
| 8          |          |          |          |              |
| 16         |          |          |          |              |
| 32         |          |          |          |              |

### 5.3 Análise Comparativa
[PREENCHER COM ANÁLISE DOS RESULTADOS]

**Observações:**
- Relação batch_size vs throughput
- Ponto ótimo de latência vs throughput  
- Impacto do LoRA na performance
- Diferenças GPU vs CPU

### 5.4 Gráficos (Opcional)
[INSERIR GRÁFICOS DE PERFORMANCE SE DISPONÍVEL]
- Throughput vs Batch Size
- Latência Distribution (p50/p95)
- GPU Utilization over Time

## 6. Gargalos Identificados

### 6.1 Memória GPU
- **Problema:** Limitação para batch sizes grandes
- **Soluções:** Gradient checkpointing, mixed precision
- **Observado:** [DESCREVER LIMITAÇÕES ENCONTRADAS]

### 6.2 I/O do Modelo
- **Problema:** Carregamento inicial do modelo
- **Soluções:** Model caching, quantização
- **Observado:** [DESCREVER TEMPOS DE CARREGAMENTO]

### 6.3 Kernel Overhead
- **Problema:** Overhead de kernels CUDA pequenos
- **Soluções:** Kernel fusion, batch size otimizado
- **Observado:** [DESCREVER COMPORTAMENTO]

## 7. Limitações e Próximos Passos

### 7.1 Limitações Atuais
- **Dataset:** Sintético, limitado em diversidade
- **Modelo:** DistilGPT-2 (pequeno para aplicações reais)
- **Avaliação:** Métricas técnicas apenas (sem validação clínica)
- **Hardware:** Testes limitados a configuração disponível

### 7.2 Melhorias Técnicas
**LoRA 8-bit com bitsandbytes:**
```python
from peft import LoraConfig
from transformers import BitsAndBytesConfig

# Configuração 8-bit
bnb_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_threshold=6.0
)
```

**Quantização INT8:**
- Redução de memória ~50%
- Manutenção de qualidade
- Compatibilidade com LoRA

### 7.3 Expansões Multi-GPU
```python
# Configuração DDP
torch.distributed.init_process_group()
model = DistributedDataParallel(model)
```

### 7.4 Profiling Avançado
**NVIDIA Nsight Systems:**
```bash
nsys profile --trace=cuda,nvtx python src/infer_batch.py
```

**PyTorch Profiler:**
```python
with torch.profiler.profile() as prof:
    # código de inferência
```

## 8. Conclusão

### 8.1 Síntese Prática para TechMed
[PREENCHER COM SUAS CONCLUSÕES]

**Principais Achados:**
- Eficácia do LoRA para fine-tuning eficiente
- Impacto do batching na performance
- Viabilidade para aplicações médicas

**Recomendações para Implementação:**
- Configuração ótima de batch size
- Estratégias de deployment
- Considerações de privacidade e regulamentação

### 8.2 Contribuições Técnicas
- Pipeline reprodutível LoRA + Batching
- Benchmarks específicos para TechMed
- Framework extensível para outros modelos

### 8.3 Impacto Potencial
O trabalho estabelece fundações para:
- Implementação eficiente de IA médica
- Redução de custos computacionais
- Aceleração de pesquisa em TechMed

---

**Código fonte:** `projeto-hpc-gpu-lora/`  
**Reprodutibilidade:** Todos os experimentos são reprodutíveis via scripts fornecidos  
**Licença:** Uso acadêmico
