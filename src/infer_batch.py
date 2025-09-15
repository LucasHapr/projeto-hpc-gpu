"""
Script de Inferência em Lote com Métricas de Performance
Autor: Sistema HPC - TechMed
"""

import argparse
import time
import torch
import numpy as np
from typing import List, Dict
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from tqdm import tqdm
from utils import batchify, timer, format_metrics, setup_logging


def parse_args():
    """Parse argumentos da linha de comando."""
    parser = argparse.ArgumentParser(description="Inferência em lote com métricas de performance")
    
    # Argumentos obrigatórios
    parser.add_argument("--base_model", type=str, default="distilgpt2",
                      help="Nome do modelo base (default: distilgpt2)")
    parser.add_argument("--adapter_dir", type=str, default=None,
                      help="Diretório do adapter LoRA (opcional)")
    parser.add_argument("--prompts", type=str, required=True,
                      help="Arquivo com prompts para inferência")
    
    # Parâmetros de inferência
    parser.add_argument("--batch_size", type=int, default=8,
                      help="Tamanho do lote (default: 8)")
    parser.add_argument("--max_new_tokens", type=int, default=32,
                      help="Máximo de novos tokens (default: 32)")
    parser.add_argument("--iters", type=int, default=10,
                      help="Número de iterações (default: 10)")
    
    # Hardware
    parser.add_argument("--no_cuda", action="store_true",
                      help="Forçar uso de CPU")
    
    return parser.parse_args()


def load_prompts(file_path: str) -> List[str]:
    """
    Carregar prompts do arquivo.
    
    Args:
        file_path: Caminho para arquivo de prompts
        
    Returns:
        Lista de prompts
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        prompts = [line.strip() for line in f if line.strip()]
    
    return prompts


def load_model_and_tokenizer(args):
    """
    Carregar modelo base e adapter LoRA (se disponível).
    
    Args:
        args: Argumentos de configuração
        
    Returns:
        Tuple (modelo, tokenizer)
    """
    logger = setup_logging()
    
    # Configurar device
    if args.no_cuda or not torch.cuda.is_available():
        device = "cpu"
        logger.info("Usando CPU para inferência")
    else:
        device = "cuda"
        logger.info(f"Usando GPU: {torch.cuda.get_device_name()}")
    
    # Carregar tokenizer e modelo base
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForCausalLM.from_pretrained(args.base_model)
    
    # Configurar pad_token se necessário
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Carregar adapter LoRA se disponível
    if args.adapter_dir:
        logger.info(f"Carregando adapter LoRA de: {args.adapter_dir}")
        model = PeftModel.from_pretrained(model, args.adapter_dir)
        model = model.merge_and_unload()  # Otimização para inferência
    
    model.to(device)
    model.eval()
    
    return model, tokenizer, device


def run_batch_inference(model, tokenizer, prompts: List[str], 
                       max_new_tokens: int, device: str) -> Dict:
    """
    Executar inferência em lote e medir métricas.
    
    Args:
        model: Modelo carregado
        tokenizer: Tokenizer
        prompts: Lista de prompts
        max_new_tokens: Máximo de novos tokens
        device: Device (cpu/cuda)
        
    Returns:
        Dicionário com métricas do batch
    """
    # Tokenizar prompts
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Sincronizar CUDA antes de iniciar medição
    if device == "cuda":
        torch.cuda.synchronize()
    
    start_time = time.perf_counter()
    
    # Gerar tokens
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Sincronizar CUDA após geração
    if device == "cuda":
        torch.cuda.synchronize()
    
    end_time = time.perf_counter()
    
    # Calcular métricas
    batch_time = end_time - start_time
    total_new_tokens = len(prompts) * max_new_tokens
    tokens_per_second = total_new_tokens / batch_time
    
    # Decodificar respostas (opcional, para verificação)
    responses = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    
    return {
        "batch_time": batch_time,
        "tokens_generated": total_new_tokens,
        "tokens_per_second": tokens_per_second,
        "batch_size": len(prompts),
        "responses": responses
    }


def calculate_percentiles(latencies: List[float]) -> Dict[str, float]:
    """
    Calcular percentis de latência.
    
    Args:
        latencies: Lista de latências (segundos)
        
    Returns:
        Dicionário com percentis
    """
    latencies_ms = [l * 1000 for l in latencies]  # Converter para ms
    
    return {
        "p50_ms": np.percentile(latencies_ms, 50),
        "p95_ms": np.percentile(latencies_ms, 95),
        "mean_ms": np.mean(latencies_ms),
        "std_ms": np.std(latencies_ms)
    }


def main():
    """Função principal de inferência."""
    args = parse_args()
    logger = setup_logging()
    
    logger.info("=== INICIO INFERÊNCIA EM LOTE ===")
    logger.info(f"Modelo base: {args.base_model}")
    logger.info(f"Adapter LoRA: {args.adapter_dir}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Max new tokens: {args.max_new_tokens}")
    logger.info(f"Iterações: {args.iters}")
    
    # Carregar modelo e tokenizer
    with timer("Carregamento do modelo"):
        model, tokenizer, device = load_model_and_tokenizer(args)
    
    # Carregar prompts
    with timer("Carregamento dos prompts"):
        all_prompts = load_prompts(args.prompts)
        logger.info(f"Carregados {len(all_prompts)} prompts")
    
    # Executar inferência por múltiplas iterações
    logger.info("=== INICIANDO INFERÊNCIA ===")
    
    all_metrics = []
    total_tokens = 0
    total_time = 0.0
    
    with timer("Inferência completa"):
        for iteration in range(args.iters):
            logger.info(f"Iteração {iteration + 1}/{args.iters}")
            
            # Processar em lotes
            iteration_metrics = []
            
            for batch_idx, prompt_batch in enumerate(batchify(all_prompts, args.batch_size)):
                # Executar inferência no batch
                batch_metrics = run_batch_inference(
                    model, tokenizer, prompt_batch, 
                    args.max_new_tokens, device
                )
                
                iteration_metrics.append(batch_metrics)
                total_tokens += batch_metrics["tokens_generated"]
                total_time += batch_metrics["batch_time"]
                
                # Log progresso
                if (batch_idx + 1) % 5 == 0:
                    logger.info(f"  Batch {batch_idx + 1}: {batch_metrics['tokens_per_second']:.2f} tokens/s")
            
            all_metrics.extend(iteration_metrics)
    
    # Calcular métricas finais
    logger.info("=== CALCULANDO MÉTRICAS FINAIS ===")
    
    latencies = [m["batch_time"] for m in all_metrics]
    tokens_per_sec_list = [m["tokens_per_second"] for m in all_metrics]
    
    # Estatísticas de latência
    latency_stats = calculate_percentiles(latencies)
    
    # Estatísticas de throughput
    overall_tokens_per_sec = total_tokens / total_time
    
    # Resumo final
    final_metrics = {
        "total_tokens_generated": total_tokens,
        "total_time_seconds": total_time,
        "overall_tokens_per_sec": overall_tokens_per_sec,
        "num_batches": len(all_metrics),
        "avg_batch_size": args.batch_size,
        **latency_stats
    }
    
    # Imprimir resultados finais
    logger.info("=== RESULTADOS FINAIS ===")
    logger.info(f"Tokens gerados: {final_metrics['total_tokens_generated']}")
    logger.info(f"Tempo total: {final_metrics['total_time_seconds']:.4f}s")
    logger.info(f"Tokens/s: {final_metrics['overall_tokens_per_sec']:.2f}")
    logger.info(f"Latência p50: {final_metrics['p50_ms']:.2f}ms")
    logger.info(f"Latência p95: {final_metrics['p95_ms']:.2f}ms")
    
    # Salvar métricas em arquivo
    import json
    metrics_file = "results/inference_metrics.json"
    with open(metrics_file, 'w') as f:
        json.dump(final_metrics, f, indent=2)
    
    logger.info(f"Métricas salvas em: {metrics_file}")
    logger.info("=== INFERÊNCIA CONCLUÍDA ===")
    
    # Print para captura pelos scripts
    print(f"\n=== SUMÁRIO FINAL ===")
    print(f"tokens_gerados: {final_metrics['total_tokens_generated']}")
    print(f"tempo_total: {final_metrics['total_time_seconds']:.4f}s")
    print(f"tokens_por_segundo: {final_metrics['overall_tokens_per_sec']:.2f}")
    print(f"latencia_p50: {final_metrics['p50_ms']:.2f}ms")
    print(f"latencia_p95: {final_metrics['p95_ms']:.2f}ms")


if __name__ == "__main__":
    main()
