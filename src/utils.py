"""
Funções utilitárias para o projeto LoRA + Batching
Autor: Sistema HPC
"""

import time
import contextlib
from typing import List, Any, Iterator


@contextlib.contextmanager
def timer(name: str) -> Iterator[None]:
    """
    Context manager para medir tempo de execução.
    
    Args:
        name: Nome descritivo da operação
        
    Usage:
        with timer("Operação X"):
            # código a ser cronometrado
            pass
    """
    print(f"[TIMER] Iniciando: {name}")
    start_time = time.perf_counter()
    
    try:
        yield
    finally:
        end_time = time.perf_counter()
        elapsed = end_time - start_time
        print(f"[TIMER] {name}: {elapsed:.4f}s")


def batchify(items: List[Any], batch_size: int) -> Iterator[List[Any]]:
    """
    Divide uma lista em lotes de tamanho específico.
    
    Args:
        items: Lista de itens para dividir
        batch_size: Tamanho de cada lote
        
    Yields:
        Lotes da lista original
        
    Usage:
        for batch in batchify(data, 32):
            process_batch(batch)
    """
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


def format_metrics(metrics: dict) -> str:
    """
    Formatar métricas para exibição legível.
    
    Args:
        metrics: Dicionário com métricas
        
    Returns:
        String formatada das métricas
    """
    formatted = []
    for key, value in metrics.items():
        if isinstance(value, float):
            formatted.append(f"{key}: {value:.4f}")
        else:
            formatted.append(f"{key}: {value}")
    
    return " | ".join(formatted)


def setup_logging():
    """
    Configurar logging básico para o projeto.
    """
    import logging
    
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    return logging.getLogger(__name__)
