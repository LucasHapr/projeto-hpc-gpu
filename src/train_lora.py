"""
Script de Fine-tuning LoRA para Modelos de Linguagem
Autor: Sistema HPC - TechMed
"""

import argparse
import os
import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    TextDataset,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
from utils import timer, setup_logging


def parse_args():
    """Parse argumentos da linha de comando."""
    parser = argparse.ArgumentParser(description="Fine-tuning LoRA para modelos de linguagem")
    
    # Argumentos obrigatórios
    parser.add_argument("--base_model", type=str, default="distilgpt2",
                      help="Nome do modelo base (default: distilgpt2)")
    parser.add_argument("--train_path", type=str, required=True,
                      help="Caminho para dados de treino")
    parser.add_argument("--val_path", type=str, required=True,
                      help="Caminho para dados de validação")
    parser.add_argument("--save_dir", type=str, required=True,
                      help="Diretório para salvar o adapter LoRA")
    
    # Parâmetros de treinamento
    parser.add_argument("--epochs", type=int, default=1,
                      help="Número de épocas (default: 1)")
    parser.add_argument("--max_steps", type=int, default=50,
                      help="Máximo de passos de treinamento (default: 50)")
    parser.add_argument("--lr", type=float, default=2e-4,
                      help="Learning rate (default: 2e-4)")
    
    # Parâmetros LoRA
    parser.add_argument("--lora_r", type=int, default=16,
                      help="Rank do LoRA (default: 16)")
    parser.add_argument("--lora_alpha", type=int, default=32,
                      help="Alpha do LoRA (default: 32)")
    parser.add_argument("--lora_dropout", type=float, default=0.1,
                      help="Dropout do LoRA (default: 0.1)")
    
    # Hardware
    parser.add_argument("--no_cuda", action="store_true",
                      help="Forçar uso de CPU")
    
    return parser.parse_args()


def load_dataset(tokenizer, file_path, block_size=128):
    """
    Carregar dataset de texto simples.
    
    Args:
        tokenizer: Tokenizer do modelo
        file_path: Caminho para arquivo de texto
        block_size: Tamanho dos blocos de texto
        
    Returns:
        TextDataset tokenizado
    """
    return TextDataset(
        tokenizer=tokenizer,
        file_path=file_path,
        block_size=block_size,
    )


def setup_lora_model(model, args):
    """
    Configurar e aplicar LoRA ao modelo.
    
    Args:
        model: Modelo base carregado
        args: Argumentos de configuração
        
    Returns:
        Modelo com LoRA aplicado
    """
    # Configuração LoRA
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["c_attn", "c_proj"],  # Para GPT-2/DistilGPT-2
    )
    
    # Aplicar LoRA
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model


def main():
    """Função principal de treinamento."""
    args = parse_args()
    logger = setup_logging()
    
    # Configurar device
    if args.no_cuda or not torch.cuda.is_available():
        device = "cpu"
        logger.info("Usando CPU para treinamento")
    else:
        device = "cuda"
        logger.info(f"Usando GPU: {torch.cuda.get_device_name()}")
    
    logger.info(f"Modelo base: {args.base_model}")
    logger.info(f"Diretório de saída: {args.save_dir}")
    logger.info(f"Max steps: {args.max_steps}")
    
    # Carregar tokenizer e modelo
    with timer("Carregamento do modelo e tokenizer"):
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
        model = AutoModelForCausalLM.from_pretrained(args.base_model)
        
        # Configurar pad_token se necessário
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model.to(device)
    
    # Aplicar LoRA
    with timer("Configuração LoRA"):
        model = setup_lora_model(model, args)
    
    # Carregar datasets
    with timer("Carregamento dos dados"):
        train_dataset = load_dataset(tokenizer, args.train_path)
        val_dataset = load_dataset(tokenizer, args.val_path)
        
        logger.info(f"Dataset treino: {len(train_dataset)} exemplos")
        logger.info(f"Dataset validação: {len(val_dataset)} exemplos")
    
    # Configurar data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )
    
    # Configurar argumentos de treinamento
    training_args = TrainingArguments(
        output_dir=args.save_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        warmup_steps=10,
        learning_rate=args.lr,
        logging_dir=f"{args.save_dir}/logs",
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=25,
        save_strategy="steps",
        save_steps=args.max_steps,
        fp16=device == "cuda",  # FP16 apenas em GPU
        dataloader_drop_last=True,
        remove_unused_columns=False,
    )
    
    # Configurar trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )
    
    # Executar treinamento
    with timer("Treinamento LoRA"):
        trainer.train()
    
    # Salvar apenas o adapter LoRA e tokenizer
    with timer("Salvamento do modelo"):
        os.makedirs(args.save_dir, exist_ok=True)
        
        # Salvar adapter LoRA
        model.save_pretrained(args.save_dir)
        
        # Salvar tokenizer
        tokenizer.save_pretrained(args.save_dir)
        
        logger.info(f"Adapter LoRA salvo em: {args.save_dir}")
    
    logger.info("Treinamento concluído com sucesso!")


if __name__ == "__main__":
    main()
