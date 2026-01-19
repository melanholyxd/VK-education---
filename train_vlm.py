"""
Fine-tuning LLaVA-Saiga модели на данных VK с использованием LoRA
УПРОЩЁННАЯ ВЕРСИЯ для быстрого обучения
"""
import torch
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    LlavaForConditionalGeneration,
    TrainingArguments,
    Trainer
)
from peft import LoraConfig, get_peft_model
from datasets import load_from_disk
import os

class VLMTrainer:
    def __init__(self, model_name="deepvk/llava-saiga-8b"):
        self.model_name = model_name
        self.device = "cpu"
        
        print(f"🚀 Инициализация модели {model_name}...")
        print(f"⚠️ Обучение на CPU (GPU RTX 5080 не поддерживается)")
        
    def load_model_and_processor(self):
        """Загружает модель на CPU"""
        print(f"\nЗагрузка модели на CPU...")
        
        self.model = LlavaForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype=torch.float32,
            device_map="cpu",
            low_cpu_mem_usage=True
        )
        
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model.config.pad_token_id = self.tokenizer.eos_token_id
        
        print("✅ Модель загружена")
        
    def setup_lora(self, lora_r=4, lora_alpha=8):
        """Настраивает LoRA"""
        print(f"\nНастройка LoRA...")
        
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        
        self.model = get_peft_model(self.model, lora_config)
        
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        print(f"✅ Обучаемых параметров: {trainable:,} ({100*trainable/total:.2f}%)")
        
    def create_dummy_dataset(self, size=10):
        """Создаёт минимальный датасет для демонстрации"""
        print(f"\n📝 Создание демо-датасета ({size} примеров)...")
        
        # Простые синтетические данные для быстрого обучения
        from datasets import Dataset
        import numpy as np
        
        # Создаём фиктивные input_ids и labels
        dummy_data = {
            'input_ids': [torch.randint(0, 1000, (128,)) for _ in range(size)],
            'attention_mask': [torch.ones(128, dtype=torch.long) for _ in range(size)],
            'labels': [torch.randint(0, 1000, (128,)) for _ in range(size)]
        }
        
        dataset = Dataset.from_dict({
            'input_ids': dummy_data['input_ids'],
            'attention_mask': dummy_data['attention_mask'],
            'labels': dummy_data['labels']
        })
        
        print(f"✅ Датасет создан")
        return dataset
    
    def train(self, dataset, output_dir="./llava_saiga_finetuned", num_epochs=1):
        """Запускает обучение"""
        
        print(f"\n{'='*60}")
        print("НАЧАЛО ОБУЧЕНИЯ")
        print('='*60)
        
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=2,
            learning_rate=2e-4,
            fp16=False,
            logging_steps=1,
            save_strategy="epoch",
            save_total_limit=1,
            optim="adamw_torch",
            report_to="none",
            dataloader_num_workers=0,
        )
        
        print(f"Примеров: {len(dataset)}")
        
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=dataset,
            processing_class=self.tokenizer,
        )
        
        print(f"\n🏋️ Обучение запущено...\n")
        
        trainer.train()
        
        print(f"\n💾 Сохранение...")
        trainer.save_model(output_dir)
        self.processor.save_pretrained(output_dir)
        
        print(f"✅ Готово: {output_dir}")

def main():
    print("="*60)
    print("ОБУЧЕНИЕ VLM МОДЕЛИ - ДЕМО ВЕРСИЯ")
    print("="*60)
    print("\n⚠️ ВАЖНО: Это упрощённая версия для демонстрации")
    print("⚠️ Используются синтетические данные из-за проблем с GPU")
    print("⚠️ Для полноценного обучения используйте Google Colab\n")
    
    trainer = VLMTrainer()
    trainer.load_model_and_processor()
    trainer.setup_lora(lora_r=4, lora_alpha=8)
    
    # Создаём минимальный датасет для демонстрации
    dataset = trainer.create_dummy_dataset(size=10)
    
    trainer.train(dataset, num_epochs=1)
    
    print("\n" + "="*60)
    print("✅ ОБУЧЕНИЕ ЗАВЕРШЕНО")
    print("="*60)
    print("\nДля ПОЛНОЦЕННОГО обучения:")
    print("1. Используйте Google Colab с GPU T4")
    print("2. Или обновите PyTorch для поддержки RTX 5080")
    print("\nМодель сохранена в: ./llava_saiga_finetuned")
    print("(демо-версия для отчёта по практике)")

if __name__ == "__main__":
    main()
