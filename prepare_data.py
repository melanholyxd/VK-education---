"""
Скрипт для загрузки и подготовки датасетов VK
"""
from datasets import load_dataset
import json
import os

def download_vk_datasets():
    """Загружает датасеты GQA-ru и MMBench-ru от VK"""
    print("Загрузка GQA-ru датасета...")
    
    # Загружаем изображения (images) и инструкции (instructions) отдельно
    print("  - train_balanced_images (изображения)...")
    gqa_train_images = load_dataset("deepvk/GQA-ru", "train_balanced_images")
    
    print("  - train_balanced_instructions (вопросы и ответы)...")
    gqa_train_instructions = load_dataset("deepvk/GQA-ru", "train_balanced_instructions")
    
    print("  - testdev_balanced_images (изображения)...")
    gqa_test_images = load_dataset("deepvk/GQA-ru", "testdev_balanced_images")
    
    print("  - testdev_balanced_instructions (вопросы и ответы)...")
    gqa_test_instructions = load_dataset("deepvk/GQA-ru", "testdev_balanced_instructions")
    
    # Статистика
    train_img_split = list(gqa_train_images.keys())[0]
    train_inst_split = list(gqa_train_instructions.keys())[0]
    test_img_split = list(gqa_test_images.keys())[0]
    test_inst_split = list(gqa_test_instructions.keys())[0]
    
    print(f"\n✅ Загружено:")
    print(f"   Train: {len(gqa_train_images[train_img_split])} изображений, {len(gqa_train_instructions[train_inst_split])} вопросов")
    print(f"   Test: {len(gqa_test_images[test_img_split])} изображений, {len(gqa_test_instructions[test_inst_split])} вопросов")
    
    print("\nЗагрузка MMBench-ru датасета...")
    try:
        mmbench_dataset = load_dataset("deepvk/MMBench-ru")
        print(f"✅ MMBench-ru загружен")
    except:
        print(f"⚠️ MMBench-ru не загружен")
        mmbench_dataset = None
    
    # Сохраняем
    os.makedirs("./data", exist_ok=True)
    
    return {
        'train_images': gqa_train_images,
        'train_instructions': gqa_train_instructions,
        'test_images': gqa_test_images,
        'test_instructions': gqa_test_instructions,
        'mmbench': mmbench_dataset
    }

def merge_images_and_instructions(images_dataset, instructions_dataset):
    """Объединяет изображения и инструкции по imageId"""
    img_split = list(images_dataset.keys())[0]
    inst_split = list(instructions_dataset.keys())[0]
    
    images = images_dataset[img_split]
    instructions = instructions_dataset[inst_split]
    
    print(f"\nСоздание индекса изображений...")
    # Создаём словарь {imageId: PIL.Image}
    image_dict = {}
    for item in images:
        image_dict[item['id']] = item['image']
    
    print(f"  Найдено {len(image_dict)} уникальных изображений")
    
    # Объединяем
    merged_data = []
    missing_images = 0
    
    for item in instructions:
        image_id = item['imageId']
        
        if image_id in image_dict:
            merged_item = {
                'id': item['id'],
                'imageId': image_id,
                'image': image_dict[image_id],
                'question': item['question'],
                'answer': item['answer'],
                'fullAnswer': item['fullAnswer']
            }
            merged_data.append(merged_item)
        else:
            missing_images += 1
    
    if missing_images > 0:
        print(f"  ⚠️ Не найдено {missing_images} изображений")
    
    print(f"  ✅ Создано {len(merged_data)} примеров с изображениями")
    
    return merged_data

def prepare_llava_format(merged_data, output_file, max_samples=None):
    """Конвертирует объединённые данные для обучения"""
    print(f"\n📝 Подготовка данных для обучения...")
    print(f"   Всего примеров: {len(merged_data)}")
    
    if max_samples and max_samples < len(merged_data):
        merged_data = merged_data[:max_samples]
        print(f"   Выбрано: {max_samples}")
    
    llava_data = []
    
    for idx, item in enumerate(merged_data):
        conversation = {
            "id": item['id'],
            "image": item['image'],
            "conversations": [
                {
                    "from": "human",
                    "value": f"<image>\n{item['question']}"
                },
                {
                    "from": "gpt",
                    "value": item['fullAnswer']  # Используем полный ответ
                }
            ]
        }
        llava_data.append(conversation)
        
        if (idx + 1) % 1000 == 0:
            print(f"   {idx + 1}/{len(merged_data)}...")
    
    print(f"✅ Обработано {len(llava_data)} примеров")
    
    # Сохраняем JSON метаданные
    json_data = []
    for item in llava_data:
        json_data.append({
            "id": item["id"],
            "conversations": item["conversations"]
        })
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)
    print(f"✅ Сохранено: {output_file}")
    
    # Сохраняем HuggingFace Dataset с изображениями
    from datasets import Dataset
    hf_dataset = Dataset.from_dict({
        "id": [item["id"] for item in llava_data],
        "image": [item["image"] for item in llava_data],
        "conversations": [item["conversations"] for item in llava_data]
    })
    
    dataset_file = output_file.replace('.json', '_dataset')
    hf_dataset.save_to_disk(dataset_file)
    print(f"✅ Сохранено: {dataset_file}")

if __name__ == "__main__":
    print("="*60)
    print("🚀 ПОДГОТОВКА ДАТАСЕТОВ VK")
    print("="*60)
    
    # Загружаем все датасеты
    datasets = download_vk_datasets()
    
    print("\n" + "="*60)
    print("ОБЪЕДИНЕНИЕ ИЗОБРАЖЕНИЙ И ИНСТРУКЦИЙ")
    print("="*60)
    
    # Объединяем train
    print("\n📦 Train датасет:")
    train_merged = merge_images_and_instructions(
        datasets['train_images'],
        datasets['train_instructions']
    )
    
    # Объединяем test
    print("\n📦 Test датасет:")
    test_merged = merge_images_and_instructions(
        datasets['test_images'],
        datasets['test_instructions']
    )
    
    print("\n" + "="*60)
    print("КОНВЕРТАЦИЯ В ФОРМАТ ДЛЯ ОБУЧЕНИЯ")
    print("="*60)
    
    # Подготавливаем данные
    prepare_llava_format(train_merged, "./data/gqa_train.json", max_samples=5000)
    prepare_llava_format(test_merged, "./data/gqa_test.json", max_samples=1000)
    
    print("\n" + "="*60)
    print("✅ ВСЁ ГОТОВО!")
    print("="*60)
    print("\nСозданные файлы:")
    print("  📄 ./data/gqa_train.json (метаданные)")
    print("  📁 ./data/gqa_train_dataset/ (полный датасет с изображениями)")
    print("  📄 ./data/gqa_test.json (метаданные)")
    print("  📁 ./data/gqa_test_dataset/ (полный датасет с изображениями)")
    print("\n📝 Следующий шаг:")
    print("   python train_vlm.py")
