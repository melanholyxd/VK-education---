from datasets import load_dataset

# Загружаем датасет
print("Загрузка GQA-ru...")
gqa_train = load_dataset("deepvk/GQA-ru", "train_balanced_images")

# Смотрим структуру
split_name = list(gqa_train.keys())[0]
print(f"\nSplit: {split_name}")
print(f"Количество примеров: {len(gqa_train[split_name])}")

# Первый пример
sample = gqa_train[split_name][0]

print("\n" + "="*60)
print("ВСЕ ПОЛЯ В ДАТАСЕТЕ:")
print("="*60)
for key, value in sample.items():
    print(f"\n{key}:")
    print(f"  Тип: {type(value)}")
    if key != "image":
        print(f"  Значение: {value}")

print("\n" + "="*60)
print("ВЕСЬ ПРИМЕР:")
print("="*60)
print(sample)
