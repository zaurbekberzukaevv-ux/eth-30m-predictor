import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ====================== НАСТРОЙКИ ======================
CSV_FILENAME = "eth_30m.csv"          # ← Убедись, что имя правильное!

DATA_DIR = Path("../data")
# =======================================================

print("🚀 Загружаем данные...")
df = pd.read_csv(DATA_DIR / CSV_FILENAME)

print(f"✅ Датасет загружен: {df.shape[0]:,} строк, {df.shape[1]} колонок\n")

# Показываем колонки
print("Колонки:")
for i, col in enumerate(df.columns, 1):
    print(f"  {i}. {col}")

# === ИСПРАВЛЕННАЯ ОБРАБОТКА ДАТЫ ===
print("\n🔄 Преобразуем колонку date...")
df['date'] = pd.to_datetime(df['date'], format='ISO8601', utc=True)

print(f"✅ Время успешно преобразовано!")
print(f"Период данных: с {df['date'].iloc[0]} по {df['date'].iloc[-1]}")

# Сортируем по времени
df = df.sort_values('date').reset_index(drop=True)

# Базовая информация
print(f"\nПропущенных значений: {df.isnull().sum().sum()}")
print(f"Дубликатов: {df.duplicated().sum()}")

print("\nСтатистика Close цены:")
print(df['close'].describe())

# === Сохраняем очищенные данные ===
df.to_parquet(DATA_DIR / "eth_30m_clean.parquet", index=False)
print("\n✅ Данные сохранены в parquet формате")

# === Графики ===
plt.figure(figsize=(14, 10))

plt.subplot(2, 1, 1)
plt.plot(df['close'].tail(3000))
plt.title('Цена Close ETH (последние ~62 дня)')
plt.grid(True)

plt.subplot(2, 2, 3)
df['close'].pct_change().tail(10000).hist(bins=150, alpha=0.7)
plt.title('Распределение 30-минутных изменений')
plt.grid(True)

plt.subplot(2, 2, 4)
df['volume'].tail(5000).plot()
plt.title('Объём торгов')
plt.grid(True)

plt.tight_layout()
plt.savefig('01_price_overview.png', dpi=200, bbox_inches='tight')
plt.show()

print("\n🎉 Этап 1 успешно завершён!")