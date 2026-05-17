"""
ЭТАП 2: Создание оконного Dataset (универсальная основа)
Цель: Превращать любые OHLCV данные в последовательности (windows)
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

# ====================== НАСТРОЙКИ (легко менять) ======================
WINDOW_SIZE = 20          # Количество свечей в одном окне
TARGET_HORIZON = 1        # На сколько свечей вперёд предсказываем
BATCH_SIZE = 64

DATA_DIR = Path("../data")
# =====================================================================

print("🚀 Этап 2: Создание универсального оконного Dataset")

# Загружаем данные
df = pd.read_parquet(DATA_DIR / "eth_30m_clean.parquet")
print(f"✅ Загружено {len(df):,} свечей | Период: {df['date'].iloc[0]} — {df['date'].iloc[-1]}")

# Выбираем фичи (здесь легко добавить новые колонки в будущем)
feature_cols = ['open', 'high', 'low', 'close', 'volume']
data = df[feature_cols].values.astype(np.float32)

print(f"Используемые фичи ({len(feature_cols)} шт.): {feature_cols}")
print(f"Форма сырых данных: {data.shape} → Каждый сэмпл будет ({WINDOW_SIZE}, {len(feature_cols)})")

# ====================== УНИВЕРСАЛЬНЫЙ DATASET ======================
class WindowDataset(Dataset):
    """
    Универсальный класс. В будущем можно будет использовать 
    для любых данных (BTC, SOL, акции и т.д.)
    """
    def __init__(self, data: np.ndarray, window_size: int = 20, target_horizon: int = 1):
        self.data = data
        self.window_size = window_size
        self.target_horizon = target_horizon
    
    def __len__(self):
        return len(self.data) - self.window_size - self.target_horizon + 1
    
    def __getitem__(self, idx: int):
        # Окно входных данных
        x = self.data[idx : idx + self.window_size]                    # (20, 5)
        
        # Целевая доходность
        current_price = self.data[idx + self.window_size - 1, 3]       # close
        future_price = self.data[idx + self.window_size + self.target_horizon - 1, 3]
        y_return = (future_price / current_price) - 1.0
        
        return torch.from_numpy(x), torch.tensor(y_return, dtype=torch.float32)


# Создаём экземпляр
dataset = WindowDataset(data, WINDOW_SIZE, TARGET_HORIZON)

print(f"\n✅ Создано {len(dataset):,} окон")
print(f"Размер одного окна: {dataset[0][0].shape} (свечи × фичи)")

# Пример
x_example, y_example = dataset[12345]
print(f"Пример: y (ожидаемая доходность) = {y_example:.5f}")

# DataLoader — будет использоваться при обучении
dataloader = DataLoader(
    dataset, 
    batch_size=BATCH_SIZE, 
    shuffle=False,      # Пока False, потому что данные временные
    num_workers=0,
    pin_memory=False
)

print(f"DataLoader готов (batch_size={BATCH_SIZE})")
print("\n🎉 Этап 2 успешно завершён!")