import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import json
import os
import matplotlib.pyplot as plt  # 绘图
from collections import Counter

# ===================== 强制使用 CPU =====================
DEVICE = torch.device('cpu')

# ===================== 超参数 =====================
EMBED_SIZE = 128
HIDDEN_SIZE = 256
NUM_LAYERS = 2
BATCH_SIZE = 1
LEARNING_RATE = 0.001
NUM_EPOCHS = 15

# ===================== 修复 matplotlib 中文 + 不弹窗 =====================
plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文
plt.rcParams['axes.unicode_minus'] = False  # 负号
plt.switch_backend('Agg')  # 禁用PyCharm弹窗，彻底解决报错


# ===================== 数据集：所有诗句都参与训练 =====================
class PoetryDataset(Dataset):
    def __init__(self, json_files):
        self.poems = []

        # 加载你4个JSON文件
        for file in json_files:
            if os.path.exists(file):
                print(f"✅ 已找到文件：{file}")
                try:
                    with open(file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        if isinstance(data, list):
                            for item in data:
                                if "paragraphs" in item:
                                    self.poems.extend(item["paragraphs"])
                except:
                    pass

        # 全部保留参与训练，不过滤长度
        processed_poems = []
        for poem in self.poems:
            s = ''.join([c for c in poem if c not in '，。！？；：""'' '])
            if len(s) >= 5:
                processed_poems.append(s)
        self.poems = processed_poems

        # 兜底
        if len(self.poems) == 0:
            self.poems = ["床前明月光疑是地上霜举头望明月低头思故乡"]

        # 字典
        chars = [c for poem in self.poems for c in poem]
        count = Counter(chars)
        self.char2idx = {c: i + 1 for i, (c, _) in enumerate(count.items())}
        self.char2idx['<PAD>'] = 0
        self.idx2char = {i: c for c, i in self.char2idx.items()}
        self.vocab_size = len(self.char2idx)

    def __len__(self):
        return len(self.poems)

    def __getitem__(self, idx):
        poem = self.poems[idx]
        ids = [self.char2idx[c] for c in poem]
        return torch.tensor(ids[:-1], device=DEVICE), torch.tensor(ids[1:], device=DEVICE)


# ===================== 模型 =====================
class PoemModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_SIZE)
        self.lstm = nn.LSTM(EMBED_SIZE, HIDDEN_SIZE, NUM_LAYERS, batch_first=True)
        self.fc = nn.Linear(HIDDEN_SIZE, vocab_size)

    def forward(self, x, hidden=None):
        x = self.embedding(x)
        out, hidden = self.lstm(x, hidden)
        return self.fc(out), hidden


# ===================== 训练 =====================
def train(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0
    for x, y in loader:
        optimizer.zero_grad()
        output, _ = model(x)
        loss = criterion(output.reshape(-1, model.fc.out_features), y.reshape(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


# ===================== 生成七言绝句 =====================
def generate_poem(model, dataset, start="明月", max_len=28):
    model.eval()
    chars = list(start)
    hidden = None
    with torch.no_grad():
        for c in chars:
            idx = torch.tensor([[dataset.char2idx[c]]], device=DEVICE)
            _, hidden = model(idx, hidden)
        for _ in range(max_len - len(chars)):
            idx = torch.tensor([[dataset.char2idx[chars[-1]]]], device=DEVICE)
            out, hidden = model(idx, hidden)
            next_idx = out.argmax(-1).item()
            chars.append(dataset.idx2char[next_idx])
    poem = ''.join(chars)
    return f"{poem[:7]}，{poem[7:14]}。\n{poem[14:21]}，{poem[21:28]}。"


# ===================== 解决长度不一致报错 =====================
def collate_fn(batch):
    return batch[0][0].unsqueeze(0), batch[0][1].unsqueeze(0)


# ===================== 主程序 =====================
if __name__ == "__main__":
    JSON_FILES = [
        r"D:\python 神经网络\古诗生成\pythonProject1\poet.song.40000.json",
        r"D:\python 神经网络\古诗生成\pythonProject1\poet.song.41000.json",
        r"D:\python 神经网络\古诗生成\pythonProject1\poet.song.42000.json",
        r"D:\python 神经网络\古诗生成\pythonProject1\poet.song.43000.json"
    ]

    print("正在加载全部诗句训练...")
    dataset = PoetryDataset(JSON_FILES)

    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=collate_fn
    )

    model = PoemModel(dataset.vocab_size).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"总诗句数量：{len(dataset.poems)}")
    print("开始训练（CPU）...\n")

    loss_history = []
    for epoch in range(NUM_EPOCHS):
        loss = train(model, dataloader, criterion, optimizer)
        loss_history.append(loss)
        print(f"Epoch {epoch + 1:2d}/{NUM_EPOCHS} | Loss: {loss:.4f}")

    # ===================== 自动保存图片，不弹窗！=====================
    plt.figure(figsize=(8, 4))
    plt.plot(loss_history)
    plt.title("训练损失曲线")
    plt.xlabel("训练轮次")
    plt.ylabel("损失值")
    plt.tight_layout()
    plt.savefig("loss_curve.png")  # 自动保存
    plt.close()

    print("\n✅ 损失图已保存到：D:\\python 神经网络\\古诗生成\\pythonProject1\\loss_curve.png")

    print("\n==== 生成七言绝句（明月开头）====")
    print(generate_poem(model, dataset, start="明月"))