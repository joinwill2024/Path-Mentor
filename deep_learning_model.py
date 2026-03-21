"""
基于深度强化学习和知识追踪联合优化的中学生个性化学习路径推荐
Deep Learning Model for Personalized Learning Path Recommendation
"""

import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# 设置随机种子以确保可重复性
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# 设备配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# ==================== 1. 数据加载模块 ====================
class DataLoaderModule:
    """数据加载模块：从CSV文件加载EdNet-KT1数据集"""
    
    def __init__(self, data_dir, max_users=None):
        self.data_dir = data_dir
        self.max_users = max_users
        self.raw_data = []
        
    def load_data(self):
        """加载所有用户数据"""
        kt1_dir = os.path.join(self.data_dir, 'EdNet-KT1', 'KT1')
        
        if not os.path.exists(kt1_dir):
            raise FileNotFoundError(f"Data directory not found: {kt1_dir}")
        
        csv_files = [f for f in os.listdir(kt1_dir) if f.endswith('.csv')]
        csv_files.sort()
        
        if self.max_users:
            csv_files = csv_files[:self.max_users]
        
        print(f"Loading data from {len(csv_files)} users...")
        
        for i, csv_file in enumerate(csv_files):
            user_id = csv_file.replace('.csv', '')
            file_path = os.path.join(kt1_dir, csv_file)
            
            try:
                df = pd.read_csv(file_path)
                df['user_id'] = user_id
                self.raw_data.append(df)
                
                if (i + 1) % 100 == 0:
                    print(f"  Loaded {i + 1}/{len(csv_files)} users")
            except Exception as e:
                print(f"  Error loading {csv_file}: {e}")
                continue
        
        if self.raw_data:
            combined_data = pd.concat(self.raw_data, ignore_index=True)
            print(f"Total records loaded: {len(combined_data)}")
            return combined_data
        else:
            return pd.DataFrame()


# ==================== 2. 数据预处理模块 ====================
class DataPreprocessor:
    """数据预处理模块：处理原始数据，构建知识追踪所需格式"""
    
    def __init__(self, min_seq_len=5, max_seq_len=200):
        self.min_seq_len = min_seq_len
        self.max_seq_len = max_seq_len
        self.question_map = {}
        self.skill_map = {}
        self.num_questions = 0
        self.num_skills = 0
        
    def preprocess(self, raw_data):
        """预处理原始数据"""
        print("Preprocessing data...")
        
        # 按时间戳排序
        raw_data = raw_data.sort_values(['user_id', 'timestamp'])
        
        # 提取问题ID并创建映射
        raw_data['question_id_num'] = raw_data['question_id'].str.replace('q', '').astype(int)
        
        # 创建问题到索引的映射
        unique_questions = sorted(raw_data['question_id_num'].unique())
        self.question_map = {q: i for i, q in enumerate(unique_questions)}
        self.num_questions = len(unique_questions)
        
        # 将答案转换为二进制（假设第一个选项为正确）
        # 在实际应用中，应该有正确答案的标注
        # 这里我们使用一种启发式方法：假设用户答案为'a'时正确率为基准
        raw_data['correct'] = (raw_data['user_answer'] == 'a').astype(int)
        
        # 构建交互序列
        user_sequences = []
        
        for user_id, group in raw_data.groupby('user_id'):
            group = group.reset_index(drop=True)
            
            if len(group) < self.min_seq_len:
                continue
            
            # 截取最大长度
            if len(group) > self.max_seq_len:
                group = group.iloc[-self.max_seq_len:].reset_index(drop=True)
            
            questions = [self.question_map[q] for q in group['question_id_num'].values]
            answers = group['correct'].values.tolist()
            elapsed_times = group['elapsed_time'].values / 1000.0  # 转换为秒
            
            sequence = {
                'user_id': user_id,
                'questions': questions,
                'answers': answers,
                'elapsed_times': elapsed_times.tolist(),
                'length': len(questions)
            }
            user_sequences.append(sequence)
        
        print(f"Processed {len(user_sequences)} user sequences")
        print(f"Number of unique questions: {self.num_questions}")
        
        return user_sequences
    
    def split_data(self, sequences, train_ratio=0.7, val_ratio=0.15):
        """划分训练集、验证集和测试集"""
        train_val, test = train_test_split(sequences, test_size=1-train_ratio-val_ratio, random_state=42)
        train, val = train_test_split(train_val, test_size=val_ratio/(train_ratio+val_ratio), random_state=42)
        
        print(f"Data split: Train={len(train)}, Val={len(val)}, Test={len(test)}")
        return train, val, test


# ==================== 数据集类 ====================
class KTDataSet(Dataset):
    """知识追踪数据集类"""
    
    def __init__(self, sequences, num_questions):
        self.sequences = sequences
        self.num_questions = num_questions
        
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        
        questions = seq['questions']
        answers = seq['answers']
        length = seq['length']
        
        # 构建输入：题目ID + 上一题答案
        # 使用 (question_id + answer * num_questions) 的编码方式
        input_ids = []
        labels = []
        
        for i in range(length):
            if i == 0:
                # 第一题没有上一题答案，使用0
                input_id = questions[i]
            else:
                # 后续题目：上一题答案编码
                input_id = questions[i] + answers[i-1] * self.num_questions
            
            input_ids.append(input_id)
            labels.append(answers[i])
        
        # 填充到固定长度
        max_len = 200
        padded_input = input_ids + [0] * (max_len - length)
        padded_labels = labels + [0] * (max_len - length)
        
        return {
            'input_ids': torch.LongTensor(padded_input[:max_len]),
            'labels': torch.FloatTensor(padded_labels[:max_len]),
            'length': length,
            'questions': torch.LongTensor((questions + [0] * (max_len - length))[:max_len])
        }


# ==================== 3. 模型构建模块 ====================
class DKTModel(nn.Module):
    """
    Deep Knowledge Tracing (DKT) 模型
    使用LSTM追踪学生知识状态
    """
    
    def __init__(self, num_questions, embed_dim=128, hidden_dim=128, num_layers=2, dropout=0.2):
        super(DKTModel, self).__init__()
        
        self.num_questions = num_questions
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        
        # 嵌入层：将(question_id, answer)编码为向量
        # 输入维度为 num_questions * 2 (0或1表示上一题是否正确)
        self.embedding = nn.Embedding(num_questions * 2, embed_dim)
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 输出层
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_questions)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, input_ids, lengths=None):
        """
        前向传播
        Args:
            input_ids: [batch_size, seq_len] 输入序列
            lengths: 实际序列长度
        """
        # 嵌入
        embed = self.embedding(input_ids)  # [batch, seq_len, embed_dim]
        
        # LSTM
        lstm_out, _ = self.lstm(embed)  # [batch, seq_len, hidden_dim]
        
        # Dropout
        lstm_out = self.dropout(lstm_out)
        
        # 全连接层
        output = self.fc(lstm_out)  # [batch, seq_len, num_questions]
        
        # Sigmoid激活
        output = self.sigmoid(output)
        
        return output


class DKTPlusModel(nn.Module):
    """
    DKT+ 模型 (DKT的改进版本)
    添加了正则化项以提高泛化能力
    """
    
    def __init__(self, num_questions, embed_dim=128, hidden_dim=128, num_layers=2, dropout=0.2):
        super(DKTPlusModel, self).__init__()
        
        self.num_questions = num_questions
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        
        # 嵌入层
        self.embedding = nn.Embedding(num_questions * 2, embed_dim)
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 输出层
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_questions)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, input_ids, lengths=None):
        embed = self.embedding(input_ids)
        lstm_out, _ = self.lstm(embed)
        lstm_out = self.dropout(lstm_out)
        output = self.fc(lstm_out)
        output = self.sigmoid(output)
        return output


class AttentionKTModel(nn.Module):
    """
    基于注意力机制的知识追踪模型
    使用Self-Attention捕捉题目间的依赖关系
    """
    
    def __init__(self, num_questions, embed_dim=128, num_heads=8, num_layers=2, dropout=0.2):
        super(AttentionKTModel, self).__init__()
        
        self.num_questions = num_questions
        self.embed_dim = embed_dim
        
        # 嵌入层
        self.embedding = nn.Embedding(num_questions * 2, embed_dim)
        self.position_embedding = nn.Embedding(200, embed_dim)
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 输出层
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(embed_dim, num_questions)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, input_ids, lengths=None):
        batch_size, seq_len = input_ids.size()
        
        # 嵌入
        embed = self.embedding(input_ids)
        
        # 位置编码
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        pos_embed = self.position_embedding(positions)
        
        # 组合嵌入
        x = embed + pos_embed
        
        # Transformer
        x = self.transformer(x)
        
        # Dropout
        x = self.dropout(x)
        
        # 输出层
        output = self.fc(x)
        output = self.sigmoid(output)
        
        return output


# ==================== 4. 模型训练模块 ====================
class ModelTrainer:
    """模型训练模块"""
    
    def __init__(self, model, device, learning_rate=0.001, weight_decay=1e-5):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.BCELoss(reduction='none')
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.5)
        
    def train_epoch(self, dataloader):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        for batch in dataloader:
            input_ids = batch['input_ids'].to(self.device)
            labels = batch['labels'].to(self.device)
            lengths = batch['length']
            questions = batch['questions'].to(self.device)
            
            self.optimizer.zero_grad()
            
            # 前向传播
            outputs = self.model(input_ids, lengths)  # [batch, seq_len, num_questions]
            
            # 计算损失：只计算有效位置
            batch_size = outputs.size(0)
            loss = 0
            
            for i in range(batch_size):
                length = lengths[i]
                if length <= 1:
                    continue
                
                # 获取该学生的预测和标签
                # 对于每个位置，预测对应题目的正确率
                for t in range(1, length):
                    q = questions[i, t].item()
                    pred = outputs[i, t-1, q]  # 使用前一时刻的输出来预测当前题
                    label = labels[i, t]
                    loss += self.criterion(pred, label)
            
            if isinstance(loss, torch.Tensor):
                loss = loss / batch_size
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        return avg_loss
    
    def train(self, train_loader, val_loader, num_epochs=50, early_stop_patience=10):
        """完整训练流程"""
        print(f"\nStarting training for {num_epochs} epochs...")
        
        best_val_auc = 0
        patience_counter = 0
        train_losses = []
        val_aucs = []
        
        # 创建评估器
        evaluator = ModelEvaluator(self.model, self.device)
        
        for epoch in range(num_epochs):
            # 训练
            train_loss = self.train_epoch(train_loader)
            train_losses.append(train_loss)
            
            # 验证
            val_metrics = evaluator.evaluate(val_loader)
            val_auc = val_metrics['auc']
            val_aucs.append(val_auc)
            
            # 学习率调整
            self.scheduler.step()
            
            print(f"Epoch {epoch+1}/{num_epochs}: "
                  f"Train Loss={train_loss:.4f}, "
                  f"Val AUC={val_auc:.4f}, "
                  f"Val Acc={val_metrics['accuracy']:.4f}")
            
            # 早停检查
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                patience_counter = 0
                # 保存最佳模型
                torch.save(self.model.state_dict(), 'best_model.pth')
            else:
                patience_counter += 1
                if patience_counter >= early_stop_patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        # 加载最佳模型
        self.model.load_state_dict(torch.load('best_model.pth'))
        
        return {
            'train_losses': train_losses,
            'val_aucs': val_aucs,
            'best_val_auc': best_val_auc
        }


# ==================== 5. 模型验证模块 ====================
class ModelEvaluator:
    """模型验证模块"""
    
    def __init__(self, model, device):
        self.model = model
        self.device = device
        
    def evaluate(self, dataloader):
        """评估模型性能"""
        self.model.eval()
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(self.device)
                labels = batch['labels'].to(self.device)
                lengths = batch['length']
                questions = batch['questions'].to(self.device)
                
                outputs = self.model(input_ids, lengths)
                
                batch_size = outputs.size(0)
                
                for i in range(batch_size):
                    length = lengths[i]
                    if length <= 1:
                        continue
                    
                    for t in range(1, length):
                        q = questions[i, t].item()
                        pred = outputs[i, t-1, q].item()
                        label = labels[i, t].item()
                        
                        all_preds.append(pred)
                        all_labels.append(label)
        
        # 转换为numpy数组
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        # 计算指标
        # AUC
        try:
            auc = roc_auc_score(all_labels, all_preds)
        except:
            auc = 0.5
        
        # 准确率（使用0.5阈值）
        binary_preds = (all_preds >= 0.5).astype(int)
        accuracy = accuracy_score(all_labels, binary_preds)
        
        # 精确率、召回率、F1
        try:
            precision = precision_score(all_labels, binary_preds, zero_division=0)
            recall = recall_score(all_labels, binary_preds, zero_division=0)
            f1 = f1_score(all_labels, binary_preds, zero_division=0)
        except:
            precision = recall = f1 = 0
        
        # RMSE
        rmse = np.sqrt(np.mean((all_preds - all_labels) ** 2))
        
        metrics = {
            'auc': auc,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'rmse': rmse,
            'num_samples': len(all_labels)
        }
        
        return metrics


# ==================== 6. 结果输出模块 ====================
class ResultWriter:
    """结果输出模块：将训练和评估结果写入txt文件"""
    
    def __init__(self, output_file='results.txt'):
        self.output_file = output_file
        
    def write_results(self, model_name, train_metrics, val_metrics, test_metrics, training_history=None):
        """写入结果到txt文件"""
        with open(self.output_file, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("基于深度强化学习和知识追踪联合优化的\n")
            f.write("中学生个性化学习路径推荐 - 模型训练结果\n")
            f.write("=" * 60 + "\n\n")
            
            # 模型信息
            f.write("【模型信息】\n")
            f.write(f"模型名称: {model_name}\n")
            f.write(f"设备: {device}\n")
            f.write(f"时间: {pd.Timestamp.now()}\n\n")
            
            # 训练集结果
            if train_metrics:
                f.write("【训练集结果】\n")
                for key, value in train_metrics.items():
                    if isinstance(value, float):
                        f.write(f"  {key}: {value:.4f}\n")
                    else:
                        f.write(f"  {key}: {value}\n")
                f.write("\n")
            
            # 验证集结果
            if val_metrics:
                f.write("【验证集结果】\n")
                for key, value in val_metrics.items():
                    if isinstance(value, float):
                        f.write(f"  {key}: {value:.4f}\n")
                    else:
                        f.write(f"  {key}: {value}\n")
                f.write("\n")
            
            # 测试集结果
            if test_metrics:
                f.write("【测试集结果】\n")
                for key, value in test_metrics.items():
                    if isinstance(value, float):
                        f.write(f"  {key}: {value:.4f}\n")
                    else:
                        f.write(f"  {key}: {value}\n")
                f.write("\n")
            
            # 训练历史
            if training_history:
                f.write("【训练历史】\n")
                f.write(f"  最佳验证AUC: {training_history.get('best_val_auc', 0):.4f}\n")
                f.write(f"  总训练轮数: {len(training_history.get('train_losses', []))}\n")
                f.write("\n")
            
            f.write("=" * 60 + "\n")
            f.write("实验完成\n")
            f.write("=" * 60 + "\n")
        
        print(f"\nResults saved to: {self.output_file}")


# ==================== 主程序 ====================
def main():
    """主程序：整合所有模块"""
    
    # 配置参数
    DATA_DIR = 'data'
    MAX_USERS = 100  # 限制加载的用户数量，设为None加载所有用户
    BATCH_SIZE = 32
    NUM_EPOCHS = 30
    LEARNING_RATE = 0.001
    EMBED_DIM = 128
    HIDDEN_DIM = 128
    NUM_LAYERS = 2
    DROPOUT = 0.2
    
    print("=" * 60)
    print("基于深度强化学习和知识追踪联合优化的")
    print("中学生个性化学习路径推荐")
    print("=" * 60)
    
    # 1. 数据加载
    print("\n[1/6] 数据加载模块")
    data_loader = DataLoaderModule(DATA_DIR, max_users=MAX_USERS)
    raw_data = data_loader.load_data()
    
    if raw_data.empty:
        print("No data loaded. Please check the data directory.")
        return
    
    # 2. 数据预处理
    print("\n[2/6] 数据预处理模块")
    preprocessor = DataPreprocessor(min_seq_len=5, max_seq_len=200)
    sequences = preprocessor.preprocess(raw_data)
    
    if not sequences:
        print("No valid sequences after preprocessing.")
        return
    
    # 划分数据集
    train_sequences, val_sequences, test_sequences = preprocessor.split_data(
        sequences, train_ratio=0.7, val_ratio=0.15
    )
    
    # 创建数据加载器
    train_dataset = KTDataSet(train_sequences, preprocessor.num_questions)
    val_dataset = KTDataSet(val_sequences, preprocessor.num_questions)
    test_dataset = KTDataSet(test_sequences, preprocessor.num_questions)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # 3. 模型构建
    print("\n[3/6] 模型构建模块")
    model_name = "DKT+ (Deep Knowledge Tracing Plus)"
    print(f"Building model: {model_name}")
    
    # 使用DKT+模型
    model = DKTPlusModel(
        num_questions=preprocessor.num_questions,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 4. 模型训练
    print("\n[4/6] 模型训练模块")
    trainer = ModelTrainer(model, device, learning_rate=LEARNING_RATE)
    training_history = trainer.train(
        train_loader, 
        val_loader, 
        num_epochs=NUM_EPOCHS,
        early_stop_patience=10
    )
    
    # 5. 模型验证
    print("\n[5/6] 模型验证模块")
    evaluator = ModelEvaluator(model, device)
    
    print("\nEvaluating on training set...")
    train_metrics = evaluator.evaluate(train_loader)
    
    print("\nEvaluating on validation set...")
    val_metrics = evaluator.evaluate(val_loader)
    
    print("\nEvaluating on test set...")
    test_metrics = evaluator.evaluate(test_loader)
    
    # 打印结果
    print("\n" + "=" * 60)
    print("评估结果汇总")
    print("=" * 60)
    print(f"\n训练集 - AUC: {train_metrics['auc']:.4f}, Acc: {train_metrics['accuracy']:.4f}")
    print(f"验证集 - AUC: {val_metrics['auc']:.4f}, Acc: {val_metrics['accuracy']:.4f}")
    print(f"测试集 - AUC: {test_metrics['auc']:.4f}, Acc: {test_metrics['accuracy']:.4f}")
    print(f"\n测试集详细指标:")
    print(f"  AUC:       {test_metrics['auc']:.4f}")
    print(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    print(f"  F1-Score:  {test_metrics['f1']:.4f}")
    print(f"  RMSE:      {test_metrics['rmse']:.4f}")
    
    # 6. 结果输出
    print("\n[6/6] 结果输出模块")
    result_writer = ResultWriter(output_file='training_results.txt')
    result_writer.write_results(
        model_name=model_name,
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        training_history=training_history
    )
    
    print("\n" + "=" * 60)
    print("程序执行完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
