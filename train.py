import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from tqdm import tqdm
from sklearn.metrics import f1_score, classification_report
from typing import Dict, List, Tuple
import argparse
from pathlib import Path
from collections import Counter


EMOTION_MERGE_MAP = {
    'Anger': 'Anger',
    'Disgust': 'Other',
    'Excited': 'Happy',
    'Fear': 'Other',
    'Frustration': 'Frustration',
    'Happiness': 'Happy',
    'Neutral state': 'Neutral',
    'Other': 'Other',
    'Sadness': 'Sadness',
    'Surprise': 'Other',
}


class IEMOCAPDataset(Dataset):
    def __init__(self, embeddings: np.ndarray, labels: np.ndarray):
        self.embeddings = torch.FloatTensor(embeddings)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.embeddings)
    
    def __getitem__(self, idx):
        return self.embeddings[idx], self.labels[idx]


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
    
    def forward(self, logits, targets):
        confidence = 1.0 - self.smoothing
        log_probs = F.log_softmax(logits, dim=-1)
        nll_loss = -log_probs.gather(dim=-1, index=targets.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -log_probs.mean(dim=-1)
        loss = confidence * nll_loss + self.smoothing * smooth_loss
        return loss.mean()


class CombinedLoss(nn.Module):
    def __init__(self, num_classes, class_weights=None, label_smoothing=0.1, focal_gamma=2.0, focal_weight=0.5):
        super().__init__()
        self.ce_loss = LabelSmoothingCrossEntropy(smoothing=label_smoothing)
        self.focal_loss = FocalLoss(alpha=class_weights, gamma=focal_gamma)
        self.focal_weight = focal_weight
    
    def forward(self, logits, targets):
        ce = self.ce_loss(logits, targets)
        focal = self.focal_loss(logits, targets)
        return (1 - self.focal_weight) * ce + self.focal_weight * focal


class EmotionClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int], num_classes: int, dropout: float = 0.3):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.model(x)


def load_session_data(session_name: str, vector_dir: Path):
    npz_path = vector_dir / f"{session_name}_embeddings.npz"
    data = np.load(npz_path, allow_pickle=True)
    return data['embeddings'], data['labels'], data['label_mapping'].item()


def merge_labels(labels, merge_map):
    merged = np.array([merge_map.get(l, 'Other') for l in labels])
    new_label_mapping = {'Anger': 0, 'Happy': 1, 'Frustration': 2, 'Neutral': 3, 'Sadness': 4}
    
    valid_indices = []
    new_labels = []
    for i, l in enumerate(merged):
        if l in new_label_mapping:
            valid_indices.append(i)
            new_labels.append(new_label_mapping[l])
    
    return np.array(new_labels), np.array(valid_indices), new_label_mapping


def load_data(vector_dir: Path):
    train_sessions = ['Session1', 'Session2', 'Session3', 'Session4']
    test_session = 'Session5'
    
    all_train_emb = []
    all_train_labels = []
    all_train_valid_mask = []
    
    for sess in train_sessions:
        emb, labels, mapping = load_session_data(sess, vector_dir)
        merged_labels, valid_indices, _ = merge_labels(labels, EMOTION_MERGE_MAP)
        all_train_emb.append(emb[valid_indices])
        all_train_labels.append(merged_labels)
    
    train_emb = np.vstack(all_train_emb)
    train_labels = np.concatenate(all_train_labels)
    
    test_emb, test_labels, _ = load_session_data(test_session, vector_dir)
    test_labels, test_valid_mask, label_mapping = merge_labels(test_labels, EMOTION_MERGE_MAP)
    test_emb = test_emb[test_valid_mask]
    
    return train_emb, train_labels, test_emb, test_labels, label_mapping


def compute_balanced_weights(labels, num_classes):
    counter = Counter(labels)
    total = len(labels)
    weights = []
    for i in range(num_classes):
        count = counter.get(i, 0)
        if count == 0:
            weights.append(0.0)
        else:
            weights.append(total / (num_classes * count))
    weights = torch.FloatTensor(weights)
    weights = weights / weights.sum() * num_classes
    return weights


def get_weighted_sampler(labels):
    counter = Counter(labels)
    total = len(labels)
    weights = [total / counter[label] for label in labels]
    sampler = WeightedRandomSampler(weights, total, replacement=True)
    return sampler


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    
    for emb, labels in tqdm(dataloader, desc="Training"):
        emb, labels = emb.to(device), labels.to(device)
        
        optimizer.zero_grad()
        logits = model(emb)
        loss = criterion(logits, labels)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def evaluate(model, dataloader, device, label_mapping):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for emb, labels in tqdm(dataloader, desc="Evaluating"):
            emb, labels = emb.to(device), labels.to(device)
            logits = model(emb)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    idx_to_label = {v: k for k, v in label_mapping.items()}
    target_names = [idx_to_label[i] for i in range(len(label_mapping))]
    report = classification_report(all_labels, all_preds, target_names=target_names, zero_division=0)
    
    return macro_f1, report


def main(args):
    device = torch.device(args.device if torch.xpu.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    print("\n" + "="*60)
    print("Emotion Merge Strategy:")
    print("  Happiness + Excited → Happy")
    print("  Disgust, Fear, Surprise, Other → Other (removed)")
    print("  Remaining: Anger, Happy, Frustration, Neutral, Sadness")
    print("="*60 + "\n")
    
    vector_dir = Path(args.vector_dir)
    train_emb, train_labels, test_emb, test_labels, label_mapping = load_data(vector_dir)
    
    print(f"\nDataset loaded:")
    print(f"  Train samples: {len(train_emb)}")
    print(f"  Test samples: {len(test_emb)}")
    print(f"  Embedding dimension: {train_emb.shape[1]}")
    print(f"  Number of classes: {len(label_mapping)}")
    print(f"  Classes: {list(label_mapping.keys())}")
    
    print("\nTraining label distribution:")
    for label, idx in sorted(label_mapping.items(), key=lambda x: x[1]):
        count = np.sum(train_labels == idx)
        print(f"  {label}: {count}")
    
    print("\nTest label distribution:")
    for label, idx in sorted(label_mapping.items(), key=lambda x: x[1]):
        count = np.sum(test_labels == idx)
        print(f"  {label}: {count}")
    
    num_classes = len(label_mapping)
    class_weights = compute_balanced_weights(train_labels, num_classes).to(device)
    print(f"\nComputed class weights:")
    for i, w in enumerate(class_weights):
        label_name = [k for k, v in label_mapping.items() if v == i][0]
        print(f"  {label_name}: {w.item():.4f}")
    
    train_dataset = IEMOCAPDataset(train_emb, train_labels)
    test_dataset = IEMOCAPDataset(test_emb, test_labels)
    
    weighted_sampler = get_weighted_sampler(train_labels)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size,
        sampler=weighted_sampler
    )
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    model = EmotionClassifier(
        input_dim=train_emb.shape[1],
        hidden_dims=[1024, 512, 256],
        num_classes=num_classes,
        dropout=args.dropout
    )
    model.to(device)
    
    criterion = CombinedLoss(
        num_classes=num_classes,
        class_weights=class_weights,
        label_smoothing=args.label_smoothing,
        focal_gamma=args.focal_gamma,
        focal_weight=args.focal_weight
    )
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    epochs_without_improvement = 0
    best_f1 = 0.0
    best_epoch = 0
    
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60)
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        macro_f1, report = evaluate(model, test_loader, device, label_mapping)
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\nTrain loss: {train_loss:.4f} | LR: {current_lr:.6f}")
        print(f"Test Macro F1: {macro_f1:.4f}")
        print("\nClassification Report:")
        print(report)
        
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_f1': best_f1,
                'label_mapping': label_mapping,
            }, args.output_path)
            print(f"\n[BEST MODEL SAVED] Macro F1: {best_f1:.4f}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"\n[EARLY STOPPING] No improvement for {args.patience} epochs")
                break
    
    print("\n" + "="*60)
    print(f"Training complete!")
    print(f"Best Macro F1: {best_f1:.4f} (Epoch {best_epoch})")
    print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IEMOCAP Emotion Classifier Training")
    parser.add_argument("--vector_dir", type=str, default=r"c:\Users\NLR\Documents\GitHub\IEMOCAP-MulT\IEMOCAP_Vector",
                        help="Directory containing NPZ vector files")
    parser.add_argument("--output_path", type=str, default="best_model.pth",
                        help="Path to save best model")
    parser.add_argument("--device", type=str, default="xpu",
                        help="Device to use (xpu/cpu)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--focal_weight", type=float, default=0.7)
    parser.add_argument("--patience", type=int, default=150,
                        help="Early stopping patience")
    
    args = parser.parse_args()
    main(args)